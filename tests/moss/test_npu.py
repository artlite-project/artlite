"""MOSS-Transcribe-Diarize on the NPU (models.moss.moss.Moss: the audio tower on the vision overlay, the Qwen3 language
model on Llama's path) transcribing a LibriSpeech clip with the model's instruction, against the checkpoint computed
on the CPU: the float64 tower (tests/moss/ref.py) and the fp32 language model (tests/llama/cpu.py), teacher-forced over
the official model's transcript (transformers on the checkpoint's own code, greedy). With the reference's rows the
language model is tested alone, as decode steps; the app's path adds the NPU tower and the prefill, and its greedy
transcript is the official one, through artlite-server too; transcribe.cpp's Q4_K_M file gives the same words."""

import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from artlite.hf_model import open_weights
from artlite.model_config import moss_gguf
from models.audio import load_audio
from models.moss import host as H
from models.moss.moss import Moss
from models.sequence import Sequence
from models.server.api import create_app
from models.server.settings import ModelInfo, Options

from ..llama.cpu import LlamaCpu
from ..model_files import require
from ..numerics import kl_report, rel_rows
from ..server.fakes import engine_of, wait_ready
from . import ref as R
from .files import MODEL, clip

pytestmark = pytest.mark.slow  # (the whole model)

NAME = "6930-75918-0001"
# the official model's greedy transcript of the clip (transformers, fp32 on the CPU)
ANSWER = ("[0.19][S01] The english forwarded to the french baskets of flowers, of which they had made a plentiful[4.91]"
          "[4.91][S01] provision to greet the arrival of the young princess. The french, in return, invited the[10.31]"
          "[10.31][S01] english to a supper, which was to be given the next day.[14.01]")


def words(text: str) -> list[str]:
    return "".join(c for c in H.plain(text).lower() if c.isalnum() or c == " ").split()


def check_transcript(text: str) -> None:
    """``text`` is the official transcript: its words, its segments' speakers and their times within 0.06 s. (Not its
    characters: at the comma of "a supper, which" the exact model's two largest logits are 0.006 apart.)"""
    got, want = H.segments(text), H.segments(ANSWER)
    assert words(text) == words(ANSWER) and [s.speaker for s in got] == [s.speaker for s in want], text
    times = [[t for s in segs for t in (s.start, s.end)] for segs in (got, want)]
    assert times[0] == pytest.approx(times[1], abs=0.0601), text


@pytest.fixture(scope="module")
def app() -> Moss:
    require(MODEL)
    return Moss(MODEL)


@pytest.fixture(scope="module")
def case(app: Moss) -> tuple:
    x = load_audio(clip(NAME))
    prompt = app.chat(app.transcription([{"type": "audio", "audio": x}])[0])
    enc = R.Encoder(MODEL)
    rows = torch.cat([enc.forward(torch.from_numpy(H.log_mel(c)), H.tokens(min(H.CHUNK, len(x) - i * H.CHUNK)))
                      for i, c in enumerate(H.chunks(x))]).float().numpy()
    seq = Sequence(prompt.ids, prompt.given, rows, prompt.pos, prompt.next)  # (the reference's rows in their places)
    answer = app.tokenizer.encode(ANSWER)
    want = LlamaCpu(open_weights(MODEL)).logits(seq + answer, slice(len(seq) - 1, len(seq) + len(answer) - 1))
    return prompt, seq, answer, want


def test_prompt(app: Moss, case: tuple) -> None:
    """The transcription's prompt: the template's turns around the recording's span (a row per token, the tower's
    within a few percent of the reference's; the 5 s markers' digits between them) and the instruction."""
    prompt, seq, _, _ = case
    tok = app.tokenizer
    n = H.tokens(len(load_audio(clip(NAME))))
    assert int(prompt.given.sum()) == n == len(prompt.rows) and len(prompt) == len(seq)
    at = np.flatnonzero(prompt.given)
    assert prompt.ids[:at[0]].tolist() == tok.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                                                     "<|im_start|>user\n<|audio_start|>")
    assert prompt.ids[at[-1] + 1:].tolist() == tok.encode(f"<|audio_end|>\n{H.INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n")
    assert tok.decode(prompt.ids[at[0]:at[-1]][~prompt.given[at[0]:at[-1]]]) == "510"  # (14 s: the markers of 5 and 10 s)
    r = rel_rows(prompt.rows, seq.rows)
    assert np.median(r) < 0.025 and r.max() < 0.12, (np.median(r), r.max())


def test_reference_rows(app: Moss, case: tuple) -> None:
    """The reference tower's rows at the prompt's positions, as decode steps (no prefill): the language model alone."""
    _, seq, answer, want = case
    model = app.load(capacity=1024, prefill=False)
    got = torch.from_numpy(np.stack([model.forward(seq)] + [model.step(t) for t in answer[:-1]]))
    kl, agree = kl_report("steps", want, got)
    assert kl < 0.003 and agree > 0.97


def test_transcription(app: Moss, case: tuple) -> None:
    """The app's path (the NPU tower's rows, the prefill) teacher-forced over the transcript, then greedy: the
    transcript the official model's, with and without draft tokens."""
    prompt, _, answer, want = case
    model = app.load(capacity=1024)
    got = torch.from_numpy(np.stack([model.forward(prompt)] + [model.step(t) for t in answer[:-1]]))
    kl, agree = kl_report("the NPU tower, prefill", want, got)
    assert kl < 0.004 and agree > 0.97
    for drafts in (None, 0):
        model.reset()
        text = app.tokenizer.decode([t for t in model.generate(model.forward(prompt), 200, app.sampling(), prompt,
                                                               drafts=drafts) if t not in app.eos_token_ids])
        check_transcript(text)
    assert app.transcript(ANSWER)[0] == H.plain(ANSWER) and len(app.transcript(ANSWER)[1]) == len(H.segments(ANSWER))


def test_server(app: Moss) -> None:
    """artlite-server's transcriptions of a recording's parts, a request each: the official transcript as segments
    (diarized_json) and as text (json, a stream); a chat's answer held to a JSON schema."""
    engine = engine_of(lambda: (app, app.load(capacity=4096)))
    engine.start()
    try:
        with TestClient(create_app(engine, Options(alias="moss", n_ctx=4096), ModelInfo.from_gguf(MODEL))) as client:
            assert wait_ready(engine, 300)

            def ask(name: str, **form: str) -> str:
                with open(clip(name), "rb") as f:
                    r = client.post("/v1/audio/transcriptions", files={"file": (f"{name}.wav", f, "audio/wav")}, data=form)
                assert r.status_code == 200, r.text
                return r.text

            first, second = (json.loads(ask(n, response_format="diarized_json")) for n in (NAME, "6930-75918-0002"))
            check_transcript("".join(f"[{s['start']}][{s['speaker']}]{s['text']}[{s['end']}]" for s in first["segments"]))
            assert words(second["text"]) == words("Congratulations were poured in upon the princess everywhere during "
                                                  "her journey.") and len(second["segments"]) == 1
            check_transcript(json.loads(ask(NAME))["text"])
            events = [json.loads(e[6:]) for e in ask(NAME, stream="true").split("\n\n") if e.startswith("data: {")]
            check_transcript("".join(e["delta"] for e in events if e["type"] == "transcript.text.delta"))
            schema = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 20}}, "required": ["city"]}
            r = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "Name a city."}], "max_tokens": 60,
                "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": schema}}})
            assert r.status_code == 200 and "city" in json.loads(r.json()["choices"][0]["message"]["content"]), r.text
    finally:
        engine.stop()
        engine.join(30)


def test_transcribe_cpp_file() -> None:
    """transcribe.cpp's Q4_K_M file (its language model's 4-bit tiles and screened head, its tower dequantized at load):
    the official transcript's words."""
    require(moss_gguf())
    app = Moss(moss_gguf())
    prompt = app.chat(app.transcription([{"type": "audio", "audio": load_audio(clip(NAME))}])[0])
    model = app.load(capacity=1024)
    text = app.tokenizer.decode([t for t in model.generate(model.forward(prompt), 200, app.sampling(), prompt)
                                 if t not in app.eos_token_ids])
    assert words(text) == words(ANSWER) and len(H.segments(text)) == len(H.segments(ANSWER)), text
