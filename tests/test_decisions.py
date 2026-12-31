"""Decisions on the NPU (``models.server.decisions``; vllm-d3's d3-lite: qwen35, non-causal, every tensor Q8_0): each
question's prompt through ``NpuModel.outputs`` (one chunk from position 0), its label logits on the host, against the same
label rows times llama.cpp's last row of the same prompt (``goldens/qwen35_dump.cpp``'s ``result_norm``: the whole prompt in
one graph, the file's non-causal attention), the answers' probabilities within 0.03 and the same choices. llama.cpp's
CPU and Vulkan builds are 0.019 apart at most on 320 such questions, the NPU 0.087 (median 0.003): the prefill's bfp16
GEMMs, ~3% of each layer's own output. vllm-decision2's Decision-2.0-Kai-0.6B (qwen3 on the Llama path, its joint head on
the host) against the fp32 CPU model's rows (``llama/cpu.py``) through the same head: within 0.05 (against llama-server's
CPU answers on 320 questions: 0.040 at most, 313 of 320 choices the same). LiquidAI's d1-2B (lfm3, its full layers
non-causal): each question alone against llama.cpp's last row, a state's questions in one sequence (its ``set``
attention) against the fp32 CPU model's rows (``lfm/cpu.py``) of the same sequence, within 0.03 and the same choices.
Requests with images (d1-2B, d3-nano with their mmproj: ``test_images``) and other media (d1-Omni-2B:
``test_omni_media``) against llama-server's CPU answers (cached), the same usage: d1's questions each alone and in one
sequence (a request's ``set_size``), d3's alone, its packed chunks of image prompts against each prompt alone."""

import base64
import io
import json
import os
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from artlite.model_config import decision_gguf, decision_mmproj
from models import open_model
from models.npu_model import NpuModel
from models.server.decisions import (
    D1_EDGES,
    D1_SET_SIZE,
    PARAMS,
    Decisions,
    Params,
    Prompt,
    Question,
    _softmax,
    _values,
    spoken,
)

from .common import cached_ref, essay, model_key, video_file
from .goldens.text import golden
from .llama_cpp import lib_identity, llama_server_decisions
from .model_files import require

pytestmark = pytest.mark.slow  # GGUF models on the NPU: run with --run-slow

QUESTIONS = {
    "topic": {"type": "choice", "instructions": "What is the passage mostly about?",
              "criteria": {"programming": None, "cooking": None, "sports": None, "music": None}},
    "tone": {"type": "score", "instructions": "How optimistic is the tone of the passage?",
             "criteria": ["very pessimistic", "pessimistic", "neutral", "optimistic", "very optimistic"]},
    "advice": {"type": "noul", "instructions": "Does the passage give advice to the reader?"},
}


def test_d3_lite() -> None:
    path = decision_gguf("d3-lite")
    require(path)
    model = open_model(path)
    npu = model.load(capacity=4096)
    assert not npu.causal
    d = Decisions.of(path, model.tokenizer)
    text = essay("apple.txt")
    worst = 0.0
    for state in (text[:400], text[2000:5000]):  # (~170 and ~800 prompt tokens: chunks of 256 and 1024)
        body = {"state": state, "questions": QUESTIONS}
        qs = d.questions(body)
        for p in d.prompts(state, qs):
            q = qs[p.question]
            npu.reset()
            got = d.answer(q, [d.scores(q, npu.outputs(p.ids, p.rows))])
            g = golden(path, p.ids, layers=("g",), names="result_norm", logits="none")
            want = d.answer(q, [d.scores(q, np.asarray(g["result_norm"], np.float64).reshape(-1, model.cfg.hidden_size))])
            assert got.get("choice") == want.get("choice"), (q.id, got, want)
            pw, pg = (a.get("probabilities", {"true": a.get("noul")}) for a in (want, got))
            worst = max(worst, *(abs(pw[k] - pg[k]) for k in pw))
    print(f"max |dp| {worst:.4f}")
    assert worst < 0.03


def test_kai() -> None:
    from artlite.gguf_model import GGUFFile

    from .llama.cpu import LlamaCpu

    path = decision_gguf("kai")
    require(path)
    model = open_model(path)
    npu = model.load(capacity=4096)
    d = Decisions.of(path, model.tokenizer)
    cpu = LlamaCpu(GGUFFile(path))
    worst = 0.0
    state = essay("apple.txt")[:1200]
    qs = d.questions({"state": state, "questions": QUESTIONS})
    for p in d.prompts(state, qs):
        q = qs[p.question]
        npu.reset()
        got = d.answer(q, [d.scores(q, npu.outputs(p.ids, p.rows))])
        want = d.answer(q, [d.scores(q, cpu.outputs(p.ids, list(p.rows)).numpy())])  # (rows ascending: options, question)
        pw, pg = (a.get("probabilities", {"true": a.get("noul")}) for a in (want, got))
        worst = max(worst, *(abs(pw[k] - pg[k]) for k in pw))
    print(f"max |dp| {worst:.4f}")
    assert worst < 0.05


def test_d1() -> None:
    from artlite.gguf_model import GGUFFile

    from .lfm.cpu import LfmCpu

    path = decision_gguf("d1-2b")
    require(path)
    model = open_model(path)
    npu = model.load(capacity=4096)
    assert not npu.causal
    d = Decisions.of(path, model.tokenizer)
    cpu = LfmCpu(GGUFFile(path), vocab=0)
    text = essay("apple.txt")
    worst = {1: 0.0, 16: 0.0}
    for state in (text[:400], text[2000:5000]):  # (~130 and ~750 tokens a question alone)
        qs = d.questions({"state": state, "questions": QUESTIONS})
        for size in (1, 16) if len(state) < 1000 else (1,):  # (a sequence against the CPU model: the short state)
            for p in d.prompts(state, qs, set_size=size):
                npu.reset()
                rows = npu.outputs(p.ids, p.rows, sets=p.sets)
                if size == 1:  # (llama.cpp reads each question alone)
                    g = golden(path, p.ids, layers=("g",), names="result_norm", logits="none")
                    want = np.asarray(g["result_norm"], np.float64).reshape(-1, model.cfg.hidden_size)[-1:]
                else:
                    want = cpu.outputs(p.ids, list(p.rows), sets=p.sets).double().numpy()
                assert len(p.questions) == (1 if size == 1 else len(qs))
                for j, i in enumerate(p.questions):
                    q = qs[i]
                    a, b = (d.answer(q, [d.scores(q, x[j:j + 1])]) for x in (rows, want))
                    assert a.get("choice") == b.get("choice"), (q.id, a, b)
                    pa, pb = (x.get("probabilities", {"true": x.get("noul")}) for x in (a, b))
                    worst[size] = max(worst[size], *(abs(pa[k] - pb[k]) for k in pa))
    print(f"max |dp|: alone vs llama.cpp {worst[1]:.4f}, a sequence vs the CPU model {worst[16]:.4f}")
    assert max(worst.values()) < 0.03


ASTRONAUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "images", "sd15-astronaut.jpg")
IMAGE_QUESTIONS = {
    "scene": {"type": "choice", "instructions": "What does the image mainly show?",
              "criteria": {"animal": None, "vehicle": None, "person": None, "text document": None,
                           "abstract shapes": None}},
    "person": {"type": "noul", "instructions": "Is there a person in the image?"},
    "count": {"type": "score", "instructions": "How many separate objects are in the image?",
              "criteria": ["none", "one", "two", "three", "four or more"]},
    "color": {"type": "choice", "instructions": "What is the dominant color of the main object?",
              "criteria": {"red": None, "green": None, "blue": None, "white": None}},
    "text": {"type": "noul", "instructions": "Does the image contain readable text?"},
}
# (the largest |dp| from llama-server's CPU answers: the NPU's prefill GEMMs, and for d3 the vision overlay's bfp16
# encoder (its 24 layers of 1024: ~7% per merged token, as the CPU at its rounding points); on 57 such questions, each
# alone, d1 Q4_0 0.021, d3-nano 0.097)
TYPED_DP = {"d1-2b": 0.1, "d1-omni": 0.1}
# (a box edge's; d1-omni is undecided between two edges of the drawn card's shapes, and llama.cpp's CPU and Vulkan builds
# differ on them as much: one box's confidence is 0.22 and 0.63)
EDGE_DP = {"d1-2b": 0.1, "d1-omni": 0.45}
IMAGE_DP = {"d1-2b": 0.05, "d3-nano": 0.12}
# (d3-nano: 0.121 on a question it is undecided on, 0.040 with the float64 encoder's rows; llama.cpp's Vulkan build 0.041)
VIDEO_DP = {"d3-lite": 0.12, "d3-nano": 0.15}


def _url(im: Image.Image, fmt: str) -> str:
    buf = io.BytesIO()
    im.save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def image_bodies() -> list[dict]:
    """The astronaut (512 x 512: 256 tokens) with a state; a drawn card (a red circle, three blue squares, a line of
    text) and the astronaut at 384 x 384 with a null state; a chat state with the card in an image_url part."""
    card = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(card)
    d.ellipse((60, 60, 260, 260), fill=(220, 30, 30))
    for x in (320, 420, 520):
        d.rectangle((x, 120, x + 70, 190), fill=(30, 60, 210))
    d.text((60, 340), "TOTAL DUE: $1,250.00", fill=(0, 0, 0), font=ImageFont.load_default(size=40))
    with Image.open(ASTRONAUT) as im:
        astro = im.convert("RGB")
    a, c = _url(astro, "JPEG"), _url(card, "PNG")
    small = _url(astro.resize((384, 384), Image.Resampling.BICUBIC), "JPEG")
    return [{"state": "A listing photo a seller submitted.", "images": [a], "questions": IMAGE_QUESTIONS},
            {"state": None, "images": [c, small], "questions": IMAGE_QUESTIONS},
            {"state": [{"role": "user", "content": [{"type": "text", "text": "What do I owe?"},
                                                    {"type": "image_url", "image_url": {"url": c}}]}],
             "questions": {k: IMAGE_QUESTIONS[k] for k in ("text", "count", "color")}}]


def _probs(a: dict) -> dict[str, float]:
    return a.get("probabilities", {"true": a.get("noul")})


def _top(a: dict) -> str:
    p = _probs(a)
    return str(p["true"] >= 0.5) if a["type"] == "noul" else max(p, key=p.get)


def _apart(a: dict, b: dict) -> float:
    """The largest difference of two answers' probabilities."""
    return max(abs(_probs(a)[k] - _probs(b)[k]) for k in _probs(b))


def _sizes(bodies: list[dict]) -> list[dict]:
    """d1's requests: each question alone, then a state's questions in one sequence (both servers' default)."""
    return [{**b, "set_size": n} for n in (1, D1_SET_SIZE) for b in bodies]


def _answers(d: Decisions, npu: NpuModel, prompts: list[Prompt], qs: list[Question], *, media: bool = True,
             params: Params = PARAMS) -> dict[str, dict]:
    """The questions' answers by id, from their prompts one after another on the NPU."""
    out = {}
    for p in prompts:
        npu.reset()
        rows = npu.outputs(p.ids, p.rows, **({"sets": p.sets} if p.sets else {}))
        out |= {qs[i].id: d.answer(qs[i], [d.scores(qs[i], x)], media=media, params=params) for i, x in p.split(rows)}
    return out


@pytest.mark.parametrize("name", ["d1-2b", "d3-nano"])
def test_images(name: str) -> None:
    path, mmproj = decision_gguf(name), decision_mmproj(name)
    require(path, mmproj)
    d1 = name == "d1-2b"
    bodies = _sizes(image_bodies()) if d1 else image_bodies()
    want = cached_ref(path, "systemone_images", (model_key(path), model_key(mmproj), json.dumps(bodies)),
                      lambda: llama_server_decisions(path, mmproj, bodies), version=lib_identity())
    model = open_model(path, mmproj=mmproj)
    npu = model.load(capacity=4096)
    d = Decisions.of(path, model.tokenizer)
    worst, same, n, packed = 0.0, 0, 0, 0.0
    for body, ref_out in zip(bodies, want, strict=True):
        qs = d.questions(body)
        state, images = d.state(body)
        prompts = d.prompts(state, qs, media=[model.image_tokens(b) for b in images], set_size=d.params(body).set_size,
                            max_tokens=npu.prefill.sizes[-1])
        assert sum(len(p.ids) for p in prompts) == ref_out["usage"]["input_tokens"]
        got = _answers(d, npu, prompts, qs)
        for k, ref_a in ref_out["answers"].items():
            same += _top(got[k]) == _top(ref_a)
            n += 1
            worst = max(worst, _apart(got[k], ref_a))
        if not d1:  # (several image prompts in packed chunks, against each alone)
            npu.reset()
            for p, r in zip(prompts, npu.readouts([p.ids for p in prompts], [p.rows for p in prompts]), strict=True):
                q = qs[p.question]
                packed = max(packed, _apart(d.answer(q, [d.scores(q, r)], media=True), got[q.id]))
    print(f"{name}: {same} / {n} same top choice as llama-server CPU, max |dp| {worst:.4f}"
          + ("" if d1 else f"; packed vs alone {packed:.4f}"))
    assert same >= n - 1 and worst < IMAGE_DP[name]
    assert packed < 0.05  # (other chunks round otherwise: on 48 questions 0.026 at most, both as close to llama-server's)


def video_bodies(video: bytes, small: bytes) -> list[dict]:
    """vllm-d3's videos: one with a state (14 pairs of 180 tokens: a chunk of 3072), a chat state with a small one before
    a picture (read after it), the first with two pictures and a null state (a chunk of 4096)."""
    url = lambda b: "data:video/mp4;base64," + base64.b64encode(b).decode()
    first, second = image_bodies()[:2]
    qs = {k: IMAGE_QUESTIONS[k] for k in ("scene", "person", "count")}
    return [{"state": "A clip a customer sent.", "videos": [url(video)], "questions": qs},
            {"state": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": url(small)}},
                                                    {"type": "image_url", "image_url": {"url": first["images"][0]}},
                                                    {"type": "text", "text": "Do these match?"}]}], "questions": qs},
            {"state": None, "videos": [url(video)], "images": [first["images"][0], *second["images"][:1]],
             "questions": qs}]


@pytest.mark.parametrize("name", ["d3-lite", "d3-nano"])
def test_videos(name: str) -> None:
    """vllm-d3's videos against llama-server's CPU answers (cached): the same usage, the top choices, the
    probabilities within ``VIDEO_DP``."""
    path, mmproj = decision_gguf(name), decision_mmproj(name)
    require(path, mmproj)
    files = []
    for v in ("astronaut-silent", "astronaut-small"):
        with open(video_file(v), "rb") as f:
            files.append(f.read())
    bodies = video_bodies(*files)
    want = cached_ref(path, "systemone_videos", (model_key(path), model_key(mmproj), json.dumps(bodies)),
                      lambda: llama_server_decisions(path, mmproj, bodies), version=lib_identity())
    model = open_model(path, mmproj=mmproj)
    npu = model.load(capacity=4096)
    d = Decisions.of(path, model.tokenizer)
    worst, same, n, sizes = 0.0, 0, 0, []
    for body, ref_out in zip(bodies, want, strict=True):
        qs = d.questions(body)
        state, files = d.state(body)
        prompts = d.prompts(state, qs, media=[model.media_tokens(b, b.kind) for b in files])
        assert sum(len(p.ids) for p in prompts) == ref_out["usage"]["input_tokens"]
        sizes.append(max(len(p.ids) for p in prompts))
        got = _answers(d, npu, prompts, qs)
        for k, ref_a in ref_out["answers"].items():
            same += _top(got[k]) == _top(ref_a)
            n += 1
            worst = max(worst, _apart(got[k], ref_a))
            print(k, {o: round(v, 3) for o, v in _probs(got[k]).items()}, {o: round(v, 3) for o, v in _probs(ref_a).items()})
    print(f"{name}: {same} / {n} same top choice as llama-server CPU, max |dp| {worst:.4f}; prompts of {sizes} tokens")
    assert sizes[0] > 2048 and sizes[2] > 3072
    assert same >= n - 1 and worst < VIDEO_DP[name]


AUDIO_QUESTIONS = {
    "voice": {"type": "choice", "instructions": "Who is speaking?",
              "criteria": {"a man": None, "a woman": None, "a child": None}},
    "topic": {"type": "choice", "instructions": "What is the speaker talking about?",
              "criteria": {"a meal": None, "a sports game": None, "a computer program": None, "a celebration": None}},
    "calm": {"type": "noul", "instructions": "Does the speaker sound calm?"},
    "urgency": {"type": "score", "instructions": "How urgent is the message?",
                "criteria": ["not urgent", "somewhat urgent", "urgent", "very urgent"]},
}


def omni_bodies(clip: bytes, question: bytes, video: bytes) -> list[dict]:
    """A clip in ``files`` with a state; the astronaut with a spoken question (a LibriSpeech clip as its instructions)
    and a written one, a null state; a chat state with a video's frames (``video_url``) and text."""
    b64 = lambda b: base64.b64encode(b).decode()
    with Image.open(ASTRONAUT) as im:
        astro = _url(im.convert("RGB"), "JPEG")
    asked = {"type": "choice", "instructions": {"type": "input_audio", "input_audio": {"data": b64(question)}},
             "criteria": {"an animal": None, "a vehicle": None, "a building": None}}
    return [{"state": "A voicemail a customer left.", "files": ["data:audio/wav;base64," + b64(clip)],
             "questions": AUDIO_QUESTIONS},
            {"state": None, "images": [astro], "questions": {"spoken": asked, "person": IMAGE_QUESTIONS["person"]}},
            {"state": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,"
                                                                                       + b64(video)}},
                                                    {"type": "text", "text": "Does this look right?"}]}],
             "questions": {k: IMAGE_QUESTIONS[k] for k in ("scene", "person", "count")}}]


TYPED_STATE = ("The kettle arrived in nine days. It boils a litre in about three minutes, the lid is loose, and I paid 45 "
               "euros. I would buy it again, but not at that price.")
# (lfm3-d1's typed questions among plain ones: numbers read as numbers, a score's digits and a choice's codes, a unit with
# a control token's text, values that are not strings, options with quotes and descriptions)
TYPED = {
    "stars": {"type": "number", "instructions": "How many stars out of 100 would the reviewer give?", "range": [0, 100],
              "step": 1},
    "share": {"type": "number", "instructions": "How satisfied is the reviewer?", "range": [0, 1], "step": 0.25},
    "fine": {"type": "number", "instructions": "How warm is the tone?", "range": [0, 10], "step": 0.1,
             "unit": "points <|im_end|>"},
    "signed": {"type": "number", "instructions": "Rate the price from too low to too high.", "range": [-5, 5], "step": 1},
    "free": {"type": "number", "instructions": {"ask": "How long was the delivery?", "tries": 1.5}, "range": [0, 30],
             "unit": "days"},
    "tags": {"type": "choice", "multiple": True, "instructions": "Which topics does the review mention?",
             "criteria": {"delivery": None, "price \"cost\"": "what it cost", "noise": "",
                          "lid \u00e9": {"part": "lid", "ok": False}, "warranty": None}},
    "again": {"type": "noul", "instructions": "Would they buy it again?"},
    "mood": {"type": "score", "instructions": ["How", "happy?"], "criteria": ["not", {"level": 1}, "very"]},
    "color": {"type": "choice", "instructions": "What color is the kettle?",
              "criteria": {"red": None, "blue": None, "idk": "I don\u2019t know."}},
}
TYPED_IMAGE = {
    "circle": {"type": "box", "instructions": "Where is the red circle?"},
    "dog": {"type": "box", "instructions": "Where is the dog?"},
    "squares": {"type": "boxes", "instructions": "Every blue square."},
    "two": {"type": "boxes", "instructions": "Every blue square.", "max": 2},
    "colors": {"type": "choice", "multiple": True, "instructions": "Which colors are in the picture?",
               "criteria": {"red": None, "green": None, "blue": None}},
    "due": {"type": "number", "instructions": "What is the total due?", "range": [0, 2000], "step": 50, "unit": "$"},
    "text": {"type": "noul", "instructions": "Is there text in the picture?"},
}


def _near(got: Any, want: Any, dp: float, at: str = "") -> list[str]:
    """Where an answer's JSON is not another's: other keys, lengths, texts, or numbers more than ``dp`` apart."""
    if isinstance(want, dict) and isinstance(got, dict) and list(want) == list(got):
        return [x for k in want for x in _near(got[k], want[k], dp, f"{at}.{k}")]
    if isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
        return [x for i, (a, b) in enumerate(zip(got, want, strict=True)) for x in _near(a, b, dp, f"{at}[{i}]")]
    same = abs(got - want) <= dp if isinstance(want, float) and isinstance(got, float) else got == want
    return [] if same else [f"{at}: {got} for {want}"]


def _off(p: np.ndarray, values: np.ndarray, v: float, level: float, slack: float) -> float:
    """How far a value (within ``slack``) is from a distribution's quantile ``level``, in probability."""
    below, upto = float(p[values < v - slack - 1e-9].sum()), float(p[values <= v + slack + 1e-9].sum())
    return max(0.0, below - level, level - upto)


def _typed_apart(d: Decisions, q: Question, s: np.ndarray, got: dict, want: dict) -> dict[str, float]:
    """A question's answer against llama-server's, in probability: where its number, interval and edges are in the NPU's
    distributions of them (a median between two peaks moves far by little), the largest difference of the others'
    probabilities (a box's presence and an option's yes: ``p``) and of the confidences."""
    assert list(got) == list(want) and got["type"] == want["type"]
    if q.grid is not None:
        values = _values(q.grid)
        table = d.calibration.get("estimate", np.zeros((0, 2)))
        levels = np.interp([0.1, 0.5, 0.9], table[:, 1], table[:, 0]) if len(table) else (0.1, 0.5, 0.9)
        v = (want["interval"][0], want["number"], want["interval"][1])
        slack = 0.01 * (values[-1] - values[0])
        return {"number": max(_off(_softmax(s), values, x, t, slack) for x, t in zip(v, levels, strict=True))}
    if q.kind not in ("box", "boxes"):
        return {"p": _apart(got, want)}
    seen = [lambda a: a["presence"], lambda a: [a["found"]]][q.kind == "box"]
    out = {"p": max(abs(a - b) for a, b in zip(seen(got), seen(want), strict=False))}
    boxes = [b for b in want.get("boxes", [want]) if b["box"] is not None]
    edges = [np.stack([_softmax(e) for e in z[2:].reshape(4, -1)]) for z in s.reshape(q.boxes, -1)]
    grid = np.arange(edges[0].shape[1]) / 1000
    if boxes:  # (each among the NPU's rows: a box more moves the reading order)
        out["edge"] = max(min(max(_off(p, grid, b["box"][e], 0.5, 0.01) for e, p in zip(D1_EDGES, ps, strict=True))
                              for ps in edges) for b in boxes)
    return out


@pytest.mark.parametrize("name", ["d1-2b", "d1-omni"])
def test_typed(name: str) -> None:
    """d1's typed questions (numbers, several options, boxes) and request options against llama-server's CPU answers
    (cached): the same usage and keys, the probabilities within ``TYPED_DP``, its numbers the NPU's quantiles within
    ``TYPED_DP`` and its box edges within ``EDGE_DP`` (``_typed_apart``); d1-2B's answers equal but for a few (``_near``)."""
    path, mmproj = decision_gguf(name), decision_mmproj(name)
    require(path, mmproj)
    card = image_bodies()[1]["images"][:1]
    bodies = _sizes([{"state": TYPED_STATE, "questions": TYPED}, {"state": None, "images": card, "questions": TYPED_IMAGE}])
    bodies += [{"state": TYPED_STATE, "questions": {k: TYPED[k] for k in ("mood", "color")}, "score_readout": r,
                "abstain_below": a} for r, a in (("mean", 1.0), ("argmax", 0.01))]
    bodies += [{"state": "x", "images": card, "questions": {  # (80 rows each: sequences of 3 questions)
        f"b{i}": {"type": "boxes", "instructions": f"Every shape of kind {i}"} for i in range(4)}}]
    want = cached_ref(path, "systemone_typed", (model_key(path), model_key(mmproj), json.dumps(bodies)),
                      lambda: llama_server_decisions(path, mmproj, bodies), version=lib_identity())
    model = open_model(path, mmproj=mmproj)
    npu = model.load(capacity=4096)
    d = Decisions.of(path, model.tokenizer)
    other: list[str] = []
    worst: dict[str, tuple[float, str]] = {}
    for n, (body, ref_out) in enumerate(zip(bodies, want, strict=True)):
        qs, params = d.questions(body), d.params(body)
        state, images = d.state(body)
        prompts = d.prompts(state, qs, media=[model.image_tokens(b) for b in images], set_size=params.set_size,
                            max_tokens=npu.prefill.sizes[-1])
        assert sum(len(p.ids) for p in prompts) == ref_out["usage"]["input_tokens"]
        for p in prompts:
            npu.reset()
            for i, x in p.split(npu.outputs(p.ids, p.rows, sets=p.sets)):
                q, s = qs[i], d.scores(qs[i], x)
                a = json.loads(json.dumps(d.answer(q, [s], media=bool(images), params=params)))
                b = ref_out["answers"][q.id]
                for k, v in _typed_apart(d, q, s, a, b).items():
                    worst[k] = max(worst.get(k, (0.0, "")), (v, f"{q.id} of request {n}"))
                width = 1.0 if q.grid is None else q.grid[1] - q.grid[0]
                other += _near(a, b, 0.08 if q.grid is None else 0.04 * width, q.id)
    print(f"{name}: at most {worst}; {len(other)} apart: {other}")
    assert max(v for k, (v, _) in worst.items() if k != "edge") < TYPED_DP[name] and worst["edge"][0] < EDGE_DP[name]
    assert name != "d1-2b" or len(other) <= 4  # (a presence near 0.5 is a box more or less)


def test_omni_media() -> None:
    """d1-Omni-2B's media (``lfm3-d1-omni``): an audio clip, a spoken question (heard where its text would be, after
    the state's media), a video's frames; each question alone and a state's in one sequence against llama-server's CPU
    answers (cached), the same usage."""
    from .common import SPEECH_CLIP
    path, mmproj = decision_gguf("d1-omni"), decision_mmproj("d1-omni")
    require(path, mmproj, SPEECH_CLIP)
    with open(SPEECH_CLIP, "rb") as f:
        clip = f.read()
    with open(SPEECH_CLIP.replace("0001", "0000"), "rb") as f:
        question = f.read()
    with open(video_file("astronaut-small"), "rb") as f:
        video = f.read()
    bodies = _sizes(omni_bodies(clip, question, video))
    want = cached_ref(path, "systemone_omni", (model_key(path), model_key(mmproj), json.dumps(bodies)),
                      lambda: llama_server_decisions(path, mmproj, bodies), version=lib_identity())
    model = open_model(path, mmproj=mmproj)
    npu = model.load(capacity=4096)
    d = Decisions.of(path, model.tokenizer)
    worst, same, n = 0.0, 0, 0
    for body, ref_out in zip(bodies, want, strict=True):
        qs = d.questions(body)
        state, files = d.state(body)
        media = [model.image_tokens(b) if b.kind == "image" else model.media_tokens(b, b.kind) for b in files]
        heard = {i: model.media_tokens(base64.b64decode(q.instructions["input_audio"]["data"]), "audio")
                 for i, q in enumerate(qs) if spoken(q.instructions)}
        prompts = d.prompts(state, qs, media=media, set_size=d.params(body).set_size, max_tokens=npu.prefill.sizes[-1],
                            spoken_media=heard)
        assert sum(len(p.ids) for p in prompts) == ref_out["usage"]["input_tokens"]
        got = _answers(d, npu, prompts, qs)
        for k, ref_a in ref_out["answers"].items():
            same += _top(got[k]) == _top(ref_a)
            n += 1
            worst = max(worst, _apart(got[k], ref_a))
            print(k, _top(got[k]), _top(ref_a), {o: round(v, 3) for o, v in _probs(got[k]).items()})
    print(f"d1-omni: {same} / {n} same top choice as llama-server CPU, max |dp| {worst:.4f}")
    assert same >= n - 1 and worst < 0.06
