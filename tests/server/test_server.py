"""artlite-server on the host (no NPU): its routes through FastAPI's TestClient and a live uvicorn (the ``openai``
client), with the scripted fake model of ``fakes``. Serving the fake model with the web UI, for a manual check in a
browser:

    python -m tests.server.test_server [--port 8080] [--thinking]
"""

import argparse
import asyncio
import base64
import collections
import contextlib
import functools
import gc
import json
import os
import signal
import socket
import sys
import threading
import time
import types
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import openai
import pytest
import uvicorn
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from websockets.sync.client import connect as ws_connect

from models.gpt_oss.chat import GptOssChat
from models.model import MEDIA_MARKER
from models.sampling import Sampling
from models.sequence import MEDIA
from models.server import fetch, ui
from models.server import main as server_main
from models.server.context import parallel_calls
from models.server.engine import Engine
from models.server.errors import ApiError
from models.server.jobs import Job
from models.server.prompt import NO_IMAGE, hinted
from models.server.realtime import TranscriptionSession
from models.server.schemas import Message
from models.server.settings import ModelInfo
from models.templating import chat_template
from models.tokenizer import DATA

from .fakes import (
    BLOCKS,
    BLOCKS_TEMPLATE,
    BOS,
    ENGINES,
    GEMMA,
    HARMONY,
    HARMONY_TEMPLATE,
    QWEN,
    TEMPLATE,
    TIME,
    TOOLS_TEMPLATE,
    VOCAB,
    WEATHER,
    FakeEncoder,
    FakeLive,
    FakeModel,
    FakeNpu,
    FakeSpeaker,
    FakeVideo,
    FakeVision,
    app_of,
    call_pieces,
    chat,
    deltas,
    engine_of,
    events,
    live,
    make,
    rest_of,
    wait_ready,
)


@pytest.fixture
def fake() -> Iterator[tuple[FakeModel, FakeNpu, Engine, TestClient]]:
    model, npu, engine = make()
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        yield model, npu, engine, client


# ----------------------------------------------------------------------
# Streams and responses
# ----------------------------------------------------------------------


def test_stream(fake: tuple) -> None:
    _model, npu, engine, client = fake
    npu.replies = [["Hello", " world", "!"]]
    r = chat(client, "Hi", stream=True, return_progress=True, timings_per_token=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = events(r)
    assert evs[-1] == "[DONE]"
    first = evs[0]
    assert first["object"] == "chat.completion.chunk" and first["choices"][0]["delta"] == {"role": "assistant",
                                                                                           "content": None}
    assert deltas(evs) == "Hello world!"
    progress = [e["prompt_progress"] for e in evs[:-1] if "prompt_progress" in e]
    assert progress[0]["processed"] == 0 and progress[-1]["processed"] == progress[-1]["total"]
    end = evs[-2]
    assert end["choices"][0]["finish_reason"] == "stop" and end["choices"][0]["delta"] == {}
    t = end["timings"]
    assert t["predicted_n"] == 4 and t["prompt_n"] == progress[-1]["total"] and t["cache_n"] == 0
    assert all("timings" in e for e in evs[1:-1] if isinstance(e, dict) and e["choices"][0]["delta"].get("content"))
    assert len({e["id"] for e in evs[:-1]}) == 1 and all(e["model"] == "fake" for e in evs[:-1])
    assert engine.cached == npu.seq[:npu.position]


def test_response_and_usage(fake: tuple) -> None:
    model, npu, _engine, client = fake
    npu.replies = [["One", " two", " three", " four"]]
    r = chat(client, "Count", max_tokens=3)
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "One two three"}
    assert body["choices"][0]["finish_reason"] == "length"
    u = body["usage"]
    assert u["completion_tokens"] == 3 and u["total_tokens"] == u["prompt_tokens"] + 3
    assert u["prompt_tokens"] == len(model.chat([{"role": "user", "content": "Count"}]))
    evs = events(chat(client, "Count", stream=True, stream_options={"include_usage": True}))
    assert evs[-2]["choices"] == [] and evs[-2]["usage"]["prompt_tokens"] == u["prompt_tokens"]
    assert evs[-3]["choices"][0]["finish_reason"] == "stop"


def test_completions(fake: tuple) -> None:
    _model, npu, _engine, client = fake
    npu.replies = [["A", "B"], [" C"], [" D"]]
    r = client.post("/v1/completions", json={"prompt": "Once upon"})
    body = r.json()
    assert body["object"] == "text_completion" and body["choices"][0]["text"] == "AB"
    assert body["usage"]["prompt_tokens"] == 3  # (BOS and two words)
    r = client.post("/completion", json={"prompt": [BOS, 5], "n_predict": 4})
    body = r.json()
    assert body["content"] == " C" and body["stop"] is True and body["stop_type"] == "eos"
    assert body["tokens_evaluated"] == 2 and body["tokens_cached"] == npu.position
    lines = [json.loads(b[6:]) for b in client.post("/completion", json={"prompt": "x", "stream": True}).text.split(
        "\n\n") if b.startswith("data: ")]
    assert lines[0]["content"] == " D" and lines[-1]["stop"] is True  # (no [DONE] in the native stream)


def test_penalties() -> None:
    """The penalties of the command line and of a request, over the prompt's tokens too: a reply of a prompt's word
    whose logit the frequency penalty pushes below the others' gives another token."""
    _model, npu, engine = make()
    with TestClient(app_of(engine, repeat_penalty=1.2)) as client:
        assert wait_ready(engine, 5)
        assert client.get("/props").json()["default_generation_settings"]["params"]["repeat_penalty"] == 1.2
        body = {"prompt": "hello there", "temperature": 0}
        npu.replies = [["hello"]]
        r = client.post("/completion", json=body | {"repeat_last_n": 16, "presence_penalty": 0.5}).json()
        g = r["generation_settings"]
        assert r["content"] == "hello"  # (a penalized logit of 0 stays 0)
        assert (g["repeat_penalty"], g["repeat_last_n"], g["presence_penalty"], g["frequency_penalty"]) == \
            (1.2, 16, 0.5, 0.0)
        npu.replies = [["hello"]]
        assert client.post("/completion", json=body | {"frequency_penalty": 150}).json()["content"] != "hello"
        npu.replies = [["hello"]]
        assert client.post("/completion", json=body | {"frequency_penalty": 150, "repeat_last_n": 0}
                           ).json()["content"] == "hello"


# ----------------------------------------------------------------------
# Reasoning, stop strings
# ----------------------------------------------------------------------


def test_reasoning_qwen() -> None:
    """The prompt opens the thought; the model closes it."""
    _model, npu, engine = make(reasoning=QWEN)
    with TestClient(app_of(engine)) as client:
        npu.replies = [["Let", " me", " think", "\n", "</think>", "\n\n", "The", " answer"]] * 3
        on = {"chat_template_kwargs": {"enable_thinking": True}}
        evs = events(chat(client, "Q", stream=True, **on))
        assert deltas(evs, "reasoning_content") == "Let me think" and deltas(evs) == "The answer"
        body = chat(client, "Q", **on).json()["choices"][0]["message"]
        assert body == {"role": "assistant", "content": "The answer", "reasoning_content": "Let me think"}
        raw = chat(client, "Q", reasoning_format="none", **on).json()["choices"][0]["message"]
        assert raw["content"] == "Let me think\n</think>\n\nThe answer" and "reasoning_content" not in raw
        assert "<think>\n\n</think>" in client.post("/apply-template", json={
            "messages": [{"role": "user", "content": "Q"}]}).json()["prompt"]  # (-rea off: an empty thought)


def test_reasoning_template_decides() -> None:
    """A template that opens or closes the thought against enable_thinking (inline tags in a message): the prompt
    decides the thought's split and the sampling defaults (the fake's: temperature 0.6 thinking, else 0.7)."""
    model, npu, engine = make(reasoning=QWEN)
    plain = model.chat

    def tagged(messages: list[dict[str, object]], *, think: bool = False, **kw: object) -> list[int]:
        text = str(messages[-1]["content"])
        return plain(messages, think="<|think_on|>" in text or think and "<|think_off|>" not in text, **kw)

    model.chat = tagged
    temps = []
    sampling = model.sampling
    model.sampling = lambda *, think=False: temps.append(think) or sampling(think=think)
    for rea, content, thinks in [("on", "Q <|think_off|>", False), ("off", "Q <|think_on|>", True),
                                 ("on", "Q", True), ("off", "Q", False)]:
        with TestClient(app_of(engine, reasoning=rea)) as client:
            assert wait_ready(engine, 5)
            npu.replies = [["Hmm", "\n", "</think>", "\n\n", "Yes"] if thinks else ["Yes"]]
            message = chat(client, content).json()["choices"][0]["message"]
            assert message.get("reasoning_content") == ("Hmm" if thinks else None), (rea, content)
            assert message["content"] == "Yes" and temps[-1] is thinks, (rea, content)


def test_reasoning_budget() -> None:
    """llama-server's reasoning budget: after its tokens the thought's end (its message in a separate paragraph, then
    the close marker) is forced and the answer follows; a budget of 0 ends the thought the prompt opened at once;
    Gemma's thought, which the model opens, is counted from its opener."""
    _model, npu, engine = make(reasoning=QWEN)
    with TestClient(app_of(engine, reasoning="on", reasoning_budget_message=" Enough.")) as client:
        assert wait_ready(engine, 5)
        npu.replies = [["A", " B", " C", " D"], ["\n\n", "Yes"]]
        msg = chat(client, "Q", thinking_budget_tokens=2).json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes", "reasoning_content": "A B\n\nEnough."}
        npu.replies = [["Yes"]]
        msg = chat(client, "Q", reasoning_budget_tokens=0, reasoning_budget_message="").json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes"}
        npu.replies = [["A", " B", "\n", "</think>", "\n\n", "Yes"]]  # (a thought within its budget)
        assert chat(client, "Q", thinking_budget_tokens=5).json()["choices"][0]["message"]["reasoning_content"] == "A B"
        assert chat(client, "Q", reasoning_budget_tokens=-2).status_code == 400
    _model, npu, engine = make(reasoning=GEMMA)
    with TestClient(app_of(engine, reasoning="on", reasoning_budget=2)) as client:
        npu.replies = [["<|channel>thought", "\n", "Hmm", ",", " yes"], ["Yes", "."]]
        msg = chat(client, "Q").json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes.", "reasoning_content": "Hmm"}


QWEN_ENDS = ("{% for m in messages %}<|{{ m.role }}|>{% if m.role == 'assistant' %}"
             "{{ '<think>\\n' + (m.reasoning_content or '')|trim + '\\n</think>\\n\\n' }}{% endif %}{{ m.content }}"
             "{% endfor %}{% if add_generation_prompt %}<|assistant|>"
             "{{ '<think>\\n' if enable_thinking else '<think>\\n\\n</think>\\n\\n' }}{% endif %}")
# (Qwen3.5's: a thought trimmed, then "\n</think>\n\n"; thinking off: an empty thought)
BARE_ENDS = ("{% for m in messages %}<|{{ m.role }}|>{% if m.role == 'assistant' %}"
              "{{ '<think>' + (m.reasoning_content or '')|trim + '</think>' }}{% endif %}{{ m.content }}{% endfor %}"
              "{% if add_generation_prompt %}<|assistant|>{{ '<think>' if enable_thinking else '</think>' }}{% endif %}")
# (no white space around a thought; thinking off: the close marker alone, not the empty thought's "<think></think>")


def test_reasoning_budget_end() -> None:
    """A thought a budget cuts ends as the chat template writes a thought's end ("\\n</think>\\n\\n", after a token
    that is not white space; a message before it), so the device ran the text the next request renders when it echoes
    the thought (it continues the cache); a budget of no token without a message gets the template's prompt without a
    thought where it is the tokens the next request renders for the empty thought (else the end forced after the
    opener), with one the message alone in the thought."""
    model, npu, engine = make(reasoning=QWEN)
    template = QWEN_ENDS
    model.chat = lambda messages, *, think=False, tools=None, preserve=False, variables=None: \
        model.tokenizer.encode(chat_template(template, messages, enable_thinking=think, **(variables or {})))
    q = {"role": "user", "content": "Q"}

    def ran() -> str:  # (the device's text, without its end token)
        return model.tokenizer.decode_bytes(npu.seq[:npu.position], special=True).decode().removesuffix("</s>")

    def next_prompt(msg: dict[str, object]) -> str:
        return chat_template(template, [q, msg, {"role": "user", "content": "Q2"}], enable_thinking=True)

    with TestClient(app_of(engine, template=QWEN_ENDS, reasoning="on")) as client:
        assert wait_ready(engine, 5)
        npu.replies = [["A", " B", "\n", " C", " D"], ["Yes"]]  # (the budget spent at a newline: the end after " C")
        msg = chat(client, "Q", reasoning_budget_tokens=3).json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes", "reasoning_content": "A B\n C"}
        assert ran().endswith("<think>\nA B\n C\n</think>\n\nYes") and next_prompt(msg).startswith(ran())
        npu.replies = [["A", " B"], ["Yes"]]
        msg = chat(client, "Q", reasoning_budget_tokens=1, reasoning_budget_message="Enough. ").json()
        msg = msg["choices"][0]["message"]
        assert msg["reasoning_content"] == "A\n\nEnough." and next_prompt(msg).startswith(ran())
        npu.replies = [["Yes"]]
        msg = chat(client, "Q", reasoning_budget_tokens=0).json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes"}
        assert ran().endswith("<think>\n\n</think>\n\nYes") and next_prompt(msg).startswith(ran())
        npu.replies = [["Yes"]]
        msg = chat(client, "Q", reasoning_budget_tokens=0, reasoning_budget_message="Enough.").json()
        msg = msg["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes", "reasoning_content": "Enough."}
        assert ran().endswith("<think>\nEnough.\n</think>\n\nYes") and next_prompt(msg).startswith(ran())
    template = BARE_ENDS
    with TestClient(app_of(engine, template=BARE_ENDS, reasoning="on")) as client:
        npu.replies = [["Yes"]]
        msg = chat(client, "Q", reasoning_budget_tokens=0).json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes"}
        assert ran().endswith("<|assistant|><think></think>Yes") and next_prompt(msg).startswith(ran())


def test_effort_budget() -> None:
    """A request's reasoning_effort sets its thought's budget where the template renders no levels (minimal: 0, low,
    medium; high and above, or none given: the server's); an explicit budget comes first; Responses' and Anthropic's
    efforts are the chat's; a template that defines its own levels (Qwen3.8's) takes the level and no budget."""
    model, npu, engine = make(reasoning=QWEN, capacity=8192)
    words = [f" w{i}" for i in range(1500)]

    def thought(client: TestClient, path: str = "/v1/chat/completions", **body: object) -> int:
        npu.replies = [list(words), ["Yes"]]
        r = client.post(path, json={"messages": [{"role": "user", "content": "Q"}], "max_tokens": 4000, **body})
        if path == "/v1/messages":
            return len(next(b["thinking"] for b in r.json()["content"] if b["type"] == "thinking").split())
        if path == "/v1/responses":
            item = next(o for o in r.json()["output"] if o["type"] == "reasoning")
            return len(item["content"][0]["text"].split())
        return len((r.json()["choices"][0]["message"].get("reasoning_content") or "").split())

    with TestClient(app_of(engine, reasoning="on", reasoning_budget=300, n_ctx=8192)) as client:
        assert wait_ready(engine, 5)
        assert thought(client, reasoning_effort="low") == 1024 and thought(client, reasoning_effort="medium") == 1500
        assert thought(client, reasoning_effort="high") == thought(client) == 300  # (the server's)
        assert thought(client, reasoning_effort="low", reasoning_budget_tokens=10) == 10
        assert thought(client, reasoning_effort="minimal") == 0
        assert thought(client, "/v1/responses", input="Q", reasoning={"effort": "low"}) == 1024
        assert thought(client, "/v1/messages", max_tokens=4000, thinking={"type": "adaptive"},
                       output_config={"effort": "low"}) == 1024
        assert thought(client, "/v1/messages", max_tokens=4000, thinking={"type": "enabled", "budget_tokens": 20},
                       output_config={"effort": "low"}) == 20
    model.takes = ("low", "medium", "xhigh")
    levels = "{% if reasoning_effort == 'low' %}{% elif reasoning_effort == 'medium' %}m{% else %}x{% endif %}"
    with TestClient(app_of(engine, reasoning="on", template=TEMPLATE + levels, n_ctx=8192)) as client:
        assert thought(client, reasoning_effort="low") == 1500 and model.variables["reasoning_effort"] == "low"


def test_reasoning_control() -> None:
    """/v1/chat/completions/control ends a running completion's thought (its id), where the request armed it."""
    _model, npu, engine = make(reasoning=QWEN, delay=0.01)
    client = TestClient(app_of(engine, reasoning="on"))
    assert wait_ready(engine, 5)
    out: dict[str, httpx.Response] = {}
    for armed in (True, False):
        npu.replies = [[f" w{i}" for i in range(400)], ["\n\n", "Yes"]]
        t = threading.Thread(target=lambda a=armed: out.update(r=client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "go"}], "reasoning_control": a})))
        t.start()
        while engine.current is None or engine.current.n_gen < 3:
            time.sleep(0.005)
        job = engine.current
        r = client.post("/v1/chat/completions/control", json={"id": job.cid, "action": "reasoning_end"})
        if not armed:
            assert r.json() == {"success": False, "message": "reasoning control not enabled for this completion"}
            job.cancel.set()
            t.join(10)
            break
        assert r.json() == {"success": True}
        t.join(10)
        msg = out["r"].json()["choices"][0]["message"]
        assert msg["content"] == "Yes" and 3 <= len(msg["reasoning_content"].split()) < 400
    assert client.post("/v1/chat/completions/control", json={"id": "chatcmpl-x", "action": "reasoning_end"}).json() \
        == {"success": False, "message": "no active completion for this id"}
    assert client.post("/v1/chat/completions/control", json={"id": "x", "action": "pause"}).status_code == 400


CONTINUED = ("{% for m in messages %}<|{{ m.role }}|>{% if m.role == 'assistant' %}<think>{{ m.reasoning_content }}"
             "</think>{% endif %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<|assistant|>"
             "{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}{% endif %}")


def test_continue_final_message() -> None:
    """continue_final_message (and a conversation that ends with an assistant's message, --prefill-assistant): the
    prompt ends where the message's content (or its thought) does, as the template renders it; the answer is the new
    text."""
    model, npu, engine = make(reasoning=QWEN)

    def rendered(messages: list[dict[str, object]], *, think: bool = False, tools: object = None,
                 preserve: bool = False, variables: dict[str, object] | None = None) -> list[int]:
        return model.tokenizer.encode(chat_template(CONTINUED, messages, enable_thinking=think, **(variables or {})))

    model.chat = rendered
    q, a = {"role": "user", "content": "Q"}, {"role": "assistant", "content": "The ans", "reasoning_content": "Hmm"}
    prompt = lambda client, **kw: client.post("/apply-template", json={"messages": [q, a], **kw}).json()["prompt"]
    with TestClient(app_of(engine, template=CONTINUED)) as client:
        assert wait_ready(engine, 5)
        assert prompt(client).endswith("<|assistant|><think>Hmm</think>The ans")
        assert prompt(client, continue_final_message="reasoning_content").endswith("<|assistant|><think>Hmm")
        npu.replies = [[" wer", "."]]  # (the new text as it comes: its leading space too)
        assert chat(client, [q, a]).json()["choices"][0]["message"] == {"role": "assistant", "content": " wer."}
        npu.replies = [[" more", "</think>", "Yes"]]
        msg = chat(client, [q, {**a, "content": ""}], continue_final_message=True).json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes", "reasoning_content": " more"}
        for body, says in [({"messages": [q], "continue_final_message": True}, "not an assistant's"),
                           ({"messages": [q, a, a]}, "2 or more assistant messages"),
                           ({"messages": [q, a], "continue_final_message": True, "add_generation_prompt": True},
                            "Cannot set both"),
                           ({"messages": [q, {**a, "tool_calls": [{"id": "1", "type": "function", "function": {
                               "name": "f", "arguments": "{}"}}]}], "continue_final_message": True},
                            "contains tool calls")]:
            r = client.post("/v1/chat/completions", json=body)
            assert r.status_code == 400 and says in r.json()["error"]["message"], body
    with TestClient(app_of(engine, template=CONTINUED, prefill_assistant=False)) as client:
        assert prompt(client).endswith("The ans<|assistant|><think></think>")


def test_effort_levels() -> None:
    """/props' reasoning_effort_levels: the levels the template renders distinctly, aliases under the highest name,
    'none' too where the template
    renders a distinct level for it (Inkling's effort 0, as llama-server lists it); a level the template
    refuses or renders as an unknown one is not offered."""
    _model, _npu, engine = make()
    template = ("{% if reasoning_effort == 'xhigh' %}{{ raise_exception('effort') }}{% endif %}"
                "{{ {'minimal': 'L', 'low': 'L', 'high': 'H', 'max': 'M'}.get(reasoning_effort, '') }}"
                "{{ messages[0].content }}")
    with TestClient(app_of(engine, template=template)) as client:
        caps = client.get("/props").json()["chat_template_caps"]
        assert caps["reasoning_effort_levels"] == ["low", "high", "max"] and caps["supports_reasoning_effort"]
    with TestClient(app_of(engine, template=template.replace("'minimal': 'L'", "'none': '0'"))) as client:
        assert client.get("/props").json()["chat_template_caps"]["reasoning_effort_levels"] == \
            ["none", "low", "high", "max"]


def test_reasoning_gemma() -> None:
    """The model opens and closes the thought, and may end with a stray close marker."""
    _model, npu, engine = make(reasoning=GEMMA)
    with TestClient(app_of(engine, reasoning="on")) as client:
        npu.replies = [["<|channel>thought", "\n", "Hmm", ",", " yes", "\n", "<channel|>", "Yes", ".", "<channel|>"]]
        evs = events(chat(client, "Q", stream=True))
        assert deltas(evs, "reasoning_content") == "Hmm, yes" and deltas(evs) == "Yes."


def test_blocks() -> None:
    """A model that writes its turn as blocks (Inkling's): its thought blocks are the thought, its text blocks the
    content, its call blocks calls (streamed); reasoning_format none leaves the thought in the content (llama-server's
    form); a budget ends a thought block as the template writes one's end; a response format, tools and tool_choice
    none hold the whole turn (its thoughts free); a decision's options generate (the model thinks first, at any effort).
    """
    model, npu, engine = make(blocks=BLOCKS)
    H, TH, TX, C, E = BLOCKS.header, BLOCKS.thought, BLOCKS.text, BLOCKS.call, BLOCKS.end
    thought = [H, TH, "Let", " me", " think", E]
    for p in ("get_weather", "get_time", '{"name":"get_weather","args":{"city":"Paris"}}', '{"ok":', " true}", '"no"',
              '{"name":"get_time","args":{}}'):
        model.tokenizer.id(p)  # (the tokens structured output knows: those of its first request)
    with TestClient(app_of(engine, template=BLOCKS_TEMPLATE)) as client:
        assert wait_ready(engine, 5)
        npu.replies = [[*thought, H, TX, "The", " answer", E]] * 2
        evs = events(chat(client, "Q", stream=True))
        assert deltas(evs, "reasoning_content") == "Let me think" and deltas(evs) == "The answer"
        assert chat(client, "Q", reasoning_effort="none").json()["choices"][0]["message"] == {
            "role": "assistant", "content": "The answer", "reasoning_content": "Let me think"}
        assert model.thought is False  # (effort none: the template's "none", the model thinks anyway)
        npu.replies = [[*thought, H, TX, "The", " answer", E]]
        raw = chat(client, "Q", reasoning_format="none").json()["choices"][0]["message"]
        assert raw == {"role": "assistant", "content": f"{TH}Let me think{E}The answer"}
        # calls, streamed (their arguments as written), after a thought and text
        args = '{"name":"get_weather","args":{"city":"Paris"}}'
        npu.replies = [[*thought, H, TX, "On", " it.", E, H, "get_weather", C, args, E]]
        evs = events(chat(client, "Weather?", tools=[WEATHER, TIME], stream=True))
        assert deltas(evs, "reasoning_content") == "Let me think" and deltas(evs) == "On it."
        calls = [c for e in evs if isinstance(e, dict) and e["choices"] for c in e["choices"][0]["delta"].get(
            "tool_calls") or []]
        assert calls[0]["function"]["name"] == "get_weather" and \
            "".join(c["function"].get("arguments") or "" for c in calls) == '{"city":"Paris"}'
        assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls"
        npu.replies = [[*thought, H, "get_time", C, '{"name":"get_time","args":{}}', E]]
        msg = chat(client, "Time?", tools=[WEATHER, TIME], tool_choice="required").json()["choices"][0]["message"]
        assert msg["reasoning_content"] == "Let me think" and msg["tool_calls"][0]["function"]["name"] == "get_time"
        npu.replies = [[*thought, H, "get_time", C, '{"name":"get_time","args":{}}', E]]  # (tool_choice none: no call)
        msg = chat(client, "Time?", tools=[WEATHER, TIME], tool_choice="none").json()["choices"][0]["message"]
        ran = model.tokenizer.decode_bytes(npu.seq[:npu.position]).decode()  # (the fake's script goes on in a block)
        assert "tool_calls" not in msg and f"{H}get_time" not in ran and C not in ran, ran
        # a response format: the thought free, the value a text block
        rf = {"type": "json_schema", "json_schema": {"name": "o", "schema": {
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}
        npu.replies = [[*thought, H, TX, '{"ok":', " true}", E]]
        msg = chat(client, "Q", response_format=rf).json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": '{"ok": true}', "reasoning_content": "Let me think"}
        enum = {"type": "json_schema", "json_schema": {"name": "s", "schema": {"enum": ["yes", "no"]}}}
        npu.replies = [[*thought, H, TX, '"no"', E]]
        r = chat(client, "Q", response_format=enum, logprobs=True).json()["choices"][0]
        assert r["message"]["content"] == '"no"' and r["message"]["reasoning_content"] == "Let me think"
    with TestClient(app_of(engine, template=BLOCKS_TEMPLATE, reasoning_budget_message="Enough.")) as client:
        npu.replies = [[H, TH, "A", " B", " C", " D"], ["Yes", E]]
        msg = chat(client, "Q", reasoning_budget_tokens=2).json()["choices"][0]["message"]
        assert msg == {"role": "assistant", "content": "Yes", "reasoning_content": "A B\n\nEnough."}
        ran = model.tokenizer.decode_bytes(npu.seq[:npu.position]).decode()
        assert ran.endswith(f"{H}{TH}A B\n\nEnough.{E}{H}{TX}Yes{E}"), ran


def test_harmony() -> None:
    """A model that writes its turn as harmony messages (gpt-oss's): the analysis is the thought, the final message and
    a commentary note the content, a message to a function a call (streamed, its arguments as written); reasoning_format
    none leaves the thought in the content; no thought is the model's "low", other levels its own; a budget's end of a
    thought begins the final message, or any with tools; tool_choice and a response format hold the whole turn."""
    model, npu, engine = make(blocks=HARMONY)
    model.efforts, model.effort_levels = GptOssChat.efforts, GptOssChat.effort_levels
    ch, msg, end, con = HARMONY.channel, HARMONY.message, HARMONY.end, HARMONY.constrain
    start = [HARMONY.start, "assistant"]
    thought = [ch, "analysis", msg, "Let", " me", " think", end, *start]
    final = [ch, "final", msg, "The", " answer"]
    args = '{"city":"Paris"}'
    call = [ch, "commentary", " to=functions.", "get_weather", " ", con, "json", msg, args]
    for p in (*thought, *final, *call, "get_time", "{}", '{"ok":', " true}"):
        model.tokenizer.id(p)  # (the tokens structured output knows: those of its first request)
    with TestClient(app_of(engine, template=HARMONY_TEMPLATE)) as client:
        assert wait_ready(engine, 5)
        caps = client.get("/props").json()["chat_template_caps"]
        assert caps["reasoning_effort_levels"] == ["low", "medium", "high"] and caps["supports_tools"]
        assert not caps["supports_parallel_tool_calls"]
        npu.replies = [[*thought, *final]] * 2
        evs = events(chat(client, "Q", stream=True))
        assert deltas(evs, "reasoning_content") == "Let me think" and deltas(evs) == "The answer"
        assert chat(client, "Q", reasoning_effort="none").json()["choices"][0]["message"] == {
            "role": "assistant", "content": "The answer", "reasoning_content": "Let me think"}
        assert model.thought is False and model.variables["reasoning_effort"] == "low"
        for effort, level in (("minimal", "low"), ("high", "high"), ("xhigh", "high")):
            npu.replies = [[*final]]
            assert chat(client, "Q", reasoning_effort=effort).status_code == 200
            assert model.variables["reasoning_effort"] == level
        npu.replies = [[*thought, *final]]
        raw = chat(client, "Q", reasoning_format="none").json()["choices"][0]["message"]
        assert raw == {"role": "assistant", "content": f"{HARMONY.analysis}Let me think{end}The answer"}
        # a call after a note, streamed
        note = [ch, "commentary", msg, "On", " it.", end, *start]
        npu.replies = [[*thought, *note, *call]]
        evs = events(chat(client, "Weather?", tools=[WEATHER, TIME], stream=True))
        assert deltas(evs, "reasoning_content") == "Let me think" and deltas(evs) == "On it."
        (c,) = streamed_calls(evs)
        assert (c["name"], c["arguments"]) == ("get_weather", args)
        assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls"
        npu.replies = [[*thought, *call]]
        got = chat(client, "Time?", tools=[WEATHER, TIME], tool_choice="required").json()["choices"][0]
        assert got["finish_reason"] == "tool_calls" and got["message"]["reasoning_content"] == "Let me think"
        assert got["message"]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": args}
        npu.replies = [[*thought, *call]]  # (tool_choice none: no call)
        msg_ = chat(client, "Time?", tools=[WEATHER, TIME], tool_choice="none").json()["choices"][0]["message"]
        ran = model.tokenizer.decode_bytes(npu.seq[:npu.position]).decode()
        assert "tool_calls" not in msg_ and "to=functions." not in ran, ran
        rf = {"type": "json_schema", "json_schema": {"name": "o", "schema": {
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}
        npu.replies = [[*thought, ch, "final", msg, '{"ok":', " true}"]]
        msg_ = chat(client, "Q", response_format=rf).json()["choices"][0]["message"]
        assert msg_ == {"role": "assistant", "content": '{"ok": true}', "reasoning_content": "Let me think"}
    with TestClient(app_of(engine, template=HARMONY_TEMPLATE, reasoning_budget_message="Enough.")) as client:
        thinking = [ch, "analysis", msg, "A", " B", " C", " D"]
        for tools, after, forced in (([], ["Yes"], f"{end}{HARMONY.turn}{HARMONY.answer}"),
                                     ([WEATHER], [*final[:3], "Yes"], f"{end}{HARMONY.turn}{HARMONY.answer}")):
            npu.replies = [thinking, after]
            body = {"tools": tools} if tools else {}
            got = chat(client, "Q", reasoning_budget_tokens=2, **body).json()["choices"][0]["message"]
            assert got == {"role": "assistant", "content": "Yes", "reasoning_content": "A B\n\nEnough."}, got
            ran = model.tokenizer.decode_bytes(npu.seq[:npu.position]).decode()
            assert ran.endswith(f"{HARMONY.analysis}A B\n\nEnough.{forced}Yes"), ran


def test_harmony_continued() -> None:
    """A continued message of a harmony model with a grammar of the whole turn (tools, ``tool_choice`` none, a response
    format): the grammar goes on from the message's header, which the prompt holds; a call cannot be required of a
    continued final message. Stop strings match no header word, also after a forced end of a thought."""
    model, npu, engine = make(blocks=HARMONY)
    turn = model.chat

    def continued(messages: list[dict[str, object]], *, variables: dict[str, object] | None = None,
                  **kw: object) -> list[int]:
        """(``GptOssChat.chat_text``'s continuation: the turn's prompt, the message's header, its text so far)"""
        kind = (variables or {}).get("continue_final_message")
        if not kind:
            return turn(messages, variables=variables, **kw)
        last = messages[-1]
        text = HARMONY.analysis + str(last["reasoning_content"]) if kind == "reasoning_content" else \
            HARMONY.answer + str(last["content"])
        return turn(messages[:-1], variables=variables, **kw) + model.tokenizer.encode(text)

    model.chat = continued
    ch, msg, end, con = HARMONY.channel, HARMONY.message, HARMONY.end, HARMONY.constrain
    start = [HARMONY.start, "assistant"]
    rest = [" still", end, *start]
    final = [ch, "final", msg, "The", " answer"]
    args = '{"city":"Paris"}'
    call = [ch, "commentary", " to=functions.", "get_weather", " ", con, "json", msg, args]
    value = [ch, "final", msg, '{"ok":', " true}"]
    for p in (*rest, *final, *call, *value, ch, "analysis", "T", "{}", " more", " text"):
        model.tokenizer.id(p)
    rf = {"type": "json_schema", "json_schema": {"name": "o", "schema": {
        "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}
    q = {"role": "user", "content": "Q"}
    thought = {"role": "assistant", "content": "", "reasoning_content": "Hm"}
    text = {"role": "assistant", "content": "Par"}

    def ran() -> str:
        return model.tokenizer.decode_bytes(npu.seq[:npu.position]).decode()

    with TestClient(app_of(engine, template=HARMONY_TEMPLATE)) as client:
        assert wait_ready(engine, 5)
        for body, reply, content in [({"tools": [WEATHER]}, final, "The answer"),
                                     ({"tools": [WEATHER], "tool_choice": "none"}, final, "The answer"),
                                     ({"response_format": rf}, value, '{"ok": true}'),
                                     ({"tools": [WEATHER], "response_format": rf}, value, '{"ok": true}')]:
            npu.replies = [[*rest, *reply]]
            got = chat(client, [q, thought], continue_final_message=True, max_tokens=40, **body).json()["choices"][0]
            assert got["message"] == {"role": "assistant", "content": content, "reasoning_content": " still"}, body
            assert got["finish_reason"] == "stop" and ran().endswith(f"{HARMONY.analysis}Hm{''.join(rest + reply)}")
        npu.replies = [[*rest, *call]]
        got = chat(client, [q, thought], continue_final_message=True, max_tokens=40, tools=[WEATHER],
                   tool_choice="required").json()["choices"][0]
        assert got["finish_reason"] == "tool_calls" and got["message"]["reasoning_content"] == " still"
        assert got["message"]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": args}
        for body in ({"tools": [WEATHER]}, {"tools": [WEATHER], "continue_final_message": True},
                     {"tools": [WEATHER], "tool_choice": "none"}):
            npu.replies = [[" more", " text"]]
            got = chat(client, [q, text], max_tokens=40, **body).json()["choices"][0]
            assert got["message"] == {"role": "assistant", "content": " more text"}, body
            assert ran().endswith(f"{HARMONY.answer}Par more text"), ran()
        r = chat(client, [q, text], tools=[WEATHER], tool_choice="required")
        assert r.status_code == 400 and "cannot be required" in r.json()["error"]["message"]
        # stop strings
        for stop, content in ((["final", "assistant", "analysis"], "The answer"), ([" ans"], "The")):
            npu.replies = [[ch, "analysis", msg, "T", end, *start, *final]]
            got = chat(client, "Q", stop=stop).json()["choices"][0]["message"]
            assert got == {"role": "assistant", "content": content, "reasoning_content": "T"}, stop
        npu.replies = [[ch, "analysis", msg, "T", " text"], final[:]]
        got = chat(client, "Q", stop=["final", "assistant"], tools=[WEATHER], reasoning_budget_tokens=1,
                   reasoning_budget_message="").json()["choices"][0]["message"]
        assert got == {"role": "assistant", "content": "The answer", "reasoning_content": "T"}, (got, ran())


def test_preserve_reasoning() -> None:
    """The earlier answers' thoughts stay in the prompt (the templates' preserve_thinking) unless the server's option
    or a request's chat_template_kwargs (preserve_reasoning, llama-server's, or preserve_thinking) says otherwise."""
    model, _npu, engine = make(reasoning=QWEN)
    for options, kwargs, want in [({}, None, True), ({"preserve_reasoning": False}, None, False),
                                  ({}, {"preserve_reasoning": False}, False), ({}, {"preserve_thinking": False}, False),
                                  ({"preserve_reasoning": False}, {"preserve_thinking": True}, True),
                                  ({"chat_template_kwargs": {"preserve_reasoning": False}}, None, False),
                                  ({"chat_template_kwargs": {"preserve_reasoning": False}},
                                   {"preserve_thinking": True}, True)]:
        with TestClient(app_of(engine, **options)) as client:
            assert wait_ready(engine, 5)
            body = {"chat_template_kwargs": kwargs} if kwargs is not None else {}
            assert chat(client, "Hi", **body).status_code == 200
            assert model.preserved is want, (options, kwargs)
            client.post("/apply-template", json={"messages": [{"role": "user", "content": "Hi"}], **body})
            assert model.preserved is want, (options, kwargs)


def test_template_variables() -> None:
    """A request's chat_template_kwargs reach the template as its variables, over the server's (but enable_thinking
    and the preserve switches, which are the model's, and the conversation's own names). reasoning_effort, the
    server's --reasoning-effort or a request's field (as llama-server's; the Responses API's reasoning.effort):
    none turns the thought off, another level on and is the template's variable; a level from a request's field that
    the template refuses gives way to the server's, else the template's default; one in chat_template_kwargs fails."""
    model, _npu, engine = make(reasoning=QWEN)
    model.takes = ("xhigh", "medium", "low")
    hi = [{"role": "user", "content": "Hi"}]
    with TestClient(app_of(engine, chat_template_kwargs={"add_vision_id": True, "x": 1})) as client:
        assert wait_ready(engine, 5)
        kw = {"x": 2, "tools_in_user_message": False, "messages": [], "add_generation_prompt": False,
              "enable_thinking": True, "preserve_thinking": False}
        assert chat(client, "Hi", chat_template_kwargs=kw).status_code == 200
        assert model.variables == {"add_vision_id": True, "x": 2, "tools_in_user_message": False}
        assert model.thought is True and model.preserved is False and model.rendered[0] == hi
        assert chat(client, "Hi", reasoning_effort="low").status_code == 200
        assert model.variables == {"add_vision_id": True, "x": 1, "reasoning_effort": "low"} and model.thought is True
        assert chat(client, "Hi", reasoning_effort="none").status_code == 200
        assert "reasoning_effort" not in model.variables and model.thought is False
        assert chat(client, "Hi", reasoning_effort="low", chat_template_kwargs={"enable_thinking": False}).status_code \
            == 200 and model.thought is False  # (chat_template_kwargs over the field)
        assert chat(client, "Hi", reasoning_effort="high").status_code == 200
        assert "reasoning_effort" not in model.variables and model.thought is True
        r = chat(client, "Hi", chat_template_kwargs={"reasoning_effort": "high"})
        assert r.status_code == 400 and "Unexpected reasoning effort high" in r.json()["error"]["message"]
        for name in ("enable_thinking", "preserve_thinking"):  # (a string is no switch: "false" would turn it on)
            r = chat(client, "Hi", chat_template_kwargs={name: "false"})
            assert r.status_code == 400 and f"{name} takes true or false" in r.json()["error"]["message"]
        nulls = dict.fromkeys(("enable_thinking", "preserve_thinking", "preserve_reasoning"))  # (null: not given)
        for given, want in [({}, False), ({"reasoning_effort": "low"}, True)]:
            assert chat(client, "Hi", chat_template_kwargs=nulls, **given).status_code == 200
            assert (model.thought, model.preserved) == (want, True)
        client.post("/apply-template", json={"messages": hi, "reasoning_effort": "medium"})
        assert model.variables["reasoning_effort"] == "medium"
        assert client.post("/v1/responses", json={"input": "Hi", "reasoning": {"effort": "low"}}).status_code == 200
        assert model.variables["reasoning_effort"] == "low" and model.thought is True
    with TestClient(app_of(engine, reasoning_effort="medium")) as client:
        assert chat(client, "Hi").status_code == 200
        assert model.variables == {"reasoning_effort": "medium"} and model.thought is False  # (-rea off)
        assert chat(client, "Hi", reasoning_effort="high").status_code == 200
        assert model.variables == {"reasoning_effort": "medium"} and model.thought is True
        assert chat(client, "Hi", reasoning_effort="none").status_code == 200 and model.variables == {}
    with TestClient(app_of(engine, reasoning="on", chat_template_kwargs={"enable_thinking": False,
                                                                         "preserve_reasoning": False})) as client:
        assert chat(client, "Hi", chat_template_kwargs=nulls).status_code == 200
        assert (model.thought, model.preserved) == (False, False)  # (the server's)


def test_chat_template_option() -> None:
    """The server's chat template in place of the file's (--chat-template, ModelInfo's): /props reports it and the
    template's tool-call syntax, content parts and system messages are read from it."""
    model, _npu, engine = make()
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        assert client.get("/props").json()["chat_template_caps"]["supports_tools"] is False
    template = "{%- for m in messages %}{{ m.content if m.content is string else m.content|map(attribute='text')|" \
               "join }}{% endfor %}{# <tool_call> <function= <parameter= #}"
    with TestClient(app_of(engine, template=template)) as client:
        p = client.get("/props").json()
        assert p["chat_template"] == template and p["chat_template_caps"]["supports_tools"] is True
        parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        assert chat(client, [{"role": "user", "content": parts}]).status_code == 200
        assert model.rendered[0][0]["content"] == parts  # (the template joins the parts itself)


def test_stop_strings(fake: tuple) -> None:
    _model, npu, engine, client = fake
    npu.replies = [["Hello", " wor", "ld", " STO", "P", " more"], ["ST", "ART", " ok"]]
    body = chat(client, "Hi", stop="STOP").json()
    assert body["choices"][0]["message"]["content"] == "Hello world " and body["choices"][0]["finish_reason"] == "stop"
    assert npu.position == len(engine.cached) and engine.cached == npu.seq[:npu.position]
    evs = events(chat(client, "Hi", stream=True, stop=["STOP"]))
    assert deltas(evs) == "START ok"


def test_stop_strings_drafts() -> None:
    """A stop string inside a step of several tokens: the cache holds the tokens the step ran past it too."""
    _model, npu, engine = make(drafts=3)
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        npu.replies = [["Hello", " STO", "P", " more", " text", " end"]]
        body = chat(client, "Hi", stop="STOP").json()
        assert body["choices"][0]["message"]["content"] == "Hello "
        assert npu.position == len(engine.cached) and engine.cached == npu.seq[:npu.position]


# ----------------------------------------------------------------------
# Tool calls
# ----------------------------------------------------------------------

@pytest.fixture
def tooled() -> Iterator[tuple[FakeModel, FakeNpu, Engine, TestClient]]:
    model, npu, engine = make(reasoning=QWEN)
    with TestClient(app_of(engine, template=TOOLS_TEMPLATE)) as client:
        assert wait_ready(engine, 5)
        yield model, npu, engine, client


def streamed_calls(evs: list[object]) -> list[dict[str, object]]:
    """The tool calls of a stream's deltas, joined as clients join them."""
    calls: dict[int, dict[str, object]] = {}
    for e in evs:
        if not isinstance(e, dict) or not e.get("choices"):
            continue
        for d in e["choices"][0]["delta"].get("tool_calls") or []:
            if "id" in d:
                assert d["index"] not in calls and d["type"] == "function" and d["function"]["name"]
                calls[d["index"]] = {"id": d["id"], "name": d["function"]["name"], "arguments": ""}
            else:
                assert set(d) == {"index", "function"} and set(d["function"]) == {"arguments"}
            calls[d["index"]]["arguments"] += d["function"]["arguments"]
    return [calls[i] for i in sorted(calls)]


def test_tool_calls(tooled: tuple) -> None:
    """A call after content and thoughts, streamed and whole; the tools reach the template."""
    model, npu, _engine, client = tooled
    reply = ["Checking", " the", " sky", "\n", "</think>", "\n\n", "Let", " me", " look.", "\n\n"] + \
        call_pieces("get_weather", city="Paris", days="3")
    npu.replies = [reply, reply]
    body = {"tools": [WEATHER, TIME], "chat_template_kwargs": {"enable_thinking": True}}
    r = chat(client, "Weather?", **body).json()
    msg = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["content"] == "Let me look." and msg["reasoning_content"] == "Checking the sky"
    (call,) = msg["tool_calls"]
    assert call["type"] == "function" and call["id"].startswith("call_")
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris", "days": 3}'}
    assert [t["function"]["name"] for t in model.rendered[1]] == ["get_weather", "get_time"]
    assert model.rendered[1][1]["function"] == {"name": "get_time", "description": "",
                                                 "parameters": {"type": "object", "properties": {}}}
    evs = events(chat(client, "Weather?", stream=True, **body))
    assert deltas(evs) == "Let me look." and deltas(evs, "reasoning_content") == "Checking the sky"
    (c,) = streamed_calls(evs)
    assert (c["name"], json.loads(c["arguments"])) == ("get_weather", {"city": "Paris", "days": 3})
    assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_spelled_markers(tooled: tuple) -> None:
    """Markers that the model spells (other tokens: it quotes them) are text, its markers' own tokens are markers
    (``Model.marks``, llama.cpp's token-aware parsing): the thought goes on past a spelled </think> and <tool_call>,
    the answer keeps them, and only the call that its tokens open is a call; no mark is sent."""
    _model, npu, _engine, client = tooled
    reply = ["Quote", " ", *"</think>", " and", " ", "<tool", "_call>", "\n", "</think>", "\n\n", "Say", " ",
             *"<tool_call>\n<function=get_time>\n</function>\n</tool_call>", "\n\n"] + call_pieces("get_weather", city="Rome")
    npu.replies = [reply, reply, reply]
    body = {"tools": [WEATHER, TIME], "chat_template_kwargs": {"enable_thinking": True}}
    said = "Say <tool_call>\n<function=get_time>\n</function>\n</tool_call>"
    msg = chat(client, "Q", **body).json()["choices"][0]["message"]
    assert msg["reasoning_content"] == "Quote </think> and <tool_call>" and msg["content"] == said
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in msg["tool_calls"]] == \
        [("get_weather", '{"city": "Rome"}')]
    evs = events(chat(client, "Q", stream=True, **body))
    assert deltas(evs, "reasoning_content") == "Quote </think> and <tool_call>" and deltas(evs) == said
    assert [c["name"] for c in streamed_calls(evs)] == ["get_weather"]
    raw = chat(client, "Q", reasoning_format="none", **body).json()["choices"][0]["message"]
    assert raw["content"] == "Quote </think> and <tool_call>\n</think>\n\n" + said


def test_tool_call_cut(tooled: tuple) -> None:
    """A call that max_tokens cut: finish_reason length, nothing of its text in the content, no complete call in the
    whole answer."""
    _model, npu, _engine, client = tooled
    reply = ["Look", ".", "\n\n", *call_pieces("get_weather", city="Oslo")]
    npu.replies = [reply] * 2
    c = chat(client, "Q", tools=[WEATHER], max_tokens=30).json()["choices"][0]
    assert c["finish_reason"] == "length" and c["message"]["content"] == "Look." and not c["message"].get("tool_calls")
    evs = events(chat(client, "Q", tools=[WEATHER], max_tokens=10, stream=True))
    assert deltas(evs) == "Look." and streamed_calls(evs) == []


def test_lenient_requests(fake: tuple) -> None:
    """What clients send beside the API: ``tool_calls`` null or empty, half a surrogate pair, ``repetition_penalty``,
    reasoning_effort ``off``, a body whose content type is a form's or a text's."""
    model, npu, engine, client = fake
    npu.replies = [["Fine"]] * 20
    turns = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "tool_calls": []},
             {"role": "assistant", "content": "B", "tool_calls": None}, {"role": "user", "content": "Go on."}]
    assert chat(client, turns).status_code == 200 and not any("tool_calls" in m for m in model.rendered[0])
    body = '{"messages": [{"role": "user", "content": "cut \\ud83d here"}], "repetition_penalty": 1.5}'
    for kind in ("application/json", "application/x-www-form-urlencoded", "text/plain", None):
        r = client.post("/v1/chat/completions", content=body, headers={} if kind is None else {"Content-Type": kind})
        assert r.status_code == 200 and model.rendered[0][0]["content"] == "cut \ufffd here", (kind, r.text)
    assert client.post("/completion", content='{"prompt": "a \\udc00", "n_predict": 1}').status_code == 200
    r = chat(client, "Q", repetition_penalty=0)
    assert r.status_code == 400 and "repeat_penalty" in r.json()["error"]["message"]
    assert chat(client, "Q", reasoning_effort="off").status_code == 200 and model.thought is False
    with TestClient(app_of(engine, cors_origins=["http://localhost"])) as strict:  # (a page elsewhere cannot send one)
        assert strict.post("/v1/chat/completions", content=body, headers={"Content-Type": "text/plain"}).status_code == 400


def test_tool_calls_parallel(tooled: tuple) -> None:
    """Two calls in one answer, or the first alone (parallel_tool_calls false: the generation ends after it)."""
    _model, npu, _engine, client = tooled
    reply = call_pieces("get_weather", city="Oslo") + ["\n"] + call_pieces("get_time") + ["\n", "Extra"]
    npu.replies = [reply, reply]
    msg = chat(client, "Q", tools=[WEATHER, TIME]).json()["choices"][0]["message"]
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in msg["tool_calls"]] == \
        [("get_weather", '{"city": "Oslo"}'), ("get_time", "{}")]
    assert msg["content"] == "Extra"
    r = chat(client, "Q", tools=[WEATHER, TIME], parallel_tool_calls=False).json()
    assert [c["function"]["name"] for c in r["choices"][0]["message"]["tool_calls"]] == ["get_weather"]
    assert r["choices"][0]["message"]["content"] is None and r["usage"]["completion_tokens"] < len(reply)


def test_tool_calls_single() -> None:
    """A template that refuses a message of several calls (Llama 3's): one call an answer unless the request says
    otherwise, so that the client can send it back."""
    refuses = "{% for m in messages %}{% if m.tool_calls is defined and m.tool_calls|length != 1 %}" \
        "{{ raise_exception('single tool-calls only') }}{% endif %}{% endfor %}"
    calls = "{% for m in messages %}{% for c in m.tool_calls or [] %}{{ c.function.name }}{% endfor %}{% endfor %}"
    first = "{{ (messages|selectattr('tool_calls', 'defined')|map(attribute='tool_calls.0.function.name')|join) }}"
    assert parallel_calls(calls) and not parallel_calls(refuses + calls) and not parallel_calls(first)
    assert parallel_calls("{{ raise_exception('no') }}") and parallel_calls("")  # (nothing known: any number)
    _model, npu, engine = make(reasoning=QWEN)
    with TestClient(app_of(engine, template=TOOLS_TEMPLATE + refuses + calls)) as client:
        assert wait_ready(engine, 5)
        assert client.get("/props").json()["chat_template_caps"]["supports_parallel_tool_calls"] is False
        for given, n in [({}, 1), ({"parallel_tool_calls": None}, 1), ({"parallel_tool_calls": True}, 2)]:
            npu.replies = [call_pieces("get_weather", city="Oslo") + ["\n"] + call_pieces("get_time")]
            msg = chat(client, "Q", tools=[WEATHER, TIME], **given).json()["choices"][0]["message"]
            assert len(msg["tool_calls"]) == n, given


def test_tool_choice(tooled: tuple) -> None:
    """none: the call's opener is never sampled (no call text in the content); required and a named function: the
    call's opener is forced at the answer's start, or the call grammar holds the answer to the call after the thought
    (a model that would write text writes the call: greedy, the lowest allowed token when none of
    the model's preferred tokens is allowed)."""
    model, npu, engine, client = tooled
    npu.replies = [call_pieces("get_time")]
    msg = chat(client, "Q", tools=[TIME], tool_choice="none").json()["choices"][0]["message"]
    assert "tool_calls" not in msg and "<tool_call>" not in msg["content"]
    assert model.rendered[1] is not None  # (the tools stay in the prompt)
    npu.replies = [rest_of("<tool_call>\n<function=", "get_time")]
    r = chat(client, "Q", tools=[WEATHER, TIME], tool_choice="required").json()
    assert [c["function"]["name"] for c in r["choices"][0]["message"]["tool_calls"]] == ["get_time"]
    assert ("<|assistant|><think>\n\n</think>\n\n<tool_call>\n<function=get_time>\n</function>"
            in model.tokenizer.decode_bytes(npu.seq).decode())
    named = {"type": "function", "function": {"name": "get_weather"}}
    npu.replies = [["Need", " Oslo", "</think>", "\n", "\n", *call_pieces("get_weather", city="Oslo")]]
    r = chat(client, "Q", tools=[WEATHER, TIME], tool_choice=named, chat_template_kwargs={"enable_thinking": True})
    msg = r.json()["choices"][0]["message"]
    assert msg["reasoning_content"] == "Need Oslo" and msg["content"] is None
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in msg["tool_calls"]] == \
        [("get_weather", '{"city": "Oslo"}')]
    assert "Need Oslo</think>\n\n<tool_call>\n<function=get_weather>\n" in model.tokenizer.decode_bytes(npu.seq).decode()
    assert engine.cached == npu.seq[:npu.position]
    npu.replies = [["Need", "</think>", "No", " call"]]  # (text after the thought: the grammar writes the call)
    r = chat(client, "Q", tools=[WEATHER, TIME], tool_choice={"type": "function", "function": {"name": "get_time"}},
             chat_template_kwargs={"enable_thinking": True}, temperature=0).json()
    msg = r["choices"][0]["message"]
    assert msg["content"] is None and [c["function"]["name"] for c in msg["tool_calls"]] == ["get_time"]
    assert "No call" not in model.tokenizer.decode_bytes(npu.seq).decode()
    npu.replies = [rest_of("<tool_call>\n<function=get_time>\n", "get_time") + ["\n"] +
                   call_pieces("get_weather", city="X")]  # (a named call alone)
    r = chat(client, "Q", tools=[WEATHER, TIME], tool_choice={"type": "function", "function": {"name": "get_time"}})
    assert [c["function"]["name"] for c in r.json()["choices"][0]["message"]["tool_calls"]] == ["get_time"]


def test_prompt_hints(tooled: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool_choice that takes tools away is said to the model at the end of the last message, a question or a tool's
    result (text or parts), and not where a call is forced, nothing is taken away, or the hints are off (the request's
    prompt_hints over the server's); the tokens before the hint are those of the prompt without it."""
    model, npu, _engine, client = tooled
    tools = [WEATHER, TIME]
    only = {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [
        {"type": "function", "function": {"name": "get_time"}}]}}
    both = {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": tools}}

    def last(content: str | list[dict], **body: object) -> str:
        npu.replies = [["ok"]]
        r = chat(client, content, tools=tools, **body)
        assert r.status_code == 200, r.text
        assert r.json()["usage"]["prompt_tokens"] == client.post("/v1/chat/completions/input_tokens", json={
            "messages": [{"role": "user", "content": content}] if isinstance(content, str) else content,
            "tools": tools, **body}).json()["input_tokens"]
        return str(model.rendered[0][-1]["content"])

    plain = last("Time?")
    assert plain == "Time?" == last("Time?", tool_choice=both) == last("Time?", tool_choice="none", prompt_hints=False)
    assert last("Time?", tool_choice="none").startswith("Time?\n\nTool calls are disabled for this answer.")
    assert last("Time?", tool_choice=only).startswith("Time?\n\nOnly these tools can be called in this answer: get_time.")
    turns = [{"role": "user", "content": "Time?"},
             {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {
                 "name": "get_time", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "12:00"}]}]
    said = last(turns, tool_choice="none")
    assert said.startswith("12:00\n") and "Tool calls are disabled for this answer." in said
    assert model.rendered[0][0]["content"] == "Time?"
    # (a list of parts: the hint in the last text's own; Gemma's template strips each part)
    part = {"type": "text", "text": "Time?"}
    assert hinted([Message(role="user", content=[part])], "No.")[0].content == [{"type": "text", "text": "Time?\n\nNo."}]
    image = {"type": "image_url", "image_url": {"url": "x"}}
    assert hinted([Message(role="user", content=[image])], "No.")[0].content == [image, {"type": "text",
                                                                                          "text": "\n\nNo."}]
    assert part == {"type": "text", "text": "Time?"}
    npu.replies = [rest_of("<tool_call>\n<function=get_time>\n", "get_time")]
    chat(client, "Time?", tools=tools, tool_choice={"type": "function", "function": {"name": "get_time"}})
    assert model.rendered[0][-1]["content"] == "Time?"


def test_tool_choice_own_thought() -> None:
    """A model that opens its thought itself (Gemma): required, its call after the thought, or at once when it does
    not think (its thought's opener allowed beside the call's)."""
    model, npu, engine = make(reasoning=GEMMA)
    with TestClient(app_of(engine, template=TOOLS_TEMPLATE)) as client:
        assert wait_ready(engine, 5)
        body = {"tools": [WEATHER], "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": True}}
        npu.replies = [["<|channel>thought", "\n", "Hmm", "<channel|>", *call_pieces("get_weather", city="Rome")]]
        msg = chat(client, "Q", **body).json()["choices"][0]["message"]
        assert msg["reasoning_content"] == "Hmm" and msg["content"] is None
        assert [c["function"]["arguments"] for c in msg["tool_calls"]] == ['{"city": "Rome"}']
        assert "Hmm<channel|><tool_call>\n<function=get_weather>" in model.tokenizer.decode_bytes(npu.seq).decode()
        npu.replies = [call_pieces("get_weather", city="Rome")]
        msg = chat(client, "Q", **body).json()["choices"][0]["message"]
        assert msg["content"] is None and [c["function"]["name"] for c in msg["tool_calls"]] == ["get_weather"]
        assert engine.cached == npu.seq[:npu.position]


def test_tool_call_names(tooled: tuple) -> None:
    """A call's name is one of the functions' and its arguments their schema's: where the model writes another name
    (greedy: the lowest allowed tokens), a function's call, whole, wins."""
    _model, npu, _engine, client = tooled
    npu.replies = [list("none>\n</function>\n") + ["</tool_call>"]]  # (after the forced "<tool_call>\n<function=")
    r = chat(client, "Hi!", tools=[WEATHER, TIME], tool_choice="required", temperature=0).json()
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in r["choices"][0]["message"]["tool_calls"]] == \
        [("get_time", "{}")]
    npu.replies = [[*"Sure.\n\n", *call_pieces("lookup", city="Oslo")]]  # (its call alone: the rest dropped)
    msg = chat(client, "Hi!", tools=[WEATHER, TIME], temperature=0, parallel_tool_calls=False).json()
    msg = msg["choices"][0]["message"]
    assert msg["content"] == "Sure." and [(c["function"]["name"], c["function"]["arguments"])
                                          for c in msg["tool_calls"]] == [("get_time", "{}")]


def test_tool_calls_drafts() -> None:
    """Steps of several tokens (a drafter): the end after a call waits for a step's end, so the cache holds exactly
    the tokens of the answer."""
    _model, npu, engine = make(reasoning=QWEN, drafts=3)
    with TestClient(app_of(engine, template=TOOLS_TEMPLATE)) as client:
        assert wait_ready(engine, 5)
        npu.replies = [["Need", " Oslo", "</think>", "\n\n", *call_pieces("get_weather", city="Oslo")]]
        r = chat(client, "Q", tools=[WEATHER], tool_choice={"type": "function", "function": {"name": "get_weather"}},
                 chat_template_kwargs={"enable_thinking": True}).json()
        msg = r["choices"][0]["message"]
        assert msg["reasoning_content"] == "Need Oslo" and msg["content"] is None
        assert [c["function"]["arguments"] for c in msg["tool_calls"]] == ['{"city": "Oslo"}']
        assert engine.cached == npu.seq[:npu.position] and npu.position == len(engine.cached)
        reply = call_pieces("get_time") + ["\n"] + call_pieces("get_weather", city="X")
        npu.replies = [reply]
        r = chat(client, "Q", tools=[WEATHER, TIME], parallel_tool_calls=False).json()
        assert [c["function"]["name"] for c in r["choices"][0]["message"]["tool_calls"]] == ["get_time"]
        assert engine.cached == npu.seq[:npu.position] and npu.position == len(engine.cached)


def test_tool_messages(tooled: tuple) -> None:
    """A conversation with calls and their results: arguments as objects for the template."""
    model, npu, _engine, client = tooled
    messages = [{"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                                      "arguments": '{"city": "Paris"}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}]
    npu.replies = [["Sunny", " in", " Paris."]]
    msg = chat(client, messages, tools=[WEATHER]).json()["choices"][0]["message"]
    assert msg == {"role": "assistant", "content": "Sunny in Paris."}
    rendered = model.rendered[0]
    assert rendered[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert rendered[2] == {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}
    prompt = client.post("/apply-template", json={"messages": messages, "tools": [WEATHER]}).json()["prompt"]
    assert 'call get_weather {"city": "Paris"}' in prompt and "tools: get_weather" in prompt


def test_content_parts() -> None:
    """A message's text parts go to a template that renders lists as a list (Qwen's, Gemma's), else joined by
    newlines."""
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    listing = "{% for m in messages %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endfor %}"
    for template, want in [(listing, parts), (TEMPLATE, "a\nb")]:
        model, _npu, engine = make()
        with TestClient(app_of(engine, template=template)) as client:
            assert chat(client, [{"role": "user", "content": parts}]).status_code == 200
            assert model.rendered[0][0]["content"] == want


def test_tool_errors(tooled: tuple, fake: tuple) -> None:
    client = tooled[3]
    bad = [({"tools": [{"type": "function", "function": {"description": "no name"}}]}, "a tool must be"),
           ({"tools": [WEATHER], "tool_choice": "any"}, "tool_choice"),
           ({"tools": [WEATHER], "tool_choice": {"type": "function", "function": {"name": "nope"}}}, "not one of"),
           ({"tool_choice": "required"}, "without tools")]
    for body, says in bad:
        r = chat(client, "Q", **body)
        assert r.status_code == 400 and says in r.json()["error"]["message"], body
    r = chat(client, [{"role": "user", "content": "Q"}, {"role": "assistant", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{oops"}}]}], tools=[WEATHER])
    assert r.status_code == 400 and "not JSON" in r.json()["error"]["message"]
    fake[1].replies = [call_pieces("get_weather", city="X")]  # (a template without tools: they are ignored)
    msg = chat(fake[3], "Q", tools=[WEATHER]).json()["choices"][0]["message"]
    assert "tool_calls" not in msg and msg["content"].startswith("<tool_call>") and fake[0].rendered[1] is None
    r = chat(fake[3], "Q", tools=[WEATHER], tool_choice="required")
    assert r.status_code == 400 and "takes no tools" in r.json()["error"]["message"]
    assert fake[3].get("/props").json()["chat_template_caps"]["supports_tools"] is False
    assert client.get("/props").json()["chat_template_caps"] == {
        "supports_tools": True, "supports_tool_calls": True, "supports_parallel_tool_calls": True,
        "supports_preserve_reasoning": False, "supports_typed_content": False, "supports_reasoning_effort": False,
        "reasoning_effort_levels": []}


def test_tool_calls_openai_client() -> None:
    """The openai package's stream of a call."""
    _model, npu, engine = make(reasoning=QWEN)
    with live(engine, template=TOOLS_TEMPLATE) as url:
        client = openai.OpenAI(base_url=f"{url}/v1", api_key="none")
        npu.replies = [call_pieces("get_weather", city="Rome", days="2")] * 2
        args = {"model": "fake", "messages": [{"role": "user", "content": "Rome?"}], "tools": [WEATHER]}
        calls: dict[int, dict[str, str]] = {}
        finish = None
        for c in client.chat.completions.create(**args, stream=True):
            for d in (c.choices[0].delta.tool_calls or []) if c.choices else []:
                e = calls.setdefault(d.index, {"name": "", "arguments": ""})
                e["name"] += d.function.name or ""
                e["arguments"] += d.function.arguments or ""
            finish = c.choices[0].finish_reason if c.choices else finish
        assert finish == "tool_calls" and calls == {0: {"name": "get_weather", "arguments": '{"city": "Rome", "days": 2}'}}
        r = client.chat.completions.create(**args)
        assert r.choices[0].message.tool_calls[0].function.name == "get_weather"


# ----------------------------------------------------------------------
# The prompt cache
# ----------------------------------------------------------------------


def test_prompt_cache(fake: tuple) -> None:
    model, npu, _engine, client = fake
    turn1 = [{"role": "user", "content": "one two three four five six seven"}]
    npu.replies = [["Reply", " one"], ["Reply", " two"], ["x"], ["y"]]
    b1 = chat(client, turn1).json()
    assert b1["timings"]["cache_n"] == 0
    turn2 = turn1 + [{"role": "assistant", "content": "Reply one"}, {"role": "user", "content": "more"}]
    b2 = chat(client, turn2).json()
    ids2 = model.chat(turn2)
    kept = len(model.chat(turn1)) + 2  # (the reply's tokens ran; its end-of-sequence token did not)
    assert b2["timings"]["cache_n"] == kept and not [c for c in npu.calls if c[0] == "rewind"]
    assert b2["timings"]["prompt_n"] == len(ids2) - kept and b2["usage"]["prompt_tokens_details"]["cached_tokens"] == kept
    assert npu.seq[:len(ids2)] == ids2
    # another answer to it: the multiple of the group below its last token (which runs again)
    b3 = chat(client, turn2).json()
    n = len(ids2) - 1 - (len(ids2) - 1) % npu.group
    assert npu.calls[-1 - [c[0] for c in reversed(npu.calls)].index("rewind")] == ("rewind", n, n)
    assert b3["timings"]["cache_n"] == n and b3["timings"]["prompt_n"] == len(ids2) - n
    # without the cache
    b4 = chat(client, turn2, cache_prompt=False).json()
    assert b4["timings"]["cache_n"] == 0 and ("restore", 0, False) in npu.calls[-3:]


def _image(data: bytes) -> dict[str, object]:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


def test_images() -> None:
    """image_url parts (data URIs) reach the model's chat as image parts, on the NPU worker (the encoder's dispatches
    between jobs); the prompt cache tells images apart by their rows; vision in /props and /v1/models."""
    model, _npu, engine = make(vision=True)
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        turn1 = [{"role": "user", "content": [{"type": "text", "text": "look"}, _image(b"cat" * 8),
                                              {"type": "text", "text": "what is it"}]}]
        b1 = chat(client, turn1).json()
        assert b1["timings"]["cache_n"] == 0 and model.threads == ["artlite-npu"]
        turn2 = turn1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]
        b2 = chat(client, turn2).json()
        assert b2["timings"]["cache_n"] >= 8  # (past the image)
        other = [{"role": "user", "content": [{"type": "text", "text": "look"}, _image(b"dog" * 8),
                                              {"type": "text", "text": "what is it"}]}]
        b3 = chat(client, other).json()
        assert b3["timings"]["cache_n"] <= 3 and len(model.threads) == 3  # (the image's rows differ: cut before it)
        assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]}).status_code == 400
        p = client.get("/props").json()
        assert p["modalities"]["vision"] is True
        m = client.get("/v1/models").json()
        assert "multimodal" in m["models"][0]["capabilities"] and "image" in m["data"][0]["architecture"]["input_modalities"]
        prompt = client.post("/apply-template", json={"messages": turn1}).json()["prompt"]
        assert prompt == f"<s><|user|>look\n{MEDIA_MARKER}\nwhat is it<|assistant|>"


def test_videos() -> None:
    """input_video parts (llama-server's: data, base64 or a data URL) and video_url ones reach the model's chat as video
    parts on the NPU worker; video in /props and /v1/models; a model without video input refuses them."""
    clip = b"mp4" * 8
    parts = [{"type": "input_video", "input_video": {"data": base64.b64encode(clip).decode()}},
             {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(clip).decode()}}]
    model, _npu, engine = make(vision=True)
    model.__class__ = FakeVideo
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        for part in parts:
            b = chat(client, [{"role": "user", "content": [part, {"type": "text", "text": "what happens"}]}])
            assert b.status_code == 200
            video = next(p for p in model.rendered[0][0]["content"] if p["type"] == "video")
            assert video["video"] == clip
        assert model.threads == ["artlite-npu"] * 2
        bad = {"type": "input_video", "input_video": {"data": "not base64!"}}
        assert chat(client, [{"role": "user", "content": [bad]}]).status_code == 400
        assert client.get("/props").json()["modalities"]["video"] is True
        m = client.get("/v1/models").json()
        assert m["data"][0]["architecture"]["input_modalities"] == ["text", "image", "video"]
        prompt = client.post("/apply-template", json={"messages": [{"role": "user", "content": [parts[0]]}]}).json()
        assert MEDIA_MARKER in prompt["prompt"]
    model, _npu, engine = make(vision=True)
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        r = chat(client, [{"role": "user", "content": [parts[0]]}])
        assert r.status_code == 400 and "images (image_url)" in r.json()["error"]["message"]
        assert client.get("/props").json()["modalities"]["video"] is False


def test_images_refused(fake: tuple) -> None:
    """A model without a vision encoder refuses the images of the last user message, in the words by which Claude Code
    knows that it must leave them out; one before it (a tool that read a picture) is a line in its place."""
    model, npu, engine, client = fake
    ask = {"role": "user", "content": [_image(b"x"), {"type": "text", "text": "hi"}]}
    r = chat(client, [ask])
    assert r.status_code == 400 and r.json()["error"]["message"] == "fake does not support image input."
    with TestClient(app_of(engine, alias="John's  model")) as spaced:
        assert chat(spaced, [ask]).json()["error"]["message"] == "John-s-model does not support image input."
    npu.replies = [["Fine"]] * 2
    assert chat(client, [ask, {"role": "assistant", "content": "I cannot."}, {"role": "user", "content": "Go on."}]
                ).status_code == 200
    assert model.rendered[0][0]["content"] == f"{NO_IMAGE}\nhi"
    assert chat(client, [{"role": "user", "content": "Read it."}, {"role": "tool", "tool_call_id": "c", "content": [
        _image(b"x")]}]).status_code == 200
    assert model.rendered[0][1]["content"] == NO_IMAGE


def test_audio() -> None:
    """A model with a speech encoder: input_audio parts and audio_url data URIs in chat (the encoder on the NPU
    worker), /v1/audio/transcriptions (json, text, a stream: llama-server's shapes; the model's ASR prompt, no
    thought; verbose_json / diarized_json: the transcript's words and segments), the openai client's transcriptions;
    audio in /props and /v1/models; audio output refused."""
    from models.audio import wav_bytes

    model, npu, engine = make(audio=True)
    clip = wav_bytes(np.linspace(-0.5, 0.5, 1600))
    data = base64.b64encode(clip).decode()
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        b = chat(client, [{"role": "user", "content": [
            {"type": "text", "text": "hear"}, {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}]}])
        assert b.status_code == 200 and model.threads == ["artlite-npu"]
        b = chat(client, [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + data}}]}])
        assert b.status_code == 200 and len(model.threads) == 2
        r = chat(client, [{"role": "user", "content": [_image(b"x")]}])
        assert r.status_code == 400 and "does not support image input" in r.json()["error"]["message"]
        assert chat(client, "hi", modalities=["text", "audio"]).status_code == 501
        npu.replies = [["hello", " world"]]
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", clip, "audio/wav")},
                        data={"language": "de", "model": "fake"})
        j = r.json()
        assert r.status_code == 200 and j["type"] == "transcript.text.done" and j["text"] == "hello world"
        assert j["usage"]["output_tokens"] == 3 and j["usage"]["type"] == "tokens" and model.thought is False
        system = model.rendered[0][0]
        assert system["role"] == "system" and "German" in str(system["content"])
        npu.replies = [["hi"]]
        r = client.post("/audio/transcriptions", files={"file": ("a.wav", clip)}, data={"response_format": "text"})
        assert r.status_code == 200 and r.text == "hi"
        npu.replies = [["a", " b"]]
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", clip)}, data={"stream": "true"})
        evs = [e for e in events(r) if isinstance(e, dict)]
        assert [e["delta"] for e in evs if e["type"] == "transcript.text.delta"] == ["a", " b"]
        assert evs[-1]["type"] == "transcript.text.done" and evs[-1]["text"] == "a b"
        npu.replies = [["[0.5][S01]", " hi", "[1.5]"]]  # (a transcript of segments: ``Model.transcript``)
        model.transcript = lambda text: ("hi", [{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "hi"}])
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", clip)},
                        data={"response_format": "diarized_json", "prompt": "names"})
        j = r.json()
        assert r.status_code == 200 and (j["task"], j["duration"], j["text"]) == ("transcribe", 0.1, "hi")
        assert j["segments"] == [{"id": 0, "start": 0.5, "end": 1.5, "speaker": "S01", "text": "hi"}]
        assert j["usage"]["output_tokens"] == 4 and model.rendered[0][1]["content"][0] == {"type": "text", "text": "names"}
        del model.transcript
        npu.replies = [["plain"]]
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", clip)}, data={"response_format": "verbose_json"})
        assert r.json()["text"] == "plain" and r.json()["segments"] == []
        for data, what in (({"response_format": "srt"}, "response_format"),
                           ({"response_format": "verbose_json", "stream": "true"}, "does not stream")):
            r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", clip)}, data=data)
            assert r.status_code == 400 and what in r.json()["error"]["message"]
        assert client.post("/v1/audio/transcriptions", data={"language": "en"}).status_code == 400
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"not audio")})
        assert r.status_code == 400 and "decode" in r.json()["error"]["message"]
        p = client.get("/props").json()
        assert p["modalities"]["audio"] is True and p["modalities"]["vision"] is False
        m = client.get("/v1/models").json()
        assert m["data"][0]["architecture"]["input_modalities"] == ["text", "audio"]
    with live(engine) as url:
        npu.replies = [["via", " openai"]]
        c = openai.OpenAI(base_url=f"{url}/v1", api_key="none")
        t = c.audio.transcriptions.create(model="fake", file=("a.wav", clip), language="en")
        assert t.text == "via openai"


def test_realtime(monkeypatch: pytest.MonkeyPatch, fake: tuple) -> None:
    """/v1/realtime?intent=transcription (llama-server's live transcription events) over ``LiveAsr``'s steps on the
    worker; a model without live ASR, a session without the intent: an error event, closed."""
    monkeypatch.setattr("models.lfm3a.live.LiveAsr", FakeLive)
    _model, _npu, engine = make(audio=True)
    pcm = base64.b64encode((np.full(1600, 0.25) * 32768).astype("<i2").tobytes()).decode()
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            ev = ws.receive_json()
            assert ev["type"] == "session.created" and ev["session"]["audio"]["input"]["format"]["rate"] == 16000
            ws.send_json({"type": "session.update", "session": {"type": "transcription"}})
            assert ws.receive_json()["type"] == "session.updated"
            ws.send_json({"type": "input_audio_buffer.append", "audio": pcm})
            ev = ws.receive_json()
            assert ev["type"] == "conversation.item.input_audio_transcription.delta" and ev["delta"] == "[1600 0.25]"
            item = ev["item_id"]
            ws.send_json({"type": "input_audio_buffer.commit"})
            evs = [ws.receive_json() for _ in range(3)]
            assert [e["type"] for e in evs] == ["input_audio_buffer.committed",
                                                "conversation.item.input_audio_transcription.delta",
                                                "conversation.item.input_audio_transcription.completed"]
            assert evs[0]["item_id"] == item and evs[2]["transcript"] == "[1600 0.25]|"
            ws.send_json({"type": "nonsense"})
            assert ws.receive_json()["type"] == "error"
            ws.send_json({"type": "input_audio_buffer.commit", "final": True})
            evs = [ws.receive_json() for _ in range(2)]
            assert evs[1]["type"] == "conversation.item.input_audio_transcription.completed"
            assert evs[1]["transcript"] == "." and evs[1]["item_id"] != item
        assert FakeLive.threads and set(FakeLive.threads) == {"artlite-npu"}
    client = fake[3]  # (a model without live ASR)
    with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
        ev = ws.receive_json()
        assert ev["type"] == "error" and "does not support" in ev["error"]["message"]


def test_live_hold() -> None:
    """``Engine.hold`` / ``ran`` around a live stream's chunks: the device's own sequence runs nothing again; after a
    request displaced it, the prompt cache's copy (a sequence of more than MIN_SAVE positions) comes back."""
    model, npu, engine = make(audio=True, capacity=4096, exact=True)
    assert wait_ready(engine, 5)
    words = model.tokenizer.encode(" ".join(f"w{i % 50}" for i in range(700)))

    def chunk(prev: list[int], seq: list[int]) -> None:  # (seq: prev and the chunk's tokens)
        npu.forward(seq[engine.hold(seq):])
        engine.ran(seq)

    run = lambda f: engine.live(f).result(10)
    run(lambda: chunk([], words[:600]))
    n = len(npu.calls)
    run(lambda: chunk(words[:600], words[:650]))
    assert npu.calls[n:] == [("forward", 50)] and npu.seq == words[:650]
    with TestClient(app_of(engine)) as client:
        assert chat(client, "something else").status_code == 200
    n = len(npu.calls)
    run(lambda: chunk(words[:650], words[:700]))
    assert npu.calls[n:][-1] == ("forward", 50) and not any(c[0] == "prompt" for c in npu.calls[n:])
    assert npu.seq == words[:700]


def test_audio_refused(fake: tuple) -> None:
    """A model without a speech encoder refuses audio parts and transcriptions."""
    client = fake[3]
    r = chat(client, [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA=="}}]}])
    assert r.status_code == 400 and "text only" in r.json()["error"]["message"]
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF")})
    assert r.status_code == 501


def test_prompt_images() -> None:
    """Model.prompt places images at the text's media markers, else before it."""
    model = FakeVision()
    got = model.prompt(f"a {MEDIA_MARKER} b {MEDIA_MARKER}", images=[b"1", b"2"])
    want = model.chat([{"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "image", "image": b"1"},
                                                    {"type": "text", "text": " b "}, {"type": "image", "image": b"2"}]}])
    assert got.cache_keys() == want.cache_keys()
    first = model.prompt("describe", images=[b"1"])
    assert first.cache_keys() == model.chat([{"role": "user", "content": [
        {"type": "image", "image": b"1"}, {"type": "text", "text": "describe"}]}]).cache_keys()
    with pytest.raises(ValueError, match="marker"):
        model.prompt(f"a {MEDIA_MARKER}", images=[b"1", b"2"])
    with pytest.raises(ValueError, match="vision"):
        FakeModel().prompt("hi", images=[b"1"])


def test_prompt_cache_exact() -> None:
    """Qwen keeps an exact continuation of the cached tokens, else what a checkpoint holds."""
    model, npu, engine = make(exact=True)
    with TestClient(app_of(engine)) as client:
        npu.replies = [["a"], ["b"], ["c"]]
        ids = model.encode("one two three")
        first = client.post("/completion", json={"prompt": ids}).json()
        n = first["tokens_cached"]
        assert n == len(ids) + 1  # (the reply's token ran; the end-of-sequence token did not)
        cont = client.post("/completion", json={"prompt": ids + model.tokenizer.encode("a more")}).json()
        assert cont["timings"]["cache_n"] == n
        other = client.post("/completion", json={"prompt": model.encode("one two four")}).json()
        assert other["timings"]["cache_n"] == 0 and ("restore", 0, False) in npu.calls[-4:]  # (none below "four")


# ----------------------------------------------------------------------
# Cancelling, the queue
# ----------------------------------------------------------------------


def run_job(engine: Engine, ids: list[int], *, until: object = None, taken: list[Job] | None = None,
            **kw: object) -> tuple[Job, list]:
    """A job submitted directly, its events collected; ``until(events)``: set its cancel flag once true; ``taken``:
    takes the job before it runs."""
    got: list[tuple[str, dict]] = []
    done = threading.Event()

    def emit(kind: str, data: dict) -> None:
        got.append((kind, data))
        if until is not None and until(got):
            job.cancel.set()
        if kind in ("done", "error", "cancelled"):
            done.set()

    job = Job(ids=ids, emit=emit, sampling=Sampling(temp=0.0), **kw)
    if taken is not None:
        taken.append(job)
    engine.submit(job)
    assert done.wait(10)
    return job, got


def test_cancel_between_tokens() -> None:
    model, npu, engine = make(delay=0.002)
    assert wait_ready(engine, 5)
    npu.replies = [[f" w{i}" for i in range(100)]]
    ids = model.encode("tell me a long story")
    _job, got = run_job(engine, ids, until=lambda g: sum(k == "delta" for k, _ in g) == 5)
    assert got[-1][0] == "cancelled" and sum(k == "delta" for k, _ in got) == 5
    assert npu.position < len(ids) + 10 and engine.cached == npu.seq[:npu.position]
    npu.replies = [["fine"]]
    _, got = run_job(engine, ids + [5])
    assert got[-1][0] == "done" and got[-1][1]["timings"]["cache_n"] > 0  # (the next request continues)


def test_cancel_between_chunks() -> None:
    model, npu, engine = make(chunk=4, delay=0.002)
    assert wait_ready(engine, 5)
    ids = model.encode(" ".join(f"w{i}" for i in range(40)))
    _job, got = run_job(engine, ids, until=lambda g: g[-1][0] == "progress" and g[-1][1]["processed"] >= 8,
                       progress=True)
    assert got[-1][0] == "cancelled" and npu.position == 8 and engine.cached == ids[:8]


@pytest.mark.parametrize("chunk, done", [(4, 4), (4, 16), (16, 16)])
def test_cancel_inside_a_chunk(chunk: int, done: int) -> None:
    """A cancel that comes while a chunk runs stops it there (``NpuModel.halt``), and a recurrent model's sequence goes
    back to its last checkpoint, the first user message's (none: a new sequence), before anything else runs; where that
    drops more finished positions (``done``: those past the checkpoint) than the chunk holds, the chunk runs out and the
    prompt stops at its end."""
    model, npu, engine = make(chunk=chunk, exact=True, turns=("<|assistant|>", "<|user|>"))
    assert wait_ready(engine, 5)
    system = model.encode("<|system|>" + "".join(f" s{i}" for i in range(11)))
    for head, user in ((system, "<|user|>"), ([], "")):
        ids = head + model.encode(user + "".join(f" w{i}" for i in range(40)))
        mark = len(head) - len(head) % npu.group
        jobs: list[Job] = []

        def cancel(position: int, jobs: list[Job] = jobs, at: int = mark + done) -> None:
            if position >= at:
                for job in jobs:
                    job.cancel.set()

        npu.on_piece, npu.calls = cancel, []
        _job, got = run_job(engine, ids, taken=jobs, cache_prompt=bool(head))
        assert got[-1][0] == "cancelled"
        # (stopped before the chunk at mark + done ran: at the last checkpoint; else that chunk ran out)
        halts = done <= chunk
        kept = mark if halts else mark + done + chunk
        assert npu.position == kept and engine.cached == ids[:kept]
        if halts:
            assert (("restore", mark, True) if mark else ("reset",)) in npu.calls
        npu.on_piece = None
        _, got = run_job(engine, [*ids, 5])
        assert got[-1][0] == "done" and got[-1][1]["timings"]["cache_n"] == kept


def test_cancel_by_conversation(fake: tuple) -> None:
    """The UI's Stop: DELETE /v1/stream?conv_id= for the request with its X-Conversation-Id."""
    _model, npu, engine, client = fake
    npu.delay = 0.01
    npu.replies = [[f" w{i}" for i in range(500)]]
    out: dict[str, httpx.Response] = {}
    t = threading.Thread(target=lambda: out.setdefault("r", client.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "go"}], "stream": True},
        headers={"X-Conversation-Id": "conv-1"})))
    t.start()
    while engine.current is None or engine.current.n_gen < 3:
        time.sleep(0.005)
    assert client.delete("/v1/stream", params={"conv_id": "conv-1"}).json()["cancelled"] == 1
    t.join(10)
    evs = events(out["r"])
    assert evs[-1] != "[DONE]" and evs[-1]["error"]["message"] == "the request was cancelled"
    assert 3 <= len(deltas(evs).split()) < 500


def test_fifo(fake: tuple) -> None:
    """Two requests at a time: the second waits (with pings), then runs."""
    _model, npu, engine, client = fake
    npu.delay = 0.01
    npu.replies = [[f" a{i}" for i in range(30)], [" b"]]
    out: dict[str, httpx.Response] = {}

    def post(key: str, text: str) -> None:
        out[key] = chat(client, text, stream=True)

    first = threading.Thread(target=post, args=("first", "one"))
    first.start()
    while engine.current is None:
        time.sleep(0.002)
    second = threading.Thread(target=post, args=("second", "two"))
    second.start()
    first.join(10)
    second.join(10)
    assert deltas(events(out["first"])).startswith(" a0 a1") and deltas(events(out["second"])) == " b"
    assert ":" in events(out["second"])  # (pings while it waited)
    forwards = [c for c in npu.calls if c[0] == "forward"]
    assert len(forwards) == 2


# ----------------------------------------------------------------------
# Errors, loading, keys
# ----------------------------------------------------------------------


def test_errors(fake: tuple) -> None:
    _model, npu, _engine, client = fake
    r = chat(client, " ".join(["word"] * 600))
    e = r.json()["error"]
    assert r.status_code == 400 and e["type"] == "exceed_context_size_error" and e["n_ctx"] == 512
    assert e["n_prompt_tokens"] > 512
    r = chat(client, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}])
    assert r.status_code == 400 and "does not support image input" in r.json()["error"]["message"]
    assert chat(client, "x", n=2).status_code == 400
    assert chat(client, "x", model="gpt-4o").status_code == 200  # (as llama-server: any name)
    assert chat(client, "x", stream=None, n=None, return_progress=None).status_code == 200
    # values that sample nothing or overflow keep the most likely token, and the worker survives them
    for extreme in ({"top_p": 0.0}, {"min_p": 1.5}, {"top_k": 50000}, {"seed": 2**64 + 5}, {"temperature": -1}):
        npu.replies = [["fine"]]
        r = chat(client, "x", **extreme)
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "fine", extreme
    assert client.post("/completion", json={"prompt": [BOS, -5, 3]}).status_code == 400
    assert client.post("/detokenize", json={"tokens": [VOCAB]}).json()["error"]["type"] == "invalid_request_error"
    assert client.post("/v1/chat/completions", json={"messages": "x"}).json()["error"]["type"] == \
        "invalid_request_error"
    assert client.post("/v1/embeddings", json={}).status_code == 501
    assert client.get("/tools").status_code == 403
    for bad in ({"repeat_penalty": 0}, {"repeat_last_n": -1}):
        r = chat(client, "x", **bad)
        assert r.status_code == 400 and next(iter(bad)) in r.json()["error"]["message"], bad
    # the text parts of a content list, and the fields the UI sends (accepted)
    npu.replies = [["fine"]]
    parts = [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
    r = chat(client, parts, stream=True, reasoning_format="auto", repeat_penalty=1.1, dry_multiplier=0.0,
             samplers=["top_k"], tools=[{"type": "function", "function": {"name": "get_datetime"}}],
             reasoning_control=True, sse_ping_interval=1)
    assert r.status_code == 200 and deltas(events(r)) == "fine"


def test_model_failure(fake: tuple) -> None:
    _model, npu, engine, client = fake
    npu.fail = RuntimeError("DispatchError: TIMEOUT")
    r = chat(client, "a b c d e f")
    assert r.status_code == 500 and r.json()["error"] == {"code": 500, "type": "server_error",
                                                          "message": "RuntimeError: DispatchError: TIMEOUT"}
    r = chat(client, "a b c d e f", stream=True, sse_ping_interval=5)  # (before the stream's first event: the same)
    assert r.status_code == 500 and r.json()["error"]["message"] == "RuntimeError: DispatchError: TIMEOUT"
    evs = events(chat(client, "a b c d e f", stream=True, return_progress=True))  # (after it: the stream's error)
    assert evs[0]["choices"][0]["delta"] == {"role": "assistant", "content": None}
    assert evs[-1]["error"]["type"] == "server_error"
    npu.fail = None
    n = len(npu.calls)
    assert chat(client, "a").status_code == 200 and engine.cached == npu.seq[:npu.position]
    assert ("reset",) in npu.calls[n:]  # (after a failure the caches start over)

    def broken(position: int, checkpoint: object = None) -> None:
        raise RuntimeError("restore failed")

    npu.restore = broken  # (a failure before the prompt runs: the worker survives it too)
    assert chat(client, "a").json()["error"]["message"] == "RuntimeError: restore failed"
    del npu.restore
    npu.replies = [["back"]]
    assert chat(client, "a").json()["choices"][0]["message"]["content"] == "back"


def test_loading() -> None:
    gate = threading.Event()
    model = FakeModel()
    npu = FakeNpu(model)

    def load() -> tuple[FakeModel, FakeNpu]:
        gate.wait(10)
        return model, npu

    _, _, engine = make(load=load)
    with TestClient(app_of(engine)) as client:
        assert client.get("/health").status_code == 503
        r = client.get("/props")
        assert r.status_code == 503 and r.json()["error"]["message"] == "Loading model"
        assert chat(client, "x").status_code == 503
        assert client.get("/v1/models").status_code == 200
        gate.set()
        assert wait_ready(engine, 5)
        assert client.get("/health").json() == {"status": "ok"}
    failed = []
    engine = engine_of(lambda: 1 / 0, on_exit=lambda: failed.append(1))
    ENGINES.append(engine)
    engine.start()
    engine.join(5)
    assert failed and engine.error.startswith("ZeroDivisionError") and not engine.ready


def test_api_keys(tmp_path: object) -> None:
    _model, _npu, engine = make()
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<!doctype html><title>ui</title>")
    (ui_dir / "app.js").write_text("console.log(1)")
    app = app_of(engine, api_keys=frozenset({"k1", "k2"}), ui=lambda a: ui.mount(a, str(ui_dir)))
    with TestClient(app) as client:
        assert wait_ready(engine, 5)
        r = client.get("/props")
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
        assert client.get("/props", headers={"Authorization": "Bearer k2"}).status_code == 200
        assert client.get("/props", headers={"X-Api-Key": "k1"}).status_code == 200
        assert client.get("/props", headers={"Authorization": "Bearer k3"}).status_code == 401
        assert client.get("/health").status_code == 200
        r = client.get("/")
        assert r.status_code == 200 and "<title>ui</title>" in r.text and r.headers["cache-control"] == "no-cache"
        assert client.get("/app.js").text == "console.log(1)"
        assert client.get("/v1/nothing", headers={"X-Api-Key": "k1"}).status_code == 404
        r = client.options("/v1/chat/completions", headers={"Origin": "http://x", "Access-Control-Request-Method": "POST"})
        assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"


# ----------------------------------------------------------------------
# What the web UI reads, the utilities
# ----------------------------------------------------------------------


def test_props_and_models(fake: tuple) -> None:
    _model, npu, _engine, client = fake
    p = client.get("/props", params={"autoload": "false"}).json()
    g = p["default_generation_settings"]
    assert g["n_ctx"] == npu.capacity and g["params"]["temperature"] == 0.7 and g["params"]["top_k"] == 8
    assert g["params"]["top_p"] == 0.9 and g["params"]["min_p"] == 0.0 and g["params"]["max_tokens"] == -1
    assert g["params"]["repeat_penalty"] == 1.0 and g["params"]["repeat_last_n"] == 64
    assert g["params"]["samplers"][0] == "penalties"
    assert p["modalities"] == {"vision": False, "audio": False, "video": False} and "role" not in p
    assert p["chat_template"] == TEMPLATE and p["model_path"].endswith("fake.gguf") and p["total_slots"] == 1
    m = client.get("/v1/models").json()
    assert m["data"][0]["id"] == "fake" and m["data"][0]["meta"]["n_ctx_train"] == 4096 and m["models"]
    s = client.get("/slots").json()
    assert s[0]["n_ctx"] == npu.capacity and s[0]["is_processing"] is False
    assert client.post("/v1/streams/lookup", json={"conversation_ids": ["a"]}).json() == []
    assert client.get("/v1/stream", params={"conv_id": "a", "from": 0}).status_code == 404


def test_speculative_n_max() -> None:
    """A request's ``speculative.n_max`` (llama-server's field) caps its generation's drafts per step (``generate``'s
    ``drafts``); /props and a running job's /slots report the cap, at most the model's (``NpuModel.DRAFTS``); llama-server's
    other speculative fields are ignored; below 0 is a bad request."""
    _model, npu, engine = make(drafts=3)
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        assert client.get("/props").json()["default_generation_settings"]["params"]["speculative.n_max"] == 3
        assert chat(client, "hi").status_code == 200
        assert chat(client, "hi", **{"speculative.n_max": 1, "speculative.n_min": 0}).status_code == 200
        npu.delay, npu.replies = 0.1, [[" a"] * 8]
        out: list[httpx.Response] = []
        t = threading.Thread(target=lambda: out.append(chat(client, "hi", **{"speculative.n_max": 9})))
        t.start()
        while engine.current is None:
            time.sleep(0.002)
        assert client.get("/slots").json()[0]["params"]["speculative.n_max"] == 3
        t.join(10)
        assert out[0].status_code == 200 and npu.generated == [None, 1, 9]
        r = chat(client, "hi", **{"speculative.n_max": -1})
        assert r.status_code == 400 and "speculative.n_max" in r.text


def test_utilities(fake: tuple) -> None:
    model, _npu, _engine, client = fake
    t = client.post("/tokenize", json={"content": "hello world"}).json()["tokens"]
    assert t == model.tokenizer.encode("hello world")
    t2 = client.post("/tokenize", json={"content": "hello world", "add_special": True, "with_pieces": True}).json()
    assert [p["piece"] for p in t2["tokens"]] == ["<s>", "hello", " world"]
    assert client.post("/detokenize", json={"tokens": t}).json() == {"content": "hello world"}
    prompt = client.post("/apply-template", json={"messages": [{"role": "user", "content": "hi"}]}).json()["prompt"]
    assert prompt == "<s><|user|>hi<|assistant|>"


def test_openai_client() -> None:
    """The openai package against a live server of the fake model."""
    _model, npu, engine = make()
    with live(engine) as url:
        client = openai.OpenAI(base_url=f"{url}/v1", api_key="none")
        assert [m.id for m in client.models.list()] == ["fake"]
        npu.replies = [["Hello", " there"], ["Bye"]]
        stream = client.chat.completions.create(model="fake", messages=[{"role": "user", "content": "Hi"}],
                                                stream=True)
        assert "".join(c.choices[0].delta.content or "" for c in stream if c.choices) == "Hello there"
        r = client.chat.completions.create(model="fake", messages=[{"role": "user", "content": "Hi"}], max_tokens=8)
        assert r.choices[0].message.content == "Bye" and r.usage.completion_tokens == 2


def leave(url: str, path: str, body: dict, when: Callable[[], object], seconds: float = 5) -> None:
    """A client that posts ``body`` and goes away once ``when()`` holds, with no answer yet."""
    host, port = url.removeprefix("http://").split(":")
    data = json.dumps(body).encode()
    with socket.create_connection((host, int(port))) as s:
        s.sendall(f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
                  f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        t0 = time.perf_counter()
        while not when():
            assert time.perf_counter() - t0 < seconds
            time.sleep(0.002)


def idle(engine: Engine, seconds: float = 5) -> bool:
    """Whether the engine's lanes have ended their work within ``seconds``."""
    t0 = time.perf_counter()
    while (busy := any(lane.busy for lane in engine.lanes)) and time.perf_counter() - t0 < seconds:
        time.sleep(0.01)
    return not busy


@pytest.mark.parametrize("stream, words", [(True, 1), (True, 400), (False, 1), (False, 400)])
def test_disconnect(stream: bool, words: int) -> None:
    """A client that goes away (the UI's Stop aborts its request) cancels its generation, while its prompt runs too
    (``words``: 2.5 s of it; a streamed response starts with its first event only)."""
    _model, npu, engine = make(delay=0.05)
    npu.replies = [[f" w{i}" for i in range(1000)]] * (words == 1) + [["next"]]
    with live(engine) as url:
        body = {"messages": [{"role": "user", "content": "go " * words}], "stream": stream, "sse_ping_interval": 30}
        if stream and words == 1:
            with httpx.Client(timeout=10) as client, client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
                next(line for line in r.iter_lines() if '" w' in line)  # (a token, then away)
        else:
            leave(url, "/v1/chat/completions", body, lambda: npu.dispatches > 2)
        assert idle(engine) and npu.position < 200  # (long before the prompt's or the reply's end)
        assert httpx.post(f"{url}/v1/chat/completions", json={"messages": [{"role": "user", "content": "go"}]}).json()[
            "choices"][0]["message"]["content"] == "next"


ANSWER = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"enum": ["yes", "no"]}}}


@pytest.mark.parametrize(("path", "body"), [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "go " * 400}], "stream": True,
                              "sse_ping_interval": 30}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "go " * 400}], "logprobs": True,
                              "response_format": ANSWER}),
    ("/v1/embeddings", {"input": "go " * 400}),
    ("/v1/embeddings", {"input": ["go " * 200, "a " * 200, "b " * 200]}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "go " * 400}, _image(b"cat" * 8)]}]}),
], ids=["stream", "decision", "embedding", "embeddings", "image"])
def test_disconnect_queued(path: str, body: dict, caplog: pytest.LogCaptureFixture) -> None:
    """A client that goes away stops what answers it between two chunks, a decision's prompt and readouts too; work that
    waits behind another request then never runs, an image's encoder neither."""
    model, npu, engine = make(delay=0.05, vision=True)
    with live(engine, embedding=True, pooling="mean") as url:
        leave(url, path, body, lambda: npu.dispatches > 2)
        assert idle(engine) and npu.dispatches < 25  # (of 50 and more)
        encoded = len(model.threads)
        npu.replies = [[f" w{i}" for i in range(30)]]
        npu.calls = []
        first: list[httpx.Response] = []
        t = threading.Thread(target=lambda: first.append(httpx.post(
            f"{url}/v1/chat/completions", json={"messages": [{"role": "user", "content": "first"}]}, timeout=10)))
        t.start()
        while engine.current is None:
            time.sleep(0.002)
        with caplog.at_level("INFO", "artlite.server"):
            leave(url, path, body, engine.waiting)
            t.join(10)
            assert idle(engine) and engine.waiting() == 0
        assert first[0].json()["choices"][0]["message"]["content"].count(" w") == 30
        assert [c[0] for c in npu.calls if c[0] in ("forward", "outputs")] == ["forward"]  # (the first's prompt)
        assert len(model.threads) == encoded
        if body.get("stream"):
            assert "cancelled after 0 of 404 prompt tokens" in caplog.text


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/embeddings"], ids=["decision", "embedding"])
def test_disconnect_keeps(path: str) -> None:
    """A decision or an embedding whose client went away keeps the chunks that ran, after the conversation it continued:
    the same request again runs the rest."""
    _model, npu, engine = make(delay=0.05)
    npu.replies = [["yes"]]
    head = [{"role": "user", "content": "go " * 40}, {"role": "assistant", "content": "yes"}]
    ask = [*head, {"role": "user", "content": "a " * 300}]
    text = "<|user|>" + "go " * 40 + "<|assistant|>yes<|user|>" + "a " * 300
    body = {"input": text} if path.endswith("embeddings") else {"messages": ask, "logprobs": True, "response_format": ANSWER}
    with live(engine, embedding=True, pooling="last") as url:
        httpx.post(f"{url}/v1/chat/completions", json={"messages": head[:1]}, timeout=10)
        said = len(engine.cached)
        leave(url, path, body, lambda: npu.position > said)
        assert idle(engine) and npu.position < 200 and len(engine.cached) == npu.position
        kept, npu.delay, npu.calls = npu.position, 0, []
        assert httpx.post(url + path, json=body, timeout=10).status_code == 200
        ran, = [c[1] for c in npu.calls if c[0] in ("forward", "outputs")]
        assert ran == len(engine.cached) - kept


@pytest.mark.parametrize(("path", "body"), [
    ("/v1/audio/speech", {"input": "hello"}), ("/tts", {"input": "hello"}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"]}),
], ids=["speech", "tts", "reply"])
def test_disconnect_speech(path: str, body: dict) -> None:
    """A client that goes away stops the speech it waits for (a whole file, a spoken reply); speech that waits behind
    another request then never runs, and the conversation of that request stays cached. The server's shutdown answers
    what waits."""
    model, npu, engine = _speaker()
    made: list[int] = []

    def frames() -> Iterator[np.ndarray]:
        for i in range(60):
            time.sleep(0.05)
            made.append(i)
            yield np.full(480, 0.1, np.float32)

    model.tts = lambda text, **kw: frames()
    model.voice_reply = lambda messages, **kw: (("audio", y) for y in frames())
    answers: list[httpx.Response] = []

    def post(path: str, body: dict) -> threading.Thread:
        t = threading.Thread(target=lambda: answers.append(httpx.post(url + path, json=body, timeout=10)))
        t.start()
        return t

    def first() -> threading.Thread:
        """A request that runs (1.5 s of steps)."""
        npu.replies = [[f" w{i}" for i in range(30)]]
        t = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "first"}]})
        while engine.current is None:
            time.sleep(0.002)
        return t

    with live(engine) as url:
        leave(url, path, body, lambda: made)
        assert idle(engine) and len(made) < 30
        npu.delay, made[:] = 0.05, []
        t = first()
        leave(url, path, body, engine.waiting)
        t.join(10)
        assert idle(engine) and not made and len(engine.cached) > 30 and answers.pop().status_code == 200
        t, waits = first(), post(path, body)
        while not engine.waiting():
            time.sleep(0.002)
        engine.stop()
        waits.join(5)
        assert not waits.is_alive() and not made
        t.join(5)
        assert any(r.status_code == 503 and "shutting down" in r.text for r in answers)


@pytest.mark.parametrize(("path", "body"), [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "go " * 400}], "logprobs": True,
                              "response_format": ANSWER}),
    ("/v1/embeddings", {"input": "go " * 400}),
    ("/v1/audio/speech", {"input": "hello"}),
    ("/v1/audio/speech", {"input": "hello", "response_format": "pcm"}),
    ("/tts", {"input": "hello", "stream": True}),
], ids=["decision", "embedding", "speech", "speech-samples", "tts-stream"])
def test_shutdown(path: str, body: dict) -> None:
    """The server's shutdown stops what runs between two chunks, and answers it with an error; a stream of samples has no
    place for one: its connection closes within the response."""
    model, npu, engine = _speaker()
    npu.delay = 0.05

    def frames(_text: str, **_kw: object) -> Iterator[np.ndarray]:
        for _ in range(60):
            npu._run([0])
            yield np.full(480, 0.1, np.float32)

    model.tts = frames
    with live(engine, embedding=True, pooling="mean") as url, ThreadPoolExecutor(1) as pool:
        r = pool.submit(httpx.post, url + path, json=body, timeout=10)
        while npu.dispatches < 3:
            time.sleep(0.002)
        engine.stop()
        if "stream" in body or body.get("response_format") == "pcm":
            with pytest.raises(httpx.RemoteProtocolError, match="incomplete"):
                r.result()
        else:
            assert r.result().status_code == 503 and "shutting down" in r.result().text
        assert npu.dispatches < 25


def test_shutdown_while_submitting() -> None:
    """The shutdown's signal handler runs in the thread that submits, also within ``submit``: that work ends too."""
    _, npu, engine = make()

    class Queue(collections.deque):
        def append(self, work: object) -> None:
            engine.stop()
            super().append(work)

    assert wait_ready(engine, 5)
    engine._queue = Queue()
    with pytest.raises(ApiError, match="shutting down"):
        engine.run(lambda: npu._run([0])).result(5)
    engine.join(5)
    assert npu.dispatches == 0


def test_shutdown_realtime() -> None:
    """A conversation's events after the shutdown: a response that cannot start answers the error, and so does input, whose
    failure ends the session."""
    _, _, engine = _speaker()
    assert wait_ready(engine, 5)
    with TestClient(app_of(engine)) as client, client.websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "user",
                                                                    "content": [{"type": "input_text", "text": "hi"}]}})
        while ws.receive_json()["type"] != "conversation.item.done":
            pass
        engine.stop()
        for ev in ({"type": "response.create"}, {"type": "input_audio_buffer.append",
                                                 "audio": base64.b64encode(bytes(3200)).decode()}):
            ws.send_json(ev)
            assert "shutting down" in ws.receive_json()["error"]["message"]
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 1000


def test_realtime_transcription_stopped() -> None:
    """The shutdown stops a session's transcription: the error, then the socket closes; so does the model's failure."""
    for failure in (None, ValueError("boom")):
        model, npu, engine = make(audio=True, delay=0.02)
        model.gguf = types.SimpleNamespace(meta={})
        npu.replies = [[f" w{i}" for i in range(400)]]
        with TestClient(app_of(engine)) as client, client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(320000)).decode()})
            ws.send_json({"type": "input_audio_buffer.commit"})
            while not ws.receive_json()["type"].endswith(".delta"):
                pass
            if failure is None:
                engine.stop()
            else:
                npu._run = lambda _ids, e=failure: (_ for _ in ()).throw(e)
            while (ev := ws.receive_json())["type"] != "error":
                pass
            assert ev["error"]["message"] == ("the request was cancelled" if failure is None else "ValueError: boom")
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()


def test_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` loads and serves a model: a router's child reports its port and readiness and ends with its stdin."""
    model = FakeModel()
    npu = FakeNpu(model)
    model.load = lambda **options: npu
    monkeypatch.setattr(server_main, "open_model", lambda path, **options: model)
    monkeypatch.setattr(ModelInfo, "from_gguf", lambda path: ModelInfo(path=path, n_ctx_train=4096, n_vocab=VOCAB))
    read, write = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(read))
    reports: list[dict] = []
    replies: list[str] = []
    client: list[threading.Thread] = []

    def request() -> None:
        try:
            r = httpx.post(f"http://127.0.0.1:{reports[0]['port']}/v1/chat/completions", timeout=30,
                           json={"messages": [{"role": "user", "content": "go"}]})
            replies.append(r.json()["choices"][0]["message"]["content"])
        finally:
            os.close(write)

    def report(message: dict) -> None:
        reports.append(message)
        if "ready" in message:
            client.append(threading.Thread(target=request))
            client[0].start()

    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        server_main.main(["-m", "fake.gguf", "--port", "0", "--no-ui", "-c", "512", "--no-warmup"], report=report)
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
    client[0].join(10)
    assert reports[1] == {"ready": {"name": "Fake", "n_ctx": 512, "describe": "fake"}} and replies == ["ok"]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Serve the fake model with the web UI (a manual check)")
    a.add_argument("--port", type=int, default=8080)
    a.add_argument("--thinking", action="store_true", help="a thinking model (Qwen's markers)")
    a.add_argument("--path", help="the UI's files (default: the pinned build)")
    args = a.parse_args()
    fm, fnpu, eng = make(reasoning=QWEN if args.thinking else None, capacity=8192, delay=0.03)
    reply = ["Here", "is", "**markdown**:\n\n-", "one\n-", "two\n\n```python\nprint('hi')\n```\n\nDone."]
    pieces = [w if i == 0 else " " + w for i, w in enumerate(reply)]
    fnpu.replies = [(["Thinking", " about", " it", "\n", "</think>", "\n\n"] if args.thinking else []) + pieces] * 1000
    d = args.path or ui.fetch()
    uvicorn.run(app_of(eng, ui=lambda app: ui.mount(app, d), reasoning="on", sse_ping_interval=1.0), port=args.port)
    eng.stop()


@pytest.mark.parametrize("lanes", [1, 2])
def test_builds_while_idle(lanes: int) -> None:
    """What the warmup leaves of the steps' builds (``NpuModel.prepare``'s ``later``) runs once the server is ready, one at a
    time while no lane works: a request that arrives during a build comes before the next one, on whichever lane it
    runs, also while that lane has not taken it yet. A build that fails ends them, not the worker."""
    model = FakeModel()
    npu = FakeNpu(model, lanes=lanes)
    order: list[str] = []
    started, go = threading.Event(), threading.Event()

    def build(i: int) -> None:
        order.append(f"build {i}")
        started.set()
        assert go.wait(5)
        if i == 2:
            raise MemoryError

    def prepare(prompt_len: int, *, later: list) -> None:
        later += [functools.partial(build, i) for i in range(4)]

    npu.prepare, last = prepare, npu.lanes[-1]
    engine = engine_of(lambda: (model, npu))
    ENGINES.append(engine)
    engine.start()
    assert wait_ready(engine, 5) and started.wait(5)
    last.replies, step = [["a", " b", " c"]], last.top_k  # (after the warmup's)

    def look() -> None:  # (the workers look for work)
        with engine._cv:
            engine._cv.notify_all()

    def top_k(*a: object, **kw: object) -> object:
        look()
        time.sleep(0.02)
        order.append("step")
        return step(*a, **kw)

    last.top_k = top_k
    take, awake = engine._take, threading.Event()
    engine._take = lambda lane: take(lane) if not lane.index or awake.is_set() else None
    with TestClient(app_of(engine)) as client, ThreadPoolExecutor(1) as pool:
        r = pool.submit(client.post, "/completion", json={"prompt": "hi", "n_predict": 3, "id_slot": lanes - 1})
        while not (engine.waiting() or any(lane.busy for lane in engine.lanes) or r.done()):
            time.sleep(0.001)
        go.set()
        if lanes > 1:  # (the request waits for lane 1's worker, which has not looked yet)
            time.sleep(0.05)
            before = order.copy()
            awake.set()
            look()
            assert before == ["build 0"]
        assert r.result(5).json()["content"] == "a b c"
        while engine._later:
            time.sleep(0.001)
        assert engine.run(lambda: 7).result(5) == 7
    assert order == ["build 0", "step", "step", "build 1", "build 2"]


def test_builds_start_over() -> None:
    """The builds, each with the device held, go on after a dispatch failed under another lane's work: the next one starts
    lane 0 over (``NpuModel.failed``, ``recover``), as the lane's next request would. Structured output's vocabulary comes
    last."""
    model = FakeModel()
    npu = FakeNpu(model, lanes=2)
    order: list[object] = []
    held: list[bool] = []

    def build(i: int) -> None:
        assert held
        order.append(i)
        npu.failed = i == 0

    @contextlib.contextmanager
    def device() -> Iterator[None]:
        assert not npu.failed
        held.append(True)
        try:
            yield
        finally:
            held.pop()

    npu.prepare = lambda prompt_len, *, later: later.extend(functools.partial(build, i) for i in range(3))
    npu.device, npu.recover = device, lambda: setattr(npu, "failed", False)
    model.vocab = lambda: order.append("vocabulary")
    engine = engine_of(lambda: (model, npu))
    ENGINES.append(engine)
    engine.start()
    assert wait_ready(engine, 5)
    while engine._later:
        time.sleep(0.001)
    assert engine.run(lambda: 7).result(5) == 7
    assert order == [0, 1, 2, "vocabulary"]


def test_speech() -> None:
    """llama-server's /tts and OpenAI's /v1/audio/speech on a model that speaks: a WAV of the chunks (16-bit, 24 kHz),
    float32 PCM, a streamed WAV (its sizes 0xFFFFFFFF), SSE deltas of base64 16-bit chunks; the fields passed on (seed,
    voice, language, frames); the refusals (speaker_ref, unknown voices and formats, speed); /props' voices and
    /v1/models' output modalities; a model that does not speak: 501."""
    model = FakeSpeaker()
    npu = FakeNpu(model)
    engine = engine_of(lambda: (model, npu), warmup=False)
    ENGINES.append(engine)
    engine.start()
    want = (np.concatenate([np.full(480, i / 10, np.float32) for i in range(3)]) * 32767).round().astype("<i2")
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        r = client.post("/tts", json={"input": "hello", "seed": 7, "voice": "male", "lang": "de", "n_predict": 20})
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
        assert int.from_bytes(r.content[40:44], "little") == 2 * 1440 and r.content[24:28] == (24000).to_bytes(4, "little")
        assert np.array_equal(np.frombuffer(r.content[44:], "<i2"), want)
        assert model.spoken[-1] | {"stats": None} == {"text": "hello", "voice": "male", "language": "de", "seed": 7,
                                                      "max_frames": 20, "stats": None}
        r = client.post("/tts", json={"prompt": "hi", "response_format": "pcm"})
        assert r.headers["content-type"].startswith("audio/pcm;rate=24000") and len(r.content) == 4 * 1440
        assert model.spoken[-1]["seed"] is None and model.spoken[-1]["voice"] == "female"
        r = client.post("/tts", json={"input": "hi", "stream": True})
        assert r.content[4:8] == b"\xff\xff\xff\xff" and np.array_equal(np.frombuffer(r.content[44:], "<i2"), want)
        r = client.post("/tts", data={"input": "a form"})
        assert r.status_code == 200 and model.spoken[-1]["text"] == "a form"
        for body, word in (({"input": "x", "speaker_ref_b64": "AA=="}, "voice encoder"), ({"input": ""}, "input"),
                           ({"input": "x", "voice": "alloy"}, "female, male"), ({"input": "x", "response_format": "mp3"}, "wav")):
            r = client.post("/tts", json=body)
            assert r.status_code == 400 and word in r.json()["error"]["message"], (body, r.text)
        r = client.post("/v1/audio/speech", json={"model": "fake", "input": "hello", "voice": "female"})
        assert r.headers["content-type"] == "audio/wav" and np.array_equal(np.frombuffer(r.content[44:], "<i2"), want)
        r = client.post("/v1/audio/speech", json={"input": "hello", "response_format": "pcm"})
        assert np.array_equal(np.frombuffer(r.content, "<i2"), want)
        ev = events(client.post("/v1/audio/speech", json={"input": "hello", "stream_format": "sse"}))
        pcm = np.concatenate([np.frombuffer(base64.b64decode(e["audio"]), "<i2") for e in ev
                              if isinstance(e, dict) and e["type"] == "speech.audio.delta"])
        assert np.array_equal(pcm, want) and ev[-1] == {"type": "speech.audio.done", "usage": {
            "input_tokens": 5, "output_tokens": 3, "total_tokens": 8}}
        for body, word in (({"input": "x", "response_format": "mp3"}, "no encoder"), ({"input": "x", "voice": "alloy"},
                           "female, male"), ({"input": "x", "speed": 1.5}, "speed")):
            r = client.post("/v1/audio/speech", json=body)
            assert r.status_code == 400 and word in r.json()["error"]["message"]
        assert client.get("/props").json()["voices"] == ["female", "male"]
        assert client.get("/v1/models").json()["data"][0]["architecture"]["output_modalities"] == ["text", "audio"]


def test_speech_refused(fake: tuple) -> None:
    """A model that does not speak: /tts and /v1/audio/speech 501, no voices in /props."""
    client = fake[3]
    assert client.post("/tts", json={"input": "x"}).status_code == 501
    assert client.post("/v1/audio/speech", json={"input": "x"}).status_code == 501
    assert "voices" not in client.get("/props").json()


def test_chat_audio() -> None:
    """Chat completions with audio output (modalities text and audio: interleaved; audio alone: speech first): the
    spoken reply's transcript and its WAV (or
    pcm16) in message.audio, streamed as delta.audio pieces; a later turn's assistant message with that audio id goes to
    the model as it was said (its text and its frames' feedback rows); a voice but the reply's one, an unknown format:
    400."""
    model = FakeSpeaker()
    npu = FakeNpu(model)
    engine = engine_of(lambda: (model, npu), warmup=False)
    ENGINES.append(engine)
    engine.start()
    want = (np.concatenate([np.full(480, i / 10, np.float32) for i in range(2)]) * 32767).round().astype("<i2")
    msgs = [{"role": "user", "content": "hi"}]
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        r = client.post("/v1/chat/completions", json={"messages": msgs, "modalities": ["text", "audio"],
                                                      "audio": {"voice": "female", "format": "wav"}})
        m = r.json()["choices"][0]["message"]
        assert m["content"] is None and m["audio"]["transcript"] == " hello there"
        data = base64.b64decode(m["audio"]["data"])
        assert data[:4] == b"RIFF" and np.array_equal(np.frombuffer(data[44:], "<i2"), want)
        assert r.json()["usage"]["completion_tokens_details"] == {"text_tokens": 2, "audio_tokens": 2}
        assert r.json()["usage"]["prompt_tokens"] == 7
        ev = events(client.post("/v1/chat/completions", json={"messages": msgs, "modalities": ["text", "audio"],
                                                               "audio": {"voice": "female", "format": "pcm16"},
                                                               "stream": True}))
        deltas = [e["choices"][0]["delta"].get("audio", {}) for e in ev if isinstance(e, dict)]
        assert "".join(d.get("transcript", "") for d in deltas) == " hello there"
        pcm = np.concatenate([np.frombuffer(base64.b64decode(d["data"]), "<i2") for d in deltas if "data" in d])
        assert np.array_equal(pcm, want) and ev[-1] == "[DONE]"
        turn = msgs + [{"role": "assistant", "audio": {"id": m["audio"]["id"]}}, {"role": "user", "content": "more"}]
        client.post("/v1/chat/completions", json={"messages": turn, "modalities": ["text", "audio"]})
        seen = model.spoken[-1]["messages"]
        assert [x["content"] for x in (seen[0], seen[2])] == ["hi", "more"] and model.spoken[-1]["mode"] == "mixed"
        said = seen[1]["content"]  # (the earlier reply as said: its text and its frame's feedback row)
        assert [p["type"] for p in said] == ["text", "audio_out", "text"] and said[0]["text"] == " hello"
        assert np.array_equal(said[1]["row"], np.full(8, 0.5, np.float32))
        client.post("/v1/chat/completions", json={"messages": msgs, "modalities": ["audio"]})
        assert model.spoken[-1]["mode"] == "audio"  # (speech, then text: <|audio_start|>)
        for audio, word in (({"voice": "alloy"}, "the female voice"), ({"voice": "male"}, "the female voice"),
                            ({"format": "mp3"}, "wav or pcm16")):
            r = client.post("/v1/chat/completions", json={"messages": msgs, "modalities": ["text", "audio"], "audio": audio})
            assert r.status_code == 400 and word in r.json()["error"]["message"]


def test_chat_audio_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """A spoken reply's request is read as a text one's: an image by URL (a model that sees and speaks), and with
    ``--no-chat-input-special`` a control token's text as text, but in the earlier replies, which are the server's."""
    async def read(client: object, url: str, *, private: bool) -> bytes:
        return b"cam" * 8

    monkeypatch.setattr(fetch, "fetch", read)
    model, _, engine = _speaker()
    model.vision, model.say = FakeEncoder(), [" hello", "</s>"]
    ask = {"modalities": ["text", "audio"], "messages": [{"role": "user", "content": [
        {"type": "text", "text": "a file says <s>"}, {"type": "image_url", "image_url": {"url": "http://a/b.png"}}]}]}
    with TestClient(app_of(engine, chat_input_special=False)) as client:
        assert wait_ready(engine, 5)
        r = client.post("/v1/chat/completions", json=ask)
        assert r.status_code == 200, r.text
        text, image = model.spoken[-1]["messages"][0]["content"]
        assert image == {"type": "image", "image": b"cam" * 8}
        assert text["text"] != "a file says <s>" and text["text"].replace(DATA, "") == "a file says <s>"
        ask["messages"] += [{"role": "assistant", "audio": {"id": r.json()["choices"][0]["message"]["audio"]["id"]}},
                            {"role": "user", "content": "</s>?"}]
        assert client.post("/v1/chat/completions", json=ask).status_code == 200
        _, said, more = model.spoken[-1]["messages"]
        assert said["content"][-1]["text"] == "</s>" and more["content"].replace(DATA, "") == "</s>?" != more["content"]


def _speaker() -> tuple[FakeSpeaker, FakeNpu, Engine]:
    model = FakeSpeaker()
    npu = model.npu = FakeNpu(model, capacity=1024)
    engine = engine_of(lambda: (model, npu), warmup=False)
    ENGINES.append(engine)
    engine.start()
    return model, npu, engine


def _response(ws: object) -> list[dict]:
    evs = []
    while not evs or evs[-1]["type"] != "response.done":
        evs.append(ws.receive_json())
    return evs


def test_realtime_conversation() -> None:
    """/v1/realtime without the transcription intent on a model that speaks: a conversation (llama-server's events) on
    the prompt cache - a text turn and an audio turn, each response's text and audio deltas between its start and done
    events, the output_modalities as the reply's mode, the instructions as the system prompt; a response runs only its
    turn's new tokens (its audio's rows ran as they came; the earlier reply stays as it was said: its tokens and its
    frames' feedback rows), and a request between turns does not lose the conversation."""
    model, npu, engine = _speaker()
    want = (np.concatenate([np.full(480, i / 10, np.float32) for i in range(2)]) * 32767).round().astype("<i2")
    pcm = lambda n: base64.b64encode((np.full(n, 0.25) * 32768).astype("<i2").tobytes()).decode()
    enc = model.tokenizer.encode
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        with client.websocket_connect("/v1/realtime") as ws:
            ev = ws.receive_json()
            assert ev["type"] == "session.created" and ev["session"]["audio"]["output"]["format"]["rate"] == 24000
            ws.send_json({"type": "session.update", "session": {"instructions": "Be brief.",
                                                                 "output_modalities": ["text", "audio"]}})
            assert ws.receive_json()["type"] == "session.updated"
            ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "user",
                                                                        "content": [{"type": "input_text", "text": "hi"}]}})
            assert [ws.receive_json()["type"] for _ in range(2)] == ["conversation.item.added", "conversation.item.done"]
            ws.send_json({"type": "response.create"})
            evs = _response(ws)
            assert evs[0]["type"] == "response.created" and evs[-1]["response"]["status"] == "completed"
            assert "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta") == " hello there"
            got = np.concatenate([np.frombuffer(base64.b64decode(e["delta"]), "<i2") for e in evs
                                  if e["type"] == "response.output_audio.delta"])
            assert np.array_equal(got, want) and model.spoken[-1]["mode"] == "mixed"
            first = enc("<s><|system|>Be brief.<|user|>") + enc("hi") + enc("<|assistant|>")
            assert list(model.spoken[-1]["tokens"].ids) == first
            ws.send_json({"type": "input_audio_buffer.append", "audio": pcm(3200)})  # (8 rows: they run at once)
            ws.send_json({"type": "input_audio_buffer.append", "audio": pcm(1000)})
            ws.send_json({"type": "response.create", "response": {"output_modalities": ["audio"]}})
            evs = _response(ws)
            assert evs[0]["type"] == "input_audio_buffer.committed" and model.spoken[-1]["mode"] == "audio"
            assert list(model.spoken[-1]["tokens"].ids) == enc("<|assistant|>")  # (the commit ran the clip's last rows)
            seq = engine.cached
            assert len(seq) == npu.position and list(seq.ids[len(first):len(first) + 4]) == \
                [enc(" hello")[0], enc("<|audio_out|>")[0], enc("<|audio_out|>")[0], enc(" there")[0]]
            assert np.array_equal(seq.rows[:2, 0], [len(first) + 1, len(first) + 2])  # (the frames' feedback rows)
            clip = len(first) + 4 + len(enc("<|user|>"))
            assert list(seq.ids[clip - 1:clip + 12]) == enc("<|user|>") + [MEDIA] * 11 + enc("<|assistant|>")
            assert np.array_equal(seq.rows[2:13, 0], np.arange(11) + 0.5)  # (the clip's 11 rows: 8 ran as they came)
            n = len(seq)
            assert chat(client, "something else").status_code == 200  # (another request displaces the conversation)
            ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "user",
                                                                        "content": [{"type": "input_text", "text": "and?"}]}})
            [ws.receive_json() for _ in range(2)]
            ws.send_json({"type": "response.create", "response": {"output_modalities": ["text"]}})
            _response(ws)
            assert model.spoken[-1]["mode"] == "text" and engine.cached.cache_keys()[:n] == seq.cache_keys()


def test_realtime_tools_images() -> None:
    """A realtime conversation's tools (the Responses API's functions in the session): the model's call as a
    function_call item with its arguments' deltas, its output back as a function_call_output item and the next
    response answering it; an input_image part (a camera frame) in a user turn: the image's tokens."""
    model, _, engine = _speaker()
    model.vision = FakeEncoder()
    model.chat_template = "<tool_call> <function= <parameter="  # (Qwen's XML calls: tools.syntax_of)
    model.say = ["<tool_call>", "\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n",
                 "</tool_call>"]  # (the markers' tokens)
    tools = [{"type": "function", "name": "weather", "description": "the weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}]
    image = "data:image/png;base64," + base64.b64encode(b"cam" * 8).decode()
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            ws.send_json({"type": "session.update", "session": {"tools": tools, "output_modalities": ["text"]}})
            assert ws.receive_json()["session"]["tools"] == tools
            ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": image}, {"type": "input_text", "text": "weather here?"}]}})
            assert ws.receive_json()["item"]["content"][0] == {"type": "input_image"}
            ws.receive_json()
            ws.send_json({"type": "response.create"})
            evs = _response(ws)
            tokens = model.spoken[-1]["tokens"]
            assert list(tokens.ids[:5]) == model.tokenizer.encode("<s><|system|>tools: weather<|user|>") and \
                int(tokens.given.sum()) == 2  # (the camera frame's rows)
            call = next(e["item"] for e in evs if e["type"] == "response.output_item.done" and
                        e["item"]["type"] == "function_call")
            assert call["name"] == "weather" and json.loads(call["arguments"]) == {"city": "Paris"}
            assert any(e["type"] == "response.function_call_arguments.done" for e in evs)
            ws.send_json({"type": "session.update", "session": {"instructions": "x"}})
            assert ws.receive_json()["type"] == "error"  # (fixed once the conversation began)
            ws.send_json({"type": "conversation.item.create", "item": {"type": "function_call_output",
                                                                        "call_id": call["call_id"], "output": "sunny"}})
            assert ws.receive_json()["item"]["type"] == "function_call_output"
            ws.receive_json()
            model.say = [" It is sunny."]
            ws.send_json({"type": "response.create"})
            evs = _response(ws)
            assert list(model.spoken[-1]["tokens"].ids) == model.tokenizer.encode("<|tool|>sunny") + \
                model.tokenizer.encode("<|assistant|>")
            assert "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta") == " It is sunny."
            # a call that max_output_tokens cuts: no ``.done`` of its arguments, which a client would run it at
            ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "And there?"}]}})
            assert ws.receive_json()["type"] == "conversation.item.added"
            ws.receive_json()
            model.say = ["Look.", "<tool_call>", "\n<function=weather>\n<parameter=city>\nPar", "is", " and"]
            ws.send_json({"type": "response.create", "response": {"max_output_tokens": 4}})
            evs = _response(ws)
            assert not any(e["type"] == "response.function_call_arguments.done" for e in evs)
            done = evs[-1]["response"]
            assert (done["status"], done["status_details"]["reason"]) == ("incomplete", "max_output_tokens")
            assert [(i["type"], i["status"]) for i in done["output"]] == [("message", "completed"),
                                                                          ("function_call", "incomplete")]
            # one cut in its opener is no text; the whole call before it can run
            call_ = "\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n"
            model.say = ["Look.", "<tool_call>", call_, "</tool_call>", "\n", "<tool_call>", "\n<function=wea"]
            ws.send_json({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": done["output"][1]["call_id"], "output": "rain"}})
            assert ws.receive_json()["type"] == "conversation.item.added"
            ws.receive_json()
            ws.send_json({"type": "response.create", "response": {"max_output_tokens": 7}})
            evs = _response(ws)
            assert "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta") == "Look."
            assert [json.loads(e["arguments"]) for e in evs if
                    e["type"] == "response.function_call_arguments.done"] == [{"city": "Oslo"}]
            done = evs[-1]["response"]
            assert done["status"] == "incomplete" and [i["status"] for i in done["output"]] == ["completed"] * 2


def test_realtime_transcription_offline() -> None:
    """A transcription session of a model with a speech encoder and no live ASR (LFM3-Omni): each committed buffer
    transcribed alone with the offline ASR prompt (a chat job), its text as deltas, then the item's transcript."""
    model, npu, engine = make(audio=True)
    model.gguf = types.SimpleNamespace(meta={})  # (no asr template)
    pcm = base64.b64encode((np.full(1600, 0.25) * 32768).astype("<i2").tobytes()).decode()
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            assert ws.receive_json()["session"]["type"] == "transcription"
            npu.replies = [["hello", " world"]]
            ws.send_json({"type": "input_audio_buffer.append", "audio": pcm})
            ws.send_json({"type": "input_audio_buffer.commit"})
            evs = [ws.receive_json() for _ in range(4)]
            assert [e["type"] for e in evs] == ["input_audio_buffer.committed"] + \
                ["conversation.item.input_audio_transcription.delta"] * 2 + \
                ["conversation.item.input_audio_transcription.completed"]
            assert evs[-1]["transcript"] == "hello world"
            assert "ASR" in str(model.rendered[0][0]["content"])


@pytest.mark.parametrize("when", ["waits", "prompt", "text"])
def test_realtime_transcription_left(when: str) -> None:
    """A client that leaves its session ends its transcription: one that waits (its encoder never runs), whose prompt
    runs, or whose text comes."""
    model, npu, engine = make(audio=True, delay=0.05, chunk=1)
    model.gguf = types.SimpleNamespace(meta={})
    npu.replies = [[f" w{i}" for i in range(400)]]
    pcm = base64.b64encode((np.full(60 * 16000, 0.25) * 32768).astype("<i2").tobytes()).decode()  # (a long transcript's)
    first = threading.Event()
    with live(engine) as url:
        if when == "waits":
            engine.run(lambda: first.wait(10))
        with ws_connect("ws" + url.removeprefix("http") + "/v1/realtime?intent=transcription") as ws:
            ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": pcm}))
            ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            if when == "text":
                while not json.loads(ws.recv(5))["type"].endswith(".delta"):
                    pass
            while not (engine.waiting() if when == "waits" else npu.dispatches):
                time.sleep(0.002)
            work = engine._queue[0] if when == "waits" else engine.current
        assert work.cancel.wait(5)
        first.set()
        assert idle(engine) and npu.dispatches < 40 and len(model.threads) == (when != "waits")
        assert (when == "text") == (npu.replies == [])


@pytest.mark.parametrize(("at", "fails"), [(".committed", False), (".delta", False), (".delta", True), (".completed", False)])
def test_realtime_transcription_left_at_an_event(at: str, fails: bool, caplog: pytest.LogCaptureFixture) -> None:
    """A client that leaves right after an event, also as its transcription fails or ends: the session ends quietly, no
    task of it left with an exception that nobody took."""
    left = asyncio.Event()
    sent = [{"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(3200)).decode()},
            {"type": "input_audio_buffer.commit", "final": True}]

    class Socket:
        async def receive(self) -> dict:
            if sent:
                return {"type": "websocket.receive", "text": json.dumps(sent.pop(0))}
            await left.wait()
            return {"type": "websocket.disconnect", "code": 1000}

        async def send_text(self, text: str) -> None:
            if left.is_set():
                raise WebSocketDisconnect(1006)
            if json.loads(text)["type"].endswith(at):
                left.set()

        async def close(self) -> None:
            await self.send_text("")

    async def transcribe(_samples: np.ndarray, _language: str) -> AsyncIterator[str]:
        yield "one"
        if fails:
            raise RuntimeError("the transcription failed")

    asyncio.run(TranscriptionSession(Socket(), "fake", transcribe).run())
    gc.collect()
    assert left.is_set() and "never retrieved" not in caplog.text


def test_realtime_transcription_events_meanwhile() -> None:
    """What the client sends while a buffer is transcribed is answered after it, in order; its events come in text or
    binary frames."""
    model, npu, engine = make(audio=True, delay=0.02)
    model.gguf = types.SimpleNamespace(meta={})
    npu.replies = [["one", " two"], ["three"]]
    pcm = base64.b64encode((np.full(1600, 0.25) * 32768).astype("<i2").tobytes()).decode()
    with TestClient(app_of(engine)) as client, client.websocket_connect("/v1/realtime?intent=transcription") as ws:
        ws.send_json({"type": "input_audio_buffer.append", "audio": pcm})
        ws.send_json({"type": "input_audio_buffer.commit"})
        ws.send_bytes(b"\x00\x01")  # (no event)
        ws.send_bytes(json.dumps({"type": "input_audio_buffer.append", "audio": pcm}).encode())
        ws.send_json({"type": "input_audio_buffer.commit"})
        ws.send_json({"type": "input_audio_buffer.commit", "final": True})
        said = []
        while len(said) < 3:
            ev = ws.receive_json()
            if ev["type"].endswith(".completed") or ev["type"] == "error":
                said.append(ev.get("transcript") or ev["error"]["message"])
        assert said == ["one two", "invalid JSON", "three"]


def test_realtime_unknown_event_types() -> None:
    """A client event whose type is no string (or no known one) gets an error event and the session carries on."""
    model, _, engine = make(audio=True)
    model.gguf = types.SimpleNamespace(meta={})  # (no asr template)
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            ws.receive_json()
            for kind in ([1], {}, "nope"):
                ws.send_json({"type": kind})
                ev = ws.receive_json()
                assert ev["type"] == "error" and "unknown event type" in ev["error"]["message"]
