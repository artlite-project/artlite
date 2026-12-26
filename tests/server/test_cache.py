"""The prompt cache (``models.server.cache``) through the server's routes on ``fakes``' fake model: a recurrent
model's checkpoints (where the last message and the first user message begin; the fake's turns: its role tags),
conversations saved to RAM and restored, the RAM limit and the checkpoints per sequence, a failure, image prompts. The
fake's restores check that the device holds the tokens of the checkpoint they restore; saving copies a sequence past 8
positions here (``MIN_SAVE``). The recurrent models' files: their mark of the first user message, and the next turn
after a prompt that opens a thought."""

import base64
import contextlib
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from artlite.gguf_model import GGUFFile
from artlite.model_config import flint_gguf, inkling_gguf, lfm3_gguf, qwen_gguf, spark_gguf
from models import model_class
from models.server import cache
from models.server.engine import Engine
from models.structured import ends_inside
from models.templating import render_chat
from models.tokenizer import BpeTokenizer

from ..model_files import require
from .fakes import QWEN, TEMPLATE, FakeModel, FakeNpu, app_of, chat, make, wait_ready

TURNS = ("<|assistant|>", "<|user|>")  # (the fake template's: the answer's tag, the user's)
GROUP = 4  # (the fake's cache group: a checkpoint's mark rounded down to it)
KEEPS = TEMPLATE + "{# preserve_thinking #}"  # (a template that keeps the earlier answers' thoughts)


@pytest.fixture(autouse=True)
def _min_save(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache, "MIN_SAVE", 8)


@contextlib.contextmanager
def served(*, template: str = KEEPS, **kw: object) -> Iterator[tuple[FakeModel, FakeNpu, Engine, TestClient]]:
    """The fake model served (``template``: the chat template the server sees; ``kw``: ``make``'s)."""
    model, npu, engine = make(capacity=4096, **kw)
    with TestClient(app_of(engine, n_ctx=4096, template=template)) as client:
        assert wait_ready(engine, 5)
        yield model, npu, engine, client


def complete(client: TestClient, ids: list[int]) -> dict:
    r = client.post("/completion", json={"prompt": ids})
    assert r.status_code == 200, r.text
    return r.json()


def words(n: int, w: str = "w") -> str:
    return " ".join(f"{w}{i}" for i in range(n))


def test_prompt_end() -> None:
    """A recurrent model continues from the checkpoint of the last prompt's end when the next prompt re-renders the
    answer otherwise (a client's own echo of it), and asks again from its logits: the prompt runs whole, no part."""
    with served(exact=True, turns=TURNS) as (model, npu, engine, client):
        turn = [{"role": "user", "content": words(40)}]
        ids = model.chat(turn)
        npu.replies = [["x", " y"], ["z"]]
        chat(client, turn)
        assert ("checkpoint", len(ids)) in npu.calls and not [c for c in npu.calls if c[0] == "prompt"]
        r = chat(client, turn + [{"role": "assistant", "content": "x z"}, {"role": "user", "content": "more"}]).json()
        assert r["timings"]["cache_n"] == len(ids) and ("restore", len(ids), True) in npu.calls
        n = sum(c[0] == "forward" for c in npu.calls)
        r = chat(client, turn).json()
        assert r["timings"]["cache_n"] == len(ids) and r["timings"]["prompt_n"] == 0
        assert sum(c[0] == "forward" for c in npu.calls) == n and r["choices"][0]["message"]["content"] == "x"
        assert engine.cached == npu.seq[:npu.position]


def test_save_points() -> None:
    """A model that ``saves``: a prompt does not stop at the first user message's cache group, and leaves checkpoints
    there and at the last group below its end; the next turn goes on from that group, whose chunk takes what decode
    steps would run from where the device is, and saves nothing of what it runs again to RAM."""
    with served(exact=True, saves=True, turns=TURNS) as (model, npu, engine, client):
        turn = [{"role": "system", "content": words(20, "s")}, {"role": "user", "content": words(41)}]
        ids = model.chat(turn)
        mark = ids.index(model.tokenizer.id("<|user|>"))
        mark, last = mark - mark % GROUP, (len(ids) - 1) // GROUP * GROUP
        assert len(ids) % GROUP and mark < last
        npu.replies = [["x"], ["z"]]
        chat(client, turn)
        assert not [c for c in npu.calls if c[0] == "prompt"], npu.calls
        assert {("checkpoint", len(ids))} <= set(npu.calls) and sorted(engine.lanes[0].cache.active.checkpoints) == \
            [mark, last, len(ids)]
        npu.calls = []
        r = chat(client, turn + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}]).json()
        assert r["timings"]["cache_n"] == last and ("restore", last, True) in npu.calls
        assert not [c for c in npu.calls if c[0] == "read"] and not engine.lanes[0].cache.entries
        assert engine.cached == npu.seq[:npu.position]


def test_answer_mark() -> None:
    """A template that drops the earlier answers' thoughts renders the answer's opener otherwise in the next prompt
    (before the last prompt's end): a checkpoint where the last message began, at its token."""
    with served(exact=True, turns=TURNS, reasoning=QWEN, template=TEMPLATE) as (model, npu, engine, client):
        think = {"chat_template_kwargs": {"enable_thinking": True}}
        turn = [{"role": "user", "content": words(40)}]
        ids = model.chat(turn, think=True)
        at = len(ids) - 1 - ids[::-1].index(model.tokenizer.id("<|assistant|>"))
        npu.replies = [["Hmm", "</think>", "x"], ["z"]]
        chat(client, turn, **think)
        assert ("checkpoint", at) in npu.calls and ("checkpoint", len(ids)) in npu.calls
        r = chat(client, turn + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}],
                 **think).json()
        assert r["timings"]["cache_n"] == at and ("restore", at, True) in npu.calls
        assert engine.cached == npu.seq[:npu.position]


def test_answer_mark_open_thought() -> None:
    """A prompt that opens a thought, with a template that keeps the earlier answers' thoughts: the next prompt renders
    the answer's opener differently when the client sends the answer back without its thought (``test_open_thought``),
    so a checkpoint is also taken where the last message began. A prompt that opens no thought runs in one part."""
    with served(exact=True, turns=TURNS, reasoning=QWEN, template=KEEPS) as (model, npu, engine, client):
        turn = [{"role": "user", "content": words(40)}]
        npu.replies = [["x"]]
        chat(client, turn, chat_template_kwargs={"enable_thinking": False})
        assert not [c for c in npu.calls if c[0] == "prompt"]
        think = {"chat_template_kwargs": {"enable_thinking": True}}
        ids = model.chat(turn, think=True)
        at = len(ids) - 1 - ids[::-1].index(model.tokenizer.id("<|assistant|>"))
        npu.replies = [["Hmm", "</think>", "x"], ["z"]]
        chat(client, turn, **think)
        assert ("checkpoint", at) in npu.calls and ("checkpoint", len(ids)) in npu.calls
        r = chat(client, turn + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}],
                 **think).json()
        assert r["timings"]["cache_n"] == at and ("restore", at, True) in npu.calls
        assert engine.cached == npu.seq[:npu.position]


def test_hint_mark() -> None:
    """A prompt whose last message ends with a hint (``tool_choice`` none), which the next prompt has without it: a
    checkpoint where that message begins, not only where the answer does; the next turn continues from it."""
    with served(exact=True, turns=TURNS, template=KEEPS + "{# <tool_call> <function= <parameter= #}"
                ) as (model, npu, engine, client):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        ask = [{"role": "user", "content": words(40)}, {"role": "assistant", "content": "x"},
               {"role": "user", "content": words(30, "m")}]
        npu.replies = [["y"], ["z"]]
        assert chat(client, ask, tools=tools, tool_choice="none").status_code == 200
        text = model.rendered[0][-1]["content"]
        assert text.startswith(ask[-1]["content"] + "\n\n") and ask[-1]["content"] == words(30, "m")
        # (the fake's turns begin with other tokens, and only the answers' are found: the one before the last message)
        ids = model.chat(ask[:1], tools=tools)
        at = len(ids) - 1
        assert ("checkpoint", at) in npu.calls
        r = chat(client, [*ask, {"role": "assistant", "content": "y"}, {"role": "user", "content": "more"}],
                 tools=tools, tool_choice="none").json()
        assert r["timings"]["cache_n"] == at and ("restore", at, True) in npu.calls
        assert engine.cached == npu.seq[:npu.position]
        engine.cache.turn, engine.cache.user_turn = [7], None  # (a model's: one token begins every message)
        ids = [7, 20, 20, 20, 7, 20, 20, 7, 20, 20, 7, 20]
        assert [engine.cache.marks(ids, 1, last=n) for n in range(5)] == [[], [10], [7], [4], []]
        assert engine.cache.marks(ids, 7, last=2) == [] == engine.cache.marks([20, 20], 0, last=2)


@pytest.mark.parametrize("exact", [True, False], ids=["recurrent", "rewinds"])
def test_conversations(exact: bool) -> None:
    """Two conversations in turns: each one's next turn continues it from RAM (its records from where the device holds
    the same tokens, its end checkpoint)."""
    with served(exact=exact) as (model, npu, engine, client):
        tok = model.tokenizer
        a, b = model.encode(words(40, "a")), model.encode(words(30, "b"))
        npu.replies = [["r1"], ["r2"], ["r3"], ["r4"]]
        complete(client, a)
        complete(client, b)  # (a saved: its records and a checkpoint at its end)
        assert ("read", 0, len(a) + 1) in npu.calls and len(engine.cache.entries) == 1
        a2 = a + tok.encode("r1 more")
        r = complete(client, a2)
        assert r["timings"]["cache_n"] == len(a) + 1  # (its end: inside a cache group of the model that rewinds too)
        assert ("write", 1, len(a) + 1) in npu.calls and ("restore", len(a) + 1, True) in npu.calls
        r = complete(client, b + tok.encode("r2 more"))
        assert r["timings"]["cache_n"] == len(b) + 1
        assert engine.cached == npu.seq[:npu.position]


def test_first_user_message() -> None:
    """A recurrent model's checkpoint where the first user message begins: another conversation with the same system
    prompt continues from it."""
    with served(exact=True, turns=TURNS) as (model, npu, _engine, client):
        system = {"role": "system", "content": words(40, "s")}
        npu.replies = [["ok"], ["fine"]]
        chat(client, [system, {"role": "user", "content": "q1"}])
        at = model.chat([system, {"role": "user", "content": "q1"}]).index(model.tokenizer.id("<|user|>"))
        at -= at % GROUP
        assert ("checkpoint", at) in npu.calls
        r = chat(client, [system, {"role": "user", "content": "q2 and more"}]).json()
        assert r["timings"]["cache_n"] == at and ("restore", at, True) in npu.calls


def test_ram_limit() -> None:
    """Within the RAM limit: the least recently used conversations cut back to their first checkpoint (held once:
    by the device's conversation when it shares it), then dropped, when dropping their checkpoints between the first
    and last does not free enough (``test_ram_thins_checkpoints``)."""
    ram = 9600  # (bytes: the fake's 8 per position of records and of each checkpoint, 8 KB of a prompt end's logits)
    with served(exact=True, turns=TURNS, cache={"cache_ram": ram}) as (model, npu, engine, client):
        system = {"role": "system", "content": words(20, "s")}
        at = model.chat([system, {"role": "user", "content": "q"}]).index(model.tokenizer.id("<|user|>"))
        at -= at % GROUP
        for i in range(4):
            npu.replies = [[f"r{i}"]]
            chat(client, [system, {"role": "user", "content": words(30, f"q{i}_")}])
            assert engine.cache.nbytes() <= ram
        npu.replies = [["x"]]
        chat(client, [{"role": "system", "content": words(30, "t")}, {"role": "user", "content": "other"}])
        assert engine.cache.nbytes() <= ram and [len(e.tokens) for e in engine.cache.entries] == [at]
        r = chat(client, [system, {"role": "user", "content": "new"}]).json()
        assert r["timings"]["cache_n"] == at and ("write", 2, at) in npu.calls


def test_ram_thins_checkpoints() -> None:
    """Within the RAM limit, a saved conversation's checkpoints between its first and last go first (the oldest first),
    before it is cut back. An agent's conversation, with a checkpoint where each answer began
    (``test_answer_mark_open_thought``), goes on from its last answer's checkpoint after another conversation ran."""
    ram = 20000  # (bytes: the fake's 8 per position of records and of each checkpoint, 8 KB of a prompt end's logits:
    # the two conversations fit once the first one's two oldest checkpoints between go)
    think = {"chat_template_kwargs": {"enable_thinking": True}}
    with served(exact=True, turns=TURNS, reasoning=QWEN, template=KEEPS, cache={"cache_ram": ram}) as \
            (model, npu, engine, client):
        messages = [{"role": "system", "content": words(20, "s")}, {"role": "user", "content": words(20, "u")}]
        at = 0
        for i in range(5):
            npu.replies = [["Hmm", "</think>", f"r{i}"]]
            r = chat(client, messages, **think).json()
            assert i == 0 or r["timings"]["cache_n"] == at
            ids = model.chat(messages, think=True)
            at = len(ids) - 1 - ids[::-1].index(model.tokenizer.id("<|assistant|>"))
            messages += [{"role": "assistant", "content": f"r{i}"}, {"role": "user", "content": f"q{i}"}]
        before = sorted(engine.cache.active.checkpoints)
        npu.replies = [["x"]]
        chat(client, [{"role": "system", "content": words(30, "t")}, {"role": "user", "content": "other"}])
        assert engine.cache.nbytes() <= ram
        saved = next(e for e in engine.cache.entries if len(e.tokens) > len(ids))
        assert min(saved.checkpoints) == before[0] and before[1] not in saved.checkpoints and at in saved.checkpoints
        r = chat(client, messages, **think).json()
        assert r["timings"]["cache_n"] == at and [c for c in npu.calls if c[0] == "write" and c[2] == at]
        assert engine.cached == npu.seq[:npu.position]


@pytest.mark.parametrize("exact", [True, False], ids=["recurrent", "rewinds"])
def test_futile_save(exact: bool) -> None:
    """A sequence that the RAM limit would drop at once is not saved (no records read): its records exceed RAM, and so
    does a recurrent model's first checkpoint with the records before it."""
    with served(exact=exact, cache={"cache_ram": 300}) as (model, npu, engine, client):
        a, b = model.encode(words(40, "a")), model.encode(words(30, "b"))
        npu.replies = [["r1"], ["r2"]]
        complete(client, a)
        complete(client, b)
        assert not [c for c in npu.calls if c[0] == "read"] and not engine.cache.entries
        assert engine.cached == npu.seq[:npu.position]


def test_checkpoints_per_sequence() -> None:
    """At most ``checkpoints`` per conversation: the oldest go, the lowest (its first user message) stays."""
    with served(exact=True, turns=TURNS, cache={"checkpoints": 3}) as (model, npu, engine, client):
        messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "q0"}]
        at = model.chat(messages).index(model.tokenizer.id("<|user|>")) // GROUP * GROUP
        for i in range(6):
            npu.replies = [[f"r{i}"]]
            r = chat(client, messages).json()
            messages += [{"role": "assistant", "content": f"r{i}"}, {"role": "user", "content": f"q{i + 1}"}]
        assert len(engine.cache.active.checkpoints) == 3 and min(engine.cache.active.checkpoints) == at
        assert r["timings"]["cache_n"] > at


def test_no_ram() -> None:
    """``cache_ram`` 0: nothing saved; another conversation in between costs the whole prompt."""
    with served(exact=True, cache={"cache_ram": 0}) as (model, npu, _engine, client):
        a, b = model.encode(words(40, "a")), model.encode(words(30, "b"))
        npu.replies = [["r1"], ["r2"], ["r3"]]
        complete(client, a)
        complete(client, b)
        r = complete(client, a + model.tokenizer.encode("r1 more"))
        assert r["timings"]["cache_n"] == 0 and not [c for c in npu.calls if c[0] in ("read", "write")]


def test_default_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    """The prompt cache's RAM by default: 8 GiB at most, half of what is available once the model is loaded at most,
    over ``share`` (in router mode each model server's part of --models-max); a non-causal model's: none."""
    from models.server import engine as engine_module

    for free, share, want in [(64 << 30, 1, engine_module.CACHE_RAM), (6 << 30, 1, 3 << 30), (6 << 30, 2, 3 << 29),
                              (64 << 30, 2, engine_module.CACHE_RAM // 2)]:
        monkeypatch.setattr(engine_module.portable, "available_memory", lambda free=free: free)
        _, _, engine = make(cache={"share": share})
        assert wait_ready(engine, 10) and engine.cache.ram == want, (free, share, engine.cache.ram)
    model = FakeModel()
    npu = FakeNpu(model)
    npu.causal = False  # (it reads every prompt whole: none)
    _, _, engine = make(load=lambda: (model, npu), cache={"cache_ram": 1 << 30})
    assert wait_ready(engine, 10) and engine.cache.ram == 0


def test_failure_keeps_saved() -> None:
    """A failure drops the device's state; the conversations in RAM stay."""
    with served(exact=True) as (model, npu, _engine, client):
        a, b = model.encode(words(40, "a")), model.encode(words(30, "b"))
        npu.replies = [["r1"], ["r2"]]
        complete(client, a)
        complete(client, b)
        npu.fail = RuntimeError("DispatchError: TIMEOUT")
        assert client.post("/completion", json={"prompt": b + model.tokenizer.encode("r2 x")}).status_code == 500
        npu.fail = None
        r = complete(client, a + model.tokenizer.encode("r1 more"))
        assert r["timings"]["cache_n"] == len(a) + 1 and ("write", 0, len(a) + 1) in npu.calls


def test_images() -> None:
    """An image prompt's checkpoint (a sequence of ids and embedding rows): the next turn after the same image."""
    with served(exact=True, vision=True, turns=TURNS) as (_model, npu, _engine, client):
        url = "data:image/png;base64," + base64.b64encode(b"c" * 24).decode()
        image = {"type": "image_url", "image_url": {"url": url}}
        turn = [{"role": "system", "content": words(10, "s")},
                {"role": "user", "content": [{"type": "text", "text": "look"}, image]}]
        npu.replies = [["a", " cat"], ["x"]]
        n = chat(client, turn).json()["timings"]["prompt_n"]
        more = [{"role": "assistant", "content": "a dog"}, {"role": "user", "content": "sure?"}]
        r = chat(client, turn + more).json()
        assert r["timings"]["cache_n"] == n and ("restore", n, True) in npu.calls


RECURRENT = {"qwen-9B": lambda: qwen_gguf("Q4_K_M", "9B"),
             "qwen-35B-A3B": lambda: qwen_gguf("Q4_K_M", "35B-A3B", "ggml-org"),  # (a template that keeps thoughts)
             "lfm3": lambda: lfm3_gguf("QAD-Q4_0"),
             "spark": lambda: spark_gguf("1.7B"), "flint": flint_gguf, "inkling": inkling_gguf}


@pytest.mark.parametrize("family", RECURRENT)
def test_model_turns(family: str) -> None:
    """The recurrent models' mark of the first user message (``Model.user_turn``: where an agent's sessions part,
    their system prompt and tools before it): its file's tokens, once in a conversation's prompt, after the system
    text and the tools and before the user's."""
    path = RECURRENT[family]()
    require(path)
    g = GGUFFile(path)
    turn = model_class(g.arch).user_turn
    assert turn, f"{family}: no user_turn"
    ids = BpeTokenizer(g).encode
    tools = [{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}]
    text = render_chat(g, [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}], tools=tools)
    pattern = ids(turn)
    prompt = ids(text)
    hits = [i for i in range(len(prompt)) if prompt[i:i + len(pattern)] == pattern]
    assert len(hits) == 1 and text.index("SYS") < text.index(turn) < text.index("Q"), (family, text)


@pytest.mark.parametrize("family", RECURRENT)
def test_open_thought(family: str) -> None:
    """The next turn after a prompt that opens a thought, its answer sent back without the thought or with an empty
    one, keeps the prompt from where the prompt's last message begins (``Model.turn``: the answer mark), but not
    always to the prompt's end (Qwen's "<think>\\n" becomes "<think>\\n\\n</think>", which changes the last token)."""
    path = RECURRENT[family]()
    require(path)
    g = GGUFFile(path)
    cls = model_class(g.arch)
    tokenizer = BpeTokenizer(g)
    kw = {"enable_thinking": True, "preserve_thinking": True}
    first = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}]
    prompt = tokenizer.encode(render_chat(g, first, **kw))
    if cls.reasoning is None or not ends_inside(tokenizer, prompt, cls.reasoning[0]):
        pytest.skip(f"{family}: its prompt opens no thought")
    turn = tokenizer.encode(cls.turn)
    mark = max(i for i in range(len(prompt)) if prompt[i:i + len(turn)] == turn)
    for thought in ({}, {"reasoning_content": ""}):
        answer = {"role": "assistant", "content": "A", **thought}
        shared = cache.common_prefix(prompt, tokenizer.encode(render_chat(g, [*first, answer, first[1]], **kw)))
        assert mark <= shared, (family, thought, mark, shared, len(prompt))
