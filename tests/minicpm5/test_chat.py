"""MiniCPM5's host side (models.minicpm5.chat) on the official Q4_K_M files, the 15B-A2.5B's and the dense 1B's and
2B's: the chat template as llama-server's ``/apply-template`` renders it with the file's own template (llama.cpp's CPU
build), earlier calls with arguments that are not strings as it renders them with the model's current template (the
Hugging Face repository's), the prompt's tokens as llama-tokenize's, the thoughts kept and dropped, the sampling and end
tokens (no NPU)."""

import functools
import json
from unittest import mock

import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import LlamaConfig, MiniCPM5Config, llama_gguf, minicpm5_gguf
from models import architecture, open_model
from models.minicpm5.chat import MiniCPM5Chat, json_arguments
from models.sampling import TOP_K_ALL
from models.server.context import keeps_reasoning
from models.templating import thought_end

from ..llama_cpp import llama_server_requests, llama_tokenize, require_name
from ..model_files import require

PRE = ("minicpm5", "MiniCPM5's pre-tokenizer")
SIZES = ("15B-A2.5B", "1B", "2B")
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather <now> & later: météo",
                                      "parameters": {"type": "object", "properties": {
                                          "city": {"type": "string"}, "note": {"type": "string"}},
                                          "required": ["city"]}}},
    {"type": "function", "function": {"name": "run", "description": "Runs a script.", "parameters": {
        "type": "object", "properties": {"code": {"type": "string"}}}}},
]


def _call(name: str, args: dict[str, object]) -> dict[str, object]:
    return {"type": "function", "function": {"name": name, "arguments": args}}


def _user(text: str) -> dict[str, object]:
    return {"role": "user", "content": text}


def _said(content: str, *, thought: str | None = None, calls: list[dict[str, object]] | None = None
          ) -> dict[str, object]:
    return {"role": "assistant", "content": content, **({"reasoning_content": thought} if thought else {}),
            **({"tool_calls": calls} if calls else {})}


def _result(text: str) -> dict[str, object]:
    return {"role": "tool", "content": text}


SYSTEM = {"role": "system", "content": "You answer briefly."}
STRINGS = {"plain": "Paris", "less": "a<b", "amp": "R&D", "lines": "def f():\n    return 1\n", "spaces": "  two  ",
           "quotes": 'say "x" \\ y', "unicode": "Zürich 東京", "empty": "", "cdata": "x]]>y"}
CALLS = [_user("Weather?"),
         _said("Let me check.", thought="The user wants it.", calls=[_call("get_weather", {"city": "Paris"})]),
         _result("sunny"), _said("Sunny.", thought="Done.")]
SEVERAL = [_user("Both?"), _said("", calls=[_call("get_weather", {"city": "Paris", "note": "a<b & c\nd"}),
                                            _call("get_weather", {"city": "Lyon"}), _call("run", {})]),
           _result("sunny"), _result("rain"), _result("<ok>\n&")]
THOUGHTS = [_user("Hi"), _said("Hello!", thought="\nA greeting.\nSay hello.\n\n"), _user("And 2+2?"),
            _said("4"), _user("Why?"), _said("<think>inline</think>\n\nArithmetic."), _user("Thanks")]
# name -> (messages, tools, think)
CASES: dict[str, tuple[list[dict[str, object]], list[dict[str, object]] | None, bool]] = {
    "plain": ([_user("Hi there,  what is 3.14159 * 12345?")], None, False),
    "plain-think": ([_user("Hi")], None, True),
    "system": ([SYSTEM, _user("Hi")], None, False),
    "system-think": ([SYSTEM, _user("Hi"), _said("Hello!"), _user("Bye")], None, True),
    "tools": ([_user("Weather in Paris?")], TOOLS, True),
    "tools-system": ([SYSTEM, _user("Weather in Paris?")], TOOLS, False),
    "tools-placed": ([{"role": "system", "content": "First.\n<tool_def_sep>\nLast."}, _user("Hi")], TOOLS, True),
    "thoughts": (THOUGHTS, None, True),
    "thoughts-off": (THOUGHTS, None, False),
    "strings": ([_user("Go"), _said("", thought="Call.", calls=[_call("run", STRINGS)]), _result("done")], TOOLS, True),
    "calls": (CALLS, TOOLS, True),
    "calls-next": ([*CALLS, _user("And tomorrow?")], TOOLS, False),
    "several": (SEVERAL, TOOLS, True),
    "several-content": ([*SEVERAL[:1], {**SEVERAL[1], "content": "Three calls."}, *SEVERAL[2:]], TOOLS, False),
}
# name -> (messages, tools, think) of a last message the reply goes on with (``continue_final_message``)
CONTINUED: dict[str, tuple[list[dict[str, object]], list[dict[str, object]] | None, bool]] = {
    "continued": (CALLS, TOOLS, True),
    "continued-thought": ([*THOUGHTS[:2], _user("Again"), _said("", thought="Once more")], None, True),
}

# earlier calls with arguments that are not strings, and the text llama-server renders of them with
# ``--chat-template-file`` set to the Hugging Face repository's ``chat_template.jinja`` (without the BOS)
TYPED = [_user("Q"),
         _said("", calls=[_call("f", {"b": True, "off": False, "n": 3, "x": 2.5, "z": None, "l": [1, "a<b", False],
                                      "o": {"k": "v\né", "m": {}}, "s": "t", "e": 1e-07, "big": 1e20, "none": []})]),
         _result("ok")]
TYPED_TEXT = (
    '<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<function name="f">'
    '<param name="b">true</param><param name="off">false</param><param name="n">3</param><param name="x">2.5</param>'
    '<param name="z">null</param><param name="l"><![CDATA[[1, "a<b", false]]]></param>'
    '<param name="o">{"k": "v\\né", "m": {}}</param><param name="s">t</param><param name="e">1e-07</param>'
    '<param name="big">1e+20</param><param name="none">[]</param></function><|im_end|>\n<|im_start|>user\n'
    "<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


@functools.cache
def _open(size: str) -> MiniCPM5Chat:
    require(minicpm5_gguf(size=size))
    with mock.patch("models.minicpm5.chat.WeightBuffer"):  # (no weights packed, no device)
        return open_model(minicpm5_gguf(size=size))


@pytest.fixture
def model() -> MiniCPM5Chat:
    """The MoE model."""
    return _open(SIZES[0])


@functools.cache
def _server_prompts(size: str) -> dict[str, str]:
    """llama-server's prompt of every case, ``CONTINUED`` among them (one server for all of them), with the BOS, which
    it leaves to its tokenizer where the file asks for one (``add_bos_token``: the 15B's)."""
    require_name(PRE)
    bodies = []
    for name, (messages, tools, think) in (CASES | CONTINUED).items():
        sent = [{**m, "tool_calls": [_call(c["function"]["name"], json.dumps(c["function"]["arguments"]))
                                     for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in messages]
        bodies.append({"messages": sent, "chat_template_kwargs": {"enable_thinking": think},
                       **({"tools": tools} if tools else {}),
                       **({"continue_final_message": True, "add_generation_prompt": False} if name in CONTINUED
                          else {})})
    # (the model never runs: no iGPU buffers, the smallest context; an assistant's last message is a turn of the
    # conversation unless a request continues it)
    small = ("--no-warmup", "--device", "none", "-c", "512", "-b", "64", "-ub", "64", "--no-prefill-assistant")
    out = llama_server_requests(minicpm5_gguf(size=size), "/apply-template", bodies, small)
    bos = "<s>" if _open(size).gguf.meta["tokenizer.ggml.add_bos_token"] else ""
    return {name: bos + r["prompt"] for name, r in zip(CASES | CONTINUED, out, strict=True)}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("size", SIZES)
def test_template(size: str, name: str) -> None:
    messages, tools, think = CASES[name]
    text = _open(size).chat_text(messages, think=think, tools=tools, preserve=True)
    assert text == _server_prompts(size)[name]


@pytest.mark.parametrize("name", CONTINUED)
@pytest.mark.parametrize("size", SIZES)
def test_continued(size: str, name: str) -> None:
    messages, tools, think = CONTINUED[name]
    cont = "content" if messages[-1]["content"] else "reasoning_content"
    text = _open(size).chat_text(messages, think=think, tools=tools, preserve=True,
                                 variables={"continue_final_message": cont})
    assert text == _server_prompts(size)[name]


def test_typed_arguments(model: MiniCPM5Chat) -> None:
    before = json.dumps(TYPED)
    assert model.chat_text(TYPED, preserve=True) == "<s>" + TYPED_TEXT
    assert json.dumps(TYPED) == before  # (the caller's messages as they were)
    bare = json_arguments([_said("", calls=[{"name": "f", "arguments": {"n": 1, "s": "1"}}])])
    assert bare[0]["tool_calls"] == [{"name": "f", "arguments": {"n": "1", "s": "1"}}]


@pytest.mark.parametrize("calls", ["x", 3, {"function": {"name": "f"}}, [1], [None], [{"function": "f"}], [{"id": "c"}]])
def test_malformed_calls(calls: object) -> None:
    """(a ValueError, which the server answers with 400)"""
    with pytest.raises(ValueError, match="tool"):
        json_arguments([_user("Q"), {"role": "assistant", "content": "", "tool_calls": calls}])


def test_preserve(model: MiniCPM5Chat) -> None:
    empty = "<think>\n\n</think>\n\n"
    kept = model.chat_text(CASES["thoughts"][0], think=True, preserve=True)
    dropped = model.chat_text(CASES["thoughts"][0], think=True)
    assert "<think>\nA greeting.\nSay hello.\n</think>\n\nHello!" in kept and "A greeting." not in dropped
    assert f"{empty}Hello!" in dropped
    # a thought written at the start of a reply's content is kept and dropped as the others
    assert "<think>\ninline\n</think>\n\nArithmetic." in kept
    assert f"{empty}Arithmetic." in dropped and "inline" not in dropped
    # a continued last message keeps its own thought
    last = [*THOUGHTS[:2], _user("Again"), _said("Sure", thought="Once more.")]
    cont = model.chat_text(last, think=True, variables={"continue_final_message": "content"})
    assert cont.endswith("<think>\nOnce more.\n</think>\n\nSure") and "A greeting." not in cont
    cont = model.chat_text(last, think=True, variables={"continue_final_message": "reasoning_content"})
    assert cont.endswith("<|im_start|>assistant\n<think>\nOnce more.") and "A greeting." not in cont


def test_keeps_reasoning(model: MiniCPM5Chat) -> None:
    assert keeps_reasoning(str(model.gguf.meta["tokenizer.chat_template"]))
    every = ("{% for m in messages %}{% if m.reasoning_content %}{{ m.reasoning_content }}{% endif %}"
             "{{ m.content }}{% endfor %}")
    assert not keeps_reasoning(every)  # (not of MiniCPM5's calls: Qwen's switch alone says so)
    assert keeps_reasoning(every + '{# <param name=" #}') and keeps_reasoning("{# preserve_thinking #}")
    assert not keeps_reasoning('{% for m in messages %}{{ m.content }}{% endfor %}{# <param name=" #}')
    assert not keeps_reasoning("")
    # (the 1B's template keeps the thoughts after the last question alone)
    assert [keeps_reasoning(str(_open(z).gguf.meta["tokenizer.chat_template"])) for z in SIZES] == [True, False, True]
    assert thought_end(str(model.gguf.meta["tokenizer.chat_template"]), "</think>") == "\n</think>\n\n"


@pytest.mark.parametrize("size", SIZES)
def test_tokens(size: str) -> None:
    """(the 1B's file names another pre-tokenizer, which llama.cpp takes: its texts by the 15B's file, whose vocabulary
    is the same)"""
    require_name(PRE)
    model, file = _open(size), minicpm5_gguf()
    require(file)
    for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
        assert model.gguf.strings(key) == GGUFFile(file).strings(key), key
    for name, (messages, tools, think) in CASES.items():
        text = model.chat_text(messages, think=think, tools=tools, preserve=True)
        ids = model.chat(messages, think=think, tools=tools, preserve=True)
        assert ids == llama_tokenize(file, text), name
        assert ids[0] == 0 and ids.count(0) == 1, name  # (the template's BOS alone)
    raw = "In 2026,  123456 of  3.14159 are\n\n42."
    bos = [0] if model.gguf.meta["tokenizer.ggml.add_bos_token"] else []
    assert model.encode(raw) == bos + llama_tokenize(file, raw)
    said = '<think>\nR\n</think>\n\nA<function name="f"><param name="k">v</param></function>'
    assert model.tokenizer.decode(model.tokenizer.encode(said + "<|im_end|>")) == said  # (the markers kept)
    assert set(model.marks.ids.values()) == set(model.markers)  # (a token each)


@pytest.mark.parametrize(("size", "layers", "temps"), [("15B-A2.5B", 28, (1.0, 1.0)), ("1B", 24, (0.7, 0.9)),
                                                       ("2B", 42, (1.0, 1.0))])
def test_config_sampling(size: str, layers: int, temps: tuple[float, float]) -> None:
    model = _open(size)
    c = model.cfg
    assert c.num_hidden_layers == layers
    if size == SIZES[0]:
        assert isinstance(c, MiniCPM5Config) and (c.n_experts, c.n_experts_used) == (160, 16)
    else:
        assert isinstance(c, LlamaConfig) and (c.num_attention_heads // c.num_key_value_heads, c.head_dim) == (8, 128)
    assert set(model.eos_token_ids) == {1, 130073} and model.bos_token == "<s>"
    for think in (False, True):
        s = model.sampling(think=think)
        assert (round(s.temp, 3), s.top_k, round(s.top_p, 3), s.min_p, s.repeat_penalty) == \
            (temps[think], TOP_K_ALL, 0.95, 0.0, 1.0)
    assert model.thinks and model.parallel and model.thought_first


def test_architecture() -> None:
    """The dense files name the architecture ``llama``: MiniCPM5 by their vocabulary, as no Llama's."""
    llama = llama_gguf("Q4_K_M", "1B")
    require(llama, *(minicpm5_gguf(size=z) for z in SIZES))
    assert [architecture(minicpm5_gguf(size=z)) for z in SIZES] == ["minicpm5_moe", "minicpm5", "minicpm5"]
    assert architecture(llama) == "llama"
