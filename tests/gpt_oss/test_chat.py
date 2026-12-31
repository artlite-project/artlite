"""gpt-oss's host side (models.gpt_oss.chat) on unsloth's Q4_K_M file: the conversation in the form the template takes
(what it would drop or write on the wrong channel), its text and continuations, the prompt's tokens as llama-tokenize's,
the reasoning effort, the sampling and end tokens (no NPU; the file's header alone is read)."""

import functools
import re

import pytest

from artlite.model_config import gpt_oss_gguf
from models.gpt_oss.chat import GptOssChat, harmony_messages
from models.sampling import TOP_K_ALL
from models.server.context import keeps_reasoning, parallel_calls
from models.server.tools import HARMONY, syntax_of

from ..llama_cpp import llama_tokenize
from ..model_files import require

TOOLS = [{"type": "function", "function": {"name": "get_time", "description": "The time in a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, 
                                   "n": {"type": "integer", "enum": [1, 2], "default": 1}},
    "required": ["city"]}}}]


def _call(ident: str, city: str) -> dict[str, object]:
    return {"id": ident, "type": "function", "function": {"name": "get_time", "arguments": {"city": city}}}


def _result(ident: str, text: str) -> dict[str, object]:
    return {"role": "tool", "tool_call_id": ident, "content": text}


def _user(text: str) -> dict[str, object]:
    return {"role": "user", "content": text}


TWO = [{"role": "system", "content": "Be terse."}, {"role": "developer", "content": [{"type": "text", "text": "Now."}]},
       _user("Time?"), {"role": "assistant", "content": "Looking.", "reasoning_content": "Need both.",
                        "tool_calls": [_call("a", "Oslo"), _call("b", "Rome")]},
       _result("b", "10:00"), _result("a", "09:00")]
ANSWERED = [*TWO, {"role": "assistant", "content": "Nine and ten.", "reasoning_content": "Easy."},
            {"role": "system", "content": "Later."}, _user("Thanks")]


def test_messages() -> None:
    """The leading system messages one developer message, a later one the user's; a thought as ``thinking`` on a call
    alone, its content then empty; a message of two calls two, each with its result; an answer without its thought."""
    turns = harmony_messages(ANSWERED)
    assert turns[0] == {"role": "developer", "content": "Be terse.\n\nNow."}
    assert [t["role"] for t in turns] == ["developer", "user", "assistant", "tool", "assistant", "tool", "assistant",
                                          "user", "user"]
    first, second, answer = turns[2], turns[4], turns[6]
    assert first["thinking"] == "Need both." and first["content"] == "" and first["tool_calls"] == [_call("a", "Oslo")]
    assert "thinking" not in second and second["content"] == "" and second["tool_calls"] == [_call("b", "Rome")]
    assert (turns[3]["content"], turns[5]["content"]) == ("09:00", "10:00")  # (by their calls' ids)
    assert "thinking" not in answer and answer["content"] == "Nine and ten."
    assert harmony_messages(ANSWERED[:7], continued=True)[-1]["thinking"] == "Easy."
    in_order = [TWO[2], TWO[3], {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}]
    assert [t.get("content") for t in harmony_messages(in_order) if t["role"] == "tool"] == ["1", "2"]
    silent = harmony_messages([_user("Q"), {"role": "assistant", "content": None, "tool_calls": []}])[-1]
    assert silent == {"role": "assistant", "content": ""}
    with pytest.raises(ValueError, match="text parts"):
        harmony_messages([{"role": "user", "content": [{"type": "image", "image": b""}]}])
    with pytest.raises(ValueError, match="not a list"):
        harmony_messages([{"role": "assistant", "content": "", "tool_calls": "x"}])


def test_results_of_calls() -> None:
    """Calls of one id take a result each; an earlier call's result after a user's message goes back to its call (the
    template names a result after the last call written), the last call's stays where it is."""
    def turn(*idents: str) -> dict[str, object]:
        calls = [{**_call(i, "Oslo"), "function": {"name": f"f{k}", "arguments": {}}} for k, i in enumerate(idents)]
        return {"role": "assistant", "content": "", "tool_calls": calls}

    def written(messages: list[dict[str, object]]) -> list[object]:
        return [t["tool_calls"][0]["function"]["name"] if "tool_calls" in t else t["content"]
                for t in harmony_messages(messages)]

    for ident in ("z", ""):
        same = [_user("q"), turn(ident, ident), _result(ident, "1"), _result(ident, "2")]
        assert written(same) == ["q", "f0", "1", "f1", "2"], ident
    late = [_user("q"), turn("a", "b"), _result("b", "B"), _user("hey"), _result("a", "A")]
    assert written(late) == ["q", "f0", "A", "f1", "B", "hey"]
    assert len(late) == 5  # (the caller's list as it was)
    last = [_user("q"), turn("a", "b"), _result("a", "A"), _user("hey"), _result("b", "B")]
    assert written(last) == ["q", "f0", "A", "f1", "hey", "B"]
    again = [_user("q"), turn("a", "b"), _result("a", "A"), _result("b", "B"), turn("a"), _result("a", "A2")]
    assert written(again) == ["q", "f0", "A", "f1", "B", "f0", "A2"]  # (a later turn's ids are its own)


@functools.cache
def _model() -> GptOssChat:
    require(gpt_oss_gguf())
    return GptOssChat(gpt_oss_gguf())


def test_file() -> None:
    """The file's end tokens (not ``<|end|>``, which ends a message inside a turn), sampling, markers and template."""
    m = _model()
    ids = {t: m.tokenizer.encode(t) for t in ("<|return|>", "<|call|>", "<|endoftext|>", "<|end|>")}
    assert set(m.eos_token_ids) == {ids[t][0] for t in ids if t != "<|end|>"}
    assert sorted(m.marks.ids.values()) == sorted(m.blocks.tokens)
    s = m.sampling()
    assert (s.temp, s.min_p, s.top_p, s.top_k) == (1.0, 0.01, 1.0, TOP_K_ALL)
    template = str(m.gguf.meta["tokenizer.chat_template"])
    assert syntax_of(template) is HARMONY and not parallel_calls(template) and not keeps_reasoning(template)


def test_template() -> None:
    """The template's text of a tool loop, of its answer and of the turns after it, and the tokens of each as
    llama-tokenize's."""
    m = _model()
    loop = m.chat_text(TWO, tools=TOOLS)
    assert "# Instructions\n\nBe terse.\n\nNow.\n\n# Tools" in loop and "n?: number, // default: 1" in loop
    assert loop.endswith(
        "<|start|>user<|message|>Time?<|end|><|start|>assistant<|channel|>analysis<|message|>Need both.<|end|>"
        '<|start|>assistant to=functions.get_time<|channel|>commentary json<|message|>{"city": "Oslo"}<|call|>'
        "<|start|>functions.get_time to=assistant<|channel|>commentary<|message|>09:00<|end|>"
        '<|start|>assistant to=functions.get_time<|channel|>commentary json<|message|>{"city": "Rome"}<|call|>'
        "<|start|>functions.get_time to=assistant<|channel|>commentary<|message|>10:00<|end|><|start|>assistant")
    later = m.chat_text(ANSWERED, tools=TOOLS)
    assert "Need both." not in later and "Easy." not in later and "Looking." not in later
    assert later.endswith("<|start|>assistant<|channel|>final<|message|>Nine and ten.<|end|>"
                          "<|start|>user<|message|>Later.<|end|>"
                          "<|start|>user<|message|>Thanks<|end|><|start|>assistant")
    for text, messages in ((loop, TWO), (later, ANSWERED)):
        date = re.compile(r"Current date: \d{4}-\d\d-\d\d")
        assert date.search(text)
        ids = m.chat(messages, tools=TOOLS)
        assert ids == m.tokenizer.encode(text) == llama_tokenize(gpt_oss_gguf(), text)


def test_continuation() -> None:
    """A continued answer and a continued thought end where their text does."""
    m = _model()

    def cont(what: str, content: str, thought: str | None = None) -> str:
        last = {"role": "assistant", "content": content, **({"reasoning_content": thought} if thought else {})}
        return m.chat_text([_user("Q"), last], variables={"continue_final_message": what})

    head = "<|start|>user<|message|>Q<|end|><|start|>assistant<|channel|>"
    assert cont("content", "Par", "Th").endswith(f"{head}analysis<|message|>Th<|end|><|start|>assistant<|channel|>final"
                                                 "<|message|>Par")
    assert cont("content", "Par").endswith(f"{head}final<|message|>Par")
    assert cont("reasoning_content", "", "Th").endswith(f"{head}analysis<|message|>Th")
    assert cont("reasoning_content", "").endswith(f"{head}analysis<|message|>")
    with pytest.raises(ValueError, match="after a message"):
        m.chat_text([{"role": "assistant", "content": ""}], variables={"continue_final_message": "reasoning_content"})


def test_reasoning_effort() -> None:
    """The trained levels as given, what clients send besides as one of them, another the template's default; ``think``
    changes nothing."""
    m = _model()

    def level(**variables: object) -> str:
        text = m.chat_text([_user("Q")], variables=variables)
        return re.search(r"Reasoning: (\w+)", text)[1]  # ty: ignore[not-subscriptable]

    assert level() == "medium" == level(reasoning_effort="banana")
    for effort, want in (("low", "low"), ("medium", "medium"), ("high", "high"), ("none", "low"), ("minimal", "low"),
                         ("xhigh", "high"), ("max", "high")):
        assert level(reasoning_effort=effort) == want, effort
    assert m.chat_text([_user("Q")], think=True, preserve=True) == m.chat_text([_user("Q")])
