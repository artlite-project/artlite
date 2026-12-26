"""artlite-server's Anthropic Messages and OpenAI Responses routes on the host (no NPU), with test_server's scripted
fake model: the responses and their streams, the conversions on requests shaped as Claude Code's and Codex's, the
stored responses, the errors, and the SDKs' own stream parsers (anthropic, openai)."""

import functools
import json
import re
from collections.abc import Iterator

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from models.server.agents import Block, Blocks, Store, anthropic_chat, arguments, billing, tool_result
from models.server.prompt import CALL, loads_tools, takes_parts
from models.server.tools import ToolCall

from .fakes import (
    QWEN,
    TOOLS_TEMPLATE,
    WEATHER,
    FakeModel,
    FakeNpu,
    app_of,
    call_pieces,
    chat,
    live,
    make,
    rest_of,
    wait_ready,
)

# a template that takes a system message only first, as Qwen's (the fake model renders the prompt its own way)
FIRST = "{% for m in messages %}{% if m.role == 'system' and not loop.first %}" \
    "{{ raise_exception('System message must be at the beginning.') }}{% endif %}{% endfor %}" + TOOLS_TEMPLATE
TOOL = {"name": "get_weather", "description": "The weather in a city", "input_schema": WEATHER["function"]["parameters"]}
FUNCTION = {"type": "function", "name": "get_weather", "parameters": WEATHER["function"]["parameters"], "strict": False}
THOUGHT = ["Checking", " the", " sky", "\n", "</think>", "\n\n"]
REPLY = THOUGHT + ["Let", " me", " look.", "\n\n"] + call_pieces("get_weather", city="Paris", days="3")


@pytest.fixture
def agent() -> Iterator[tuple[FakeModel, FakeNpu, TestClient]]:
    """A thinking Qwen-like fake with tool calls, whose template takes a system message only first."""
    model, npu, engine = make(reasoning=QWEN)
    with TestClient(app_of(engine, template=FIRST)) as client:
        assert wait_ready(engine, 5)
        yield model, npu, client


def named(r: httpx.Response) -> list[tuple[str, dict]]:
    """A stream's named events: (event, data)."""
    out = []
    for block in r.text.split("\n\n"):
        if block in ("", ":"):
            continue
        name, data = block.split("\n")
        assert name.startswith("event: ") and data.startswith("data: "), block
        out.append((name[7:], json.loads(data[6:])))
        assert out[-1][1]["type"] == out[-1][0]
    return out


def messages(client: TestClient, content: str | list[dict], **body: object) -> httpx.Response:
    msgs = [{"role": "user", "content": content}] if isinstance(content, str) else content
    return client.post("/v1/messages", json={"model": "m", "max_tokens": 200, "messages": msgs, **body})


def responses(client: TestClient, inputs: str | list[dict], **body: object) -> httpx.Response:
    return client.post("/v1/responses", json={"model": "m", "input": inputs, **body})


def test_arguments_too_deep() -> None:
    """A call's JSON text nested past Python's recursion limit gives no arguments."""
    assert arguments(Block("call", 0, '{"a":' * 100_000)) == {}
    assert arguments(Block("call", 0, '{"a": 1}')) == {"a": 1}


def test_blocks() -> None:
    """Parts as the ordered blocks of a message: another kind, or another call, opens the next block."""
    b = Blocks()
    changes = b.feed([("reasoning_content", "a"), ("reasoning_content", "b"), ("content", "c"),
                      ("tool_call", ToolCall(0, "call_1", "f", "{")), ("tool_call", ToolCall(0, arguments="}")),
                      ("tool_call", ToolCall(1, "call_2", "g", "{}")), ("content", "d")]) + b.end()
    assert [(w, x.kind, x.index, t) for w, x, t in changes] == [
        ("start", "thinking", 0, ""), ("delta", "thinking", 0, "a"), ("delta", "thinking", 0, "b"),
        ("stop", "thinking", 0, ""), ("start", "text", 1, ""), ("delta", "text", 1, "c"), ("stop", "text", 1, ""),
        ("start", "call", 2, ""), ("delta", "call", 2, "{"), ("delta", "call", 2, "}"), ("stop", "call", 2, ""),
        ("start", "call", 3, ""), ("delta", "call", 3, "{}"), ("stop", "call", 3, ""),
        ("start", "text", 4, ""), ("delta", "text", 4, "d"), ("stop", "text", 4, "")]
    assert [x.kind for x in b.complete(1)] == ["thinking", "text", "call", "text"]
    assert b.text("text") == "cd"


# ----------------------------------------------------------------------
# Anthropic's Messages
# ----------------------------------------------------------------------


def test_messages(agent: tuple) -> None:
    """A thought, text and a call as content blocks; stop_reason, usage with the cached tokens."""
    _model, npu, client = agent
    npu.replies = [REPLY, ["Sunny", "."]]
    body = {"tools": [TOOL], "thinking": {"type": "enabled", "budget_tokens": 2048}}
    r = messages(client, "Weather?", **body).json()
    assert r["type"] == "message" and r["role"] == "assistant" and r["id"].startswith("msg_") and r["model"] == "fake"
    thought, text, call = r["content"]
    assert thought == {"type": "thinking", "thinking": "Checking the sky", "signature": ""}
    assert text == {"type": "text", "text": "Let me look."}
    assert call["type"] == "tool_use" and call["name"] == "get_weather" and call["input"] == {"city": "Paris", "days": 3}
    assert r["stop_reason"] == "tool_use" and r["stop_sequence"] is None
    u = r["usage"]
    assert u["output_tokens"] == len(REPLY) + 1 and u["cache_read_input_tokens"] == 0 and u["input_tokens"] > 0
    turn = [{"role": "user", "content": "Weather?"}, {"role": "assistant", "content": r["content"]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "Sunny"}]}]
    r2 = messages(client, turn, tools=[TOOL], thinking={"type": "disabled"}).json()
    assert r2["content"] == [{"type": "text", "text": "Sunny."}] and r2["stop_reason"] == "end_turn"
    assert r2["usage"]["cache_read_input_tokens"] > 0  # (the second turn continued the cache)


def test_messages_stream(agent: tuple) -> None:
    """Anthropic's events: message_start with the usage, each block closed before the next (a thought's signature
    first), the call's arguments as partial JSON, message_delta's stop_reason."""
    _model, npu, client = agent
    npu.replies = [REPLY]
    evs = named(messages(client, "Weather?", stream=True, tools=[TOOL], thinking={"type": "adaptive"}))
    names = [n for n, _ in evs]
    assert names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"]
    start = evs[0][1]["message"]
    assert start["content"] == [] and start["stop_reason"] is None and start["usage"]["output_tokens"] == 0
    blocks: dict[int, dict] = {}
    open_index = None
    for name, d in evs[1:-2]:
        if name == "ping":
            continue
        if name == "content_block_start":
            assert open_index is None and d["index"] == len(blocks)
            open_index, blocks[d["index"]] = d["index"], {**d["content_block"], "deltas": []}
        elif name == "content_block_delta":
            assert d["index"] == open_index
            blocks[open_index]["deltas"].append(d["delta"])
        else:
            assert name == "content_block_stop" and d["index"] == open_index
            open_index = None
    assert [b["type"] for b in blocks.values()] == ["thinking", "text", "tool_use"]
    thought, text, call = blocks.values()
    assert "".join(x.get("thinking", "") for x in thought["deltas"]) == "Checking the sky"
    assert thought["deltas"][-1] == {"type": "signature_delta", "signature": ""}
    assert "".join(x["text"] for x in text["deltas"]) == "Let me look."
    assert call["name"] == "get_weather" and call["input"] == {}
    assert json.loads("".join(x["partial_json"] for x in call["deltas"])) == {"city": "Paris", "days": 3}
    end = evs[-2][1]
    assert end["delta"] == {"stop_reason": "tool_use", "stop_sequence": None}
    assert end["usage"]["output_tokens"] == len(REPLY) + 1


def test_messages_conversion(agent: tuple) -> None:
    """A Claude Code conversation: the system blocks joined, the billing header's stamps fixed; an assistant's thought,
    text and calls one message; tool results where they stand, before the text after them; a system message between
    the turns as a user message (the template takes one only first)."""
    model, npu, client = agent
    system = [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.286.9d6; cc_entrypoint=sdk-cli;"},
              {"type": "text", "text": "You are an agent.", "cache_control": {"type": "ephemeral"}}]
    turns = [
        {"role": "user", "content": [{"type": "text", "text": "Fix it."}]},
        {"role": "system", "content": "# Environment"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Look first.", "signature": ""},
            {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a.py"}},
            {"type": "tool_use", "id": "t2", "name": "Read", "input": {"path": "b.py"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "A"},
            {"type": "tool_result", "tool_use_id": "t2", "is_error": True,
             "content": [{"type": "text", "text": "B"}, {"type": "text", "text": "2"}]},
            {"type": "text", "text": "<system-reminder>x</system-reminder>"}]},
        {"role": "system", "content": "", "output_config": {"effort": "high"}},
        {"role": "system", "content": [{"type": "text", "text": "<total_tokens>9</total_tokens>"}]}]
    npu.replies = [["Done", "."]]
    r = messages(client, turns, system=system, tools=[TOOL, {"type": "web_search_20250305", "name": "web_search"}],
                 thinking={"type": "disabled"})
    assert r.status_code == 200, r.text
    rendered, tools = model.rendered
    assert [t["function"]["name"] for t in tools] == ["get_weather"]
    assert [(m["role"], m["content"]) for m in rendered] == [
        ("system", "x-anthropic-billing-header: cc_version=2.1.286; cc_entrypoint=sdk-cli;You are an agent."),
        ("user", "Fix it."), ("user", "# Environment"), ("assistant", "Reading."), ("tool", "A"),
        ("tool", "Error: B2"),
        ("user", "<system-reminder>x</system-reminder>"), ("user", "<total_tokens>9</total_tokens>")]
    assistant = rendered[3]
    assert assistant["reasoning_content"] == "Look first."
    assert [(c["id"], c["function"]["arguments"]) for c in assistant["tool_calls"]] == \
        [("t1", {"path": "a.py"}), ("t2", {"path": "b.py"})]
    assert [m.get("tool_call_id") for m in rendered[4:6]] == ["t1", "t2"]
    assert "<think>\n\n</think>" in model.tokenizer.decode_bytes(npu.seq).decode()  # (thinking disabled)
    assert billing("x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You") == \
        "x-anthropic-billing-header: cc_version=2.1.101; cc_entrypoint=cli; cch=fffff;You"
    assert billing("x-anthropic-billing-header: cc_version=2.1.311.2db; cc_entrypoint=sdk-cli; cc_workload=cron;") == \
        "x-anthropic-billing-header: cc_version=2.1.311; cc_entrypoint=sdk-cli;"  # (a scheduled wakeup's request)


def test_tool_results() -> None:
    """A result's content: a failed tool's says so where its first line does not (Claude Code's own texts mostly do); a
    PDF is a line that says it cannot be read, a text document its text."""
    text = [{"type": "text", "text": "unknown station"}]
    assert tool_result(text, error=False) == "unknown station" and tool_result(None, error=False) == ""
    assert tool_result(text, error=True) == "Error: unknown station" and tool_result(None, error=True) == "Error: "
    for said in ("<tool_use_error>InputValidationError: x</tool_use_error>", "ERROR 3", "\nTypeError: x\n at y"):
        assert tool_result(said, error=True) == said
    assert tool_result("Exit code 1\nerror: x", error=True) == "Error: Exit code 1\nerror: x"
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
    parts = tool_result([image], error=True)
    assert [p["type"] for p in parts] == ["text", "image_url"]
    pdf = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}}
    out = tool_result([{"type": "text", "text": "PDF file read: t.pdf. "}, pdf], error=False)
    assert out.startswith("PDF file read: t.pdf. [application/pdf: you cannot see its content") and "JVBE" not in out
    assert tool_result([{"type": "document", "source": {"type": "text", "data": "x = 1"}}], error=False) == "x = 1"


def deferred_tool(name: str) -> dict:
    return {"name": name, "description": f"The {name}", "defer_loading": True,
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


SEARCH = {"name": "ToolSearch", "description": "Fetches tools", "input_schema": {
    "type": "object", "properties": {"query": {"type": "string"}}}}
RAIN, TIDES = "mcp__toy__get_rainfall", "mcp__toy__get_tides"
SEARCHED = [  # (Claude Code's: a search, its result, the text after it)
    {"role": "user", "content": "Rain?"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "ToolSearch",
                                       "input": {"query": f"select:{RAIN},{TIDES}"}}]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "tool_reference", "tool_name": RAIN},
                                                                 {"type": "tool_reference", "tool_name": TIDES}]},
        {"type": "text", "text": "Tool loaded."}]}]


def test_messages_deferred(agent: tuple) -> None:
    """Claude Code's tool search: a deferred tool is not in the prompt's tools until a search's result names it, and may
    be called; so may one whose result a compaction dropped. A tool that is gone, and Anthropic's own search tool
    (nothing is deferred)."""
    model, npu, client = agent
    npu.replies = [["a"], call_pieces(RAIN, city="Paris"), call_pieces(RAIN, city="Paris"), ["b"], ["c"]]
    off = {"thinking": {"type": "disabled"}}
    tools = [SEARCH, deferred_tool("DeferredToolPlaceholder")]
    assert messages(client, "Rain?", tools=tools, **off).status_code == 200
    assert [t["function"]["name"] for t in model.rendered[1]] == ["ToolSearch"]
    tools += [deferred_tool(RAIN), deferred_tool(TIDES)]
    r = messages(client, SEARCHED, tools=tools, **off).json()
    rendered, head = model.rendered
    assert [t["function"]["name"] for t in head] == ["ToolSearch", RAIN, TIDES]
    assert head[1] == {"type": "function", "function": {
        "name": RAIN, "description": f"The {RAIN}", "parameters": deferred_tool(RAIN)["input_schema"]}}
    assert [m["role"] for m in rendered] == ["user", "assistant", "tool", "user"]
    assert [m["content"] for m in rendered[2:]] == [f"Loaded: {RAIN}, {TIDES}. {CALL}", "Tool loaded."]
    (call,) = r["content"]
    assert call["type"] == "tool_use" and call["name"] == RAIN and call["input"] == {"city": "Paris"}
    (call,) = messages(client, "Go on.", tools=tools, **off).json()["content"]
    assert call["name"] == RAIN and [t["function"]["name"] for t in model.rendered[1]] == ["ToolSearch"]
    assert messages(client, SEARCHED, tools=tools[:3], **off).status_code == 200
    assert model.rendered[0][2]["content"] == f"Loaded: {RAIN}. {CALL}\nThe tool {TIDES} is no longer available."
    own = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
    assert messages(client, "Rain?", tools=[own, SEARCH, deferred_tool(RAIN)], **off).status_code == 200
    assert [t["function"]["name"] for t in model.rendered[1]] == ["ToolSearch", RAIN]


def test_deferred_template() -> None:
    """A template that takes deferred tools itself (LFM3's form) gets them and the result's references as they are;
    chat completions take the same form (llama-server's), ``defer_loading`` on the tool or its function."""
    template = (
        "{% macro text(c) %}{% if c is string %}{{ c }}{% else %}{% for p in c %}{% if p.type == 'tool_reference' %}"
        "{% for t in tools if t.function.name == p.name %}{{ t.function | tojson }}{% endfor %}"
        "{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endmacro %}"
        "{% for t in tools or [] if not t.defer_loading %}{{ t.function | tojson }}{% endfor %}"
        "{% for m in messages %}{{ text(m.content) }}{% endfor %}") + "{# <tool_call> <function= <parameter= #}"
    assert loads_tools(template) and not loads_tools(FIRST) and not loads_tools(TOOLS_TEMPLATE)
    model, _npu, engine = make()
    with TestClient(app_of(engine, template=template)) as client:
        assert wait_ready(engine, 5)
        tools = [SEARCH, deferred_tool(RAIN), deferred_tool(TIDES)]
        assert messages(client, SEARCHED, tools=tools).status_code == 200
        rendered, given = model.rendered
        assert rendered[2]["content"] == [{"type": "tool_reference", "name": RAIN}, {"type": "tool_reference", "name": TIDES}]
        assert [t.get("defer_loading", False) for t in given] == [False, True, True]
        turns = [{"role": "user", "content": "Q"},
                 {"role": "tool", "tool_call_id": "c", "content": [{"type": "tool_reference", "name": "get_weather"}]}]
        for tool in ({**WEATHER, "defer_loading": True},
                     {"type": "function", "function": {**WEATHER["function"], "defer_loading": True}}):
            assert chat(client, turns, tools=[tool]).status_code == 200
            rendered, given = model.rendered
            assert rendered[1]["content"] == turns[1]["content"] and given[0]["defer_loading"] is True


def test_result_parts() -> None:
    """A template that joins a user's text parts but prints a tool result's list as it is (Spark-X's), or as JSON: the
    result as text. A reference without a name fails."""
    turn = "{% for m in messages %}{% if m.role == 'tool' %}{{ m.content RESULT }}{% elif m.content is string %}" \
        "{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}{% endfor %}" + TOOLS_TEMPLATE
    for result in ("", "| tojson"):
        template = turn.replace("RESULT", result)
        assert takes_parts(template) and not takes_parts(template, result=True) and not loads_tools(template)
        model, _npu, engine = make()
        with TestClient(app_of(engine, template=template)) as client:
            assert wait_ready(engine, 5)
            assert messages(client, SEARCHED, tools=[SEARCH, deferred_tool(RAIN), deferred_tool(TIDES)]).status_code == 200
            rendered = model.rendered[0]
            assert rendered[2]["content"] == f"Loaded: {RAIN}, {TIDES}. {CALL}"
            turns = [{"role": "user", "content": "Q"}, {"role": "tool", "tool_call_id": "c", "content": [
                {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
            assert chat(client, turns).status_code == 200 and model.rendered[0][1]["content"] == "a\nb"
            for bad in ({"type": "tool_reference"}, {"type": "tool_reference", "name": ["f"]}):
                turns[1]["content"] = [bad]
                r = chat(client, turns, tools=[WEATHER])
                assert r.status_code == 400 and "tool_reference" in r.json()["error"]["message"]


def test_converted_fields(agent: tuple) -> None:
    """The fields of either API that have another form in a chat request are not taken over as they are."""
    model, _npu, client = agent
    assert messages(client, "Q", tools=[{"type": "bash_20250124", "name": "bash"}], thinking={"type": "disabled"}
                    ).status_code == 200
    assert model.rendered[1] is None and [m["content"] for m in model.rendered[0]] == ["Q"]


def test_own_fields(agent: tuple) -> None:
    """llama-server's fields on both APIs: under their own names, and in ``extra_params`` over them; its ``timings``."""
    _model, npu, client = agent
    off = {"thinking": {"type": "disabled"}}
    for ask in (functools.partial(messages, client, "Q", **off), functools.partial(responses, client, "Q")):
        npu.replies = [["a", " b", " stop", " c"]] * 3
        for body in ({"stop": [" stop"]}, {"stop": ["zz"], "extra_params": {"stop": [" stop"]}}):
            r = ask(**body)
            assert r.status_code == 200, r.text
            r = r.json()
            text = r["content"][0]["text"] if "content" in r else r["output"][-1]["content"][0]["text"]
            assert text == "a b" and r["timings"]["predicted_n"] > 0
        assert named(ask(stream=True))[-1][1]["timings"]["predicted_n"] > 0
        r = ask(extra_params=[1])
        assert r.status_code == 400 and r.json()["error"]["message"] == "extra_params: not an object"
        assert ask(extra_params={"id_slot": 7}).status_code == 400 and ask(id_slot=7).status_code == 400


def test_messages_blocks(agent: tuple) -> None:
    """Documents and search results are text; the calls of Anthropic's server tools in a history, and block types of
    later versions, are left out; so is a system message without a text."""
    model, _npu, client = agent
    pdf = {"type": "document", "title": "Paper", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA"}}
    note = {"type": "document", "title": "Notes", "context": "Mine", "source": {"type": "text", "data": "x = 1"}}
    found = {"type": "search_result", "source": "http://a", "title": "A", "content": [{"type": "text", "text": "Found."}]}
    history = [{"role": "user", "content": [note, found, pdf, {"type": "text", "text": "Read."}]},
               {"role": "assistant", "content": [{"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
                                                 {"type": "web_search_tool_result", "tool_use_id": "s", "content": []},
                                                 {"type": "text", "text": "Read it."}]},
               {"role": "system", "content": []}, {"role": "user", "content": "Go on."}]
    assert messages(client, history, thinking={"type": "disabled"}).status_code == 200
    first, second, third = model.rendered[0]
    assert (second["content"], third["content"]) == ("Read it.", "Go on.")
    for text in ("Notes", "Mine", "x = 1", "A", "http://a", "Found.", "you cannot see its content", "Read."):
        assert text in first["content"], text


def test_messages_default_thinking() -> None:
    """A request without ``thinking``: the server's default decides, whatever its effort; none for a structured answer."""
    schema = {"format": {"type": "json_schema", "schema": {"type": "object", "properties": {}}}}
    for rea in ("on", "off", "auto"):
        model, _npu, engine = make(reasoning=QWEN)
        with TestClient(app_of(engine, template=FIRST, reasoning=rea)) as client:
            assert wait_ready(engine, 5)
            messages(client, "Q")
            default = model.thought
            for config in ({"effort": "high"}, {"effort": "low"}):
                assert messages(client, "Q", output_config=config).status_code == 200
                assert model.thought is default, (rea, config)
            assert messages(client, "Q", output_config=schema).status_code == 200 and model.thought is False
            for thinking, want in (("enabled", True), ("disabled", False)):
                messages(client, "Q", thinking={"type": thinking}, output_config={"effort": "high"})
                assert model.thought is want


def test_messages_thinking() -> None:
    """Anthropic's thinking budget and effort as llama-server takes them: enabled's budget_tokens (10000 where it names
    none) is the thought's budget, output_config.effort the reasoning_effort."""
    body = {"messages": [{"role": "user", "content": "Q"}], "max_tokens": 9}
    out = anthropic_chat({**body, "thinking": {"type": "enabled", "budget_tokens": 512}}, print)
    assert out["thinking_budget_tokens"] == 512 and out["chat_template_kwargs"] == {"enable_thinking": True}
    out = anthropic_chat({**body, "thinking": {"type": "enabled"}, "output_config": {"effort": "high"}}, print)
    assert out["thinking_budget_tokens"] == 10000 and out["reasoning_effort"] == "high"
    assert "thinking_budget_tokens" not in anthropic_chat({**body, "thinking": {"type": "adaptive"}}, print)
    for given, want in [({"enable_thinking": False}, False), ({"enable_thinking": None}, True)]:  # (null: not given)
        out = anthropic_chat({**body, "thinking": {"type": "enabled"}, "chat_template_kwargs": given}, print)
        assert out["chat_template_kwargs"] == {"enable_thinking": want}


def test_messages_tool_choice(agent: tuple) -> None:
    """any: a call is forced; tool: that function's call alone; none: the call stays text; stop_sequences."""
    _model, npu, client = agent
    npu.replies = [rest_of("<tool_call>\n<function=", "get_weather", city="Oslo")]
    r = messages(client, "Q", tools=[TOOL], tool_choice={"type": "any"}).json()
    assert [c["type"] for c in r["content"]] == ["tool_use"] and r["stop_reason"] == "tool_use"
    npu.replies = [rest_of("<tool_call>\n<function=get_weather>\n", "get_weather", city="X") + ["\n"] +
                   call_pieces("get_weather", city="Y")]
    r = messages(client, "Q", tools=[TOOL], tool_choice={"type": "tool", "name": "get_weather"}).json()
    assert [c["input"] for c in r["content"]] == [{"city": "X"}]
    npu.replies = [call_pieces("get_weather", city="X")]  # (greedy: where the opener is banned, the lowest token)
    r = messages(client, "Q", tools=[TOOL], tool_choice={"type": "none"}, temperature=0).json()
    assert all(c["type"] != "tool_use" and "<tool_call>" not in c.get("text", "") for c in r["content"])
    npu.replies = [["One", " STOP", " two"]]
    r = messages(client, "Q", stop_sequences=["STOP"]).json()
    assert r["content"] == [{"type": "text", "text": "One"}]
    assert (r["stop_reason"], r["stop_sequence"]) == ("stop_sequence", "STOP")
    npu.replies = [["a", " b", " c"]]
    r = messages(client, "Q", max_tokens=2).json()
    assert r["stop_reason"] == "max_tokens"


def test_count_tokens(agent: tuple) -> None:
    model, _npu, client = agent
    r = client.post("/v1/messages/count_tokens", json={"model": "m", "messages": [{"role": "user", "content": "a b"}],
                                                       "tools": [TOOL]})
    assert r.json() == {"input_tokens": len(model.chat([{"role": "user", "content": "a b"}],
                                                       tools=[{"type": "function", "function": {
                                                           "name": "get_weather"}}]))}


def test_messages_errors(agent: tuple) -> None:
    """Errors in Anthropic's shape; an overflow in the words Claude Code reads."""
    _model, _npu, client = agent
    r = messages(client, "Search.", tools=[{"type": "web_search_20250305", "name": "web_search"}])
    assert r.status_code == 400 and r.json()["type"] == "error"
    assert r.json()["error"] == {"type": "invalid_request_error", "message": "web search is not available on this server"}
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
    r = messages(client, [{"role": "user", "content": [image]}])
    assert r.status_code == 400 and r.json()["error"]["message"] == "fake does not support image input."
    r = client.post("/v1/messages", json={"model": "m", "messages": "nope"})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    r = messages(client, "Q", chat_template_kwargs=[1])
    assert r.status_code == 400 and r.json()["error"]["message"] == "chat_template_kwargs: not an object"
    r = messages(client, "word " * 600)
    assert r.status_code == 400
    m = re.search(r"prompt is too long[^0-9]*(\d+)\s*tokens?\s*>\s*(\d+)", r.json()["error"]["message"],
                  re.IGNORECASE)  # (Claude Code's pattern)
    assert m and int(m[1]) > int(m[2]) == 512
    assert client.post("/v1/chat/completions", json={"messages": "nope"}).json()["error"]["code"] == 400


def test_anthropic_sdk() -> None:
    """The anthropic package's stream parser on a live server: the final message it assembles."""
    import anthropic
    _model, npu, engine = make(reasoning=QWEN)
    with live(engine, template=FIRST) as url:
        client = anthropic.Anthropic(base_url=url, api_key="none")
        npu.replies = [REPLY, REPLY]
        args = {"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "Weather?"}],
                "tools": [TOOL], "thinking": {"type": "enabled", "budget_tokens": 1024}}
        with client.messages.stream(**args) as stream:
            text = "".join(stream.text_stream)
            final = stream.get_final_message()
        assert text == "Let me look." and final.stop_reason == "tool_use"
        assert [b.type for b in final.content] == ["thinking", "text", "tool_use"]
        assert final.content[0].thinking == "Checking the sky" and final.content[2].input == {"city": "Paris",
                                                                                               "days": 3}
        whole = client.messages.create(**args)
        assert [b.type for b in whole.content] == ["thinking", "text", "tool_use"]


# ----------------------------------------------------------------------
# OpenAI's Responses
# ----------------------------------------------------------------------


def test_responses(agent: tuple) -> None:
    """Output items: reasoning, message, function_call; usage; incomplete at max_output_tokens."""
    _model, npu, client = agent
    npu.replies = [REPLY, ["a", " b", " c"]]
    r = responses(client, "Weather?", tools=[FUNCTION], reasoning={"effort": "low"},
                  include=["reasoning.encrypted_content"]).json()
    assert r["object"] == "response" and r["status"] == "completed" and r["id"].startswith("resp_")
    thought, message, call = r["output"]
    assert thought["type"] == "reasoning" and thought["content"] == [{"type": "reasoning_text",
                                                                     "text": "Checking the sky"}]
    assert thought["encrypted_content"] == "" and thought["summary"] == []
    assert message["type"] == "message" and message["role"] == "assistant"
    assert message["content"][0]["type"] == "output_text" and message["content"][0]["text"] == "Let me look."
    assert call["type"] == "function_call" and call["name"] == "get_weather" and call["id"].startswith("fc_")
    assert call["call_id"].startswith("call_") and json.loads(call["arguments"]) == {"city": "Paris", "days": 3}
    u = r["usage"]
    assert u["output_tokens"] == len(REPLY) + 1 and u["total_tokens"] == u["input_tokens"] + u["output_tokens"]
    assert r["tools"] == [FUNCTION] and r["reasoning"] == {"effort": "low"}
    r = responses(client, "Count", max_output_tokens=2).json()
    assert r["status"] == "incomplete" and r["incomplete_details"] == {"reason": "max_output_tokens"}


def test_responses_custom() -> None:
    """A Responses custom tool (a Lark grammar's input): its call a custom_tool_call item, its input streamed
    (custom_tool_call_input.delta, .done; the openai SDK's types); the call and its output in the next request's
    history as the template's function call and a tool message."""
    calc = 'start: expr\nexpr: NUM (OP NUM)*\nNUM: /[0-9]+/\nOP: "+" | "-"\n'
    tool = {"type": "custom", "name": "calc", "description": "Arithmetic",
            "format": {"type": "grammar", "syntax": "lark", "definition": calc}}
    forced, choice = "<tool_call>\n<function=calc>\n", {"type": "custom", "name": "calc"}
    model, npu, engine = make(chars=True)
    with live(engine, template=TOOLS_TEMPLATE) as url, httpx.Client(base_url=url) as client:
        npu.replies = [rest_of(forced, "calc", input="7-2")]
        r = responses(client, "Q", tools=[tool], tool_choice=choice).json()
        (item,) = r["output"]
        assert item["type"] == "custom_tool_call" and item["name"] == "calc" and item["input"] == "7-2"
        assert item["id"].startswith("ctc_") and item["call_id"].startswith("call_")
        npu.replies = [rest_of(forced, "calc", input="7-2")]
        evs = named(responses(client, "Q", tools=[tool], tool_choice=choice, stream=True))
        (done,) = [d for n, d in evs if n == "response.custom_tool_call_input.done"]
        assert "".join(d["delta"] for n, d in evs if n == "response.custom_tool_call_input.delta") == done["input"]
        assert done["input"] == "7-2" and not any(n.startswith("response.function_call") for n, _ in evs)
        npu.replies = [list("Five.")]
        out = [{"type": "custom_tool_call_output", "call_id": item["call_id"], "output": "5"}]
        assert responses(client, out, previous_response_id=r["id"], tools=[tool]).status_code == 200
        msgs = model.rendered[0]
        assert msgs[-2]["tool_calls"][0]["function"] == {"name": "calc", "arguments": {"input": "7-2"}}
        assert msgs[-1]["role"] == "tool"
        npu.replies = [rest_of(forced, "calc", input="9")]
        oc = openai.OpenAI(base_url=f"{url}/v1", api_key="none")
        sdk = oc.responses.create(model="m", input="Q", tools=[tool], tool_choice=choice)
        assert sdk.output[0].type == "custom_tool_call" and sdk.output[0].input == "9"


def test_responses_stream(agent: tuple) -> None:
    """The Responses events: numbered from 0, each item added, its deltas, its .done events when it ends, then
    response.completed with the whole response."""
    _model, npu, client = agent
    npu.replies = [REPLY]
    evs = named(responses(client, "Weather?", tools=[FUNCTION], stream=True, reasoning={"effort": "high"}))
    assert [d["sequence_number"] for _, d in evs] == list(range(len(evs)))
    names = [n for n, _ in evs]
    assert names[:2] == ["response.created", "response.in_progress"] and names[-1] == "response.completed"
    assert evs[0][1]["response"]["status"] == "in_progress" and evs[0][1]["response"]["output"] == []
    added = [d for n, d in evs if n == "response.output_item.added"]
    done = [d for n, d in evs if n == "response.output_item.done"]
    assert [d["output_index"] for d in added] == [0, 1, 2] == [d["output_index"] for d in done]
    assert [d["item"]["type"] for d in done] == ["reasoning", "message", "function_call"]
    assert names.index("response.output_item.done") < names.index("response.output_text.delta")  # (in order)
    assert "".join(d["delta"] for n, d in evs if n == "response.reasoning_text.delta") == "Checking the sky"
    assert "".join(d["delta"] for n, d in evs if n == "response.output_text.delta") == "Let me look."
    args = "".join(d["delta"] for n, d in evs if n == "response.function_call_arguments.delta")
    (fdone,) = [d for n, d in evs if n == "response.function_call_arguments.done"]
    assert fdone["arguments"] == args == done[2]["item"]["arguments"] and fdone["item_id"] == done[2]["item"]["id"]
    for n, d in evs:
        if "item_id" in d:
            assert d["item_id"] == added[d["output_index"]]["item"]["id"], n
    final = evs[-1][1]["response"]
    assert final["output"] == [d["item"] for d in done] and final["usage"]["output_tokens"] == len(REPLY) + 1


CUT = [*THOUGHT, "Let", " me", " look.", "\n\n", *call_pieces("get_weather", city="Paris")[:46]]


def test_responses_cut(agent: tuple) -> None:
    """A response that a limit cut: a text or a thought incomplete, a call left out, with no ``.done`` event (a client
    runs a call at that); the reason tells the request's limit from a full context."""
    _model, npu, client = agent
    npu.replies = [CUT, CUT, CUT, ["a", " b", " c", " d"], [" w"] * 600, [" w"] * 600]
    body = {"tools": [FUNCTION], "reasoning": {"effort": "high"}}
    r = responses(client, "Q", max_output_tokens=len(CUT), **body).json()
    assert (r["status"], r["incomplete_details"], r["completed_at"]) == ("incomplete", {"reason": "max_output_tokens"}, None)
    assert [(i["type"], i["status"]) for i in r["output"]] == [("reasoning", "completed"), ("message", "completed")]
    evs = named(responses(client, "Q", max_output_tokens=len(CUT), stream=True, **body))
    names = [n for n, _ in evs]
    assert names[-1] == "response.incomplete"
    assert [i["type"] for i in evs[-1][1]["response"]["output"]] == ["reasoning", "message"]
    assert "response.function_call_arguments.delta" in names and "response.function_call_arguments.done" not in names
    assert [d["item"]["type"] for n, d in evs if n == "response.output_item.done"] == ["reasoning", "message"]
    r = responses(client, "Q", max_output_tokens=3, **body).json()
    assert [(i["type"], i["status"]) for i in r["output"]] == [("reasoning", "incomplete")]
    r = responses(client, "Q", max_output_tokens=3).json()
    assert [(i["type"], i["status"]) for i in r["output"]] == [("message", "incomplete")]
    for limit in ({}, {"max_output_tokens": 2000}):
        r = responses(client, "Q", **limit).json()
        assert (r["status"], r["incomplete_details"]) == ("incomplete", {"reason": "context_limit"}), limit
    r = responses(client, "Q").json()
    assert r["status"] == "completed" and r["completed_at"] >= r["created_at"]
    # (a limit in the next call's opener: the call before it is a whole one)
    npu.replies = [REPLY + ["\n"] + call_pieces("get_weather", city="Oslo")] * 2
    r = responses(client, "Q", max_output_tokens=len(REPLY) + 3, **body).json()
    assert r["status"] == "incomplete" and [(i["type"], i["status"]) for i in r["output"]] == [
        ("reasoning", "completed"), ("message", "completed"), ("function_call", "completed")]
    evs = named(responses(client, "Q", max_output_tokens=len(REPLY) + 3, stream=True, **body))
    assert [n for n, _ in evs].count("response.function_call_arguments.done") == 1
    assert evs[-1][1]["response"]["output"][-1]["status"] == "completed"
    # a stop string inside a call: the same (the openai package's stream helper raises for a completed one without it)
    npu.replies = [REPLY] * 2
    body["stop"] = ["is\n</para"]
    assert responses(client, "Q", **body).json()["status"] == "incomplete"
    evs = named(responses(client, "Q", stream=True, **body))
    names = [n for n, _ in evs]
    assert names[-1] == "response.incomplete" and "response.function_call_arguments.done" not in names
    assert [i["type"] for i in evs[-1][1]["response"]["output"]] == ["reasoning", "message"]


def test_responses_surrogates(agent: tuple) -> None:
    """Half a surrogate pair anywhere in a request (a client cut a text inside an emoji), which a response gives back:
    U+FFFD."""
    model, npu, client = agent
    npu.replies = [["a"]]
    cut = "cut \ud83d here"
    r = client.post("/v1/responses", content=json.dumps({
        "input": [{"type": "message", "role": "user", "content": cut},
                  {"type": "function_call", "name": "get_weather", "call_id": "c", "arguments": '{"city": "\\ud83d"}'},
                  {"type": "function_call_output", "call_id": "c", "output": cut}],
        "instructions": cut, "metadata": {"a": cut}, "tools": [{**FUNCTION, "description": cut}]}))
    assert r.status_code == 200, r.text
    whole = "cut \ufffd here"
    assert (r.json()["instructions"], r.json()["tools"][0]["description"]) == (whole, whole)
    rendered, tools = model.rendered
    assert [rendered[i]["content"] for i in (0, 1, 3)] == [whole] * 3
    assert rendered[2]["tool_calls"][0]["function"]["arguments"] == {"city": "\ufffd"}
    assert tools[0]["function"]["description"] == whole


def test_long_prompt_streams() -> None:
    """A stream whose prompt takes longer than ``--sse-ping-interval``: an event of the API at that interval, also where
    the job reports a progress that the stream does not send; ``return_progress`` and ``timings_per_token`` on the
    Responses API."""
    _model, npu, engine = make(reasoning=QWEN, delay=0.03)
    with TestClient(app_of(engine, template=FIRST)) as client:  # (a ping at 0.05 s)
        assert wait_ready(engine, 5)
        long = " ".join(["word"] * 100)  # (each request's another first word: no cached prefix)
        evs = named(messages(client, f"A {long}", stream=True))
        assert sum(n == "ping" for n, _ in evs) >= 2
        evs = named(responses(client, f"B {long}", stream=True))
        names = [n for n, _ in evs]
        first = names.index("response.output_item.added")
        assert names[0] == "response.created" and set(names[1:first]) == {"response.in_progress"} and first >= 4
        assert [d["sequence_number"] for _, d in evs] == list(range(len(evs)))
        npu.replies = [["a", " b"]]
        evs = named(responses(client, f"C {long}", stream=True, return_progress=True, timings_per_token=True))
        progress = [d["prompt_progress"] for n, d in evs if n == "response.in_progress" and "prompt_progress" in d]
        assert progress and progress[-1]["processed"] == progress[-1]["total"]
        assert all("timings" in d for n, d in evs if n == "response.output_text.delta")


def test_responses_conversion(agent: tuple) -> None:
    """A Codex request: instructions and a developer message one system message; reasoning, message and calls of a
    turn one assistant message; the outputs as tool messages; tools other than functions left out; a named
    tool_choice."""
    model, npu, client = agent
    items = [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "<permissions>"},
                                                             {"type": "input_text", "text": "<skills>"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix it."}]},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "Run tests."}],
         "encrypted_content": ""},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running."}]},
        {"type": "function_call", "name": "exec_command", "arguments": '{"cmd": "pytest"}', "call_id": "c1"},
        {"type": "function_call_output", "call_id": "c1", "output": "1 failed"},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Read it."}]},
        {"type": "function_call", "name": "exec_command", "arguments": '{"cmd": "cat a"}', "call_id": "c2"},
        {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "x = 1"}]},
        {"role": "user", "content": "Go on."}]
    npu.replies = [rest_of("<tool_call>\n<function=get_weather>\n", "get_weather", city="Oslo")]
    tools = [FUNCTION, {"type": "namespace", "name": "multi_agent_v1", "tools": []}, {"type": "web_search"}]
    r = responses(client, items, instructions="You are Codex.\n", tools=tools, store=False,
                  tool_choice={"type": "function", "name": "get_weather"}, parallel_tool_calls=False)
    assert r.status_code == 200, r.text
    assert [o["type"] for o in r.json()["output"]] == ["function_call"]
    rendered, fns = model.rendered
    assert [f["function"]["name"] for f in fns] == ["get_weather"]
    assert [(m["role"], m["content"]) for m in rendered] == [
        ("system", "You are Codex.\n\n\n<permissions>\n<skills>"), ("user", "Fix it."), ("assistant", "Running."),
        ("tool", "1 failed"), ("assistant", ""), ("tool", "x = 1"), ("user", "Go on.")]
    assert rendered[2]["reasoning_content"] == "Run tests." and rendered[4]["reasoning_content"] == "Read it."
    assert [c["function"]["arguments"] for m in rendered[2:5:2] for c in m["tool_calls"]] == \
        [{"cmd": "pytest"}, {"cmd": "cat a"}]


def test_responses_namespaces(agent: tuple) -> None:
    """Codex's MCP servers and subagents: a namespace's tools under joined names in the prompt, their calls with the
    namespace and the name apart (whole and streamed), in the history too; a message between agents is the user's."""
    model, npu, client = agent
    rain = {"type": "function", "name": "get_rainfall", "description": "Rain", "strict": False,
            "parameters": deferred_tool(RAIN)["input_schema"]}
    note = {"type": "custom", "name": "note", "description": "A note"}
    space = {"type": "namespace", "name": "mcp__toy", "description": "Weather archive tools.", "tools": [rain, note]}
    body = {"tools": [FUNCTION, space, {"type": "web_search"}], "reasoning": {"effort": "none"}}
    npu.replies = [call_pieces(RAIN, city="Paris"), call_pieces(RAIN, city="Paris"), call_pieces("mcp__toy__note", input="x"),
                   ["612."], call_pieces(RAIN, city="Oslo")]
    r = responses(client, "Rain?", **body).json()
    (call,) = r["output"]
    assert (call["type"], call["namespace"], call["name"]) == ("function_call", "mcp__toy", "get_rainfall")
    assert json.loads(call["arguments"]) == {"city": "Paris"} and r["tools"] == body["tools"]
    assert [t["function"]["name"] for t in model.rendered[1]] == ["get_weather", RAIN, "mcp__toy__note"]
    evs = named(responses(client, "Rain?", stream=True, **body))
    for kind in ("response.output_item.added", "response.output_item.done"):
        (item,) = [d["item"] for n, d in evs if n == kind]
        assert (item["namespace"], item["name"]) == ("mcp__toy", "get_rainfall")
    (custom,) = responses(client, "Note it.", **body).json()["output"]
    assert (custom["type"], custom["namespace"], custom["name"], custom["input"]) == (
        "custom_tool_call", "mcp__toy", "note", "x")
    items = [{"role": "user", "content": "Rain?"}, call,
             {"type": "function_call_output", "call_id": call["call_id"],
              "output": [{"type": "input_text", "text": "612 mm"}]}, custom,
             {"type": "custom_tool_call_output", "call_id": custom["call_id"], "output": "ok"},
             {"type": "agent_message", "author": "/root", "recipient": "/root/a", "content": [
                 {"type": "input_text", "text": "Payload:\n"}, {"type": "encrypted_content", "encrypted_content": "Say hi"}]}]
    assert responses(client, items, **body).status_code == 200
    rendered = model.rendered[0]
    assert [c["function"]["name"] for m in rendered for c in m.get("tool_calls") or []] == [RAIN, "mcp__toy__note"]
    assert rendered[-1]["role"] == "user" and rendered[-1]["content"].replace("\n", "") == "Payload:Say hi"
    r = responses(client, "Q", tool_choice={"type": "function", "namespace": "mcp__toy", "name": "get_rainfall"}, **body)
    assert r.status_code == 200, r.text


def test_previous_response(agent: tuple) -> None:
    """previous_response_id continues a stored response's items (instructions only the request's own); store false
    keeps none; GET and DELETE of a stored response."""
    model, npu, client = agent
    npu.replies = [["Hi", "!"], ["Fine", "."], ["x"]]
    r1 = responses(client, "Hello", instructions="Old.").json()
    r2 = responses(client, [{"role": "user", "content": "How are you?"}], previous_response_id=r1["id"],
                   instructions="New.").json()
    assert [(m["role"], m["content"]) for m in model.rendered[0]] == [
        ("system", "New."), ("user", "Hello"), ("assistant", "Hi!"), ("user", "How are you?")]
    assert r2["previous_response_id"] == r1["id"]
    assert client.get(f"/v1/responses/{r2['id']}").json()["output"] == r2["output"]
    said = [{"type": "item_reference", "id": i["id"]} for i in r1["output"]]  # (the Vercel AI SDK's history)
    npu.replies.insert(0, ["Ok"])
    assert responses(client, [{"role": "user", "content": "Hello"}, *said, {"role": "user", "content": "Again"}]
                     ).status_code == 200
    assert [(m["role"], m["content"]) for m in model.rendered[0]] == [
        ("user", "Hello"), ("assistant", "Hi!"), ("user", "Again")]
    r3 = responses(client, "Bye", store=False).json()
    r = responses(client, "Again", previous_response_id=r3["id"])
    assert r.status_code == 400 and r.json()["error"]["code"] == "previous_response_not_found"
    assert client.delete(f"/v1/responses/{r1['id']}").json() == {"id": r1["id"], "object": "response.deleted",
                                                                 "deleted": True}
    assert client.get(f"/v1/responses/{r1['id']}").status_code == 404
    assert responses(client, "x", previous_response_id=r2["id"]).status_code == 400  # (the chain lost its start)
    store = Store(size=2)
    for i in range(3):
        store.put({"id": f"r{i}", "previous_response_id": f"r{i - 1}" if i else None, "output": [{"id": f"o{i}"}]},
                  [{"i": i}])
    with pytest.raises(KeyError):
        store.items("r2")  # (r0 dropped)
    assert store.resolved([{"type": "item_reference", "id": "o2"}, {"i": 0}]) == [{"id": "o2"}, {"i": 0}]
    with pytest.raises(ValueError, match="'o0' not found"):
        store.resolved([{"type": "item_reference", "id": "o0"}])


def test_responses_errors(agent: tuple) -> None:
    """An overflow: context_length_exceeded (streamed: response.failed); input tokens; items not taken."""
    model, _npu, client = agent
    r = responses(client, "word " * 600)
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"
    evs = named(responses(client, "word " * 600, stream=True))
    assert [n for n, _ in evs] == ["response.created", "response.in_progress", "response.failed"]
    assert evs[-1][1]["response"]["error"]["code"] == "context_length_exceeded"
    r = responses(client, [{"type": "item_reference", "id": "x"}])
    assert r.status_code == 400 and r.json()["error"]["message"] == "Item with id 'x' not found."
    r = client.post("/v1/responses/input_tokens", json={"model": "m", "input": "a b c"}).json()
    assert r == {"object": "response.input_tokens",
                 "input_tokens": len(model.chat([{"role": "user", "content": "a b c"}]))}


def test_responses_openai_client() -> None:
    """The openai package's Responses stream helper (it checks the events' order and items) on a live server."""
    _model, npu, engine = make(reasoning=QWEN)
    with live(engine, template=FIRST) as url:
        client = openai.OpenAI(base_url=f"{url}/v1", api_key="none")
        npu.replies = [REPLY, REPLY]
        args = {"model": "m", "input": "Weather?", "tools": [FUNCTION], "reasoning": {"effort": "medium"}}
        with client.responses.stream(**args) as stream:
            kinds = [e.type for e in stream]
            final = stream.get_final_response()
        assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
        assert [o.type for o in final.output] == ["reasoning", "message", "function_call"]
        assert final.output_text == "Let me look." and final.output[2].name == "get_weather"
        whole = client.responses.create(**args)
        assert json.loads(whole.output[2].arguments) == {"city": "Paris", "days": 3}
        assert whole.usage.output_tokens == len(REPLY) + 1


# ----------------------------------------------------------------------
# System and developer messages on every route
# ----------------------------------------------------------------------


def test_system_messages(agent: tuple) -> None:
    """developer is system; a template that takes a system message only first gets the leading ones joined and the
    later ones as user messages; another template gets them as they are."""
    model, _npu, client = agent
    msgs = [{"role": "developer", "content": "A"}, {"role": "system", "content": [{"type": "text", "text": "B"}]},
            {"role": "user", "content": "Q"}, {"role": "system", "content": "C"}]
    assert chat(client, msgs).status_code == 200
    assert [(m["role"], m["content"]) for m in model.rendered[0]] == [("system", "A\n\nB"), ("user", "Q"),
                                                                       ("user", "C")]
    model, _npu, engine = make()
    with TestClient(app_of(engine)) as client:
        assert chat(client, msgs).status_code == 200
        assert [(m["role"], m["content"]) for m in model.rendered[0]] == [("system", "A"), ("system", "B"),
                                                                           ("user", "Q"), ("system", "C")]
