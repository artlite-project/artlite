"""The tool-call syntaxes of ``models.server.tools`` on the host: llama.cpp's test vectors (``tests/test-chat.cpp``)
for each syntax, each output fed whole, in pieces of 3 characters and one character at a time (the content and the
arguments' fragments join to the same result; Inkling's and gpt-oss's through the splits of their turns,
``textflow.BlockSplitter``, ``HarmonySplitter``);
detection from the templates of the model files, their thoughts kept or dropped; requests' functions and call
arguments. The call grammars: ``test_call_grammar``."""

import json
import os
from collections.abc import Callable

import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import (
    gemma_gguf,
    gpt_oss_gguf,
    inkling_gguf,
    lfm3_gguf,
    llama_gguf,
    minicpm5_gguf,
    minicpmv_gguf,
    qwen3_gguf,
    qwen4_gguf,
    qwen_gguf,
    spark_gguf,
)
from models.model import Harmony
from models.server.constraints import constraint_of
from models.server.errors import ApiError
from models.server.textflow import BlockSplitter, HarmonySplitter
from models.server.tools import (
    GEMMA4,
    GLM45,
    HARMONY,
    HERMES,
    INKLING,
    INPUT,
    LLAMA3,
    MAX_DEPTH,
    MINICPM5,
    QWEN_XML,
    Custom,
    InputStream,
    Syntax,
    ToolCall,
    call_arguments,
    custom_input,
    customs,
    functions,
    syntax_of,
    tool_name,
    typed,
)
from models.templating import thought_end


def tool(name: str, props: dict[str, object] | None = None) -> dict[str, object]:
    return {"type": "function", "function": {"name": name, "description": f"{name}'s description",
                                             "parameters": {"type": "object", "properties": props or {}}}}


TOOLS = functions([
    tool("special_function", {"arg1": {"type": "integer"}}),
    tool("special_function_with_opt", {"arg1": {"type": "integer"}, "arg2": {"type": "integer"}}),
    tool("python", {"code": {"type": "string"}}),
    tool("edit", {"filename": {"type": "string"}, "oldString": {"type": "string"}, "newString": {"type": "string"}}),
    tool("empty_args"),
    tool("get_time", {"city": {"type": "string"}}),
    tool("get_weather", {"city": {"type": "string"}}),
    tool("mixed", {"n": {"type": ["integer", "string"]}, "flag": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                   "any": {}, "items": {"type": "array"}}),
])


def parse(syntax: Syntax, text: str, step: int, *, parallel: bool = True) -> tuple[str, list[tuple[str, object]]]:
    """The content and the calls (name, arguments) of a generated text fed ``step`` characters at a time."""
    p = syntax.parser(TOOLS, parallel=parallel)
    parts = []
    for i in range(0, len(text), step):
        parts += p.parts([("content", text[i:i + step])])
    parts += p.flush()
    content = "".join(v for k, v in parts if k == "content")
    calls: dict[int, dict[str, str]] = {}
    for kind, c in parts:
        if kind == "tool_call":
            assert isinstance(c, ToolCall)
            if c.index not in calls:
                assert c.id and c.id.startswith("call_") and c.name, "a call's first part names it"
                calls[c.index] = {"name": c.name, "arguments": ""}
            else:
                assert c.id is None and c.name is None
            calls[c.index]["arguments"] += c.arguments
    assert sorted(calls) == list(range(len(calls)))
    assert p.calls == len(calls)
    return content, [(c["name"], json.loads(c["arguments"])) for c in calls.values()]


def split(syntax: Syntax, text: str) -> tuple[str, list[tuple[str, str]], int]:
    """An answer that its limit cut, a character at a time: its content, the calls' names and arguments' text, how many
    are complete."""
    p = syntax.parser(TOOLS)
    parts = [x for c in text for x in p.parts([("content", c)])] + p.flush(cut=True)
    calls: list[tuple[str, str]] = []
    for c in (v for k, v in parts if k == "tool_call"):
        if c.index == len(calls):
            calls.append((c.name, ""))
        calls[c.index] = (calls[c.index][0], calls[c.index][1] + c.arguments)
    return "".join(v for k, v in parts if k == "content"), calls, p.calls


def check(syntax: Syntax, text: str, content: str, calls: list[tuple[str, object]], **kw: object) -> None:
    for step in (len(text) or 1, 3, 1):
        assert parse(syntax, text, step, **kw) == (content, calls), f"fed {step} characters at a time"


def qwen_call(name: str, **args: str) -> str:
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


QWEN = [
    (qwen_call("special_function", arg1="1"), "", [("special_function", {"arg1": 1})]),
    (qwen_call("special_function", arg1="1") + "\n" + qwen_call("special_function_with_opt", arg1="1", arg2="2"), "",
     [("special_function", {"arg1": 1}), ("special_function_with_opt", {"arg1": 1, "arg2": 2})]),
    (qwen_call("python", code='def hello():\n    print("Hello, world!")\n\nhello()'), "",
     [("python", {"code": 'def hello():\n    print("Hello, world!")\n\nhello()'})]),
    (qwen_call("edit", filename="foo.c", oldString="#iclunde", newString="#include"), "",
     [("edit", {"filename": "foo.c", "oldString": "#iclunde", "newString": "#include"})]),
    # (a value that ends in a newline: the syntax's newline before </parameter> follows it)
    (qwen_call("edit", filename="foo.c", oldString="#iclunde", newString="#include\n"), "",
     [("edit", {"filename": "foo.c", "oldString": "#iclunde", "newString": "#include\n"})]),
    (qwen_call("python", code='    print("Hello, world!")'), "", [("python", {"code": '    print("Hello, world!")'})]),
    (qwen_call("python", code=""), "", [("python", {"code": ""})]),
    (qwen_call("python", code='x = "\\u00e9" < 1 and "</parameter"'), "",
     [("python", {"code": 'x = "\\u00e9" < 1 and "</parameter"'})]),
    (qwen_call("empty_args"), "", [("empty_args", {})]),
    ("Let me check.\n\n" + qwen_call("get_time", city="Paris"), "Let me check.", [("get_time", {"city": "Paris"})]),
    (qwen_call("mixed", n="7", flag="true", any='{"a": [1]}', items="[1, 2]"), "",
     [("mixed", {"n": 7, "flag": True, "any": {"a": [1]}, "items": [1, 2]})]),
    (qwen_call("mixed", n="seven", flag="maybe", any="plain text", items="not json"), "",
     [("mixed", {"n": "seven", "flag": "maybe", "any": "plain text", "items": "not json"})]),
    (qwen_call("mixed", n='"7"'), "", [("mixed", {"n": '"7"'})]),  # (a string's text as written)
    (qwen_call("mixed", flag="True", items="(1, 2)"), "", [("mixed", {"flag": True, "items": [1, 2]})]),
    (qwen_call("unknown", x="1"), "", [("unknown", {"x": 1})]),
    # lenient: no newlines around a value, no </tool_call>
    ("<tool_call><function=get_time><parameter=city>Rome</parameter></function>", "", [("get_time", {"city": "Rome"})]),
    ("Hello, world!\nWhat's up?", "Hello, world!\nWhat's up?", []),
    ("a <tool_call> b", "a <tool_call> b", []),
    ("text <tool_call>\n<function", "text <tool_call>\n<function", []),
    ("x\n\n", "x", []),
]


@pytest.mark.parametrize("text,content,calls", QWEN)
def test_qwen(text: str, content: str, calls: list) -> None:
    check(QWEN_XML, text, content, calls)


def test_qwen_streams_strings() -> None:
    """A string parameter's fragments go out as its text comes, holding back only what may begin its end."""
    p = QWEN_XML.parser(TOOLS)
    out = p.parts([("content", "<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\nprint(2)")])
    assert out[0] == ("tool_call", out[0][1]) and out[0][1].name == "python"
    assert "".join(c.arguments for _, c in out) == '{"code": "print(1)\\nprint(2)'
    assert p.calling and not p.done
    out = p.parts([("content", "\n</param")])
    assert out == []
    out = p.parts([("content", "eter>\n</function>\n</tool_call>")]) + p.flush()
    assert "".join(c.arguments for _, c in out) == '"}'


def test_qwen_not_parallel() -> None:
    text = qwen_call("get_time", city="A") + "\n" + qwen_call("get_time", city="B")
    check(QWEN_XML, text, "", [("get_time", {"city": "A"})], parallel=False)
    p = QWEN_XML.parser(TOOLS, parallel=False)
    p.parts([("content", qwen_call("get_time", city="A"))])
    assert p.done


def test_qwen_unfinished() -> None:
    """A call cut off (max_tokens): no call is complete; reasoning parts pass through."""
    p = QWEN_XML.parser(TOOLS)
    out = p.parts([("reasoning_content", "hmm"), ("content", "<tool_call>\n<function=python>\n<parameter=code>\nx")])
    out += p.flush()
    assert out[0] == ("reasoning_content", "hmm") and p.calls == 0 and p.started == 1


GEMMA = [
    ('<|tool_call>call:get_time{city:<|"|>London<|"|>}<tool_call|>', "", [("get_time", {"city": "London"})]),
    ('<|tool_call>call:get_time{city:<|"|>San Francisco<|"|>}<tool_call|>', "",
     [("get_time", {"city": "San Francisco"})]),
    ("<|tool_call>call:empty_args{}<tool_call|>", "", [("empty_args", {})]),
    ('Hello, world!\nWhat\'s up?<|tool_call>call:get_time{city:<|"|>Paris<|"|>}<tool_call|>',
     "Hello, world!\nWhat's up?", [("get_time", {"city": "Paris"})]),
    (('<|tool_call>call:get_time{city:<|"|>London<|"|>}<tool_call|><|tool_call>call:get_weather{city:<|"|>Paris<|"|>}'
      "<tool_call|>"), "", [("get_time", {"city": "London"}), ("get_weather", {"city": "Paris"})]),
    ("<|tool_call>call:special_function{arg1:42}<tool_call|>", "", [("special_function", {"arg1": 42})]),
    ("<|tool_call>call:special_function{arg1:-7}<tool_call|>", "", [("special_function", {"arg1": -7})]),
    ("<|tool_call>call:amount{orig:3.14}<tool_call|>", "", [("amount", {"orig": 3.14})]),
    ("<|tool_call>call:amount{orig:1.5e10}<tool_call|>", "", [("amount", {"orig": 1.5e10})]),
    ("<|tool_call>call:toggle{enabled:true}<tool_call|>", "", [("toggle", {"enabled": True})]),
    ("<|tool_call>call:toggle{enabled:false}<tool_call|>", "", [("toggle", {"enabled": False})]),
    ("<|tool_call>call:set_nullable{value:null}<tool_call|>", "", [("set_nullable", {"value": None})]),
    ('<|tool_call>call:todo_list{todos:[<|"|>buy milk<|"|>,<|"|>walk dog<|"|>]}<tool_call|>', "",
     [("todo_list", {"todos": ["buy milk", "walk dog"]})]),
    ('<|tool_call>call:set_config{config:{theme:<|"|>dark<|"|>,count:3}}<tool_call|>', "",
     [("set_config", {"config": {"theme": "dark", "count": 3}})]),
    ("<|tool_call>call:todo_list{todos:[]}<tool_call|>", "", [("todo_list", {"todos": []})]),
    ("<|tool_call>call:set_config{config:{}}<tool_call|>", "", [("set_config", {"config": {}})]),
    ('<|tool_call>call:f{<|"|>quoted key<|"|>:1,text:<|"|>a, b: {c}<|"|>}<tool_call|>', "",
     [("f", {"quoted key": 1, "text": "a, b: {c}"})]),
    ("Hello, world!\nWhat's up?", "Hello, world!\nWhat's up?", []),
    ("x <|tool_call>call:broken{a:<tool_call|> y", "x <|tool_call>call:broken{a: y", []),
]


@pytest.mark.parametrize("text,content,calls", GEMMA)
def test_gemma(text: str, content: str, calls: list) -> None:
    check(GEMMA4, text, content, calls)


LLAMA = [
    ('{"name": "special_function", "parameters": {"arg1": 1}}', "", [("special_function", {"arg1": 1})]),
    ('{"type": "function", "name": "get_time", "parameters": {"city": "Paris"}}', "",
     [("get_time", {"city": "Paris"})]),
    (' {"name": "a", "parameters": {"x": 1}}; {"name": "b", "arguments": {"y": "z"}}', "",
     [("a", {"x": 1}), ("b", {"y": "z"})]),
    ('{"name": "a", "parameters": "{\\"x\\": 1}"}', "", [("a", {"x": 1})]),
    # (Llama 3.1 quotes values: typed by the schema)
    ('{"name": "special_function", "parameters": {"arg1": "1"}}', "", [("special_function", {"arg1": 1})]),
    ('{"name": "mixed", "parameters": {"n": "7", "flag": "False", "items": "[1, \'a\']"}}', "",
     [("mixed", {"n": "7", "flag": False, "items": [1, "a"]})]),
    ("Hello, world!\nWhat's up?", "Hello, world!\nWhat's up?", []),
    ('{"answer": 42}', '{"answer": 42}', []),
    ('{"name": "a", "parameters": {"x": 1}} and more', '{"name": "a", "parameters": {"x": 1}} and more', []),
]


@pytest.mark.parametrize("text,content,calls", LLAMA)
def test_llama(text: str, content: str, calls: list) -> None:
    check(LLAMA3, text, content, calls)


def glm_call(name: str, sep: str = "", **args: str) -> str:
    return f"<tool_call>{name}{sep}" + "".join(f"<arg_key>{k}</arg_key>{sep}<arg_value>{v}</arg_value>{sep}"
                                                for k, v in args.items()) + "</tool_call>"


GLM = [
    (glm_call("special_function", arg1="1"), "", [("special_function", {"arg1": 1})]),
    (glm_call("special_function", arg1="1") + glm_call("special_function_with_opt", arg1="1", arg2="2"), "",
     [("special_function", {"arg1": 1}), ("special_function_with_opt", {"arg1": 1, "arg2": 2})]),
    # (GLM-4.5's own newlines between the elements)
    (glm_call("special_function_with_opt", "\n", arg1="1", arg2="2"), "",
     [("special_function_with_opt", {"arg1": 1, "arg2": 2})]),
    (glm_call("python", code='def hello():\n    print("Hello, world!")\n\nhello()\n'), "",
     [("python", {"code": 'def hello():\n    print("Hello, world!")\n\nhello()\n'})]),
    (glm_call("python", code='x = "\\u00e9" < 1 and "</arg_value"'), "", [("python", {"code": 'x = "\\u00e9" < 1 and "</arg_value"'})]),
    (glm_call("python", code=""), "", [("python", {"code": ""})]),
    (glm_call("empty_args"), "", [("empty_args", {})]),
    ("Let me check.\n\n" + glm_call("get_time", city="Paris"), "Let me check.", [("get_time", {"city": "Paris"})]),
    (glm_call("mixed", n="7", flag="true", any='{"a": [1]}', items="[1, 2]"), "",
     [("mixed", {"n": 7, "flag": True, "any": {"a": [1]}, "items": [1, 2]})]),
    (glm_call("mixed", n="seven", flag="maybe", any="plain text", items="not json"), "",
     [("mixed", {"n": "seven", "flag": "maybe", "any": "plain text", "items": "not json"})]),
    (glm_call("unknown", x="1"), "", [("unknown", {"x": 1})]),
    ("<tool_call>get_time<arg_key>city</arg_key><arg_value>Rome</arg_value>", "", [("get_time", {"city": "Rome"})]),
    ("Hello, world!\nWhat's up?", "Hello, world!\nWhat's up?", []),
    ("a <tool_call> b", "a <tool_call> b", []),
    ("x <tool_call>get time is\nlater", "x <tool_call>get time is\nlater", []),
]


@pytest.mark.parametrize("text,content,calls", GLM)
def test_glm(text: str, content: str, calls: list) -> None:
    check(GLM45, text, content, calls)


def inkling_parse(text: str, step: int, *, parallel: bool = True, reasoning: bool = True
                  ) -> tuple[str, str, list[tuple[str, object]]]:
    """An Inkling turn's thought, content and calls (name, arguments as written) fed ``step`` characters at a time
    through the split of its blocks and the parser."""
    from models.inkling2.inkling import Inkling
    split, p = BlockSplitter(Inkling.blocks, reasoning=reasoning), INKLING.parser(TOOLS, parallel=parallel)
    parts = []
    for i in range(0, len(text), step):
        parts += p.parts(split.feed(text[i:i + step]))
    parts += p.parts(split.flush()) + p.flush()
    calls: dict[int, list[str]] = {}
    for kind, c in parts:
        if kind == "tool_call":
            if c.index not in calls:
                assert c.id and c.id.startswith("call_") and c.name, "a call's first part names it"
                calls[c.index] = [c.name, ""]
            calls[c.index][1] += c.arguments
    assert p.calls == len(calls) or p.calling
    return ("".join(v for k, v in parts if k == "reasoning_content"), "".join(v for k, v in parts if k == "content"),
            [(n, a) for n, a in calls.values()])


H, E = "<|message_model|>", "<|end_message|>"
INK_CALL = 'special_function<|content_invoke_tool_json|>{"name":"special_function","args":{"arg1":1}}' + E
INKLING_VECTORS = [  # (llama.cpp's for Inkling 2: thought, content, calls with their arguments as written)
    (H + "<|content_text|>Hello, world!\nWhat's up?" + E, "", "Hello, world!\nWhat's up?", []),
    (H + "<|content_thinking|>I'm thinking" + E + H + "<|content_text|>Hello, world!\nWhat's up?" + E, "I'm thinking",
     "Hello, world!\nWhat's up?", []),
    (H + "<|content_thinking|>I was still thinking", "I was still thinking", "", []),
    (H + "<|content_thinking|>I'm thinking" + E + H + "<|content_text|>Hello, wor", "I'm thinking", "Hello, wor", []),
    (H + INK_CALL, "", "", [("special_function", '{"arg1":1}')]),
    (H + "<|content_thinking|>I should call it" + E + H + "<|content_text|>On it." + E + H + INK_CALL,
     "I should call it", "On it.", [("special_function", '{"arg1":1}')]),
    (H + INK_CALL + H + 'special_function_with_opt<|content_invoke_tool_json|>{"name":"special_function_with_opt",'
     '"args":{"arg1":1,"arg2":2}}' + E, "", "",
     [("special_function", '{"arg1":1}'), ("special_function_with_opt", '{"arg1":1,"arg2":2}')]),
    # (no name before the marker: the research model's; the JSON's name over the one before it)
    (H + '<|content_invoke_tool_json|>{"name":"special_function","args":{"arg1":1}}' + E, "", "",
     [("special_function", '{"arg1":1}')]),
    (H + 'unknown_tool<|content_invoke_tool_json|>{"name": "unknown_tool", "args": {"arg1": 1}}' + E, "", "",
     [("unknown_tool", '{"arg1": 1}')]),
    (H + 'special<|content_invoke_tool_json|>{"name":"special_function","args":{"arg1":1}}' + E, "", "",
     [("special_function", '{"arg1":1}')]),
    (H + "<|content_thinking|>I'm thinking" + E + H + '<|content_text|>{"amount": 123.45}' + E, "I'm thinking",
     '{"amount": 123.45}', []),
    # (strings with braces and escapes; a scalar argument; a block that is no call; a call cut off)
    (H + 'python<|content_invoke_tool_json|>{"name":"python","args":{"code":"x = {\\"a\\": [1]}"}}' + E, "", "",
     [("python", '{"code":"x = {\\"a\\": [1]}"}')]),
    (H + 'f<|content_invoke_tool_json|>{"name":"f","args":7}' + E, "", "", [("f", "7")]),
    (H + "f<|content_invoke_tool_json|>not json" + E, "", H + "f<|content_invoke_tool_json|>not json" + E, []),
    (H + 'f<|content_invoke_tool_json|>{"name":"f","args":{"a":', "", "", [("f", '{"a":')]),
]


@pytest.mark.parametrize("text,thought,content,calls", INKLING_VECTORS)
def test_inkling(text: str, thought: str, content: str, calls: list) -> None:
    for step in (len(text), 3, 1):
        assert inkling_parse(text, step) == (thought, content, calls), f"fed {step} characters at a time"


def test_inkling_modes() -> None:
    """parallel_tool_calls false: the first call alone; reasoning_format none: the thought in the content, as
    llama-server leaves it; text outside a block (a continued message's) is content."""
    two = H + INK_CALL + H + INK_CALL
    assert inkling_parse(two, 1, parallel=False)[2] == [("special_function", '{"arg1":1}')]
    text = H + "<|content_thinking|>I'm thinking" + E + H + "<|content_text|>Hello" + E
    assert inkling_parse(text, 1, reasoning=False) == ("", "<|content_thinking|>I'm thinking" + E + "Hello", [])
    assert inkling_parse(" more text." + E, 2) == ("", "more text.", [])
    assert INKLING.opener("get_time") == H + 'get_time<|content_invoke_tool_json|>{"name":"get_time","args":'


def test_glm_streams_strings() -> None:
    """A string-only value goes out as it comes (less what may begin ``</arg_value>``)."""
    p = GLM45.parser(TOOLS)
    out = p.parts([("content", "<tool_call>python<arg_key>code</arg_key><arg_value>print(1)\nprint(2)</arg")])
    assert "".join(c.arguments for k, c in out if k == "tool_call") == '{"code": "print(1)\\nprint(2)'
    out = p.parts([("content", "_value></tool_call>")]) + p.flush()
    assert "".join(c.arguments for k, c in out if k == "tool_call") == '"}' and p.calls == 1


def cpm_call(tool_name: str, /, **args: str) -> str:
    """A MiniCPM5 call as its template writes it: a value with ``<``, ``&`` or a newline in CDATA."""
    params = "".join(f'<param name="{k}">' + (f"<![CDATA[{v}]]>" if any(c in v for c in "<&\n") else v) + "</param>"
                     for k, v in args.items())
    return f'<function name="{tool_name}">{params}</function>'


def cpm_raw(tool_name: str, /, **args: str) -> str:
    """A MiniCPM5 call with its values as given."""
    params = "".join(f'<param name="{k}">{v}</param>' for k, v in args.items())
    return f'<function name="{tool_name}">{params}</function>'


CODE = 'if a < b and c & d:\n    print("</param>")  \n\n'  # (markers, newlines and trailing blanks in a value)
MINICPM = [
    (cpm_call("special_function", arg1="1"), "", [("special_function", {"arg1": 1})]),
    (cpm_call("special_function", arg1="1") + "\n" + cpm_call("special_function_with_opt", arg1="1", arg2="2"), "",
     [("special_function", {"arg1": 1}), ("special_function_with_opt", {"arg1": 1, "arg2": 2})]),
    (cpm_call("python", code='def hello():\n    print("Hello, world!")\n\nhello()\n'), "",
     [("python", {"code": 'def hello():\n    print("Hello, world!")\n\nhello()\n'})]),
    (cpm_call("python", code=CODE), "", [("python", {"code": CODE})]),
    (cpm_call("python", code='x = "\\u00e9" < 1'), "", [("python", {"code": 'x = "\\u00e9" < 1'})]),
    (cpm_call("python", code="a<b]]>c[d]]>&]]"), "", [("python", {"code": "a<b]]>c[d]]>&]]"})]),
    (cpm_call("python", code="a]]></para </param> </function> <param"), "",
     [("python", {"code": "a]]></para </param> </function> <param"})]),
    (cpm_call("python", code="x ]]> y"), "", [("python", {"code": "x ]]> y"})]),  # (no "<": as it is)
    (cpm_call("python", code="  two  "), "", [("python", {"code": "  two  "})]),
    (cpm_call("python", code=""), "", [("python", {"code": ""})]),
    (cpm_raw("python", code="<![CDATA[]]>"), "", [("python", {"code": ""})]),
    (cpm_raw("python", code="<![CDATA[<![CDATA[x]]>"), "", [("python", {"code": "<![CDATA[x"})]),
    (cpm_raw("python", code=" <![CDATA[x]]>"), "", [("python", {"code": " <![CDATA[x]]>"})]),  # (not at its start)
    (cpm_raw("python", code="<![CDATAx"), "", [("python", {"code": "<![CDATAx"})]),
    (cpm_raw("python", code="<![CD"), "", [("python", {"code": "<![CD"})]),
    (cpm_raw("python", code='a<b & "c"\nd '), "", [("python", {"code": 'a<b & "c"\nd '})]),  # (no CDATA: as it is)
    (cpm_call("empty_args"), "", [("empty_args", {})]),
    ("Let me check.\n\n" + cpm_call("get_time", city="Paris"), "Let me check.", [("get_time", {"city": "Paris"})]),
    (cpm_call("get_time", city="A") + "\nThen: " + cpm_call("get_time", city="B") + " Done.", "Then:Done.",
     [("get_time", {"city": "A"}), ("get_time", {"city": "B"})]),
    (cpm_call("mixed", n="7", flag="true", any='{"a": [1]}', items="[1, 2]"), "",
     [("mixed", {"n": 7, "flag": True, "any": {"a": [1]}, "items": [1, 2]})]),
    # (a JSON value the template wraps: its "<" or "&")
    (cpm_call("mixed", any='{"a": "x<y&z"}', items='["]]>", "<"]'), "",
     [("mixed", {"any": {"a": "x<y&z"}, "items": ["]]>", "<"]})]),
    (cpm_call("mixed", n="seven", flag="maybe", any="plain text", items="not json"), "",
     [("mixed", {"n": "seven", "flag": "maybe", "any": "plain text", "items": "not json"})]),
    (cpm_call("mixed", n='"7"'), "", [("mixed", {"n": '"7"'})]),  # (a string's text as written)
    (cpm_call("mixed", flag="True", items="(1, 2)"), "", [("mixed", {"flag": True, "items": [1, 2]})]),
    (cpm_call("unknown", x="1"), "", [("unknown", {"x": 1})]),
    # lenient: white space between the elements
    ('<function name="get_time">\n<param name="city">Rome</param>\n</function>', "", [("get_time", {"city": "Rome"})]),
    ("Hello, world!\nWhat's up?", "Hello, world!\nWhat's up?", []),
    ("a <function b", "a <function b", []),
    ("a <function> b </function> c", "a <function> b </function> c", []),
    ('text <function name="', 'text <function name="', []),
    ('see <function name="x" then ' + cpm_call("get_time", city="Oslo"), 'see <function name="x" then',
     [("get_time", {"city": "Oslo"})]),
    (f'<function name="{"f" * 257}">', f'<function name="{"f" * 257}">', []),  # (a name over the parser's longest)
    ("x\n\n", "x", []),
]


@pytest.mark.parametrize("text,content,calls", MINICPM)
def test_minicpm5(text: str, content: str, calls: list) -> None:
    check(MINICPM5, text, content, calls)


def test_minicpm5_streams_strings() -> None:
    """A string-only value goes out as it comes, holding back only what may begin its end (``</param>``; a CDATA
    section's, ``]]></param>``)."""
    def args(out: list) -> str:
        return "".join(c.arguments for k, c in out if k == "tool_call")

    p = MINICPM5.parser(TOOLS)
    out = p.parts([("content", '<function name="python"><param name="code"><![CDA')])
    assert args(out) == '{"code": "' and p.calling
    out = p.parts([("content", "TA[print(1)\nprint(2)]]></par")])
    assert args(out) == "print(1)\\nprint(2)" and not p.done
    out = p.parts([("content", "t]]></param>")])
    assert args(out) == ']]></part"'
    assert args(p.parts([("content", "</function>")]) + p.flush()) == "}" and p.calls == 1
    p = MINICPM5.parser(TOOLS)
    out = p.parts([("content", '<function name="python"><param name="code">a]]></par')])
    assert args(out) == '{"code": "a]]>'


def test_minicpm5_not_parallel() -> None:
    text = cpm_call("get_time", city="A") + "\n" + cpm_call("get_time", city="B")
    check(MINICPM5, text, "", [("get_time", {"city": "A"})], parallel=False)
    p = MINICPM5.parser(TOOLS, parallel=False)
    p.parts([("content", cpm_call("get_time", city="A"))])
    assert p.done


def hermes_call(name: str, /, **args: object) -> str:
    """A Hermes call in Qwen3's template's form."""
    return f'<tool_call>\n{{"name": "{name}", "arguments": {json.dumps(args)}}}\n</tool_call>'


HERMES_VECTORS = [
    (hermes_call("special_function", arg1=1), "", [("special_function", {"arg1": 1})]),
    ("Let me check.\n" + hermes_call("get_time", city="Paris"), "Let me check.", [("get_time", {"city": "Paris"})]),
    (hermes_call("get_time", city="A") + "\n" + hermes_call("empty_args"), "",
     [("get_time", {"city": "A"}), ("empty_args", {})]),
    # (the markers in an argument are its text)
    (hermes_call("python", code="a = '</tool_call>'\nb = '<tool_call>'"), "",
     [("python", {"code": "a = '</tool_call>'\nb = '<tool_call>'"})]),
    (hermes_call("mixed", n=7, flag=True, any={"a": [None]}, items=[1.5]), "",
     [("mixed", {"n": 7, "flag": True, "any": {"a": [None]}, "items": [1.5]})]),
    ('<tool_call>{"name": "get_time", "arguments": {"city": "Rome"}}</tool_call>', "", [("get_time", {"city": "Rome"})]),
    ('<tool_call>\n{"name": "get_time", "arguments": "{\\"city\\": \\"Rome\\"}"}\n</tool_call>', "",
     [("get_time", {"city": "Rome"})]),  # (the arguments as the text that encodes them)
    ('a <tool_call>{"name": "f"}</tool_call> b', 'a <tool_call>{"name": "f"}</tool_call> b', []),
    ("a <tool_call> b", "a <tool_call> b", []),
    # (a value that JSON cannot send on: text; the call after it is one)
    ('<tool_call>{"name": "f", "arguments": {"x": 1e999}}</tool_call>\n' + hermes_call("get_time", city="Oslo"),
     '<tool_call>{"name": "f", "arguments": {"x": 1e999}}</tool_call>', [("get_time", {"city": "Oslo"})]),
    ("Hello, world!", "Hello, world!", []),
]


@pytest.mark.parametrize("text,content,calls", HERMES_VECTORS)
def test_hermes(text: str, content: str, calls: list) -> None:
    check(HERMES, text, content, calls)


WHOLE = [  # (each syntax's text of two calls after a sentence, Llama's calls alone)
    (QWEN_XML, "Let me look.\n\n", qwen_call("edit", filename="a.c", oldString="x\n", newString="</para"), "\n",
     qwen_call("special_function", arg1="1")),
    (GEMMA4, "Let me look.", '<|tool_call>call:edit{filename:<|"|>a.c<|"|>}<tool_call|>', "",
     "<|tool_call>call:special_function{arg1:1}<tool_call|>"),
    (GLM45, "Let me look.\n", glm_call("edit", filename="a.c", oldString="x\n"), "\n", glm_call("special_function", arg1="1")),
    (LLAMA3, "", '{"name": "edit", "parameters": {"filename": "a.c"}}', "; ",
     '{"name": "special_function", "parameters": {"arg1": 1}}'),
    (MINICPM5, "Let me look.\n", cpm_call("edit", filename="a.c", oldString="x\n"), "\n", cpm_call("special_function", arg1="1")),
    (HERMES, "Let me look.\n", hermes_call("edit", filename="a.c", oldString="</tool_call>"), "\n",
     hermes_call("special_function", arg1=1)),
]


@pytest.mark.parametrize("syntax,lead,first,gap,second", WHOLE, ids=[w[0].name for w in WHOLE])
def test_cut(syntax: Syntax, lead: str, first: str, gap: str, second: str) -> None:
    """An answer that its limit cut anywhere: none of a call's text is content, a call that has not ended is not among
    the complete ones, one that has is; what goes out of a cut call is a prefix of its arguments."""
    text = lead + first + gap + second
    whole = [json.loads(a) for _, a in split(syntax, text)[1]]
    assert len(whole) == 2
    for n in range(1, len(text) + 1):
        content, calls, complete = split(syntax, text[:n])
        rest = content.removeprefix(lead.rstrip()).lstrip()  # (no more of a call than its opener's first characters)
        assert lead.startswith(content) or len(rest) < len("<|tool_call>") and first.startswith(rest), (n, content)
        assert (n >= len(lead + first)) + (n == len(text)) <= complete <= 1 + (n > len(lead + first + gap)), n
        for i, (name, args) in enumerate(calls):
            assert name == ("edit", "special_function")[i]
            assert json.loads(args) == whole[i] if i < complete else json.dumps(whole[i]).startswith(args), (n, args)


CUT = [  # (the text's end inside a call: the content, the arguments so far, whether the call is complete)
    ('ok <function name="python"><param name="code"><![CDATA[x = 1]]', "ok", '{"code": "x = 1', False),
    ('ok <function name="python"><param name="code">x = 1</par', "ok", '{"code": "x = 1', False),
    ('<function name="mixed"><param name="n">12', "", '{"n": ', False),
    ('<function name="python"><param name="code">x</param>', "", '{"code": "x"}', True),  # (as Qwen's: ended)
    ('<function name="python">', "", "{}", True),
    ('<function name="python"><param name="code">x</param>\n<param na', "", '{"code": "x"}', True),  # (in a tag)
    ('<function name="python"></func', "", "{}", True),
]


@pytest.mark.parametrize("text,content,args,complete", CUT)
def test_minicpm5_unfinished(text: str, content: str, args: str, complete: bool) -> None:
    """A call cut off (max_tokens) inside a value is not complete; between parameters it ends."""
    for step in (len(text), 3, 1):
        p = MINICPM5.parser(TOOLS)
        parts = [("reasoning_content", "hmm")]
        for i in range(0, len(text), step):
            parts += p.parts([("content", text[i:i + step])])
        parts += p.flush()
        assert parts[0] == ("reasoning_content", "hmm")
        assert "".join(v for k, v in parts if k == "content") == content, step
        assert "".join(c.arguments for k, c in parts if k == "tool_call") == args, step
        assert (p.started, p.calls) == (1, int(complete)), step


def test_typed() -> None:
    """Strings where a schema allows none: the value they encode, if of an allowed type."""
    i, b, arr = {"type": "integer"}, {"type": "boolean"}, {"type": "array"}
    assert typed("1", i) == 1 and typed("1.5", {"type": "number"}) == 1.5 and typed("false", b) is False
    assert typed("False", b) is False and typed("[0.8, 0.7]", arr) == [0.8, 0.7] and typed("('a', 'b')", arr) == ["a", "b"]
    assert typed("x", i) == "x" and typed("1.5", i) == "1.5" and typed("{1, 2}", arr) == "{1, 2}"
    assert typed("1", {"type": ["integer", "string"]}) == "1" and typed("1", None) == "1" and typed(3, i) == 3


@pytest.mark.parametrize("parameters", [{"properties": ["city"]}, {"properties": {"city": [1]}}, {"$ref": "#/nowhere"},
                                        {"properties": {"city": {"anyOf": 5, "enum": 3, "type": {"a": 1}}}}, {}])
def test_malformed_parameters(parameters: dict) -> None:
    """Parameters that are no schema leave a call's values as they come."""
    fns = [{"type": "function", "function": {"name": "f", "parameters": parameters}}]
    for syntax, text in ((QWEN_XML, qwen_call("f", city="Oslo")), (MINICPM5, cpm_call("f", city="Oslo")),
                         (GLM45, glm_call("f", city="Oslo")), (HERMES, hermes_call("f", city="Oslo"))):
        p = syntax.parser(fns)
        parts = p.parts([("content", text)]) + p.flush()
        assert json.loads("".join(c.arguments for k, c in parts if k == "tool_call")) == {"city": "Oslo"}, syntax.name


MESSAGES = Harmony()
ANALYSIS = "<|channel|>analysis<|message|>We need it.<|end|><|start|>assistant"


def harmony_parse(text: str, step: int, *, parallel: bool = False, reasoning: bool = True, cut: bool = False
                  ) -> tuple[str, str, list[tuple[str, str]]]:
    """A gpt-oss turn's thought, content and calls (name, arguments as written) fed ``step`` characters at a time
    through the split of its messages and the parser."""
    split, p = HarmonySplitter(MESSAGES, reasoning=reasoning), HARMONY.parser(TOOLS, parallel=parallel)
    parts = []
    for i in range(0, len(text), step):
        parts += p.parts(split.feed(text[i:i + step]))
    parts += p.parts(split.flush()) + p.flush(cut=cut)
    calls: dict[int, list[str]] = {}
    for kind, c in parts:
        if kind == "tool_call":
            if c.index not in calls:
                assert c.id and c.id.startswith("call_") and c.name, "a call's first part names it"
                calls[c.index] = [c.name, ""]
            calls[c.index][1] += c.arguments
    assert p.calls == len(calls) or p.calling
    return ("".join(v for k, v in parts if k == "reasoning_content"), "".join(v for k, v in parts if k == "content"),
            [(n, a) for n, a in calls.values()])


def harmony_call(name: str, args: str, *, role: bool = False) -> str:
    """A call's message, the recipient after the channel (``role``: after ``assistant``)."""
    if role:
        return f" to=functions.{name}<|channel|>commentary json<|message|>{args}"
    return f"<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{args}"


NOTE = "<|channel|>commentary<|message|>Let me look.<|end|><|start|>assistant"
HARMONY_VECTORS = [  # (thought, content, calls with their arguments as written)
    (ANALYSIS + "<|channel|>final<|message|>Hello, world!\nWhat's up?", "We need it.", "Hello, world!\nWhat's up?", []),
    (ANALYSIS + harmony_call("get_time", '{"city":"Oslo"}'), "We need it.", "", [("get_time", '{"city":"Oslo"}')]),
    (harmony_call("get_time", '{"city": "Oslo"}', role=True), "", "", [("get_time", '{"city": "Oslo"}')]),
    (NOTE + harmony_call("get_time", '{"city":"Oslo"}'), "", "Let me look.", [("get_time", '{"city":"Oslo"}')]),
    (harmony_call("python", '{"code":"x = {\\"a\\": [1]}\\n"}'), "", "",
     [("python", '{"code":"x = {\\"a\\": [1]}\\n"}')]),
    (harmony_call("empty_args", ""), "", "", [("empty_args", "{}")]),
    (harmony_call("empty_args", "{}<|end|>"), "", "", [("empty_args", "{}")]),
    (harmony_call("get_time", "not json"), "", "", [("get_time", "not json")]),
    (harmony_call("get_time", '{"city":'), "", "", [("get_time", '{"city":')]),
    ("<|channel|>final<|message|>Say to=functions.get_time", "", "Say to=functions.get_time", []),
]


@pytest.mark.parametrize("text,thought,content,calls", HARMONY_VECTORS)
def test_harmony(text: str, thought: str, content: str, calls: list) -> None:
    for step in (1, 3, len(text)):
        assert harmony_parse(text, step) == (thought, content, calls), step


def test_harmony_cut() -> None:
    """A call that a limit cut stays open, one whose object is whole is complete; with parallel calls, one per message;
    reasoning off: the thought in the content."""
    text = ANALYSIS + harmony_call("get_time", '{"city":"Oslo"}')
    split, p = HarmonySplitter(MESSAGES), HARMONY.parser(TOOLS, parallel=False)
    p.parts(split.feed(text[:-3]))
    p.parts(split.flush())
    assert p.flush(cut=True) == [] and p.calling and not p.done
    split, p = HarmonySplitter(MESSAGES), HARMONY.parser(TOOLS, parallel=False)
    p.parts(split.feed(text))
    assert p.done and not p.calling
    two = harmony_call("get_time", '{"city":"Oslo"}') + "<|end|><|start|>assistant" + harmony_call("get_weather", "{}")
    assert [n for n, _ in harmony_parse(two, 4, parallel=True)[2]] == ["get_time", "get_weather"]
    assert harmony_parse(two, 4)[1:] == ("", [("get_time", '{"city":"Oslo"}')])
    assert harmony_parse(text, 5, reasoning=False)[1] == "<|channel|>analysis<|message|>We need it.<|end|>"
    for name in (None, "get_time"):  # (a forced opener, then the model's text)
        rest = '{"city":"Oslo"}' if name else 'get_time <|constrain|>json<|message|>{"city":"Oslo"}'
        assert harmony_parse(HARMONY.opener(name) + rest, 1)[2] == [("get_time", '{"city":"Oslo"}')], name


def test_openers() -> None:
    """A forced opener, then the model's text: the parser reads them as one call."""
    for syntax, rest, name in [(QWEN_XML, "get_time>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
                                None),
                               (QWEN_XML, "<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
                                "get_time"),
                               (GEMMA4, 'get_time{city:<|"|>Oslo<|"|>}<tool_call|>', None),
                               (GEMMA4, 'city:<|"|>Oslo<|"|>}<tool_call|>', "get_time"),
                               (LLAMA3, 'get_time", "parameters": {"city": "Oslo"}}', None),
                               (LLAMA3, '{"city": "Oslo"}}', "get_time"),
                               (GLM45, "get_time<arg_key>city</arg_key><arg_value>Oslo</arg_value></tool_call>", None),
                               (GLM45, "<arg_key>city</arg_key><arg_value>Oslo</arg_value></tool_call>", "get_time"),
                               (MINICPM5, 'get_time"><param name="city">Oslo</param></function>', None),
                               (MINICPM5, '<param name="city">Oslo</param></function>', "get_time"),
                               (HERMES, 'get_time", "arguments": {"city": "Oslo"}}\n</tool_call>', None),
                               (HERMES, '{"city": "Oslo"}}\n</tool_call>', "get_time")]:
        check(syntax, syntax.opener(name) + rest, "", [("get_time", {"city": "Oslo"})])


def test_detection() -> None:
    """The eight syntaxes from templates like the model files' (their marker lines), none from a template without
    tools."""
    qwen = "{{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}{{- '<parameter=' + args_name + '>\\n' }}"
    gemma = "{{- '<|tool_call>call:' + function['name'] + '{' -}}"
    llama = ("<|start_header_id|>{%- if tools is not none %}{{- '{\"name\": \"' + tool_call.name + '\", ' }}"
             "{{- '\"parameters\": ' }}{%- endif %}")
    glm = "{{- '<tool_call>' + tool_call.function.name }}{{- '<arg_key>' ~ k ~ '</arg_key><arg_value>' ~ v ~ '</arg_value>' }}"
    inkling = '{{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}'
    assert syntax_of(qwen) is QWEN_XML and syntax_of(gemma) is GEMMA4 and syntax_of(llama) is LLAMA3
    assert syntax_of(glm) is GLM45 and syntax_of(inkling) is INKLING
    hermes = "{{- '<tool_call>\\n{\"name\": \"' + tool_call.name + '\", \"arguments\": ' }}"
    assert syntax_of(hermes) is HERMES
    harmony = '{{- "<|start|>assistant to=functions." ~ name ~ "<|channel|>commentary " }}'
    assert syntax_of(harmony + '{{- "<|channel|>commentary<|message|>" }}') is HARMONY
    cpm = ("{{- '\\nTool usage guidelines:\\n' }}{{- '<function name=\"' ~ name ~ '\">' }}"
           "{{- '<param name=\"' ~ k ~ '\">' }}")
    assert syntax_of(cpm) is MINICPM5
    k2 = '{{- "<param name=" + name }}{{- "<function name=" + fn.name + ">" }}'  # (K2 Horizon's: not this syntax)
    assert syntax_of(k2) is None
    assert syntax_of("{% for message in messages %}{{ message['content'] }}{% endfor %}") is None


def test_functions_and_arguments() -> None:
    assert functions(None) == []
    assert functions([{"type": "function", "function": {"name": "f", "strict": True}}]) == \
        [{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}]
    for bad in ({"name": "f"}, [{"type": "code_interpreter"}], [{"type": "function", "function": {}}]):
        with pytest.raises(ValueError):
            functions(bad)
    m = {"role": "assistant", "content": None,
         "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": '{"a": [1]}'}},
                        {"id": "2", "type": "function", "function": {"name": "g", "arguments": ""}},
                        {"id": "3", "type": "function", "function": {"name": "h", "arguments": {"b": 2}}}]}
    out = call_arguments(m)
    assert [c["function"]["arguments"] for c in out["tool_calls"]] == [{"a": [1]}, {}, {"b": 2}]
    assert m["tool_calls"][0]["function"]["arguments"] == '{"a": [1]}'  # (not changed in place)
    with pytest.raises(ValueError):
        call_arguments({"tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]})


FILES = {"qwen": (lambda: qwen_gguf("Q4_K_M", "35B-A3B"), QWEN_XML), "minicpmv": (minicpmv_gguf, QWEN_XML),
         "gemma": (gemma_gguf, GEMMA4), "llama": (lambda: llama_gguf("Q4_K_M", "8B"), LLAMA3),
         "lfm3": (lambda: lfm3_gguf("QAD-Q4_0"), QWEN_XML), "spark": (lambda: spark_gguf("1.7B"), GLM45),
         "inkling": (inkling_gguf, INKLING), "qwen4": (qwen4_gguf, QWEN_XML), "minicpm5": (minicpm5_gguf, MINICPM5),
         "qwen3": (qwen3_gguf, HERMES), "gpt-oss": (gpt_oss_gguf, HARMONY)}


@pytest.mark.parametrize("family", FILES)
def test_model_templates(family: str) -> None:
    """The model files' templates: their syntax, a call with its result rendered as the model writes it, and the
    call's thought before a later user message kept with preserve_thinking (Qwen3.6's, Gemma's and LFM3's templates;
    MiniCPM-V's drops it; gpt-oss's drops it after an answer, ``tests/gpt_oss/test_chat.py``); Qwen4's thought ends at
    "</think>" alone."""
    path, syntax = FILES[family][0](), FILES[family][1]
    if not os.path.exists(path):
        pytest.skip(f"{path}: not here")
    g = GGUFFile(path)
    assert syntax_of(str(g.meta["tokenizer.chat_template"])) is syntax
    fns = functions([tool("get_time", {"city": {"type": "string"}})])
    msgs = [{"role": "user", "content": "Time in Oslo?"},
            call_arguments({"role": "assistant", "content": "Checking.", "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "get_time", "arguments": '{"city": "Oslo"}'}}]}),
            {"role": "tool", "tool_call_id": "c0", "content": "09:30"}]
    if family == "llama":
        from models.llama.tokenizer import chat_prompt
        text = chat_prompt(g, msgs, tools=fns, date="26 Jul 2024")
        assert '{"name": "get_time", "parameters": {"city": "Oslo"}}<|eot_id|>' in text
        # (several calls in a message: a message each, as the template takes one)
        two = call_arguments({**msgs[1], "tool_calls": msgs[1]["tool_calls"] * 2})
        assert chat_prompt(g, [msgs[0], two], tools=fns).count('<|end_header_id|>\n\n{"name": "get_time"') == 2
    elif family == "gemma":
        from models.gemma4.tokenizer import chat_prompt
        text = chat_prompt(g, msgs, tools=fns)
        assert "<|tool_call>call:get_time{city:<|\"|>Oslo<|\"|>}<tool_call|>" in text
        # (the answer's content closed the model's turn: a new one opens)
        assert text.endswith("Checking.<turn|>\n<|turn>model\n")
        assert chat_prompt(g, msgs[:1], tools=fns).endswith("<|turn>user\nTime in Oslo?<turn|>\n<|turn>model\n")
    elif family == "inkling":
        from models.inkling2.inkling import Inkling
        m = Inkling(path, spec_type="none")

        def chat_prompt(g: GGUFFile, msgs: list, tools: list, preserve_thinking: bool = False) -> str:
            return m.chat_text(msgs, tools=tools, preserve=preserve_thinking)
        text = chat_prompt(g, msgs, tools=fns)
        assert '<|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_time","args":{"city":"Oslo"}}' \
            '<|end_message|>' in text and '"name":"get_time"' in text
        assert text.endswith("<|message_tool|>get_time<|content_text|>09:30<|end_message|>")  # (no turn opened)
    elif family == "gpt-oss":
        from models.gpt_oss.chat import GptOssChat
        text = GptOssChat(path).chat_text(msgs, tools=fns)
        # (the content beside a call without a thought: the template's analysis)
        assert "<|channel|>analysis<|message|>Checking.<|end|><|start|>assistant to=functions.get_time" \
            '<|channel|>commentary json<|message|>{"city": "Oslo"}<|call|>' in text
        assert text.endswith("commentary<|message|>09:30<|end|><|start|>assistant")
    elif family == "minicpm5":
        from models.minicpm5.minicpm5 import MiniCPM5
        m = MiniCPM5(path)

        def chat_prompt(g: GGUFFile, msgs: list, tools: list, preserve_thinking: bool = False) -> str:
            return m.chat_text(msgs, tools=tools, preserve=preserve_thinking)
        text = chat_prompt(g, msgs, tools=fns)
        assert 'Checking.\n<function name="get_time"><param name="city">Oslo</param></function><|im_end|>' in text
        assert '"name": "get_time"' in text
        # (the parser reads the template's calls of an earlier turn back: every kind of value)
        args = {"code": CODE, "n": 3, "flag": True, "any": {"a": "<x>\n", "b": None}, "items": [1.5, "]]>&"]}
        call = {"id": "c0", "type": "function", "function": {"name": "mixed", "arguments": args}}
        twice = {"role": "assistant", "content": "", "tool_calls": [call, call]}
        rendered = chat_prompt(g, [msgs[0], twice], tools=fns)
        calls = rendered[rendered.index('<function name="mixed">'):rendered.rindex("</function>") + len("</function>")]
        mixed = functions([tool("mixed", {"code": {"type": "string"}, "n": {"type": "integer"},
                                          "flag": {"type": "boolean"}, "any": {"type": "object"},
                                          "items": {"type": "array"}})])
        p = MINICPM5.parser(mixed)
        parts = p.parts([("content", calls)]) + p.flush()
        got = [json.loads("".join(c.arguments for k, c in parts if k == "tool_call" and c.index == i)) for i in (0, 1)]
        assert got == [args, args] and not [v for k, v in parts if k == "content"]
    elif family == "spark":
        from models.spark.spark import Spark
        m = Spark(path)

        def chat_prompt(g: GGUFFile, msgs: list, tools: list, preserve_thinking: bool = False) -> str:
            return m.chat_text(msgs, tools=tools, preserve=preserve_thinking)
        text = chat_prompt(g, msgs, tools=fns)
        assert "Checking.<tool_call>get_time<arg_key>city</arg_key><arg_value>Oslo</arg_value></tool_call>" in text
        assert '"name":"get_time"' in text
    elif family == "qwen3":
        from models.tokenizer import chat_prompt
        text = chat_prompt(g, msgs, tools=fns)
        assert 'Checking.\n<tool_call>\n{"name": "get_time", "arguments": {"city": "Oslo"}}\n</tool_call><|im_end|>' in text
        assert '"name": "get_time"' in text
    else:
        from models.tokenizer import chat_prompt
        text = chat_prompt(g, msgs, tools=fns)
        assert "<tool_call>\n<function=get_time>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>" in text
        assert '"name": "get_time"' in text
        if family == "qwen4":
            assert thought_end(str(g.meta["tokenizer.chat_template"]), "</think>") == "</think>"
            assert text.endswith("<|im_start|>tool\n09:30\n<|im_end|>\n<|im_start|>assistant\n<think></think>")
    assert "09:30" in text
    if family not in ("llama", "gpt-oss"):  # (gpt-oss's template drops the thoughts before an answer itself)
        later = [msgs[0], {**msgs[1], "reasoning_content": "Oslo's clock."}, msgs[2], {"role": "assistant",
                 "content": "09:30."}, {"role": "user", "content": "And Rome?"}]
        kept = [("Oslo's clock." in chat_prompt(g, later, tools=fns, preserve_thinking=p)) for p in (False, True)]
        assert kept == [False, family not in ("minicpmv", "qwen3")]


def test_custom_tools() -> None:
    """Custom tools as the templates take them (a function of one string parameter ``input``) and their formats; a
    custom call in the history as a function's; a call's input streamed from its arguments' JSON text, whatever the
    fragments (escapes and surrogate pairs cut anywhere), and whole."""
    tools = [{"type": "custom", "custom": {"name": "calc", "description": "Math", "format": {
        "type": "grammar", "grammar": {"syntax": "lark", "definition": "start: /[0-9]+/"}}}},
             {"type": "custom", "custom": {"name": "note"}}, tool("get_time")]
    assert functions(tools)[0] == {"type": "function", "function": {"name": "calc", "description": "Math",
                                                                    "parameters": INPUT}}
    assert customs(tools) == {"calc": Custom("lark", "start: /[0-9]+/"), "note": Custom()}
    assert tool_name({"type": "custom", "custom": {"name": "calc"}}) == "calc" == \
        tool_name({"type": "function", "function": {"name": "calc"}})
    for bad in ({"type": "custom", "custom": {}}, {"type": "custom", "custom": {"name": "x", "format": {
            "type": "grammar", "grammar": {"syntax": "gbnf", "definition": "root ::= x"}}}}):
        with pytest.raises(ValueError, match="custom tool"):
            functions([bad])
    msg = call_arguments({"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "custom", "custom": {"name": "calc", "input": "1+2"}}]})
    assert msg["tool_calls"] == [{"id": "c1", "type": "function", "function": {"name": "calc",
                                                                               "arguments": {"input": "1+2"}}}]
    text = 'a "b" \\ c\né\x01 😀 end'
    args = json.dumps({"input": text})
    for step in (1, 2, 3, 7):
        s = InputStream()
        got = "".join(s.feed(args[i:i + step]) for i in range(0, len(args), step))
        assert got == text, step
    assert custom_input(json.dumps({"input": text}, ensure_ascii=False)) == text
    assert custom_input("not json") == "not json"


DEEP = "[" * 100_000 + "]" * 100_000  # (more than Python's json reads)
# texts that Python's json reads, or fails on, and that no client can read back: NaN and Infinity (a number beyond a
# float's range is one), half a surrogate pair, nesting past what writes a response
NOT_JSON = ["NaN", "Infinity", "-Infinity", "1e999", "[1, NaN]", '{"a": -Infinity}', '["\\ud800"]', '{"\\udfff": 1}',
            "[" * (MAX_DEPTH + 1) + "1" + "]" * (MAX_DEPTH + 1), DEEP]
NOT_JSON_IDS = ["nan", "inf", "-inf", "overflow", "nan-inside", "inf-inside", "surrogate", "surrogate-key", "deep",
                "deeper"]


@pytest.mark.parametrize("value", NOT_JSON, ids=NOT_JSON_IDS)
@pytest.mark.parametrize("syntax,call", [(QWEN_XML, qwen_call), (GLM45, glm_call), (MINICPM5, cpm_raw)],
                         ids=["qwen", "glm", "minicpm5"])
def test_values_without_json(syntax: Syntax, call: Callable[..., str], value: str) -> None:
    """A value that no JSON text carries is its text, whatever the schema allows beside a string."""
    for name, key in (("mixed", "any"), ("mixed", "n"), ("mixed", "items"), ("special_function", "arg1")):
        text = call(name, **{key: value})
        for step in (len(text),) if len(value) > 1000 else (len(text), 3, 1):
            assert parse(syntax, text, step) == ("", [(name, {key: value})]), (name, key, step)


def test_deepest_value() -> None:
    value = "[" * MAX_DEPTH + "1" + "]" * MAX_DEPTH
    assert parse(QWEN_XML, qwen_call("mixed", any=value), 3) == ("", [("mixed", {"any": json.loads(value)})])


@pytest.mark.parametrize("value", NOT_JSON, ids=NOT_JSON_IDS)
def test_whole_calls_without_json(value: str) -> None:
    """A Gemma or Llama call goes out whole: a value of it that no JSON text carries leaves it content (a Llama 3
    string that encodes one stays a string)."""
    text = f'{{"name": "mixed", "parameters": {{"any": {value}}}}}'
    check(LLAMA3, text, text, [])
    quoted = json.dumps({"name": "mixed", "parameters": {"items": value}})
    check(LLAMA3, quoted, "", [("mixed", {"items": value})])
    if value in ("1e999", DEEP) or value.startswith("[["):  # (Gemma's syntax writes these as JSON does)
        text = f"<|tool_call>call:mixed{{any:{value}}}"
        check(GEMMA4, text + "<tool_call|>", text, [])  # (content as any call that does not parse: no end marker)
    quoted = f'<|tool_call>call:mixed{{items:<|"|>{value}<|"|>}}<tool_call|>'
    check(GEMMA4, quoted, "", [("mixed", {"items": value})])


def test_llama_not_an_object() -> None:
    """A message of calls with something else after them is content."""
    for tail in ("1", "[1]", '"x"', "null"):
        text = '{"name": "get_time", "parameters": {"city": "Rome"}}; ' + tail
        check(LLAMA3, text, text, [])


def test_requests_without_json() -> None:
    """A request's own deeply nested JSON texts: refused (400), or a custom tool's input as it is."""
    call = {"type": "function", "function": {"name": "f", "arguments": DEEP}}
    with pytest.raises(ValueError, match="not JSON"):
        call_arguments({"role": "assistant", "tool_calls": [call]})
    assert custom_input(DEEP) == DEEP
    for so in ({"json": DEEP}, {"structural_tag": DEEP}):
        with pytest.raises(ApiError, match="not JSON"):
            constraint_of({"structured_outputs": so})
    assert typed("NaN", {"type": "number"}) == "NaN" and typed("1e999", {"type": "number"}) == "1e999"
