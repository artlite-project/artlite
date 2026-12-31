"""The grammar of an answer with tool calls (``answer``): the calls in the template's own syntax (``tools.Syntax``),
built from the texts its parser reads them by (``tools.QwenParser``, ``Glm45Parser``, ``GemmaParser``,
``LlamaParser``, ``MiniCPM5Parser``, ``HermesParser``), so that grammar and parser agree; a Lark grammar for llguidance
(``structured.Constraint`` lark).

| ``tool_choice`` | the answer |
|---|---|
| auto | free text and calls; ``parallel_tool_calls`` false: one call at most, then the end of the turn |
| required | calls (one with ``parallel_tool_calls`` false) |
| a named function | that function's call alone |
| auto with a ``response_format`` | calls, or the response format's JSON value |

Free text is any token but a call's opener (a special token or the model's marker, ``Model.marks``: Qwen's
``<tool_call>``, Gemma's ``<|tool_call>``; other tokens that spell it are free text) and the end of the turn (which ends
the grammar there): no lexer runs over it (masks of a few microseconds); an opener that is no token of the file is found
in the text (llguidance's lazy lexemes); Llama 3's calls are the whole message, which a call begins with ``{``, after
the token ``<|python_tag|>`` or without it. A call's name is one of the functions', its arguments the function's
``parameters``:

| syntax | arguments |
|---|---|
| ``QwenXml`` | ``<parameter=K>\\nV\\n</parameter>\\n`` per parameter in any order (``_params``), the required ones present |
| ``Glm45`` | ``<arg_key>K</arg_key><arg_value>V</arg_value>`` the same (a newline between them allowed) |
| ``Gemma4`` | ``{k:V,...}``, keys sorted (the template's ``dictsort``), strings between ``<|"|>``, nested objects too |
| ``Llama3`` | the JSON ``{"name": NAME, "parameters": {...}}`` |
| ``Inkling`` | ``{"name":NAME,"args":{...}}``, the arguments' JSON its keys sorted (the template's ``dictsort``) |
| ``MiniCPM5`` | ``<param name="K">V</param>`` as Qwen's; V as it is or a ``<![CDATA[V]]>`` section |
| ``Hermes`` | the JSON ``{"name": NAME, "arguments": {...}}`` between ``<tool_call>`` and ``</tool_call>`` |
| ``Harmony`` | the arguments' JSON as the message's text |

An Inkling call is a block of the model's turn (``Model.blocks``): its grammar holds the whole turn
(``Constraint.turn``), as llama.cpp's: thought and text blocks (their text free: any token but the blocks' end, header
and call markers and the end of the turn) before the calls; required: thought blocks alone before them; with a
response format, the value is a text block; ``tool_choice`` none: thought and text blocks alone (``no_calls``).

A Harmony call is a message of the turn too (gpt-oss), its grammar the whole turn's, as llama.cpp's: thoughts and
commentary notes, then one call, its header naming the recipient after the channel or after ``assistant``; under auto a
call or the final message; with a response format, the value is the final message; ``tool_choice`` none: the final
message after the others. A call, a final message end with a token of the end of the turn, which the grammar leaves to
the sampler.

A Qwen or GLM-4.5 value is the raw text of a parameter whose schema allows only strings (its ``enum``, ``const``,
``pattern``, ``minLength``, ``maxLength`` held; up to the closing tag, which it cannot contain, Qwen's newline before it
optional: the parser ends the value at the first one, as vLLM's ``qwen3_xml``), else the schema's JSON
(Qwen's booleans also ``True`` / ``False``: the parser maps them); a Gemma value uses Gemma's syntax, except numbers,
booleans and null, which use their JSON. A function's schema compiles exactly when the tool is ``strict`` (a keyword
not held: an error that names it), else leniently; an object that declares properties takes no others unless ``additionalProperties`` says so
(extra Qwen / GLM / MiniCPM5 parameters, extra Gemma keys at the end).

A MiniCPM5 string's raw text is any that does not begin ``<![CDATA[``; its section ends at the first ``]]></param>``, as
the parser reads it, and may hold the call markers' tokens (a value about calls, as the template's tokens have it);
another type's JSON comes bare or in a section (the template's form where it holds ``<`` or ``&``).

A custom tool (``tools.Custom``) is a function of one string parameter ``input``, written as any string parameter of the
syntax: its text any text, a regex's match (the parameter's ``pattern``), or a Lark grammar's text (the grammar a
sub-grammar, ``@name``: OpenAI's grammars are llguidance's Lark; Qwen's closing newline optional where its parser's
taking it off changes nothing). A grammar's lexemes are greedy and a sub-grammar has no stop text, so one with a lexeme
that goes on with the input's closing text (``lexemes.ending``: a catch-all such as Codex's ``/[\\s\\S]+/``) would keep
the call from ever ending: its input is free text there, as in Llama 3's JSON calls (a JSON string holds a regex, not a
Lark grammar), logged once. OpenAI's calls end with a special token, which no lexeme takes, and so do MiniCPM5's
(``</param>``; a section's ``]]>`` is text, so a grammar that can go on with it has the raw form alone, one that can
begin as a section does (``<![CDATA[``) the section alone, and one that can do both is free text); the other syntaxes'
closing texts are text tokens."""

import dataclasses
import json
import logging
import re
from typing import Any

import llguidance

from ..model import Blocks, Harmony
from ..structured import (
    Constraint,
    ConstraintError,
    GrammarMask,
    Vocab,
    closed_objects,
    grammar_error,
    harmony_free,
    harmony_messages,
    harmony_tokens,
    log_loosened,
    loosened,
    schema_error,
    self_contained,
)
from .lexemes import Ending, ending
from .tools import (
    Calls,
    Custom,
    GemmaParser,
    GemmaValue,
    Glm45Parser,
    HarmonyParser,
    HermesParser,
    InklingParser,
    MiniCPM5Parser,
    QwenParser,
    resolve,
    schema_types,
)

log = logging.getLogger("artlite.server")

ANY = r"(.|\n)*"  # (a regex of any text: a raw string's)
LEAD = r"/[ \t\r\n]{1,8}/"  # (blanks before an answer's first call or value: a forced opener's gap)
SEP = r"/[ \t\n]{1,4}/"  # (between required calls)
LLAMA_SEP = r"/[ \t\n;]{1,6}/"  # (Llama 3's: white space or ";", ``LlamaParser``)
LLAMA_TAG = "<|python_tag|>"  # (a control token: no text)
STRING_KEYS = {"enum", "const", "pattern", "minLength", "maxLength"}  # (a raw string's keywords held)
NOTES = {"description", "title", "default", "examples", "$comment", "deprecated", "readOnly", "writeOnly", "$schema",
         "$id", "type", "nullable", "contentMediaType", "contentEncoding"}  # (keywords that constrain nothing here)


def lit(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


class Grammar:
    """A Lark grammar under construction: ``rule`` names an expansion, ``token`` a text that may be a special token or
    a marker (``<[id]>``: ``Vocab.special_id``) or plain (a literal)."""

    def __init__(self, v: Vocab):
        self.v = v
        self.rules: dict[str, str] = {}
        self.subs: dict[str, str] = {}  # (sub-grammars by name: custom tools' Lark grammars)
        self._once: dict[str, str] = {}  # (``once``'s rules by body)
        self._n = 0

    def rule(self, body: str, hint: str = "r", *, attrs: str = "") -> str:
        self._n += 1
        name = f"{hint}_{self._n}"
        self.rules[f"{name}{attrs}"] = body
        return name

    def once(self, body: str, hint: str = "r", *, attrs: str = "") -> str:
        """``rule``, one per body: a lexeme that many calls name is one in the lexer."""
        if body not in self._once:
            self._once[body] = self.rule(body, hint, attrs=attrs)
        return self._once[body]

    def token(self, text: str) -> str:
        i = self.v.special_id(text)
        return f"<[{i}]>" if i is not None else lit(text)

    def special(self, text: str) -> int | None:
        return self.v.special_id(text)

    def text(self, start: str) -> str:
        return "%llguidance {}\n" + f"start: {start}\n" + "".join(f"{k}: {b}\n" for k, b in self.rules.items())

    def sub(self, lark: str) -> str:
        """A Lark grammar as a sub-grammar: its reference."""
        name = f"input_{len(self.subs)}"
        self.subs[name] = lark
        return f"@{name}"

    def constraint(self, start: str) -> Constraint:
        return Constraint("lark", self.text(start), name="tools", subs=tuple(self.subs.items()))


def _ref(root: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """A local ``$ref``'s target in the function's parameters (as the parser types it: ``tools.resolve``)."""
    out = resolve(root, schema)
    return out if isinstance(out, dict) else schema


class Tool:
    """A function's call grammar under construction: ``g``, its name, its ``parameters`` (``root``), ``strict``; a
    custom tool's (``custom``): its input's grammar ``sub`` (a Lark grammar's reference), or its pattern in ``root``."""

    def __init__(self, g: Grammar, fn: dict[str, Any], strict: bool, custom: Custom | None = None, *,
                 end: str | None = None):
        self.g, self.name, self.strict, self.sub = g, fn["name"], strict or custom is not None, None
        self.newline = False  # (a sub-grammar's input: Qwen's closing newline optional, ``lexemes.Ending``)
        self.custom = custom
        params = fn.get("parameters")
        self.root = params if isinstance(params, dict) else {}
        if not self.strict:
            self.root, notes = loosened(self.root, every=True)
            log_loosened(f"tool {self.name!r}", notes)
        if custom is not None:
            value: dict[str, Any] = {"type": "string"}
            rx = _unanchored(custom.definition) if custom.syntax == "regex" else ""
            if custom.syntax != "text":  # (a regex as the call holds it: text before and after it)
                msg = grammar_error(custom.definition if custom.syntax == "lark" else
                                     llguidance.LLMatcher.grammar_from_regex(f"a(?:{rx})a"))
                if msg is not None:
                    raise ConstraintError(f"custom tool {self.name!r}: its {custom.syntax} grammar: {msg}")
            if custom.syntax == "regex":
                value["pattern"] = f"^(?:{rx})$"
            elif custom.syntax == "lark":
                # (end "": the closing text is a special token, which no lexeme takes)
                e = None if end is None else ending(custom.definition, end) if end else Ending(None)
                if e is not None and e.over is None:
                    self.sub, self.newline = g.sub(custom.definition), e.newline
                else:  # (free text: the call can end)
                    self.free("a JSON string cannot hold a Lark grammar" if e is None else
                              f"its grammar's {e.over} can go on with the call's closing text {end!r}")
            self.root = {"type": "object", "properties": {"input": value}, "required": ["input"],
                         "additionalProperties": False}
        self.json = Constraint("json_schema", "{}", strict=self.strict, name=self.name)

    def free(self, why: str) -> None:
        """Log once that a custom tool's input is free text, and why."""
        if (self.name, self.custom.definition, why) not in _warned:
            _warned.add((self.name, self.custom.definition, why))
            log.warning("custom tool %r: %s: its input is free text in this template's calls", self.name, why)

    def unheld(self, schema: dict[str, Any], held: set[str], where: str) -> None:
        """A strict tool's schema keyword this syntax does not hold: an error that names it."""
        if self.strict:
            extra = sorted(set(schema) - held - NOTES)
            if extra:
                raise ConstraintError(f"tool {self.name!r}: {where}: {', '.join(extra)} cannot be held in this "
                                      f"template's call syntax (strict)")

    def json_value(self, schema: dict[str, Any], *, loose: dict[str, Any] | None = None) -> str:
        """A JSON value of a subschema (llguidance's JSON, the response format's rules: closed objects, bounded white
        space), its errors named by the tool; of ``loose`` (any) where the subschema does not compile and the tool is
        not strict."""
        s = self.json.schema(closed_objects(self_contained(self.root, schema)))
        msg = schema_error(s)
        if msg is not None and self.strict:
            raise ConstraintError(f"tool {self.name!r}: {msg}")
        if msg is not None:  # (alone, though the whole compiles)
            what = "the schema of a parameter" if loose is None else "the parameters' schema"
            log_loosened(f"tool {self.name!r}", (f"{what} ({msg.splitlines()[-1]})",))
            s = self.json.schema(loose or {})
        return "%json " + json.dumps(s, ensure_ascii=False)

    def json_call(self, key: str, root: dict[str, Any]) -> str:
        """A whole call as JSON: its ``name`` and, under ``key``, its arguments (``root``: their schema)."""
        def call(arguments: dict[str, Any]) -> dict[str, Any]:
            return {"type": "object", "properties": {"name": {"const": self.name}, key: arguments},
                    "required": ["name", key], "additionalProperties": False}

        return self.json_value(call(root), loose=call({"type": "object"}))

    def properties(self) -> tuple[list[tuple[str, dict[str, Any], bool]], bool]:
        """The parameters in the schema's order (name, schema, required) and whether others are allowed."""
        root = _ref(self.root, self.root)
        props = root.get("properties") if isinstance(root.get("properties"), dict) else {}
        required = set(root.get("required") or []) if isinstance(root.get("required"), list) else set()
        extra = root.get("additionalProperties", "properties" not in root) not in (False, None)
        out = [(k, s if isinstance(s, dict) else {}, k in required) for k, s in props.items()]
        return out, extra

    def raw_string(self, schema: dict[str, Any]) -> str | None:
        """The regex of a raw string value (the text between its tags), or None: the schema allows more
        than strings (its JSON)."""
        s = _ref(self.root, schema)
        types = schema_types(s)
        if not types or ("string" in types and types != {"string"}):  # (any text: the parser types it, a string as is)
            self.unheld(s, set(), "a parameter of strings and other types")
            return ANY
        if types != {"string"}:
            return None
        self.unheld(s, STRING_KEYS, "a string parameter")
        listed = [s["const"]] if "const" in s else s.get("enum")
        if values := [x for x in listed if isinstance(x, str)] if isinstance(listed, list) else []:
            return "(" + "|".join(_escape(x) for x in values) + ")"
        if isinstance(s.get("pattern"), str):  # (JSON Schema's: unanchored, the text contains a match)
            rx = llguidance.regex_to_lark(_containing(s["pattern"]), "dw")
            why = None if self.strict else grammar_error(llguidance.LLMatcher.grammar_from_lark(f"start: /{rx}/"))
            if why is None:
                return rx
            log_loosened(f"tool {self.name!r}", (f"pattern {json.dumps(s['pattern'])} ({why.splitlines()[-1]})",))
        lo, hi = s.get("minLength"), s.get("maxLength")
        if isinstance(lo, int) or isinstance(hi, int):
            return rf"(.|\n){{{lo if isinstance(lo, int) else 0},{hi if isinstance(hi, int) else ''}}}"
        return ANY


_warned: set[tuple[str, str, str]] = set()
MAX_PERMUTE = 6  # the required parameters a call takes in any order (2^n rules; llama.cpp's COMMON_CHAT_MAX_PERMUTE)


def _escape(text: str) -> str:
    """A text as a regex of itself (Lark's ``/.../``)."""
    out = []
    for c in text:
        if c in "\\.^$|?*+()[]{}/":
            out.append("\\" + c)
        elif c == "\n":
            out.append("\\n")
        elif c == "\t":
            out.append("\\t")
        else:
            out.append(c)
    return "".join(out)


_REGEX_PART = re.compile(r"\\.|\[\^?\]?(?:\\.|[^\]\\])*\]|.", re.DOTALL)  # (an escape, a class, a character)


def _unanchored(rx: str) -> str:
    """A custom tool's regex without the ``^`` and ``$`` around it (the whole input matches it anyway)."""
    rx = rx.removeprefix("^")
    if rx.endswith("$") and (len(rx) - 1 - len(rx[:-1].rstrip("\\"))) % 2 == 0:  # (an even run of \\: not \\$)
        rx = rx[:-1]
    return rx


def _containing(pattern: str) -> str:
    """The regex, a group, of the whole texts that contain a match of ``pattern``: each of its alternatives has its own
    ``^`` and ``$``."""
    alts, depth = [""], 0
    for m in _REGEX_PART.finditer(pattern):
        c = m.group()
        depth += (c == "(") - (c == ")")
        if c == "|" and depth == 0:
            alts.append("")
        else:
            alts[-1] += c
    out = []
    for a in alts:
        body = a.removeprefix("^")
        inner = _unanchored("^" + body)  # (its $ off)
        out.append(f"{'' if a != body else ANY}({inner}){'' if inner != body else ANY}")
    return f"({'|'.join(out)})"


def _begins(lark: str, text: str, v: Vocab) -> bool:
    """Whether a Lark grammar takes a text that begins with ``text``."""
    ids = v.tokenizer.tokenize_str(text)
    return GrammarMask(v, llguidance.LLMatcher.grammar_from_lark(lark)).valid_prefix(ids) == len(ids)


# ----------------------------------------------------------------------
# The syntaxes
# ----------------------------------------------------------------------


_QWEN_END = rf"(\n)?{_escape(QwenParser.END)}"  # (a raw value's end: QwenParser's, the first closing tag)


def _qwen_value(t: Tool, k: str, schema: dict[str, Any]) -> str:
    """A Qwen parameter after ``<parameter=K>\\n``: its value, ``\\n</parameter>\\n``."""
    g, end = t.g, "\n" + QwenParser.END
    if t.sub is not None:  # (the newline optional where a lexeme of the input may take it: ``lexemes``)
        return f'{t.sub} "\\n"{"?" if t.newline else ""} {lit(QwenParser.END + chr(10))}'
    raw = t.raw_string(schema)
    if raw is not None:  # (up to the first closing tag, as the parser reads it: the newline before it optional)
        v = g.rule(f"/{raw}{_QWEN_END}/", "v", attrs="[lazy]")
        return f'{v} "\\n"'
    alt = t.json_value(schema)
    types = schema_types(_ref(t.root, schema))
    python = [w for k, ws in (("boolean", ('"True"', '"False"')), ("null", ('"None"',))) if k in types for w in ws]
    if python:  # (Qwen's template writes Python's literals; the parser maps them)
        alt = f"({alt} | {' | '.join(python)})"
    return f"{alt} {lit(end + chr(10))}"


def _qwen_call(t: Tool) -> str:
    g = t.g
    props, extra = t.properties()
    items = [(g.rule(f"{lit(QwenParser.PARAM_HEAD + k + QwenParser.NAME_END + chr(10))} {_qwen_value(t, k, s)}", "p"),
              req) for k, s, req in props]
    others = ""
    if extra:
        any_value = g.rule(f"/{ANY}{_QWEN_END}/", "v", attrs="[lazy]")
        others = g.rule(f'({lit(QwenParser.PARAM_HEAD)} /[^>\\n]+/ ">\\n" {any_value} "\\n")*', "x")
    return f'{lit(t.name + QwenParser.NAME_END + chr(10))} {_params(g, items)} {others} ' \
           f'{lit(QwenParser.FUNCTION_END + chr(10))} {g.token(QwenParser.CLOSE)}'


def _glm_call(t: Tool) -> str:
    g = t.g
    P = Glm45Parser
    nl = '"\\n"?'
    end_special = g.special(P.VALUE_END) is not None
    props, extra = t.properties()

    def value(schema: dict[str, Any]) -> str:
        if t.sub is not None:
            return f"{t.sub} {g.token(P.VALUE_END)}"
        raw = t.raw_string(schema)
        if raw is None:
            return f"{t.json_value(schema)} {g.token(P.VALUE_END)}"
        if end_special:  # (the value cannot contain the special token)
            body = g.rule(r"/(.|\n)+/" if raw == ANY else f"/{raw}/", "v")
            return f"{body}? {g.token(P.VALUE_END)}"
        return g.rule(f"/{raw}{_escape(P.VALUE_END)}/", "v", attrs="[lazy]")

    items = [(g.rule(f"{nl} {g.token(P.KEY)} {lit(k)} {g.token(P.KEY_END)} {nl} {g.token(P.VALUE)} {value(s)}", "p"),
              req) for k, s, req in props]
    others = g.rule(f"({nl} {g.token(P.KEY)} /[^<\\n]+/ {g.token(P.KEY_END)} {nl} {g.token(P.VALUE)} {value({})})*",
                    "x") if extra else ""
    return f"{lit(t.name)} {_params(g, items)} {others} {nl} {g.token(P.CLOSE)}"


def _minicpm5_value(t: Tool, schema: dict[str, Any]) -> str:
    """A MiniCPM5 parameter after ``<param name="K">``: its value and ``</param>``."""
    g, P = t.g, MiniCPM5Parser
    cdata, close, end = lit(P.CDATA), lit(P.CDATA_END), g.token(P.END)
    if t.sub is not None:
        over = ending(t.custom.definition, P.CDATA_END).over
        forms = [] if _begins(t.custom.definition, P.CDATA, g.v) else [f"{t.sub} {end}"]
        if over is None:
            forms.append(f"{cdata} {t.sub} {close} {end}")
        if forms:
            return f"({' | '.join(forms)})"
        t.free(f"its input may begin with {P.CDATA!r} and its grammar's {over} can go on with {P.CDATA_END!r}")
    raw = t.raw_string(schema)
    if raw is None:
        j = g.once(t.json_value(schema), "j")
        return f"({j} | {cdata} {j} {close}) {end}"
    bare = rf"~/{_escape(P.CDATA)}(.|\n)*/"  # (a raw value does not begin as a section does)
    if g.special(P.END) is None:  # (markers that are text: up to the first end, as the parser reads it)
        value = g.once(f"/{raw}{_escape(P.END)}/ & {bare}", "v", attrs="[lazy]")
        section = g.once(f"/{raw}{_escape(P.CDATA_END + P.END)}/", "v", attrs="[lazy]")
        return f"({value} | {cdata} {section})"
    if raw != ANY:
        value = g.once(f"/{raw}/ & {bare}", "V")
        section = g.once(f"/{raw}{_escape(P.CDATA_END)}/", "V")
        return f"({value} | {cdata} {section}) {end}"
    # any text: the raw form holds no marker; a section holds them all, </param> except after "]]>"
    value = g.once(f"/(.|\\n)+/ & {bare}", "V")
    last = g.once(rf"/(.|\n)*{_escape(P.CDATA_END)}/", "V")
    before_end = g.once(rf"/(.|\n)+/ & ~/(.|\n)*{_escape(P.CDATA_END)}/", "V")
    text = g.once(r"/(.|\n)+/", "V")
    others = " | ".join(g.token(m) for m in (P.OPEN, P.FUNCTION_END, P.PARAM))
    held = g.once(f"({before_end}? {end} | {text}? ({others}))*", "c")
    return f"({value}? {end} | {cdata} {held} {last} {end})"


def _minicpm5_call(t: Tool) -> str:
    g, P = t.g, MiniCPM5Parser
    props, extra = t.properties()

    def param(name: str, value: str) -> str:
        return f"{g.token(P.PARAM)} {lit(P.NAME_HEAD)} {name} {lit(P.NAME_END)} {value}"

    items = [(g.rule(param(lit(k), _minicpm5_value(t, s)), "p"), req) for k, s, req in props]
    others = ""
    if extra:
        name = rf'/[^"\n]{{1,{P.LONGEST}}}/'
        others = g.rule(f"({param(name, _minicpm5_value(t, {}))})*", "x")
    return f"{lit(t.name + P.NAME_END)} {_params(g, items)} {others} {g.token(P.FUNCTION_END)}"


def _llama_call(t: Tool, key: str = "parameters") -> str:
    return t.json_call(key, t.root or {"type": "object"})


def _hermes_call(t: Tool) -> str:
    """A Hermes call after ``<tool_call>``: Llama's JSON, its arguments' key another, on a line of its own."""
    return f'"\\n" {_llama_call(t, "arguments")} "\\n" {t.g.token(HermesParser.CLOSE)}'


def _inkling_call(t: Tool) -> str:
    """An Inkling call after its block's header: ``NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}``, the
    block's end (the JSON one value: a token may span its name and arguments, ``":{"``)."""
    g, P = t.g, InklingParser
    root = _ref(t.root, t.root) or {"type": "object"}
    if isinstance(root.get("properties"), dict):  # (the template writes the arguments' keys sorted)
        root = {**root, "properties": dict(sorted(root["properties"].items()))}
    return f"{lit(t.name)} {g.token(P.CALL)} {t.json_call('args', root)} {g.token(P.CLOSE)}"


def _blocks(g: Grammar, blocks: Blocks, *, text: bool = True) -> str:
    """A rule of a turn's thought blocks (``text``: and text blocks), any number: their text any token but the
    blocks' markers that cannot be in it (the end, a header, a call's) and the end of the turn."""
    stops = {g.special(t) for t in (blocks.end, blocks.header, blocks.call) if t} | set(g.v.eos)
    free = g.rule("<[^" + ",".join(str(i) for i in sorted(stops)) + "]>*", "free")
    kinds = f"({g.token(blocks.thought)} | {g.token(blocks.text)})" if text else g.token(blocks.thought)
    return g.rule(f"({g.token(blocks.header)} {kinds} {free} {g.token(blocks.end)})*", "blocks")


def _turn(g: Grammar, start: str) -> Constraint:
    return dataclasses.replace(g.constraint(start), turn=True)


def no_calls(blocks: Blocks | Harmony, v: Vocab) -> Constraint:
    """A block model's turn without calls (``tool_choice`` none: its thought and text blocks alone; a harmony model's:
    its thoughts and notes, then the final message)."""
    g = Grammar(v)
    if isinstance(blocks, Harmony):
        return _turn(g, f"{_harmony_thoughts(g, blocks)} {_harmony_final(g, blocks)}")
    return _turn(g, _blocks(g, blocks))


def _inkling(g: Grammar, calls: Calls, bodies: list[str], response: Constraint | None, b: Blocks) -> Constraint:
    """The whole turn of an Inkling answer with calls (module docstring)."""
    call = g.rule(f"{g.token(b.header)} ({' | '.join(bodies)})", "call")
    many = g.rule(f"{call}+" if calls.parallel else call, "calls")
    if response is not None and calls.choice == "auto":
        text = f"{g.token(b.header)} {g.token(b.text)} {response_value(response)} {g.token(b.end)}"
        return _turn(g, f"{_blocks(g, b, text=False)} ({many} | {text})")
    if calls.choice != "auto":
        return _turn(g, f"{_blocks(g, b, text=False)} {many}")
    return _turn(g, f"{_blocks(g, b)} {call}{'*' if calls.parallel else '?'}")


def _harmony_thoughts(g: Grammar, h: Harmony) -> str:
    """A rule of a turn's thoughts and commentary notes (``structured.harmony_messages``)."""
    return g.rule(harmony_messages(h, g.v), "thoughts")


def _harmony_final(g: Grammar, h: Harmony) -> str:
    """A rule of the final message of free text (``constrain`` and a type before the text as the model may write)."""
    t = harmony_tokens(h, g.v)
    kind = f'(" "? <[{t["constrain"]}]> /[a-zA-Z0-9_-]+/)?'
    return g.rule(f'<[{t["channel"]}]> "final" {kind} <[{t["message"]}]> {harmony_free(h, g.v)}', "final")


def _harmony_call(t: Tool, h: Harmony) -> tuple[str, str]:
    """A function's call after its header's recipient, in either form: ``NAME <|constrain|>json<|message|>ARGUMENTS``
    where the recipient follows the channel, ``NAME<|channel|>commentary json<|message|>ARGUMENTS`` where it follows
    ``assistant``."""
    g = t.g
    ch, msg, con = (g.token(m) for m in (h.channel, h.message, h.constrain))
    kind = f'(" "? {con} "json" | " json")?'
    root = _ref(t.root, t.root)
    args = g.rule(t.json_value({"type": "object", **root}, loose={"type": "object"}), "args")
    return (g.rule(f"{lit(t.name)} {kind} {msg} {args}", "fn"),
            g.rule(f'{lit(t.name)} {ch} "commentary" {kind} {msg} {args}', "fn"))


def _harmony(g: Grammar, calls: Calls, bodies: list[tuple[str, str]], response: Constraint | None, h: Harmony
             ) -> Constraint:
    """The whole turn of a harmony model's answer with calls (module docstring)."""
    t = harmony_tokens(h, g.v)
    recipient = lit(" to=functions.")
    after_channel = f'<[{t["channel"]}]> "commentary" {recipient} ({" | ".join(a for a, _ in bodies)})'
    after_role = f'{recipient} ({" | ".join(r for _, r in bodies)})'
    call = g.rule(f"{after_channel} | {after_role}", "call")
    thoughts = _harmony_thoughts(g, h)
    if calls.choice != "auto":
        return _turn(g, f"{thoughts} {call}")
    if response is None:
        return _turn(g, f"{thoughts} ({call} | {_harmony_final(g, h)})")
    final = f'<[{t["channel"]}]> "final" <[{t["message"]}]> {response_value(response)}'
    return _turn(g, f"{thoughts} ({call} | {final})")


class _Gemma:
    """Gemma 4's value syntax of a schema (``tools.GemmaValue``: the template's ``format_argument``): rules per
    subschema, local references as separate rules (for recursion)."""

    def __init__(self, t: Tool):
        self.t, self.g = t, t.g
        self.q = self.g.token(GemmaValue.Q)
        self.refs: dict[str, str] = {}
        self._any: str | None = None

    def any(self) -> str:
        """Any value (a schema that says nothing)."""
        if self._any is None:
            g = self.g
            name = self._any = g.rule("", "any")
            key = "/[^:,{}\\[\\]<\\s]+/"
            obj = f'"{{" ({key} ":" {name} ("," {key} ":" {name})*)? "}}"'
            g.rules[name] = (f"{self.string()} | {_scalar('number')} | \"true\" | \"false\" | \"null\" | "
                             f'{obj} | "[" ({name} ("," {name})*)? "]"')
        return self._any

    def string(self, raw: str | None = None) -> str:
        """A string between ``<|"|>`` (``raw``: its pattern; the text up to the closing one, which it cannot
        contain)."""
        q = GemmaValue.Q
        if self.g.special(q) is not None:
            body = r"/(.|\n)+/" if raw in (None, ANY) else self.g.rule(f"/{raw}/", "s")
            return f"{self.q} {body}? {self.q}"
        return f"{lit(q)} {self.g.rule(f'/{raw or ANY}{_escape(q)}/', 's', attrs='[lazy]')}"

    def value(self, schema: object) -> str:
        t, g = self.t, self.g
        if not isinstance(schema, dict) or not schema:
            return self.any()
        if isinstance(schema.get("$ref"), str):
            ref = schema["$ref"]
            if ref not in self.refs:
                self.refs[ref] = g.rule("", "ref")
                g.rules[self.refs[ref]] = self.value(_ref(t.root, {"$ref": ref}) if _ref(t.root, schema) is not schema
                                                     else {})
            return self.refs[ref]
        for key in ("anyOf", "oneOf"):
            if isinstance(schema.get(key), list):
                t.unheld(schema, {key}, "a union")
                return "(" + " | ".join(self.value(s) for s in schema[key]) + ")"
        if "const" in schema or "enum" in schema:
            values = [schema["const"]] if "const" in schema else list(schema["enum"])
            return "(" + " | ".join(self.literal(v) for v in values) + ")"
        kind = schema.get("type")
        if isinstance(kind, list):
            return "(" + " | ".join(self.value({**schema, "type": k}) for k in kind) + ")"
        if kind == "string":
            return f"{self.q} {t.sub} {self.q}" if t.sub is not None else self.string(t.raw_string(schema))
        if kind in ("integer", "number", "boolean", "null"):
            return t.json_value(schema)
        if kind == "array" or "items" in schema:
            t.unheld(schema, {"items", "minItems", "maxItems"}, "an array")
            item = self.value(schema.get("items"))
            lo, hi = schema.get("minItems", 0), schema.get("maxItems")
            if not lo and hi is None:
                return f'"[" ({item} ("," {item})*)? "]"'
            rest = f'("," {item}){{{max(lo - 1, 0)},{"" if hi is None else max(hi - 1, 0)}}}'
            return f'"[" {item} {rest} "]"' if lo else f'"[" ({item} {rest})? "]"'
        if kind == "object" or "properties" in schema:
            t.unheld(schema, {"properties", "required", "additionalProperties"}, "an object")
            return self.obj(schema)
        return self.any()

    def obj(self, schema: dict[str, Any]) -> str:
        g = self.g
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        required = set(schema.get("required") or [])
        items = [(g.rule(f"{lit(k + ':')} {self.value(s)}", "k"), k in required) for k, s in sorted(props.items())]
        if schema.get("additionalProperties", "properties" not in schema) not in (False, None):
            extra = self.value(schema["additionalProperties"]) if isinstance(schema.get("additionalProperties"),
                                                                             dict) else self.any()
            key = "/[^:,{}\\[\\]<\\s]+/"
            items.append((g.rule(f'{key} ":" {extra} ("," {key} ":" {extra})*', "x"), False))  # (extra keys, last)
        return f'"{{" {_seq(g, items, chr(34) + "," + chr(34))} "}}"'

    def literal(self, value: object) -> str:
        """A value as the template writes it (``format_argument``)."""
        if isinstance(value, str):
            return f"{self.q} {lit(value)} {self.q}" if value else f"{self.q} {self.q}"  # (q: a token or its text)
        if isinstance(value, bool):
            return '"true"' if value else '"false"'
        if value is None:
            return '"null"'
        if isinstance(value, dict):
            inner = ' "," '.join(f"{lit(str(k) + ':')} {self.literal(v)}" for k, v in sorted(value.items()))
            return f'"{{" {inner} "}}"'
        if isinstance(value, list):
            return '"[" ' + ' "," '.join(self.literal(v) for v in value) + ' "]"'
        return lit(str(value))


def _scalar(kind: str) -> str:
    return "%json " + json.dumps({"type": kind})


def _gemma_call(t: Tool) -> str:
    gv = _Gemma(t)
    root = _ref(t.root, t.root)
    obj = gv.obj(root if root else {"type": "object", "properties": {}})
    return f"{lit(t.name)} {obj} {t.g.token(GemmaParser.CLOSE)}"


def _params(g: Grammar, items: list[tuple[str, bool]]) -> str:
    """A tagged call's parameters (each the text of one, whether required) as a model may write them: the optional ones
    anywhere, the required ones each once, in any order (more than ``MAX_PERMUTE``: in the schema's), as llama.cpp's
    grammars take them (Qwen's ``permute``, MiniCPM5's any order). A key that comes twice has its last value."""
    optional = " | ".join(item for item, req in items if not req)
    skip = g.rule(f"({optional})*", "o") if optional else ""
    required = [item for item, req in items if req]
    if len(required) > MAX_PERMUTE:
        return " ".join([skip, *(f"{item} {skip}" for item in required)])
    rest = {0: skip}  # (what may follow, by the set of required parameters still to come)
    for left in range(1, 1 << len(required)):
        rest[left] = g.rule(f"{skip} (" + " | ".join(f"{item} {rest[left & ~(1 << i)]}" for i, item in
                                                    enumerate(required) if left >> i & 1) + ")", "p")
    return rest[(1 << len(required)) - 1]


def _seq(g: Grammar, items: list[tuple[str, bool]], sep: str) -> str:
    """Items in their order, each optional unless required, ``sep`` between those present (a rule; empty: "")."""
    if not items:
        return ""
    after: list[str] = [""] * (len(items) + 1)  # (the rest from item i, one item already present)
    first: list[str] = [""] * (len(items) + 1)  # (the rest from item i, none present yet)
    for i in range(len(items) - 1, -1, -1):
        item, req = items[i]
        s = f"{sep} " if sep else ""
        a = f"{s}{item} {after[i + 1]}".strip()
        after[i] = g.rule(a, "a") if req else g.rule(f"({a})?", "a") if not after[i + 1] else \
            g.rule(f"{a} | {after[i + 1]}", "a")
        if req:
            first[i] = g.rule(f"{item} {after[i + 1]}".strip(), "f")
        elif first[i + 1]:
            first[i] = g.rule(f"{item} {after[i + 1]} | {first[i + 1]}".strip(), "f")
        else:
            first[i] = g.rule(f"({item} {after[i + 1]})?".replace(" )", ")"), "f")
    return first[0]


# ----------------------------------------------------------------------
# The answer
# ----------------------------------------------------------------------


def answer(calls: Calls, v: Vocab, response: Constraint | None = None, *, blocks: Blocks | Harmony | None = None
           ) -> Constraint:
    """The grammar of an answer with ``calls`` (``Calls.choice``: auto, required or a named function;
    ``Calls.parallel``) over ``v``'s tokens, and with ``response`` (a JSON response format, under auto: a call or that
    value); ``blocks``: the model's turn of blocks (``Model.blocks``: Inkling's calls are blocks of it, gpt-oss's
    messages of it). ConstraintError:
    a strict tool's schema that does not compile exactly, a response format that is not JSON."""
    if response is not None and not response.json:
        raise ConstraintError("a grammar, a regex or choices cannot be combined with tools (a JSON schema can)")
    if calls.syntax.parser_class is InklingParser and not isinstance(blocks, Blocks):
        raise ConstraintError("Inkling's calls are blocks of a turn: the model's blocks are needed")
    if calls.syntax.parser_class is HarmonyParser and not isinstance(blocks, Harmony):
        raise ConstraintError("a harmony call is a message of a turn: the model's messages are needed")
    g = Grammar(v)
    syntax = calls.syntax
    fns = [f["function"] for f in calls.functions if calls.name is None or f["function"]["name"] == calls.name]
    if not fns:
        raise ConstraintError("no function to call")
    llama = syntax.parser_class.__name__ == "LlamaParser"
    end = {"QwenParser": "\n" + QwenParser.END, "Glm45Parser": Glm45Parser.VALUE_END, "GemmaParser": GemmaValue.Q,
           "MiniCPM5Parser": "" if g.special(MiniCPM5Parser.END) is not None else MiniCPM5Parser.END,
           }.get(syntax.parser_class.__name__)  # (a string value's closing text; "": a special token)
    tools = [Tool(g, fn, fn["name"] in calls.strict, calls.custom.get(fn["name"]), end=end) for fn in fns]
    if isinstance(blocks, Harmony) and syntax.parser_class is HarmonyParser:
        return _harmony(g, calls, [_harmony_call(t, blocks) for t in tools], response, blocks)
    bodies = []
    for t in tools:
        body = {"QwenParser": _qwen_call, "Glm45Parser": _glm_call, "GemmaParser": _gemma_call,
                "LlamaParser": _llama_call, "InklingParser": _inkling_call,
                "MiniCPM5Parser": _minicpm5_call, "HermesParser": _hermes_call}[syntax.parser_class.__name__](t)
        bodies.append(g.rule(body, "fn"))
    if syntax.parser_class is InklingParser:
        assert isinstance(blocks, Blocks)
        return _inkling(g, calls, bodies, response, blocks)
    names = " | ".join(bodies)
    P = syntax.parser_class
    if llama:
        call = g.rule(names, "call")
        opener = None
    else:
        head = {"QwenParser": QwenParser.NAME_HEAD, "Glm45Parser": "", "GemmaParser": GemmaParser.NAME_HEAD,
                "MiniCPM5Parser": MiniCPM5Parser.NAME_HEAD, "HermesParser": ""}[P.__name__]
        opener = g.special(P.OPEN)
        after = g.rule(f"{lit(head) if head else ''} ({names})".strip(), "after")  # (the call after its opener)
        call = g.rule(f"{g.token(P.OPEN)} {after}", "call")
    sep = LLAMA_SEP if llama else SEP
    calls_rule = g.rule(f"{call} ({sep}? {call})*" if calls.parallel else call, "calls")
    if llama and (tag := g.special(LLAMA_TAG)) is not None:  # (which Llama 3.1 begins 98% of its calls with: without
        calls_rule = f"<[{tag}]>? {calls_rule}"  # it, the sampler would take one of the unlikely tokens that are left)
    if response is not None and calls.choice == "auto":
        return g.constraint(f"{LEAD}? ({calls_rule} | {response_value(response)})")
    if calls.choice != "auto":
        return g.constraint(f"{LEAD}? {calls_rule}")
    if llama:
        text = g.rule(r"/[^ \t\r\n{](.|\n)*/", "text")
        return g.constraint(f"{LEAD}? ({calls_rule} | {text})?")
    if opener is not None:  # (free text: any token but the opener and the end of the turn)
        free = g.rule("<[^" + ",".join(str(i) for i in sorted({opener, *v.eos})) + "]>*", "free")
        rest = f"({call} {free})*" if calls.parallel else f"{call}?"
        return g.constraint(f"{free} {rest}")
    # (an opener that is text: free text up to it, lazily; the text after the last call cannot hold one)
    trig = g.rule(f"/{ANY}{_escape(P.OPEN)}/", "trig", attrs="[lazy]")
    seg = g.rule(f"{trig} {after}", "seg")
    g.rules["TAIL"] = f"/(.|\\n)+/ & ~/{ANY}{_escape(P.OPEN)}{ANY}/"
    rest = f"{seg}* TAIL?" if calls.parallel else f"({seg} | TAIL)?"
    return g.constraint(rest)


def response_value(response: Constraint) -> str:
    """A JSON response format's value, as a grammar's alternative."""
    schema = json.loads(response.source) if response.kind == "json_schema" or response.source else {"type": "object"}
    return "%json " + json.dumps(response.schema(schema), ensure_ascii=False)
