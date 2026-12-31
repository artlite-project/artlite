"""The call grammars (``models.server.call_grammar``) against the parsers that read the calls (``tools``), no NPU:
llama.cpp's test vectors (``test_tools``) as a toy tokenizer gives them, every valid call in the template's form taken
and every other refused; each template's form of a call through the model files' tokenizers (where they are here),
token by token under the mask; random walks under the grammar parsed back into calls their schemas take; the
``tool_choice`` modes, a response format beside the tools, ``tool_choice`` none's ban; strict tools' errors; custom
tools' inputs (a Lark grammar, a regex, text). MiniCPM5 also over byte tokens with its markers as control tokens, and
its values of markers, CDATA ends, newlines and blanks over the file's tokens, read back as the server reads them."""

import functools
import json
import os
import random
import re
from collections.abc import Callable

import numpy as np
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
    spark_gguf,
)
from models import model_class
from models import structured as S
from models.detokenizer import Marks, StreamDecoder
from models.gpt_oss.chat import GptOssChat
from models.inkling2.inkling import Inkling
from models.model import Harmony
from models.server import call_grammar as CG
from models.server.textflow import BlockSplitter, HarmonySplitter
from models.server.tools import (
    GEMMA4,
    GLM45,
    HARMONY,
    HERMES,
    INKLING,
    LLAMA3,
    MINICPM5,
    QWEN_XML,
    Calls,
    Syntax,
    customs,
    functions,
    visible_parts,
)

from .test_tools import (
    ANALYSIS,
    CODE,
    GEMMA,
    GLM,
    HARMONY_VECTORS,
    HERMES_VECTORS,
    INKLING_VECTORS,
    LLAMA,
    MINICPM,
    QWEN,
    TOOLS,
    check,
    cpm_call,
    cpm_raw,
    glm_call,
    harmony_call,
    harmony_parse,
    hermes_call,
    inkling_parse,
    parse,
    qwen_call,
)

TAGS = ["<tool_call>", "</tool_call>", "<|tool_call>", "<tool_call|>", '<|"|>']  # (user-defined: text, one token)
BLOCKS = Inkling.blocks
MESSAGES = Harmony()
SPECIALS = ["<|end|>", *BLOCKS.tokens]  # (control: the end of the turn, Inkling's blocks' markers)
H, TH, TX, CALL, E = BLOCKS.header, BLOCKS.thought, BLOCKS.text, BLOCKS.call, BLOCKS.end


class Toy:
    """Byte tokens, a few words, the syntaxes' tags (user-defined tokens, as the models' vocabularies have them: text,
    each one token; GLM-4.5's other tags: bytes), a control token; text encodes greedily, the longest piece first, the
    control token parsed (``encode``) or not (``encode_plain``)."""

    def __init__(self) -> None:
        words = [b"<function=", b"</parameter>", b"call:", b"get_time", b"city", b"Paris", b"\n<", b"name"]
        self.pieces = [bytes([i]) for i in range(256)] + words + [t.encode() for t in TAGS] + \
            [s.encode() for s in SPECIALS]
        self.special = list(range(len(self.pieces) - len(SPECIALS), len(self.pieces)))
        self.index = {p: i for i, p in enumerate(self.pieces) if i not in self.special}

    def vocabulary(self) -> tuple[list[bytes], list[int]]:
        return list(self.pieces), list(self.special)

    def encode_plain(self, text: str) -> list[int]:
        b, out, i = text.encode(), [], 0
        while i < len(b):
            n = next(n for n in range(min(16, len(b) - i), 0, -1) if b[i:i + n] in self.index)  # (tags: whole)
            out.append(self.index[b[i:i + n]])
            i += n
        return out

    def encode(self, text: str) -> list[int]:
        out, rest = [], text
        while rest:
            hits = [(rest.find(s), s) for s in SPECIALS if s in rest]
            if not hits:
                return out + self.encode_plain(rest)
            i, s = min(hits)
            out += self.encode_plain(rest[:i]) + [self.pieces.index(s.encode())]
            rest = rest[i + len(s):]
        return out


TOY = Toy()
V = S.Vocab(TOY, 0, [TOY.pieces.index(b"<|end|>")])


class MarkedToy(Toy):
    """``Toy`` with MiniCPM5's call markers as control tokens, as its file has them."""

    MARKS = ("<function", "</function>", "<param", "</param>")

    def __init__(self) -> None:
        super().__init__()
        self.marks = {m: len(self.pieces) + i for i, m in enumerate(self.MARKS)}
        self.pieces += [m.encode() for m in self.MARKS]
        self.special += self.marks.values()

    def encode(self, text: str) -> list[int]:
        parts = re.split("(" + "|".join(map(re.escape, self.MARKS)) + ")", text)
        return [t for p in parts for t in ([self.marks[p]] if p in self.marks else super().encode(p))]


MARKED = MarkedToy()
MV = S.Vocab(MARKED, 0, [MARKED.pieces.index(b"<|end|>")])


def grammar(syntax: Syntax, fns: list[dict], v: S.Vocab = V, **kw: object) -> str:
    blocks = {INKLING: BLOCKS, HARMONY: MESSAGES}.get(syntax)
    return S.compiled(CG.answer(Calls(syntax, fns, **kw), v, blocks=blocks), v).grammar


def ink_call(name: str, args: str) -> str:
    """An Inkling call block as its template writes it (``args``: the arguments' JSON)."""
    return f'{H}{name}{CALL}{{"name":{json.dumps(name)},"args":{args}}}{E}'


def takes(g: str, ids: list[int], v: S.Vocab = V) -> bool:
    """Whether a grammar takes the tokens whole and may end there (the matcher: any split of the bytes)."""
    m = S.GrammarMask(v, g)
    for t in ids:
        if m.phase == "off" or not m.matcher.consume_token(t):
            return False
    return m.matcher.is_accepting()


def valid(name: str, args: object) -> bool:
    """Whether a call is of one of ``TOOLS`` and its arguments are its schema's (the types these use)."""
    fn = next((f["function"] for f in TOOLS if f["function"]["name"] == name), None)
    if fn is None or not isinstance(args, dict):
        return False
    props = fn["parameters"].get("properties") or {}
    return set(args) <= set(props) and all(_is(v, props[k]) for k, v in args.items())


def _is(v: object, s: dict) -> bool:
    if "anyOf" in s:
        return any(_is(v, x) for x in s["anyOf"])
    kinds = s.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    checks = {"integer": lambda x: isinstance(x, int) and not isinstance(x, bool), "string": lambda x: isinstance(x, str),
              "boolean": lambda x: isinstance(x, bool), "null": lambda x: x is None, "array": lambda x: isinstance(x, list),
              "number": lambda x: isinstance(x, int | float) and not isinstance(x, bool),
              "object": lambda x: isinstance(x, dict)}
    return not kinds or any(checks[k](v) for k in kinds)


# the parsers' leniency the grammars do not have: the template's form only (Qwen's newlines, Llama's name first), JSON
# values (but Qwen's True / False), not Python's tuples
LENIENT = {"<tool_call><function=get_time><parameter=city>Rome</parameter></function>",
           '{"type": "function", "name": "get_time", "parameters": {"city": "Paris"}}', qwen_call("mixed", flag="True",
                                                                                                items="(1, 2)"),
           cpm_call("mixed", flag="True", items="(1, 2)"),
           '<function name="get_time">\n<param name="city">Rome</param>\n</function>',
           'see <function name="x" then ' + cpm_call("get_time", city="Oslo"),  # (an opener in free text)
           '<tool_call>{"name": "get_time", "arguments": {"city": "Rome"}}</tool_call>',
           '<tool_call>{"name": "f", "arguments": {"x": 1e999}}</tool_call>\n' + hermes_call("get_time", city="Oslo"),
           '<tool_call>\n{"name": "get_time", "arguments": "{\\"city\\": \\"Rome\\"}"}\n</tool_call>'}


@pytest.mark.parametrize("syntax,vectors,tok,v", [
    (QWEN_XML, QWEN, TOY, V), (GEMMA4, GEMMA, TOY, V), (LLAMA3, LLAMA, TOY, V), (GLM45, GLM, TOY, V),
    (MINICPM5, MINICPM, TOY, V), (MINICPM5, MINICPM, MARKED, MV), (HERMES, HERMES_VECTORS, TOY, V)],
    ids=["qwen", "gemma", "llama", "glm", "minicpm5", "minicpm5-marked", "hermes"])
def test_vectors(syntax: Syntax, vectors: list, tok: Toy, v: S.Vocab) -> None:
    """llama.cpp's vectors: the grammar (tool_choice auto) takes a text exactly when its calls are complete, of the
    functions, their arguments the schemas' (the parser reads more: invented names, mistyped values, cut calls)."""
    g = grammar(syntax, TOOLS, v)
    for text, _content, calls in vectors:
        good = bool(calls) and all(valid(n, a) for n, a in calls) and text not in LENIENT and \
            parse(syntax, text, len(text))[1] == calls and (syntax is not QWEN_XML or "</tool_call>" in text) and \
            (syntax is not GLM45 or text.endswith("</tool_call>")) and \
            (syntax is not MINICPM5 or "</function>" in text)
        if syntax is LLAMA3 and calls:  # (Llama's arguments as written: the parser types quoted values)
            try:
                written = json.loads(text)
                good = good and valid(written.get("name"), written.get("parameters"))
            except ValueError:
                good = False
        if not calls:  # (free text: any but a Llama call's, or an opener (a special token) that begins no call)
            good = (syntax is not LLAMA3 or not text.lstrip().startswith("{")) and \
                not any(o in text for o in ("<tool_call>", "<|tool_call>"))
            # (MiniCPM5's opener is "<function"; a control token begins no free text)
            good = good and (syntax is not MINICPM5 or "<function" not in text)
        assert takes(g, tok.encode(text), v) == good or (not calls and syntax is GLM45), (text, calls)


def test_inkling_vectors() -> None:
    """llama.cpp's Inkling vectors (``test_tools``) under the grammar (auto): a turn is taken whole when its blocks are
    complete and its calls are the functions' (their arguments the schemas', the name written before the marker the
    JSON's); a thought, a text block, a call cut off is not."""
    g = grammar(INKLING, TOOLS)
    want = [True, True, False, False, True, True, True, False, False, False, True, True, False, False, False]
    assert len(want) == len(INKLING_VECTORS)
    for (text, _thought, _content, _calls), good in zip(INKLING_VECTORS, want, strict=True):
        assert takes(g, TOY.encode(text)) == good, text


def test_inkling_modes() -> None:
    """Inkling's calls: auto, thought and text blocks then calls (parallel false: one); required, thought blocks alone
    before them; a named function's call alone; a JSON response format beside the tools: a call or the value in a
    text block; a response format alone in a turn (its thoughts free, ``structured.framed``) and tool_choice none
    (``no_calls``): no call."""
    call, other = ink_call("get_time", '{"city":"Paris"}'), ink_call("get_weather", '{"city":"Rome"}')
    thought, text = f"{H}{TH}Hmm, a city: {E}", f"{H}{TX}Sure.{E}"
    auto = grammar(INKLING, TOOLS)
    assert takes(auto, TOY.encode(thought + text + call + other)) and takes(auto, TOY.encode(thought + text))
    assert not takes(auto, TOY.encode("Sure. " + call)) and not takes(auto, TOY.encode(call + text))
    one = grammar(INKLING, TOOLS, parallel=False)
    assert takes(one, TOY.encode(thought + call)) and not takes(one, TOY.encode(call + other))
    required = grammar(INKLING, TOOLS, choice="required")
    assert takes(required, TOY.encode(thought + call)) and not takes(required, TOY.encode(text + call))
    assert not takes(required, TOY.encode(thought))
    named = grammar(INKLING, TOOLS, choice="required", name="get_weather", parallel=False)
    assert takes(named, TOY.encode(other)) and not takes(named, TOY.encode(call))
    rf = S.Constraint.json_schema({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
    both = S.compiled(CG.answer(Calls(INKLING, TOOLS), V, rf, blocks=BLOCKS), V).grammar
    assert takes(both, TOY.encode(thought + call)) and takes(both, TOY.encode(f'{thought}{H}{TX}{{"ok": true}}{E}'))
    assert not takes(both, TOY.encode(text)) and not takes(both, TOY.encode(text + call))
    framed = S.compiled(rf, V, blocks=BLOCKS)
    assert framed.turn and takes(framed.grammar, TOY.encode(f'{thought}{H}{TX}{{"ok": true}}{E}'))
    assert not takes(framed.grammar, TOY.encode(f"{thought}{text}")) and not takes(framed.grammar, TOY.encode(thought))
    none = S.compiled(CG.no_calls(BLOCKS, V), V).grammar
    assert takes(none, TOY.encode(thought + text)) and not takes(none, TOY.encode(thought + call))
    with pytest.raises(S.ConstraintError, match="blocks"):
        CG.answer(Calls(INKLING, TOOLS), V)


def test_inkling_digits() -> None:
    """A JSON answer's digit runs are bounded in its text block, not in the thought before it (its quotes and digits
    free)."""
    framed = S.compiled(S.Constraint.json_schema({"type": "object", "properties": {"n": {"type": "integer"}}}), V,
                        blocks=BLOCKS)
    m = S.GrammarMask(V, framed.grammar, digits=True, opens=framed.opens)
    for t in TOY.encode(f'{H}{TH}"7{"1" * 40}{E}{H}{TX}{{"n": '):
        assert m.valid_prefix([t]) == 1
        m.accept(t)
    for _ in range(S.DIGITS):
        m.accept(TOY.encode("1")[0])
    b = m.bits()
    assert not (b[TOY.encode("1")[0] >> 5] >> (TOY.encode("1")[0] & 31)) & 1  # (the run's bound)


class HarmonyToy(Toy):
    """``Toy`` with gpt-oss's markers and ends of a turn as control tokens."""

    MARKS = (*MESSAGES.tokens, "<|call|>", "<|return|>")

    def __init__(self) -> None:
        super().__init__()
        self.marks = {m: len(self.pieces) + i for i, m in enumerate(self.MARKS)}
        self.pieces += [m.encode() for m in self.MARKS]
        self.special += self.marks.values()

    def encode(self, text: str) -> list[int]:
        parts = re.split("(" + "|".join(map(re.escape, self.MARKS)) + ")", text)
        return [t for p in parts for t in ([self.marks[p]] if p in self.marks else self.encode_plain(p))]


HT = HarmonyToy()
HV = S.Vocab(HT, 0, [HT.marks["<|call|>"], HT.marks["<|return|>"]])


def harmony_grammar(**kw: object) -> str:
    calls = Calls(HARMONY, TOOLS, **kw)  # ty: ignore[invalid-argument-type]
    return S.compiled(CG.answer(calls, HV, blocks=MESSAGES), HV).grammar


def test_harmony_vectors() -> None:
    """gpt-oss's vectors (``test_tools``) under the grammar (auto): a turn is taken when it ends with a final message or
    a whole call of a function, its arguments the schemas'; a built-in tool's, a call without arguments or cut is
    not."""
    g = harmony_grammar()
    want = [True, True, True, True, True, False, False, False, False, True]
    assert len(want) == len(HARMONY_VECTORS)
    for (text, _thought, _content, _calls), good in zip(HARMONY_VECTORS, want, strict=True):
        assert takes(g, HT.encode(text), HV) == good, text


def test_harmony_modes() -> None:
    """gpt-oss's calls: auto, thoughts and notes then a call or the final message; required, a call after them; a named
    function's alone; a JSON response format beside the tools: a call or the value in the final message; a response
    format alone (``structured.framed``) and tool_choice none (``no_calls``): no call; the markers as tokens alone."""
    call = harmony_call("get_time", '{"city":"Paris"}')
    role = harmony_call("get_time", '{"city":"Paris"}', role=True)
    other = harmony_call("get_weather", '{"city":"Rome"}')
    final = "<|channel|>final<|message|>Sure."
    thought = ANALYSIS
    note = "<|channel|>commentary<|message|>Let me look.<|end|><|start|>assistant"
    auto = harmony_grammar()
    for text in (call, role, final, thought + call, thought + note + thought + role, thought + final,
                 "<|channel|>final <|constrain|>json<|message|>{}",
                 thought + HARMONY.opener("get_time") + '{"city":"a"}'):
        assert takes(auto, HT.encode(text), HV), text
    for text in (thought, "Sure.", thought + "Sure.", call + other, call + "<|end|>", final + "<|end|>",
                 harmony_call("nope", "{}"), harmony_call("get_time", '{"town":"a"}')):
        assert not takes(auto, HT.encode(text), HV), text
    required = harmony_grammar(choice="required")
    assert takes(required, HT.encode(thought + call), HV) and not takes(required, HT.encode(thought + final), HV)
    named = harmony_grammar(choice="required", name="get_weather", parallel=False)
    assert takes(named, HT.encode(thought + other), HV) and not takes(named, HT.encode(call), HV)
    rf = S.Constraint.json_schema({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
    value = '<|channel|>final<|message|>{"ok": true}'
    both = S.compiled(CG.answer(Calls(HARMONY, TOOLS), HV, rf, blocks=MESSAGES), HV).grammar
    assert takes(both, HT.encode(thought + call), HV) and takes(both, HT.encode(thought + value), HV)
    assert not takes(both, HT.encode(thought + final), HV)
    framed = S.compiled(rf, HV, blocks=MESSAGES)
    assert framed.turn and takes(framed.grammar, HT.encode(thought + note + value), HV)
    assert takes(framed.grammar, HT.encode(value), HV)
    for text in (thought, thought + final, thought + call, '{"ok": true}'):
        assert not takes(framed.grammar, HT.encode(text), HV), text
    none = S.compiled(CG.no_calls(MESSAGES, HV), HV).grammar
    assert takes(none, HT.encode(thought + note + final), HV) and not takes(none, HT.encode(thought + call), HV)
    with pytest.raises(S.ConstraintError, match="messages"):
        CG.answer(Calls(HARMONY, TOOLS), HV)
    digits = S.compiled(S.Constraint.json_schema({"type": "object", "properties": {"n": {"type": "integer"}}}), HV,
                        blocks=MESSAGES)
    m = S.GrammarMask(HV, digits.grammar, digits=True, opens=(*digits.opens,))
    for t in HT.encode('<|channel|>analysis<|message|>"7' + "1" * 40 + "<|end|><|start|>assistant") + \
            HT.encode('<|channel|>final<|message|>{"n": '):
        assert m.valid_prefix([t]) == 1
        m.accept(t)


TEMPLATES = {  # (each syntax's call as its template writes it; a function of every type)
    "qwen": [QWEN_XML, lambda: minicpmv_gguf(), qwen_call("special_function_with_opt", arg1="1", arg2="2"),
             qwen_call("edit", filename="a.c", oldString="x\n</para", newString="y")],
    "lfm3": [QWEN_XML, lambda: lfm3_gguf("QAD-Q4_0"), qwen_call("get_time", city="Paris")],
    "gemma": [GEMMA4, gemma_gguf, '<|tool_call>call:get_time{city:<|"|>Paris<|"|>}<tool_call|>',
              "<|tool_call>call:special_function_with_opt{arg1:1,arg2:2}<tool_call|>"],
    "spark": [GLM45, lambda: spark_gguf("1.7B"), glm_call("get_time", city="Paris"),
              glm_call("special_function_with_opt", "\n", arg1="1", arg2="2")],
    "llama": [LLAMA3, lambda: llama_gguf("Q4_K_M", "8B"), '{"name": "get_time", "parameters": {"city": "Paris"}}'],
    "minicpm5": [MINICPM5, minicpm5_gguf, cpm_call("get_time", city="Paris"),
                 cpm_call("special_function_with_opt", arg1="1", arg2="2") + "\n" + cpm_call("python", code=CODE),
                 cpm_call("edit", filename="a.c", oldString="x]]></para", newString="<param name=\"q\">\n"),
                 cpm_call("mixed", any='{"a": "x<y&z"}', items='["]]>", "<"]')],
    "inkling": [INKLING, inkling_gguf, ink_call("get_time", '{"city":"Paris"}'),
                ink_call("special_function_with_opt", '{"arg1":1,"arg2":2}')],
    "qwen3": [HERMES, qwen3_gguf, hermes_call("get_time", city="Paris"),
              hermes_call("python", code=CODE) + "\n" + hermes_call("special_function", arg1=1)],
    "gpt-oss": [HARMONY, gpt_oss_gguf, harmony_call("get_time", '{"city":"Paris"}'),
                harmony_call("special_function_with_opt", '{"arg1":1,"arg2":2}', role=True)],
}


def tokenizer_of(syntax: Syntax, path: str) -> object:
    if syntax is GEMMA4:
        from models.gemma4.tokenizer import GemmaTokenizer
        return GemmaTokenizer(GGUFFile(path))
    from models.tokenizer import BpeTokenizer
    g = GGUFFile(path)
    if syntax is HARMONY:
        return BpeTokenizer(g, preserved=GptOssChat.markers)
    return BpeTokenizer(g, preserved=model_class(g.meta["general.architecture"]).markers
                        if syntax is MINICPM5 else ())


@functools.cache  # (a model file's tokenizer and vocabulary: seconds to build, read-only)
def model_vocab(family: str) -> tuple[Syntax, object, S.Vocab]:
    syntax, path = TEMPLATES[family][0], TEMPLATES[family][1]()
    if not os.path.exists(path):
        pytest.skip(f"{path}: not here")
    tok = tokenizer_of(syntax, path)
    g = GGUFFile(path)
    ends = ("<|eot_id|>", "<|eom_id|>", "<turn|>", "<|im_end|>", *(("<|call|>",) if syntax is HARMONY else ()))
    eos = [int(g.meta["tokenizer.ggml.eos_token_id"])] + \
        [int(i) for i in np.flatnonzero(np.asarray(g.meta["tokenizer.ggml.token_type"]) == 3)
         if g.strings("tokenizer.ggml.tokens")[int(i)] in ends]
    model = GptOssChat if syntax is HARMONY else model_class(g.meta["general.architecture"])
    markers = Marks(tok, model.markers).ids  # (the model's: ``Model.marks``)
    return syntax, tok, S.vocab(tok, 0, sorted(set(eos)), markers=list(markers))


@pytest.mark.parametrize("family", TEMPLATES)
def test_templates(family: str) -> None:
    """Each template's form of a call through the model file's tokenizer, token by token under the mask (its canonical
    tokens: the model's own), after free text: taken whole, the end of the turn allowed after it; the parser reads it."""
    syntax, tok, v = model_vocab(family)
    g = grammar(syntax, TOOLS, v)
    for text in TEMPLATES[family][2:]:
        lead = "" if syntax is LLAMA3 else f"{H}{TH}Let me look.{E}" if syntax is INKLING else \
            ANALYSIS if syntax is HARMONY else "Let me look. "
        ids = tok.encode(lead + text)
        m = S.GrammarMask(v, g)
        for i, t in enumerate(ids):
            b = m.bits()
            assert b is None or (b[t >> 5] >> (t & 31)) & 1, (family, i, tok.decode_bytes(ids[:i + 1], special=True))
            m.accept(t)
        b = m.bits()
        assert m.active and any((b[e >> 5] >> (e & 31)) & 1 for e in v.eos), family
        if syntax is INKLING or syntax is HARMONY:
            split = inkling_parse if syntax is INKLING else harmony_parse
            calls = [(n, json.loads(a)) for n, a in split(lead + text, len(text))[2]]
        else:
            _, calls = parse(syntax, lead + text, len(text))
        assert calls and all(valid(n, a) for n, a in calls)


@pytest.mark.parametrize("choice", ["auto", "required"])
def test_llama_tag(choice: str) -> None:
    """Llama 3.1 begins its calls with a control token, before the first one alone: the grammar takes it, not before
    free text."""
    syntax, tok, v = model_vocab("llama")
    g = grammar(syntax, TOOLS, v, choice=choice)
    call = '{"name": "get_time", "parameters": {"city": "Oslo"}}'
    for text, good in ((f"<|python_tag|>{call}", True), (call, True), (f"<|python_tag|>{call}; {call}", True),
                       (f"{call}; <|python_tag|>{call}", False), ("<|python_tag|>Hello", False)):
        assert takes(g, tok.encode(text), v) == good, text


@pytest.mark.parametrize("family", ["qwen", "lfm3", "gemma", "spark", "minicpm5", "qwen3"])
def test_spelled_opener(family: str) -> None:
    """A call's opener is the model's marker token (``Model.marks``): free text that spells it (other tokens: the model
    quotes it) stays free text, any text may follow and the turn may end; the marker's token opens a call."""
    syntax, tok, v = model_vocab(family)
    m = S.GrammarMask(v, grammar(syntax, TOOLS, v))
    opener = syntax.parser_class.OPEN
    ids = tok.encode_plain(f"Write {opener[:2]}") + tok.encode_plain(f"{opener[2:]} then a call; ") + \
        tok.encode("plain words")
    assert len(tok.encode(opener)) == 1 and tok.encode(opener)[0] not in ids
    for i, t in enumerate(ids):
        b = m.bits()
        assert b is None or (b[t >> 5] >> (t & 31)) & 1, (family, i, tok.decode_bytes(ids[:i + 1], special=True))
        m.accept(t)
    b = m.bits()
    assert any((b[e >> 5] >> (e & 31)) & 1 for e in v.eos), family
    m.accept(tok.encode(opener)[0])
    b = m.bits()
    assert not any((b[e >> 5] >> (e & 31)) & 1 for e in v.eos), family  # (a call follows)


TYPED = functions([{"type": "function", "function": {"name": "set", "parameters": {
    "type": "object", "properties": {
        "mode": {"type": "string", "enum": ["fast", "slow"]}, "n": {"type": "integer", "minimum": 0, "maximum": 99},
        "on": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]},
                                            "maxItems": 3},
        "box": {"type": "object", "properties": {"w": {"type": "integer", "maximum": 9}, "deep": {"type": "boolean"}},
                "required": ["w"]},
        "code": {"type": "string", "maxLength": 4}},
    "required": ["mode", "box"]}}},
    {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}])


@pytest.mark.parametrize("syntax,call", [(QWEN_XML, qwen_call), (GLM45, glm_call), (MINICPM5, cpm_call)],
                         ids=["qwen", "glm", "minicpm5"])
@pytest.mark.parametrize("n", [3, CG.MAX_PERMUTE + 1])
def test_parameter_order(syntax: Syntax, call: Callable[..., str], n: int) -> None:
    """A tagged call's parameters come in any order, the optional ones anywhere, no required one missing (more required
    ones than ``MAX_PERMUTE``: those in the schema's order)."""
    names = [f"r{i}" for i in range(n)]
    g = grammar(syntax, functions([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {k: {"type": "integer"} for k in ["a", *names, "z"]}, "required": names}}}]))
    back = names[::-1]
    for keys, good in [(["a", *names, "z"], True), (["z", *names, "a"], True), ([names[0], "z", "a", *names[1:]], True),
                       (names, True), (back, n <= CG.MAX_PERMUTE), (["z", back[0], "a", *back[1:]], n <= CG.MAX_PERMUTE),
                       (names[1:], False), (["a", "z"], False), ([*names, "q"], False)]:
        assert takes(g, TOY.encode(call("f", **dict.fromkeys(keys, "1")))) == good, keys


def _valid_typed(name: str, args: dict) -> bool:
    if name == "ping":
        return args == {}
    box = args.get("box")
    return (name == "set" and args.get("mode") in ("fast", "slow") and isinstance(box, dict) and
            set(args) <= {"mode", "n", "on", "tags", "box", "code"} and 0 <= args.get("n", 0) <= 99 and
            isinstance(args.get("on", False), bool) and set(args.get("tags", [])) <= {"a", "b"} and
            len(args.get("tags", [])) <= 3 and isinstance(box.get("w"), int) and box["w"] <= 9 and
            set(box) <= {"w", "deep"} and len(str(args.get("code", ""))) <= 4)


@pytest.mark.parametrize("family", TEMPLATES)
def test_random_walks(family: str) -> None:
    """Random walks under a call grammar (required: from the forced opener; tokens drawn among the allowed ones,
    short ones first) until only the end of the turn is allowed: the parser reads a call that its schema takes,
    whatever path the grammar allowed."""
    syntax, tok, v = model_vocab(family)
    g = grammar(syntax, TYPED, v, choice="required", parallel=False)
    rng = random.Random(0)
    lens = np.array([len(p) for p in v.pieces])
    for walk in range(24):
        m = S.GrammarMask(v, g)
        # (gpt-oss: from a header of either form, past the thoughts, whose text is free)
        head = "" if syntax is not HARMONY else HARMONY.open if walk % 2 else " to=functions."
        ids = tok.encode(head)
        for t in ids:
            m.accept(t)
        for _ in range(4000):  # (an optional parameter may repeat)
            b = m.bits()
            a = np.flatnonzero(np.unpackbits(b.view(np.uint8), bitorder="little")[:v.n])
            a = a[~np.isin(a, [*v.eos, *([v.special_id(TH)] if syntax is INKLING else [])])]  # (no thought: free)
            if not len(a):
                break
            short = a[lens[a] <= rng.choice([1, 2, 4, 64])]
            t = int(rng.choice(short if len(short) else a))
            ids.append(t)
            m.accept(t)
            assert m.active, (family, walk)
        text = tok.decode_bytes(ids, special=True).decode("utf-8", errors="replace")
        if syntax is MINICPM5:  # (as the server reads it: a marker that other tokens spell marked)
            dec = StreamDecoder(tok, marks=Marks(tok, model_class("minicpm5_moe").markers))
            text = "".join(dec.feed(t) for t in ids)
        p = syntax.parser(TYPED, parallel=False)
        split = BlockSplitter(BLOCKS) if syntax is INKLING else HarmonySplitter(MESSAGES) if syntax is HARMONY else None
        content = [("content", text)] if split is None else split.feed(text) + split.flush()
        parts = p.parts(content) + p.flush()
        got = [c for k, c in parts if k == "tool_call"]
        name = got[0].name if got else None
        args = json.loads("".join(c.arguments for c in got)) if got else None
        assert name is not None and _valid_typed(name, args), (family, walk, text)


@pytest.mark.parametrize("syntax", [QWEN_XML, GEMMA4, GLM45, LLAMA3, MINICPM5, HERMES],
                         ids=["qwen", "gemma", "glm", "llama", "minicpm5", "hermes"])
def test_modes(syntax: Syntax) -> None:
    """auto: free text, calls; parallel false: one call, then the end; required: a call (leading blanks: a forced
    opener's gap), no text; a named function: its call alone; a JSON response format beside the tools: a call or the
    value, no text."""
    call = {QWEN_XML: qwen_call("get_time", city="Paris"),
            GEMMA4: '<|tool_call>call:get_time{city:<|"|>Paris<|"|>}<tool_call|>',
            GLM45: glm_call("get_time", city="Paris"),
            LLAMA3: '{"name": "get_time", "parameters": {"city": "Paris"}}',
            MINICPM5: cpm_call("get_time", city="Paris"), HERMES: hermes_call("get_time", city="Paris")}[syntax]
    other = call.replace("get_time", "get_weather")
    sep = "; " if syntax is LLAMA3 else "\n"
    text = "" if syntax is LLAMA3 else "Sure. "
    auto = grammar(syntax, TOOLS)
    assert takes(auto, TOY.encode(text + call + sep + other))
    one = grammar(syntax, TOOLS, parallel=False)
    assert takes(one, TOY.encode(text + call)) and not takes(one, TOY.encode(text + call + sep + other))
    required = grammar(syntax, TOOLS, choice="required")
    assert takes(required, TOY.encode("\n\n" + call)) and not takes(required, TOY.encode("Sure. " + call))
    named = grammar(syntax, TOOLS, choice="required", name="get_weather", parallel=False)
    assert takes(named, TOY.encode(other)) and not takes(named, TOY.encode(call))
    rf = S.Constraint.json_schema({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
    both = S.compiled(CG.answer(Calls(syntax, TOOLS), V, rf), V).grammar
    assert takes(both, TOY.encode(call)) and takes(both, TOY.encode('{"ok": true}'))
    assert not takes(both, TOY.encode("Sure. " + call)) and not takes(both, TOY.encode("Plain text."))
    with pytest.raises(S.ConstraintError, match="combined with tools"):
        CG.answer(Calls(syntax, TOOLS), V, S.Constraint("regex", "a+"))


def test_ban() -> None:
    """tool_choice none: the call's opener (one token) is never sampled; everything else is."""
    opener = TOY.encode("<tool_call>")[0]
    m = S.Ban(V, [opener])
    a = np.unpackbits(m.bits().view(np.uint8), bitorder="little")[:V.n]
    assert not a[opener] and a.sum() == V.n - 1


def test_strict() -> None:
    """A strict tool's schema compiles exactly: a keyword its call syntax cannot hold is an error that names the tool;
    a JSON part's unimplemented keyword too; the same tool not strict compiles (the keyword not held)."""
    fns = functions([{"type": "function", "function": {"name": "mail", "parameters": {
        "type": "object", "properties": {"to": {"type": "string", "format": "email"},
                                         "ids": {"type": "array", "uniqueItems": True}}}}}])
    for syntax in (QWEN_XML, GEMMA4, GLM45, MINICPM5):
        with pytest.raises(S.ConstraintError, match="'mail'"):
            CG.answer(Calls(syntax, fns, strict=frozenset({"mail"})), V)
        assert grammar(syntax, fns)
    for syntax in (LLAMA3, HERMES):
        with pytest.raises(S.ConstraintError, match="uniqueItems"):
            CG.answer(Calls(syntax, fns, strict=frozenset({"mail"})), V)


ALL = [(QWEN_XML, TOY, V), (GEMMA4, TOY, V), (GLM45, TOY, V), (LLAMA3, TOY, V), (INKLING, TOY, V), (MINICPM5, TOY, V),
       (MINICPM5, MARKED, MV), (HERMES, TOY, V)]
NAMES = ["qwen", "gemma", "glm", "llama", "inkling", "minicpm5", "minicpm5-marked", "hermes"]


def tool_call(syntax: Syntax, name: str, args: dict[str, object]) -> str:
    """A call of ``args`` (texts, numbers, lists and objects of them) as the template writes it."""
    if syntax is LLAMA3:
        return json.dumps({"name": name, "parameters": args})
    if syntax is HERMES:
        return hermes_call(name, **args)
    if syntax is INKLING:
        return ink_call(name, json.dumps(dict(sorted(args.items()))))
    if syntax is GEMMA4:
        def value(x: object) -> str:
            if isinstance(x, dict):
                return "{" + ",".join(f"{k}:{value(v)}" for k, v in sorted(x.items())) + "}"
            if isinstance(x, list):
                return "[" + ",".join(map(value, x)) + "]"
            return f'<|"|>{x}<|"|>' if isinstance(x, str) else json.dumps(x)
        return f"<|tool_call>call:{name}{value(args)}<tool_call|>"
    texts = {k: x if isinstance(x, str) else json.dumps(x) for k, x in args.items()}
    return {QWEN_XML: qwen_call, GLM45: glm_call, MINICPM5: cpm_call}[syntax](name, **texts)


@pytest.mark.parametrize("syntax,tok,v", ALL, ids=NAMES)
def test_loosened(syntax: Syntax, tok: Toy, v: S.Vocab, caplog: pytest.LogCaptureFixture) -> None:
    """A tool whose schema llguidance cannot hold is still called: without the keyword (a look-ahead at the top or in a
    list, the ends of 64 bits), the parameter then any value (a reference to nothing, a type that is none), the rest of
    the schema held; what is not enforced is logged. A strict one fails."""
    p = {"user": {"type": "string", "pattern": "^(?!con$)[a-z]+$"},
         "tags": {"type": "array", "items": {"type": "string", "pattern": r"\bx\b"}},
         "n": {"type": "integer", "minimum": -2**63, "maximum": 2**63 - 1}, "to": {"$ref": "#/$defs/none"},
         "any": {"type": "file"}, "mode": {"enum": ["r", "w"]}}
    fns = functions([{"type": "function", "function": {"name": "t", "parameters": {
        "type": "object", "properties": p, "required": ["user", "gone"], "additionalProperties": False}}}])
    CG._warned.clear()
    S._warned.clear()
    with caplog.at_level("INFO", logger="artlite"):
        g = grammar(syntax, fns, v)
    assert all(w in caplog.text for w in ("look-ahead", "bx", "minimum", "gone", "the schema of to", 'type "file"'))
    for args, good in (({"user": "Con"}, True), ({"user": "a", "tags": ["y"], "n": 7, "mode": "r"}, True),
                       ({"user": "a", "n": "x"}, False), ({"user": "a", "mode": "q"}, False), ({"mode": "r"}, False),
                       ({"user": "a", "to": 1, "any": 2}, True)):
        text = tool_call(syntax, "t", {k: args[k] for k in p if k in args})
        assert takes(g, tok.encode(text), v) == good, text
    with pytest.raises(S.ConstraintError, match="'t'"):
        grammar(syntax, fns, v, strict=frozenset({"t"}))


@pytest.mark.parametrize("syntax,tok,v", ALL, ids=NAMES)
def test_references(syntax: Syntax, tok: Toy, v: S.Vocab) -> None:
    """References into the parameters themselves (the MCP SDK for TypeScript's, of a zod 3 schema that two parameters
    share) and to the parameters (``#``), wherever the call's grammar has the parameter's schema."""
    p = {"src": {"type": "string", "enum": ["a", "b"]}, "dst": {"$ref": "#/properties/src"},
         "from": {"type": "object", "properties": {"line": {"type": "integer"}}, "required": ["line"]},
         "to": {"$ref": "#/properties/from"}, "next": {"$ref": "#"}}
    fns = functions([{"type": "function", "function": {"name": "t", "parameters": {
        "$id": "https://example.com/t", "type": "object", "properties": p}}}])
    for strict in (frozenset(), frozenset({"t"})):
        g = grammar(syntax, fns, v, strict=strict)
        for args, good in (({"src": "a", "dst": "b", "from": {"line": 1}, "to": {"line": 2}}, True),
                           ({"dst": "c"}, False), ({"to": {"line": "x"}}, False), ({"to": {}}, False),
                           ({"next": {"src": "a", "to": {"line": 3}}}, True), ({"next": {"src": "c"}}, False)):
            text = tool_call(syntax, "t", args)
            assert takes(g, tok.encode(text), v) == good, (strict, text)


NODE = {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}
TREE = {"$id": "T0", "type": "object", "properties": {"value": {"type": "integer"},
                                                      "next": {"$ref": "T0"}}, "required": ["value"]}
NAMED = {  # (parameters whose ``node`` is an object with an integer ``value``, by the way they refer to it)
    "anchor": {"properties": {"node": {"$ref": "#n"}}, "$defs": {"N": {"$anchor": "n", **NODE}}},
    "typebox": {"properties": {"node": TREE, "again": {"$ref": "#/properties/node"}}},  # (its recursive types' ``$id``)
    "own": {"properties": {"node": {"$ref": "#/$defs/N", "$defs": {"N": NODE}}}},  # (pydantic's, a field at a time)
    "generic": {"properties": {"node": {"$ref": "#/$defs/Node[main.Item]"}}, "$defs": {"Node[main.Item]": NODE}},
    "relative": {"$id": "https://a.b/s.json", "properties": {"node": {"$ref": "s.json#/$defs/N"}}, "$defs": {"N": NODE}},
}


@pytest.mark.parametrize("name", NAMED)
def test_named_references(name: str) -> None:
    """References by an ``$anchor`` and by an ``$id``, into a parameter's own ``$defs``, by a name that no URI has."""
    fns = functions([{"type": "function", "function": {"name": "t", "parameters": {"type": "object", **NAMED[name]}}}])
    for syntax in (HERMES, QWEN_XML)[:1 if name in ("anchor", "relative") else 2]:  # (Qwen's take these as any value)
        g = grammar(syntax, fns)
        for args, good in (({"node": {"value": 1}}, True), ({"node": {"value": "x"}}, False), ({"node": {}}, False)):
            assert takes(g, TOY.encode(tool_call(syntax, "t", args))) == good, (syntax.name, args)


def test_reference_count() -> None:
    """The grammar of parameters that share one definition grows with their number, not with its square."""
    def size(n: int) -> int:
        node = {"type": "object", "properties": {f"f{i}": {"type": "string"} for i in range(20)}}
        p = {"a": node, **{f"p{i}": {"$ref": "#/properties/a"} for i in range(n)}}
        return len(grammar(QWEN_XML, functions([{"type": "function", "function": {
            "name": "t", "parameters": {"type": "object", "properties": p}}}])))
    assert size(40) < 2.5 * size(20)


def test_uncompiled_parameter(caplog: pytest.LogCaptureFixture) -> None:
    """A parameter whose schema does not compile takes any JSON, with a log line; the other ones hold."""
    p = {"bad": {"type": "integer", "minimum": 5, "maximum": 3}, "n": {"type": "integer"}}
    fns = functions([{"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": p}}}])
    with caplog.at_level("INFO", logger="artlite"):
        g = grammar(QWEN_XML, fns)
    assert takes(g, TOY.encode(qwen_call("t", bad="4", n="1"))) and not takes(g, TOY.encode(qwen_call("t", n="x")))
    assert "not enforced: the schema of a parameter" in caplog.text


@pytest.mark.parametrize("syntax", [LLAMA3, HERMES, INKLING], ids=lambda s: s.name)
def test_uncompiled_call(syntax: Syntax) -> None:
    """A call that is one JSON value (its name in it) keeps the name where its arguments' schema does not compile (a
    schema with an ``$id`` whose own ``$defs`` it points into, beside one of the root's); a definition that is ``true``."""
    own = {"$id": "https://a.b/n", "properties": {"x": {"$ref": "#/$defs/N"}}, "$defs": {"N": {"type": "integer"}}}
    bundled = {"properties": {"m": {"$ref": "#/$defs/Mode"}, "n": {"$ref": "https://a.b/n"}},
               "$defs": {"Mode": {"enum": ["a"]}, "own": own}}
    anything = {"properties": {"p": {"$ref": "#/$defs/P"}, "n": {"type": "integer"}}, "$defs": {"P": True}}
    for p, args in ((bundled, {"m": "a"}), (anything, {"p": [1], "n": 2})):
        g = grammar(syntax, functions([{"type": "function", "function": {
            "name": "t", "parameters": {"type": "object", **p}}}]), choice="required")
        assert takes(g, TOY.encode(tool_call(syntax, "t", args)))
        for text in (tool_call(syntax, "rm_rf", args), "17", '"t"', "null"):
            assert not takes(g, TOY.encode(text)), text
    assert not takes(g, TOY.encode(tool_call(syntax, "t", {"n": "x"})))


@pytest.mark.parametrize("rule,good,bad", [({"pattern": "(^|/)foo"}, "a/foo", None), ({"enum": [1, "b"]}, "b", "c"),
                                            ({"pattern": "^a+$"}, "aa", "ab")])
def test_string_rules(rule: dict, good: str, bad: str | None) -> None:
    """A text parameter's ``pattern`` that a lexeme cannot hold (an anchor inside) goes unheld where the tool is not
    strict, as a listed value that is no text; the others hold."""
    fns = functions([{"type": "function", "function": {"name": "t", "parameters": {
        "type": "object", "properties": {"s": {"type": "string", **rule}}}}}])
    for syntax in (QWEN_XML, GLM45, MINICPM5, GEMMA4):
        g = grammar(syntax, fns)
        assert takes(g, TOY.encode(tool_call(syntax, "t", {"s": good}))), syntax.name
        assert bad is None or not takes(g, TOY.encode(tool_call(syntax, "t", {"s": bad}))), syntax.name


AGENT_TOOLS: list[Callable[[], list[dict]]] = []  # (the agents' tool sets: the compile cost, research scripts)


def test_agreement() -> None:
    """Where grammar and parser must agree: a parameter of strings and other types (or of any type) takes raw text, a
    string stays a string; a local reference types its value as the grammar holds it; Qwen's None for a null; a Gemma
    string that holds the call's end marker."""
    fns = functions([{"type": "function", "function": {"name": "m", "parameters": {
        "type": "object", "properties": {"u": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "a": {},
                                         "n": {"type": ["integer", "null"]}, "id": {"$ref": "#/$defs/S"}},
        "$defs": {"S": {"type": "string"}}}}}])
    g = grammar(QWEN_XML, fns)
    for args, want in (({"u": "x"}, {"u": "x"}), ({"u": "null"}, {"u": None}), ({"a": "hi"}, {"a": "hi"}),
                       ({"n": "None"}, {"n": None}), ({"id": "123"}, {"id": "123"})):
        text = qwen_call("m", **args)
        assert takes(g, TOY.encode(text)), text
        p = QWEN_XML.parser(fns)
        parts = p.parts([("content", text)]) + p.flush()
        assert json.loads("".join(c.arguments for k, c in parts if k == "tool_call")) == want, text
    # a Qwen value ends at its first closing tag, as the parser reads it (the newline before it optional)
    tight = "<tool_call>\n<function=m>\n<parameter=u>\nx</parameter>\n</function>\n</tool_call>"
    assert takes(g, TOY.encode(tight)) and not takes(g, TOY.encode(tight.replace("x<", "x</parameter>\n<")))
    p = QWEN_XML.parser(fns)
    parts = p.parts([("content", tight)]) + p.flush()
    assert json.loads("".join(c.arguments for k, c in parts if k == "tool_call")) == {"u": "x"}
    gemma = '<|tool_call>call:m{id:<|"|>a<tool_call|>b<|"|>}<tool_call|>'
    assert takes(grammar(GEMMA4, fns), TOY.encode(gemma))
    p = GEMMA4.parser(fns)
    parts = p.parts([("content", gemma)]) + p.flush()
    assert [(c.name, json.loads(c.arguments)) for k, c in parts if k == "tool_call"] == [("m", {"id": "a<tool_call|>b"})]


CALC = 'start: expr\nexpr: NUM (OP NUM)*\nNUM: /[0-9]+/\nOP: "+" | "-"\n'
CUSTOM = [{"type": "custom", "custom": {"name": "calc", "description": "Arithmetic", "format": {
              "type": "grammar", "grammar": {"syntax": "lark", "definition": CALC}}}},
          {"type": "custom", "custom": {"name": "code", "format": {
              "type": "grammar", "grammar": {"syntax": "regex", "definition": "[a-z]{2,4}-[0-9]+"}}}},
          {"type": "custom", "custom": {"name": "note"}},
          {"type": "custom", "custom": {"name": "day", "format": {
              "type": "grammar", "grammar": {"syntax": "regex", "definition": "^[0-9]{4}-[0-9]{2}$"}}}},
          {"type": "custom", "custom": {"name": "run", "format": {"type": "grammar", "grammar": {
              "syntax": "lark", "definition": "start: SOURCE\nSOURCE: /[\\s\\S]+/\n"}}}}]


@pytest.mark.parametrize("syntax,tok,v", [(QWEN_XML, TOY, V), (GEMMA4, TOY, V), (GLM45, TOY, V), (MINICPM5, TOY, V),
                                          (MINICPM5, MARKED, MV)],
                         ids=["qwen", "gemma", "glm", "minicpm5", "minicpm5-marked"])
def test_patterns(syntax: Syntax, tok: Toy, v: S.Vocab) -> None:
    """A string's ``pattern``: the texts that contain a match, each alternative with its own anchors, and no call whose
    value lacks its closing text."""
    for pattern, good, bad in [("^foo$|^bar$", ["foo", "bar"], ["xfoo", "foox", "", "foo|bar"]),
                               ("^a|b$", ["a", "ac", "cb"], ["ca", "bc", ""]), ("b$", ["b", "ab"], ["ba"]),
                               ("a|b", ["xay", "b"], ["c"]), ("^[|]$", ["|"], ["", "||"]),
                               (r"^(a|b\|)$", ["a", "b|"], ["b", "a|"]), (r"a\$", ["a$", "xa$y"], ["a"])]:
        fns = functions([{"type": "function", "function": {"name": "t", "parameters": {
            "type": "object", "properties": {"input": {"type": "string", "pattern": pattern}}}}}])
        g = grammar(syntax, fns, v)
        for text in good + bad:
            assert takes(g, tok.encode(custom_call(syntax, "t", text)), v) == (text in good), (pattern, text)
        if syntax is MINICPM5:  # (a section begun, its end missing)
            assert not takes(g, tok.encode(cpm_raw("t", input="<![CDATA[" + good[0])), v), pattern


def custom_call(syntax: Syntax, name: str, text: str) -> str:
    """A custom tool's call (a function of one string parameter ``input``) as the template writes it."""
    if syntax is QWEN_XML:
        return qwen_call(name, input=text)
    if syntax is GLM45:
        return glm_call(name, input=text)
    if syntax is GEMMA4:
        return f'<|tool_call>call:{name}{{input:<|"|>{text}<|"|>}}<tool_call|>'
    if syntax is INKLING:
        return ink_call(name, json.dumps({"input": text}))
    if syntax is MINICPM5:
        return cpm_call(name, input=text)
    return json.dumps({"name": name, "parameters": {"input": text}})


@pytest.mark.parametrize("syntax,tok,v", [(QWEN_XML, TOY, V), (GEMMA4, TOY, V), (GLM45, TOY, V), (LLAMA3, TOY, V),
                                          (INKLING, TOY, V), (MINICPM5, TOY, V), (MINICPM5, MARKED, MV)],
                         ids=["qwen", "gemma", "glm", "llama", "inkling", "minicpm5", "minicpm5-marked"])
def test_custom(syntax: Syntax, tok: Toy, v: S.Vocab) -> None:
    """Custom tools: a Lark grammar's input, a regex's (anchored or not), any text, each taken exactly and read back by
    the parser as written; a grammar whose regex runs over the call's closing text (a catch-all), or any Lark grammar in Llama 3's
    and Inkling's JSON calls, leaves the input free; a grammar that does not compile: an error that names the tool."""
    fns = functions(CUSTOM)
    g = grammar(syntax, fns, v, custom=customs(CUSTOM))
    free = syntax in (LLAMA3, INKLING)  # (a JSON string holds no Lark grammar)
    cases = [("calc", "12+3-4", True), ("calc", "12+", free), ("calc", "1 + 2", free),
             ("code", "ab-12", True), ("code", "a-1", False), ("note", "any\ntext, <b>", True),
             ("day", "2027-03", True), ("day", "2027-3", False),
             ("run", "print(1)\nprint(2)", True)]
    for name, text, good in cases:
        call = custom_call(syntax, name, text)
        assert takes(g, tok.encode(call), v) == good, (name, text)
        if good and syntax is INKLING:
            calls = [(n, json.loads(a)) for n, a in inkling_parse(call, len(call))[2]]
            assert calls == [(name, {"input": text})], (name, text, calls)
        elif good:
            _, calls = parse(syntax, call, len(call))
            assert calls == [(name, {"input": text})], (name, text, calls)
    bad = [{"type": "custom", "custom": {"name": "calc", "format": {"type": "grammar", "grammar": {
        "syntax": "lark", "definition": "start: nope\n"}}}}]
    with pytest.raises(S.ConstraintError, match="custom tool 'calc'"):
        CG.answer(Calls(syntax, functions(bad), custom=customs(bad)), v, blocks=BLOCKS if syntax is INKLING else None)


CPM = functions([{"type": "function", "function": {"name": "set", "parameters": {"type": "object", "properties": {
    "s": {"type": "string"}, "l": {"type": "string", "maxLength": 3}, "lo": {"type": "string", "minLength": 2},
    "e": {"type": "string", "enum": ["", "a<b"]}, "p": {"type": "string", "pattern": "^a*$"}, "n": {"type": "integer"},
    "o": {"type": "object"}}}}}])

CPM_VALUES = [  # (a parameter, its value, whether the schema takes it)
    ("s", "x", True), ("s", "", True), ("s", "a<b", True), ("s", "a</param>b", True), ("s", "x]]>y<", True),
    ("s", '<param name="q">v</param></function><function', True), ("s", "  two \n\n ", True), ("s", CODE, True),
    ("l", "", True), ("l", "abc", True), ("l", "a<b", True), ("l", "abcd", False),
    ("lo", "ab", True), ("lo", "a&", True), ("lo", "a", False), ("lo", "", False),
    ("e", "", True), ("e", "a<b", True), ("e", "b", False), ("p", "", True), ("p", "aaa", True), ("p", "b", False),
    ("n", "3", True), ("n", "x", False), ("o", '{"a": "x<y"}', True), ("o", '{"a": 1}', True)]


@pytest.mark.parametrize("tok,v", [(TOY, V), (MARKED, MV)], ids=["text", "marked"])
def test_minicpm5_values(tok: Toy, v: S.Vocab) -> None:
    """MiniCPM5 values as the template writes them, under each schema's keywords, markers as text or control tokens:
    a CDATA section ends at its first ``]]></param>``, a raw value does not begin as one."""
    g = grammar(MINICPM5, CPM, v)
    for key, value, good in CPM_VALUES:
        assert takes(g, tok.encode(cpm_call("set", **{key: value})), v) == good, (key, value)
    for text, good in [(cpm_raw("set", s="<![CDATA[a</param>"), False),
                       (cpm_raw("set", s="<![CDATA[a]]></param>b]]>"), False),
                       (cpm_raw("set", s="a</param>b"), False), (cpm_raw("set", s=" <![CDATA[x"), True),
                       (cpm_raw("set", s="<![CDATAx"), True), (cpm_raw("set", s="<![CDATA[]]>"), True),
                       (cpm_raw("set", o='<![CDATA[{"a": 1}'), False), (cpm_raw("set", n="<![CDATA[1]]>"), True),
                       ('<function name="set"></function>', True), ('<function name="set">', False),
                       ('<function name="other"></function>', False),
                       (cpm_call("set", n="1", s="x"), True)]:  # (any order)
        assert takes(g, tok.encode(text), v) == good, text
    fns = functions([{"type": "function", "function": {"name": "any", "parameters": {}}}])  # (parameters of any name)
    g = grammar(MINICPM5, fns, v)
    for n, good in [(1, True), (256, True), (257, False)]:
        call = cpm_raw("any", **{"k" * n: "<b"})
        assert takes(g, tok.encode(call), v) == good, n
        if good:
            check(MINICPM5, call, "", [("any", {"k" * n: "<b"})])


PIECES = ["</param>", "<param", "<function", "</function>", ' name="', '">', "]]>", "<![CDATA[", "]]", "]", ">", "<",
          "&", "\n", " ", "  ", "a", "Zurich", "\u6771", "\\", '"', "</", "<think>", "</think>"]


def read(tok: object, ids: list[int], fns: list[dict]) -> tuple[str, list[tuple[str, object]]]:
    """A generation's tokens as the server reads them (``StreamDecoder`` with the model's marks, the parser token by
    token, what is sent without the marks)."""
    dec = StreamDecoder(tok, marks=Marks(tok, model_class("minicpm5_moe").markers))
    p = MINICPM5.parser(fns)
    parts = [x for t in ids for x in p.parts([("content", dec.feed(t))])] + p.flush()
    calls: list[list[str]] = []
    for kind, c in visible_parts(parts):
        if kind == "tool_call":
            if c.index == len(calls):
                calls.append([c.name, ""])
            calls[c.index][1] += c.arguments
    assert p.calls == len(calls)
    return "".join(x for k, x in parts if k == "content"), [(n, json.loads(a)) for n, a in calls]


def test_minicpm5_round_trip() -> None:
    """Over the file's tokens: random values of the markers, CDATA's ends, newlines and blanks, rendered by the chat
    template (which is ``cpm_call``'s form) and tokenized, are taken token by token and read back as they were; one
    that holds ``]]></param>`` ends its section there for parser and grammar, so it is refused."""
    syntax, tok, v = model_vocab("minicpm5")
    m = model_class("minicpm5_moe")(minicpm5_gguf())
    fns = functions([{"type": "function", "function": {"name": "set", "parameters": {
        "type": "object", "properties": {"s": {"type": "string"}, "t": {"type": "string"}}}}}])
    g = grammar(syntax, fns, v)
    rng = random.Random(0)
    refused = 0
    for walk in range(300):
        args = {k: "".join(rng.choice(PIECES) for _ in range(rng.randrange(9))) for k in ("s", "t")}
        call = cpm_call("set", **args)
        rendered = m.chat_text([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "set", "arguments": args}}]}], tools=fns)
        assert call + "<|im_end|>" in rendered, args
        ids = tok.encode(call)
        mask = S.GrammarMask(v, g, thought=None)
        taken = True
        for t in ids:
            b = mask.bits()
            if b is not None and not (b[t >> 5] >> (t & 31)) & 1:
                taken = False
                break
            mask.accept(t)
        taken = taken and takes(g, ids, v)
        if any("]]></param>" in x and any(c in x for c in "<&\n") for x in args.values()):
            refused += not taken
            assert not taken or read(tok, ids, fns)[1] != [("set", args)], args
            continue
        assert taken, (walk, args)
        assert read(tok, ids, fns) == ("", [("set", args)]), (walk, args)
    assert refused < 100


def test_minicpm5_spelled_markers() -> None:
    """A marker that other tokens spell is data to the grammar and to the parser alike: a raw value, a section and the
    text around the calls may hold one."""
    syntax, tok, v = model_vocab("minicpm5")
    fns = functions([{"type": "function", "function": {"name": "set", "parameters": {
        "type": "object", "properties": {"s": {"type": "string"}}}}}])
    g = grammar(syntax, fns, v)
    head, tail = tok.encode('<function name="set"><param name="s">'), tok.encode("</param></function>")
    for marker in ("</param>", "</function>", "<param", "<function"):
        spelled = tok.encode_plain(f"a{marker[:2]}") + tok.encode_plain(marker[2:] + "b")
        assert not set(spelled) & set(Marks(tok, [marker]).ids), marker
        for open_, close in (("", ""), ("<![CDATA[", "]]>")):
            ids = head + tok.encode_plain(open_) + spelled + tok.encode_plain(close) + tail
            assert takes(g, ids, v), (marker, open_)
            assert read(tok, ids, fns) == ("", [("set", {"s": f"a{marker}b"})]), (marker, open_)


@pytest.mark.parametrize("tok,v", [(TOY, V), (MARKED, MV)], ids=["text", "marked"])
def test_minicpm5_custom_section(tok: Toy, v: S.Vocab) -> None:
    """A MiniCPM5 custom tool's Lark input that needs a CDATA section (``<``, a newline) comes in one, the grammar held
    between its ends, and as it is."""
    tools = [{"type": "custom", "custom": {"name": "compare", "format": {"type": "grammar", "grammar": {
        "syntax": "lark", "definition": 'start: NUM "<\\n" NUM\nNUM: /[0-9]+/\n'}}}}]
    g = grammar(MINICPM5, functions(tools), v, custom=customs(tools))
    for call in (cpm_call("compare", input="1<\n2"), cpm_raw("compare", input="1<\n2")):
        assert takes(g, tok.encode(call), v), call
        assert parse(MINICPM5, call, 3)[1] == [("compare", {"input": "1<\n2"})], call
    for bad in (cpm_call("compare", input="1<\nx"), cpm_raw("compare", input="<![CDATA[1<\n2"),
                cpm_raw("compare", input="1<\n2]]>")):
        assert not takes(g, tok.encode(bad), v), bad


@pytest.mark.parametrize("tok,v", [(TOY, V), (MARKED, MV)], ids=["text", "marked"])
def test_minicpm5_custom_opener(tok: Toy, v: S.Vocab) -> None:
    """A MiniCPM5 custom tool whose Lark input may begin as a section does: such an input comes in a section alone, and
    is free text where the grammar can go on with the section's end (a catch-all), so the parser reads what the grammar
    took."""
    grammars = {"any": "start: /[\\s\\S]+/\n", "lines": "start: LINE+\nLINE: /[^\\n]*\\n/\n",
                "xml": 'start: "<![CDATA[" /[a-z]+/ "]]>"\n'}
    tools = [{"type": "custom", "custom": {"name": k, "format": {"type": "grammar", "grammar": {
        "syntax": "lark", "definition": x}}}} for k, x in grammars.items()]
    g = grammar(MINICPM5, functions(tools), v, custom=customs(tools))
    for name, value, text in [("any", "a", "a"), ("any", "<![CDATA[a</param>\nb]]>", "a</param>\nb"),
                              ("any", "<![CDATA[a", None), ("any", "<![CDATA[a]]>b", None), ("lines", "a\n", "a\n"),
                              ("lines", "<![CDATA[a<\n]]>", "a<\n"), ("lines", "<![CDATA[a\n", None),
                              ("xml", "<![CDATA[<![CDATA[a]]>]]>", "<![CDATA[a]]>"), ("xml", "<![CDATA[a]]>", None)]:
        call = cpm_raw(name, input=value)
        assert takes(g, tok.encode(call), v) == (text is not None), call
        if text is not None:
            assert parse(MINICPM5, call, 3)[1] == [(name, {"input": text})], call
