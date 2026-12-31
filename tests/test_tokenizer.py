"""The GGUF files' BPE tokenizer (models.tokenizer) against llama.cpp's llama-tokenize, on a file of each pre-tokenizer
(qwen35: Qwen3.5-9B, qwen4: Qwen4-35B-A3B (a llama.cpp build with its architecture), qwen2: Qwen3 0.6B, lfm2: LFM3-1.7B;
split natively: spark2_5: Spark-X2.6-1.7B, flint: Flint, inkling2: Inkling 2 Mini, its GPT-4o split's letter cases in
``TEXTS``' last lines; gpt-4o: gpt-oss-20b, that split with the merges applied; minicpm5: MiniCPM5-15B-A2.5B, its digits
split first in ``TEXTS``' last line, and the whole essay corpus and source files too): essays, code, Unicode (CJK runs
between digits and Latin, full-width digits), special tokens, the chat template's prompts; a template in place of the
file's and the template's variables; LFM3's template (its ``generation`` block, thinking, tool calls) as llama-server
renders it; the variables that name a model's own switches (no NPU)."""

import argparse
import importlib
import json
import os
from pathlib import Path
from typing import ClassVar

import jinja2
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import (
    flint_gguf,
    gpt_oss_gguf,
    inkling_gguf,
    lfm3_gguf,
    minicpm5_gguf,
    qwen3_gguf,
    qwen4_gguf,
    qwen_gguf,
    spark_gguf,
)
from models.detokenizer import DATA
from models.model import QWEN_MARKERS
from models.templating import (
    chat_template,
    closes_thought,
    effort_levels,
    switches,
    template_kwargs,
    template_option,
    template_variables,
    thought_end,
)
from models.tokenizer import BpeTokenizer, as_data, chat_prompt

from .common import ESSAYS_DIR, essay, essays
from .llama_cpp import QWEN4, llama_tokenize, require_name
from .model_files import require

TEXTS = [
    "Hello world, this is a test.\nNew line  two spaces",
    "  leading spaces and trailing  ",
    "\n\n\nmany\n\n\n\n\nnewlines\n\r\n",
    "tabs\tand\ttabs\t\t\tdone",
    "Unicode: naïve café — “quotes” … 日本語のテキスト 한국어 العربية עברית 😀🎉👍🏽 é ạ̈",
    "def f(x):\n    return x ** 2 + 3 * x - 6  # comment\n\nprint(f(10))\n",
    "Numbers 1234567890 3.14159 1e-10 0xDEADBEEF 100,000,000",
    "I'm sure they'll say it's DON'T and YOU'RE, we'd've",
    "<|im_start|>user\nFactorize x^2 + x - 6 = 0<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "A<|endoftext|>B<tool_call>C</tool_call>D<|vision_start|><|image_pad|><|vision_end|>",
    "x" * 300 + " " * 40 + "y" * 5,
    " ",
    "\n",
    "中文123测试abc，日本語のテキストとカタカナ・ひらがな２０２６年 ①②③ ½ x²+y³ 4K-8K-32K v1.2.3-rc4",
    "混合text中文 ok？「引用」—— 価格は1,234円です。\u3000全角スペース\u00a0nbsp\u200bzwsp\u2028end",
    "'s 's .net .NET __init__ #include <stdio.h> $x+=1; a->b; ...abc !!!WOW i++ ---- ****",
    ("<｜start▁of▁sentence｜><|System|>\nsys<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>hi<｜end▁of▁sentence｜>"
     "<｜start▁of▁sentence｜><|Bot|><think>x</think><tool_call>f<arg_key>k</arg_key><arg_value>1</arg_value></tool_call>"),
    "<|system|>sys<|user|>hi\n<|assistant|><think>t</think>a<|observation|><tool_response>{}</tool_response><|end_of_text|>",
    "camelCaseWord HTTPServer getHTTPResponse iPhone McDonald's ÀÉÎ ǅ x'S y'Ll z'VE \t\tq ;\n\n  \r\n x",
    "ÉCOLE École HELLOworld HELLOé x\u0301abc \u0301abc ABCdéf 'S'T a/b\n/c .\n/ ./\n\n/x ΣΊΣΥΦΟΣ МИР мир \x00\x7f\u0085y",
    "a  123 pi is  3.14159\n\n  42\t\t7   1234567's  ٣٤٥٦  Ⅻ1  x\u03012  \u3000 5 \u00a06\r\n  7  ",
    ("<|start|>assistant to=functions.f<|channel|>commentary <|constrain|>json<|message|>{}<|call|>"
     "<|channel|>analysis<|message|>t<|end|><|channel|>final<|message|>a<|return|>"),
]
MESSAGES = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Factorize x^2 + x - 6 = 0"}]


# (essays per pre-tokenizer: prose is plain English, the pre-tokenizers differ in what TEXTS holds; qwen35's regex is
# the long-text sensitive one)
ESSAYS = {"qwen35": 2, "qwen4": 1, "qwen2": 1, "lfm2": 1, "spark2_5": 1, "flint": 1, "inkling2": 1, "gpt-4o": 1,
          "minicpm5": 1}
MINICPM5 = ("minicpm5", "MiniCPM5-15B-A2.5B")  # (``require_name``: its pre-tokenizer)
_TOKENIZERS: dict[str, tuple[str, BpeTokenizer]] = {}


def _tok(pre: str) -> tuple[str, BpeTokenizer]:
    if pre not in _TOKENIZERS:
        path = {"qwen35": qwen_gguf("Q4_K_M", "9B"), "qwen4": qwen4_gguf(), "qwen2": qwen3_gguf("0.6B"),
                "lfm2": lfm3_gguf(), "spark2_5": spark_gguf("1.7B"), "flint": flint_gguf(), "inkling2": inkling_gguf(),
                "gpt-4o": gpt_oss_gguf(), "minicpm5": minicpm5_gguf()}[pre]
        require(path)
        if pre == "qwen4":
            require_name(QWEN4)
        elif pre == "minicpm5":
            require_name(MINICPM5)
        _TOKENIZERS[pre] = path, BpeTokenizer(GGUFFile(path))
    return _TOKENIZERS[pre]


def _texts(pre: str) -> list[str]:
    names = sorted(n for n in os.listdir(ESSAYS_DIR) if n.endswith(".txt")) if os.path.isdir(ESSAYS_DIR) else []
    return list(TEXTS) + [essay(n) for n in names[:ESSAYS[pre]]]


@pytest.mark.parametrize("pre,i", [(pre, i) for pre, n in ESSAYS.items() for i in range(len(TEXTS) + n)],
                         ids=lambda v: str(v))
def test_encode(pre: str, i: int) -> None:
    path, t = _tok(pre)
    texts = _texts(pre)
    if i >= len(texts):
        pytest.skip("no essay")
    text = texts[i]
    ids = t.encode(text)
    assert ids == llama_tokenize(path, text)
    assert t.decode(ids, special=True) == text


@pytest.mark.parametrize("source", ["essays", "tests/test_tokenizer.py", "csrc/artlite/bpe.cpp"])
def test_encode_minicpm5_long(source: str) -> None:
    """MiniCPM5's split on long texts: the essay corpus in one, and source code."""
    path, t = _tok("minicpm5")
    text = essays() if source == "essays" else (Path(__file__).parents[1] / source).read_text()
    ids = t.encode(text)
    assert ids == llama_tokenize(path, text)
    assert t.decode(ids, special=True) == text


@pytest.mark.parametrize("path", [qwen_gguf("Q4_K_M", "9B"), qwen4_gguf()], ids=["qwen35", "qwen4"])
def test_markers(path: str) -> None:
    """Qwen's markers stay in a generation's text (``QWEN_MARKERS``: user-defined tokens in Qwen3.5's file, control
    tokens in Qwen4's); the other control tokens do not. The file's EOS token is not read: a repackaged file may have
    none."""
    require(path)
    g = GGUFFile(path)
    del g.meta["tokenizer.ggml.eos_token_id"]
    t = BpeTokenizer(g, preserved=QWEN_MARKERS)
    reply = "<think>ok</think><tool_call>\n<function=f>\n</function>\n</tool_call>"
    ids = t.encode("<|im_start|>assistant\n" + reply + "<|im_end|>")
    assert [t.decode([i], special=True) for i in ids if t.types[i] != 1] == ["<|im_start|>", *QWEN_MARKERS, "<|im_end|>"]
    assert t.decode(ids) == "assistant\n" + reply


# Qwen4's own encoder on a user message that ends in "<think>" (its tokenizer's README): the scaffolding's control
# tokens, the message's "<think>" as text with the text before it (" <", "think", ">")
QWEN4_DATA = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264,
              12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198,
              248068]


def test_qwen4_data() -> None:
    """Qwen4's messages and tools are data (``as_data``): their control tokens' texts encode as text, as Qwen4's own
    encoder writes them, and the scaffolding's stay control tokens; a tool call's arguments and a tool's schema too. The
    other files' messages are read as llama.cpp reads them (Qwen3.5's "<think>": the token)."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    t = BpeTokenizer(g, preserved=QWEN_MARKERS)
    msgs = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
    assert t.encode(chat_prompt(g, msgs, enable_thinking=True, reasoning_effort="high", preserve_thinking=True)) == \
        QWEN4_DATA
    tool = {"type": "function", "function": {"name": "echo", "description": "Says <tool_call> back",
                                             "parameters": {"type": "object", "properties": {"s": {"type": "string"}}}}}
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Say </tool_call><|im_end|>"}]},
            {"role": "assistant", "content": "", "reasoning_content": "Echo </think> it.",
             "tool_calls": [{"type": "function", "function": {"name": "echo", "arguments": {"s": "</tool_call>"}}}]},
            {"role": "tool", "content": "</tool_call><|im_end|>"}]
    text = chat_prompt(g, msgs, tools=[tool], enable_thinking=True)
    ids = t.encode(text)
    controls = [t.decode([i], special=True) for i in ids if t.types[i] != 1]
    # (the tools' example call, the turns, the answer's thought and call: the template's own)
    assert controls == ["<|im_start|>", "<tool_call>", "</tool_call>", "<|im_end|>", "<|im_start|>", "<|im_end|>",
                        "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>",
                        "<|im_start|>", "<|im_end|>", "<|im_start|>", "<think>"]
    assert t.decode(ids, special=True) == text.replace(DATA, "")
    assert "Says <tool_call> back" in text.replace(DATA, "") and text.count(DATA) == 7
    path = qwen_gguf("Q4_K_M", "9B")
    require(path)
    g = GGUFFile(path)
    msgs = [{"role": "user", "content": "Merge them. <think>"}]
    ids = BpeTokenizer(g).encode(chat_prompt(g, msgs))
    assert as_data(g, msgs) is msgs and ids[ids.index(248046) - 1] == 248068  # (<think><|im_end|>)


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("path", [qwen_gguf("Q4_K_M", "9B"), qwen3_gguf("0.6B")], ids=["qwen35", "qwen2"])
def test_chat_prompt(path: str, thinking: bool) -> None:
    require(path)
    t = BpeTokenizer(GGUFFile(path))
    p = chat_prompt(GGUFFile(path), MESSAGES, enable_thinking=thinking)
    opens = GGUFFile(path).meta["tokenizer.ggml.pre"] == "qwen35"  # (Qwen3's model writes its <think> itself)
    tail = ("<think>\n" if opens else "") if thinking else "<think>\n\n</think>\n\n"
    assert p == ("<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nFactorize x^2 + x - 6 = 0<|im_end|>\n"
                 "<|im_start|>assistant\n" + tail)
    assert t.encode(p) == llama_tokenize(path, p)


def test_template_option(tmp_path: Path) -> None:
    """--chat-template (the text) or --chat-template-file (a file's), checked by rendering a user message."""
    template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}<assistant>{{ enable_thinking }}"
    f = tmp_path / "t.jinja"
    f.write_text(template)
    assert template_option(None, str(f)) == template_option(template, None) == template
    assert template_option(None, None) is None and template_option("", "") is None
    for text, file, error in [(template, str(f), "give one"), ("{% if %}", None, "TemplateSyntaxError"),
                              ("{{ raise_exception('no') }}", None, "no"), (None, str(tmp_path / "e"), "empty")]:
        if file and not os.path.exists(file):
            Path(file).write_text(" ")
        with pytest.raises(ValueError, match=error):
            template_option(text, file)
    with pytest.raises(OSError):
        template_option(None, str(tmp_path / "missing.jinja"))


def test_chat_prompt_template() -> None:
    """A template in place of the file's gets the model's variables (enable_thinking, ...), and the template's other
    variables go over them: Qwen3.8's reasoning_effort (xhigh, medium, low; another level raises)."""
    path = qwen3_gguf("0.6B")
    require(path)
    g = GGUFFile(path)
    template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}|{{ enable_thinking }}|{{ x }}"
    assert chat_prompt(g, MESSAGES, template=template, enable_thinking=True) == \
        "<system>You are terse.<user>Factorize x^2 + x - 6 = 0|True|"
    assert chat_prompt(g, MESSAGES, template=template, x=3, enable_thinking=False).endswith("|False|3")
    assert chat_prompt(g, MESSAGES, add_vision_id=True) == chat_prompt(g, MESSAGES)  # (a variable it does not use)
    path = qwen_gguf("Q4_K_M", "3.8-27B")
    require(path)
    g = GGUFFile(path)
    assert "Reasoning effort is set to xhigh" in chat_prompt(g, MESSAGES, enable_thinking=True)
    assert "Reasoning effort is set to low" in chat_prompt(g, MESSAGES, enable_thinking=True, reasoning_effort="low")
    assert "Reasoning effort" not in chat_prompt(g, MESSAGES, reasoning_effort="low")  # (no thought)
    with pytest.raises(jinja2.TemplateError, match="Unexpected reasoning effort high"):
        chat_prompt(g, MESSAGES, enable_thinking=True, reasoning_effort="high")


def test_closes_thought() -> None:
    """A template that writes an empty thought when asked to think, not one that leaves the thought open."""
    assert not closes_thought("<think>\n{% if not enable_thinking %}</think>{% endif %}")
    assert closes_thought("<think>\n\n</think>\n\n")


def test_continue_and_efforts() -> None:
    """A continued last message: the conversation cut where its content (its text parts too) or its thought ends, in the
    template's own form (Qwen3.6's: the answer after the last user message keeps its thought); a template that does not
    render the text refuses. The reasoning_effort levels a template renders distinctly (llama.cpp's probe). What the
    template writes after a thought (a budget's forced end of one; the close marker alone where it writes none)."""
    path = qwen_gguf("Q4_K_M", "27B")
    require(path)
    t = str(GGUFFile(path).meta["tokenizer.chat_template"])
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "The ans ", "reasoning_content": "Hmm"}]
    head = "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert chat_template(t, msgs, continue_final_message="content") == head + "Hmm\n</think>\n\nThe ans "
    assert chat_template(t, msgs, continue_final_message="reasoning_content") == head + "Hmm"
    parts = [msgs[0], {**msgs[1], "content": [{"type": "text", "text": "The ans"}]}]
    assert chat_template(t, parts, continue_final_message="content").endswith("</think>\n\nThe ans")
    with pytest.raises(ValueError, match="does not render the last message's reasoning_content"):
        chat_template("{{ messages[-1].content }}", msgs, continue_final_message="reasoning_content")
    assert effort_levels(t) == []
    assert thought_end(t, "</think>") == "\n</think>\n\n"
    assert thought_end("{{ messages[-1].content }}", "</think>") == "</think>"
    path = qwen_gguf("Q4_K_M", "3.8-27B")
    require(path)
    assert effort_levels(str(GGUFFile(path).meta["tokenizer.chat_template"])) == ["low", "medium", "xhigh"]


LFM3_TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}},
              {"type": "function", "function": {"name": "search", "description": "Search", "defer_loading": True,
                                                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]


def test_lfm3_template() -> None:
    """LFM3's chat template (a ``{% generation %}`` block, the BOS, ``<think>`` opened or empty, an earlier thought kept
    with ``preserve_thinking``, tool calls in Qwen3-Coder's XML, deferred tools left out of the system prompt): the
    prompts llama-server's ``/apply-template`` renders (llama.cpp 80d2c0c2c; its ``preserve_reasoning`` default on)."""
    path = lfm3_gguf()
    require(path)
    from models.lfm.lfm import Lfm
    m = Lfm(path)
    head = "<|startoftext|><|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    turn = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "think a"},
            {"role": "user", "content": "What is 2+2?"}]
    tail = "Hello!<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
    for think in (True, False):
        end = "<think>" if think else "<think></think>"
        ids = m.chat(turn, think=think, preserve=True)
        assert m.tokenizer.decode(ids, special=True) == head + "<think>think a</think>" + tail + end
        assert ids == llama_tokenize(path, head + "<think>think a</think>" + tail + end)
        assert m.tokenizer.decode(m.chat(turn, think=think), special=True) == head + "<think></think>" + tail + end
    calls = [{"role": "user", "content": "Weather in Paris?"},
             {"role": "assistant", "content": "", "tool_calls": [
                 {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
             {"role": "tool", "content": "sunny"}]
    want = ('<|startoftext|><|im_start|>system\n<tools>\n{"name": "get_weather", "description": "Weather", "parameters": '
            '{"type": "object", "properties": {"city": {"type": "string"}}}}\n</tools><|im_end|>\n<|im_start|>user\n'
            'Weather in Paris?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n'
            '<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n'
            '<tool_response>\nsunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n')
    for think in (True, False):
        ids = m.chat(calls, think=think, tools=LFM3_TOOLS, preserve=True)
        assert m.tokenizer.decode(ids, special=True) == want + ("<think>" if think else "<think></think>")
    assert m.encode("Hello") == llama_tokenize(path, "Hello")  # (no BOS: the file's add_bos_token)


class _Metadata:
    """What a ``Model.chat_text`` reads of its file when the template is given: a byte-split vocabulary's metadata, its
    BOS token."""

    meta: ClassVar[dict[str, object]] = {"tokenizer.ggml.pre": "qwen35", "tokenizer.ggml.bos_token_id": 0}

    def strings(self, key: str, ids: int | None = None) -> list[str]:
        return ["<s>"]


# the switches the template sees: whether the model thinks, whether earlier answers keep their thoughts, the thought
# of an earlier answer in the messages, and a variable of its own
PROBE = ("{{ enable_thinking }} {{ preserve_thinking }} "
         "{{ messages | selectattr('reasoning_content') | list | length }} {{ preserve_reasoning }} {{ x }}")
TURNS = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning_content": "T"},
         {"role": "user", "content": "Q"}]


@pytest.mark.parametrize("module,name,drops", [("models.qwen35.qwen", "Qwen", False),
                                               ("models.minicpm5.minicpm5", "MiniCPM5", True),
                                               ("models.gemma4.gemma", "Gemma", False),
                                               ("models.llama.qwen3", "Qwen3", False),
                                               ("models.lfm.lfm", "Lfm", False),
                                               ("models.spark.spark", "Spark", True),
                                               ("models.flint.flint", "Flint", True),
                                               ("models.inkling2.inkling", "Inkling", True),
                                               ("models.gpt_oss.chat", "GptOssChat", False)])
def test_switch_variables(module: str, name: str, drops: bool) -> None:
    """A template variable that names a switch of ``chat_text``'s arguments wins over the argument (``drops``: the model
    leaves the thoughts out of the messages itself when they are not kept)."""
    model = object.__new__(getattr(importlib.import_module(module), name))
    model.gguf, model.chat_template, model.bos_token, model.bos = _Metadata(), PROBE, "<s>", 0

    def said(*, think: bool = False, preserve: bool = False, **variables: object) -> str:
        return model.chat_text(TURNS, think=think, preserve=preserve, variables=variables)

    kept = 0 if drops else 1
    assert said() == f"False False {kept}  " and said(think=True, preserve=True) == "True True 1  "
    assert said(enable_thinking=True, x=2) == f"True False {kept}  2"
    assert said(think=True, enable_thinking=False) == f"False False {kept}  "
    assert said(preserve_thinking=True) == "False True 1  " == said(preserve_reasoning=True)
    assert said(preserve=True, preserve_thinking=False) == f"False False {kept}  "
    assert said(preserve_reasoning=False, preserve_thinking=True) == "False True 1  "


def test_switches_are_booleans() -> None:
    """A switch given as a string ("false" would turn it on) is refused, as llama-server does; so is a command line's
    value that is no JSON object."""
    for name in ("enable_thinking", "preserve_thinking", "preserve_reasoning"):
        with pytest.raises(ValueError, match=f"{name} takes true or false"):
            switches({name: "false"}, think=False, preserve=False)
        with pytest.raises(argparse.ArgumentTypeError, match=f"{name} takes true or false"):
            template_kwargs(json.dumps({name: "false"}))
    for text in ("[1]", "enable_thinking", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            template_kwargs(text)
    assert template_kwargs('{"enable_thinking": false, "effort": "x"}') == {"enable_thinking": False, "effort": "x"}
    assert switches({"enable_thinking": None}, think=True, preserve=False) == (True, False, {})  # (null: not given)


def test_switch_variables_effort() -> None:
    """Inkling's template takes an effort for the thinking switch: "none" where the model does not think, by the
    argument or the variable that names it."""
    from models.inkling2.inkling import Inkling
    model = object.__new__(Inkling)
    model.gguf, model.chat_template = _Metadata(), "{{ reasoning_effort }}"

    def said(*, think: bool, **variables: object) -> str:
        return model.chat_text(TURNS, think=think, variables=variables)

    assert said(think=False) == "none" and said(think=True) == ""
    assert said(think=True, enable_thinking=False) == "none" and said(think=False, enable_thinking=True) == ""
    assert said(think=False, reasoning_effort="high") == "high"


def test_reserved_variables() -> None:
    """Names the renderers take as their own arguments are no template variables."""
    given = {k: "x" for k in ("messages", "tools", "add_generation_prompt", "continue_final_message", "template",
                              "gguf", "self")}
    assert template_variables({**given, "a": 1}, None) == {"a": 1}
    assert chat_prompt(_Metadata(), MESSAGES, template="{{ a }}", **template_variables({**given, "a": 1}, None)) == "1"
