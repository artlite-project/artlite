"""The GPT-2 BPE tokenizer and the chat template of a GGUF file, from the file's metadata: the qwen35 architecture's
files (Qwen3.5 on), the llama package's (Llama 3, whose chat template call is its own: ``llama.tokenizer``; Qwen3, its
embedding, reranker and decision models), LFM3's, Spark-X's, Flint's, Inkling 2's, MiniCPM5's and gpt-oss's.

``tokenizer.ggml.model == "gpt2"``: GPT-2 byte-level BPE, run by gigatoken (its native API) from a tokenizer.json built
from the file's vocabulary and merges (``gguf_model.bpe_tokenizer_json``). The split regex is the tokenizer.json form of
llama.cpp's for the file's pre-tokenizer (``src/llama-vocab.cpp``, ``LLAMA_VOCAB_PRE_TYPE_QWEN2`` / ``_QWEN35``: Qwen3.5
also keeps marks with the letters; ``qwen4``: Qwen3.5's split, a word in the vocabulary one token whatever the merges
say; ``llama-bpe`` and ``lfm2``: Llama 3's split, ``ignore_merges`` too); control and user-defined tokens
(``<|im_start|>``, ``<think>``, ...) written in a text become their ids, as llama.cpp's ``parse_special``, but in a
message's text where the file's chat protocol has it as data (Qwen4's: ``as_data``). A pre-tokenizer gigatoken has no
scanner for (``SPLITS``: ``spark2_5``, four regexes in sequence, a CJK run split before the main one; ``flint``: three,
the last o200k's as llama.cpp runs it, the letter cases one class; ``inkling2``: GPT-4o's one regex as llama.cpp runs
it, only the ASCII letters with a case, and ``ignore_merges``; ``gpt-4o``: that split, the merges applied;
``minicpm5``: three, the digits split first, so whitespace before a number ends a piece, and ``ignore_merges``) encodes
natively: the special tokens cut out, the rest split as llama.cpp's regexes split it
(``_native.pretokenize_spark2_5`` / ``_flint`` / ``_gpt4o`` / ``_minicpm5`` over the text's codepoints and their
classes, ``unicode_classes``: the categories the regexes collapse a codepoint to) and each piece merged
(``_native.BpeEncoder``: gigatoken always splits with a different scheme); gigatoken still decodes. No
BOS (the chat templates write it). Checked against ``llama-tokenize`` (tests/test_tokenizer.py).
"""

import functools
import json
import re
import unicodedata
from collections.abc import Sequence

import gigatoken
import numpy as np

from artlite import _native
from artlite.gguf_model import GGUFFile, bpe_tokenizer_json

from .detokenizer import DATA
from .templating import render_chat

# the split regexes of the tokenizer.json files by ``tokenizer.ggml.pre`` (llama.cpp spells the case-insensitive
# contractions out)
PATTERNS = {"qwen35": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
                       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
                       r"|\p{N}"
                       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                       r"|\s*[\r\n]+"
                       r"|\s+(?!\S)"
                       r"|\s+"),
            "qwen2": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
                      r"|[^\r\n\p{L}\p{N}]?\p{L}+"
                      r"|\p{N}"
                      r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
                      r"|\s*[\r\n]+"
                      r"|\s+(?!\S)"
                      r"|\s+"),
            "lfm2": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
                     r"|[^\r\n\p{L}\p{N}]?\p{L}+"
                     r"|\p{N}{1,3}"
                     r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
                     r"|\s*[\r\n]+"
                     r"|\s+(?!\S)"
                     r"|\s+")}
PATTERNS["qwen4"] = PATTERNS["qwen35"]
PATTERNS["llama-bpe"] = PATTERNS["lfm2"]  # (Llama 3's split, which LFM3's files take over)
# (llama.cpp's ``ignore_merges``: a word in the vocabulary is one token)
IGNORE_MERGES = {"llama-bpe", "lfm2", "inkling2", "minicpm5", "qwen4"}
# the pre-tokenizers of the files whose chat protocol has a message's text as data, which holds no control token (Qwen4's
# encoder: its data segments, tokenize_segment(allow_special=False)); ``as_data`` marks a control token's text in it
# after its first character (``DATA``; a message's own U+FDD0 is dropped)
PLAIN_DATA = {"qwen4"}
SPLITS = {"spark2_5": _native.pretokenize_spark2_5,  # (the pre-tokenizers split natively: module docstring)
          "flint": _native.pretokenize_flint, "inkling2": _native.pretokenize_gpt4o,
          "gpt-4o": _native.pretokenize_gpt4o, "minicpm5": _native.pretokenize_minicpm5}
T_NORMAL, T_CONTROL, T_USER = 1, 3, 4  # tokenizer.ggml.token_type (5: unused, [PAD...]: not in the tokenizer)

# A codepoint's class for the native splits (``_native.pretokenize_spark2_5``'s PreClass): an ASCII one by the ranges
# llama.cpp's regexes give the categories (src/unicode.cpp's k_ucat_map; \s: tab .. CR and space), a non-ASCII one by
# its Unicode category, whitespace first (llama.cpp's unicode_set_whitespace)
C_OTHER, C_N, C_L, C_P, C_M, C_S, C_WS = range(7)
_ASCII = np.zeros(128, np.uint8)
for _c in range(128):
    _ch = chr(_c)
    _ASCII[_c] = (C_N if _ch.isdigit() else C_L if _ch.isalpha() else C_WS if _c in (9, 10, 11, 12, 13, 32)
                  else C_S if _ch in "$+<=>^`|~" else C_P if 0x21 <= _c <= 0x7E and not _ch.isalnum() else C_OTHER)
_WHITESPACE = frozenset((0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000))
_CATEGORY = {"N": C_N, "L": C_L, "P": C_P, "M": C_M, "S": C_S}
# llama.cpp's table of categories (src/unicode-data.cpp) is Unicode 15.1's, whatever unicodedata's version is: what 15.1
# added, by class (a Python with 15.0 has no category for it), and what 16 and 17 assigned (within these inclusive
# ranges), which has none there
_ADDED_15_1 = ((0x2FFC, 0x2FFF, C_S), (0x31EF, 0x31EF, C_S), (0x2EBF0, 0x2EE5D, C_L))
_UNASSIGNED = ((0x088F, 0x088F), (0x0897, 0x0897), (0x0C5C, 0x0C5C), (0x0CDC, 0x0CDC), (0x1ACF, 0x1AEB),
               (0x1B4E, 0x1B4F), (0x1B7F, 0x1B7F), (0x1C89, 0x1C8A), (0x20C1, 0x20C1), (0x2427, 0x2429),
               (0x2B96, 0x2B96), (0x31E4, 0x31E5), (0xA7CB, 0xA7CF), (0xA7D2, 0xA7D2), (0xA7D4, 0xA7D4),
               (0xA7DA, 0xA7F1), (0xFBC3, 0xFBD2), (0xFD90, 0xFD91), (0xFDC8, 0xFDCE), (0x105C0, 0x105F3),
               (0x10940, 0x10959), (0x10D40, 0x10D8F), (0x10EC2, 0x10EFC), (0x11380, 0x113E2), (0x116D0, 0x116E3),
               (0x11B60, 0x11BF9), (0x11DB0, 0x11DE9), (0x11F5A, 0x11F5A), (0x13460, 0x143FA), (0x16100, 0x16139),
               (0x16D40, 0x16D79), (0x16EA0, 0x16ED3), (0x16FF2, 0x16FF6), (0x187F8, 0x187FF), (0x18CFF, 0x18CFF),
               (0x18D09, 0x18DF2), (0x1CC00, 0x1CEF0), (0x1E5D0, 0x1E6FF), (0x1F6D8, 0x1F6D8), (0x1F777, 0x1F77A),
               (0x1F8B2, 0x1F8D8), (0x1FA54, 0x1FA57), (0x1FA89, 0x1FA8F), (0x1FABE, 0x1FABE), (0x1FAC6, 0x1FACD),
               (0x1FADC, 0x1FADF), (0x1FAE9, 0x1FAEF), (0x1FBCB, 0x1FBEF), (0x1FBFA, 0x1FBFA), (0x2B73A, 0x2B73F),
               (0x2CEA2, 0x2CEAD), (0x323B0, 0x33479))


@functools.cache
def _class(c: int) -> int:
    if c in _WHITESPACE:
        return C_WS
    for first, last, cls in _ADDED_15_1:
        if first <= c <= last:
            return cls
    if any(first <= c <= last for first, last in _UNASSIGNED):
        return C_OTHER
    return _CATEGORY.get(unicodedata.category(chr(c))[0], C_OTHER)


def unicode_classes(cps: np.ndarray) -> np.ndarray:
    """The classes (uint8) of codepoints (uint32)."""
    out = _ASCII[np.minimum(cps, 127)]
    hi = cps >= 128
    if hi.any():
        u, inv = np.unique(cps[hi], return_inverse=True)
        out[hi] = np.array([_class(int(c)) for c in u], np.uint8)[inv]
    return out


def special_ids(types: np.ndarray) -> list[int]:
    """The special tokens of a GGUF vocabulary (``tokenizer.ggml.token_type``) for structured output: the control ones
    (llama.cpp's llguidance adapter's rule; the user-defined ones - Qwen3.5's ``<tool_call>``, ``<think>``, LFM3's
    ``<parameter=`` - are text a model writes, as a grammar spells it)."""
    return [int(i) for i in np.flatnonzero(types == T_CONTROL)]


@functools.cache
def _texts(names: tuple[str, ...], group: bool) -> re.Pattern[str]:
    body = "|".join(re.escape(t) for t in sorted(names, key=len, reverse=True)) or "(?!)"
    return re.compile(f"({body})" if group else body)


def texts_of(names: list[str], *, group: bool = False) -> re.Pattern[str]:
    """A pattern that finds any of the texts (longest first; none: never matches; ``group``: as a group, ``split``
    keeps them)."""
    return _texts(tuple(names), group)


class BpeTokenizer:
    """``encode`` / ``decode`` as llama.cpp tokenizes for this vocabulary (special tokens parsed). ``preserved``: the
    tokens of a model's markers, which a generation's text writes (``Model.markers``: llama.cpp's preserved tokens;
    Qwen4's thoughts and tool calls, Inkling's blocks), decoded as text where they are control tokens, as the
    user-defined ones are."""

    def __init__(self, gguf: GGUFFile, *, preserved: Sequence[str] = (), pre: str | None = None):
        # (``pre``: the model's, whatever its files name it; the file's value is a string)
        pre = pre or gguf.meta.get("tokenizer.ggml.pre")  # ty: ignore[invalid-assignment]
        if pre not in PATTERNS and pre not in SPLITS:
            raise NotImplementedError(f"{gguf.path}: pre-tokenizer {pre!r} (supported: {', '.join([*PATTERNS, *SPLITS])})")
        self.tokenizer = gigatoken.Tokenizer.from_json(bpe_tokenizer_json(gguf, PATTERNS.get(str(pre)),
                                                                          ignore_merges=pre in IGNORE_MERGES))
        types = np.asarray(gguf.meta["tokenizer.ggml.token_type"])
        self.types = types
        self._plain_json = lambda: bpe_tokenizer_json(gguf, PATTERNS.get(str(pre)), ignore_merges=pre in IGNORE_MERGES,
                                                      special=False)
        self._plain: gigatoken.Tokenizer | None = None
        self._added: re.Pattern[str] | None = None
        self._split = SPLITS.get(str(pre))
        self._special_ids: dict[str, int] = {}
        self._special: re.Pattern[str] | None = None  # (gigatoken's own split: built when data needs it, ``_specials``)
        if self._split is not None:  # (the merges natively; the special tokens, longest first: llama.cpp's partition)
            names = gguf.strings("tokenizer.ggml.tokens")
            self._bpe = _native.BpeEncoder(names, gguf.strings("tokenizer.ggml.merges"),
                                           ignore_merges=pre in IGNORE_MERGES)
            self._special_ids = {names[i]: int(i) for i in np.flatnonzero((types == T_CONTROL) | (types == T_USER))}
            self._special = texts_of(list(self._special_ids), group=True)
        self.plain_data = pre in PLAIN_DATA
        # the tokens decode_bytes writes: text and user-defined tokens; with special the control tokens too
        self._decoded = {False: np.isin(types, (T_NORMAL, T_USER)), True: np.isin(types, (T_NORMAL, T_USER, T_CONTROL))}
        if preserved:
            names = gguf.strings("tokenizer.ggml.tokens")
            ids = [i for i, n in enumerate(names) if n in set(preserved)]
            if len(ids) != len(set(preserved)):
                raise ValueError(f"{gguf.path}: no tokens {sorted(set(preserved) - {names[i] for i in ids})}")
            self._decoded[False][ids] = True

    def encode(self, text: str) -> list[int]:
        if self.plain_data and DATA in text:  # (data in it, ``as_data``: the special tokens cut out, the rest as text)
            ids, pattern = self._specials()
            return [t for k, part in enumerate(pattern.split(text)) if part
                    for t in ([ids[part]] if k % 2 else self.encode_plain(part.replace(DATA, "")))]
        if self._split is None:
            return self.tokenizer.encode(text).tolist()
        out: list[int] = []
        for k, part in enumerate(self._specials()[1].split(text)):
            if k % 2:
                out.append(self._special_ids[part])
            elif part:
                cps = np.frombuffer(part.encode("utf-32-le"), np.uint32)
                out += self._bpe.encode(cps, self._split(cps, unicode_classes(cps))).tolist()
        return out

    def encode_plain(self, text: str) -> list[int]:
        """Token ids of ``text`` with no special tokens (``vocabulary``'s: their text encodes as text; the user-defined
        ones, text, as the model writes them)."""
        if self._split is not None:  # (the user-defined tokens cut out, as ``encode`` cuts out all its added ones)
            users = {t: i for t, i in self._special_ids.items() if self.types[i] == T_USER}
            out: list[int] = []
            for k, part in enumerate(texts_of(list(users), group=True).split(text)):
                if k % 2:
                    out.append(users[part])
                elif part:
                    cps = np.frombuffer(part.encode("utf-32-le"), np.uint32)
                    out += self._bpe.encode(cps, self._split(cps, unicode_classes(cps))).tolist()
            return out
        if self._added is None:  # (the special tokens' texts)
            pieces, special = self.vocabulary()
            self._added = texts_of([pieces[i].decode("utf-8", "replace") for i in special])
        if not self._added.search(text):
            return self.tokenizer.encode(text).tolist()
        if self._plain is None:  # (gigatoken parses special tokens: a vocabulary without them)
            self._plain = gigatoken.Tokenizer.from_json(self._plain_json())
        return self._plain.encode(text).tolist()

    def _specials(self) -> tuple[dict[str, int], re.Pattern[str]]:
        """The special tokens (control and user-defined) by their texts, and a pattern that splits a text at them."""
        if self._special is None:
            pieces = self.vocabulary()[0]
            self._special_ids = {pieces[i].decode("utf-8", "replace"): int(i)
                                 for i in np.flatnonzero((self.types == T_CONTROL) | (self.types == T_USER))}
            self._special = texts_of(list(self._special_ids), group=True)
        return self._special_ids, self._special

    def vocabulary(self) -> tuple[list[bytes], list[int]]:
        """Every token's bytes as a generation's text has them (a control token's text too) and the special tokens
        (``special_ids``)."""
        vocab = self.tokenizer.vocab
        return [vocab.get(i, b"") for i in range(len(self.types))], special_ids(self.types)

    def decode_bytes(self, ids: list[int] | np.ndarray, *, special: bool = False) -> bytes:
        """The UTF-8 bytes of the tokens (control tokens only when ``special``)."""
        ids = np.asarray(ids, np.int64)
        return self.tokenizer.decode(ids[self._decoded[special][ids]].astype(np.uint32))

    def decode(self, ids: list[int], *, special: bool = False) -> str:
        return self.decode_bytes(ids, special=special).decode("utf-8", errors="replace")


def as_data[T](gguf: GGUFFile, value: T) -> T:
    """``value`` (messages, the tools: dicts and lists of strings) as data where the file's chat protocol has a
    message's text as data (``PLAIN_DATA``: Qwen4's): each control token's text in its strings marked (``DATA``),
    which ``BpeTokenizer.encode`` writes as text, as ``encode_plain`` does; elsewhere ``value`` itself (the texts'
    control tokens become their ids, as llama.cpp's ``parse_special`` reads a prompt)."""
    if gguf.meta.get("tokenizer.ggml.pre") not in PLAIN_DATA:
        return value
    types = np.asarray(gguf.meta["tokenizer.ggml.token_type"])
    controls = texts_of(list(json.loads(gguf.strings_json("tokenizer.ggml.tokens", np.flatnonzero(types == T_CONTROL)))))

    return marked(value, controls)


def marked[T](value: T, controls: re.Pattern[str]) -> T:
    """``value`` (dicts and lists of strings) with each text that ``controls`` finds in its strings marked (``DATA``)."""
    def mark(v: object) -> object:
        if isinstance(v, str):
            return controls.sub(lambda m: m[0][0] + DATA + m[0][1:], v)
        if isinstance(v, dict):
            return {mark(k): mark(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return type(v)(mark(x) for x in v)
        return v
    return mark(value)  # ty: ignore[invalid-explicit-return]  # (``mark`` keeps each value's type)


def chat_prompt(gguf: GGUFFile, messages: list[dict[str, object]], *, enable_thinking: bool = False,
                tools: list[dict[str, object]] | None = None, preserve_thinking: bool = False,
                template: str | None = None, **variables: object) -> str:
    """The prompt text of a conversation, rendered with the file's ``tokenizer.chat_template`` (``template``: another
    in its place), up to the assistant's turn: ``<|im_start|>assistant\\n<think>\\n`` (thinking), or with an empty
    thought ``<think>\\n\\n</think>\\n\\n``; ``tools``: the functions the model may call; ``preserve_thinking``:
    the answers before the last user message keep their thoughts (Qwen3.6's template and later; Qwen3.5's and Qwen3's
    drop them); ``variables``: the template's others (``reasoning_effort``: Qwen3.8's), over these. The messages and
    the tools are data where the file's chat protocol has them so (``as_data``)."""
    return render_chat(gguf, as_data(gguf, messages), tools=as_data(gguf, tools), template=template,
                       **{"enable_thinking": enable_thinking, "preserve_thinking": preserve_thinking, **variables})
