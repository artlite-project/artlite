"""The Gemma 4 tokenizer and chat template, from the GGUF file's own metadata.

``tokenizer.ggml.model == "gemma4"`` is a SentencePiece-style BPE (llama.cpp
``LLAMA_VOCAB_PRE_TYPE_GEMMA4``): special tokens are cut out of the text, spaces become
U+2581, the text splits into runs of newlines and runs of anything else, and the merges
(lowest rank first, leftmost on ties) run on the UTF-8 characters of each run. A piece
that is not in the vocabulary falls back to its ``<0xXX>`` byte tokens. Checked against
``llama-tokenize``.
"""

import heapq
import re

import numpy as np

from artlite.gguf_model import GGUFFile

from ..detokenizer import DATA
from ..templating import render_chat

SPACE = "▁"
T_UNKNOWN, T_CONTROL, T_USER, T_BYTE = 2, 3, 4, 6  # tokenizer.ggml.token_type (1: normal, 5: unused)
_RUNS = re.compile(r"[^\n]+|\n+")


class GemmaTokenizer:
    """``encode`` / ``decode`` as llama.cpp tokenizes for this vocabulary (with its ``parse_special``)."""

    def __init__(self, gguf: GGUFFile):
        assert gguf.meta.get("tokenizer.ggml.model") == "gemma4", gguf.meta.get("tokenizer.ggml.model")
        self.tokens = gguf.strings("tokenizer.ggml.tokens")
        self.types: list[int] = np.asarray(gguf.meta["tokenizer.ggml.token_type"]).tolist()
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.bos = int(gguf.meta["tokenizer.ggml.bos_token_id"])
        self._gguf = gguf
        self._ranks: dict[str, int] | None = None  # "left right" -> merge rank (built on first use)
        special = [i for i, t in enumerate(self.types) if t in (T_CONTROL, T_USER, T_UNKNOWN)]
        self.special = {self.tokens[i]: i for i in special}
        # longest first, as llama.cpp's special-token cache
        names = sorted(self.special, key=len, reverse=True)
        self._special_re = re.compile("|".join(re.escape(n) for n in names))
        users = sorted((n for n in names if self.types[self.special[n]] == T_USER), key=len, reverse=True)
        self._user_re = re.compile("|".join(re.escape(n) for n in users) or "(?!)")
        self.plain_data = False  # (marks in a text, ``models.tokenizer.marked``: the server's --no-chat-input-special)
        self._bytes = {i: int(t[3:5], 16) for i, t in enumerate(self.tokens) if self.types[i] == T_BYTE}

    def _merge_ranks(self) -> dict[str, int]:
        if self._ranks is None:
            # a merge "left right" (no literal space inside a piece: spaces are U+2581)
            self._ranks = {m: i for i, m in enumerate(self._gguf.strings("tokenizer.ggml.merges"))}
        return self._ranks

    def _bpe(self, word: str, out: list[int]) -> None:
        """The tokens of one run (no special tokens inside)."""
        ids = self.ids
        if word[0] == "\n" and word in ids:  # a run of newlines that is a token
            out.append(ids[word])
            return
        ranks = self._merge_ranks()
        sym = list(word)  # pieces; "" once merged into the left neighbour
        n = len(sym)
        prev = list(range(-1, n - 1))
        nxt = [*range(1, n), -1]
        heap: list[tuple[int, int, str, str]] = []

        def push(left: int, right: int) -> None:
            if left < 0 or right < 0:
                return
            r = ranks.get(sym[left] + " " + sym[right])
            if r is not None:
                heap.append((r, left, sym[left], sym[right]))

        for i in range(n - 1):
            push(i, i + 1)
        heapq.heapify(heap)
        while heap:
            _, left, lt, rt = heapq.heappop(heap)
            right = nxt[left]
            if right < 0 or sym[left] != lt or sym[right] != rt:
                continue  # outdated
            sym[left] = lt + rt
            sym[right] = ""
            nxt[left] = nxt[right]
            if nxt[right] >= 0:
                prev[nxt[right]] = left
            for a, b in ((prev[left], left), (left, nxt[left])):
                if a >= 0 and b >= 0:
                    r = ranks.get(sym[a] + " " + sym[b])
                    if r is not None:
                        heapq.heappush(heap, (r, a, sym[a], sym[b]))
        for s in sym:
            if not s:
                continue
            t = ids.get(s)
            if t is not None:
                out.append(t)
            else:  # unknown piece: its bytes
                out.extend(ids[f"<0x{b:02X}>"] for b in s.encode("utf-8") if f"<0x{b:02X}>" in ids)

    def _text(self, text: str, out: list[int]) -> None:
        for run in _RUNS.findall(text.replace(" ", SPACE)):
            self._bpe(run, out)

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        """Token ids of ``text``; special tokens written in the text (``<|turn>``, ...) become
        their ids (``plain_data``: but those that are marked)."""
        out: list[int] = [self.bos] if add_bos else []
        pos = 0
        for m in (*self._special_re.finditer(text), None):
            part = text[pos:m.start() if m is not None else None]
            if self.plain_data:
                part = part.replace(DATA, "")
            if part:
                self._text(part, out)
            if m is not None:
                out.append(self.special[m.group()])
                pos = m.end()
        return out

    def encode_plain(self, text: str) -> list[int]:
        """Token ids of ``text`` with no special tokens (``vocabulary``'s: their text encodes as text; the user-defined
        ones, text, as the model writes them)."""
        out: list[int] = []
        pos = 0
        for m in self._user_re.finditer(text):
            if m.start() > pos:
                self._text(text[pos:m.start()], out)
            out.append(self.special[m.group()])
            pos = m.end()
        if pos < len(text):
            self._text(text[pos:], out)
        return out

    def vocabulary(self) -> tuple[list[bytes], list[int]]:
        """Every token's bytes as a generation's text has them (a control token's text too; a byte token its byte) and
        the special tokens: the control and unknown ones (the user-defined ones, ``<|tool_call>``, ``<|"|>``, are text a
        model writes: ``models.tokenizer.special_ids``)."""
        pieces = [self.decode_bytes([i], special=True) for i in range(len(self.tokens))]
        return pieces, [i for i, t in enumerate(self.types) if t in (T_CONTROL, T_UNKNOWN)]

    def decode_bytes(self, ids: list[int], *, special: bool = False) -> bytes:
        """The UTF-8 bytes of the tokens (control tokens only when ``special``)."""
        out = bytearray()
        for i in ids:
            if i in self._bytes:
                out.append(self._bytes[i])
            elif self.types[i] == T_CONTROL and not special:
                continue
            else:
                out += self.tokens[i].replace(SPACE, " ").encode("utf-8")
        return bytes(out)

    def decode(self, ids: list[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")


def chat_prompt(gguf: GGUFFile, messages: list[dict[str, object]], *, enable_thinking: bool = False,
                tools: list[dict[str, object]] | None = None, preserve_thinking: bool = False,
                template: str | None = None, **variables: object) -> str:
    """The prompt text of a conversation, rendered with the file's ``tokenizer.chat_template`` (``template``: another
    in its place; it begins with ``<bos>``: encode it without ``add_bos``), up to the model's turn (``enable_thinking``:
    the model thinks first; ``tools``: the functions it may call; ``preserve_thinking``: the answers with tool calls
    before the last user message keep their thoughts; ``variables``: the template's others, over these)."""
    bos = gguf.strings("tokenizer.ggml.tokens")[int(gguf.meta["tokenizer.ggml.bos_token_id"])]
    text = render_chat(gguf, messages, tools=tools, template=template,
                       **{"enable_thinking": enable_thinking, "preserve_thinking": preserve_thinking,
                          "bos_token": bos, **variables})
    # (an answer with content after its tool calls' results closes the model's turn, and the template opens no new
    # one: the model's turn goes before the generation prompt, as llama.cpp does)
    head, end, tail = text.rpartition("<turn|>\n")
    return head + end + "<|turn>model\n" + tail if end and not tail.startswith("<|turn>") else text
