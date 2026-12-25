"""Tokens as text: the protocols of a model's tokenizer, the incremental detokenizer of a generation's stream, and the
marks that keep a model's markers apart from text that spells them (``Marks``)."""

import re
from collections.abc import Iterable
from typing import Protocol

# the mark of text that is no special token although it spells one (``Marks``; a message's text where the file's chat
# protocol has it as data: ``tokenizer.as_data``): a noncharacter, Unicode's for a program's own use
DATA = "\ufdd0"


class Detokenizer(Protocol):
    def decode_bytes(self, ids: list[int], *, special: bool = False) -> bytes: ...


class Tokenizer(Detokenizer, Protocol):
    def encode(self, text: str) -> list[int]:
        """Token ids of ``text`` (special tokens written in it become their ids; no BOS)."""
        ...

    def encode_plain(self, text: str) -> list[int]:
        """Token ids of ``text`` with no special tokens (their text encodes as text)."""
        ...


def visible(text: str) -> str:
    """``text`` without its marks (``DATA``)."""
    return text.replace(DATA, "")


class Marks:
    """The markers a model writes as a token each (``Model.markers``: its thoughts' and its tool calls'), which the
    parsers of its text find only where that token wrote them, as llama.cpp's token-aware parsing (its parsers'
    ``p.token``): ``mark`` puts ``DATA`` before the last character of each marker that other tokens spell, so that no
    parser finds it; what is sent drops the marks (``visible``). A marker that is no single token of the file stays
    text (``ids``: the tokens'), as llama.cpp's ``p.token`` falls back to its literal."""

    def __init__(self, tokenizer: Tokenizer, markers: Iterable[str]):
        self.ids = {ids[0]: m for m in markers if len(ids := tokenizer.encode(m)) == 1}
        names = sorted(self.ids.values(), key=len, reverse=True)
        self._words = re.compile("|".join(map(re.escape, names)) or "(?!)")
        self.keep = max(map(len, names), default=1) - 1  # (the text before a token that a marker may begin in)

    def mark(self, tail: str, token: int, text: str) -> str:
        """``text``, ``token``'s, marked where it ends a marker that ``token`` is not (``tail``: the marked text before
        it, its last ``keep`` characters)."""
        if token in self.ids or not self.ids:
            return text
        s, n = tail + text, len(tail)
        for i in reversed([m.end() - 1 for m in self._words.finditer(s) if m.end() > n]):
            s = s[:i] + DATA + s[i:]
        return s[n:]


class StreamDecoder:
    """Incremental detokenizer: ``feed`` returns the text completed by a token (a multi-byte character split over
    byte tokens appears once its last byte arrives; ``pending``: its bytes so far), with ``marks``: marked (``Marks``)."""

    def __init__(self, tokenizer: Detokenizer, *, marks: Marks | None = None):
        self.tokenizer = tokenizer
        self.marks = marks
        self.pending = b""
        self._tail = ""  # (the marked text's last characters)

    def feed(self, token: int) -> str:
        data = self.pending + self.tokenizer.decode_bytes([token])
        try:
            text = data.decode("utf-8")
            self.pending = b""
        except UnicodeDecodeError as e:
            text = data[:e.start].decode("utf-8", errors="replace")
            self.pending = data[e.start:]
            if len(self.pending) > 4:  # not an incomplete character: invalid bytes
                text += self.pending.decode("utf-8", errors="replace")
                self.pending = b""
        if self.marks is not None and text:
            text = self.marks.mark(self._tail, token, text)
            self._tail = (self._tail + text)[-self.marks.keep:] if self.marks.keep else ""
        return text
