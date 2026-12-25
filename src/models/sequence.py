"""A prompt of token ids and embedding rows with M-RoPE positions (images in a qwen35 language model).

``Sequence``: per token its id (``MEDIA`` where only an embedding row stands: an image's patches), whether it takes a
given embedding row instead of its id's (``given``; the rows in ``rows``, in order) and its position (T, H, W) relative
to the sequence's start; ``next``: the position of the text after it. Text from position 0 has the positions of its
indices; an image's take fewer positions than tokens (``models.minicpmv.host``, ``models.qwen3vl.host``). Sequences
concatenate (``+``, a list of token ids as text; many at once: ``join``) and slice like lists (a slice's positions relative to its first
token's T, so that the slices of a sequence run one after another as the whole), so the model's prompt path runs them
in chunks and steps as token lists (``embedding_rows``: a chunk's or a step's inputs). ``splice``: a text's tokens
with sequences where it has a marker; ``load_image``: an
image file as the vision encoders take it (``data_bytes``: a data URL's).
"""

from __future__ import annotations

import base64
import io
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
from PIL import Image, ImageOps

MEDIA = -1  # the id of a token that only an embedding row stands for


@dataclass(frozen=True)
class Sequence:
    ids: np.ndarray  # (n,) int64
    given: np.ndarray  # (n,) bool
    rows: np.ndarray  # (given.sum(), hidden) float32
    pos: np.ndarray  # (n, 3) int64
    next: int

    @classmethod
    def text(cls, ids: list[int] | np.ndarray, hidden: int = 0) -> Sequence:
        n = len(ids)
        return cls(np.asarray(ids, np.int64).reshape(n), np.zeros(n, bool), np.zeros((0, hidden), np.float32),
                   np.repeat(np.arange(n, dtype=np.int64)[:, None], 3, 1), n)

    @classmethod
    def media(cls, rows: np.ndarray, pos: np.ndarray | None = None, next: int | None = None) -> Sequence:
        """The tokens of embedding rows alone (an image's, a clip's): ``rows`` (n, hidden), their positions ``pos`` (n, 3)
        and the position after them ``next`` (default: a position each, from 0)."""
        n = rows.shape[0]
        if pos is None:
            pos = np.repeat(np.arange(n, dtype=np.int64)[:, None], 3, 1)
        return cls(np.full(n, MEDIA, np.int64), np.ones(n, bool), np.ascontiguousarray(rows, np.float32), pos,
                   n if next is None else next)

    def __len__(self) -> int:
        return len(self.ids)

    @overload
    def __getitem__(self, i: int) -> int: ...

    @overload
    def __getitem__(self, i: slice) -> Sequence: ...

    def __getitem__(self, i: int | slice) -> int | Sequence:
        if not isinstance(i, slice):
            return int(self.ids[i])
        a, b, step = i.indices(len(self))
        assert step == 1, "contiguous slices"
        b = max(a, b)
        at = lambda k: int(self.pos[k, 0]) if k < len(self) else self.next
        r0, g, base = int(self.given[:a].sum()), self.given[a:b], at(a)
        return Sequence(self.ids[a:b], g, self.rows[r0:r0 + int(g.sum())], self.pos[a:b] - base, at(b) - base)

    def __add__(self, other: Sequence | list[int]) -> Sequence:
        o = other if isinstance(other, Sequence) else Sequence.text(other, self.rows.shape[1])
        hidden = max(self.rows.shape[1], o.rows.shape[1])
        rows = [r.reshape(-1, hidden) if r.size else np.zeros((0, hidden), np.float32) for r in (self.rows, o.rows)]
        return Sequence(np.concatenate([self.ids, o.ids]), np.concatenate([self.given, o.given]),
                        np.concatenate(rows), np.concatenate([self.pos, o.pos + self.next]), self.next + o.next)

    def __radd__(self, other: list[int]) -> Sequence:
        return Sequence.text(other, self.rows.shape[1]) + self

    @classmethod
    def join(cls, parts: list[Sequence | list[int]]) -> Sequence:
        """The parts one after another (lists of token ids as text): ``+`` over them, each array copied once."""
        ps = [p if isinstance(p, Sequence) else Sequence.text(p) for p in parts]
        hidden = max(p.rows.shape[1] for p in ps)
        at = np.cumsum([0] + [p.next for p in ps])
        return cls(np.concatenate([p.ids for p in ps]), np.concatenate([p.given for p in ps]),
                   np.concatenate([p.rows.reshape(-1, hidden) if p.rows.size else np.zeros((0, hidden), np.float32)
                                   for p in ps]),
                   np.concatenate([p.pos + a for p, a in zip(ps, at, strict=False)]), int(at[-1]))

    def cache_keys(self) -> list[int | bytes]:
        """Per token what a prompt cache compares: its id, or its given row's bytes (an image's tokens: their ids are
        alike)."""
        rows = iter(self.rows)
        return [next(rows).tobytes() if g else int(t) for t, g in zip(self.ids, self.given, strict=True)]


def token_ids(tokens: list[int] | np.ndarray | Sequence) -> list[int] | np.ndarray:
    """A prompt's token ids: a ``Sequence``'s (``MEDIA`` where an embedding row stands for the token), or the ids given."""
    return tokens.ids if isinstance(tokens, Sequence) else tokens


def embedding_rows(gguf: Any, tokens: list[int] | np.ndarray | Sequence, hidden: int) -> np.ndarray:
    """The tokens' embedding rows (n, hidden) float32: their ids' rows of the model file's ``token_embd.weight``, a
    ``Sequence``'s given rows where it has them."""
    if not isinstance(tokens, Sequence):
        return gguf.rows("token_embd.weight", tokens)
    x = np.empty((len(tokens), hidden), np.float32)
    t = ~tokens.given
    if t.any():
        x[t] = gguf.rows("token_embd.weight", tokens.ids[t])
    if tokens.given.any():
        x[tokens.given] = tokens.rows
    return x


def splice(text: str, marker: str, items: list[Sequence], encode: Callable[[str], list[int]]) -> list[int] | Sequence:
    """A text's tokens with ``items`` where it has ``marker`` (one each, in order): the pieces between the markers
    tokenized one by one (llama.cpp's mtmd); without items the text's ids (its markers stay text)."""
    if not items:
        return encode(text)
    parts = text.split(marker)
    if len(parts) != len(items) + 1:
        raise ValueError(f"{len(items)} item(s) for {len(parts) - 1} place(s) in the text")
    return Sequence.join([encode(parts[0])] + [x for item, tail in zip(items, parts[1:], strict=True)
                                               for x in (item, encode(tail))])


def splice_media(text: str, items: dict[str, list[Sequence]], encode: Callable[[str], list[int]]) -> list[int] | Sequence:
    """``splice`` of several markers: each occurrence of a marker of ``items`` (marker -> its sequences, in order) becomes
    its next sequence, in the text's order (a message's images and audio clips)."""
    items = {m: list(v) for m, v in items.items() if v}
    if len(items) <= 1:
        (m, v), = items.items() if items else (("", []),)
        return splice(text, m, v, encode) if v else encode(text)
    found = sorted((i, m) for m in items for i in _finds(text, m))
    for m, v in items.items():
        if len(v) != sum(1 for _, m2 in found if m2 == m):
            raise ValueError(f"{len(v)} item(s) for {sum(1 for _, m2 in found if m2 == m)} place(s) of {m} in the text")
    seq, at, nxt = [], 0, dict.fromkeys(items, 0)
    for i, m in found:
        seq += [encode(text[at:i]), items[m][nxt[m]]]
        nxt[m] += 1
        at = i + len(m)
    return Sequence.join(seq + [encode(text[at:])])


def _finds(text: str, marker: str) -> list[int]:
    out, i = [], text.find(marker)
    while i >= 0:
        out.append(i)
        i = text.find(marker, i + len(marker))
    return out


def load_image(src: str | bytes) -> Image.Image:
    """An image file (a path or its bytes) as RGB, turned upright by its EXIF orientation (transformers'
    ``load_image``; an alpha channel dropped; a JPEG's pixels within 3 levels of llama.cpp's stb_image)."""
    with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def data_bytes(url: str) -> bytes:
    """The bytes of a data URL (``data:<type>[;base64],<data>``: base64 or percent-encoded); ValueError: no data, or
    data that does not decode."""
    head, sep, data = url.partition(",")
    if not sep or not head.startswith("data:"):
        raise ValueError("not a data URL")
    try:
        return base64.b64decode(data, validate=True) if head.endswith(";base64") else urllib.parse.unquote_to_bytes(data)
    except ValueError:
        raise ValueError("a data URL's base64 data does not decode") from None
