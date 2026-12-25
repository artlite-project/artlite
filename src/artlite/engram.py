"""Qwen4's n-gram embeddings (Engram; llama.cpp's PLE, ``model_config.EngramConfig``) on the host: a position's rows of
its n-gram heads' hashes (``Engram.rows``: the native hash of a window of tokens), gathered from the table
``per_layer_token_embd`` in the model's mapped file and decoded to bf16 (``Engram.embed``: what the layer's key and
value projections read, the activations llama.cpp's CPU rounds to bf16 for their BF16 weights too).

The table (unsloth's: 160M rows of 128 IQ4_NL values, 11.5 GB, the second of the model's files) is never copied: the
rows are read from the file (``_native.FileReads.read_rows``: each thread's rows' pages asked for at once first), then
decoded (the native gather: AVX-512 IQ4_NL, the other types through the row dequantization). Linux preads them: a
4096-token prompt chunk's 65536 rows from a cold SSD in ~0.26 s, ~10 ms from the file cache, a decode step's 16 in ~20
us. Windows copies them from a view of the file: such a chunk's ``embed`` in ~0.27 s cold, ~90 ms from the file cache
(1.5 s and 0.3 s with an overlapped ``ReadFile`` per row; measured on Krackan Point, Windows 11, with a table of Q8_0
rows). None of the table's pages stay in the process (Windows takes the view's out of the working set after each call):
left there, a prompt's rows are resident memory (on Linux, read through a mapping: 1.2 GB after an 8K prompt, 2.3 GiB
after a 1K one with the table in the file cache, the faults mapping the pages around each row).

A position's window is the ``ngram - 1`` tokens before it in its sequence (``before``: fewer at the sequence's start;
an image position's token is ``EngramConfig.image``)."""

from collections.abc import Iterable, Sequence

import numpy as np
from ml_dtypes import bfloat16

from . import _native
from ._native import Error
from .gguf_model import GGUFFile
from .model_config import EngramConfig

TABLE = "per_layer_token_embd.weight"
READ_THREADS = 8  # (the rows' reads: a cold chunk's 65536 rows as fast on 8 threads as on 16)


class Engram:
    """A model's n-gram table and hash (``cfg``) over its mapped file ``gguf``."""

    def __init__(self, gguf: GGUFFile, cfg: EngramConfig):
        if "per_layer_token_embd.scale" in gguf:
            raise NotImplementedError(f"{gguf.path}: an n-gram table with a scale (FP8 rows)")
        t = gguf.tensor(TABLE)
        if t.cols != cfg.dim or t.rows < max(o + n for o, n in zip(cfg.offsets, cfg.sizes, strict=True)):
            raise ValueError(f"{gguf.path}: {TABLE} ({t.rows}, {t.cols}) holds no rows of {cfg.dim} for the hash's "
                             "heads")
        self.gguf, self.cfg, self.qtype = gguf, cfg, t.qtype
        self.table = t.raw if t.raw.dtype == np.uint8 else t.raw.view(np.uint8)  # (the mapping's view: never read here)
        self._hash = (np.asarray(cfg.multipliers, np.uint64), np.asarray(cfg.offsets, np.uint32),
                      np.asarray(cfg.sizes, np.uint32))
        self._reads = _native.FileReads([p for p, _ in gguf.files], False, READ_THREADS)
        self._at = gguf.location(TABLE)

    @property
    def width(self) -> int:
        """A position's values: heads x dim."""
        return self.cfg.heads * self.cfg.dim

    def window(self, before: Sequence[int], ids: Iterable[int]) -> tuple[int, ...]:
        """The window after ``ids`` follow ``before``: the last ``ngram - 1`` of them, () where ngram is 1."""
        k = self.cfg.ngram - 1
        return (*before, *map(int, ids))[-k:] if k else ()

    def rows(self, tokens: Sequence[int] | np.ndarray, before: Sequence[int] = ()) -> np.ndarray:
        """(n, heads) int32: the table rows of the positions of ``tokens``, after ``before`` (the sequence's tokens
        before them, its last ``ngram - 1`` read; fewer: the sequence starts there)."""
        c = self.cfg
        k = c.ngram - 1
        prev = list(before)[-k:] if k else []
        window = np.concatenate([np.full(k - len(prev), -1, np.int32), np.asarray(prev, np.int32),
                                 np.asarray(tokens, np.int32)])
        out = np.empty((len(window) - k, c.heads), np.int32)
        _native.engram_rows(window, c.ngram, c.heads_per_ngram, c.eos, *self._hash, out)
        return out

    def embed(self, tokens: Sequence[int] | np.ndarray, before: Sequence[int] = ()) -> np.ndarray:
        """(n, heads x dim): the positions' rows (``rows``) decoded, head after head, as bf16."""
        rows = self.rows(tokens, before).reshape(-1)
        return self.gather(rows).reshape(-1, self.width)

    def gather(self, rows: np.ndarray) -> np.ndarray:
        """(len(rows), dim): table rows read from the file and decoded to bf16."""
        rows = np.ascontiguousarray(rows, np.int32)
        n, width = self.table.shape
        if len(rows) and (rows.min() < 0 or rows.max() >= n):
            raise Error(f"{TABLE}: row {int(rows.max()) if rows.max() >= n else int(rows.min())} of a table of {n}")
        raw = np.empty((len(rows), width), np.uint8)
        self._reads.read_rows(self._at[0], self._at[1], width, rows, raw)
        out = np.empty((len(rows), self.cfg.dim), bfloat16)
        _native.engram_gather(self.qtype, raw, np.arange(len(rows), dtype=np.int32), out.view(np.uint16))
        return out
