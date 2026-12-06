"""Qwen4's n-gram embeddings (Engram; llama.cpp's PLE, ``model_config.EngramConfig``) on the host: a position's rows of
its n-gram heads' hashes (``Engram.rows``: the native hash of a window of tokens), gathered from the table
``per_layer_token_embd`` in the model's mapped file and decoded to bf16 (``Engram.embed``: what the layer's key and
value projections read, the activations llama.cpp's CPU rounds to bf16 for their BF16 weights too).

The table (unsloth's: 160M rows of 128 IQ4_NL values, 11.5 GB, the second of the model's files) is never copied: the
rows are read from the mapping, their pages asked for at once first (``prefetch``: the reads issued together; a decode
step's 16 rows from a cold SSD in 0.24 ms against 1.8 ms faulted one by one, 0.02 ms in the file cache; a 4096-token
prompt chunk's 65536 in 0.32 s, 0.02 s cached), then decoded (the native gather: AVX-512 IQ4_NL, the other types through
the row dequantization).

A position's window is the ``ngram - 1`` tokens before it in its sequence (``before``: fewer at the sequence's start;
an image position's token is ``EngramConfig.image``)."""

from collections.abc import Sequence

import numpy as np
from ml_dtypes import bfloat16

from . import _native
from .gguf_model import GGUFFile
from .model_config import EngramConfig

TABLE = "per_layer_token_embd.weight"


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
        self.table = t.raw if t.raw.dtype == np.uint8 else t.raw.view(np.uint8)
        self._hash = (np.asarray(cfg.multipliers, np.uint64), np.asarray(cfg.offsets, np.uint32),
                      np.asarray(cfg.sizes, np.uint32))

    @property
    def width(self) -> int:
        """A position's values: heads x dim."""
        return self.cfg.heads * self.cfg.dim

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

    def embed(self, tokens: Sequence[int] | np.ndarray, before: Sequence[int] = (), *, f32: bool = False,
              threads: int = 0) -> np.ndarray:
        """(n, heads x dim): the positions' rows (``rows``) decoded, head after head, as bf16 (``f32``: fp32, the
        table's values)."""
        rows = self.rows(tokens, before).reshape(-1)
        return self.gather(rows, f32=f32, threads=threads).reshape(-1, self.width)

    def gather(self, rows: np.ndarray, *, f32: bool = False, threads: int = 0) -> np.ndarray:
        """(len(rows), dim): table rows decoded (bf16, or fp32), their pages asked for at once first."""
        rows = np.ascontiguousarray(rows, np.int32)
        self.prefetch(rows)
        out = np.empty((len(rows), self.cfg.dim), np.float32 if f32 else bfloat16)
        _native.engram_gather(self.qtype, self.table, rows, out if f32 else out.view(np.uint16), threads)
        return out

    def prefetch(self, rows: np.ndarray) -> None:
        """Ask for the pages of table rows at once (``GGUFFile``'s row prefetch: the reads issued together)."""
        self.gguf._prefetch(TABLE, self.table.strides[0], rows, self.table.shape[1])
