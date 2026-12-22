"""MOSS-Image's time conditioning on the host: the DiT's modulations of a run's timesteps, computed once per image
(``Modulation``), as the official ``MOSSImageTransformer.forward`` computes them per forward.

- The timestep's sinusoid: ``cat(cos, sin)`` of ``t 10000^(-i / 128)`` in float64, then fp32 (``embedding``; equal to
  the official's bit for bit at every timestep of the training grid).
- The time MLP (``time_embedding``: Linear 256 -> dim, SiLU, Linear dim -> dim) and the two modulation Linears
  (``shared_block_modulation``: dim -> 6 dim, one for all blocks; ``video_head_modulation``: dim -> 2 dim) at the
  official's bf16 rounding points: each Linear's operands bf16, its sum fp32 plus the bias, the output rounded to bf16;
  SiLU in fp32, then bf16. torch sums in another order, so about 0.1% of the values differ from its by a bf16 rounding
  step (tests/moss_image/test_modulation.py bounds them).

The block modulation's six rows are ``shift_a, scale_a, gate_a, shift_f, scale_f, gate_f`` (the attention's and the
feed-forward's), the head's ``shift, scale``.
"""

from collections.abc import Mapping, Sequence

import ml_dtypes
import numpy as np

from artlite import lora
from artlite.gguf_model import GGUFFile, QTensor

FREQ_BASE = 10000.0
NAMES = ("time_embedding.", "shared_block_modulation.", "video_head_modulation.")  # (its tensors)
ROWS = 2048  # (a Linear's output rows per chunk: its weights converted to fp32 a chunk at a time)


def bf16(x: np.ndarray) -> np.ndarray:
    """fp32 values rounded to bf16 (to nearest, ties to even), as fp32."""
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def embedding(timesteps: np.ndarray, width: int = 256) -> np.ndarray:
    """The timesteps' sinusoids (S, width) fp32: ``cat(cos(t f), sin(t f))``, f = 10000^(-i / (width / 2)), float64."""
    half = width // 2
    phase = np.asarray(timesteps, np.float32).astype(np.float64)[:, None] * np.power(
        FREQ_BASE, -np.arange(half, dtype=np.float64) / half)
    return np.concatenate([np.cos(phase), np.sin(phase)], -1).astype(np.float32)


class Modulation:
    """The DiT's time conditioning from its checkpoint (the ``moss_image`` virtual GGUF of ``transformer/``):
    ``self(timesteps)`` -> the blocks' modulation (S, 6, dim) and the head's (S, 2, dim), fp32 (bf16 values).
    ``changes``: LoRAs' changes of its tensors (``artlite.lora``; in fp32)."""

    def __init__(self, gguf: GGUFFile, changes: Mapping[str, Sequence[lora.Change]] | None = None):
        self.gguf = gguf
        self.changes = {n: c for n, c in (changes or {}).items() if n.startswith(NAMES)}
        self.width = int(gguf.meta["moss_image.time_embedding_length"])

    def linear(self, x: np.ndarray, name: str) -> np.ndarray:
        """``name``'s Linear of bf16 operands x (S, K) fp32, the output rounded to bf16."""
        w = self.gguf.tensor(f"{name}.weight")
        bias = self.gguf.tensor(f"{name}.bias").dequantize().reshape(-1)
        bias = lora.apply(bias, self.changes.get(f"{name}.bias", ()))
        changes = self.changes.get(f"{name}.weight", ())
        out = np.empty((x.shape[0], w.rows), np.float32)
        for r in range(0, w.rows, ROWS):
            rows = lora.apply(_rows(w, r, r + ROWS), [c.rows(r, min(r + ROWS, w.rows)) for c in changes])
            out[:, r:r + ROWS] = x @ rows.T
        return bf16(out + bias)

    def time(self, timesteps: np.ndarray) -> np.ndarray:
        """The time MLP's output (S, dim) fp32 (bf16 values)."""
        h = self.linear(bf16(embedding(timesteps, self.width)), "time_embedding.0")
        h = bf16(h / (np.float32(1) + np.exp(-h)))
        return self.linear(h, "time_embedding.2")

    def __call__(self, timesteps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = self.time(timesteps)
        blocks = self.linear(t, "shared_block_modulation")
        head = self.linear(t, "video_head_modulation")
        return blocks.reshape(len(t), 6, -1), head.reshape(len(t), 2, -1)


def _rows(w: QTensor, r0: int, r1: int) -> np.ndarray:
    """Rows r0 .. r1 of a BF16 matrix (a ``QTensor``) as fp32."""
    raw = np.asarray(w.raw)[r0:r1]
    if raw.dtype != np.uint16:
        raise NotImplementedError(f"{w.name}: {w.qtype} (a bf16 checkpoint's tensor expected)")
    return (raw.astype(np.uint32) << 16).view(np.float32)
