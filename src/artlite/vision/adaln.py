"""A single-stream DiT's AdaLN on the host (MOSS-Image's blocks): the modulation folded into a norm's coefficients, the
gate's reference arithmetic, and the two forms the gate answers to.

MOSS-Image computes one `mod[6][dim]` per sample and timestep (``shared_block_modulation``), shared by every block
(``pipeline_moss_image.py``): a block's norm input is ``rms(x) * (1 + scale) + shift`` and each sub-block's output is
gated, ``x + sub(x) * gate``. Both are per-sample constants, so neither needs an activation-side op of its own:

- the norm's input modulation is folded into the coefficients the apply already takes: ``gamma * (1 + scale)`` for its
  per-channel gamma and ``shift`` for its beta (``core``'s apply is a full affine, ``z = (x a + b) s + t``, so a change
  of ``s`` and ``t`` is all it takes: ``Apply.gamma_beta`` carries them, fp32);
- the gate is ``Gemm.gate``: the pass's fp32 C tile times the pass's bf16 gate before the residual add
  (``core``'s ``_gate_f``, an exact bf16 product by ``al::mulc``).

This module is the host side of both: the fold, and the arithmetic in the order the kernels compute it, which a model's
CPU reference and its tests judge against plain fp32.
"""

from __future__ import annotations

import numpy as np
from ml_dtypes import bfloat16


def bf(x: np.ndarray) -> np.ndarray:
    """x rounded to bf16 (nearest even, as the kernels' ``conv_even``)."""
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


def split2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A value as bf16 hi + lo (``al::split2``: the kernels' ~16-bit fp32 pairs)."""
    hi = np.asarray(x, np.float32).astype(bfloat16)
    lo = (np.asarray(x, np.float32) - hi.astype(np.float32)).astype(bfloat16)
    return hi, lo


def fold(gamma: np.ndarray, beta: np.ndarray, scale: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A step's norm coefficients: ``gamma * (1 + scale)`` and ``beta + shift`` (fp32: an op's norm with a zero beta
    takes the shift alone). One multiply per channel per norm: 42 blocks of a DiT of dim 3072 fold in 258 048
    multiplies, and the two conditional branches of a classifier-free guidance share one timestep's modulation."""
    g = np.asarray(gamma, np.float32) * (1.0 + np.asarray(scale, np.float32).reshape(-1))
    b = np.asarray(beta, np.float32).reshape(-1) + np.asarray(shift, np.float32).reshape(-1)
    return g.astype(np.float32), b.astype(np.float32)


def apply(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, *, eps: float = 1e-6,
          mean_square: np.ndarray | None = None) -> np.ndarray:
    """The apply's arithmetic, bf16 out: ``(x a) * s + t`` with ``a = 1 / rms`` fp32, ``s`` and ``t`` the fp32
    coefficients split to bf16 hi + lo (``Apply.gamma_beta``'s slots), one rounding at the end. mean_square: the rms
    over a wider width than x (the apply reads the producer's record: a 3200-channel norm's halves share it)."""
    x = np.asarray(x, np.float32)
    ms = (x * x).mean(-1, keepdims=True) if mean_square is None else np.asarray(mean_square, np.float32).reshape(-1, 1)
    a = 1.0 / np.sqrt(ms + eps)
    v = x * a
    sh, sl = split2(gamma)
    th, tl = split2(beta)
    return bf(v * (sh.astype(np.float32) + sl.astype(np.float32)) + th.astype(np.float32) + tl.astype(np.float32))


def gate_values(gate: np.ndarray, *, tokens: int = 64) -> np.ndarray:
    """A pass's gate over a C tile's values in the order ``_gate_f`` walks: per 64-value block ([8 tokens][8 channels])
    its ``cb``'s 8 channels, over the tile's [rb][cb] blocks (the host packs the 80 channels, ``Gemm.gate_bytes``)."""
    per_block = np.tile(np.asarray(gate, np.float32).reshape(-1, 8), (1, 8)).reshape(-1)  # (640 per row block)
    return np.tile(per_block, tokens // 8)


def gate_res(gate: np.ndarray, delta: np.ndarray, res: np.ndarray) -> np.ndarray:
    """The gated residual epilogue, bf16 out: ``_gate_f`` (``al::mulc``, two products against an exact bf16) then the
    residual MAC of ``_res_f2b``, one rounding at the end. gate: per value, ``gate_values`` of a pass's 80 channels."""
    d = np.asarray(delta, np.float32)
    hi, lo = split2(d)
    g = np.asarray(gate, np.float32)
    return bf(hi.astype(np.float32) * g + lo.astype(np.float32) * g + np.asarray(res, np.float32))


def rope_angles(height: int, width: int, text_len: int, *, bands: int = 16, base: float = 1e4) -> np.ndarray:
    """The joint sequence's phases ((r, f, h, w) * ``bands`` each, 4 * bands of them): the video tokens (r 0, f the text
    length, h / w centred), then the text ones (r 0, f their index, h and w 0: only the f axis turns)."""
    b = 1.0 / (base ** (np.arange(bands, dtype=np.float64) / bands))
    h, w = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    img = np.stack([np.zeros_like(h), np.full_like(h, text_len), h, w], -1).reshape(-1, 4).astype(np.float64)
    img[:, 2] -= (height - 1) / 2
    img[:, 3] -= (width - 1) / 2
    txt = np.zeros((text_len, 4))
    txt[:, 1] = np.arange(text_len)
    return (np.concatenate((img, txt))[:, :, None] * b[None, None, :]).reshape(len(img) + text_len, 4 * bands)


def rope_rot(x: np.ndarray, angles: np.ndarray, *, rotated: int = 128) -> np.ndarray:
    """Rotate-half over the first ``rotated`` channels of each head (``pipeline_moss_image._rotate``): x cos +
    (-b, a) sin, one bf16 rounding. The DiT's head of 128 turns whole: 64 phases (4 axes of 16 bands) over the pairs
    (k, k + 64)."""
    x = np.asarray(x, np.float32).copy()
    half = rotated // 2
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    mid = (1,) * (x.ndim - 2)  # (a head axis between the tokens and the dims)
    cos = np.concatenate((cos, cos), -1).reshape(len(cos), *mid, rotated)
    sin = np.concatenate((sin, sin), -1).reshape(len(sin), *mid, rotated)
    a, b = x[..., :half], x[..., half:rotated]
    x[..., :rotated] = x[..., :rotated] * cos + np.concatenate((-b, a), -1) * sin
    return bf(x)


def head_rms(x: np.ndarray, gamma: np.ndarray, *, eps: float = 1e-5) -> np.ndarray:
    """A q / k head's RMSNorm over its whole width (the DiT's per-head norm), bf16 out: (x / rms) * gamma."""
    x = np.asarray(x, np.float32)
    a = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return bf(bf(x * a) * np.asarray(gamma, np.float32).ravel()[: x.shape[-1]])
