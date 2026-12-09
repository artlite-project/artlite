"""bfp16ebs8 on the host: conversions and the activation panel layout.

A bfp16ebs8 block is 8 values with one shared exponent byte E and 8 int8
mantissas m: value = m * 2^(E - 133), stored as 9 bytes [E, m0..m7] (the AIE2P
block convention; ``sizeof(bfp16ebs8) == 9`` on the device too).

``blocks`` rounds to nearest even like the kernels' ``to_vector<bfp16ebs8>()``
after ``set_rounding(conv_even)``.

Activation panels (GEMM A / C between prefill ops): ``[rows / 8][cols / 8][8 x 9 B]``,
each panel = 8 rows x 8 columns, one block per row.
"""

import numpy as np
from ml_dtypes import bfloat16

from .. import _native

PANEL_BYTES = 72  # an activation panel: 8 blocks of 9 B
PANEL_ELEMS = PANEL_BYTES // 2  # (bf16 elements, as the designs' types count them)


def panel_elems(values: int) -> int:
    """bf16 elements of the panels of ``values`` values (9 B per 8 values)."""
    return values * 9 // 16


def blocks(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float (..., 8) -> (exponent bytes (...,), int8 mantissas (..., 8)), round to nearest even.
    As the hardware: a positive maximum that rounds up to 128 raises the exponent, a negative
    one stays at -128; an all-zero block has exponent byte 0."""
    x = np.ascontiguousarray(w, np.float32)
    amax = np.abs(x).max(-1)
    e = np.frexp(np.maximum(amax, np.float32(2.0 ** -120)))[1] - 1  # floor(log2(amax))
    s = np.ascontiguousarray((133 - e) << 23, np.int32).view(np.float32)[..., None]  # 2^(6 - e)
    m = np.round(x * s)
    over = m.max(-1) > 127  # a positive maximum rounded up to 128
    m = np.where(over[..., None], np.round(x * (s * np.float32(0.5))), m)
    e = np.where(amax == 0, -127, e + over)  # an all-zero block has exponent byte 0
    return np.clip(e + 127, 0, 255).astype(np.uint8), m.astype(np.int8)


def block_bytes(x: np.ndarray) -> np.ndarray:
    """float (..., 8) -> bfp16ebs8 blocks (..., 9) uint8 [E, m0 .. m7] (``blocks``)."""
    e, m = blocks(x)
    out = np.empty((*e.shape, 9), np.uint8)
    out[..., 0] = e
    out[..., 1:] = m.view(np.uint8)
    return out


def block_values(b: np.ndarray) -> np.ndarray:
    """bfp16ebs8 blocks (..., 9) uint8 -> their values (..., 8) float32."""
    return b[..., 1:].view(np.int8).astype(np.float32) * np.ldexp(np.float32(1), b[..., 0].astype(np.int32) - 133)[..., None]


def values(w: np.ndarray) -> np.ndarray:
    """float (..., 8k) rounded to bfp16ebs8 blocks along the last axis (float32 values)."""
    e, m = blocks(np.asarray(w, np.float32).reshape(*w.shape[:-1], -1, 8))
    return (m * np.ldexp(np.float32(1.0), e.astype(np.int32) - 133)[..., None]).reshape(w.shape)


def to_panels(x: np.ndarray) -> np.ndarray:
    """(rows, cols) -> activation panels [rows / 8][cols / 8][8 x 9 B] (round to nearest even)
    as a bf16-typed byte buffer."""
    r, c = x.shape
    b = block_bytes(np.asarray(x, np.float32).reshape(r // 8, 8, c // 8, 8).transpose(0, 2, 1, 3))
    return np.ascontiguousarray(b).reshape(-1).view(bfloat16)


def pack_panels(x: np.ndarray, out: np.ndarray, *, bf16: bool = False) -> None:
    """``to_panels`` of x (rows, cols; cols a multiple of 16) into out (bytes) in C++ (AVX-512, bit for bit), only x's
    rows' blocks written (a last group's other rows keep theirs); ``bf16``: x's values rounded to bf16 first."""
    _native.row_panels(np.ascontiguousarray(x, np.float32), out, bf16)


def from_panels(b: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Activation panels -> (rows, cols) float32."""
    val = block_values(np.ascontiguousarray(b).view(np.uint8).reshape(rows // 8, cols // 8, 8, 9))
    return np.ascontiguousarray(val.transpose(0, 2, 1, 3)).reshape(rows, cols)
