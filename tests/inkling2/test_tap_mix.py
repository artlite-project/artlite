"""The DSpark drafter's mixes of a prompt chunk's taps on the host (``_native.tap_mix``,
``models.inkling2.prefill.InklingPrefill._mix_taps``) against numpy's arithmetic, bit for bit."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite import _native

EPS = 1e-6


def _numpy(x: np.ndarray, states: np.ndarray, norm: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mixes (L, n, H) bf16 words and the normed last state (n, H) fp32 (``_native.tap_mix``'s)."""
    x = x.view(bfloat16).astype(np.float32)
    fin = x * (1 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)) * norm
    out = []
    for a in alpha:
        m = a[-1] * fin
        for j, s in enumerate(states):
            m += a[j] * s
        out.append(m.astype(bfloat16).view(np.uint16))
    return np.stack(out), fin


def _aligned(shape: tuple[int, ...]) -> np.ndarray:
    """uint16 at a 64-byte boundary."""
    raw = np.zeros(2 * int(np.prod(shape)) + 64, np.uint8)
    o = -raw.ctypes.data % 64
    return raw[o:o + 2 * int(np.prod(shape))].view(np.uint16).reshape(shape)


@pytest.mark.parametrize("n,H,threads", [(1, 96, 0), (7, 256, 1), (300, 2304, 0), (2049, 1184, 3)])
def test_tap_mix(n: int, H: int, threads: int) -> None:
    """Random rows of values of many magnitudes (the norm's pairwise sum) and the last state's zero row."""
    rng = np.random.default_rng(n + H)

    def values(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape) * 2.0 ** rng.integers(-12, 12, shape)).astype(np.float32)

    x = values((n, H)).astype(bfloat16).view(np.uint16)
    x[0] = 0
    states = [values((n, H)) for _ in range(3)]
    norm = values((H,))
    alpha = np.abs(values((3, 4)))
    rows = np.array([n // 2, 0, n - 1, n - 1], np.int64)  # (in any order, one twice)
    out, kept = _aligned((3, n + 5, H)), np.empty((len(rows), 4, H), np.float32)
    _native.tap_mix(x, states, norm, EPS, alpha, out, rows, kept, threads=threads)
    want, fin = _numpy(x, np.stack(states), norm, alpha)
    assert np.array_equal(out[:, :n], want)
    assert not out[:, n:].any()  # (the rows past n keep theirs)
    taps = np.concatenate([np.stack(states), fin[None]])
    assert np.array_equal(kept, taps[:, rows].transpose(1, 0, 2))


def test_tap_mix_rounding() -> None:
    """The bf16 rounding on ties, subnormals and the largest values: numpy's."""
    bits = np.concatenate([np.arange(0, 1 << 16, dtype=np.uint32) << 16 | low for low in (0x7fff, 0x8000, 0x8001)])
    bits = bits[(bits & 0x7f800000) != 0x7f800000]  # (finite)
    state = np.resize(bits.view(np.float32), (-(-bits.size // 64), 64))
    n = len(state)
    x = np.zeros((n, 64), np.uint16)
    out, kept = _aligned((1, n, 64)), np.empty((0, 2, 64), np.float32)
    _native.tap_mix(x, [state], np.ones(64, np.float32), EPS, np.array([[1, 0]], np.float32), out,
                    np.empty(0, np.int64), kept)
    with np.errstate(over="ignore"):
        want = (state + np.float32(0)).astype(bfloat16).view(np.uint16)
    assert np.array_equal(out[0], want)
