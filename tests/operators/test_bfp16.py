"""The activation panels' native packer (``operators.bfp16.pack_panels``) against ``to_panels``, bit for bit (no NPU)."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.operators import bfp16


@pytest.mark.parametrize("bf16", [False, True], ids=["f32", "bf16"])
@pytest.mark.parametrize("T", [8, 21])
def test_pack_panels(T: int, bf16: bool) -> None:
    rng = np.random.default_rng(T)
    x = (rng.standard_normal((T, 2048)) * np.exp2(rng.integers(-20, 20, (T, 1)))).astype(np.float32)
    x[:, 64:72] = 0  # (an all-zero block)
    x[:, 80] = 1e-30  # (a tiny block maximum)
    x[:, 88:96] = np.float32(127.9)  # (a maximum that rounds up to 128)
    out = np.full((T + 7) // 8 * 2048 // 8 * 72, 0xAB, np.uint8)
    bfp16.pack_panels(x, out, bf16=bf16)
    rows = -(-T // 8) * 8
    ref = np.zeros((rows, 2048), np.float32)
    ref[:T] = x.astype(bfloat16).astype(np.float32) if bf16 else x
    want = bfp16.to_panels(ref).view(np.uint8).reshape(rows // 8, 256, 8, 9)
    got = out.reshape(rows // 8, 256, 8, 9)
    assert np.array_equal(got[:, :, :T % 8 or 8][-1:], want[:, :, :T % 8 or 8][-1:])
    assert np.array_equal(got[:T // 8], want[:T // 8])
    assert (got[-1:, :, T % 8:] == 0xAB).all() if T % 8 else True
