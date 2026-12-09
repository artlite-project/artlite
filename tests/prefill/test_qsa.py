"""``prefill.qsa.QsaPoolOperator`` (Qwen4's pooled index keys in a prefill) on random raw keys in G's "ik" rows, from a
chunk at p0 (its rotations: the prep's table rows, QA_CS): the raw rows exact, the records' keys within 1.1 x the
bfp16 rounding of the exact pooled keys (fp64 of the same bf16 keys, the same table); with ``records``, the records
in a layer's KEYS from p0's on (QA_REC), the others untouched."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.operators import FusedOperator, bfp16
from artlite.operators.design import COLS
from artlite.prefill import attn256 as AP
from artlite.prefill.qsa import QsaPoolOperator

from ..model_files import require
from ..numerics import rel

MAX_POS = 2048


@pytest.mark.parametrize("T, records", [(64, 0), (256, 0), (1024, 48)])
def test_pool(T: int, records: int) -> None:
    path = qwen4_gguf()
    require(path)
    cfg = QwenConfig.from_gguf(GGUFFile(path))
    pitch, ik_off, d, p0 = 1216, 1200, 128, 96
    op = QsaPoolOperator(T=T, pitch=pitch, ik_off=ik_off, cs_positions=MAX_POS, records=records,
                         eps=cfg.rms_norm_eps)
    fused = FusedOperator(name="qsa_pool", runlist=[(op, "G", "CS", "W", "REC", "RAW")], input_args=["G", "CS", "W"],
                          output_args=["REC", "RAW"]).compile()
    cs = AP.cs_table(cfg, MAX_POS)
    fused.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
    rng = np.random.default_rng(T)
    w = (rng.random(d) + 0.5).astype(np.float32)
    fused.get_buffer("W").view(np.uint8)[:] = w.view(np.uint8)
    keys = (rng.standard_normal((T, d)) * np.exp2(rng.integers(-3, 4, (T, 1)))).astype(bfloat16)
    G = np.full((T, COLS * pitch), np.nan, bfloat16)
    for c in range(COLS):
        G[:, c * pitch + ik_off + np.arange(d // COLS)] = keys[:, d // COLS * c:d // COLS * (c + 1)]
    fused.get_buffer("G")[:] = G.reshape(-1)
    fused.get_buffer("REC").view(np.uint8)[:] = 0x5A
    fused.sync_inputs()
    fused.set_params(op.params(p0))
    fused()
    fused.sync_outputs()
    assert np.array_equal(fused.get_buffer("RAW").view(np.uint16).reshape(T, d), keys.view(np.uint16))
    n = T // 4
    rec = fused.get_buffer("REC").view(np.uint8).reshape(-1, op.rec_bytes)
    if records:  # (the chunk's records from p0's on; the others as they were)
        r0 = p0 // 32
        assert (np.delete(rec, np.arange(r0, r0 + n // 8), 0) == 0x5A).all()
        rec = rec[r0:r0 + n // 8]
    got = bfp16.block_values(rec.reshape(n // 8, d // 8, 8, 9))
    got = got.transpose(0, 2, 1, 3).reshape(n, d)  # ([record][key] = block, [d-block][8])
    s = keys.astype(np.float64).reshape(n, 4, d).sum(1)
    y = s / np.sqrt((s ** 2).mean(-1, keepdims=True) + 16 * cfg.rms_norm_eps) * w
    rows = cs[p0 + 4 * np.arange(n)].astype(np.float64)
    c_, s_ = rows[:, :32], rows[:, 32:64]
    a, b = y[:, :32].copy(), y[:, 32:64].copy()
    y[:, :32], y[:, 32:64] = a * c_ - b * s_, a * s_ + b * c_
    floor = rel(bfp16.values(y.astype(np.float32)), y)
    assert rel(got, y) < 1.1 * floor, (rel(got, y), floor)
