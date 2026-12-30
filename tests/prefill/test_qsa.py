"""``prefill.qsa``'s operators (Qwen4's QSA in a prefill) on random inputs:

- ``QsaPoolOperator`` (the pooled index keys) on random raw keys in G's "ik" rows, from a chunk at p0 (its rotations:
  the prep's table rows, QA_CS): the raw rows exact, the records' keys within 1.1 x the bfp16 rounding of the exact
  pooled keys (fp64 of the same bf16 keys, the same table); with ``records``, the records in a layer's KEYS from p0's
  on (QA_REC), the others untouched;
- ``QsaPrepOperator`` (the index queries as Q panels) within 1.1 x the bfp16 rounding of the exact normed and rotated
  queries;
- ``QsaScoreOperator`` (the blocks' 16-bit keys): against the keys of the fp64 scores of the same bfp16 queries and
  records (the cores accumulate in fp32), the objects past the last one of the chunk's blocks untouched;
- ``QsaSelectOperator`` (the blocks each query attends) exact: the top of its complete blocks by key (ties: the first
  ones) and every block from them on, in the windows of the chunk's blocks (the others untouched), in L1 and in the
  long form, with arguments for more positions than the chunk's (a library's).

Each also with ``t_param`` (its loops' counts from the chunk's T, ``CHUNK_T``), whose sizes share one device
(``test_shared_devices``, host only)."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.operators import FusedOperator, bfp16
from artlite.operators.design import COLS
from artlite.operators.fused.design import without_sequences
from artlite.prefill import attn256 as AP
from artlite.prefill.chunks import CHUNK_T
from artlite.prefill.qsa import (
    KW,
    WINDOW,
    QsaPoolOperator,
    QsaPrepOperator,
    QsaScoreOperator,
    QsaSelectOperator,
)

from ..model_files import require
from ..numerics import rel, to_panels

MAX_POS = 2048


@pytest.mark.parametrize("T, records, shared", [(64, 0, False), (256, 0, False), (1024, 48, False), (256, 0, True)])
def test_pool(T: int, records: int, shared: bool) -> None:
    path = qwen4_gguf()
    require(path)
    cfg = QwenConfig.from_gguf(GGUFFile(path))
    pitch, ik_off, d, p0 = 1216, 1200, 128, 96
    op = QsaPoolOperator(T=T, pitch=pitch, ik_off=ik_off, cs_positions=MAX_POS, records=records,
                         eps=cfg.rms_norm_eps, t_param=CHUNK_T if shared else "")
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
    fused.set_params(op.params(p0) | op.item_params())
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


def _cfg() -> QwenConfig:
    path = qwen4_gguf()
    require(path)
    return QwenConfig.from_gguf(GGUFFile(path))


def _rope(y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """y (..., 128) with dims 0 .. 63 rotated by rows (..., [cos 32 | sin 32]) (NeoX's halves)."""
    c, s = rows[..., :32], rows[..., 32:64]
    a, b = y[..., :32].copy(), y[..., 32:64].copy()
    y = y.copy()
    y[..., :32], y[..., 32:64] = a * c - b * s, a * s + b * c
    return y


def _panel_rows(qp: np.ndarray, n: int) -> np.ndarray:
    """QP's panels (bytes) of n tokens -> their rows (n, 4 heads, 128) of values."""
    v = bfp16.block_values(qp.view(np.uint8).reshape(n // 4, 16, 2, 8, 9))  # ([group][d-block][octet][row][8])
    return v.transpose(0, 2, 3, 1, 4).reshape(n, 4, 128)


@pytest.mark.parametrize("T, p0, shared", [(256, 0, False), (1024, 1536, False), (512, 512, True)])
def test_prep(T: int, p0: int, shared: bool) -> None:
    cfg = _cfg()
    pitch, iq_off, n_pos = 80, 8, 4096
    op = QsaPrepOperator(T=T, pitch=pitch, iq_off=iq_off, cs_positions=n_pos, eps=cfg.rms_norm_eps,
                         t_param=CHUNK_T if shared else "")
    fused = FusedOperator(name="qsa_prep", runlist=[(op, "IQ", "CS", "W", "QP")], input_args=["IQ", "CS", "W"],
                          output_args=["QP"]).compile()
    cs = AP.cs_table(cfg, n_pos)
    fused.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
    rng = np.random.default_rng(T)
    w = (rng.random(128) + 0.5).astype(np.float32)
    fused.get_buffer("W").view(np.uint8)[:] = w.view(np.uint8)
    q = (rng.standard_normal((T, 4, 128)) * np.exp2(rng.integers(-3, 4, (T, 4, 1)))).astype(bfloat16)
    IQ = np.full((T, COLS * pitch), np.nan, bfloat16)
    for c in range(COLS):
        IQ[:, c * pitch + iq_off + np.arange(64)] = q.reshape(T, 512)[:, 64 * c:64 * (c + 1)]
    fused.get_buffer("IQ")[:] = IQ.reshape(-1)
    fused.sync_inputs()
    fused.set_params(op.params(p0) | op.item_params())
    fused()
    fused.sync_outputs()
    got = _panel_rows(fused.get_buffer("QP"), T)
    x = q.astype(np.float64)
    y = _rope(x / np.sqrt((x ** 2).mean(-1, keepdims=True) + cfg.rms_norm_eps) * w,
              cs[p0:p0 + T, None].astype(np.float64))
    floor = rel(bfp16.values(y.astype(np.float32)), y)
    assert rel(got, y) < 1.1 * floor, (rel(got, y), floor)


def _key16(score: np.ndarray) -> np.ndarray:
    """``decode.qsa``'s 16-bit keys of fp32 scores (the bits' top 20 less those of 2^-12, - 32767, within +-32767)."""
    from artlite.decode import qsa as dq
    y = np.clip(score.astype(np.float32).view(np.int32).astype(np.int64) - dq.KEY_BASE, -dq.KEY_CLAMP, dq.KEY_CLAMP)
    return np.round(y / 4096).astype(np.int16)


@pytest.mark.parametrize("T, p0, shared", [(256, 0, False), (1024, 2048, False), (1280, 2208, False),
                                           (1280, 2208, True), (256, 0, True)])
def test_score(T: int, p0: int, shared: bool) -> None:
    records, unset = 256, 12345
    op = QsaScoreOperator(T=T, records=records, t_param=CHUNK_T if shared else "")
    nb = 8 * records
    fused = FusedOperator(name="qsa_score", runlist=[(op, "QP", "KEYS", "K16")], input_args=["QP", "KEYS"],
                          output_args=["K16"]).compile()
    rng = np.random.default_rng(T + p0)
    keys = (rng.standard_normal((8 * records, 128)) * np.exp2(rng.integers(-2, 3, (8 * records, 1)))).astype(np.float32)
    fused.get_buffer("KEYS").view(np.uint8)[:] = to_panels(keys).view(np.uint8)  # ([record][d-block][key 8])
    rows = rng.standard_normal((T // 4, 16, 128)).astype(np.float32)
    qp = np.stack([to_panels(r).view(np.uint8).reshape(2, 16, 72).transpose(1, 0, 2) for r in rows])
    fused.get_buffer("QP").view(np.uint8)[:] = qp.reshape(-1)
    fused.get_buffer("K16").view(np.int16)[:] = unset
    fused.sync_inputs()
    fused.set_params(op.params(p0) | op.item_params())
    fused()
    fused.sync_outputs()
    got = fused.get_buffer("K16").view(np.int16).reshape(nb // 32, T, 32).transpose(1, 0, 2).reshape(T, nb)
    n = (p0 + T) // 4
    assert (got[:, -(-n // 32) * 32:] == unset).all()  # (the records' objects up to the chunk's end, the last one's all)
    qv = _panel_rows(qp, T).astype(np.float64)
    kv = bfp16.values(keys[:n]).astype(np.float64)
    h = np.maximum(np.einsum("thd,bd->thb", qv, kv), 0)
    sc = (h[:, 0] + h[:, 2]) + (h[:, 1] + h[:, 3])
    d = got[:, :n].astype(np.int32) - _key16(sc)  # (fp32 sums of exact products: a key 1 off where one rounds over)
    assert np.mean(d == 0) >= 0.999 and abs(d).max() <= 1, (np.mean(d == 0), abs(d).max())


@pytest.mark.parametrize("T, p0, positions, top, long, shared", [
    (256, 1024, 4096, 64, False, False), (1024, 15360, 16384, 64, False, False), (256, 16384, 65536, 64, False, False),
    (1024, 64512, 65536, 512, False, False), (256, 0, 1 << 20, 64, True, False), (256, 69376, 1 << 20, 64, True, False),
    (256, 1048320, 1 << 20, 512, True, False), (1024, 15360, 16384, 64, False, True),
    (256, 69376, 1 << 20, 64, True, True)])
def test_select(T: int, p0: int, positions: int, top: int, long: bool, shared: bool) -> None:
    """QSA's select: per token the top of its complete blocks' keys (ties: the first ones) and the blocks from them on;
    its rows in L1 up to ``QsaSelectOperator.LONG`` keys (16 windows), the long form at any count, up to 1M
    positions."""
    op = QsaSelectOperator(T=T, top=top, positions=positions, long=long, t_param=CHUNK_T if shared else "")
    fused = FusedOperator(name="qsa_select", runlist=[(op, "K16", "BM")], input_args=["K16", "BM"],
                          output_args=["BM"]).compile()
    rng = np.random.default_rng(T + p0)
    nw, unset = op.windows_of(p0, T), 0x5A
    k16 = rng.integers(-300, 300, (T, nw * KW)).astype(np.int16)  # (ties)
    kin = fused.get_buffer("K16").view(np.int16).reshape(-1, T, 32)  # ([object][token][32])
    kin[:nw * KW // 32] = k16.reshape(T, -1, 32).transpose(1, 0, 2)
    fused.get_buffer("BM").view(np.uint8)[:] = unset
    fused.sync_inputs()
    fused.set_params(op.params(p0) | op.item_params())
    fused()
    fused.sync_outputs()
    bm = fused.get_buffer("BM").view(np.uint8).reshape(op.windows, AP.QSA_PITCH, WINDOW)
    assert (bm[nw:] == unset).all() and (bm[:nw, T:] == unset).all(), "BM past the chunk's rows and windows"
    got = np.unpackbits(bm[:nw, :T].transpose(1, 0, 2).reshape(T, -1), axis=-1, bitorder="little").astype(bool)
    for t in range(T):
        nv = (p0 + t + 1) // 4
        want = np.ones(nw * KW, bool)
        if nv > top:
            order = np.argsort(-k16[t, :nv].astype(np.int32), kind="stable")
            want[:nv] = False
            want[order[:top]] = True
        np.testing.assert_array_equal(got[t], want, err_msg=f"token {t}")


def test_shared_devices() -> None:
    """With ``t_param``, an operator's chunk sizes share one device: the designs differ in their runtime sequences
    alone."""
    sets = [[QsaPoolOperator(T=T, pitch=1216, ik_off=1200, cs_positions=4096, records=64, pad=16, t_param=CHUNK_T)
             for T in (256, 512, 1024)],
            [QsaPrepOperator(T=T, pitch=80, iq_off=8, cs_positions=4096, t_param=CHUNK_T) for T in (128, 256, 512)],
            [QsaScoreOperator(T=T, records=128, t_param=CHUNK_T) for T in (128, 256, 1024, 1280, 2048)],
            *([QsaSelectOperator(T=T, top=64, positions=positions, long=long, t_param=CHUNK_T) for T in (128, 256, 1024)]
              for positions, long in ((16384, False), (1 << 20, True)))]
    for ops in sets:
        assert len({without_sequences(op.design_text()) for op in ops}) == 1, type(ops[0]).__name__
