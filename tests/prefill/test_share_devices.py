"""Shared prefill devices across chunk sizes (``CHUNK_T`` / ``t_param`` / ``mc_param``):

- Host-only MLIR deduplication (``fused.design.without_sequences``): ``GemmQOperator``, ``GemmQdOperator``
  (including non-divisible steps via ``ceildiv_i32``), ``CombineOperator``, ``QsaPoolOperator``, ``QsaPrepOperator``,
  ``QsaScoreOperator``, ``QsaSelectOperator``, ``GdnScanOperator``, and ``PrefillAttnOperator`` produce identical device
  bodies across chunk sizes.
- NPU execution inside one ``Library`` (each operator's chunk sizes share a single compiled ``aie.device``):
  ``GemmQdOperator`` (``mc_param``, ``ceildiv_i32`` trips across ``T = 256, 512``) matches its unparameterized twin
  bit-for-bit; ``PrefillAttnOperator`` (``t_param`` shared across ``T = 256, 512``) matches its unparameterized twin
  bit-for-bit; ``QsaPrepOperator``, ``QsaScoreOperator`` and ``QsaSelectOperator`` (``t_param`` across multiple chunk
  sizes) match fp64 / exact references.
"""

import numpy as np
from ml_dtypes import bfloat16

from artlite.gemm.gemm_q import GemmQOperator
from artlite.gemm.gemm_qd import GemmQdOperator
from artlite.model_config import QwenConfig
from artlite.moe.gather import CombineOperator
from artlite.moe.gemm import CHUNK_PARAM, CHUNK_UNIT
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.operators.fused import Library
from artlite.operators.fused.design import distinct, without_sequences
from artlite.operators.util import arg_bytes
from artlite.prefill import attn256 as AP
from artlite.prefill.chunks import CHUNK_T
from artlite.prefill.gemm import Layout
from artlite.prefill.qsa import (
    KW,
    WINDOW,
    QsaPoolOperator,
    QsaPrepOperator,
    QsaScoreOperator,
    QsaSelectOperator,
)
from models.qwen35.gdn_prefill import GdnScanOperator

from ..numerics import rel


def _cfg(*, q_heads: int = 16, kv_heads: int = 4) -> QwenConfig:
    return QwenConfig(
        vocab_size=1024,
        hidden_size=2048,
        intermediate_size=4096,
        num_hidden_layers=4,
        num_attention_heads=q_heads,
        num_key_value_heads=kv_heads,
        head_dim=256,
        attention=(False, False, False, True),
        ssm_conv=4,
        ssm_state=128,
        ssm_k_heads=16,
        ssm_v_heads=32,
        rms_norm_eps=1e-6,
        rope_base=1e6,
        rope_dims=64,
        rope_sections=(11, 11, 10),
        rope_section_order="neox",
        nextn_layers=0,
        max_position_embeddings=65536,
        eos_token_ids=(0,),
        sampling={},
    )


def _assert_shared(ops: list[object]) -> None:
    """Every operator in ``ops`` compiles to the exact same MLIR device body modulo runtime sequences."""
    bodies = {without_sequences(op.mlir_text()) for op in ops}
    assert len(bodies) == 1, f"expected 1 shared device body, got {len(bodies)}"


def test_host_dedup_gemm_and_prefill_operators() -> None:
    """All parameterized prefill operators deduplicate across chunk sizes via ``without_sequences``."""
    cfg = _cfg()
    out_cols = [[64 * c for _ in range(1)] for c in range(COLS)]

    gq_ops = [
        GemmQOperator(fmt="BFP16", rows=8, M=T, K=1024, N=512, kc=1024, tile_bytes=18432, col_bytes=18432 * 8,
                      passes=1, out_cols=out_cols, mc_param=CHUNK_T, mc_unit=1)
        for T in (256, 512, 1024)
    ]
    _assert_shared(gq_ops)
    assert [op.item_params() for op in gq_ops] == [{CHUNK_T: 256}, {CHUNK_T: 512}, {CHUNK_T: 1024}]

    # step = 3 * 64 = 192 does not divide 256, 512, or 1024 (exercises ceildiv_i32)
    qd_ops = [
        GemmQdOperator(fmt="BFP16", rows=8, M=T, K=1024, N=512, kc=1024, tile_bytes=18432, col_bytes=18432 * 8,
                       passes=1, out_cols=out_cols, mac_rows=3, m=64, mc_param=CHUNK_T, mc_unit=1)
        for T in (256, 512, 1024)
    ]
    _assert_shared(qd_ops)
    assert [op.item_params() for op in qd_ops] == [{CHUNK_T: 256}, {CHUNK_T: 512}, {CHUNK_T: 1024}]

    y_layout = (16, 1, 8, 16, 128)
    comb_ops = [
        CombineOperator(E=2048, T=T, ds_pitch=256, y_layout=y_layout, K=8, t_param=CHUNK_PARAM, t_unit=CHUNK_UNIT)
        for T in (256, 512, 1536)
    ]
    _assert_shared(comb_ops)

    gdn_lay = Layout(pitch=1280, off={"qkv": 0, "z": 512, "alpha": 1024, "beta": 1088})
    gdn_ops = [
        GdnScanOperator(T=T, cfg=cfg, layout=gdn_lay, sub=min(T, 256), t_param=CHUNK_T)
        for T in (128, 256, 768)
    ]
    _assert_shared(gdn_ops)
    assert [op.item_params() for op in gdn_ops] == [{CHUNK_T: 128}, {CHUNK_T: 256}, {CHUNK_T: 768}]

    hb = 4096 * 9 * 16
    cfg_qsa = _cfg(q_heads=16, kv_heads=2)
    _assert_shared([AP.PrefillAttnOperator(T=T, cfg=cfg, head_bytes=hb, t_param=CHUNK_T) for T in (256, 512, 1024)])
    _assert_shared([
        AP.PrefillAttnOperator(T=T, cfg=cfg_qsa, head_bytes=hb, qsa=1, windows=4, t_param=CHUNK_T)
        for T in (256, 512, 1024)
    ])
    _assert_shared([
        AP.PrefillAttnOperator(T=T, cfg=cfg_qsa, head_bytes=hb, qsa=2, windows=16, t_param=CHUNK_T)
        for T in (256, 512, 1024)
    ])
    cfg_one = _cfg(q_heads=8, kv_heads=4)
    _assert_shared([AP.PrefillAttnOperator(T=T, cfg=cfg_one, head_bytes=hb, t_param=CHUNK_T) for T in (256, 512, 1024)])

    _assert_shared([
        QsaPoolOperator(T=T, pitch=1216, ik_off=1200, cs_positions=4096, records=64, pad=16, t_param=CHUNK_T)
        for T in (256, 512, 1024)
    ])
    _assert_shared([
        QsaPrepOperator(T=T, pitch=80, iq_off=8, cs_positions=4096, t_param=CHUNK_T)
        for T in (128, 256, 512)
    ])
    _assert_shared([
        QsaScoreOperator(T=T, records=128, t_param=CHUNK_T)
        for T in (1024, 1280, 2048)
    ])
    _assert_shared([
        QsaSelectOperator(T=T, top=64, positions=16384, long=long, t_param=CHUNK_T)
        for long in (False,) for T in (128, 256, 1024)
    ])
    _assert_shared([
        QsaSelectOperator(T=T, top=64, positions=1 << 20, long=True, t_param=CHUNK_T)
        for T in (128, 256, 1024)
    ])


def test_npu_shared_gemm_qd() -> None:
    """Shared ``GemmQdOperator`` (``mc_param=CHUNK_T, mc_unit=1`` with non-divisible step 192) is bit-identical to
    an unparameterized twin on NPU."""
    K, kc, tile_rows, col_passes = 1024, 1024, 8, 1
    row_tiles = 8  # 64 outputs per column
    tile_bytes = (64 // 8) * (1024 // 8) * 9  # 9216 bytes per 8x1024 BFP16 tile
    col_bytes = row_tiles * tile_bytes
    out_cols = [[64 * c for _ in range(col_passes)] for c in range(COLS)]

    shared_ops = {
        T: GemmQdOperator(fmt="BFP16", rows=tile_rows, M=T, K=K, N=512, kc=kc, tile_bytes=tile_bytes,
                          col_bytes=col_bytes, passes=col_passes, out_cols=out_cols, mac_rows=3, m=64,
                          mc_param=CHUNK_T, mc_unit=1)
        for T in (256, 512)
    }
    ref_512 = GemmQdOperator(fmt="BFP16", rows=tile_rows, M=512, K=K, N=512, kc=kc, tile_bytes=tile_bytes,
                             col_bytes=col_bytes, passes=col_passes, out_cols=out_cols, mac_rows=3, m=64)
    lib = Library("t_share_gemmqd", [*shared_ops.values(), ref_512]).compile().load()
    dev = lib.device

    rng = np.random.default_rng(7)
    T = 512
    step = 3 * 64
    m_pad = -(-T // step) * step
    # Valid random BFP16 weights in tile-major layout: [col][row_tile][8 rows][K]
    w_raw = rng.standard_normal((COLS * 64, K)).astype(np.float32) * 0.2
    w_buf = np.zeros(COLS * col_bytes, np.uint8)
    for c in range(COLS):
        wc = w_raw[c * 64:(c + 1) * 64].reshape(row_tiles, 8, K)
        for rt in range(row_tiles):
            p = bfp16.to_panels(wc[rt]).view(np.uint8).reshape(-1)
            w_buf[c * col_bytes + rt * tile_bytes:(c * col_bytes + (rt + 1) * tile_bytes)] = p
    a_raw = rng.standard_normal((m_pad, K)).astype(np.float32) * 0.2
    a_pan = bfp16.to_panels(a_raw).view(np.uint8).reshape(-1)

    bo_a, bo_w, bo_c_shared, bo_c_ref = dev.alloc_host_buffers([
        a_pan.size, w_buf.size, arg_bytes(shared_ops[T], 2), arg_bytes(ref_512, 2),
    ])
    bo_a.write(a_pan)
    bo_w.write(w_buf)
    bo_a.sync_to_device()
    bo_w.sync_to_device()

    items_shared = lib.items([(shared_ops[T], f"A[0:{arg_bytes(shared_ops[T], 0)}]",
                               f"W[0:{arg_bytes(shared_ops[T], 1)}]", f"CS[0:{arg_bytes(shared_ops[T], 2)}]")],
                             {"A": bo_a, "W": bo_w, "CS": bo_c_shared})
    lib.set_params(shared_ops[T].item_params())
    lib.run(items_shared, bufs=[bo_a, bo_w, bo_c_shared])
    bo_c_shared.sync_from_device()

    items_ref = lib.items([(ref_512, f"A[0:{arg_bytes(ref_512, 0)}]",
                            f"W[0:{arg_bytes(ref_512, 1)}]", f"CR[0:{arg_bytes(ref_512, 2)}]")],
                          {"A": bo_a, "W": bo_w, "CR": bo_c_ref})
    lib.run(items_ref, bufs=[bo_a, bo_w, bo_c_ref])
    bo_c_ref.sync_from_device()

    got = bo_c_shared.map()[:T * 512 * 2].copy()
    want = bo_c_ref.map()[:T * 512 * 2].copy()
    assert np.array_equal(got, want)

    # Also run T=256 on the same shared device (ceildiv(256, 192) = 2 chunks) and check against numpy
    items_256 = lib.items([(shared_ops[256], f"A[0:{arg_bytes(shared_ops[256], 0)}]",
                            f"W[0:{arg_bytes(shared_ops[256], 1)}]", f"CS[0:{arg_bytes(shared_ops[256], 2)}]")],
                          {"A": bo_a, "W": bo_w, "CS": bo_c_shared})
    lib.set_params(shared_ops[256].item_params())
    lib.run(items_256, bufs=[bo_a, bo_w, bo_c_shared])
    bo_c_shared.sync_from_device()
    out_256 = bo_c_shared.map()[:256 * 512 * 2].view(bfloat16).reshape(256, 512).astype(np.float32)
    a_val = bfp16.values(a_raw[:256]).astype(np.float64)
    w_val = bfp16.values(w_raw).astype(np.float64)
    want_256 = a_val @ w_val.T
    assert rel(out_256, want_256) < 2e-2


def test_npu_shared_attn_and_qsa() -> None:
    """Shared ``PrefillAttnOperator`` (``t_param=CHUNK_T``) and shared QSA operators match unparameterized/reference
    outputs inside one ``Library`` across distinct chunk sizes."""
    cfg = _cfg()
    max_pos, n_rec = 2048, 256
    hb = max_pos // 32 * AP.GROUP * 2  # plenty per KV head
    attn_256 = AP.PrefillAttnOperator(T=256, cfg=cfg, head_bytes=hb, t_param=CHUNK_T)
    attn_512 = AP.PrefillAttnOperator(T=512, cfg=cfg, head_bytes=hb, t_param=CHUNK_T)
    attn_ref = AP.PrefillAttnOperator(T=512, cfg=cfg, head_bytes=hb)

    prep_256 = QsaPrepOperator(T=256, pitch=80, iq_off=8, cs_positions=max_pos, eps=cfg.rms_norm_eps,
                               t_param=CHUNK_T)
    prep_512 = QsaPrepOperator(T=512, pitch=80, iq_off=8, cs_positions=max_pos, eps=cfg.rms_norm_eps,
                               t_param=CHUNK_T)
    score_1024 = QsaScoreOperator(T=1024, records=n_rec, t_param=CHUNK_T)
    score_1280 = QsaScoreOperator(T=1280, records=n_rec, t_param=CHUNK_T)
    sel_256 = QsaSelectOperator(T=256, top=64, positions=4096, t_param=CHUNK_T)
    sel_512 = QsaSelectOperator(T=512, top=64, positions=4096, t_param=CHUNK_T)

    all_ops = [attn_256, attn_512, attn_ref, prep_256, prep_512, score_1024, score_1280, sel_256, sel_512]
    assert len({without_sequences(o.mlir_text()) for o in distinct(all_ops)}) == 5  # 2 attn + 1 prep + 1 score + 1 sel

    lib = Library("t_share_attn_qsa", all_ops).compile().load()
    dev = lib.device
    rng = np.random.default_rng(19)

    # 1) PrefillAttnOperator: T=512 (sharing a device with T=256) must be bit-identical to its unparameterized twin
    qs = rng.integers(0, 0x3F00, size=arg_bytes(attn_512, 0) // 2, dtype=np.uint16).astype(np.uint16)
    kv = rng.integers(0, 0x3F00, size=arg_bytes(attn_512, 1) // 2, dtype=np.uint16).astype(np.uint16)
    bo_qs, bo_kv, bo_a1, bo_a2 = dev.alloc_host_buffers([
        qs.nbytes, kv.nbytes, arg_bytes(attn_512, 2), arg_bytes(attn_ref, 2),
    ])
    bo_qs.write(qs.view(np.uint8))
    bo_kv.write(kv.view(np.uint8))
    bo_qs.sync_to_device()
    bo_kv.sync_to_device()

    p0 = 64
    items_s = lib.items([(attn_512, f"QS[0:{arg_bytes(attn_512, 0)}]", f"KV[0:{arg_bytes(attn_512, 1)}]",
                          f"AS[0:{arg_bytes(attn_512, 2)}]")],
                        {"QS": bo_qs, "KV": bo_kv, "AS": bo_a1})
    lib.set_params(attn_512.params(p0))
    lib.run(items_s, bufs=[bo_qs, bo_kv, bo_a1])
    bo_a1.sync_from_device()

    items_r = lib.items([(attn_ref, f"QS[0:{arg_bytes(attn_ref, 0)}]", f"KV[0:{arg_bytes(attn_ref, 1)}]",
                          f"AR[0:{arg_bytes(attn_ref, 2)}]")],
                        {"QS": bo_qs, "KV": bo_kv, "AR": bo_a2})
    lib.set_params(attn_ref.params(p0))
    lib.run(items_r, bufs=[bo_qs, bo_kv, bo_a2])
    bo_a2.sync_from_device()
    assert np.array_equal(bo_a1.map().copy(), bo_a2.map().copy())

    # 2) QsaPrepOperator (T=256 and T=512 sharing one device)
    cs = AP.cs_table(cfg, max_pos)
    w = (rng.random(128) + 0.5).astype(np.float32)
    q = (rng.standard_normal((512, 4, 128)) * np.exp2(rng.integers(-3, 4, (512, 4, 1)))).astype(bfloat16)
    iq = np.full((512, COLS * 80), np.nan, bfloat16)
    for c in range(COLS):
        iq[:, c * 80 + 8 + np.arange(64)] = q.reshape(512, 512)[:, 64 * c:64 * (c + 1)]
    bo_iq, bo_cs, bo_w, bo_qp = dev.alloc_host_buffers([
        iq.nbytes, cs.nbytes, 2 * 128 * 2, arg_bytes(prep_512, 3),
    ])
    bo_iq.write(iq.view(np.uint8).reshape(-1))
    bo_cs.write(cs.view(np.uint8).reshape(-1))
    bo_w.write(w.view(np.uint8))
    for b in (bo_iq, bo_cs, bo_w):
        b.sync_to_device()
    for prep_op in (prep_256, prep_512):
        items_p = lib.items([(prep_op, f"IQ[0:{arg_bytes(prep_op, 0)}]", f"CS[0:{arg_bytes(prep_op, 1)}]",
                              f"W[0:{arg_bytes(prep_op, 2)}]", f"QP[0:{arg_bytes(prep_op, 3)}]")],
                            {"IQ": bo_iq, "CS": bo_cs, "W": bo_w, "QP": bo_qp})
        lib.set_params(prep_op.params(32))
        lib.run(items_p, bufs=[bo_iq, bo_cs, bo_w, bo_qp])
        bo_qp.sync_from_device()
        v = bfp16.block_values(bo_qp.map()[:arg_bytes(prep_op, 3)].view(np.uint8).reshape(prep_op.T // 4, 16, 2, 8, 9))
        got = v.transpose(0, 2, 3, 1, 4).reshape(prep_op.T, 4, 128)
        x = q[:prep_op.T].astype(np.float64)
        y = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + cfg.rms_norm_eps) * w
        cr = cs[32:32 + prep_op.T, None].astype(np.float64)
        a, b = y[..., :32].copy(), y[..., 32:64].copy()
        y[..., :32], y[..., 32:64] = a * cr[..., :32] - b * cr[..., 32:64], a * cr[..., 32:64] + b * cr[..., :32]
        assert rel(got, y) < 1.1 * rel(bfp16.values(y.astype(np.float32)), y)

    # 3) QsaScoreOperator (T=1024 and T=1280 sharing one device)
    keys_in = (rng.standard_normal((8 * n_rec, 128)) * 0.2).astype(np.float32)
    keys_pan = bfp16.to_panels(keys_in).view(np.uint8).reshape(-1)
    rows_q = (rng.standard_normal((1280 // 4, 16, 128)) * 0.2).astype(np.float32)
    qp_in = np.stack([bfp16.to_panels(r).view(np.uint8).reshape(2, 16, 72).transpose(1, 0, 2) for r in rows_q])
    bo_keys, bo_qps = dev.alloc_host_buffers([keys_pan.size, qp_in.nbytes])
    bo_keys.write(keys_pan)
    bo_qps.write(qp_in.reshape(-1))
    bo_keys.sync_to_device()
    bo_qps.sync_to_device()
    kv_vals = bfp16.values(keys_in).astype(np.float64)
    for sc_op, p0_sc in ((score_1024, 1024), (score_1280, 1280)):
        bo_k16, = dev.alloc_host_buffers([arg_bytes(sc_op, 2)])
        items_sc = lib.items([(sc_op, f"QP[0:{arg_bytes(sc_op, 0)}]", f"KEYS[0:{arg_bytes(sc_op, 1)}]",
                               f"K16[0:{arg_bytes(sc_op, 2)}]")],
                             {"QP": bo_qps, "KEYS": bo_keys, "K16": bo_k16})
        lib.set_params(sc_op.params(p0_sc))
        lib.run(items_sc, bufs=[bo_qps, bo_keys, bo_k16])
        bo_k16.sync_from_device()
        got_k = bo_k16.map().view(np.int16).reshape((8 * n_rec) // 32, sc_op.T, 32).transpose(1, 0, 2).reshape(sc_op.T, -1)
        n_b = (p0_sc + sc_op.T) // 4
        qp_sub = qp_in[:sc_op.T // 4].reshape(-1)
        v_q = bfp16.block_values(qp_sub.reshape(sc_op.T // 4, 16, 2, 8, 9)).transpose(0, 2, 3, 1, 4).reshape(sc_op.T, 4, 128)
        h = np.maximum(np.einsum("thd,bd->thb", v_q.astype(np.float64), kv_vals[:n_b]), 0)
        sc_f64 = (h[:, 0] + h[:, 2]) + (h[:, 1] + h[:, 3])
        from artlite.decode import qsa as dq
        ref_k16 = np.round(np.clip(sc_f64.astype(np.float32).view(np.int32).astype(np.int64) - dq.KEY_BASE,
                                   -dq.KEY_CLAMP, dq.KEY_CLAMP) / 4096).astype(np.int16)
        d = got_k[:, :n_b].astype(np.int32) - ref_k16
        assert np.mean(d == 0) >= 0.999 and abs(d).max() <= 1

    # 4) QsaSelectOperator (T=256 and T=512 sharing one device)
    for sel_op, p0_s in ((sel_256, 512), (sel_512, 1024)):
        nw = sel_op.windows_of(p0_s, sel_op.T)
        k16 = rng.integers(-300, 300, (sel_op.T, nw * KW)).astype(np.int16)
        kin = np.zeros(arg_bytes(sel_op, 0) // 2, np.int16)
        kin.reshape(-1, sel_op.T, 32)[:nw * KW // 32] = k16.reshape(sel_op.T, -1, 32).transpose(1, 0, 2)
        bo_k, bo_bm = dev.alloc_host_buffers([arg_bytes(sel_op, 0), arg_bytes(sel_op, 1)])
        bo_k.write(kin.view(np.uint8))
        bo_bm.map()[:] = 0x5A
        bo_k.sync_to_device()
        bo_bm.sync_to_device()
        items_sel = lib.items([(sel_op, f"K[0:{arg_bytes(sel_op, 0)}]", f"BM[0:{arg_bytes(sel_op, 1)}]")],
                              {"K": bo_k, "BM": bo_bm})
        lib.set_params(sel_op.params(p0_s))
        lib.run(items_sel, bufs=[bo_k, bo_bm])
        bo_bm.sync_from_device()
        bm = bo_bm.map().view(np.uint8).reshape(sel_op.windows, AP.QSA_PITCH, WINDOW)
        got_bits = np.unpackbits(bm[:nw, :sel_op.T].transpose(1, 0, 2).reshape(sel_op.T, -1), axis=-1,
                                 bitorder="little").astype(bool)
        for t in range(sel_op.T):
            nv = (p0_s + t + 1) // 4
            want = np.ones(nw * KW, bool)
            if nv > 64:
                order = np.argsort(-k16[t, :nv].astype(np.int32), kind="stable")
                want[:nv] = False
                want[order[:64]] = True
            np.testing.assert_array_equal(got_bits[t], want)
