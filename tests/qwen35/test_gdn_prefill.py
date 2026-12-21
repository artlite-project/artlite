"""The GDN prefill operators (models/qwen35/gdn_prefill.py) on the NPU, on a 9B GDN layer's own inputs (llama.cpp's
prompt-mode tensors of an essay laid out as the gdn_in GEMMs write them): GdnPrep and GdnScan, two chunks, the
second continuing the first's state and conv state with padding tokens after its valid ones (an odd count: masked);
o and the state against the cores' arithmetic (``ref.core_gdn_scan``: the exact SiLU, the cores' table SiLU is
within 0.59 bf16 ULP) and llama.cpp's. GdnScan, GdnPrep and GdnOut also with ``t_param`` (their loops from the chunk's
T, ``CHUNK_T``, or the sub-chunk's, ``SUB_T``), whose sizes share one device (``test_shared_devices``, host only)."""


import numpy as np
import pytest
import torch

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig
from artlite.operators import FusedOperator
from artlite.operators.design import COLS
from artlite.operators.fused.design import without_sequences
from artlite.prefill import gemm as PG
from artlite.prefill.chunks import CHUNK_T, SUB_T
from models.qwen35 import gdn_prefill as GP
from models.qwen35.gdn_math import GdnDims
from models.qwen35.image import QwenImage, gdn_v_heads

from .. import skeletons
from ..common import essay, to_numpy
from ..goldens.text import golden
from ..llama_cpp import llama_tokenize
from ..model_files import require, size_gguf
from ..numerics import bf16_round, rel_max, to_panels
from . import ref

HSLOT, CS_OFF = 16384, 896  # (header slots as the overlay's: the conv state 4 META + 640 bytes in)


def _bits(x: np.ndarray) -> np.ndarray:
    """bf16 bits (uint16) of values."""
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)).bfloat16().view(torch.int16).numpy().view(np.uint16)


@pytest.mark.parametrize(("size", "T"), [("9B", 64), ("1B", 64), ("occamy", 64), ("9B-ab32", 64), ("9B-shared", 128)])
def test_gdn_scan(T: int, size: str) -> None:
    """(Occamy: its F32 alpha in the ab slot as fp32, ``gdn_prefill.ab_f32``; ab32: alpha and beta both fp32 in the ab
    slot, a PARO checkpoint's, ``GdnPrepOperator``'s ``ab32``; shared: the scan's and the prep's ``t_param``, the
    prep's mask workspace a 256-token sub-chunk's)"""
    shared, size = size.endswith("-shared"), size.removesuffix("-shared")
    size, ab32 = size.removesuffix("-ab32"), size.endswith("-ab32")
    path = size_gguf(size)
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    L = cfg.attention.index(False)
    img = QwenImage(g, cfg, layers=[L], vocab=COLS * 64)
    region = img.region(L, "gdn_in")
    lay = PG.plan_phase(img, region, T, pitch=PG.phase_pitch(img, "gdn_in", T)).layout
    blk = region.block("qkv")
    n2 = T - 5  # (the second chunk's valid tokens)
    tokens = llama_tokenize(path, essay("apple.txt"))[:T + n2]
    G_ = golden(path, tokens, layers=(L,), names="linear_attn_qkv_mixed|alpha|beta|attn_output|new_state",
                    logits="none")
    qkv = bf16_round(np.asarray(G_["linear_attn_qkv_mixed", L], np.float32).reshape(len(tokens), -1))
    alpha = np.asarray(G_["alpha", L], np.float32).reshape(len(tokens), -1)
    alpha = alpha if GP.ab_f32(lay) or ab32 else bf16_round(alpha)  # (the ab slot's values: fp32 or bf16)
    beta = np.asarray(G_["beta", L], np.float32).reshape(len(tokens), -1)
    beta = beta if ab32 else bf16_round(beta)
    op = GP.GdnScanOperator(T=T, cfg=cfg, layout=lay, t_param=CHUNK_T if shared else "")
    prep = GP.GdnPrepOperator(T=T, cfg=cfg, layout=lay, ab32=ab32, **({"t_param": SUB_T, "t_max": 256} if shared else {}))
    fused = FusedOperator(name="gdn_scan", runlist=[(prep, "G", "CV", "P", "M", "PR"),
                                                    (op, "PR", "G", "CV", "P", "GS", "O")],
                          input_args=["G", "P", "M", "CV"], output_args=["O"]).compile()  # (GS: scratch, written and read)
    sh = op.dims
    P = GP.scan_params(g, cfg, L, blk.rows)
    cw = np.asarray(g.tensor(f"blk.{L}.ssm_conv1d.weight").raw, np.float32)
    dt = np.asarray(g.tensor(f"blk.{L}.ssm_dt.bias").raw, np.float32).reshape(-1)
    A = np.asarray(g.tensor(f"blk.{L}.ssm_a").raw, np.float32).reshape(-1)
    for name in ("G", "P", "M", "CV", "GS"):
        fused.get_buffer(name)[:] = 0
    fused.get_buffer("P").view(np.uint8)[:P.size] = P
    fused.set_params(op.item_params() | prep.item_params())
    st = [np.zeros((sh.hc, 128, 128), np.float32) for _ in range(COLS)]
    cs = [np.zeros((3, sh.ch), np.float32) for _ in range(COLS)]
    cv = fused.get_buffer("CV").view(np.int16).reshape(-1, lay.N)
    mask = fused.get_buffer("M").view(np.float32)
    s_err = []
    for chunk, (t0, n) in enumerate([(0, T), (T, n2)]):
        final: list[np.ndarray] = []
        Gb = np.zeros((T, lay.N), np.uint16)  # (bf16 bits)
        for c in range(COLS):
            rows = blk.rows[c][blk.rows[c] >= 0]
            vh = gdn_v_heads(cfg, c)
            Gb[:n, c * lay.pitch + lay.off["qkv"] + np.arange(rows.size)] = _bits(qkv[t0:t0 + n][:, rows])
            if GP.ab_f32(lay):  # (alpha fp32: two bf16 units each, beta after them)
                a32 = np.ascontiguousarray(alpha[t0:t0 + n][:, vh], np.float32).view(np.uint16)
                Gb[:n, c * lay.pitch + lay.off["alpha"] + np.arange(a32.shape[1])] = a32
                Gb[:n, c * lay.pitch + lay.off["beta"] + np.arange(len(vh))] = _bits(beta[t0:t0 + n][:, vh])
            elif ab32:  # (alpha then beta, fp32)
                ab = np.concatenate([alpha[t0:t0 + n][:, vh], beta[t0:t0 + n][:, vh]], 1)
                ab = np.ascontiguousarray(ab, np.float32).view(np.uint16)
                Gb[:n, c * lay.pitch + lay.off["ab"] + np.arange(ab.shape[1])] = ab
            else:
                ab = np.concatenate([alpha[t0:t0 + n][:, vh], beta[t0:t0 + n][:, vh]], 1)
                Gb[:n, c * lay.pitch + lay.off["ab"] + np.arange(ab.shape[1])] = _bits(ab)
            o = c * lay.pitch + lay.off["qkv"]  # (this chunk's conv state: the reference's, in G's row layout)
            cv[:3, o:o + sh.ch] = torch.from_numpy(cs[c]).bfloat16().view(torch.int16).numpy()
        fused.get_buffer("G").view(np.int16)[:] = Gb.reshape(-1).view(np.int16)
        mask[:T] = np.arange(T) < n
        fused.sync_inputs()
        fused()
        fused.sync_outputs()
        fused.sync_scratch_from_device()
        O = fused.get_buffer("O").astype(np.float32).reshape(T, cfg.ssm_v_heads, 128)
        S = fused.get_buffer("GS").view(np.float32).reshape(COLS, -1).copy()
        o_want = np.zeros_like(O)
        for c in range(COLS):
            rows = blk.rows[c][blk.rows[c] >= 0]
            vh = gdn_v_heads(cfg, c)
            ab = np.concatenate([alpha[t0:t0 + n][:, vh], beta[t0:t0 + n][:, vh]], 1)
            ab = np.concatenate([ab, np.zeros((T - n, ab.shape[1]), np.float32)])
            x = np.concatenate([qkv[t0:t0 + n][:, rows], np.zeros((T - n, rows.size), np.float32)])
            o_c, st[c] = ref.core_gdn_scan(qkv=x, ab=ab, conv_state=cs[c], conv_w=cw[rows], dt=dt[vh], ssm_a=A[vh],
                                           state=st[c], n=n, eps=cfg.rms_norm_eps)
            cs[c] = np.concatenate([cs[c], x[:n]])[-3:]
            o_want[:, vh] = o_c
            got_s = ref.state_from_panels(S[c].reshape(-1, 1024), sh.hc)
            s_err.append(rel_max(got_s, st[c]))
            assert s_err[-1] < 8e-3, (chunk, c)
            final.append(got_s)
        assert rel_max(O[:n], o_want[:n]) < 1e-2, chunk
        gold = np.asarray(G_["attn_output", L], np.float32).reshape(len(tokens), cfg.ssm_v_heads, 128)[t0:t0 + n]
        assert rel_max(O[:n], gold) < 2e-2, chunk
    # the final state: as close to llama.cpp's as the exact arithmetic's (bf16 inputs on both; e_npu, e_ref: largest)
    gold = np.asarray(G_["new_state", L], np.float32).reshape(-1, 128, 128)
    g8 = np.concatenate([gold[gdn_v_heads(cfg, c)] for c in range(COLS)])
    e_npu, e_ref = rel_max(np.concatenate(final), g8), rel_max(np.concatenate(st), g8)
    r_npu = np.linalg.norm(np.concatenate(final) - g8) / np.linalg.norm(g8)
    r_ref = np.linalg.norm(np.concatenate(st) - g8) / np.linalg.norm(g8)
    print(f"{size}: states vs the cores' exact arithmetic max {max(s_err):.5f}; final state vs llama.cpp {e_npu:.5f}, the "
          f"exact arithmetic's {e_ref:.5f}; rms {r_npu:.6f} / {r_ref:.6f}")
    # (rms: the largest of 2M values moves with any rounding near it, 1B 1.09x the exact arithmetic's, 9B 1.00x)
    assert r_npu < 1.05 * r_ref  # (measured 9B 1.002, 1B 1.004)


def test_shared_devices() -> None:
    """With ``t_param``, GdnScan's chunk sizes share one device (the designs differ in their runtime sequences alone),
    its sub-chunks the prefill's (``QwenPrefill._gdn_ops``), and so do GdnPrep's (each variant's) and GdnOut's
    sub-chunk sizes."""
    g = GGUFFile(skeletons.path(size_gguf("9B")))
    cfg = QwenConfig.from_gguf(g)
    L = cfg.attention.index(False)
    img = QwenImage(g, cfg, layers=[L], vocab=COLS * 64)
    lay = PG.plan_phase(img, img.region(L, "gdn_in"), 256, pitch=PG.phase_pitch(img, "gdn_in", 256)).layout
    sub = (64, 128, 256)
    sets = [[GP.GdnScanOperator(T=T, cfg=cfg, layout=lay, sub=min(T, 256), t_param=CHUNK_T) for T in (128, 256, 768)],
            *([GP.GdnPrepOperator(T=T, cfg=cfg, layout=lay, t_param=SUB_T, t_max=256, **kw) for T in sub]
              for kw in ({}, {"pack": True}, {"tree": True})),
            [GP.GdnOutOperator(T=T, cfg=cfg, layout=lay, hslot=HSLOT, cs_off=CS_OFF, gc_rows=4096, t_param=SUB_T)
             for T in sub]]
    for ops in sets:
        assert len({without_sequences(op.mlir_text()) for op in ops}) == 1, (type(ops[0]).__name__, ops[0]._ctor)


@pytest.mark.parametrize("size", ["9B", "1B", "9B-shared"])
def test_gdn_out(size: str) -> None:
    """GdnOut on random o and z of the model's shapes: the panels against rms(o) ssm_norm silu(z) in bfp16 blocks;
    the conv state = G's qkv rows of the last three valid tokens, bit for bit (shared: ``t_param``)."""
    from artlite.operators import bfp16

    shared, size = size.endswith("-shared"), size.removesuffix("-shared")
    path = size_gguf(size)
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    L, T, n = cfg.attention.index(False), 64, 50
    img = QwenImage(g, cfg, layers=[L], vocab=COLS * 64)
    region = img.region(L, "gdn_in")
    lay = PG.plan_phase(img, region, T, pitch=PG.phase_pitch(img, "gdn_in", T)).layout
    op = GP.GdnOutOperator(T=T, cfg=cfg, layout=lay, hslot=HSLOT, cs_off=CS_OFF, t_param=SUB_T if shared else "")
    fused = FusedOperator(name="gdn_out", runlist=[(op, "O", "G", "G", "P", "GH", "A")], input_args=["O", "G", "P"],
                          output_args=["A"]).compile()
    gen = torch.Generator().manual_seed(1)
    hv = cfg.ssm_v_heads
    O = (torch.randn(T, hv * 128, generator=gen) * 0.01).bfloat16()
    G = (torch.randn(T, lay.N, generator=gen)).bfloat16()
    P = GP.scan_params(g, cfg, L, region.block("qkv").rows)
    fused.get_buffer("O")[:] = to_numpy(O.reshape(-1))
    fused.get_buffer("G")[:] = to_numpy(G.reshape(-1))
    fused.get_buffer("P").view(np.uint8)[:P.size] = P
    fused.get_buffer("GH")[:] = 0
    fused.sync_inputs()
    fused.set_params({GP.CONV_OFF: op.conv_offset(n)} | op.item_params())
    fused()
    fused.sync_outputs()
    fused.sync_scratch_from_device()
    A = bfp16.from_panels(fused.get_buffer("A"), T, hv * 128).reshape(T, hv, 128)
    norm = np.asarray(g.tensor(f"blk.{L}.ssm_norm.weight").raw, np.float32).reshape(-1)
    for c in range(COLS):
        vh = gdn_v_heads(cfg, c)
        z = G[:, c * lay.pitch + lay.off["z"]:][:, :len(vh) * 128].float().numpy().reshape(T, -1, 128)
        want = ref.core_gdn_out(O.float().numpy().reshape(T, hv, 128)[:, vh], z, norm, cfg.rms_norm_eps).reshape(T, -1)
        want = bfp16.from_panels(to_panels(want), T, want.shape[1])  # (its blocks)
        assert rel_max(A[:, vh].reshape(T, -1), want) < 1.2e-2, c  # (rel_max: max-based; a flip of the
        # 7-bit mantissa in the block of the largest values is ~1 / 100)
        gh = fused.get_buffer("GH").view(np.int16)
        o = (c * HSLOT + CS_OFF) // 2
        rows = G[n - 3:n, c * lay.pitch + lay.off["qkv"]:][:, :op.ch].view(torch.int16).numpy().reshape(-1)
        assert np.array_equal(gh[o:o + 3 * op.ch], rows), c


@pytest.mark.parametrize("size", ["1B", "d3-lite"])
def test_gdn_scan_packed(size: str) -> None:
    """GdnPrep and GdnScan packed (``pack``): a 128-token chunk of segments (from position 0) that start inside a
    16-token scan chunk and an 8-token conv block, one of 3 tokens, padding after them, the layer's state garbage before
    it: each segment's o against its tokens alone (the unpacked designs from a zero state and conv state) and the
    cores' arithmetic of them alone (``ref.core_gdn_scan``): within the reference's tolerance as close as alone (no leak
    of a segment's state into the next); one that starts at a scan chunk bit-identical up to the chunk the next one
    starts inside (whose reset changes that chunk's arithmetic)."""
    path = size_gguf(size)
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    L, T = cfg.attention.index(False), 128
    img = QwenImage(g, cfg, layers=[L], vocab=COLS * 64)
    region = img.region(L, "gdn_in")
    lay = PG.plan_phase(img, region, T, pitch=PG.phase_pitch(img, "gdn_in", T)).layout
    blk = region.block("qkv")
    lengths = [37, 8, 3, 50, 20]  # (starts 0, 37, 45, 48, 98; padding from 118)
    starts = np.cumsum([0, *lengths])[:-1]
    n = int(sum(lengths))
    tokens = llama_tokenize(path, essay("apple.txt"))[:n]
    G_ = golden(path, tokens, layers=(L,), names="linear_attn_qkv_mixed|alpha|beta", logits="none")
    qkv = bf16_round(np.asarray(G_["linear_attn_qkv_mixed", L], np.float32).reshape(n, -1))
    alpha = np.asarray(G_["alpha", L], np.float32).reshape(n, -1)
    alpha = alpha if GP.ab_f32(lay) else bf16_round(alpha)
    beta = bf16_round(np.asarray(G_["beta", L], np.float32).reshape(n, -1))
    sh = GdnDims(cfg)
    P = GP.scan_params(g, cfg, L, blk.rows)
    cw = np.asarray(g.tensor(f"blk.{L}.ssm_conv1d.weight").raw, np.float32)
    dt = np.asarray(g.tensor(f"blk.{L}.ssm_dt.bias").raw, np.float32).reshape(-1)
    A = np.asarray(g.tensor(f"blk.{L}.ssm_a").raw, np.float32).reshape(-1)

    def run(pack: bool, sel: np.ndarray, lo: np.ndarray | None) -> np.ndarray:
        prep = GP.GdnPrepOperator(T=T, cfg=cfg, layout=lay, pack=pack)
        scan = GP.GdnScanOperator(T=T, cfg=cfg, layout=lay, pack=pack)
        fused = FusedOperator(name=f"gdn_scan{'_packed' if pack else ''}",
                              runlist=[(prep, "G", "CV", "P", "M", "PR"), (scan, "PR", "G", "CV", "P", "GS", "O")],
                              input_args=["G", "P", "M", "CV"], output_args=["O"]).compile()
        for name in ("G", "P", "M", "CV"):
            fused.get_buffer(name)[:] = 0
        gs = fused.get_buffer("GS").view(np.float32)  # (the state before: garbage packed, zero alone)
        gs[:] = torch.randn(gs.size, generator=torch.Generator().manual_seed(3)).numpy() if pack else 0
        fused.get_buffer("P").view(np.uint8)[:P.size] = P
        Gb = np.zeros((T, lay.N), np.uint16)
        for c in range(COLS):
            rows = blk.rows[c][blk.rows[c] >= 0]
            vh = gdn_v_heads(cfg, c)
            Gb[:len(sel), c * lay.pitch + lay.off["qkv"] + np.arange(rows.size)] = _bits(qkv[sel][:, rows])
            if GP.ab_f32(lay):
                a32 = np.ascontiguousarray(alpha[sel][:, vh], np.float32).view(np.uint16)
                Gb[:len(sel), c * lay.pitch + lay.off["alpha"] + np.arange(a32.shape[1])] = a32
                Gb[:len(sel), c * lay.pitch + lay.off["beta"] + np.arange(len(vh))] = _bits(beta[sel][:, vh])
            else:
                ab = np.concatenate([alpha[sel][:, vh], beta[sel][:, vh]], 1)
                Gb[:len(sel), c * lay.pitch + lay.off["ab"] + np.arange(ab.shape[1])] = _bits(ab)
        fused.get_buffer("G").view(np.int16)[:] = Gb.reshape(-1).view(np.int16)
        m = GP.GdnPrepOperator.mask(len(sel), T, lo, T)
        fused.get_buffer("M").view(np.float32)[:m.size] = m
        fused.sync_inputs()
        fused()
        fused.sync_outputs()
        return fused.get_buffer("O").astype(np.float32).reshape(T, cfg.ssm_v_heads, 128)

    O = run(True, np.arange(n), np.repeat(starts, lengths))
    for a, m in zip(starts, lengths, strict=True):
        sel = np.arange(a, a + m)
        alone = run(False, sel, None)[:m]
        want = np.zeros((T, cfg.ssm_v_heads, 128), np.float32)
        for c in range(COLS):
            rows = blk.rows[c][blk.rows[c] >= 0]
            vh = gdn_v_heads(cfg, c)
            ab = np.concatenate([np.concatenate([alpha[sel][:, vh], beta[sel][:, vh]], 1),
                                 np.zeros((T - m, 2 * len(vh)), np.float32)])
            x = np.concatenate([qkv[sel][:, rows], np.zeros((T - m, rows.size), np.float32)])
            want[:, vh] = ref.core_gdn_scan(qkv=x, ab=ab, conv_state=np.zeros((3, sh.ch), np.float32), conv_w=cw[rows],
                                            dt=dt[vh], ssm_a=A[vh], state=np.zeros((sh.hc, 128, 128), np.float32),
                                            n=m, eps=cfg.rms_norm_eps)[0]
        got = O[a:a + m]
        e_alone, e_ref = rel_max(got, alone), rel_max(got, want[:m])
        diff = np.flatnonzero((got != alone).any((1, 2)))
        print(f"segment {a} + {m}: vs alone {e_alone:.2e} ({m - diff.size} of {m} rows bit-identical; first differing "
              f"{diff[:4].tolist()}), vs the cores' arithmetic {e_ref:.2e} (alone {rel_max(alone, want[:m]):.2e})")
        assert e_ref < 1.05 * rel_max(alone, want[:m]) + 1e-4, a
        if a % GP.C == 0:
            k = m if (a + m) % GP.C == 0 else (a + m) // GP.C * GP.C - a  # (the rows before the next start's chunk)
            assert (got[:k] == alone[:k]).all(), (a, np.flatnonzero((got[:k] != alone[:k]).any((1, 2))).tolist())


@pytest.mark.parametrize("size", ["1B", "kev", "27B"])
def test_gdn_scan_tree(size: str) -> None:
    """GdnPrep and GdnScan tree (``tree``): a 192-token chunk of segments that each continue a prefix's state and conv
    state (a recurrent model's questions after a shared state: the prefix's 100 tokens run first, from zero), from
    multiples of 16 tokens (0, 48, 64, 80, 144; one of 3 tokens, one across the two 96-token GdnPrep calls), padding
    between them: each segment's o bit-identical to its tokens alone after the prefix (the unpacked designs: the same
    arithmetic from the same state), within the reference's tolerance of the cores' arithmetic; the layer's state left
    as the prefix's (the 27B: three v heads per k head, the L1's tightest)."""
    path = size_gguf(size)
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    L, T, t, pre = cfg.attention.index(False), 192, 96, 100
    img = QwenImage(g, cfg, layers=[L], vocab=COLS * 64)
    region = img.region(L, "gdn_in")
    lay = PG.plan_phase(img, region, T, pitch=PG.phase_pitch(img, "gdn_in", T)).layout
    blk = region.block("qkv")
    lengths = [37, 8, 3, 50, 20]
    starts = np.cumsum([0, *(-(-m // GP.C) * GP.C for m in lengths)])[:-1]
    n = pre + int(sum(lengths))
    tokens = llama_tokenize(path, essay("apple.txt"))[:n]
    G_ = golden(path, tokens, layers=(L,), names="linear_attn_qkv_mixed|alpha|beta", logits="none")
    qkv = bf16_round(np.asarray(G_["linear_attn_qkv_mixed", L], np.float32).reshape(n, -1))
    alpha = np.asarray(G_["alpha", L], np.float32).reshape(n, -1)
    alpha = alpha if GP.ab_f32(lay) else bf16_round(alpha)
    beta = bf16_round(np.asarray(G_["beta", L], np.float32).reshape(n, -1))
    sh = GdnDims(cfg)
    P = GP.scan_params(g, cfg, L, blk.rows)
    cw = np.asarray(g.tensor(f"blk.{L}.ssm_conv1d.weight").raw, np.float32)
    dt = np.asarray(g.tensor(f"blk.{L}.ssm_dt.bias").raw, np.float32).reshape(-1)
    A = np.asarray(g.tensor(f"blk.{L}.ssm_a").raw, np.float32).reshape(-1)
    N = lay.N

    def g_rows(sel: np.ndarray, at: np.ndarray) -> np.ndarray:
        """G (T rows, bf16 bits) with tokens sel in rows at."""
        Gb = np.zeros((T, N), np.uint16)
        for c in range(COLS):
            rows = blk.rows[c][blk.rows[c] >= 0]
            vh = gdn_v_heads(cfg, c)
            Gb[at[:, None], c * lay.pitch + lay.off["qkv"] + np.arange(rows.size)] = _bits(qkv[sel][:, rows])
            if GP.ab_f32(lay):
                a32 = np.ascontiguousarray(alpha[sel][:, vh], np.float32).view(np.uint16)
                Gb[at[:, None], c * lay.pitch + lay.off["alpha"] + np.arange(a32.shape[1])] = a32
                Gb[at[:, None], c * lay.pitch + lay.off["beta"] + np.arange(len(vh))] = _bits(beta[sel][:, vh])
            else:
                ab = np.concatenate([alpha[sel][:, vh], beta[sel][:, vh]], 1)
                Gb[at[:, None], c * lay.pitch + lay.off["ab"] + np.arange(ab.shape[1])] = _bits(ab)
        return Gb

    def setup(fused: FusedOperator, Gb: np.ndarray, cv: np.ndarray, gs: np.ndarray, m: np.ndarray) -> None:
        fused.get_buffer("P").view(np.uint8)[:P.size] = P
        fused.get_buffer("G").view(np.int16)[:] = Gb.reshape(-1).view(np.int16)
        c = fused.get_buffer("CV").view(np.int16)
        c[:] = 0
        c[:cv.size] = cv.reshape(-1).view(np.int16)
        fused.get_buffer("GS").view(np.float32)[:] = gs
        fused.get_buffer("M").view(np.float32)[:m.size] = m
        fused.sync_inputs()
        fused()
        fused.sync_outputs()
        fused.sync_scratch_from_device()

    prep, scan = GP.GdnPrepOperator(T=T, cfg=cfg, layout=lay), GP.GdnScanOperator(T=T, cfg=cfg, layout=lay)
    alone = FusedOperator(name="gdn_scan_tree_alone",
                          runlist=[(prep, "G", "CV", "P", "M", "PR"), (scan, "PR", "G", "CV", "P", "GS", "O")],
                          input_args=["G", "P", "M", "CV", "GS"], output_args=["O"]).compile()
    zero = np.zeros(alone.get_buffer("GS").view(np.float32).size, np.float32)
    setup(alone, g_rows(np.arange(pre), np.arange(pre)), np.zeros((3, N), np.uint16), zero,
          GP.GdnPrepOperator.mask(pre, T))
    s_p = alone.get_buffer("GS").view(np.float32).copy()  # (the prefix's state and conv state)
    cv_p = g_rows(np.arange(pre - 3, pre), np.arange(3))[:3]
    st_p = [ref.state_from_panels(s_p.reshape(COLS, -1)[c].reshape(-1, 1024), sh.hc) for c in range(COLS)]
    # the tree chunk: two GdnPrep calls of t tokens (the second's conv rows G's before it), the scan over both
    tp = GP.GdnPrepOperator(T=t, cfg=cfg, layout=lay, tree=True)
    ts = GP.GdnScanOperator(T=T, cfg=cfg, layout=lay, sub=t, tree=True)
    pr, mb = 2 * tp.n_pr, 2 * tp.MASK_ELEMS
    tree = FusedOperator(name="gdn_scan_tree",
                         runlist=[(tp, f"G[0:{2 * t * N}]", "CV", "P", f"M[0:{mb}]", f"PR[0:{pr}]"),
                                  (tp, f"G[{2 * t * N}:{4 * t * N}]", f"G[{2 * (t - 3) * N}:{2 * (t + 9) * N}]", "P",
                                   f"M[{mb}:{2 * mb}]", f"PR[{pr}:{2 * pr}]"),
                                  (ts, "PR", "G", "CV", "P", "GS", "O")],
                         input_args=["G", "P", "M", "CV", "GS"], output_args=["O"],
                         buffer_sizes={"M": 4 * tp.MASK_ELEMS}).compile()
    sel = np.arange(pre, n)
    at = np.concatenate([np.arange(a, a + m) for a, m in zip(starts, lengths, strict=True)])
    lo = np.full(at[-1] + 1, -1)  # (-1: the padding between segments)
    for a, m in zip(starts, lengths, strict=True):
        lo[a:a + m] = a
    setup(tree, g_rows(sel, at), cv_p, s_p, GP.GdnPrepOperator.mask(lo.size, T, lo, t, tree=True))
    O = tree.get_buffer("O").astype(np.float32).reshape(T, cfg.ssm_v_heads, 128)
    assert (tree.get_buffer("GS").view(np.float32) == s_p).all(), "the prefix's state changed"
    t0 = pre
    for a, m in zip(starts, lengths, strict=True):
        seg = np.arange(t0, t0 + m)
        t0 += m
        setup(alone, g_rows(seg, np.arange(m)), cv_p, s_p, GP.GdnPrepOperator.mask(m, T))
        got, one = O[a:a + m], alone.get_buffer("O").astype(np.float32).reshape(T, cfg.ssm_v_heads, 128)[:m]
        want = np.zeros((m, cfg.ssm_v_heads, 128), np.float32)
        for c in range(COLS):
            rows = blk.rows[c][blk.rows[c] >= 0]
            vh = gdn_v_heads(cfg, c)
            ab = np.concatenate([alpha[seg][:, vh], beta[seg][:, vh]], 1)
            cs = bf16_round(qkv[pre - 3:pre][:, rows])
            want[:, vh] = ref.core_gdn_scan(qkv=qkv[seg][:, rows], ab=ab, conv_state=cs, conv_w=cw[rows], dt=dt[vh],
                                            ssm_a=A[vh], state=st_p[c], n=m, eps=cfg.rms_norm_eps)[0]
        diff = np.flatnonzero((got != one).any((1, 2)))
        print(f"{size} segment {a} + {m}: {m - diff.size} of {m} rows bit-identical to alone; vs the cores' arithmetic "
              f"{rel_max(got, want):.2e} (alone {rel_max(one, want):.2e})")
        assert diff.size == 0, (a, diff[:8].tolist())
        assert rel_max(got, want) < 1e-2, a
