"""The Llama prefill on the NPU (models/llama/prefill.py; its GEMMs: prefill/test_gemm.py, its norms:
prefill/test_norm.py):

- the attention (prefill/attn/): ``PrepOperator`` then ``AttnOperator`` on random projections of a chunk
  at p0 after a cache the host filled, in both K formats and the models' head layouts (Qwen3's: q / k norms);
- the prefill program on 4-layer slices against the decode path (slow): the caches, the last token's output row and
  logits (Llama; Qwen3 0.6B Q4_1 and Qwen3-Embedding-4B: q / k norms, a hidden size of 2560 in padded K chunks;
  Qwen3-0.6B-PARO: rotated inputs; Llama-3.1-8B-PARO: gate and up in separate GEMMs at every sub-chunk size),
  and packed chunks on Qwen3-Embedding-0.6B Q8_0 (all-Q8_0 GEMMs).
"""

import re

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.decode import kv as KV
from artlite.gguf_model import GGUFFile
from artlite.model_config import llama_gguf
from artlite.operators import FusedOperator, bfp16
from artlite.operators.design import COLS
from artlite.prefill import attn as PA
from artlite.prefill.gemm import Layout

from .. import skeletons
from ..decode import kv_ref
from ..model_files import llama_path, require
from ..numerics import rel

A_BYTES = 9280  # the cache objects (the Q4_K_M images' tile size)
# (head_dim, query heads per KV head, K panels per record, chunk, its position, q / k norms with weights and Q hi + lo:
# Qwen3)
ATTN = [(64, 4, 2, 256, 128, False), (64, 4, 1, 512, 384, False),
        (128, 3, 1, 256, 0, False), (128, 3, 2, 256, 64, False), (128, 4, 2, 512, 128, False),
        (128, 3, 1, 1024, 64, False),
        (128, 4, 1, 64, 64, False),  # (a short chunk: 1 row)
        (128, 2, 2, 256, 0, True), (128, 2, 2, 1024, 64, True), (128, 4, 2, 256, 64, True)]


def _q_values(units: np.ndarray, hd: int, qp: int = 1) -> np.ndarray:
    """Q units (..., 72 hd / 8 qp) uint8 -> (..., 8 queries, hd) the values they hold (qp 2: hi + lo)."""
    lead = units.shape[:-1]
    v = bfp16.block_values(units.reshape(*lead, qp, hd // 8, 8, 9)).sum(-4)  # [db][query][8]
    return np.moveaxis(v, -3, -2).reshape(*lead, 8, hd)


def _layout(hd: int, qh: int) -> Layout:
    """The qkv GEMMs' output layout (``prefill.gemm``): per column [q heads | k | v], a pitch of whole 64 columns."""
    return Layout(-(-(qh + 2) * hd // 64) * 64, {"q": 0, "k": qh * hd, "v": (qh + 1) * hd})


@pytest.mark.parametrize(("hd", "qh", "kp", "T", "p0", "norm"), ATTN,
                         ids=[f"hd{a}-qh{b}-kp{c}-T{d}-p{e}{'-norm' if f else ''}" for a, b, c, d, e, f in ATTN])
def test_attn(hd: int, qh: int, kp: int, T: int, p0: int, norm: bool) -> None:
    """The Q units and the K / V records against their fp64 model (K hi + lo within the panels' ~14 bits, Q and single
    K and V within bfp16), the output panels against the exact attention (causal) of the cores' own operands (their Q
    units, the cache they read): within 1.5 x the error of the exact output rounded to bfp16 (P as single bfp16 panels).
    ``norm``: q and k RMS-normed per head with random weights per dim (Qwen3's: up to ~100) before RoPE, Q hi + lo
    (within its ~14 bits)."""
    shape = PA.Shape(hd, qh, kp, A_BYTES, 2 if norm else 1, 2 if norm else 1)
    max_pos = max(1024, p0 + T)
    n_groups = max_pos // shape.pg
    kvb = n_groups * shape.group
    lay = _layout(hd, qh)
    prep = PA.PrepOperator(T=T, shape=shape, layout=lay, kv_bytes=kvb, cs_positions=max_pos, norm=norm)
    attn = PA.AttnOperator(T=T, shape=shape, kv_bytes=kvb)
    fused = FusedOperator(name=f"pa_test{hd}_{qh}_{kp}{'_n' if norm else ''}",
                          runlist=[(prep, "G", "CS", "QS", "KV", *(["NW"] if norm else [])), (attn, "QS", "KV", "A")],
                          input_args=["G", "CS", *(["NW"] if norm else [])], output_args=["A"]).compile()
    gen = torch.Generator().manual_seed(p0 + hd + kp)
    inv = 500000.0 ** (-np.arange(0, hd, 2) / hd)
    cs = PA.cs_table(inv, max_pos)
    fused.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
    wq = (torch.rand(hd, generator=gen) * 4 + 0.5).double()
    wk = torch.exp(torch.randn(hd, generator=gen) * 1.5).double()  # (dims a thousand times apart)
    if norm:
        nw = np.zeros(PA.PrepOperator.nw_bytes(hd) // 4, np.float32)
        nw[:2 * hd] = torch.cat([wq, wk]).numpy()
        fused.get_buffer("NW").view(np.uint8)[:] = nw.view(np.uint8)
    kv = fused.get_buffer("KV").view(np.uint8).reshape(COLS, n_groups, shape.objects, A_BYTES)
    kv[:] = 0
    for c in range(COLS):  # (the cache before the chunk)
        k_c = torch.randn(p0, hd, generator=gen).numpy() * 2
        v_c = torch.randn(p0, hd, generator=gen).numpy()
        if p0:
            kv[c, :p0 // shape.pg] = kv_ref.kv_groups(k_c, v_c, A_BYTES, kp)
    q = torch.randn(T, COLS, qh, hd, generator=gen) * 2
    k = torch.randn(T, COLS, hd, generator=gen) * 2
    v = torch.randn(T, COLS, hd, generator=gen)
    G = np.zeros((T, lay.N), np.float32)
    for c in range(COLS):
        G[:, c * lay.pitch + lay.off["q"] + np.arange(qh * hd)] = q[:, c].reshape(T, -1)
        G[:, c * lay.pitch + lay.off["k"] + np.arange(hd)] = k[:, c]
        G[:, c * lay.pitch + lay.off["v"] + np.arange(hd)] = v[:, c]
    fused.get_buffer("G")[:] = G.reshape(-1).astype(bfloat16)
    fused.sync_inputs()
    fused.set_params(prep.params(p0) | attn.params(p0))
    fused()
    fused.sync_outputs()
    fused.sync_scratch_from_device()

    def rope(x: torch.Tensor, w: torch.Tensor | None = None) -> np.ndarray:  # x (T, ..., hd) bf16 values rotated (fp64)
        y = x.bfloat16().double().numpy().copy()
        if norm:  # (RMS-normed, times the weights)
            y = y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-6) * w.numpy()
        c_ = cs[p0:p0 + T, :hd // 2].astype(np.float64).reshape(T, *[1] * (y.ndim - 2), hd // 2)
        s_ = cs[p0:p0 + T, hd // 2:].astype(np.float64).reshape(c_.shape)
        a, b = y[..., :hd // 2].copy(), y[..., hd // 2:].copy()
        y[..., :hd // 2], y[..., hd // 2:] = a * c_ - b * s_, a * s_ + b * c_
        return y

    units = fused.get_buffer("QS").view(np.uint8)[:T // 8 * COLS * qh * shape.qunit]
    qv = _q_values(units.reshape(COLS, T // 8, qh, shape.qunit), hd, shape.qp)  # [column][token group][head][query][hd]
    qv = qv.transpose(0, 2, 1, 3, 4).reshape(COLS, qh, T, hd)
    want_q = rope(q, wq).transpose(1, 2, 0, 3) * shape.scale
    assert rel(qv, want_q) < (2e-4 if shape.qp == 2 else 1e-2)
    n = (p0 + T) // shape.pg
    Ks, Vs = {}, {}
    for c in range(COLS):
        Ks[c], Vs[c] = (np.asarray(x, np.float64) for x in KV.kv_from_groups(kv[c, :n], hd))
        assert rel(Ks[c][p0:], rope(k, wk)[:, c]) < (2e-4 if kp == 2 else 1e-2), c
        assert rel(Vs[c][p0:], v[:, c].bfloat16().double().numpy()) < 1e-2, c
    A = bfp16.from_panels(fused.get_buffer("A")[:attn.n_a], T, COLS * qh * hd).reshape(T, COLS, qh, hd)
    want = np.zeros((T, COLS, qh, hd))
    masked = np.arange(p0 + T)[None] > np.arange(p0, p0 + T)[:, None]
    for c in range(COLS):
        for h in range(qh):
            sc = qv[c, h].astype(np.float64) @ Ks[c].T  # (log2 units)
            sc[masked] = -np.inf
            pr = np.exp2(sc - sc.max(-1, keepdims=True))
            want[:, c, h] = (pr @ Vs[c]) / pr.sum(-1, keepdims=True)
    err = rel(A, want)
    eq = rel(bfp16.values(want.reshape(T, -1).astype(np.float32)).reshape(want.shape), want)
    print(f"attention {err:.2e} (the exact output rounded to bfp16: {eq:.2e}); QB, CR {shape.blocks}")
    assert err < 1.5 * eq


# (head_dim, query heads per KV head, K panels per record, q / k norms (Qwen3: Q, P hi + lo), chunk, history, window,
# segments (first token, tokens): starts inside a record, a group, at 32-token chunks of keys; the longest the window's)
# (the ring variant, ``ring``: the history's groups held in the memory tiles; ``lead``: the first segment a prompt every
# later row sees)
PACKED = [(128, 2, 2, True, 512, 0, 3, 0, [(0, 100), (128, 64), (192, 37), (230, 122), (352, 129)]),
          (128, 2, 2, True, 1024, 128, 4, 0, [(0, 193), (193, 7), (200, 120), (320, 190), (512, 193), (705, 300)]),
          (64, 4, 1, False, 1024, 0, 2, 0, [(0, 129), (129, 100), (256, 64), (320, 3), (323, 129), (452, 500)]),
          (128, 4, 2, False, 512, 64, 2, 0, [(0, 65), (96, 96), (192, 31), (223, 65), (320, 65)]),
          (128, 2, 2, True, 1024, 128, 4, 4, [(0, 193), (193, 7), (200, 120), (320, 190), (512, 193), (705, 300)]),
          (128, 2, 2, True, 2048, 128, 9, 0, [(0, 512), (512, 100), (612, 300), (912, 497), (1409, 3), (1412, 512),
                                              (1924, 124)]),
          (128, 2, 2, True, 2048, 128, 9, 4, [(0, 512), (512, 100), (612, 300), (912, 497), (1409, 3), (1412, 512),
                                              (1924, 124)]),
          (128, 2, 2, True, 1024, 0, 4, 0, [(0, 64), (64, 129), (193, 7), (200, 120), (320, 190), (512, 193)]),
          (128, 2, 2, True, 1024, 0, 4, 1, [(0, 64), (64, 129), (193, 7), (200, 120), (320, 190), (512, 193)])]
LEAD = {len(PACKED) - 2, len(PACKED) - 1}  # (the cases whose first segment is a lead)


@pytest.mark.parametrize(("hd", "qh", "kp", "norm", "T", "p0", "win", "ring", "segs", "lead"),
                         [(*c, 64 if i in LEAD else 0) for i, c in enumerate(PACKED)],
                         ids=[f"hd{a}-qh{b}-kp{c}{'-norm' if d else ''}-T{e}-p{f}-w{g}{f'-ring{h}' if h else ''}"
                              f"{'-lead' if i in LEAD else ''}" for i, (a, b, c, d, e, f, g, h, _) in enumerate(PACKED)])
def test_attn_packed(hd: int, qh: int, kp: int, norm: bool, T: int, p0: int, win: int, ring: int,
                     segs: list[tuple[int, int]], lead: int) -> None:
    """A packed chunk (``AttnOperator(window=)``: segments of the chunk, each computing its rows' attention over the
    history and its keys up to the row; rotary positions from p0 per segment, the prep's cos / sin rows written past the
    table's) against the exact attention of the cores' own operands, as ``test_attn``; a segment that starts at a
    32-token chunk of keys bit-identical to the same tokens run alone (the unpacked design at p0: the history, the
    segment's keys in the same chunks, the skipped ones adding nothing) up to its last whole V record. A segment too
    long for the window: padding (its rows see only themselves). The ring variant (``ring``) takes the window's key
    chunks in its slots' order, so it is held to the reference row by row instead of to the segments alone, as is a
    chunk with a lead (``lead``: its first segment, which every later row sees too)."""
    shape = PA.Shape(hd, qh, kp, A_BYTES, 2 if norm else 1, 2 if norm else 1)
    max_pos = max(1024, p0 + T)
    n_groups = max_pos // shape.pg
    kvb = n_groups * shape.group
    lay = _layout(hd, qh)
    prep = PA.PrepOperator(T=T, shape=shape, layout=lay, kv_bytes=kvb, cs_positions=max_pos + T, norm=norm)
    attn = PA.AttnOperator(T=T, shape=shape, kv_bytes=kvb, window=win, ring=ring)
    nw_arg = ["NW"] if norm else []
    fused = FusedOperator(name=f"pa_packed{hd}_{qh}_{kp}_{T}_{win}{'_n' if norm else ''}{f'_r{ring}' if ring else ''}",
                          runlist=[(prep, "G", "CS", "QS", "KV", *nw_arg), (attn, "QS", "KV", "A", "SEG")],
                          input_args=["G", "CS", "SEG", *nw_arg], output_args=["A"]).compile()
    segs = [(a, n) for a, n in segs if n <= (win - 1) * shape.pg + 1]  # (the rest padding: past the window's span)
    gen = torch.Generator().manual_seed(p0 + hd + kp + T)
    inv = 500000.0 ** (-np.arange(0, hd, 2) / hd)
    pos = np.arange(p0, p0 + T)  # (rotary positions; padding: its cache position)
    lo = np.arange(T)
    for a, n in segs:
        pos[a:a + n] = p0 + np.arange(n)
        lo[a:a + n] = a
    cs = PA.cs_table(inv, max_pos)
    rows = PA.cs_table(inv, max_pos + T)[pos]
    csb = np.concatenate([cs, rows])
    fused.get_buffer("CS").view(np.uint8)[:] = csb.view(np.uint8).reshape(-1)
    fused.get_buffer("SEG").view(np.uint8)[:] = attn.seg(lo)
    wq = (torch.rand(hd, generator=gen) * 4 + 0.5).double()
    wk = torch.exp(torch.randn(hd, generator=gen) * 1.5).double()
    nw = np.zeros(PA.PrepOperator.nw_bytes(hd) // 4, np.float32)
    nw[:2 * hd] = torch.cat([wq, wk]).numpy()
    if norm:
        fused.get_buffer("NW").view(np.uint8)[:] = nw.view(np.uint8)
    kv = fused.get_buffer("KV").view(np.uint8).reshape(COLS, n_groups, shape.objects, A_BYTES)
    kv[:] = 0
    hist = [(torch.randn(p0, hd, generator=gen).numpy() * 2, torch.randn(p0, hd, generator=gen).numpy())
            for _ in range(COLS)]
    for c in range(COLS):
        if p0:
            kv[c, :p0 // shape.pg] = kv_ref.kv_groups(*hist[c], A_BYTES, kp)
    q = torch.randn(T, COLS, qh, hd, generator=gen) * 2
    k = torch.randn(T, COLS, hd, generator=gen) * 2
    v = torch.randn(T, COLS, hd, generator=gen)

    def g_rows(sel: np.ndarray, n: int) -> np.ndarray:  # (the qkv output of the tokens sel, padded to n rows)
        G = np.zeros((n, lay.N), np.float32)
        for c in range(COLS):
            G[:len(sel), c * lay.pitch + lay.off["q"] + np.arange(qh * hd)] = q[sel, c].reshape(len(sel), -1)
            G[:len(sel), c * lay.pitch + lay.off["k"] + np.arange(hd)] = k[sel, c]
            G[:len(sel), c * lay.pitch + lay.off["v"] + np.arange(hd)] = v[sel, c]
        return G.reshape(-1)

    fused.get_buffer("G")[:] = g_rows(np.arange(T), T).astype(bfloat16)
    fused.sync_inputs()
    fused.set_params(prep.params(p0) | {PA.P_CS: 2 * hd * max_pos} | attn.params(p0, lead))
    fused()
    fused.sync_outputs()
    fused.sync_scratch_from_device()
    units = fused.get_buffer("QS").view(np.uint8)[:T // 8 * COLS * qh * shape.qunit]
    qv = _q_values(units.reshape(COLS, T // 8, qh, shape.qunit), hd, shape.qp)
    qv = qv.transpose(0, 2, 1, 3, 4).reshape(COLS, qh, T, hd)
    n = (p0 + T) // shape.pg
    A = bfp16.from_panels(fused.get_buffer("A")[:attn.n_a], T, COLS * qh * hd).reshape(T, COLS, qh, hd)
    want = np.zeros((T, COLS, qh, hd))
    keys = np.arange(p0 + T)
    seen = (keys[None] < p0) | ((keys[None] >= p0 + lo[:, None]) & (keys[None] <= p0 + np.arange(T)[:, None]))
    seen |= (keys[None] < p0 + lead) & (keys[None] <= p0 + np.arange(T)[:, None])
    for c in range(COLS):
        Kc, Vc = (np.asarray(x, np.float64) for x in KV.kv_from_groups(kv[c, :n], hd))
        for h in range(qh):
            sc = qv[c, h].astype(np.float64) @ Kc.T
            sc[~seen] = -np.inf
            pr = np.exp2(sc - sc.max(-1, keepdims=True))
            want[:, c, h] = (pr @ Vc) / pr.sum(-1, keepdims=True)
    valid = np.concatenate([np.arange(a, a + n) for a, n in segs])
    err = rel(A[valid], want[valid])
    eq = rel(bfp16.values(want[valid].reshape(len(valid), -1).astype(np.float32)).reshape(want[valid].shape),
              want[valid])
    print(f"packed attention {err:.2e} (the exact output rounded to bfp16: {eq:.2e}); QB, CR {shape.blocks}")
    assert err < 1.5 * eq
    if ring or lead:  # (row by row: a key of another segment or out of the window in one row shows there)
        w = want[valid].reshape(len(valid), -1)
        row_err = np.linalg.norm(A[valid].reshape(len(valid), -1) - w, axis=1) / np.linalg.norm(w, axis=1)
        row_eq = np.linalg.norm(bfp16.values(w.astype(np.float32)) - w, axis=1) / np.linalg.norm(w, axis=1)
        print(f"rows: worst {row_err.max():.2e} (its bfp16 rounding {row_eq[row_err.argmax()]:.2e}, the worst's "
              f"{row_eq.max():.2e})")
        assert (row_err < 2 * row_eq.max()).all()
        return
    for a, n in segs:  # (each segment alone: the unpacked design, the same tokens at p0)
        if a % 32:
            continue
        Ts = -(-n // shape.pg) * shape.pg
        prep1 = PA.PrepOperator(T=Ts, shape=shape, layout=lay, kv_bytes=kvb, cs_positions=max_pos, norm=norm)
        attn1 = PA.AttnOperator(T=Ts, shape=shape, kv_bytes=kvb)
        alone = FusedOperator(name=f"pa_alone{hd}_{qh}_{kp}_{Ts}{'_n' if norm else ''}",
                              runlist=[(prep1, "G", "CS", "QS", "KV", *nw_arg), (attn1, "QS", "KV", "A")],
                              input_args=["G", "CS", *nw_arg], output_args=["A"]).compile()
        alone.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
        if norm:
            alone.get_buffer("NW").view(np.uint8)[:] = nw.view(np.uint8)
        kv1 = alone.get_buffer("KV").view(np.uint8).reshape(COLS, n_groups, shape.objects, A_BYTES)
        kv1[:] = 0
        for c in range(COLS):
            if p0:
                kv1[c, :p0 // shape.pg] = kv_ref.kv_groups(*hist[c], A_BYTES, kp)
        alone.get_buffer("G")[:] = g_rows(np.arange(a, a + n), Ts).astype(bfloat16)
        alone.sync_inputs()
        alone.set_params(prep1.params(p0) | attn1.params(p0))
        alone()
        alone.sync_outputs()
        A1 = bfp16.from_panels(alone.get_buffer("A")[:attn1.n_a], Ts, COLS * qh * hd)
        m = n - n % 8  # (a V record's blocks span its 8 positions: a last record shared with the next segment rounds
        # its V otherwise, so only the rows before it are bit-identical)
        A1 = A1.reshape(Ts, COLS, qh, hd)[:m]
        bad = np.flatnonzero((A1 != A[a:a + m]).any((1, 2, 3)))
        assert bad.size == 0, f"segment {a} + {n}: rows {bad.tolist()} differ from it alone"


# (GGUF quantization, model size, K format, tokens, decode steps first; "qwen3:<name>": model_config.qwen3_gguf's file)
CACHES = [("Q4_K_M", "1B", "single", 300, 0), ("Q4_K_M", "1B", "hilo", 300, 128), ("Q4_K_M", "3B", "single", 600, 64),
          ("Q4_K_S", "8B", "hilo", 300, 0), ("Q4_1", "qwen3:0.6B", "hilo", 300, 64),
          ("Q4_K_M", "qwen3:embedding-4B", "hilo", 300, 64), ("PARO", "qwen3-0.6B-paro", "hilo", 300, 64),
          ("PARO", "llama-8B-paro", "single", 300, 64), ("Q4_K_M", "minicpm5:1B", "single", 600, 64),
          ("Q4_K_M", "minicpm5:2B", "hilo", 300, 0)]


@pytest.mark.slow
@pytest.mark.parametrize(("quant", "size", "kv_k", "n", "p0"), CACHES, ids=[f"{s}_{q}-{k}-n{n}-p{p}" for q, s, k, n, p in CACHES])
def test_prefill_caches(quant: str, size: str, kv_k: str, n: int, p0: int) -> None:
    """The prefill program (LlamaPrefill) on a slice of 4 layers leaves the caches the decode path leaves for the same
    essay tokens, up to the rounding of the two paths' GEMM inputs (single bfp16 panels here, exact-integer weights
    against hi / lo inputs there): p0 tokens as decode steps first (a prefill continued after a decode), then n in the
    planner's chunks; the last token's output row against the decode path's LM input, and its logits."""

    from models.llama.overlay import LlamaOverlay
    from models.llama.prefill import LlamaPrefill
    from models.tokenizer import BpeTokenizer

    from ..common import essay

    if quant == "PARO":  # (a checkpoint directory: its inputs rotated, ``prefill.rotate``)
        from artlite.hf_model import HfModel
        from artlite.model_config import checkpoint

        path = checkpoint(size)
        require(path)
        g = HfModel(path)
    else:
        path = llama_path(quant, size)
        g = GGUFFile(path)
    layers = [0, 1, 2, 3]
    ids = BpeTokenizer(g).encode(essay("apple.txt"))[:p0 + n]
    x = g.rows("token_embd.weight", ids)
    ov = LlamaOverlay(g, layers=layers, vocab=2048, max_positions=1024, kv_k=kv_k)
    ov.load()
    for t in range(0, p0 + n - 1, 4):  # the decode path
        ov.step(x[t:min(t + 4, p0 + n - 1)], t, logits=False)
    want_l = ov.step(x[p0 + n - 1:], p0 + n - 1)[0].astype(np.float32)
    want_h = ov.hidden(-1, 0)
    want = {L: ov.read_kv(L, range(p0 + n)) for L in layers}
    ov.reset()
    for t in range(0, p0, 4):
        ov.step(x[t:t + 4], t, logits=False)
    pf = LlamaPrefill(ov).compile().bind()
    t = p0
    for T in pf.plan(p0, n):
        m = min(T, p0 + n - t)
        pf.run(x[t:t + m], t, T)
        t += m
    assert t == p0 + n
    worst = {}
    for L in layers:
        k, v = ov.read_kv(L, range(p0 + n))
        worst[f"K.{L}"], worst[f"V.{L}"] = rel(k, want[L][0]), rel(v, want[L][1])
    h = pf.hidden(m - 1)
    worst["hidden"] = rel(h, want_h)
    worst["logits"] = rel(ov.logits_of(h).astype(np.float32), want_l)
    print({k: round(v, 4) for k, v in worst.items()})
    assert all(v < 0.06 for v in worst.values()), worst


@pytest.mark.slow
def test_prefill_sequences() -> None:
    """Two sequences on one device, each prefilled into separate caches (``select``: prompts that end inside a record,
    so the next step reads the open record's V panels: record mode), then decode steps: one sequence alone at first
    (from its ring by then), then both in joint steps (the other's first one still in record mode), some with a second
    slot: every slot's logits and LM-head input, and each sequence's caches at the end, are those of the sequence alone
    (its prefill, then steps of one), bit for bit."""
    from artlite.decode.step import Part
    from models.llama.overlay import LlamaOverlay
    from models.llama.prefill import LlamaPrefill
    from models.tokenizer import BpeTokenizer

    from ..common import essay

    path = llama_path("Q4_K_M", "1B")
    g = GGUFFile(path)
    layers, NP, G = [0, 1, 2, 3], (67, 141), 40  # (the prompts' tokens, the generated ones)
    ids = BpeTokenizer(g).encode(essay("apple.txt"))
    xs = [np.asarray(g.rows("token_embd.weight", ids[400 * s:400 * s + n + G]), np.float32) for s, n in enumerate(NP)]
    ov = LlamaOverlay(g, layers=layers, vocab=2048, max_positions=1024, sequences=2)
    ov.load()
    pf = LlamaPrefill(ov).compile().bind()

    def prompt(s: int, seq: int) -> None:  # (sequence ``seq`` starts over with prompt s)
        ov.select(seq)
        ov.reset()
        t = 0
        for T in pf.plan(0, NP[s]):
            m = min(T, NP[s] - t)
            pf.run(xs[s][t:t + m], t, T)
            t += m
        assert t == NP[s]

    def slots(n: int) -> list[np.ndarray]:
        lg = np.asarray(ov._npu_logits(n)).view(np.uint16)
        return [np.concatenate([lg[i], ov.hidden(-1, i).view(np.uint32)], dtype=np.int64) for i in range(n)]

    def caches(s: int, seq: int) -> list[np.ndarray]:
        ov.select(seq)
        return [a for L in layers for a in ov.read_kv(L, range(NP[s] + G))]

    want, kept = [], []
    for s in range(2):  # (alone, as sequence 0: the prefill, then steps of one)
        prompt(s, 0)
        row = []
        for p in range(NP[s], NP[s] + G):
            ov.step(xs[s][p:p + 1], p)
            row.append(slots(1)[0])
        want.append(row)
        kept.append(caches(s, 0))

    prompt(0, 0)
    prompt(1, 1)
    assert all(0 in ov.vrings[s].from_prefill for s in range(2)), "both sequences' caches as their prefills left them"
    pos = list(NP)
    ov.select(0)
    for _ in range(3):  # (sequence 0 alone: its rings hold its open record from here on)
        ov.step(xs[0][pos[0]:pos[0] + 1], pos[0])
        assert np.array_equal(slots(1)[0], want[0][pos[0] - NP[0]])
        pos[0] += 1
    step = 0
    while min(p - n for p, n in zip(pos, NP)) < G:
        take = [(s, min(1 + (step + s) % 3 // 2, NP[s] + G - pos[s])) for s in ((1, 0) if step % 2 else (0, 1))]
        take = [(s, n) for s, n in take if n]
        parts = tuple(Part(s, pos[s], n) for s, n in take)
        ov.step(np.concatenate([xs[s][pos[s]:pos[s] + n] for s, n in take]), parts)
        got = slots(sum(n for _, n in take))
        at = [(s, pos[s] + k - NP[s]) for s, n in take for k in range(n)]
        bad = [(s, i) for x, (s, i) in zip(got, at, strict=True) if not np.array_equal(x, want[s][i])]
        assert not bad, f"joint step {step} {parts}: (sequence, generated token) {bad} differ from the sequence alone"
        for s, n in take:
            pos[s] += n
        step += 1
    for s in range(2):
        assert all(np.array_equal(a, b) for a, b in zip(caches(s, s), kept[s], strict=True)), f"caches of sequence {s}"


def test_chunk_params_to_the_end() -> None:
    """Every chunk size at every start the planner may give it (``fits``: within the caches) takes its runtime
    parameters (Llama 1B at 4096 positions, the largest chunk among its sizes; no dispatch). A
    library's parameter has one range, its largest chunk's: the caches' padding (``KV_PAD``) extends it to every
    smaller chunk at the caches' end (with a pad short of the largest chunk, a 256-token chunk of a 32K prompt at
    31808 of 32768 positions was refused: its attention's P_FO)."""

    from models.llama.overlay import LlamaOverlay
    from models.llama.prefill import LlamaPrefill

    path = llama_gguf("Q4_K_M", "1B")
    require(path)
    ov = LlamaOverlay(GGUFFile(path), max_positions=4096)
    ov.load()
    pf = LlamaPrefill(ov).compile().bind()
    assert max(pf.sizes) == 4096
    refused = []
    for T in pf.sizes:
        for p0 in range(0, 4096 - T + 1, pf.group):
            assert pf.fits(T, p0)
            try:
                pf.lib.set_params(pf.params(T, p0))
            except ValueError as e:
                refused.append((T, p0, str(e)))
    assert not refused, (len(refused), refused[:3])


@pytest.mark.parametrize("fmt", ["Q5_K", "Q6_K", "Q8_0", "IQ4_XS"])
def test_output_types(fmt: str) -> None:
    """(host only) Llama 3.1 8B with its o and down in another format (its Q5_K_M, Q6_K and Q8_0 files): o stays one GEMM
    over its whole K at every sub-chunk size (the norm after it adds one delta), whatever parts down runs in, and the
    operators render."""
    from models.llama.overlay import LlamaOverlay
    from models.llama.prefill import LlamaPrefill

    g = GGUFFile(skeletons.path(llama_gguf("Q4_K_S", "8B")))
    for n, (dims, _, *rest) in g.tensor_info.items():
        if re.search(r"attn_output\.|ffn_down", n):
            g.tensor_info[n] = (dims, fmt, *rest)
    pf = LlamaPrefill(LlamaOverlay(g, layers=[0, 1]))
    for op in {id(op): op for rl in pf.runlists.values() for op, *_ in rl}.values():
        assert op.kernel_source() is not None


# (history: a shared prefix in the caches, of up to RING_HOLD groups the ring attention's, longer the window's;
# segments' lengths: starts at 32-token key chunks and inside them, inside sub-chunks and records)
PACKED_SLICE = [(0, [192, 64, 45, 107, 120, 96, 200, 150]), (64, [100, 28, 300, 37, 199, 280]),
                (128, [100, 28, 300, 37, 199, 280])]


@pytest.mark.slow
@pytest.mark.parametrize(("p0", "lengths"), PACKED_SLICE, ids=[f"p{p}" for p, _ in PACKED_SLICE])
def test_prefill_packed(p0: int, lengths: list[int]) -> None:
    """A packed chunk (``LlamaPrefill.run_packed``) on a 4-layer slice of Qwen3-Embedding-0.6B (Q8_0) against each of
    its segments run alone in a chunk of the same size at p0 (after the same history: a shared prefix): the first
    layer's K records bit-identical; V's blocks span a record's 8 positions, so a segment that starts at a record has
    its V records bit-identical but one shared with the next segment (whose values set its exponents) and one that
    starts inside a record all of them rounded otherwise; every row within ~2% of the rows' largest (that V, the
    attention's key chunks); with the window attention the rows of a segment that starts at a 32-token chunk of keys
    up to its last V record bit-identical (the ring attention takes the key chunks in another order)."""

    from artlite.model_config import qwen3_gguf
    from models.llama.overlay import LlamaOverlay
    from models.llama.prefill import LlamaPrefill
    from models.tokenizer import BpeTokenizer

    from ..common import essay, sized

    path = qwen3_gguf("embedding-0.6B")
    require(path)
    g = GGUFFile(path)
    T = 1024
    ids = BpeTokenizer(g).encode(essay("apple.txt"))[:p0 + sum(lengths)]
    x = g.rows("token_embd.weight", ids)
    ov = LlamaOverlay(g, layers=[0, 1, 2, 3], vocab=2048, max_positions=2048, kv_k="hilo")
    ov.load()
    pf = sized(LlamaPrefill, (64, T))(ov, readout=True).compile().bind()
    if p0:
        pf.run(x[:p0], 0, 64 if p0 <= 64 else T)
    starts = np.cumsum([0, *lengths])[:-1]
    xs = [x[p0 + a:p0 + a + n] for a, n in zip(starts, lengths, strict=True)]
    alone = []
    for xi in xs:
        pf.run(xi, p0, T)
        alone.append((pf.hidden(0, len(xi)), ov.read_kv(0, range(p0, p0 + len(xi)))))
    pos = np.concatenate([p0 + np.arange(n) for n in lengths])
    pf.run_packed(np.concatenate(xs), p0, pos, np.repeat(starts, lengths), T)
    shared = {r for a in starts[1:] if a % 8 for r in range(a - a % 8, a - a % 8 + 8)}  # (records of two segments)
    worst = 0.0
    for a, n, (want, (kw, vw)) in zip(starts, lengths, alone, strict=True):
        k, v = ov.read_kv(0, range(p0 + a, p0 + a + n))
        assert (k == kw).all(), a
        dv = {int(a + i) for i in np.flatnonzero((v != vw).reshape(COLS, n, -1).any(-1).any(0))}
        assert a % 8 or dv <= shared, (a, sorted(dv - shared))
        got = pf.hidden(int(a), n)
        err = float(np.abs(got - want).max() / np.abs(want).max())
        same = int((got == want).all(1).sum())
        print(f"segment {a} + {n}: max |d| {err:.2e} of the rows' largest, {same} of {n} rows bit-identical")
        worst = max(worst, err)
        if a % 32 == 0 and not pf._ring(T, p0):
            m = n - n % 8
            assert (got[:m] == want[:m]).all(), (a, n, np.flatnonzero((got[:m] != want[:m]).any(1)).tolist())
    print("ring attention" if pf._ring(T, p0) else "window attention")
    assert worst < 0.025, worst
