"""The prefill attention on gpt-oss's shapes (prefill/attn/ with ``Shape(64, 8, qp=2, per=1, sink=True, logit_scale=m^2)``): a
KV head a column with its 8 query heads, no q / k norm, YaRN's attention factor m squared in the scores' constant (the
cached K the rotated ones without it), 64 learned sinks a layer (the SK argument), full layers and sliding-window layers
of 128 positions (keys p - 127 .. p, the cache after a guard of one group), linear or a ring (its guard the mirror of the
last slot). On random projections of a chunk at p0 after a cache the host filled: the Q units and the K / V records
against their fp64 model, the output panels against the exact attention with sinks of the cores' own operands.

Host only: ``test_sinks_walk``, where stream B's walk leaves the SK argument's values."""

import math

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.decode import kv as KV
from artlite.operators import FusedOperator, bfp16
from artlite.operators.design import COLS
from artlite.prefill import attn as PA
from artlite.prefill.gemm import Layout

from .. import dma_model
from ..decode import kv_ref
from ..numerics import rel

A_BYTES = 9216  # the cache objects (the images' tile size)
HD, QH = 64, 8
M = 1.3465736  # YaRN's attention factor of gpt-oss
WIN = 128  # the sliding window in positions
RING = 20  # groups of a ring's cache
LAYOUT = Layout(640, {"q": 0, "k": 512, "v": 576})  # (the qkv GEMMs' layout: per column [8 q heads | k | v])


def _shape(kp: int) -> PA.Shape:
    return PA.Shape(HD, QH, kp, A_BYTES, 2, sink=True, logit_scale=M * M)


@pytest.mark.parametrize(("hd", "qh", "per"), [(64, 8, 1), (128, 4, 2), (64, 4, 1)], ids=["64heads", "32heads-per2", "32heads"])
def test_sinks_walk(hd: int, qh: int, per: int) -> None:
    """The SK argument through stream B's walk: a column's core reads its heads' sinks times log2 e as the fp32 values
    qh c + h of its first object."""
    shape = PA.Shape(hd, qh, 2, A_BYTES, per=per, sink=True)
    attn = PA.AttnOperator(T=512, shape=shape, kv_bytes=8 * shape.group)
    sk = np.random.default_rng(qh * per).random(COLS * qh) * 12 - 4
    want = (sk / math.log(2)).astype(np.float32)
    arg = attn.sinks(sk).view(bfloat16)
    assert arg.size == attn.n_sk == shape.unit
    if sk.size <= 36:  # (at the start of the argument)
        assert np.array_equal(arg.view(np.float32)[:sk.size], want) and not arg.view(np.uint16)[2 * sk.size:].any()
    stream = dma_model.send(dma_model.receive(arg.view(np.uint16), shape.unit), attn.b_walk())
    u = np.ascontiguousarray(stream[:shape.unit // 2]).view(np.float32)  # (the core's first object: a unit)
    for c in range(COLS):
        assert np.array_equal(u[qh * c:qh * c + qh], want[qh * c:qh * c + qh]), c


def _q_values(units: np.ndarray) -> np.ndarray:
    """Q units (..., 2 x 72 HD / 8) uint8 -> (..., 8 queries, HD) the values they hold (hi + lo panels)."""
    v = bfp16.block_values(units.reshape(*units.shape[:-1], 2, HD // 8, 8, 9)).sum(-4)  # [db][query][8]
    return np.moveaxis(v, -3, -2).reshape(*units.shape[:-1], 8, HD)


# (sliding window (False: a full layer), K panels, chunk, its position, a ring of RING groups): the window's history
# (none, one group, 32), a ring's slots (at slot 0 the group before the chunk is the guard's mirror), a full layer's history
CASES = [(True, 2, 128, 0, False), (True, 2, 256, 128, False), (True, 2, 1024, 4096, False), (True, 2, 2048, 4096, False),
         (True, 2, 256, 0, True), (True, 2, 128, 4096, True), (True, 2, 256, 2560, True), (True, 2, 2048, 5120, True),
         (True, 1, 256, 0, False), (True, 1, 1024, 128, False), (True, 1, 256, 2560, True),
         (False, 2, 256, 0, False), (False, 2, 256, 2048, False), (False, 2, 2048, 0, False),
         (False, 2, 2048, 2048, False), (False, 2, 256, 8192, False), (False, 2, 2048, 8192, False),
         (False, 1, 256, 2048, False), (False, 1, 2048, 0, False)]


@pytest.mark.parametrize(("swa", "kp", "T", "p0", "ring"), CASES,
                         ids=[f"{'swa' if a else 'full'}-k{b}-T{c}-p{d}{'-ring' if e else ''}" for a, b, c, d, e in CASES])
def test_attn(swa: bool, kp: int, T: int, p0: int, ring: bool) -> None:
    """(the sliding-window layers' guard is junk at p0 0: their first rows' window must not reach it)"""
    shape = _shape(kp)
    pg, wrap, guard = shape.pg, RING if ring else 0, 1 if swa else 0
    g0, gt = p0 // pg, T // pg
    n_groups = guard + (wrap or g0 + gt)
    kvb, kv0 = n_groups * shape.group, guard * shape.group
    max_pos = p0 + T
    prep = PA.PrepOperator(T=T, shape=shape, layout=LAYOUT, kv_bytes=kvb, cs_positions=max_pos, kv0=kv0, wrap=wrap)
    attn = PA.AttnOperator(T=T, shape=shape, kv_bytes=kvb, swa=WIN if swa else 0, kv0=kv0, wrap=wrap)
    fused = FusedOperator(name=f"goa_{'s' if swa else 'f'}{kp}{'r' if ring else ''}", input_args=["G", "CS", "SK"],
                          output_args=["A"], runlist=[(prep, "G", "CS", "QS", "KV"),
                                                      (attn, "QS", "KV", "A", "SK")]).compile()
    gen = torch.Generator().manual_seed(p0 + T + kp + 2 * swa + ring)
    inv = 150000.0 ** (-np.arange(0, HD, 2) / HD)
    cs = PA.cs_table(inv, max_pos)
    fused.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
    sk = (torch.rand(COLS * QH, generator=gen) * 12 - 4).numpy()
    fused.get_buffer("SK").view(np.uint8)[:] = attn.sinks(sk)
    kv = fused.get_buffer("KV").view(np.uint8)[:COLS * kvb].reshape(COLS, n_groups, shape.objects, A_BYTES)
    kv[:] = torch.randint(0, 256, kv.shape, generator=gen, dtype=torch.uint8).numpy()  # (never-written slots: junk)

    def slot(g: int) -> int:  # (group g's place in a KV head's cache)
        return guard + (g % wrap if wrap else g)

    first = max(0, g0 + gt - wrap) if wrap else 0  # (a ring's oldest group after the chunk)
    Kh, Vh = [], []  # (the cache before the chunk, positions 0 .. p0 - 1 as stored)
    for c in range(COLS):
        k_h = torch.randn(p0, HD, generator=gen).numpy() * 2
        v_h = torch.randn(p0, HD, generator=gen).numpy()
        groups = kv_ref.kv_groups(k_h, v_h, A_BYTES, kp) if p0 else np.zeros((0, shape.objects, A_BYTES), np.uint8)
        for g in range(first, g0):
            kv[c, slot(g)] = groups[g]
        if wrap and g0 >= wrap:  # (the guard: the mirror of the last slot, written by the chunk before the wrap)
            kv[c, 0] = kv[c, wrap]
        k_s, v_s = KV.kv_from_groups(groups, HD) if p0 else (np.zeros((0, HD), np.float32),) * 2
        Kh.append(k_s)
        Vh.append(v_s)
    q = torch.randn(T, COLS * QH, HD, generator=gen) * 2  # (head 8 c + h: column c's)
    k = torch.randn(T, COLS, HD, generator=gen) * 2
    v = torch.randn(T, COLS, HD, generator=gen)
    G = np.zeros((T, COLS * LAYOUT.pitch), np.float32)
    for c in range(COLS):
        o = c * LAYOUT.pitch
        G[:, o + np.arange(QH * HD)] = q[:, QH * c:QH * c + QH].reshape(T, -1)
        G[:, o + LAYOUT.off["k"] + np.arange(HD)] = k[:, c]
        G[:, o + LAYOUT.off["v"] + np.arange(HD)] = v[:, c]
    fused.get_buffer("G")[:] = G.reshape(-1).astype(bfloat16)
    fused.sync_inputs()
    fused.set_params(prep.params(p0) | attn.params(p0))
    fused()
    fused.sync_outputs()
    fused.sync_scratch_from_device()

    def rope(x: torch.Tensor) -> np.ndarray:  # x (T, heads, HD) bf16 values rotated (fp64)
        y = x.bfloat16().double().numpy().copy()
        c_ = cs[p0:p0 + T, :HD // 2].astype(np.float64)[:, None]
        s_ = cs[p0:p0 + T, HD // 2:].astype(np.float64)[:, None]
        a, b = y[..., :HD // 2].copy(), y[..., HD // 2:].copy()
        y[..., :HD // 2], y[..., HD // 2:] = a * c_ - b * s_, a * s_ + b * c_
        return y

    def floor(x: np.ndarray, planes: int) -> float:  # (the error of x's single bfp16 panels; hi + lo: 2e-4)
        return 2e-4 if planes == 2 else 1.05 * rel(bfp16.values(x.reshape(-1, x.shape[-1])).reshape(x.shape), x)

    qs = fused.get_buffer("QS").view(np.uint8)[:prep.n_qs * 2].reshape(COLS, T // 8, QH, shape.qunit)
    qv = _q_values(qs).transpose(0, 2, 1, 3, 4).reshape(COLS * QH, T, HD)  # [head][query][HD]
    want_q = rope(q).transpose(1, 0, 2) * shape.scale
    assert rel(qv, want_q) < floor(want_q, 2)
    err_num = err_den = eq_num = 0.0
    A = bfp16.from_panels(fused.get_buffer("A")[:attn.n_a], T, COLS * QH * HD).reshape(T, COLS * QH, HD)
    qpos = np.arange(p0, p0 + T)[:, None]
    lo = max(0, p0 - WIN + 1) if swa else 0  # (the first key any row sees)
    kpos = np.arange(lo, p0 + T)[None]
    masked = (kpos > qpos) | ((qpos - kpos >= WIN) if swa else False)
    k_rot, v_bf = rope(k), v.bfloat16().double().numpy()
    for c in range(COLS):
        chunk = np.stack([kv[c, slot(g)] for g in range(g0, g0 + gt)])
        k_s, v_s = KV.kv_from_groups(chunk, HD)
        assert rel(k_s, k_rot[:, c]) < floor(k_rot[:, c], kp), c  # (without m)
        assert rel(v_s, v_bf[:, c]) < 1e-2, c
        Ks = np.concatenate([Kh[c], k_s])[lo:].astype(np.float64)
        Vs = np.concatenate([Vh[c], v_s])[lo:].astype(np.float64)
        for h in range(QH):
            hq = QH * c + h
            sc = qv[hq].astype(np.float64) @ Ks.T
            sc[masked] = -np.inf
            s2 = float(np.float32(sk[hq] / math.log(2)))  # (the sink in log2 units, as the SK argument holds it)
            mx = np.maximum(sc.max(-1, keepdims=True), s2)
            pr = np.exp2(sc - mx)
            want = (pr @ Vs) / (pr.sum(-1, keepdims=True) + np.exp2(s2 - mx))
            err_num += float(((A[:, hq] - want) ** 2).sum())
            eq_num += float(((bfp16.values(want.astype(np.float32)) - want) ** 2).sum())
            err_den += float((want ** 2).sum())
    err, eq = math.sqrt(err_num / err_den), math.sqrt(eq_num / err_den)
    print(f"attention {err:.2e} (the exact output rounded to bfp16: {eq:.2e}, {err / eq:.2f}x); QB, CR {shape.blocks}")
    # (single P panels add their rounding to the output's: 1.05-1.17x of it over 64 rows a head and more)
    assert err < 1.3 * eq
