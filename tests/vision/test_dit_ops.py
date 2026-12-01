"""The DiT's gated residual GEMM on the design of its own (``VisionDesign(dit=True, gate=True)``: 2 496 B off the
resident, role x's ``gres`` on): ``y = bf16(gate * (x W^T) + r)`` at a block's shape and the dispatch's effective TFLOPS.

The memtile is the budget: the output's C tiles (N/80 * ct_bytes(m)) + the residual's (the same) + the input's A panels
(K/8 * T/8 * 72) fit 512 KB. m 16 ntile 1: N 320 -> 81 KB, 1280 -> 115 KB, 3200 -> 288 KB; the wide GEMM of a block
runs at m 64 with N split (3200 = 960 + 960 + 960 + 320: 476 KB), 512 tokens a weight pass instead of 128.
"""

from __future__ import annotations

import statistics

import numpy as np
import pytest
import torch

from artlite.vision import core as K
from artlite.vision import design as D
from artlite.vision import layout as L
from artlite.vision.device import VisionDevice
from artlite.vision.ops import ROPE2_TAB, Apply, Gemm, Out
from artlite.vision.seq import ColOps, MemTask

from ..numerics import rel_native
from .ops_ref import q
from .test_ops import drains, fills, gemm_rows, merge

COLS, ROWS = 8, 4
SD15_TFLOPS = 6.5  # (the shared overlay's measured SD 1.5 UNet, for the dispatch's effective TFLOPS)


@pytest.fixture(scope="module")
def dit_npu() -> VisionDevice:
    """The DiT's own design, its pages (``ln`` / ``r`` / ``s``) and the gate's role ``x``."""
    return VisionDevice(D.VisionDesign(gate=True, dit=True, roles=("ln", "r", "s")))


# (m, ntile, K, N, res, gate): the shape the shared tests run, the DiT's three widths at m 16, and the shape a block's
# wide GEMM runs at (m 64, N split to 960); the gate's own case last (role x's page load: see its xfail).
CASES = [(16, 1, 2560, 320, False, False), (16, 1, 3200, 320, True, False), (16, 1, 3200, 1280, True, False),
         (16, 1, 3200, 3200, True, False), (64, 1, 3200, 960, True, False), (16, 1, 3200, 320, True, True)]


@pytest.mark.parametrize("m, ntile, K, N, res, gate", [
    pytest.param(*c) for c in CASES])
def test_dit_gated_gemm(dit_npu: VisionDevice, m: int, ntile: int, K: int, N: int, res: bool, gate: bool) -> None:
    """Within 2e-2 of the bf16 reference and cos >= 0.999; the dispatch's steady time (5 runs, median) and TFLOPS."""
    torch.manual_seed(0)
    T = m * ntile
    x = torch.randn(COLS * T, K)
    w = torch.randn(N, K) / K ** 0.5
    r = torch.randn(COLS * T, N)
    gv = torch.rand(N).bfloat16().float() * 0.5 + 0.5  # (the modulation is bf16: the command carries the same)
    X, RES = 0, K // 8 * T // 8 * L.PANEL
    Y = RES + N // 80 * ntile * L.ct_bytes(m)
    g = Gemm(m=m, ntile=ntile, K=K, N=N, x=X, y=Y, res=RES if res else None, out=Out.BF16,
             gate=gv.numpy() if gate else None)
    ybytes = N // 80 * ntile * L.ct_bytes(m)
    s = dit_npu.seq()
    f = [fills(dit_npu, "x", [L.panels(x[c * T:(c + 1) * T].numpy()) for c in range(COLS)], X)]
    if res:
        f.append(fills(dit_npu, "r", [L.ctiles(r[c * T:(c + 1) * T].numpy(), m) for c in range(COLS)], RES))
    s.op(merge(*f), {})
    s.op({c: g.col_ops() for c in range(COLS)}, gemm_rows(dit_npu, "w", g, w, None))
    s.op(drains(dit_npu, "y", ybytes, Y), {})
    tr = dit_npu.transaction(s)
    for _ in range(5):
        dit_npu.run(tr)
    dt = statistics.median(list(tr.durations)[1:])  # (the first dispatch maps the buffers and runs the prologue)
    y = np.concatenate([L.from_ctiles(yb, T, N, m)
                        for yb in dit_npu.read("y", COLS * ybytes).reshape(COLS, ybytes)])
    ref = q(x) @ q(w).T * (gv[None, :] if gate else 1.0)
    if res:
        ref = ref + r.bfloat16().float()  # (the C tile holds the residual in bf16)
    ref = ref.bfloat16().float()
    rel = rel_native(torch.from_numpy(y), ref)
    cos = float(torch.nn.functional.cosine_similarity(torch.from_numpy(y).flatten(), ref.flatten(), dim=0))
    flops = 2 * COLS * T * K * N  # (the dispatch: COLS columns of T tokens)
    tf = flops / dt / 1e12
    print(f"  m {m} K {K} N {N} res {res} gate {gate}: t {dt * 1e6:.0f} us  {tf:.2f} TFLOPS (SD 1.5 {SD15_TFLOPS})  "
          f"rel-L2 {rel:.3e}  cos {cos:.6f}")
    assert rel <= 0.02 and cos >= 0.999


def _fold(gamma: torch.Tensor, beta: torch.Tensor, scale: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """The AdaLN fold a step patches into an apply's coefficients: gamma * (1 + scale), beta + shift, fp32."""
    return (gamma * (1 + scale)).float().numpy(), beta.float().numpy()


def test_dit_wide_norm(dit_npu: VisionDevice) -> None:
    """The DiT's 3200-channel RMSNorm with the AdaLN fold, at m 64 as four GEMMs (960 / 960 / 960 / 320 channels) whose
    LayerNorm record accumulates across them (ST_KEEP: one record over the whole width), their C tiles to their own DDR
    images and back, then one apply per part (240 channels a core row, 80 for the tail) reading that one record, its
    panels drained per part (a part's panel region, 60 480 B, reused down the round).

    The gate is the rms the apply used, recovered from its output (z - b = a (y g), a = 1 / rms) against the whole
    width's (<= 1e-3), and the output against fp64 (<= 9e-3: the C tiles and the apply's output are bf16)."""
    torch.manual_seed(9)
    m, K_, parts = 64, 320, (960, 960, 960, 320)
    C = sum(parts)
    x = torch.randn(COLS * m, K_)
    w = torch.randn(C, K_) / K_ ** 0.5
    gamma = 1 + 0.3 * torch.randn(C)
    scale = torch.rand(C).bfloat16().float() * 0.5
    beta = torch.randn(C).bfloat16().float() * 0.2
    g2, b2 = _fold(gamma, beta, scale)
    X = 0
    A = K_ // 8 * m // 8 * L.PANEL
    nys = [p // 80 * L.ct_bytes(m) for p in parts]
    npn = 10 * L.PANEL * (m // 8)  # (a 80-channel block's panels for m tokens: 10 kb of 8 token panels)
    zp = max(p // 80 for p in parts) * npn  # (a part's panels, the panel region reused per part)
    Ys = [A, A + max(nys)]
    REC = Ys[1] + max(nys)
    Z = REC + ROWS * D.OCH
    gs = [Gemm(m=m, ntile=1, K=K_, N=p, x=X, y=Ys[k % 2], out="bf16", stats="ln", rec=REC,
               stf=0 if k == 0 else K.ST_KEEP) for k, p in enumerate(parts)]
    base = [sum(parts[:k]) for k in range(len(parts))]
    apps = [Apply(m=m, nblk=p // 80 // ROWS, mode="rms", x=Ys[k % 2], y=Z, ntile=1, rec=REC, C=C)
            for k, p in enumerate(parts)]
    s = dit_npu.seq()
    s.op(fills(dit_npu, "x", [L.panels(x[c * m:(c + 1) * m].numpy()) for c in range(COLS)], X), {})
    for rnd in range(2):  # (two rounds of two parts: the C-tile regions are reused across the rounds)
        for k in range(2 * rnd, 2 * rnd + 2):
            p, nk = parts[k], nys[k]
            dit_npu.alloc(f"yd{k}", COLS * nk)
            s.op({c: gs[k].col_ops() for c in range(COLS)},
                 gemm_rows(dit_npu, f"w{k}", gs[k], w[base[k]:base[k] + p], None))
            s.op({c: ColOps(drains=[MemTask([{"addr": Ys[k % 2], "nwords": nk // 4}],
                                         ddr=(dit_npu.address(f"yd{k}", c * nk), nk, None))]) for c in range(COLS)}, {})
        s.ddr_sync()
    dit_npu.alloc("ap", len(parts) * ROWS * 2 * D.Q)
    img = np.zeros(len(parts) * ROWS * 2 * D.Q, np.uint8)
    for k, a in enumerate(apps):
        for r in range(ROWS):
            o = (k * ROWS + r) * 2 * D.Q
            img[o:o + D.Q] = a.command(r)
            img[o + D.Q:o + 2 * D.Q] = a.gamma_beta(g2[base[k]:], b2[base[k]:], r)  # (each part's own coefficients)
    dit_npu.write("ap", img)
    for k, a in enumerate(apps):
        nk = nys[k]
        dit_npu.alloc(f"zp{k}", COLS * zp)
        s.op({c: ColOps(fills=[MemTask([{"addr": Ys[k % 2], "nwords": nk // 4}],
                                      ddr=(dit_npu.address(f"yd{k}", c * nk), nk, None))]) for c in range(COLS)}, {})
        s.op({c: a.col_ops() for c in range(COLS)},
             {r: a.row_ops(dit_npu.address("ap", (k * ROWS + r) * 2 * D.Q)) for r in range(ROWS)})
        s.op({c: ColOps(drains=[MemTask([{"addr": Z, "nwords": zp // 4}],
                                     ddr=(dit_npu.address(f"zp{k}", c * zp), zp, None))]) for c in range(COLS)}, {})
        s.ddr_sync()
    tr = dit_npu.transaction(s)
    for _ in range(5):
        dit_npu.run(tr)
    dt = statistics.median(list(tr.durations)[1:])  # (the first maps the buffers and runs the prologue)
    z = torch.cat([torch.cat([torch.from_numpy(L.from_panels(
        dit_npu.read(f"zp{k}", COLS * zp).reshape(COLS, -1)[c][:p // 80 * npn], m, p // 80 * 80)) for c in range(COLS)])
        for k, p in enumerate(parts)], -1)
    y = torch.cat([torch.cat([torch.from_numpy(L.from_ctiles(
        dit_npu.read(f"yd{k}", COLS * nys[k]).reshape(COLS, -1)[c], m, p, m)) for c in range(COLS)])
        for k, p in enumerate(parts)], -1)
    ref = y.double() / torch.sqrt((y.double() ** 2).mean(-1, keepdim=True) + 1e-6) \
        * torch.from_numpy(g2.astype(np.float64)) + torch.from_numpy(b2.astype(np.float64))
    rel = rel_native(z.double(), ref)
    u = y.double() * torch.from_numpy(g2.astype(np.float64))
    d = z.double() - torch.from_numpy(b2.astype(np.float64))
    rms = 1.0 / ((u * d).sum(-1) / (u * u).sum(-1))
    ratio = float((rms / torch.sqrt((y.double() ** 2).mean(-1))).mean())
    print(f"  wide norm (m 64, parts {parts}, DDR twice): {dt * 1e6:.0f} us  rel-L2 vs fp64 {rel:.3e}  "
          f"rms_used/full {ratio:.4f}")
    assert ratio == pytest.approx(1.0, abs=1e-3)  # (the record spans the whole width, across the parts)
    assert rel <= 9e-3  # (the C tiles and the apply's output are bf16: the shared test's own gate)  # (the C tiles and the apply's output are bf16: the shared test's own gate)


def test_rope_dit_command_carries_its_head_weights() -> None:
    """`Out.ROPE_DIT`'s command carries a head's 160 norm weights (the two-pass form of `rope2`'s, not the 80 of a one-
    pass epsilogue): the whole 160 bf16 at `C_QKW`."""
    g = Gemm(m=16, ntile=1, K=320, N=640, x=0, y=0x20000, res=0x1000, out=Out.ROPE_DIT, qkn=np.ones(160, np.float32))
    cmd = g.command(None, 0)
    from ml_dtypes import bfloat16 as mlbf
    want = np.ones(160, np.float32).astype(mlbf).view(np.uint8)
    assert np.array_equal(cmd[4 * K.C_QKW:4 * K.C_QKW + want.size], want)


def test_dit_rope_dit(dit_npu: VisionDevice) -> None:
    """``Gemm(out="rope_dit")``: the DiT's head of 160 (a real 128 and 32 pads) whose 64 pairs (k, k + 64) turn inside it,
    the per-head RMSNorm over the 128 first, at m 16 and a head a core row (two passes): within 1.2e-2 of torch on the
    bfp16-rounded operands (the panels are bfp16, as rope2's own test)."""
    torch.manual_seed(31)
    m, nt, K, N = 16, 1, 768, 640
    T = m * nt
    lay = np.arange(160)
    lay[128:] = -1
    pads = torch.from_numpy(lay < 0)
    x = torch.randn(COLS * T, K)
    w = torch.randn(N, K) / K ** 0.5
    w.reshape(N // 160, 160, K)[:, pads] = 0
    nw = (1 + 0.3 * torch.randn(160)) * ~pads
    ang = torch.rand(COLS * T, 64) * 20
    cos = torch.cos(ang).bfloat16().float()
    sin = torch.sin(ang).bfloat16().float()
    from ml_dtypes import bfloat16 as mlbf

    def bf(a: torch.Tensor) -> np.ndarray:
        return np.asarray(a.numpy(), np.float32).astype(mlbf).view(np.uint8)

    X, RES = 0, K // 8 * T // 8 * L.PANEL
    Y = RES + ROPE2_TAB + D.A_OBJ
    ybytes = N // 8 * T // 8 * L.PANEL
    tabs = []
    for c in range(COLS):
        t = np.zeros((nt, ROPE2_TAB), np.uint8)
        for rb in range(m // 8):  # (per row block cos 1024 bytes then sin 1024: [kb][8 tokens][8 ch] blocks)
            o = rb * 2048
            blk = slice(c * T + 8 * rb, c * T + 8 * rb + 8)
            t[0, o:o + 1024] = bf(cos[blk].reshape(8, 8, 8).permute(1, 0, 2).reshape(-1))
            t[0, o + 1024:o + 2048] = bf(sin[blk].reshape(8, 8, 8).permute(1, 0, 2).reshape(-1))
        tabs.append(t.reshape(-1))
    s = dit_npu.seq()
    s.op(merge(fills(dit_npu, "x", [L.panels(x[c * T:(c + 1) * T].numpy()) for c in range(COLS)], X),
               fills(dit_npu, "r", tabs, RES)), {})
    g = Gemm(m=m, ntile=1, K=K, N=N, x=X, y=Y, res=RES, out="rope_dit", qkn=nw.numpy(), qkn_n=128, qkn_eps=1e-5,
             p0=0, npo=2)
    s.op({c: g.col_ops() for c in range(COLS)}, gemm_rows(dit_npu, "w", g, w, None))
    dit_npu.alloc("y", COLS * ybytes)
    s.op({c: ColOps(drains=[MemTask([{"addr": Y, "nwords": ybytes // 4}],
                                 ddr=(dit_npu.address("y", c * ybytes), ybytes, None))]) for c in range(COLS)}, {})
    dit_npu.run(dit_npu.transaction(s))
    yb = dit_npu.read("y", COLS * ybytes).reshape(COLS, ybytes)
    y = torch.cat([torch.from_numpy(L.from_panels(yb[c], T, N)) for c in range(COLS)])
    c0 = (q(x) @ q(w).T).bfloat16().float().reshape(-1, N // 160, 160)
    c0 = c0 / torch.sqrt((c0 * c0).sum(-1, keepdim=True) / 128 + 1e-5) * nw.bfloat16().float()
    ref = c0.clone()
    first, second = c0[..., :64], c0[..., 64:128]
    ref[..., :64] = first * cos[:, None, :] - second * sin[:, None, :]
    ref[..., 64:128] = second * cos[:, None, :] + first * sin[:, None, :]
    rel = rel_native(y, ref.reshape(-1, N))
    print(f"  rope_dit: rel-L2 {rel:.3e}  pads {float(y.reshape(-1, N // 160, 160)[..., pads].abs().max()):.3e}")
    assert rel < 1.2e-2
