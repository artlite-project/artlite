"""Qwen4's HC mixers in a prefill (``artlite.prefill.hc``) on the decode image (``decode.hc``'s regions), against the
dequantized GGUF rows: the down GEMM split over K per column (``GemmQdOperator``'s ``a_split``: each column's partial
sums of every row over its K slice), the up GEMM on the row-group tiles (a block per stream). The row operators' sizes
with ``t_param`` share one device (``test_shared_devices``, host only: the model's prefill runs them on the NPU)."""

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

import artlite
from artlite.decode.hc import MIXERS
from artlite.gemm.geometry import U8_BRICK
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.operators.fused import Library
from artlite.operators.fused.design import without_sequences
from artlite.prefill.chunks import SUB_T
from artlite.prefill.hc import gemm as HG
from artlite.prefill.hc.lo import HcLoOperator
from artlite.prefill.hc.mix import HcMixOperator
from artlite.prefill.hc.norm import G_PAD, W_PAD, HcNormOperator
from artlite.prefill.hc.rows import HcRowsOperator
from artlite.prefill.row_group import row_group_block, row_group_gemm

from ..common import to_numpy, to_torch
from ..numerics import rel, rel_native, to_panels
from .test_gemm import _image, _run, _tol, _twin

LAYERS = (0,)


def _f32(g: object, name: str) -> torch.Tensor:
    t = g.tensor(name)
    return torch.from_numpy(np.asarray(t.dequantize(), np.float32).reshape(t.rows, t.cols))


@pytest.mark.parametrize("T", [256, 64])
@pytest.mark.parametrize("m", ["a", "f"])
def test_down(T: int, m: str) -> None:
    g, img, W = _image("qwen4", "", "", LAYERS)
    H, hc = img.cfg.hidden_size, img.cfg.hc
    region = img.region(0, f"hcd_{m}")
    pitch = HG.down_pitch(region, T)
    gm = HG.down(region, T, pitch=pitch)
    lib = Library("t_hc_down", [gm.op, _twin(gm.op)]).compile().load()
    A = (torch.randn(gm.op.M, COLS * region.K, generator=torch.Generator().manual_seed(T)) * 0.5).bfloat16()
    Aq = to_torch(bfp16.from_panels(to_panels(to_numpy(A)), gm.op.M, COLS * region.K))
    C = _run(lib, gm.op, A, W, gm.w_off)[:T].float()
    D = _f32(g, f"blk.0.hc_{MIXERS[m]}_down_inject.weight")
    n = D.shape[0]
    h8 = H // COLS
    for c in range(COLS):
        k = np.concatenate([s * H + h8 * c + np.arange(h8) for s in range(hc)])
        want = Aq[:T, region.K * c:region.K * (c + 1)] @ D[:, k].T
        got = C[:, pitch * c:pitch * c + n]
        assert rel_native(got, want) < _tol(region.K), (c, rel_native(got, want))


def _brick_index(T: int, *, passes: int, g_pass: int, g_pitch: int) -> np.ndarray:
    """Where ``c_u8``'s bricks hold the bytes of T token rows (T, COLS, a column's passes of ``g_pass`` bytes):
    [token brick][column of ``g_pitch`` bytes a token][pass][tokens][``g_pass`` bytes]."""
    B = U8_BRICK
    t, c, p, i = np.ogrid[:T, :COLS, :passes, :g_pass]
    at = (t - t % B) * COLS * g_pitch + B * c * g_pitch + (B * p + t % B) * g_pass + i
    return at.reshape(T, COLS, passes * g_pass)


def _run_u8(lib: Library, op: object, A: torch.Tensor, W: np.ndarray, w_off: int) -> np.ndarray:
    """``_run`` of a GEMM with byte C (``c_u8``): C's op.M op.N uint8 as the NPU writes them (bricks)."""
    dev = artlite.Device()
    w = np.zeros(op.w_bytes, np.uint8)
    a, b = max(w_off, 0), min(w_off + op.w_bytes, W.size)
    w[a - w_off:b - w_off] = W[a:b]
    out = artlite.from_numpy(np.zeros(op.c_elems, bfloat16), dev)
    bufs = [artlite.from_numpy(to_panels(to_numpy(A)), dev), artlite.from_numpy(w.view(bfloat16), dev), out]
    lib.run(lib.items([(op, "A", "W", "C")], dict(zip("AWC", (x._raw for x in bufs)))), bufs=[x._raw for x in bufs])
    out.sync_from_device()
    return out.numpy().view(np.uint8).copy()


@pytest.mark.parametrize("T", [256, 64])
def test_up(T: int) -> None:
    """The gates in bf16 against the GGUF rows, and as sigmoid bytes against the bf16 gates' (``c_u8``)."""
    g, img, W = _image("qwen4", "", "", LAYERS)
    H, hc, rank = img.cfg.hidden_size, img.cfg.hc, img.cfg.hc_rank
    region = img.region(0, "hcu_a")
    pitch = HG.up_pitch(region)
    g8 = HG.up(region, T, pitch=pitch)
    gm = row_group_gemm(region, T, pitch=pitch, mac_rows=min(3, -(-T // HG.UP_M[0])), m=HG.UP_M[0], tiles=HG.up_tiles(region),
                        slots=row_group_block(region)[0].G)  # (``up`` in bf16: the bytes' reference)
    lib = Library("t_hc_up", [gm.op, _twin(gm.op), g8.op, _twin(g8.op)]).compile().load()
    A = (torch.randn(gm.op.M, rank, generator=torch.Generator().manual_seed(T)) * 0.5).bfloat16()
    Aq = to_torch(bfp16.from_panels(to_panels(to_numpy(A)), gm.op.M, rank))
    C = _run(lib, gm.op, A, W, gm.w_off)[:T].float()
    gates = HG.gates(region)
    at = _brick_index(T, passes=len(g8.op.out_cols[0]), g_pass=gates["g_pass"], g_pitch=pitch)
    C8 = torch.from_numpy(_run_u8(lib, g8.op, A, W, g8.w_off)[at].astype(np.float32))
    U = _f32(g, "blk.0.hc_attn_up.weight")
    h8, blk = H // COLS, gates["g_blk"]
    for c in range(COLS):
        for s in range(hc):
            cols = slice(pitch * c + blk * s, pitch * c + blk * s + h8)
            want = Aq[:T] @ U[s * H + h8 * c + np.arange(h8)].T
            assert rel_native(C[:, cols], want) < _tol(rank), (c, s, rel_native(C[:, cols], want))
            # (the bytes of the bf16 gates' exact sigmoids: within one, at ~13% of them, where the table's error or its
            # bf16 grid of 1/2 below 128 meets a byte's rounding; unbiased)
            d = C8[:, c, blk * s:blk * s + h8].double() - torch.round(255 * torch.sigmoid(C[:, cols].double()))
            assert d.abs().max() <= 1 and d.abs().mean() < 0.15 and d.mean().abs() < 0.01, (c, s, d.abs().max(),
                                                                                            d.abs().mean(), d.mean())


def _blocks(x: torch.Tensor) -> torch.Tensor:
    """The residual x (T, hc, H) in HcNorm's layout: [token group of 8][stream][token][H]."""
    T, hc, H = x.shape
    return x.view(T // 8, 8, hc, H).transpose(1, 2).contiguous()


def _xn_ref(xs: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """(T, 8 H) the normed streams xs (T, hc, H) in the down's K order: [column][stream][the column's channels]."""
    T, hc, H = xs.shape
    ref = xs * torch.rsqrt((xs ** 2).mean(-1, keepdim=True) + eps) * gamma.float()
    return ref.view(T, hc, COLS, H // COLS).transpose(1, 2).reshape(T, hc * H)


@pytest.mark.parametrize("mode", ["add", "add_c", "init", "norm"])
@pytest.mark.parametrize("T", [64, 256])
def test_norm(T: int, mode: str) -> None:
    """(add_c: x as a GEMM's C rows at ``x_pitch``, x' into another buffer)"""
    H, hc, eps, dp, xp = 2048, 4, 1e-6, 264, 288
    g = torch.Generator().manual_seed(T + len(mode))
    gamma = (torch.rand(hc, H, generator=g) + 0.5).bfloat16()
    c_rows = mode == "add_c"
    mode = "add" if c_rows else mode
    op = HcNormOperator(T=T, eps=eps, mode=mode, **({"d_pitch": dp} if mode == "add" else {}),
                        **({"x_pitch": xp} if c_rows else {})).compile()
    dev = op.device
    xo = artlite.empty((T * hc * H,), dtype=bfloat16, device=dev)
    xnb = artlite.empty((op.xn_elems,), dtype=bfloat16, device=dev)
    gb = artlite.from_numpy(to_numpy(torch.cat([gamma.flatten(), torch.zeros(G_PAD).bfloat16()])), dev)
    if mode == "init":
        e = (torch.randn(T, H, generator=g) * 2).bfloat16()
        op.dispatch(artlite.from_numpy(to_numpy(e.flatten()), dev), gb, xo, xnb)
        want = e.float()[:, None, :].expand(T, hc, H).bfloat16()
    elif mode == "norm":
        want = (torch.randn(T, hc, H, generator=g) * 2).bfloat16()
        xo = artlite.from_numpy(to_numpy(_blocks(want).flatten()), dev)
        op.dispatch(xo, gb, xnb)
    else:
        x = (torch.randn(T, hc, H, generator=g) * 2).bfloat16()
        o = torch.randn(T, H, generator=g).bfloat16()
        opad = torch.full((T, COLS, dp), 1e30).bfloat16()  # (padding: garbage)
        opad[:, :, :H // COLS] = o.view(T, COLS, H // COLS)
        w = 2 * torch.sigmoid(torch.randn(T, hc, generator=g))
        wh = w.bfloat16()
        wl = (w - wh.float()).bfloat16()
        wb = torch.zeros(T * hc * 2 + W_PAD).bfloat16()
        wb[:T * hc * 2] = torch.stack([wh, wl], -1).flatten()
        if c_rows:  # (rows [token group][stream][token] of COLS blocks of xp, padding garbage; x' into xo)
            xc = torch.full((T * hc, COLS, xp), 1e30).bfloat16()
            xc[:, :, :H // COLS] = _blocks(x).view(T * hc, COLS, H // COLS)
            xi = artlite.from_numpy(to_numpy(xc.flatten()), dev)
        else:
            xo = xi = artlite.from_numpy(to_numpy(_blocks(x).flatten()), dev)
        op.dispatch(xi, artlite.from_numpy(to_numpy(opad.flatten()), dev), artlite.from_numpy(to_numpy(wb), dev), gb,
                    xo, xnb)
        # (x + o w_hi + o w_lo, each sum rounded to fp32, then to bf16)
        acc = (x.float() + o.float()[:, None] * wh.float()[..., None]).float()
        want = (acc + o.float()[:, None] * wl.float()[..., None]).bfloat16()
    xo.sync_from_device()
    got = to_torch(xo.numpy()).view(T // 8, hc, 8, H).transpose(1, 2).reshape(T, hc, H)
    assert torch.equal(got, want), (got.float() - want.float()).abs().max()
    xnb.sync_from_device()
    xn = to_torch(bfp16.from_panels(xnb.numpy(), T, hc * H))
    ref = _xn_ref(want.float(), gamma, eps)
    assert rel_native(xn, ref) < 1e-2, rel_native(xn, ref)


@pytest.mark.parametrize("T", [64, 256])
def test_rows(T: int) -> None:
    """The residual's blocks as rows [token][stream][H], bit for bit."""
    H, hc = 2048, 4
    op = HcRowsOperator(T=T, H=H, hc=hc).compile()
    dev = op.device
    x = torch.randn(T, hc, H, generator=torch.Generator().manual_seed(T)).bfloat16()
    y = artlite.empty((T * hc * H,), dtype=bfloat16, device=dev)
    op.dispatch(artlite.from_numpy(to_numpy(_blocks(x).flatten()), dev), y)
    y.sync_from_device()
    assert torch.equal(to_torch(y.numpy()).view(T, hc, H), x)


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


@pytest.mark.parametrize("inject", [True, False], ids=["inject", "head"])
@pytest.mark.parametrize("T", [64, 256])
def test_lo(T: int, inject: bool) -> None:
    pitch, rank, hc = 320, 256, 4
    n = rank + (hc if inject else 0)
    op = HcLoOperator(T=T, pitch=pitch, rank=rank, hc=hc, inject=inject).compile()
    dev = op.device
    g = torch.Generator().manual_seed(T + inject)
    C = torch.full((T, COLS, pitch), float("nan")).bfloat16()  # (the rows past n: garbage)
    C[:, :, :n] = (torch.randn(T, COLS, n, generator=g) * 2).bfloat16()
    lb = artlite.empty((op.l_elems,), dtype=bfloat16, device=dev)
    wb = artlite.empty((T * hc * 2,), dtype=bfloat16, device=dev) if inject else None
    op.dispatch(artlite.from_numpy(to_numpy(C.flatten()), dev), lb, *([wb] if inject else []))
    s = torch.zeros(T, n)
    for c in range(COLS):  # (fp32 sums in column order of the exact quarters)
        s = s + C[:, c, :n].float() * 0.25
    lb.sync_from_device()
    L = to_torch(bfp16.from_panels(lb.numpy(), T, rank))
    exact = _silu(s[:, :rank].double())
    floor = rel(to_torch(bfp16.from_panels(to_panels(exact.float().numpy()), T, rank)), exact)
    assert rel(L, exact) < 1.1 * floor, (rel(L, exact), floor)
    if inject:
        wb.sync_from_device()
        w = to_torch(wb.numpy()).float().view(T, hc, 2).sum(-1)
        want = 2 * torch.sigmoid(s[:, rank:].double())
        assert ((w.double() - want).abs() / want).max() < 1e-4, ((w.double() - want).abs() / want).max()


@pytest.mark.parametrize("gb", [264, 260])  # (the up's gate blocks: Q6_K, Q5_K)
@pytest.mark.parametrize("out", ["px", "moe"])
@pytest.mark.parametrize("T", [64, 256])
def test_mix(T: int, out: str, gb: int) -> None:
    H, hc, gp = 2048, 4, 1056
    h8 = H // COLS
    panels, rows = (1, False) if out == "px" else (2, True)
    g_pass = {264: 176, 260: 208}[gb]  # (the up's passes: 4 row tiles of G = 4)
    op = HcMixOperator(T=T, g_pitch=gp, g_blk=gb, g_pass=g_pass, panels=panels, rows=rows).compile()
    dev = op.device
    g = torch.Generator().manual_seed(T + panels)
    xs = torch.randn(T, hc, H, generator=g) * (torch.rand(T, hc, 1, generator=g) + 0.5)
    xk = xs.view(T, hc, COLS, h8).transpose(1, 2).reshape(T, hc * H)  # (the down's K order)
    xnb = to_panels(to_numpy(xk))
    xq = to_torch(bfp16.from_panels(xnb, T, hc * H)).view(T, COLS, hc, h8).transpose(1, 2).reshape(T, hc, H)
    # (the sigmoids' bytes, [token][column][stream][block]: its padding anything)
    sb = torch.randint(0, 256, (T, hc, H), generator=g)
    gates = torch.randint(0, 256, (T, COLS, hc, gb), generator=g)
    gates[..., :h8] = sb.view(T, hc, COLS, h8).transpose(1, 2)
    g_in = np.zeros(T * COLS * gp, np.uint8)
    g_in[_brick_index(T, passes=hc * gb // g_pass, g_pass=g_pass, g_pitch=gp)] = gates.view(T, COLS, hc * gb).numpy()
    sig = sb.double() / 255
    sig_b = (sig / hc).float().bfloat16().double() * hc  # (each b / (255 hc) rounded to bf16)
    bufs = [artlite.empty((op.px_elems,), dtype=bfloat16, device=dev)] if panels else []
    bufs += [artlite.empty((T * H,), dtype=bfloat16, device=dev)] if rows else []
    op.dispatch(artlite.from_numpy(xnb, dev), artlite.from_numpy(g_in.view(bfloat16), dev), *bufs)
    exact = (xq.double() * sig).sum(1) / hc
    # (the floor: each gate rounded as the kernel's, the sum exact)
    floor = rel((xq.double() * sig_b).sum(1) / hc, exact)
    got = []
    for b in bufs:
        b.sync_from_device()
    if panels == 1:
        px = to_torch(bfp16.from_panels(bufs[0].numpy(), T, H))
        pfloor = rel(to_torch(bfp16.from_panels(to_panels(exact.float().numpy()), T, H)), exact)
        got.append(("px", rel(px, exact), 1.1 * (pfloor + floor)))
    else:
        p2 = to_torch(bfp16.from_panels(bufs[0].numpy(), T, 2 * H))
        got.append(("hilo", rel(p2[:, :H] + p2[:, H:], exact), 1.5 * floor))
        bfloor = rel(exact.float().bfloat16(), exact)
        got.append(("rows", rel(to_torch(bufs[1].numpy()).view(T, H), exact), 1.1 * (bfloor + floor)))
    for name, e, tol in got:
        assert e < tol, (name, e, tol, floor)


def test_shared_devices() -> None:
    """With ``t_param``, the row operators' sub-chunk sizes share one device each (the designs differ in their runtime
    sequences alone): HcLo from 128 tokens (two cores a column)."""
    sizes = (64, 128, 256)
    sets = [*([HcNormOperator(T=T, eps=1e-6, t_param=SUB_T, **kw) for T in sizes]
              for kw in ({"mode": "init"}, {"mode": "norm"}, {"d_pitch": 264}, {"d_pitch": 264, "x_pitch": 288})),
            [HcRowsOperator(T=T, H=2048, hc=4, t_param=SUB_T) for T in sizes],
            *([HcLoOperator(T=T, pitch=320, rank=256, hc=4, inject=inject, t_param=SUB_T) for T in sizes[1:]]
              for inject in (True, False)),
            *([HcMixOperator(T=T, g_pitch=1056, g_blk=264, g_pass=176, panels=panels, rows=rows, t_param=SUB_T)
               for T in sizes] for panels, rows in ((1, False), (2, True), (0, True)))]
    for ops in sets:
        assert len({without_sequences(op.design_text()) for op in ops}) == 1, (type(ops[0]).__name__, ops[0]._ctor)
