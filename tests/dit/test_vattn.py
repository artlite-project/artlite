"""The VAE decoder's attention on the DiT overlay (``artlite.dit.attn.VAttn``) and the 1 x 1 convolutions that write
its K and V^T (``conv.Conv.out``): the dispatches' checks at the decoder's shapes, and on the NPU against exact
attention and numpy."""

import numpy as np
import pytest

from artlite.dit import attn as A
from artlite.dit import conv as V
from artlite.dit import core as K
from artlite.dit import design as D
from artlite.dit.seq import DitSeq
from artlite.operators import bfp16
from artlite.txn import HardwareLimitError

from . import attn_ref
from .test_conv import reference


def _keys(x: np.ndarray, a: A.VAttn) -> np.ndarray:
    """Storage-ordered values (h, w, 384) -> per key block (rows of every column, ntc, 64 keys, 384) (zeros past the
    pixels)."""
    lv = a.lv
    v = np.zeros((V.COLS * lv.rows, 16 * lv.lg, A.VD), np.float32)
    v[:lv.h, :lv.w] = x[..., V.order(A.VD, 4)]
    v = v.reshape(-1, 16, lv.lg, A.VD).transpose(0, 2, 1, 3)  # (row, g, lane, C)
    full = np.zeros((v.shape[0], 4 * a.ntc, 16, A.VD), np.float32)
    full[:, :lv.lg] = v
    return full.reshape(-1, a.ntc, 64, A.VD)


def k_order(x: np.ndarray, a: A.VAttn) -> np.ndarray:
    """K (h, w, 384) -> the attention's K bytes: per key block [chunk 3][band 4][d-step 16][half 2][8][9]."""
    t = _keys(x, a).reshape(-1, a.ntc, 4, 2, 8, 3, 16, 8).transpose(0, 1, 5, 2, 6, 3, 4, 7)
    return bfp16.block_bytes(t).reshape(-1)


def vt_order(x: np.ndarray, a: A.VAttn) -> np.ndarray:
    """V (h, w, 384) -> the attention's V^T bytes: per key block [chunk 3][d-band 8][key panel 8][half 2][8][9]."""
    t = _keys(x, a).reshape(-1, a.ntc, 8, 8, 3, 8, 2, 8).transpose(0, 1, 4, 5, 2, 6, 7, 3)
    return bfp16.block_bytes(t).reshape(-1)


def test_orders() -> None:
    a = A.VAttn(V.Level(5, 50, 4))  # (q 12, rem 2)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 50, A.VD)).astype(np.float32)
    kb, vb = k_order(x, a), vt_order(x, a)
    assert kb.size == vb.size == a.kv_bytes()
    xs = x[..., V.order(A.VD, 4)]  # (storage order)
    # (row 3's block, chunk 1, band 2 = group 2, d-step 5 half 1: lanes 8 .. 15 = pixels 2 + 4 l, k-step 21)
    raw = kb.reshape(-1, 3, 4, 16, 2, 8, 9)[3]
    np.testing.assert_array_equal(bfp16.block_values(raw[1, 2, 5, 1, :4]), bfp16.values(xs[3, 2 + 4 * np.arange(8, 12),
                                                                                               168:176]))
    # (V^T: row 1, chunk 2, d-band 3, key panel 4 (band 2, lanes 0 .. 7), half 1: storage channels 256 + 56 ..)
    raw = vb.reshape(-1, 3, 8, 8, 2, 8, 9)[1]
    np.testing.assert_array_equal(bfp16.block_values(raw[2, 3, 4, 1]), bfp16.values(xs[1, 2 + 4 * np.arange(8),
                                                                                       312:320].T))


SHAPES = {"1024": (1024, 1024), "832x1248": (832, 1248), "2048": (2048, 2048), "512": (512, 512),
          "720x5792": (720, 5792), "5792x720": (5792, 720)}  # (height x width)


@pytest.mark.parametrize("shape", SHAPES)
def test_dispatch(shape: str) -> None:
    for a in A.VAttn.parts(V.Level.of(*SHAPES[shape], 0), 160_000):
        _dispatch(a)


def test_parts() -> None:
    lv = V.Level.of(720, 5792, 0)
    parts = A.VAttn.parts(lv, 60_000)
    assert [(a.p0, a.p1) for a in parts] == [(0, 45), (45, 90), (90, 135)]  # (1080 key blocks: 55 passes fit)
    assert all(a.npass * a.nkb <= 60_000 for a in parts)
    assert [(a.p0, a.p1) for a in A.VAttn.parts(lv, 1)] == [(p, p + 1) for p in range(135)]
    with pytest.raises(HardwareLimitError):
        A.VAttn(V.Level(4000, 64, 4))  # (500 passes in one command)


def _dispatch(a: A.VAttn) -> None:
    s = DitSeq()
    a.issue(s, q=0x1000_0000, k=0x2000_0000, vt=0x3000_0000, o=0x4000_0000, cmd={0: 0x5000_0000, 1: 0x5001_0000})
    na, nb = a.ab()
    for col in range(8):
        for r in range(4):
            assert s.flows["core", col, r, "b"] == nb * D.Q and s.flows["core", col, r, "a"] == na * D.A_OBJ
    s.check()


# -- on the NPU

@pytest.fixture(scope="module")
def dit() -> object:
    from artlite.dit.device import DitDevice

    return DitDevice()


CASES = {  # (one tile column with masked lanes, three of them with junk groups, whole groups; six tile columns: whole,
    # some groups with a lane less, all of them, the last also with junk groups)
    "masked": V.Level(7, 50, 4), "groups": V.Level(9, 130, 9), "whole": V.Level(16, 64, 4),
    "wide": V.Level(6, 360, 23),
}


def _inputs(case: str) -> tuple[V.Level, np.ndarray, np.ndarray, np.ndarray]:
    """The case's level and Q, K, V (h, w, 384)."""
    lv = CASES[case]
    rng = np.random.default_rng(len(case))
    q = (0.3 / np.sqrt(3) * rng.standard_normal((lv.h, lv.w, A.VD))).astype(np.float32)
    k = rng.standard_normal((lv.h, lv.w, A.VD)).astype(np.float32)
    v = rng.standard_normal((lv.h, lv.w, A.VD)).astype(np.float32)
    return lv, q, k, v


def _run(dit: object, parts: list[A.VAttn], q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """O's bytes of the attention's commands ``parts``, a dispatch each."""
    a = parts[0]
    lv = a.lv
    for name, data in (("vq", V.pack(q, lv, 4)), ("vk", k_order(k, a)), ("vv", vt_order(v, a))):
        dit.alloc(name, data.size)
        dit.write(name, data)
    dit.alloc("vo", lv.nbytes(A.VD))
    dit.write("vo", np.zeros(lv.nbytes(A.VD), np.uint8))
    for i, part in enumerate(parts):
        cmd = dit.vattn_commands(f"vcmd{i}", part)
        d = dit.seq()
        d.vattn(part, q=dit.address("vq"), k=dit.address("vk"), vt=dit.address("vv"), o=dit.address("vo"), cmd=cmd)
        dit.run(d.transaction())
    return dit.read("vo")


@pytest.mark.parametrize("case", CASES)
def test_vattn(dit: object, case: str) -> None:
    lv, q, k, v = _inputs(case)
    got = V.unpack(_run(dit, [A.VAttn(lv)], q, k, v), lv, A.VD, 4).reshape(-1, A.VD)
    qv, kv = (V.unpack(V.pack(t, lv, 4), lv, A.VD, 4).reshape(-1, A.VD) for t in (q, k))
    ex = attn_ref.exact(qv, kv, v.reshape(-1, A.VD))  # (V exact: V^T's blocks of 8 keys within the tolerance)
    scale = np.abs(ex).max(1, keepdims=True)
    err = np.abs(got - ex) / scale
    print(f"{case}: median {np.median(err):.3g}, max {err.max():.3g}")
    assert np.isfinite(got).all() and np.median(err) < 0.01 and err.max() < 0.08


def test_vattn_parts(dit: object) -> None:
    """The attention in commands of a few passes, a dispatch each, writes the bytes of one command."""
    lv, q, k, v = _inputs("wide")
    parts = A.VAttn.parts(lv, 2 * A.VAttn(lv).nkb)
    assert len(parts) == 3
    assert np.array_equal(_run(dit, parts, q, k, v), _run(dit, [A.VAttn(lv)], q, k, v))


# -- the K and V^T convolutions

@pytest.mark.parametrize("out", [K.OUT_K, K.OUT_VT])
@pytest.mark.parametrize("case", ["masked", "groups"])
def test_kv_conv(dit: object, case: str, out: int) -> None:
    a = A.VAttn(CASES[case])
    lv = a.lv
    c = V.Conv(lv=lv, cin=A.VD, cout=A.VD, k=1, s_in=4, stats=0, out=out)
    rng = np.random.default_rng(len(case) + out)
    x = rng.standard_normal((lv.h, lv.w, A.VD)).astype(np.float32)
    w = (rng.standard_normal((A.VD, A.VD, 1, 1)) / np.sqrt(A.VD)).astype(np.float32)
    bias = rng.standard_normal(A.VD).astype(np.float32)
    dit.alloc("kx", lv.nbytes(A.VD))
    dit.write("kx", V.pack(x, lv, 4))
    xv = V.unpack(V.pack(x, lv, 4), lv, A.VD, 4)
    dit.alloc("ky", a.kv_bytes())
    dit.write("ky", np.full(a.kv_bytes(), 0x7F, np.uint8))
    dit.alloc("kst", 8 * 4 * D.OCH)
    cmd, hdr = dit.conv_commands("kcmd", c, bias)
    ws = dit.conv_weights("kw", c, w)
    d = dit.seq(nr=min(4, c.max_nr()))
    d.conv(c, x=dit.address("kx"), w=ws, y=dit.address("ky"), cmd=cmd, hdr=hdr, st=dit.address("kst"))
    dit.run(d.transaction())
    ref = reference(xv, w, bias)
    pack = k_order if out == K.OUT_K else vt_order
    want = bfp16.block_values(pack(ref, a).reshape(-1, 9))
    got = bfp16.block_values(dit.read("ky").reshape(-1, 9))
    blk = np.abs(want).max(-1, keepdims=True)
    err = np.abs(got - want) / np.maximum(blk, 1e-30)
    print(f"{case} {out}: max err / block max {err.max():.3g}")
    assert err.max() <= 2 ** -6 and not got[blk[:, 0] == 0].any()
