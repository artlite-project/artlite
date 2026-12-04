"""The DiT overlay's convolutions (``artlite.dit.conv``): the P layout's packers, the dispatches' checks for the VAE
decoder's shapes, and on the NPU convolutions at small odd sizes against numpy (bfp16 operands, fp32 C)."""

import numpy as np
import pytest

from artlite.dit import conv as V
from artlite.dit import design as D
from artlite.dit.seq import DitSeq
from artlite.operators import bfp16


def test_layout() -> None:
    rng = np.random.default_rng(0)
    lv = V.Level(21, 70, 5)
    x = rng.standard_normal((21, 70, 96)).astype(np.float32)
    b = V.pack(x, lv, 1)
    assert b.size == lv.nbytes(96)
    np.testing.assert_array_equal(V.unpack(b, lv, 96, 1), bfp16.values(x))
    v = V.values(b, lv, 96)  # (row, group, lane, storage channel)
    assert not v[0].any() and not v[22:].any() and not v[:, 5:].any()
    # (pixel x = g + lg l: row 3, x 37 = group 2 lane 7)
    np.testing.assert_allclose(v[4, 2, 7], x[3, 37], rtol=2 ** -6, atol=2 ** -6 * np.abs(x[3, 37]).max())
    assert not v[1:22, :, 14:].any()  # (lanes 14, 15: x >= 70)
    # (the channel order of 4 slices: storage k-step 4 s k + 4 sigma + u = slice sigma's k-step 4 k + u)
    o = V.order(384, 4)
    assert o[8 * (16 * 2 + 4 * 3 + 1)] == 96 * 3 + 8 * (4 * 2 + 1)


SHAPES = {  # (the VAE decoder's at 1024², 832 x 1248 and small edges)
    "h8-384": {"lv": V.Level.of(1024, 1024, 0), "cin": 384, "cout": 384},
    "h8-res": {"lv": V.Level.of(1024, 1024, 0), "cin": 384, "cout": 384, "res": True, "s_in": 4},
    "h2-384-192": {"lv": V.Level.of(1024, 1024, 2), "cin": 384, "cout": 192, "s_in": 4},
    "h2-sc": {"lv": V.Level.of(1024, 1024, 2), "cin": 192, "cout": 192, "cx": 384, "s_in": 2, "s_x": 4},
    "h-96": {"lv": V.Level.of(1024, 1024, 3), "cin": 96, "cout": 96, "res": True, "s_in": 1},
    "h-832": {"lv": V.Level.of(832, 1248, 3), "cin": 96, "cout": 96, "s_in": 1},
    "in": {"lv": V.Level.of(832, 1248, 0), "cin": 64, "cout": 384},
    "small": {"lv": V.Level(21, 70, 5), "cin": 96, "cout": 96},
    "one-group": {"lv": V.Level(5, 9, 1), "cin": 96, "cout": 384},
}


@pytest.mark.parametrize("case", SHAPES)
def test_dispatch(case: str) -> None:
    """The convolution's dispatch balances (``seq.DitSeq.check``) and its walks stay in the memtile."""
    c = V.Conv(**SHAPES[case])
    s = DitSeq(nr=c.max_nr())
    c.issue(s, x=0x1000000, w=[0x2000000 + i * 0x100000 for i in range(c.s)], y=0x3000000,
            cmd=[0x4000000 + i * D.Q for i in range(4)], hdr=[0x4100000 + i * D.Q for i in range(4)],
            st=0x4200000, xs=0x5000000 if c.cx or c.res else 0)
    na, nb = c.ab()
    for col in range(8):
        for r in range(4):  # (the B streams' bytes: the cores' slots)
            assert s.flows["core", col, r, "b"] == nb * D.Q and s.flows["core", col, r, "a"] == na * D.A_OBJ
    s.check()


# -- on the NPU

@pytest.fixture(scope="module")
def dit() -> object:
    from artlite.dit.device import DitDevice

    return DitDevice()


def reference(x: np.ndarray, w: np.ndarray, bias: np.ndarray, *, xr: np.ndarray | None = None,
              wx: np.ndarray | None = None, xs: np.ndarray | None = None) -> np.ndarray:
    """The convolution of the stored values x (h, w, cin) by bfp16(w) (blocks of 8 input channels) + bias (fp32),
    per k-tile (tap, 64 channels) its products' sum added (float64 sums rounded to fp32); xr: + the residual; xs, wx: +
    the shortcut's 1 x 1 convolution."""
    h, ww, cin = x.shape
    cout = w.shape[0]
    wq = bfp16.values(np.ascontiguousarray(w.transpose(0, 2, 3, 1))).transpose(0, 3, 1, 2)  # (blocks along cin)
    k = w.shape[-1]
    p = k // 2
    xp = np.zeros((h + 2 * p, ww + 2 * p, cin), np.float64)
    xp[p:p + h, p:p + ww] = x
    c = np.broadcast_to(np.asarray(bias, np.float32), (h, ww, cout)).copy()
    for dy in range(k):
        for k0 in range(0, cin, 64):
            for dx in range(k):
                part = xp[dy:dy + h, dx:dx + ww, k0:k0 + 64] @ wq[:, k0:k0 + 64, dy, dx].T.astype(np.float64)
                c = (c + part.astype(np.float32)).astype(np.float32)
    if wx is not None:
        wxq = bfp16.values(wx[:, :, 0, 0])
        for k0 in range(0, xs.shape[-1], 64):
            part = xs[..., k0:k0 + 64].astype(np.float64) @ wxq[:, k0:k0 + 64].T.astype(np.float64)
            c = (c + part.astype(np.float32)).astype(np.float32)
    if xr is not None:
        c = c + xr
    return c


CASES = {
    "small-96": {"lv": V.Level(21, 70, 5), "cin": 96, "cout": 96},
    "small-384": {"lv": V.Level(7, 130, 9), "cin": 96, "cout": 384},
    "res-192": {"lv": V.Level(11, 50, 4), "cin": 192, "cout": 192, "res": True, "s_in": 2},
    "sc-96": {"lv": V.Level(9, 64, 4), "cin": 96, "cout": 96, "cx": 192, "s_in": 1, "s_x": 2},
    "one-group": {"lv": V.Level(5, 9, 1), "cin": 64, "cout": 96},
}


@pytest.mark.parametrize("case", CASES)
def test_conv(dit: object, case: str) -> None:
    c = V.Conv(**CASES[case])
    lv = c.lv
    rng = np.random.default_rng(len(case))
    x = rng.standard_normal((lv.h, lv.w, c.cin)).astype(np.float32)
    w = (rng.standard_normal((c.cout, c.cin, 3, 3)) / np.sqrt(9 * c.cin)).astype(np.float32)
    bias = rng.standard_normal(c.cout).astype(np.float32)
    dit.alloc("cx", lv.nbytes(c.cin))
    dit.write("cx", V.pack(x, lv, c.s_in))
    xv = V.unpack(V.pack(x, lv, c.s_in), lv, c.cin, c.s_in)
    dit.alloc("cy", lv.nbytes(c.cout))
    dit.write("cy", np.zeros(lv.nbytes(c.cout), np.uint8))
    dit.alloc("cst", 8 * 4 * D.OCH)
    kw = {}
    xr = wx = xsv = None
    if c.res or c.cx:
        cx = c.cx or c.cout
        xs = rng.standard_normal((lv.h, lv.w, cx)).astype(np.float32)
        sx = c.s_x if c.cx else c.s
        dit.alloc("cxs", lv.nbytes(cx))
        dit.write("cxs", V.pack(xs, lv, sx))
        xsv = V.unpack(V.pack(xs, lv, sx), lv, cx, sx)
        kw["xs"] = dit.address("cxs")
        if c.res:
            xr = xsv
        else:
            wx = (rng.standard_normal((c.cout, cx, 1, 1)) / np.sqrt(cx)).astype(np.float32)
    cmd, hdr = dit.conv_commands("ccmd", c, bias)
    ws = dit.conv_weights("cw", c, w, wx=wx)
    d = dit.seq(nr=min(4, c.max_nr()))
    d.conv(c, x=dit.address("cx"), w=ws, y=dit.address("cy"), cmd=cmd, hdr=hdr, st=dit.address("cst"), **kw)
    dit.run(d.transaction())
    y = V.unpack(dit.read("cy"), lv, c.cout, c.s)
    ref = reference(xv, w, bias, xr=xr, wx=wx, xs=xsv)
    blk = np.abs(ref.reshape(lv.h, lv.w, -1, 8)).max(-1, keepdims=True)
    err = np.abs(y - ref).reshape(lv.h, lv.w, -1, 8) / np.maximum(blk, 1e-30)
    print(f"{case}: max err / block max {err.max():.3g}, mean {err.mean():.3g}")
    assert err.max() <= 2 ** -6
    # (the stored junk: rows past h, groups past lg, pad lanes zero)
    v = V.values(dit.read("cy"), lv, c.cout)
    m = np.zeros(v.shape[:3], bool)
    m[1:lv.h + 1] = lv.mask()
    assert not v[~m].any()
    st = V.stats_values(dit.read("cst"), c)
    yr = ref.reshape(-1, c.cout)
    np.testing.assert_allclose(st[0], yr.sum(0), rtol=1e-4, atol=1e-3 * np.abs(yr).sum(0).max())
    np.testing.assert_allclose(st[1], (yr.astype(np.float64) ** 2).sum(0), rtol=1e-2)
