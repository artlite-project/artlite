"""The DiT overlay's GEMM (``artlite.dit``): its layouts and strips, the weight images (``_native.pack_slots`` with
128-row passes and their headers) against a numpy reference, the dispatches' checks (``seq.DitSeq.check``) for the DiT's
shapes, and on the NPU every epilogue and C tile bit for bit against numpy (bfp16 operands, the C tile rounded to
bf16 after each k-tile or kept in fp32, the norm's prologue, the residual update, its statistics and panels, situ)."""

from collections.abc import Callable

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.dit import core as K
from artlite.dit import design as D
from artlite.dit import gemm as G
from artlite.dit.seq import DitSeq, ShimTask, Task
from artlite.operators import bfp16, kmath
from artlite.txn import HardwareLimitError
from artlite.vision.weights.jobs import job_arrays, pack_arrays

from ..operators import kmath_sim as ks

# (the DiT's GEMMs at 1024² with CFG, M = 8320: o, up_gate (situ), down's two K parts (A: one situ output, a band 128
# k-tiles), the head (the final norm, fp32 C); with a LoRA's 128 rank columns; small strips)
SHAPES = {
    "o": {"M": 8320, "K": 3072, "N": 3072, "out": "res", "hdr": True},
    "up_gate": {"M": 8320, "K": 3072, "N": 16384, "out": "situ", "hdr": True, "norm": True},
    "down-k1": {"M": 8320, "K": 4608, "N": 3072, "f32": True, "planes": True, "xpitch": 128 * 1152},
    "down-k2": {"M": 8320, "K": 3584, "N": 3072, "out": "res", "f32": True, "hdr": True, "planes": True, "part": True,
                "xpitch": 128 * 1152},
    "head": {"M": 8320, "K": 3072, "N": 512, "f32": True, "hdr": True, "norm": True},
    "lora": {"M": 8320, "K": 3200, "N": 9216, "out": "bfp16"},
    "one-band": {"M": 100, "K": 128, "N": 512, "f32": True}, "one-k-tile": {"M": 256, "K": 64, "N": 512},
}
SITU = kmath.situ(64, beta=4.0, linear_beta=K.SITU_LB, prec="bf16")


def bf(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


def test_layouts() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 256)).astype(np.float32)
    np.testing.assert_array_equal(G.from_panels(G.panels(x), 64, 256), bfp16.values(x))
    np.testing.assert_array_equal(G.from_xrows(G.xrows(x), 64, 256), bf(x))
    # (panels: band 1's k-step 3, half 1 is tokens 24 .. 31, channels 24 .. 31)
    raw = G.panels(x).reshape(4, 32, 2, 8, 9)
    np.testing.assert_array_equal(bfp16.block_values(raw[1, 3, 1]), bfp16.values(x[24:32, 24:32]))
    # (rows: row block 2's pass 1, channel 64 half + 16 block + 8 cb + ch at [half][block][cb][token][ch], a half
    # 1152 B)
    rows = G.xrows(x).reshape(8, 2, 2, D.OCH // 2)[2, 1, :, :D.RB_BYTES // 2].copy().view(bfloat16)
    assert float(rows.reshape(2, 4, 2, 8, 8)[1, 1, 1, 5, 3]) == bf(x[16 + 5, 128 + 64 + 16 + 8 + 3])
    pl = G.xplanes(x).reshape(8, 2, 2, D.OCH)
    assert (pl[:, 0] == G.xrows(x).reshape(8, 2, D.OCH)).all() and not pl[:, 1].any()
    np.testing.assert_array_equal(G.from_xrows(G.plane(G.xplanes(x), 256, 0), 64, 256), bf(x))
    h = G.header_slots(G.Gemm(M=128, K=64, N=512, hdr=True), gate=np.arange(512) - 256, fac=np.ones(512),
                       v=np.arange(512) / 3)[2, 0]  # (core row 2's pass: channels 256 ..)
    assert h.size == G.HDR_BYTES and not h[:256].any() and h[256:512].view(bfloat16)[7] == 7
    assert (h[512:768].view(bfloat16) == 1).all() and h[768:1280].view(np.float32)[5] == np.float32(261 / 3)
    # (the C++ packer: panels bit for bit with a band pitch, hi + lo, channels first, bf16 rounding, a partial band)
    xt = (rng.standard_normal((37, 64)) * 1000).astype(np.float32)
    out = np.zeros(3 * 2400, np.uint8)
    G.pack_panels(xt.T, out, pitch=2400, lo=True, channels_first=True, bf16=True)
    xb = np.zeros((48, 128), np.float32)
    xb[:37, :64] = bf(xt)
    xb[:37, 64:] = xb[:37, :64] - bfp16.values(xb[:37, :64])
    np.testing.assert_array_equal(out.reshape(3, 2400)[:, :2304].reshape(-1), G.panels(xb))
    assert not out.reshape(3, 2400)[:, 2304:].any()
    # (statistics: row block 3's core row 2 in the padding of its half 3 C / 256 - 1)
    sums = rng.standard_normal((64, 4)).astype(np.float32)
    b = G.xrows(x)
    G.set_row_stats(b, sums, 256)
    np.testing.assert_array_equal(G.row_stats(b, 64, 256), sums)
    np.testing.assert_array_equal(G.from_xrows(b, 64, 256), bf(x))
    np.testing.assert_array_equal(b.reshape(8, 4, 1152)[3, 2, 1024:1056].view(np.float32), sums[24:32, 2])
    # (situ: core row 1's pass 1 of hidden 1024 (4 passes a row): hidden channels 64 5 .., up then gate per 16-channel
    # block)
    g = G.Gemm(M=128, K=64, N=2048, out="situ")
    rows = g.weight_rows(1)[128:256]
    np.testing.assert_array_equal(rows[[0, 15, 16, 31, 32, 127]], [320, 335, 1024 + 320, 1024 + 335, 336, 1024 + 383])


@pytest.mark.parametrize("m", [16, 100, 768, 1500, 8320, 16450])
@pytest.mark.parametrize(("nbr_max", "pairs"), [(3, False), (6, False), (6, True)])
def test_strips(m: int, nbr_max: int, pairs: bool) -> None:
    u = 2 if pairs else 1
    s = G.strips(m, nbr_max, pairs=pairs)
    bands = [b for sp in s for c in range(8) for b in range(sp.tile(c), sp.tile(c) + sp.nbr)]
    assert bands == list(range(len(bands))) and 16 * len(bands) >= m > 16 * (len(bands) - 8 * u)
    assert all(u <= sp.nbr <= nbr_max and sp.nbr % u == 0 for sp in s)
    assert max(sp.nbr for sp in s) - min(sp.nbr for sp in s) <= u
    assert len(s) == -(-m // (128 * nbr_max))


def slot_ref(g: G.Gemm, w: np.ndarray, row: int) -> np.ndarray:
    """Core row ``row``'s weight image without its headers: per pass its k-tiles [16-row block 8][k-step 8][half 2][row
    8][9 B] of bfp16 blocks (K padded to whole k-tiles); fp32 C: the k-tiles [block 4] of the pass's 64 rows, the slots'
    halves k-tiles 4 (j // 2) + j % 2 and that + 2 (K padded to the slots' k-tiles)."""
    nk = g.nkb or g.nkt
    ws = np.zeros((g.npass * g.pc, nk * D.KT), np.float32)
    ws[:, :w.shape[1]] = w[g.weight_rows(row)]
    b = bfp16.block_bytes(ws.reshape(ws.shape[0], -1, 8))
    kt = b.reshape(g.npass, g.pc // 16, 2, 8, nk, 8, 9).transpose(0, 4, 1, 5, 2, 3, 6).reshape(g.npass, nk, -1)
    if g.f32:
        j = np.arange(g.nbs)
        kt = kt[:, np.stack([4 * (j // 2) + j % 2, 4 * (j // 2) + j % 2 + 2], 1).reshape(-1)]
    return kt.reshape(g.npass, -1)


@pytest.mark.parametrize("hdr", [False, True])
@pytest.mark.parametrize("f32", [False, True])
def test_weights(hdr: bool, f32: bool) -> None:
    """The native packer's 128-row passes (``Gemm.jobs``) bit for bit, a header slot before each pass untouched."""
    g = G.Gemm(M=128, K=320, N=1024, hdr=hdr, f32=f32)  # (W: 200 columns, zero-padded to the k-tiles)
    w = np.random.default_rng(1).standard_normal((1024, 200)).astype(np.float32)
    images = {f"w{r}": np.full(g.w_bytes(), 0xCC, np.uint8) for r in range(4)}
    jobs = g.jobs(w, [(f"w{r}", 0) for r in range(4)])
    pack_arrays(job_arrays(jobs, lambda n: (n, 0, images[n].size)), lambda n: images[n])
    for r in range(4):
        img = images[f"w{r}"].reshape(g.npass, int(hdr) + g.nbs, D.Q)
        if hdr:
            assert (img[:, 0] == 0xCC).all()
        np.testing.assert_array_equal(img[:, int(hdr):].reshape(g.npass, -1), slot_ref(g, w, r))


def addresses(g: G.Gemm) -> dict:
    return {"x": 0x2000_0000, "w": [0x3000_0000 + i * 0x100_0000 for i in range(4)], "y": 0x5000_0000,
            "res": 0x6000_0000, "yp": 0x7000_0000, "st": 0x7800_0000, "st_rbs": g.K // D.PASS * D.OCH,
            "ks": 0x7c00_0000, "cmd": {k: 0x1000_0000 for k in g.cmd_keys()}}


@pytest.mark.parametrize("shape", SHAPES)
def test_dispatch(shape: str) -> None:
    """A GEMM's transaction balances (every flow's bytes, every lock) and every walk is legal."""
    g = G.Gemm(**SHAPES[shape])
    s, par = DitSeq(), [0]
    g.issue(s, par=par, **addresses(g))
    if par[0]:  # (the dispatch's closing NOP command: ``device.Dispatch``)
        for r in range(4):
            s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": 0x1000_0000, "nbytes": D.Q}]))
            for c in range(8):
                s.core(c, r, b=1)
    s.finish()


def test_checks_refuse() -> None:
    """An A object the cores take but no memtile sends, a lock left held, a walk of a size-1 dimension or past the
    memtile: refused before any NPU sees them."""
    g = G.Gemm(**SHAPES["one-k-tile"])
    s = DitSeq()
    g.issue(s, par=[0], **addresses(g))
    s.core(0, 0, a=1)
    with pytest.raises(HardwareLimitError, match="does not balance"):
        s.check()
    s = DitSeq()
    s.mem(0, 1, 5, Task([{"addr": D.GATE, "nwords": 1, "acquire": (D.L_FILL_OK, 1)}]))
    with pytest.raises(HardwareLimitError, match="lock"):
        s.check()
    with pytest.raises(HardwareLimitError, match="size 1"):
        DitSeq().mem(0, 1, 0, Task([{"addr": 0, "nwords": 288, "dims": [(288, 1), (1, 288)]}]))
    with pytest.raises(HardwareLimitError, match="past the memtile"):
        DitSeq().mem(0, 1, 0, Task([{"addr": D.out_ring(2), "nwords": 1728, "iteration": (1728, 4)}]))


# -- on the NPU

@pytest.fixture(scope="module")
def dit() -> object:
    from artlite.dit.device import DitDevice

    return DitDevice()


def mac(x: np.ndarray, w: np.ndarray, f32: bool, bias: np.ndarray | None = None, *, xq: bool = True) -> np.ndarray:
    """The C tile of x W^T of the bfp16 operands: C from bf16(bias) (or zeros), per 64-deep k-tile the fp32 products
    added to C, C rounded to bf16 after each (``f32``: never). xq: x is quantized to bfp16 (else it is bfp16 values
    already, a panels' decode: quantizing those again changes the blocks whose maximum rounded up a binade)."""
    xb, wb = bfp16.values(x) if xq else x, bfp16.values(w)
    c = np.zeros((x.shape[0], w.shape[0]), np.float32)
    if bias is not None:
        c += bf(bias)
    for k0 in range(0, x.shape[1], 64):
        c = c + xb[:, k0:k0 + 64] @ wb[:, k0:k0 + 64].T
        if not f32:
            c = bf(c)
    return c


def rstd(sums: np.ndarray, k: int) -> np.ndarray:
    """``core``'s C_NORM r per token from the statistics (tokens, 4): 1 / sqrt(((s0 + s1) + s2) + s3) / k + eps) on the
    adder, al::inv_rms of a run-time 1 / k (al::mulff's mean, for k a power of two too)."""
    t = ks.add(ks.add(ks.add(sums[:, 0], sums[:, 1]), sums[:, 2]), sums[:, 3])
    return ks.inv(ks.add(ks.mulff(t, np.float32(1 / k)), np.float32(K.EPS)), "invsqrt")


def reference(x: np.ndarray, w: np.ndarray, f32: bool, bias: np.ndarray | None = None, *,
              r: np.ndarray | None = None, v: np.ndarray | None = None, xq: bool = True) -> np.ndarray:
    """The bf16 C after the MAC (``mac``) and (r: the norm's 1 / rms per token, v its vector per channel) the norm's
    prologue bf16(r C + v) (al::mulff's products)."""
    c = mac(x, w, f32, bias, xq=xq)
    if r is not None:
        c = ks.add(ks.mulff(c, r[:, None]), v[None, :])
    return bf(c)


def pitched(b: np.ndarray, bands: int, pitch: int) -> np.ndarray:
    """Panels of ``bands`` bands with each band ``pitch`` bytes apart (the gaps zero)."""
    v = np.asarray(b, np.uint8).reshape(bands, -1)
    out = np.zeros((bands, pitch), np.uint8)
    out[:, :v.shape[1]] = v
    return out.reshape(-1)


def unpitched(b: np.ndarray, bands: int, pitch: int, width: int) -> np.ndarray:
    return np.asarray(b, np.uint8)[:bands * pitch].reshape(bands, pitch)[:, :width].reshape(-1)


def situ_ref(c: np.ndarray) -> np.ndarray:
    """Out.SITU's h of the bf16 C (tokens, N): W's rows N / 2 up, then N / 2 gate."""
    h = c.shape[1] // 2
    return ks.situ_bf16(SITU, c[:, h:], c[:, :h])


def stat_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A norm's statistics of x (tokens, K) in rows (``gemm.set_row_stats``: per core row the sums of bf16(x)^2 over
    its K / 4 channels, float64 rounded to fp32) and those sums."""
    t, k = x.shape
    sums = (bf(x).reshape(t, 4, k // 4).astype(np.float64) ** 2).sum(-1).astype(np.float32)
    b = G.xrows(np.zeros((t, k), np.float32))
    G.set_row_stats(b, sums, k)
    return b, sums


CASES = {  # (strips of 6, 5 and 3 bands: one and two k-tiles an A object, junk bands; one pass; a strip of 2 bands, a
    # partial object; segments of one k-tile; fp32 C: 64-channel passes, strips of 4 and 2 bands, junk k-tiles; an A
    # strip of 72 k-tiles, over a residual GEMM's areas in ``test_two_gemms``; C from a bias, every pass, instead of the
    # C tile the epilogues zero)
    "bf16-strips": {"M": 2000, "K": 3072, "N": 1024}, "bf16-fp32": {"M": 1000, "K": 512, "N": 2048, "f32": True},
    "bfp16": {"M": 1500, "K": 256, "N": 1536, "out": "bfp16"},
    "bfp16-fp32": {"M": 1500, "K": 320, "N": 1024, "out": "bfp16", "f32": True},
    "bfp16-one-k-tile": {"M": 256, "K": 64, "N": 512, "out": "bfp16"},
    "res-bf16": {"M": 2000, "K": 3072, "N": 1024, "out": "res"},
    "res-fp32": {"M": 700, "K": 1024, "N": 512, "out": "res", "f32": True},
    "res-3-bands": {"M": 384, "K": 1024, "N": 1024, "out": "res"},
    "fp32-long-k": {"M": 700, "K": 4608, "N": 512, "f32": True},
    "bias": {"M": 1000, "K": 512, "N": 1024, "bias": True},
    "bias-fp32": {"M": 700, "K": 320, "N": 512, "out": "bfp16", "f32": True, "bias": True},
    # (the norm's prologue: fp32 C in strips of 6, 6, 4 bands (the statistics at pass 0 and the columns' phases); situ:
    # bands in pairs, two a chunk, with the prologue, the A operand's and the output's bands apart)
    "norm-fp32": {"M": 2000, "K": 1024, "N": 512, "f32": True, "norm": True},
    "situ": {"M": 1000, "K": 512, "N": 1024, "out": "situ"},
    "situ-norm": {"M": 1500, "K": 1024, "N": 2048, "out": "situ", "norm": True, "xpitch": 19 * 1152,
                  "ypitch": 129 * 144},
}


def operands(dit: object, g: G.Gemm, rng: np.random.Generator, tag: str = "") -> tuple[dict, Callable[[], None]]:
    """Random operands of g on the device (buffers named with ``tag``): the GEMM's addresses, the check of its
    outputs against the reference."""
    T, K, N = g.tokens, g.K, g.N
    x = rng.standard_normal((T, K)).astype(np.float32)
    w = (rng.standard_normal((N, K)) / np.sqrt(K)).astype(np.float32)
    dit.alloc("x" + tag, g.x_bytes())
    dit.write("x" + tag, pitched(G.panels(x), g.bands, g.kb))
    addrs = {"x": dit.address("x" + tag), "w": dit.weights("w" + tag, g, w), "cmd": dit.commands("cmd" + tag, g)}
    dit.alloc("y" + tag, g.y_bytes())
    addrs["y"] = dit.address("y" + tag)
    hv = {}  # (the headers' vectors)
    if g.out == G.Out.RES:
        xr = (4 * rng.standard_normal((T, N))).astype(np.float32)
        gate, fac = rng.standard_normal(N).astype(np.float32), (1 + 0.1 * rng.standard_normal(N)).astype(np.float32)
        for name, n in (("res", g.y_bytes()), ("yp", g.bands * g.pb)):
            dit.alloc(name + tag, n)
            addrs[name] = dit.address(name + tag)
        dit.write("res" + tag, G.xrows(xr))
        hv.update(gate=gate, fac=fac)
    if g.bias:
        hv["bias"] = rng.standard_normal(N).astype(np.float32)
    r = None
    if g.norm:
        st, sums = stat_rows(x)
        dit.alloc("st" + tag, st.size)
        dit.write("st" + tag, st)
        addrs.update(st=dit.address("st" + tag), st_rbs=K // D.PASS * D.OCH)
        hv["v"] = (0.5 * rng.standard_normal(N)).astype(np.float32)
        r = rstd(sums, K)
    if hv:
        dit.headers("w" + tag, g, **hv)

    def check() -> None:
        ref = reference(x, w, g.f32, hv.get("bias"), r=r, v=hv.get("v"))
        if g.out == G.Out.BF16:
            y = G.from_xrows(dit.read("y" + tag, g.y_bytes()), T, N)
            if g.norm and g.f32:  # (fp32 C: the MMUL's sums are not numpy's, their last bits show where r C + v
                # cancels: there within fp32 sums' error (2^-22 of r sum |x w|), the rest bit for bit)
                scale = (np.abs(bfp16.values(x)) @ np.abs(bfp16.values(w)).T) * r[:, None]
                assert np.mean(y == ref) > 0.999
                assert (np.abs(y - ref) <= 2.0 ** -8 * np.abs(ref) + 2.0 ** -22 * scale).all()
                return
            np.testing.assert_array_equal(y, ref)
            return
        if g.out in (G.Out.BFP16, G.Out.SITU):
            n = N // 2 if g.out == G.Out.SITU else N
            y = unpitched(dit.read("y" + tag, g.y_bytes()), g.bands, g.pb, n // 8 * 144)
            np.testing.assert_array_equal(G.from_panels(y, T, n),
                                          bfp16.values(situ_ref(ref) if g.out == G.Out.SITU else ref))
            return
        xp = bf(bf(xr) + ref * bf(gate))
        y = dit.read("y" + tag, g.y_bytes())
        np.testing.assert_array_equal(G.from_xrows(y, T, N), xp)
        np.testing.assert_array_equal(G.from_panels(dit.read("yp" + tag), T, N), bfp16.values(bf(xp * bf(fac))))
        ss = (xp.reshape(T, 4, -1).astype(np.float64) ** 2).sum(-1)  # (per core row: its N / 4 channels)
        np.testing.assert_allclose(G.row_stats(y, T, N), ss, rtol=2e-6)
    return addrs, check


def gemm(case: str) -> G.Gemm:
    kw = CASES[case]
    return G.Gemm(**kw, hdr=kw.get("out") == "res" or kw.get("bias", False) or kw.get("norm", False))


@pytest.fixture(scope="module")
def invsqrt() -> None:
    """aie::invsqrt's results as the NPU computes them (``kmath_sim.load_inv``: the norms' r)."""
    from ..operators.elementwise import InvOperator

    x = ks.inv_arguments()
    ks.load_inv("invsqrt", InvOperator(size=len(x), op="invsqrt").compile().run(x))


@pytest.mark.parametrize("case", CASES)
def test_gemm(invsqrt: None, dit: object, case: str) -> None:
    g = gemm(case)
    addrs, check = operands(dit, g, np.random.default_rng(len(case)))
    d = dit.seq(nr=g.max_nr())
    d.gemm(g, **addrs)
    dit.run(d.transaction())
    check()


@pytest.mark.parametrize("pair", [("bf16-strips", "bf16-strips"), ("bf16-strips", "bf16-fp32"),
                                  ("bf16-fp32", "bf16-strips"), ("res-fp32", "fp32-long-k")],
                         ids=["same", "other", "back", "over-areas"])
def test_two_gemms(dit: object, pair: tuple[str, str]) -> None:
    """Two GEMMs in one dispatch: the second one's first strip fills behind the first one's last pass, or (other A
    strip segments) after it; the drain from chunks to halves (64-channel passes) and back; from a residual GEMM's
    areas to the rings, the second one's A strip over the areas (filled once they are drained)."""
    gs = [gemm(c) for c in pair]
    rng = np.random.default_rng(7)
    d = dit.seq(nr=min(g.max_nr() for g in gs))
    checks = []
    for i, g in enumerate(gs):
        addrs, check = operands(dit, g, rng, str(i))
        d.gemm(g, **addrs)
        checks.append(check)
    dit.run(d.transaction())
    for check in checks:
        check()


def test_split_k(dit: object) -> None:
    """down's K in two parts in one dispatch: the first's bf16 C into the residual's partial plane, the second's
    residual epilogue x' = bf16(x + bf16(C + P) gate) (its K with junk halves)."""
    M, K1, K2, N = 700, 512, 576, 512
    g1 = G.Gemm(M=M, K=K1, N=N, f32=True, planes=True)
    g2 = G.Gemm(M=M, K=K2, N=N, out="res", f32=True, hdr=True, planes=True, part=True)
    rng = np.random.default_rng(3)
    T = g1.tokens
    x = rng.standard_normal((T, K1 + K2)).astype(np.float32)
    w = (rng.standard_normal((N, K1 + K2)) / np.sqrt(K1 + K2)).astype(np.float32)
    xr = (4 * rng.standard_normal((T, N))).astype(np.float32)
    gate, fac = rng.standard_normal(N).astype(np.float32), (1 + 0.1 * rng.standard_normal(N)).astype(np.float32)
    for name, n in (("x1", g1.x_bytes()), ("x2", g2.x_bytes()), ("r", g2.y_bytes()), ("y", g2.y_bytes()),
                    ("yp", g2.bands * g2.pb)):
        dit.alloc(name, n)
    dit.write("x1", G.panels(x[:, :K1]))
    dit.write("x2", G.panels(x[:, K1:]))
    dit.write("r", G.xplanes(xr))
    w2 = dit.weights("w2", g2, w[:, K1:])
    dit.headers("w2", g2, gate=gate, fac=fac)
    d = dit.seq(nr=min(g1.max_nr(), g2.max_nr()))
    d.gemm(g1, x=dit.address("x1"), w=dit.weights("w1", g1, w[:, :K1]), cmd=dit.commands("c1", g1),
           y=dit.address("r") + N // D.PASS * D.OCH)
    d.gemm(g2, x=dit.address("x2"), w=w2, cmd=dit.commands("c2", g2), y=dit.address("y"), res=dit.address("r"),
           yp=dit.address("yp"), fence_res=True)
    dit.run(d.transaction())
    p = reference(x[:, :K1], w[:, :K1], True)
    np.testing.assert_array_equal(G.from_xrows(G.plane(dit.read("r", g2.y_bytes()), N, 1), T, N), p)
    xp = bf(bf(xr) + bf(mac(x[:, K1:], w[:, K1:], True) + p) * bf(gate))
    y = G.plane(dit.read("y", g2.y_bytes()), N, 0)
    np.testing.assert_array_equal(G.from_xrows(y, T, N), xp)
    np.testing.assert_array_equal(G.from_panels(dit.read("yp"), T, N), bfp16.values(bf(xp * bf(fac))))
    np.testing.assert_allclose(G.row_stats(y, T, N), (xp.reshape(T, 4, -1).astype(np.float64) ** 2).sum(-1), rtol=2e-6)


def test_norm_after_residual(invsqrt: None, dit: object) -> None:
    """A residual GEMM and a norm GEMM on its outputs in one dispatch (behind a fence): the norm's A the residual
    epilogue's panels, its statistics the rows' paddings, gathered for the situ GEMM's tiles (pairs of bands)."""
    M, K0, N = 1500, 512, 1024
    g1 = G.Gemm(M=M, K=K0, N=N, out="res", hdr=True)
    g2 = G.Gemm(M=M, K=N, N=2048, out="situ", hdr=True, norm=True)
    assert g1.tokens == g2.tokens and len(g2.strips) > 1
    T = g1.tokens
    rng = np.random.default_rng(11)
    a1, check1 = operands(dit, g1, rng, "1")
    w = (rng.standard_normal((g2.N, N)) / np.sqrt(N)).astype(np.float32)
    v = (0.5 * rng.standard_normal(g2.N)).astype(np.float32)
    dit.alloc("y2", g2.y_bytes())
    w2 = dit.weights("w2", g2, w)
    dit.headers("w2", g2, v=v)
    d = dit.seq(nr=min(g1.max_nr(), g2.max_nr()))
    d.gemm(g1, **a1)
    d.gemm(g2, x=a1["yp"], w=w2, cmd=dit.commands("c2", g2), y=dit.address("y2"), st=a1["y"], st_rbs=g1.rbs,
           fence=True)
    dit.run(d.transaction())
    check1()
    x = G.from_panels(dit.read("yp1"), T, N)
    r = rstd(G.row_stats(dit.read("y1", g1.y_bytes()), T, N), N)
    np.testing.assert_array_equal(G.from_panels(dit.read("y2", g2.y_bytes()), T, N),
                                  bfp16.values(situ_ref(reference(x, w, False, r=r, v=v, xq=False))))
