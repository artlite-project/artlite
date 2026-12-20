"""The DiT overlay's Q / K / V epilogue (``gemm.Out.QKV``, ``core``'s O_QKV): its layouts, the dispatches' checks, and on
the NPU its Q, K, V^T and K's sums bit for bit against numpy's emulation of the cores' arithmetic (the block's norm,
the heads' norms, the rotation, K smoothing, the bfp16 panels), then a qkv GEMM and the attention on its outputs in one
dispatch."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.dit import attn as A
from artlite.dit import core as K
from artlite.dit import design as D
from artlite.dit import gemm as G
from artlite.dit.seq import DitSeq, ShimTask
from artlite.operators import bfp16

from ..operators import kmath_sim as ks
from . import attn_ref, test_gemm

SCALE = np.float32(np.log2(np.e) / np.sqrt(D.PASS))
SHAPES = {  # (the DiT's at 1024² with CFG; strips of 6 bands (one k-tile an A object), 3 (two), 2 (three: the rope
    # k-tiles' last object half padding); Kn: K with the block's norm, a multiple of 512)
    "dit": {"M": 8320, "K": 3072, "Kn": 3072, "H": 24}, "six": {"M": 1500, "K": 256, "Kn": 512, "H": 4},
    "three": {"M": 384, "K": 256, "Kn": 512, "H": 8}, "two": {"M": 256, "K": 192, "Kn": 1536, "H": 4},
}


def gemm(shape: str, norm: bool = False) -> G.Gemm:
    kw = SHAPES[shape]
    return G.Gemm(M=kw["M"], K=kw["Kn" if norm else "K"], N=3 * kw["H"] * D.PASS, out="qkv", hdr=True, norm=norm)


def rope_rows(tokens: int, rng: np.random.Generator) -> np.ndarray:
    """RoPE rows (tokens, 128) [sin 64 | cos 64] in bf16 of random positions (MOSS-Image's 4 coordinates x 16 bands)."""
    pos = rng.integers(-40, 300, (tokens, 4)).astype(np.float32)
    ph = (pos[:, :, None] * (1 / 10000.0 ** (np.arange(16, dtype=np.float32) / 16))).reshape(tokens, 64)
    return np.concatenate([np.sin(ph), np.cos(ph)], 1).astype(bfloat16).astype(np.float32)


def test_layouts() -> None:
    rng = np.random.default_rng(0)
    sc = rope_rows(32, rng)
    b = G.rope_pieces(sc).reshape(2, 4, 1152)
    # (band 1's piece 3: row block 3 (tokens 24 .. 31), pairs half 1; its [h 1][cb 0] cos: pairs 48 .. 55)
    v = b[1, 3, :1024].copy().view(bfloat16).astype(np.float32).reshape(2, 2, 2, 8, 8)
    np.testing.assert_array_equal(v[1, 0, 0], sc[24:32, 64 + 48:64 + 56])
    np.testing.assert_array_equal(v[1, 0, 1], sc[24:32, 48:56])
    assert not b[:, :, 1024:].any()
    g = gemm("six")
    assert (g.heads, g.npass, g.nka, g.nro) == (4, 3, 8, 4)
    assert [g.pass_head(r, p) for r, p in ((0, 0), (3, 0), (1, 1), (2, 2))] == [(0, 0), (0, 3), (1, 1), (2, 2)]
    np.testing.assert_array_equal(g.weight_rows(2)[[0, 128, 256]], [256, 512 + 256, 1024 + 256])
    assert (gemm("three").kpo, gemm("three").nro, gemm("two").kpo, gemm("two").nro) == (2, 2, 3, 2)
    hs = G.qkv_slots(g, q_norm=np.arange(128), k_norm=np.ones(128), c=np.arange(4)[:, None] + np.full((4, 128), 0.5),
                     v=np.arange(3 * 4 * 128) / 4)
    h = hs[3, 0]  # (core row 3's pass 0: head 3's Q)
    assert h.view(np.int32)[K.H_KIND] == K.QKV_Q and h.view(np.int32)[K.H_SCALE] == SCALE.view(np.int32)
    assert h[:256].view(bfloat16)[5] == 5 and not h[512:768].any()
    h = hs[2, 1]  # (head 2's K: its norm, mean key and the norm's v of its rows (4 + 2) 128 ..)
    assert h.view(np.int32)[K.H_KIND] == K.QKV_K and (h[:256].view(bfloat16) == 1).all()
    assert (h[512:768].view(bfloat16) == 2.5).all() and h[768:1280].view(np.float32)[3] == np.float32(771 / 4)
    assert hs[0, 2].view(np.int32)[K.H_KIND] == K.QKV_V and not hs[0, 2, :256].any()


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_dispatch(shape: str, norm: bool) -> None:
    """A Q / K / V GEMM's transaction balances (every flow's bytes, every lock) and every walk is legal."""
    g = gemm(shape, norm)
    s, par = DitSeq(), [0]
    g.issue(s, par=par, **test_gemm.addresses(g), vt=0x6000_0000)
    if par[0]:
        for r in range(4):
            s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": 0x1000_0000, "nbytes": D.Q}]))
            for c in range(8):
                s.core(c, r, b=1)
    s.finish()


def _sumsq(c: np.ndarray) -> np.ndarray:
    """A head's tokens' sums of squares (c: bf16 values (tokens, 128)) as ``core``'s qkn: per lane (channel % 8) over
    the 16 sub-blocks in order (channels 8 (4 block + 2 half + cb) ..), then the lanes' sum tree (al::row8_reduce)."""
    acc = np.zeros((c.shape[0], 8), np.float32)
    for k in range(16):
        g = 4 * ((k >> 1) & 3) + 2 * (k >> 3) + (k & 1)
        v = c[:, 8 * g:8 * g + 8]
        acc = ks.mac(acc, v, v)
    r1 = ks.add(acc[:, 0::2], acc[:, 1::2])
    r2 = ks.add(r1[:, 0::2], r1[:, 1::2])
    return ks.add(r2[:, 0], r2[:, 1])


def qk_head(c: np.ndarray, w: np.ndarray, sc: np.ndarray, scale: np.float32,
            cm: np.ndarray | None = None) -> np.ndarray:
    """``core``'s Q / K of a head: c the bf16 C (tokens, 128), w its norm weights, sc the tokens' rope rows [sin |
    cos], scale the pass's, cm K's mean key (K smoothing; None: zeros): the rotated bf16 values (tokens, 128), before
    the panels' bfp16."""
    r = ks.mulff(ks.inv_rms(_sumsq(c), D.PASS, K.EPS), scale)
    rh, rl = ks.split(r[:, None])
    n = ks.bf16(ks.mul(ks.bf16(ks.mac(ks.mul(c, rh), c, rl)), ks.bf16(w)))
    a, b, co, si = n[:, :64], n[:, 64:], sc[:, 64:], sc[:, :64]
    cm = np.zeros(D.PASS, np.float32) if cm is None else ks.bf16(cm)
    return np.concatenate([ks.bf16(ks.mac(ks.mac(ks.mul(a, co), -b, si), -cm[:64], 1)),
                           ks.bf16(ks.mac(ks.mac(ks.mul(b, co), a, si), -cm[64:], 1))], 1)


def reference(x: np.ndarray, w: np.ndarray, qn: np.ndarray, kn: np.ndarray, sc: np.ndarray, H: int, *,
              r: np.ndarray | None = None, v: np.ndarray | None = None, cm: np.ndarray | None = None,
              xq: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q's and K's values (tokens, 2 H 128: y's panels), V's (tokens, H 128: V^T's blocks of 8 tokens), K's before
    the panels (tokens, H, 128); r, v: the block's norm, xq (``test_gemm.reference``), cm: K's mean keys (H, 128)."""
    c = test_gemm.reference(x, w, False, r=r, v=v, xq=xq)
    hd = D.PASS
    kv = np.stack([qk_head(c[:, hd * (H + h):hd * (H + h + 1)], kn, sc, np.float32(1), None if cm is None else cm[h])
                   for h in range(H)], 1)
    qk = np.concatenate([qk_head(c[:, hd * h:hd * (h + 1)], qn, sc, SCALE) for h in range(H)]
                        + [kv.reshape(len(c), -1)], 1)
    return bfp16.values(qk), bfp16.values(c[:, 2 * H * hd:].T).T, kv


def ksums_ref(g: G.Gemm, kv: np.ndarray) -> np.ndarray:
    """``core``'s K sums per command, column, K pass and core row (fp32 [128]: ``gemm.Gemm.ks_bytes``) of the K values
    kv (tokens, H, 128): over the tile's row blocks in order (lanes [token 8][channel 8]), then a row block's tokens
    as a tree (lanes j and j + 32, + 16, + 8)."""
    n = g.heads // 4
    out = np.zeros((len(g.strips), 8, n, 4, D.PASS), np.float32)
    for si, sp in enumerate(g.strips):
        for c in range(8):
            for p in range(n, 2 * n):
                t = g.strips[si - 1] if p < g.phase[c] else sp
                v = kv[16 * t.tile(c):16 * (t.tile(c) + t.nbr), 4 * (p - n):4 * (p - n + 1)]
                acc = v[:8]
                for rb in range(1, 2 * t.nbr):
                    acc = ks.add(acc, v[8 * rb:8 * rb + 8])
                a4 = ks.add(acc[:4], acc[4:])
                a2 = ks.add(a4[:2], a4[2:])
                out[si, c, p - n] = ks.add(a2[0], a2[1])
    return out


@pytest.fixture(scope="module")
def dit() -> object:
    from artlite.dit.device import DitDevice

    return DitDevice()


invsqrt = test_gemm.invsqrt


def rope_panels(x: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """An Out.QKV GEMM's A operand: the panels of x (tokens, K) with each band's rope k-tiles (``gemm.rope_pieces`` of
    the tokens' rows sc) after its K."""
    t = x.shape[0]
    return np.concatenate([G.panels(x).reshape(t // 16, -1), G.rope_pieces(sc).reshape(t // 16, -1)], 1).reshape(-1)


def operands(dit: object, g: G.Gemm, rng: np.random.Generator, vk: int = 0, ypad: int = 0) -> tuple[dict, dict]:
    """Random operands of g on the device (x, W with a realistic C, the norms' weights, rope rows): the GEMM's
    addresses and the host arrays."""
    T = g.tokens
    x = rng.standard_normal((T, g.K)).astype(np.float32)
    w = (2 * rng.standard_normal((g.N, g.K)) / np.sqrt(g.K)).astype(np.float32)
    qn, kn = (1 + 0.2 * rng.standard_normal((2, D.PASS))).astype(np.float32)
    sc = rope_rows(T, rng)
    vk = g.vt_keys(vk)
    dit.alloc("x", g.x_bytes())
    dit.write("x", rope_panels(x, sc))
    dit.alloc("y", max(g.y_bytes(), ypad))
    dit.write("y", np.zeros(max(g.y_bytes(), ypad), np.uint8))
    dit.alloc("vt", g.vt_bytes(vk))
    dit.write("vt", np.zeros(g.vt_bytes(vk), np.uint8))
    dit.alloc("ks", g.ks_bytes())
    addrs = {"x": dit.address("x"), "w": dit.weights("w", g, w), "cmd": dit.commands("cmd", g),
             "y": dit.address("y"), "vt": dit.address("vt"), "vk": vk, "ks": dit.address("ks")}
    h = {"x": x, "w": w, "qn": qn, "kn": kn, "sc": sc, "vk": vk}
    if g.norm:  # (the block's norm and K smoothing)
        st, sums = test_gemm.stat_rows(x)
        dit.alloc("st", st.size)
        dit.write("st", st)
        addrs.update(st=dit.address("st"), st_rbs=g.K // D.PASS * D.OCH)
        h.update(r=test_gemm.rstd(sums, g.K), v=(0.5 * rng.standard_normal(g.N)).astype(np.float32),
                 cm=(0.3 * rng.standard_normal((g.heads, D.PASS))).astype(np.float32))
    dit.qkv_headers("w", g, q_norm=qn, k_norm=kn, c=h.get("cm"), v=h.get("v"))
    return addrs, h


@pytest.mark.parametrize("norm", [False, True], ids=["plain", "norm"])
@pytest.mark.parametrize("shape", ["six", "three", "two"])
def test_qkv(invsqrt: None, dit: object, shape: str, norm: bool) -> None:
    """Q, K and V^T; with the block's norm (the statistics: at pass 0 and the columns' phases) and K smoothing."""
    g = gemm(shape, norm)
    addrs, h = operands(dit, g, np.random.default_rng(len(shape)))
    d = dit.seq(nr=g.max_nr())
    d.gemm(g, **addrs)
    dit.run(d.transaction())
    T, H = g.tokens, g.heads
    qk, v, kv = reference(h["x"], h["w"], h["qn"], h["kn"], h["sc"], H, r=h.get("r"), v=h.get("v"), cm=h.get("cm"))
    np.testing.assert_array_equal(G.from_panels(dit.read("y"), T, 2 * H * D.PASS), qk)
    np.testing.assert_array_equal(A.from_vt_panels(dit.read("vt"), T, H * D.PASS, h["vk"]), v)
    b = dit.read("ks", g.ks_bytes())
    sums = np.ascontiguousarray(b.reshape(len(g.strips), 8, H // 4, 4, D.OCH)[..., :512]).view(np.float32)
    np.testing.assert_array_equal(sums, ksums_ref(g, kv))
    np.testing.assert_allclose(g.ksums(b), kv.sum(0, dtype=np.float64), rtol=1e-5, atol=1e-4 * T)


def test_qkv_attention(invsqrt: None, dit: object) -> None:
    """A qkv GEMM and the attention on its Q, K (pitch: both side by side) and V^T in one dispatch, against the
    emulation on the reference's operands."""
    S, Hh = 700, 4
    g = G.Gemm(M=S, K=256, N=3 * Hh * D.PASS, out="qkv", hdr=True)
    a0 = A.Attn(S=S, H=Hh)
    a = A.Attn(S=S, H=Hh, pitch=2 * Hh * D.OCH, vk=g.vt_keys(a0.nk))
    addrs, h = operands(dit, g, np.random.default_rng(5), vk=a.vk, ypad=a.nq // 16 * a.pitch)
    dit.alloc("o", a.o_bytes())
    d = dit.seq(nr=g.max_nr())
    d.gemm(g, **addrs)
    d.attn(a, q=addrs["y"], k=addrs["y"] + Hh * D.OCH, vt=addrs["vt"], o=dit.address("o"),
           cmd=dit.attn_commands("acmd", a))
    dit.run(d.transaction())
    qk, v, _ = reference(h["x"], h["w"], h["qn"], h["kn"], h["sc"], Hh)
    out = G.from_panels(dit.read("o"), a.nq, Hh * D.PASS)[:S]
    T = g.tokens  # (the queries past S: the GEMM's outputs of x's padding up to T, then zeros: a pair's raise is its
    # padding's too)
    for hh in range(Hh):
        hs = slice(D.PASS * hh, D.PASS * (hh + 1))
        q = np.zeros((a.nq, D.PASS), np.float32)
        q[:T] = qk[:, hs]
        k = np.zeros((a.nk, D.PASS), np.float32)
        k[:S] = qk[:S, D.PASS * Hh + D.PASS * hh:D.PASS * Hh + D.PASS * (hh + 1)]
        vv = np.zeros((a.nk, D.PASS), np.float32)
        vv[:S] = v[:S, hs]
        emu = attn_ref.emulate(q, k, vv, S)[:S]
        same = np.mean(out[:, hs] == emu)
        assert same > 0.99, (hh, same, np.abs(out[:, hs] - emu).max())
