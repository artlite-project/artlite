"""The DiT overlay's attention (``artlite.dit.attn``): its layouts, the dispatches' checks (``seq.DitSeq.check``) at the
DiT's shapes, and on the NPU its outputs against the emulation of the cores' arithmetic (``attn_ref.emulate``) and
against exact attention."""

from collections.abc import Callable

import numpy as np
import pytest

from artlite.dit import attn as A
from artlite.dit import design as D
from artlite.dit import gemm as G
from artlite.dit.seq import DitSeq, ShimTask
from artlite.operators import bfp16

from . import attn_ref, test_gemm

SHAPES = {  # (1024² and 2048² with one branch's text: S = image + text tokens, 24 heads; small ones)
    "1024": {"S": 4160, "H": 24}, "2048": {"S": 16450, "H": 24}, "one-block": {"S": 40, "H": 1},
    "odd-heads": {"S": 1600, "H": 3},
}


def test_layouts() -> None:
    rng = np.random.default_rng(0)
    v = rng.standard_normal((100, 256)).astype(np.float32)
    b = A.vt_panels(v, 128)
    assert b.size == 2 * 128 * 128 * 9 // 8
    # (V^T blocks of 8 keys: head 1's d-band 2, key panel 5, half 1 is channels 128 + 40 .. 47, keys 40 .. 47)
    raw = b.reshape(16, 16, 2, 8, 9)
    np.testing.assert_array_equal(bfp16.block_values(raw[8 + 2, 5, 1]), bfp16.values(v[40:48, 168:176].T))
    vp = np.zeros((128, 256), np.float32)
    vp[:100] = v
    np.testing.assert_array_equal(A.from_vt_panels(b, 100, 256, 128), bfp16.values(vp.T).T[:100])
    a = A.Attn(S=100, H=2)
    assert (a.nkb, a.nk, a.npass, a.nq, a.masked) == (2, 128, 1, 1536, True)
    m = a.mask().astype(np.float32)
    assert (m[:36] == 0).all() and (m[36:] == A.MASKED).all()


def addresses() -> dict:
    return {"q": 0x2000_0000, "k": 0x3000_0000, "vt": 0x4000_0000, "o": 0x5000_0000,
            "cmd": {0: 0x1000_0000, 1: 0x1000_0000 + D.Q}}


@pytest.mark.parametrize("shape", SHAPES)
def test_dispatch(shape: str) -> None:
    """An attention's transaction balances (every flow's bytes, every lock) and every walk is legal."""
    a = A.Attn(**SHAPES[shape])
    s, par = DitSeq(), [0]
    a.issue(s, par=par, **addresses())
    if par[0]:
        for r in range(4):
            s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": 0x1000_0000, "nbytes": D.Q}]))
            for c in range(8):
                s.core(c, r, b=1)
    s.finish()


# -- on the NPU

@pytest.fixture(scope="module")
def dit() -> object:
    from artlite.dit.device import DitDevice

    return DitDevice()


CASES = {  # (one pass, a masked last block; two heads; a pass and a part of another; blocks without a mask)
    "masked": {"S": 200, "H": 2}, "two-passes": {"S": 1700, "H": 1}, "whole-blocks": {"S": 640, "H": 2},
}


def operands(dit: object, a: A.Attn, rng: np.random.Generator, tag: str = "", *,
             far: bool = False) -> tuple[dict, Callable[[], None]]:
    """Random Q (scores of about 3.4 in log2 units: a realistic softmax), K, V with their paddings (finite) on the
    device (buffers named with ``tag``): the attention's addresses, the check of its outputs against the emulation and
    exact attention. ``far``: the scores around +-256 .. 4096 by query, 9 higher or lower per key block (references
    that bf16 does not hold, raised in most blocks)."""
    c = a.H * A.HD
    q = (0.3 * rng.standard_normal((a.nq, c))).astype(np.float32)
    k = rng.standard_normal((a.nk, c)).astype(np.float32)
    v = rng.standard_normal((a.S, c)).astype(np.float32)
    if far:
        q[:, 112:120] = rng.choice([-32, -16, -8, -2, 2, 8, 16, 32], (a.nq, 1))
        q[:, 120:128] = np.where(q[:, 112:113] < 0, -1.125, 1.125)
        k[:, 112:120], k[:, 120:128] = 16, (np.arange(a.nk) // A.KB)[:, None]
    for name, data in (("q", G.panels(q)), ("k", G.panels(k)), ("vt", A.vt_panels(v, a.nk))):
        dit.alloc(name + tag, data.size)
        dit.write(name + tag, data)
    dit.alloc("o" + tag, a.o_bytes())
    addrs = {n: dit.address(n + tag) for n in ("q", "k", "vt", "o")} | {"cmd": dit.attn_commands("acmd" + tag, a)}

    def check() -> None:
        out = G.from_panels(dit.read("o" + tag), a.nq, c)[:a.S]
        qv, kv = bfp16.values(q), bfp16.values(k)
        vv = A.from_vt_panels(A.vt_panels(v, a.nk), a.nk, c, a.nk)
        for h in range(a.H):
            hs = slice(A.HD * h, A.HD * (h + 1))
            emu = attn_ref.emulate(qv[:, hs], kv[:, hs], vv[:, hs], a.S)[:a.S]  # (a pair's raise: its padding's too)
            ex = attn_ref.exact(q[:a.S, hs], k[:a.S, hs], v[:, hs])
            got = out[:, hs]
            scale = np.abs(ex).max(1, keepdims=True)
            same = np.mean(got == emu)
            assert same > 0.99, (h, same, np.abs(got - emu).max())
            err = np.abs(got - ex) / scale
            assert np.median(err) < 0.01 and err.max() < (0.2 if far else 0.1), (h, np.median(err), err.max())
    return addrs, check


@pytest.mark.parametrize("case", CASES)
def test_attention(dit: object, case: str) -> None:
    a = A.Attn(**CASES[case])
    addrs, check = operands(dit, a, np.random.default_rng(len(case)))
    d = dit.seq()
    d.attn(a, **addrs)
    dit.run(d.transaction())
    check()


def test_far_scores(dit: object) -> None:
    """References past bf16's integers (256), raised: the sums' scaling is the references' own change."""
    a = A.Attn(S=1700, H=1)
    addrs, check = operands(dit, a, np.random.default_rng(5), far=True)
    d = dit.seq()
    d.attn(a, **addrs)
    dit.run(d.transaction())
    check()


def test_between_gemms(dit: object) -> None:
    """A GEMM, an attention and a GEMM in one dispatch (the pages' changes, the NOPs that keep the B slots even for a
    page), then a dispatch of the attention again (a dispatch sends its first page whatever the cores hold)."""
    rng = np.random.default_rng(11)
    g0, g1 = test_gemm.gemm("bias"), test_gemm.gemm("bf16-fp32")
    a = A.Attn(**CASES["two-passes"])
    (ag0, check0), (aa, checka), (ag1, check1) = (test_gemm.operands(dit, g0, rng, "g0"), operands(dit, a, rng, "a"),
                                                   test_gemm.operands(dit, g1, rng, "g1"))
    d = dit.seq(nr=min(g0.max_nr(), g1.max_nr()))
    d.gemm(g0, **ag0)
    d.attn(a, **aa)
    d.gemm(g1, **ag1)
    dit.run(d.transaction())
    for check in (check0, checka, check1):
        check()
    dit.write("oa", np.zeros(a.o_bytes(), np.uint8))
    d = dit.seq()
    d.attn(a, **aa)
    dit.run(d.transaction())
    checka()
