"""The DiT dispatches' replayed ops (artlite.dit.pieces): the transactions word for word those of issuing every op, over
sequences of blocks like the models' (GEMMs with shared and own weights, attentions, convolutions, the pages between
them) at other addresses, and the pieces few (no NPU)."""

import types
from collections.abc import Callable

import numpy as np
import pytest

from artlite import txn
from artlite.dit import attn as A
from artlite.dit import conv as C
from artlite.dit import core as K
from artlite.dit import design as D
from artlite.dit import gemm as G
from artlite.dit.device import Dispatch
from artlite.dit.pieces import Pieces
from artlite.operators.design import ROWS

DIM, HEADS = 3072, 24
Op = tuple[str, object, dict]


class Direct(Dispatch):
    """Every op issued."""

    REPLAY = False


def device(pieces: Pieces | None = None) -> types.SimpleNamespace:
    """What a dispatch takes of a ``DitDevice``: the NOPs' and pages' addresses, the pieces."""
    at = {n: 0x1_0000_0000 + 0x10000 * i for i, n in enumerate(["_nop0", "_nop1", *K.PAGES.values()])}
    return types.SimpleNamespace(address=at.__getitem__, pages={n: at[n] for n in K.PAGES.values()},
                                 pieces=pieces or Pieces())


def build(kind: type[Dispatch], npu: types.SimpleNamespace, ops: list[Op], nr: int) -> np.ndarray:
    d = kind(npu, nr=nr)
    for name, obj, kw in ops:
        getattr(d, name)(obj, **kw)
    return d.words()


def block(rng: np.random.Generator, m: int, s: int, b: dict[str, int]) -> list[Op]:
    """A DiT block's ops over m tokens (an attention of s) on the activations ``b``, weights of its own."""
    def at() -> int:
        return int(rng.integers(1 << 28, 1 << 44)) * 8

    def w() -> list[int]:
        return [at() for _ in range(ROWS)]

    def cmd(g: G.Gemm) -> dict:
        return {k: 0x2_0000_0000 + D.Q * i for i, k in enumerate(g.cmd_keys())}

    qkv = G.Gemm(M=m, K=DIM, N=3 * DIM, out=G.Out.QKV, hdr=True, norm=True)
    o = G.Gemm(M=m, K=DIM, N=DIM, out=G.Out.RES, hdr=True, planes=True)
    up = G.Gemm(M=m, K=DIM, N=16384, out=G.Out.SITU, hdr=True, norm=True)
    down = G.Gemm(M=m, K=3584, N=DIM, out=G.Out.RES, f32=True, hdr=True, planes=True, part=True)
    a = A.Attn(S=s, H=HEADS, vk=qkv.vt_keys())
    rbs = o.rbs
    return [("gemm", qkv, {"x": b["p"], "w": w(), "y": b["q"], "vt": b["v"], "vk": qkv.vt_keys(), "ks": at(),
                           "st": b["x"], "st_rbs": rbs, "cmd": cmd(qkv), "fence": True}),
            ("attn", a, {"q": b["q"], "k": b["q"] + HEADS * D.OCH, "vt": b["v"], "o": b["o"], "cmd": {0: 8, 1: 16}}),
            ("gemm", o, {"x": b["o"], "w": w(), "y": b["x"], "res": b["x"], "yp": b["p"], "cmd": cmd(o), "fence": True}),
            ("gemm", up, {"x": b["p"], "w": w(), "y": b["h"], "st": b["x"], "st_rbs": rbs, "cmd": cmd(up),
                          "fence": True}),
            ("gemm", down, {"x": b["h"], "w": w(), "y": b["x"], "res": b["x"], "yp": b["p"], "cmd": cmd(down),
                            "fence_res": True})]


def buffers(rng: np.random.Generator) -> dict[str, int]:
    return {k: int(a) << 24 for k, a in zip("pqvoxh", rng.integers(1 << 9, 1 << 20, 6), strict=True)}


def test_blocks() -> None:
    """Dispatches of DiT blocks: the first, another at other addresses, one of another prompt's length and one whose
    ops alternate; the words are the direct builder's, and from the fourth block or so on nothing is issued."""
    rng, npu = np.random.default_rng(0), device()
    counts = []
    for m, s in ((1152, 1100), (1152, 1100), (1152, 1040), (640, 600)):
        b = buffers(rng)
        ops = [op for _ in range(9) for op in block(rng, m, s, b)]
        nr = min(g.max_nr() for name, g, _ in ops if name == "gemm")
        n = len(npu.pieces._pieces)
        got = build(Dispatch, npu, ops, nr)
        np.testing.assert_array_equal(got, build(Direct, npu, ops, nr))
        counts.append(len(npu.pieces._pieces) - n)
    assert counts[1] == 0 and max(counts) <= 4 * 5 and counts[2] <= 5, counts
    mixed = [ops[int(i)] for ops in [block(rng, 640, 600, b) for _ in range(12)] for i in rng.permutation(5)]
    np.testing.assert_array_equal(build(Dispatch, npu, mixed, nr), build(Direct, npu, mixed, nr))


def test_vae() -> None:
    """The VAE decoder's kinds: convolutions, group norms and its attention, each followed by every other."""
    rng, npu = np.random.default_rng(1), device()
    lv = C.Level.of(256, 256, 0)
    b = buffers(rng)

    def conv(c: C.Conv, **kw: int) -> Op:
        return "conv", c, {"x": b["x"], "w": [int(v) << 12 for v in rng.integers(1, 1 << 30, c.s)], "y": b["o"],
                           "cmd": [4096 * i for i in range(1, 5)], "hdr": [4096 * i for i in range(5, 9)],
                           "st": 1 << 20} | kw

    kinds: list[Callable[[], Op]] = [
        lambda: conv(C.Conv(lv=lv, cin=384, cout=384, s_in=4)),
        lambda: conv(C.Conv(lv=lv, cin=384, cout=384, s_in=4, res=True), xs=b["h"]),
        lambda: conv(C.GnApply(lv=lv, cin=384, cout=384, k=1, s_in=4, silu=True, groups=32, eps=1e-6)),
        lambda: ("vattn", A.VAttn(lv), {"q": b["q"], "k": b["p"], "vt": b["v"], "o": b["o"], "cmd": {0: 8, 1: 16}})]
    ops = [k() for i in rng.integers(0, 4, 40) for k in (kinds[i],)]
    nr = min(op[1].max_nr() for op in ops if op[0] == "conv")
    np.testing.assert_array_equal(build(Dispatch, npu, ops, nr), build(Direct, npu, ops, nr))


def test_address() -> None:
    """A replayed op's address that is no word's."""
    rng, npu = np.random.default_rng(2), device()
    ops = block(rng, 640, 600, buffers(rng))
    build(Dispatch, npu, ops, 2)
    ops[1][2]["q"] += 2
    with pytest.raises(txn.HardwareLimitError, match="addresses"):
        build(Dispatch, npu, ops, 2)
