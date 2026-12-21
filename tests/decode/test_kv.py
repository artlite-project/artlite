"""The decode overlays' KV caches, host side (``decode/kv.py``): the record layout of a KV head's cache
groups, a chain's ranges of the groups and their A fills, the records a chain's end emits. No NPU."""

import numpy as np
import pytest

from artlite.decode import kv
from artlite.decode.attn_overlay import CacheKind
from artlite.decode.vring import tails

from . import kv_ref

CHAIN = 4  # (Gemma's: the columns of a KV head)


@pytest.mark.parametrize("hd", [256, 512])
def test_kv_groups_roundtrip(hd: int) -> None:
    """kv_groups / kv_from_groups: K (bfp16 hi + lo) to 14 bits below its block's maximum, V to 7."""
    gen = np.random.default_rng(hd)
    pg = kv.Records(hd).pg(9216)
    assert pg == 16 * (9216 // (144 * hd // 8))  # positions per group
    k = gen.standard_normal((3 * pg, hd)).astype(np.float32)
    v = gen.standard_normal((3 * pg, hd)).astype(np.float32)
    g = kv_ref.kv_groups(k, v, 9216)
    assert g.shape == (3, 3, 9216)
    k2, v2 = kv.kv_from_groups(g, hd)
    kmax = np.abs(k.reshape(-1, 8)).max(-1).repeat(8).reshape(k.shape)  # per 8 dims of a position
    vmax = np.abs(v.reshape(-1, 8, hd)).max(-2, keepdims=True)  # per dim over the 8 positions of a record
    assert np.all(np.abs(k2 - k) <= kmax * 2.0 ** -12)
    assert np.all(np.abs(v2.reshape(-1, 8, hd) - v.reshape(-1, 8, hd)) <= vmax * 2.0 ** -6)


def test_kv_groups_layout() -> None:
    """Head_dim 256 in objects of 9280 B (qwen35's): groups of 32 positions; a K block where the cores read it."""
    rng = np.random.default_rng(0)
    k = rng.standard_normal((64, 256)).astype(np.float32)
    v = rng.standard_normal((64, 256)).astype(np.float32)
    g = kv_ref.kv_groups(k, v, 9280)
    assert g.shape == (2, 3, 9280)
    k2, v2 = kv.kv_from_groups(g, 256)
    assert np.abs(k2 - k).max() < 2 ** -13 * np.abs(k).max() and np.abs(v2 - v).max() < 2 ** -6 * np.abs(v).max()
    # record 5 (group 1, its first K object's second record), position 3, d-block 7: the hi block at
    # [record][hi][db][position]
    rk = kv.Records(256).k_bytes
    blk = g[1, 0, rk + 72 * 7 + 9 * 3:rk + 72 * 7 + 9 * 4]
    vals = blk[1:].view(np.int8).astype(np.float32) * 2.0 ** (int(blk[0]) - 133)
    assert np.abs(vals - k[8 * 5 + 3, 56:64]).max() < 2 ** -6 * np.abs(k[8 * 5 + 3, 56:64]).max() + 1e-6


def test_kv_groups_dmajor() -> None:
    """The d-block-major layout (qwen35's): the same values; a K record [d-block][hi | lo], a V object's records in
    pairs [d-block][record of 2]."""
    rng = np.random.default_rng(1)
    k = rng.standard_normal((64, 256)).astype(np.float32)
    v = rng.standard_normal((64, 256)).astype(np.float32)
    g, gd = kv_ref.kv_groups(k, v, 9280), kv_ref.kv_groups(k, v, 9280, dmajor=True)
    for a, b in zip(kv.kv_from_groups(g, 256), kv.kv_from_groups(gd, 256, dmajor=True), strict=True):
        assert np.array_equal(a, b)
    rk, rv = kv.Records(256).k_bytes, kv.Records(256).v_bytes
    # record 5 (group 1, its first K object's second record), d-block 7: hi, lo panels; record 6's (the V object's
    # third: its second pair's first) V panel of d-block 7
    assert np.array_equal(gd[1, 0, rk + 144 * 7:rk + 144 * 8], np.concatenate(
        [g[1, 0, rk + 72 * 7:rk + 72 * 8], g[1, 0, rk + 72 * 39:rk + 72 * 40]]))
    assert np.array_equal(gd[1, 2, 2 * rv + 144 * 7:2 * rv + 144 * 7 + 72], g[1, 2, 2 * rv + 72 * 7:2 * rv + 72 * 8])


@pytest.mark.parametrize(("first", "g"), [(0, 0), (0, 5), (3, 19), (2, 4)])
def test_ranges(first: int, g: int) -> None:
    """The columns cover first .. g once, in order; the last column holds g; with fewer groups than columns the empty
    ones come first."""
    parts = kv.ranges(first=first, g=g, chain=CHAIN)
    assert len(parts) == CHAIN
    assert [x for g0, n in parts for x in range(g0, g0 + n)] == list(range(first, g + 1)), parts
    assert parts[-1][0] <= g < parts[-1][0] + parts[-1][1]
    ns = [n for _, n in parts]
    assert ns == sorted(ns) if g + 1 - first < CHAIN else min(ns) > 0


@pytest.mark.parametrize(("g0", "n"), [(0, 0), (0, 3), (3, 4), (2, 6)])
def test_fill(g0: int, n: int) -> None:
    """The A fill of a range reads its groups' objects (3 per group) in group order; an empty range one object."""
    a0, n0 = kv.fill(g0, n)
    assert list(range(a0, a0 + n0)) == ([3 * g + i for g in range(g0, g0 + n) for i in range(3)] if n else [0])


@pytest.mark.parametrize("wrap", [10, 16])
def test_ring_fills(wrap: int) -> None:
    """A ring's (``CacheKind.wrap``) two fills of a range read its groups' slots' objects in group order, each fill at
    least one object, wherever the range wraps; an empty range two objects; offsets map to the slots."""
    kind = CacheKind(hd=128, pg=64, groups=8 + wrap, guard=8, window=513, wrap=wrap)
    G = 3
    for g0 in range(3 * wrap):
        for n in range(10):
            f = kind.fills(g0, n, G)
            assert len(f) == 2 and all(k >= 1 for _, k in f), (g0, n, f)
            got = [x for a, k in f for x in range(a, a + k)]
            assert got == ([G * (g % wrap) + i for g in range(g0, g0 + n) for i in range(G)] if n else [0, 0]), (g0, n)
    gb = G * 9216
    assert kind.at(5 * gb + 100, gb) == 5 * gb + 100 and kind.at((wrap + 3) * gb + 7, gb) == 3 * gb + 7
    linear = CacheKind(hd=128, pg=64, groups=40)
    assert linear.fills(3, 4, G) == (kv.fill(3, 4),) and linear.at(30 * gb, gb) == 30 * gb


@pytest.mark.parametrize(("hd", "p", "S"), [(512, p, S) for p, S in [(0, 1), (7, 1), (7, 2), (30, 4), (15, 3), (9, 4)]]
                         + [(256, 7, 1), (256, 30, 4)])  # (hd 256 differs only in the records per group)
def test_emit_order(hd: int, p: int, S: int) -> None:
    """The K records of positions p and p + S - 1 in group order, then per open record its V panels and ring slot;
    a step of several slots in one record: each twice, a step of one slot: once."""
    out = kv.emit_order(p=p, S=S, hd=hd, a_bytes=9216)
    recs = sorted({p // 8, (p + S - 1) // 8})
    if len(recs) == 1 and S > 1:
        recs *= 2
    assert len(out) == 3 * len(recs) == 3 * tails(S)
    k = [r for kind, r in out if kind == "K"]
    assert sorted(k) == recs and out[:len(recs)] == [("K", r) for r in k]
    assert out[len(recs):] == [x for r in recs for x in (("V", r), ("R", r))]
    rg = kv.Records(hd).rg(9216)
    assert [r // rg for r in k] == sorted(r // rg for r in k)


def test_kv_groups_pairs() -> None:
    """One K panel per 8 dims (qwen35's): 2 objects a group, a K object of pairs of records [d-block][record of 2] as a V
    object's."""
    rng = np.random.default_rng(2)
    k = rng.standard_normal((64, 256)).astype(np.float32)
    v = rng.standard_normal((64, 256)).astype(np.float32)
    g = kv_ref.kv_groups(k, v, 9280, 1, dmajor=True)
    assert g.shape == (2, 2, 9280)
    k2, v2 = kv.kv_from_groups(g, 256, dmajor=True)
    assert np.abs(k2 - k).max() < 2 ** -6 * np.abs(k).max()
    assert np.array_equal(v2, kv.kv_from_groups(kv_ref.kv_groups(k, v, 9280, dmajor=True), 256, dmajor=True)[1])
    r = kv.Records(256, 1).k_bytes
    # record 7 (group 1's last: its second pair's second), d-block 5, position 2
    blk = g[1, 0, 2 * r + 144 * 5 + 72 + 9 * 2:][:9]
    vals = blk[1:].view(np.int8).astype(np.float32) * 2.0 ** (int(blk[0]) - 133)
    assert np.abs(vals - k[8 * 7 + 2, 40:48]).max() < 2 ** -6 * np.abs(k[8 * 7 + 2, 40:48]).max() + 1e-6
