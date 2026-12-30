"""The MoE routing's host side (``artlite.decode.route``, no NPU): the deal of a union over the columns and the control
packets of a column's items (the kernel's host models, ``route_ref``), the units' deals, the units routing's top k."""

import functools
import itertools

import numpy as np
import pytest

from artlite import _native, txn
from artlite.decode import route as MR
from artlite.decode.model import ModelOverlay
from artlite.operators.design import COLS
from artlite.operators.fused.ctrlpkt import slot
from artlite.txn import HardwareLimitError

from . import route_ref as RR


@pytest.mark.parametrize("u", [8, 13, 17, 21, 31, 32, 33, 48, 63, 64])
def test_deal(u: int) -> None:
    """A union of u experts over the columns: every half once, whole experts first, at most MAX_ITEMS items a chain (one
    for 32 experts) and ceil(2 u / 8) halves per column (the busiest column of an ideal deal of halves)."""
    union = sorted(np.random.default_rng(u).choice(256, u, replace=False).tolist())
    top = MR.max_items(MR.chains(1, u))
    items = RR.deal(union, COLS, items=top)
    halves = [(e, h) for col in items for e, h0, h1 in col for h in range(h0, h1 + 1)]
    assert sorted(halves) == sorted((e, h) for e in union for h in (0, 1))
    assert max(len(col) for col in items) <= top
    assert max(sum(h1 - h0 + 1 for _, h0, h1 in col) for col in items) == -(-2 * u // COLS)
    for col in items:  # (whole experts, then halves)
        whole = [h1 - h0 == 1 for _, h0, h1 in col]
        assert whole == sorted(whole, reverse=True)


@pytest.mark.parametrize("u", range(COLS, 4 * COLS + 1))
def test_deal_units(u: int) -> None:
    """A union of u experts of units of work 4, 4, 1 (Inkling's) by ``deal_table``: every unit once, at most MAX_ITEMS
    items a column, and no deal of as many items leaves the busiest column less."""
    work = (4, 4, 1)
    union = sorted(np.random.default_rng(u).choice(128, u, replace=False).tolist())
    items = RR.deal_units(union, COLS, work)
    units = [(e, v) for col in items for e, u0, u1 in col for v in range(u0, u1 + 1)]
    assert sorted(units) == sorted((e, v) for e in union for v in range(len(work)))
    assert max(len(col) for col in items) <= MR.MAX_ITEMS
    busiest = max(sum(sum(work[u0:u1 + 1]) for _, u0, u1 in col) for col in items)
    assert busiest == MR.unit_deal(u, work, MR.MAX_ITEMS)[0] <= -(-u * sum(work) // COLS) + 1


@pytest.mark.parametrize("n,work,items", [(3, (2, 1), 2), (5, (2, 1), 2), (9, (1, 1), 3), (6, (3, 1), 1), (4, (2, 1, 1), 2)])
def test_unit_deal(n: int, work: tuple[int, ...], items: int) -> None:
    """``unit_deal``'s smallest busiest column is the smallest there is: over every way to cut the experts into runs, an
    exhaustive deal of the runs to the columns."""
    runs = MR.unit_runs(len(work))
    cuts = [c for k in range(1, len(work) + 1) for c in itertools.combinations(runs, k)
            if [v for a, b in c for v in range(a, b + 1)] == list(range(len(work)))]

    @functools.cache
    def best(loads: tuple[int, ...], cols: tuple[tuple[int, int], ...]) -> float:
        if not loads:
            return max(w for w, _ in cols)
        return min((best(loads[1:], tuple(sorted(cols[:c] + ((w + loads[0], k + 1),) + cols[c + 1:])))
                    for c, (w, k) in enumerate(cols) if k < items and (w, k) not in cols[:c]), default=np.inf)

    want = min(best(tuple(sorted((sum(work[a:b + 1]) for c in cs for a, b in c), reverse=True)), ((0, 0),) * COLS)
               for cs in itertools.combinations_with_replacement(cuts, n))
    top, cols = MR.unit_deal(n, work, items)
    assert top == want == max(sum(sum(work[a:b + 1]) for _, a, b in c) for c in cols)


@pytest.mark.parametrize("experts,top", [(256, 8), (128, 8), (160, 16)])
def test_step_items(experts: int, top: int) -> None:
    """``step_items``: the busiest column's items over the deals of every union that S slots can have, at most those of
    the step's chains, which are at most those of a design of S slots (or more)."""
    for S in range(1, 5):
        unions = range(top, min(experts, top * S) + 1)
        items = max(len(col) for u in unions for col in RR.deal(list(range(u)), COLS, items=experts))
        assert MR.step_items(experts, top, S) == items
        nc = MR.step_chains(experts, top, S)
        assert items <= MR.max_items(nc) and nc <= MR.chains(S, top) <= MR.chains(4, top)
    assert MR.chains(4, top) == (1 if top == 8 else 2)
    assert [MR.step_chains(experts, top, S) for S in range(1, 9)] == [1 if top * S <= 32 else 2 for S in range(1, 9)]


@pytest.mark.parametrize("experts", [160, 256])
def test_column_experts(experts: int) -> None:
    """The experts of the columns' router rows: each once, E / 8 a column; runs, or (E < 256: ``quads``) quads whose
    lines of 4 logits a drain puts in id order: line q of column c holds experts 32 q + 4 c .. + 3."""
    rows = MR.column_experts(experts)
    assert rows.shape == (COLS, experts // COLS) and sorted(rows.reshape(-1).tolist()) == list(range(experts))
    if MR.quads(experts):
        lines = rows.reshape(COLS, -1, 4)
        assert np.array_equal(lines.swapaxes(0, 1).reshape(-1), np.arange(experts))
    else:
        assert np.array_equal(rows.reshape(-1), np.arange(experts))


def test_centred_bias() -> None:
    """The biases less their smallest: exact, at least 0, the order of the keys kept where the sums' own grid ties them;
    those of a wide range within half an ulp."""
    rng = np.random.default_rng(3)
    bias = (168 + 112 * rng.random(160)).astype(np.float32)
    c = MR.centred_bias(bias)
    assert c.min() == 0 and np.array_equal(c.astype(np.float64) + np.float64(bias.min()), bias.astype(np.float64))
    e = int(np.argmin(np.where(c > 1, c, np.inf)))  # (the finest grid of an expert past 1)
    a, b = np.float32(0.5), np.nextafter(np.float32(0.5), np.float32(1)) + np.float32(2e-6)
    assert a + bias[e] == b + bias[e] and a + c[e] < b + c[e]
    wide = np.array([-3e-3, 0.7, 1e6], np.float32)
    c = MR.centred_bias(wide)
    assert np.all(np.abs(c - (wide.astype(np.float64) - np.float64(wide[0]))) <= np.spacing(c) / 2)


def _top_k_bias(logits: np.ndarray, k: int, bias: np.ndarray, dscale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``top_k_bias``'s numpy model: the k largest by composite keys (a key's ordered bits, then ~id)."""
    sg = 1 / (1 + np.exp(-np.asarray(logits, np.float64)))
    keys = sg.astype(np.float32) + np.asarray(bias, np.float32)
    u = (keys + np.float32(0)).view(np.uint32).astype(np.uint64)
    E = keys.shape[1]
    comp = (np.where(u >> 31, u ^ 0xFFFFFFFF, u | 0x80000000) << 32) | (0xFFFFFFFF - np.arange(E, dtype=np.uint64))
    part = np.argpartition(comp, E - k, axis=1)[:, E - k:]
    order = np.take_along_axis(part, np.argsort(np.take_along_axis(comp, part, 1), axis=1)[:, ::-1], 1)
    top = np.take_along_axis(sg, order, 1)
    return order, top / (top.sum(1, keepdims=True) + 1e-20) * np.asarray(dscale, np.float64)[order]


@pytest.mark.parametrize("n", [16, 5000])
def test_top_k_bias(n: int) -> None:
    """The units routing's top 8 by sigmoid(l) + bias (ties to the lower id), weights sigmoid / (sum + 1e-20) times the
    down's scale: the native routing (5000 tokens: its threads) against the numpy model, ties included."""
    rng = np.random.default_rng(1)
    lg = rng.standard_normal((n, 128)).astype(np.float32) * 3
    lg[:, 7] = lg[:, 3]  # (equal keys: the lower id first)
    bias = rng.standard_normal(128).astype(np.float32) * 0.1
    bias[7] = bias[3]
    dsc = rng.uniform(0.5, 2, 128)
    ids, w = MR.top_k_bias(lg, 8, bias, dsc)
    want, ww = _top_k_bias(lg, 8, bias, dsc)
    assert np.array_equal(ids, want)
    assert np.allclose(w, ww, rtol=1e-13, atol=0)
    sg = 1 / (1 + np.exp(-lg.astype(np.float64)))
    keys = sg.astype(np.float32) + bias
    for s in range(16):
        top = np.argsort(-keys[s].astype(np.float64), kind="stable")[:8]
        assert ids[s].tolist() == top.tolist()


@pytest.mark.parametrize("n", [16, 5000])
def test_top_k_bias_rows(n: int) -> None:
    """The routing of the router GEMM's rows (``top_k_bias``' layout: a column's 16 experts in rows of a pitch, from
    col0; Inkling's prefill) = the routing of the same logits as (n, E), bit for bit (5000 tokens: its threads); a NaN
    logit raises."""
    rng = np.random.default_rng(2)
    pitch, col0, per, E = 40, 8, 16, 128
    lg = rng.standard_normal((n, COLS, pitch)).astype(np.float32) * 2
    bias = rng.standard_normal(E).astype(np.float32) * 0.1
    dsc = rng.uniform(0.5, 2, E)
    want = MR.top_k_bias(lg[:, :, col0:col0 + per].reshape(n, E), 8, bias, dsc)
    rows = {"E": E, "per_col": per, "pitch": pitch, "col0": col0}
    got = MR.top_k_bias(lg.reshape(n, -1), 8, bias, dsc, **rows)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    lg[n - 1, COLS - 1, col0 + 5] = np.nan
    with pytest.raises(_native.Error, match="NaN"):
        MR.top_k_bias(lg.reshape(n, -1), 8, bias, dsc, **rows)


@pytest.mark.parametrize("n", [1, 5000])
def test_top_k_bias_offsets(n: int) -> None:
    """The routing of rows that give each expert's place (``offsets``: quads of experts, MiniCPM5's router rows) = that
    of the same logits as (n, E), bit for bit, and the numpy model's; ``clamp``: the weights sigmoid over their sum, at
    least 2^-14, times dscale. A negative offset or a table of another size raises."""
    rng = np.random.default_rng(4)
    E, K, pitch, col0 = 160, 16, 24, 8
    lg = (rng.standard_normal((n, E)) * 3).astype(np.float32)
    lg[:, 7] = lg[:, 3]  # (equal keys: the lower id first)
    bias = (rng.random(E) * 0.3).astype(np.float32)
    bias[7] = bias[3] = 0.6
    lg[n - 1] = -40  # (the chosen sigmoids' sum under 2^-14)
    rows_of = MR.column_experts(E)
    at = np.empty(E, np.int32)
    at[rows_of] = pitch * np.arange(COLS)[:, None] + np.arange(E // COLS)
    rows = np.full((n, col0 + COLS * pitch), np.nan, np.float32)
    rows[:, col0 + at] = lg
    dsc = np.full(E, 3.66)
    for clamp in (False, True):
        want = MR.top_k_bias(lg, K, bias, dsc, clamp=clamp)
        got = MR.top_k_bias(rows, K, bias, dsc, offsets=at, col0=col0, clamp=clamp)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    ids = _top_k_bias(lg, K, bias, dsc)[0]
    assert np.array_equal(want[0], ids)
    sg = 1 / (1 + np.exp(-lg.astype(np.float64)))
    top = np.take_along_axis(sg, ids, 1)
    s = top.sum(1, keepdims=True)
    assert s[n - 1] < 2.0 ** -14
    assert np.allclose(want[1], top / np.maximum(s, 2.0 ** -14) * 3.66, rtol=1e-13, atol=0)
    for bad in (at - 1, at[:-16]):
        with pytest.raises(_native.Error, match="moe_route_bias"):
            _native.moe_route_bias(rows.reshape(-1), n, rows.shape[1], E, 0, E, bias, dsc,
                                   np.empty((n, K), np.int32), np.empty((n, K)), bad)


def test_check_route() -> None:
    """No stream of the configuration takes the control route's arbiter (a packet that waits holds it), no register of the
    route is written."""
    MR.check_route({}, range(COLS))
    other = txn.tile_address(1, 0, MR.SW_SLOTS[20])
    MR.check_route({other: slot(3, MR.CTL_ARB + 1) | MR.CTL_MSEL << 4}, range(COLS))
    with pytest.raises(AssertionError, match="control route"):
        MR.check_route({other: slot(3, MR.CTL_ARB)}, range(COLS))
    with pytest.raises(AssertionError, match="writes"):
        MR.check_route({txn.tile_address(2, 0, MR.SW_MASTER_TILE_CTRL): 0}, range(COLS))


def test_bd_words_packet() -> None:
    """A step's patches of a BD (address, length) keep its packet header's bits."""
    words = np.zeros(8, np.uint32)
    words[2] = 1 << 30 | 6 << 19 | 0x12
    ModelOverlay.bd_words(words, np.array([0]), np.array([0x34_5678_9ABC], np.int64), np.array([64], np.int64))
    assert words[:3].tolist() == [16, 0x5678_9ABC, 1 << 30 | 6 << 19 | 0x34]


@pytest.mark.parametrize("at, address, nbytes", [(6, 0, 64), (-1, 0, 64), (0, 1 << 48, 64), (0, 0, 0), (0, 0, 66)])
def test_bd_words_limits(at: int, address: int, nbytes: int) -> None:
    """A BD past the transaction's words, an address past 48 bits and a length of no whole words are refused, by name."""
    with pytest.raises(HardwareLimitError, match=f"a BD at word {at} of 8: {nbytes} bytes"):
        ModelOverlay.bd_words(np.zeros(8, np.uint32), np.array([3, at]), np.array([0, address]), np.array([64, nbytes]))


def test_packet_words_header() -> None:
    """On a packet-switched A stream the items' BDs enable its header (word 2), nothing else differs."""
    items = [(7, 0, 1), (200, 1, 1)]
    a, b = (RR.packet_words(items, base=0x8000_0001_2340_0000, stride=0x10_0000, a_packet=p) for p in (None, 6))
    d = np.flatnonzero(a != b)
    assert len(d) == len(items) and all(b[i] ^ a[i] == 1 << 30 | 6 << 19 for i in d)


def test_packet_words() -> None:
    """A column's packets: whole writes of its items' BDs (chained, the halves' run as the address and length), the
    unused BDs zero, the push of the first, the lock; only BDs < 16, AxQoS 0; each BD's words equal ``Txn.shim_bd``'s
    for the same fields (the one owner of the BD word layout)."""
    for a_packet in (None, 6):
        _check_packet_words(a_packet)


def _check_packet_words(a_packet: int | None) -> None:
    base, stride = 0x8001_2340_0000, 0x10_0000
    items = [(7, 0, 1), (200, 1, 1)]
    w = RR.packet_words(items, base=base, stride=stride, a_packet=a_packet).tolist()
    assert len(w) == MR.PACKET_WORDS
    bds = {}
    i = 0
    while i < len(w):  # (stream header, control header: (n - 1) << 20 | address, n data words)
        assert w[i] & 0x1F == MR.CID
        n, addr = ((w[i + 1] >> 20) & 3) + 1, w[i + 1] & 0xFFFFF
        data = w[i + 2:i + 2 + n]
        if txn.SHIM_BD0 <= addr < txn.SHIM_BD0 + txn.BD_BYTES * txn.SHIM_BDS:
            bd, k = divmod(addr - txn.SHIM_BD0, txn.BD_BYTES)
            bds.setdefault(bd, [0] * 8)[k // 4:k // 4 + n] = data
        else:
            assert (addr, data) in ((txn.QUEUE[txn.MM2S][0], [MR.EXPERT_BDS[0]]),
                                    (txn.SHIM_LOCK0 + 16 * MR.LOCK_DONE, [1]))
        i += 2 + n
    assert sorted(bds) == sorted(MR.EXPERT_BDS)
    for i, bd in enumerate(MR.EXPERT_BDS):
        b = bds[bd]
        if i >= len(items):
            assert not any(b)
            continue
        e, h0, h1 = items[i]
        a = base + (2 * e + h0) * stride
        nxt = MR.EXPERT_BDS[i + 1] if i + 1 < len(items) else None
        t = txn.Txn()  # (the same BD through the host's encoder: word for word)
        t.shim_bd(0, bd, address=a, nbytes=(h1 - h0 + 1) * stride, next_bd=nxt, packet=a_packet)
        assert b == txn.decode(t.words())[0][1]["data"]
        assert b[5] & txn.BD_QOS_MASK == 0
