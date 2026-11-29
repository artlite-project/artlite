"""The MoE routing's host side (``artlite.moe.route``, no NPU): the top k against the oracle, the deal of a
union over the columns, the control packets of a column's items."""

import numpy as np
import pytest

from artlite import _native, txn
from artlite.decode.model import ModelOverlay
from artlite.moe import route as MR
from artlite.operators.design import COLS
from artlite.operators.fused.ctrlpkt import slot

from . import ref


def test_top_k() -> None:
    """The cores' top 8 (ties to the lower id) and weights against ``moe.ref.moe_route``, ties included."""
    rng = np.random.default_rng(0)
    lg = rng.standard_normal((64, 256)).astype(np.float32) * 2
    lg[0, [3, 9, 200]] = lg[0].max() + 1  # (a three-way tie at the top)
    lg[1, :] = 0.5  # (all tied: the lowest ids)
    ids, w = MR.top_k(lg, 8)
    rids, rw = ref.moe_route(lg, 8)
    assert np.array_equal(ids, rids)
    assert np.abs(w - rw).max() < 2e-6
    assert ids[0, :3].tolist() == [3, 9, 200] and ids[1].tolist() == list(range(8))


@pytest.mark.parametrize("u", [8, 13, 17, 21, 31, 32])
def test_deal(u: int) -> None:
    """A union of u experts over the columns: every half once, whole experts first, at most MAX_ITEMS items and
    ceil(2 u / 8) halves per column (the busiest column of an ideal deal of halves)."""
    union = sorted(np.random.default_rng(u).choice(256, u, replace=False).tolist())
    items = MR.deal(union, COLS)
    halves = [(e, h) for col in items for e, h0, h1 in col for h in range(h0, h1 + 1)]
    assert sorted(halves) == sorted((e, h) for e in union for h in (0, 1))
    assert max(len(col) for col in items) <= MR.MAX_ITEMS
    assert max(sum(h1 - h0 + 1 for _, h0, h1 in col) for col in items) == -(-2 * u // COLS)
    for col in items:  # (whole experts, then halves)
        whole = [h1 - h0 == 1 for _, h0, h1 in col]
        assert whole == sorted(whole, reverse=True)


@pytest.mark.parametrize("u", list(range(1, 33)))
def test_deal_units(u: int) -> None:
    """``route.render(units=)``'s deal (Inkling's units of 512, 512, 128 channels: work 4, 4, 1) of a union of u
    experts: every unit once, whole experts first, at most MAX_ITEMS items a column, a column's work within its largest
    unit's of the even share."""
    work = [4, 4, 1]
    union = sorted(np.random.default_rng(u).choice(128, u, replace=False).tolist())
    items = MR.deal_units(union, COLS, work)
    units = [(e, x) for col in items for e, u0, u1 in col for x in range(u0, u1 + 1)]
    assert sorted(units) == sorted((e, x) for e in union for x in range(3))
    assert max(len(col) for col in items) <= MR.MAX_ITEMS
    loads = [sum(work[x] for _, u0, u1 in col for x in range(u0, u1 + 1)) for col in items]
    assert max(loads) - u * sum(work) / COLS <= max(work), loads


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
def test_top_k_bias_pair(n: int) -> None:
    """Fused strided ``moe_route_bias_pair`` matches ``top_k_bias(lg1 + lg2)`` bit-for-bit and rejects NaN logits."""
    rng = np.random.default_rng(2)
    pitch, col_off, per_col, E, k = 40, 8, 16, 128, 8
    row = COLS * pitch
    lg1 = rng.standard_normal((n, COLS, pitch), dtype=np.float32) * 2
    lg2 = rng.standard_normal((n, COLS, pitch), dtype=np.float32) * 2
    lg1[:, 0, col_off + 7] = lg1[:, 0, col_off + 3]
    lg2[:, 0, col_off + 7] = lg2[:, 0, col_off + 3]
    bias = rng.standard_normal(E, dtype=np.float32) * 0.1
    bias[7] = bias[3]
    dsc = rng.uniform(0.5, 2.0, E)
    summed = (lg1[:, :, col_off:col_off + per_col] + lg2[:, :, col_off:col_off + per_col]).reshape(n, E)
    ref_ids, ref_w = MR.top_k_bias(summed, k, bias, dsc)
    ids = np.empty((n, k), np.int32)
    w = np.empty((n, k), np.float64)
    _native.moe_route_bias_pair(lg1.reshape(-1), lg2.reshape(-1), n, row, col_off, per_col, pitch, E, bias, dsc, ids, w)
    assert np.array_equal(ids, ref_ids) and np.array_equal(w, ref_w)
    lg1[n - 1, 3, col_off + 5] = np.nan
    with pytest.raises(_native.Error, match="NaN"):
        _native.moe_route_bias_pair(lg1.reshape(-1), lg2.reshape(-1), n, row, col_off, per_col, pitch, E, bias, dsc,
                                    ids, w)


def test_check_route() -> None:
    """The configuration may leave the control route's arbiter and msel unused only: a stream on them would feed
    TileControl (one on the arbiter with another msel does not), a written route register would be overwritten."""
    MR.check_route({}, range(COLS))
    other = txn.tile_address(1, 0, MR.SW_SLOTS[20])
    MR.check_route({other: slot(3, MR.CTL_ARB + 1) | MR.CTL_MSEL << 4}, range(COLS))
    MR.check_route({other: slot(3, MR.CTL_ARB)}, range(COLS))
    with pytest.raises(AssertionError, match="control route"):
        MR.check_route({other: slot(3, MR.CTL_ARB) | MR.CTL_MSEL << 4}, range(COLS))
    with pytest.raises(AssertionError, match="writes"):
        MR.check_route({txn.tile_address(2, 0, MR.SW_MASTER_TILE_CTRL): 0}, range(COLS))


def test_bd_words_packet() -> None:
    """A step's patches of a BD (address, length) keep its packet header's bits."""
    words = np.zeros(8, np.uint32)
    words[2] = 1 << 30 | 6 << 19 | 0x12
    ModelOverlay._bd_words(words, np.array([0]), np.array([0x34_5678_9ABC], np.int64), np.array([64], np.int64))
    assert words[:3].tolist() == [16, 0x5678_9ABC, 1 << 30 | 6 << 19 | 0x34]


def test_packet_words_header() -> None:
    """On a packet-switched A stream the items' BDs enable its header (word 2), nothing else differs."""
    items = [(7, 0, 1), (200, 1, 1)]
    a, b = (MR.packet_words(items, base=0x8000_0001_2340_0000, stride=0x10_0000, a_packet=p) for p in (None, 6))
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
    w = MR.packet_words(items, base=base, stride=stride, a_packet=a_packet).tolist()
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
