"""The MoE prefill's host step (``artlite.moe``: ``plan``, ``ctl``; C++ in ``_native``, no NPU): the routing
against the oracle, the plan's chunks, a control stream followed block by block as the shim runs it."""

import itertools

import numpy as np
import pytest

from artlite import txn
from artlite.decode.route import centred_bias, column_experts
from artlite.moe import ctl
from artlite.moe import plan as MP
from artlite.moe.expert_gemm import CHUNK, N_GROUPS
from artlite.moe.gather import BLOCK_BDS as GATHER_BDS
from artlite.moe.gather import CHAIN, ROW_BDS, CombineOperator, GatherNormOperator
from artlite.operators.design import COLS

from ..np_ops import sigmoid
from . import ref


def test_route() -> None:
    """The top 8 (ties to the lower id) and weights against ``moe.ref.moe_route``, ties included, from rows in the
    router GEMM's layout (per column 32 experts at its pitch of 64) and from plain (T, E) rows; 1024 tokens (threads)."""
    rng = np.random.default_rng(0)
    lg = rng.standard_normal((1024, 256)).astype(np.float32) * 2
    lg[0, [3, 9, 200]] = lg[0].max() + 1  # (a three-way tie at the top)
    lg[1, :] = 0.5  # (all tied: the lowest ids)
    lg[2, :8], lg[2, 8:] = -0.0, -1  # (-0 and +0 tie)
    lg[2, 5] = 0.0
    rids, rw = ref.moe_route(lg, 8)
    rows = np.full((1024, COLS, 64), np.nan, np.float32)
    rows[:, :, :32] = lg.reshape(1024, COLS, 32)
    for ids, w in (MP.route(lg, 8), MP.route(rows.reshape(1024, -1), 8, E=256, per_col=32, pitch=64)):
        assert np.array_equal(ids, rids)
        assert np.abs(w - rw).max() < 2e-7
    assert rids[0, :3].tolist() == [3, 9, 200] and rids[1].tolist() == rids[2].tolist() == list(range(8))


@pytest.mark.parametrize("T", [1, 4096])
def test_route_bias(T: int) -> None:
    """The biased routing (minicpm5_moe: the top 16 of 160 by sigmoid(l) + bias, weights sigmoid(l) over their sum, at
    least 2^-14, times the scale) against ``moe.ref.moe_route``, ties included, from rows in the router GEMM's layout
    (``router_offsets``: a column's 20 experts, quads of ids, at a pitch of 24) and from plain (T, E) rows; 4096 tokens
    (threads)."""
    E, K, scale, pitch = 160, 16, 3.66, 24
    rng = np.random.default_rng(T)
    lg = (rng.standard_normal((T, E)) * 1.5 - 2).astype(np.float32)
    bias = centred_bias((200 + 0.3 * rng.random(E)).astype(np.float32))
    bias[[5, 7, 90, 100, 101, 102]] = 0
    lg[0] = -8
    lg[0, 20:34] = np.linspace(8, 9, 14, dtype=np.float32)  # (14 experts above three tied for the last two places)
    lg[0, [100, 101, 102]] = 3
    if T > 1:
        lg[1] = -8
        lg[1, [90, 7, 5]] = 9  # (a three-way tie at the top)
        lg[2] = -40  # (the chosen sigmoids' sum under 2^-14, the keys the biases alone: ties among equal ones)
    rids, rw = ref.moe_route(lg, K, "sigmoid", bias=bias, scale=scale)

    at = MP.router_offsets(E, pitch)
    rows = np.full((T, COLS * pitch), np.nan, np.float32)
    rows[:, at] = lg
    for c in range(COLS):
        assert np.array_equal(rows[:, c * pitch:c * pitch + E // COLS], lg[:, column_experts(E)[c]])
    keys = -np.sort(-(sigmoid(lg) + bias), axis=1)[:, :K + 1]
    gap = -np.diff(keys, axis=1)
    # (keys this close: the reference's fp32 sigmoid may order them either way)
    clear = ~((gap > 0) & (gap < 1e-6)).any(1)
    assert clear.mean() > 0.99 and clear[:3].all()
    kw = {"gating": "sigmoid", "bias": bias, "scale": scale}
    for ids, w in (MP.route(lg, K, **kw), MP.route(rows, K, E=E, pitch=pitch, offsets=at, **kw)):
        assert ids.dtype == np.int32 and w.dtype == np.float32
        assert np.array_equal(ids[clear], rids[clear])
        assert np.allclose(w[clear], rw[clear], rtol=1e-6, atol=0)
    assert rids[0, 14:].tolist() == [100, 101]
    if T > 1:
        assert rids[1, :3].tolist() == [5, 7, 90] and rw[2].sum() < 1e-3 * scale


@pytest.mark.parametrize(("K", "E", "T"), [(8, 256, 24), (8, 256, 2048), (16, 160, 1), (16, 160, 24), (16, 160, 4096)])
def test_plan(K: int, E: int, T: int) -> None:
    """A routing's chunks: every (token, slot) pair once, at its ``pos`` row of its expert's chunk; an expert's pairs in
    token order, ceil(r / CHUNK) chunks; chunks dealt in turn (columns within one chunk of each other); padding rows the
    chunk's first token. A column's chunks and gathered row groups within their fields of ``expert_gemm.N_PARAM``."""
    rng = np.random.default_rng(T)
    ids, _ = MP.route(rng.standard_normal((T, E)).astype(np.float32) + np.linspace(0, 3, E, dtype=np.float32), K)
    cap = -(-(E + -(-T * K // CHUNK)) // COLS)
    plan = MP.Plan.of(ids, cap=cap, E=E)
    counts = plan.counts
    assert cap < 1 << N_GROUPS and max(int((-(-z // CHAIN)).sum()) for z in plan.sizes) < 1 << 12
    assert max(counts) - min(counts) <= 1 and sum(counts) == sum(-(-r // CHUNK) for r in np.bincount(ids.ravel()))
    g, j = np.divmod(plan.pos, CHUNK)
    c, k = np.divmod(g, cap)
    assert len(set(plan.pos.ravel().tolist())) == ids.size
    for t in range(T):
        for i in range(K):
            assert plan.experts[c[t, i]][k[t, i]] == ids[t, i] and plan.rows[c[t, i]][k[t, i], j[t, i]] == t
    for col in range(COLS):  # (padding rows: the chunk's first token; valid rows in token order)
        for kk in range(counts[col]):
            r = plan.rows[col][kk]
            n = int(((c == col) & (k == kk)).sum())
            assert (r[n:] == r[0]).all() and (np.diff(r[:n]) > 0).all()


@pytest.mark.parametrize("T", [1, 9])
def test_plan_idle_columns(T: int) -> None:
    """Tokens that choose the same 6 experts (Flint's top 6: fewer chunks than columns): the other columns take a row of
    the first chunk, so that every column's streams have a chunk; the tokens' rows are the experts' own."""
    ids = np.tile(np.array([5, 9, 200, 3, 77, 14], np.int32), (T, 1))
    plan = MP.Plan.of(ids, cap=4, E=256)
    assert plan.counts == [1] * COLS and [int(z[0]) for z in plan.sizes] == [T] * 6 + [1] * 2
    assert [int(e[0]) for e in plan.experts] == [3, 5, 9, 14, 77, 200, 3, 3]
    assert all((r == 0).all() for r in plan.rows[6:])
    g, j = np.divmod(plan.pos, CHUNK)
    assert g[0].tolist() == [4 * c for c in (1, 2, 5, 0, 4, 3)]
    assert (g == g[0]).all() and (j == np.arange(T)[:, None]).all()
    op = GatherNormOperator(E=2048, eps=1e-6, cap=4)
    words = op.streams([4096 * r.astype(np.int64) for r in plan.rows], plan.sizes, cb=[1 << 32] * COLS,
                       xp=[1 << 33] * COLS, out=[np.zeros(op.cb_words, np.uint32) for _ in range(COLS)])
    assert all(w.size for w in words)


def _walk(words: np.ndarray, base: int, bds: tuple[int, int]) -> list[tuple[int, int, dict]]:
    """Follow a stream as the shim's TileControl runs it: block 0 (from word 0, its first stream header the fill's),
    then the block each block's push of a block BD queues. Per block (its start, words, register writes)."""
    blocks, regs = [], {}
    start, length, first = 0, None, True
    while start is not None:
        i, writes, nxt = start, {}, None
        end = start + length if length is not None else None
        while (end is None and i < words.size) or (end is not None and i < end):
            if first:
                first = False
            else:
                assert words[i] & 0x1F == ctl.CID
                i += 1
            n, addr = ((int(words[i]) >> 20) & 3) + 1, int(words[i]) & 0xFFFFF
            data = [int(x) for x in words[i + 1:i + 1 + n]]
            for q, x in enumerate(data):
                writes[addr + 4 * q] = x
                regs[addr + 4 * q] = x
            if addr == txn.QUEUE[txn.MM2S][1] and data[0] & 0xF in bds:  # (a block's push: the next block)
                reg = txn.SHIM_BD0 + txn.BD_BYTES * (data[0] & 0xF)
                a = regs[reg + 4] | (regs[reg + 8] & 0xFFFF) << 32
                nxt = ((a - base) // 4, regs[reg])
            i += 1 + n
            if end is None and nxt is not None:  # (block 0 ends with its push)
                end = i
        blocks.append((start, i - start, writes))
        start, length = nxt if nxt is not None else (None, None)
    return blocks


def test_assemble() -> None:
    """A stream of two templates (block 1 one, then the other) with address slots and lock bits: block 0 fills a whole
    object (b0_words) and queues block 1; every block's tail writes the next block's BD (alternating ``bds``, its
    length and address the next block's, its lock bits) and pushes it; the slots' words hold bases + offsets; the
    blocks cover the stream."""
    base, bds = 0x8012_3450_0000, (5, 14)

    def bd(i: int) -> int:
        return txn.SHIM_BD0 + txn.BD_BYTES * i

    t0 = ctl.template(ctl.ctl(bd(9), [64, 0, 0x4000_0000, 0]), [(3, 4, 0, 16)])  # (packets writing data BDs' words)
    t1 = ctl.template(ctl.ctl(bd(10), [32, 0, 0, 0]) + ctl.ctl(bd(11), [8, 0, 0x4018_0000, 0]),
                      [(3, 4, 1, -8), (9, 10, 0, 0)])
    blocks = np.array([0, 1, 1, 0, 1], np.int32)
    bases = np.array([[0xAB_0000_1000 * (i + 1), 0x12_3456_7000 + i] for i in range(blocks.size)], np.uint64)
    acq = (np.array([2, 3, 2, 3, 2]), np.array([0, 4, 4, 0, 4]))
    out = np.zeros(4096, np.uint32)
    n = ctl.assemble(out, [t0, t1], blocks, bases, base=base, b0_words=40, bds=bds, acquire=acq)
    walked = _walk(out[:n], base, bds)
    assert walked[0][:2] == (0, 40) and len(walked) == blocks.size + 1
    assert sum(w for _, w, _ in walked) == n and all(a + w == b for (a, w, _), (b, _, _) in itertools.pairwise(walked))
    for i, (start, _, writes) in enumerate(walked[1:]):
        body, slots = (t0, t1)[blocks[i]]
        got = out[start:start + body.size]
        for lo, hi, b, off in slots:
            a = int(bases[i, b]) + int(off)
            assert got[lo] == a & 0xFFFFFFFF and got[hi] == body[hi] | a >> 32
        if i + 1 < blocks.size:  # (the tail: the next block's BD, its lock)
            bd = bds[i % 2]
            w7 = writes[txn.SHIM_BD0 + txn.BD_BYTES * bd + 28]
            lk, v = int(acq[0][i + 1]), int(acq[1][i + 1])
            assert w7 & 0x1FFF == (1 << 12 | ((-v) & 0x7F) << 5 | lk if v else 0)


@pytest.mark.parametrize("K", [8, 16])
def test_combine_stream(K: int) -> None:
    """The combine's stream as the hardware runs it: the rows of Y that its blocks' chains push arrive token by token,
    slot 0 .. K - 1 (the core weighs a token's i-th row with its i-th weight), each a whole row, within ``cb_words``."""
    cb = CombineOperator(E=2048, T=256, ds_pitch=256, y_layout=(8, 2, 4, 32, 128), K=K)
    slots = np.random.default_rng(K).permutation(1 << 16)[:32 * K].astype(np.int64)
    rows = 0x8000_0000_0000 + 256 * slots.reshape(32, K)
    base = 0x8001_2345_6000
    regs: dict[int, int] = {}
    got = []
    for _, _, writes in _walk(cb.stream(rows, cb=base), base, GATHER_BDS):
        regs |= writes
        if txn.SHIM_BD0 + txn.BD_BYTES * ROW_BDS[0] + 4 not in writes:
            continue  # (block 0: no rows)
        for i, bd in enumerate(ROW_BDS):
            w = [regs[txn.SHIM_BD0 + txn.BD_BYTES * bd + 4 * q] for q in range(8)]
            assert w[0] == cb.row_n // 2 and bool(w[7] & txn.BD_USE_NEXT) == (i + 1 < CHAIN)
            assert i + 1 == CHAIN or w[7] >> 27 & 15 == ROW_BDS[i + 1]
            got.append(w[1] | (w[2] & 0xFFFF) << 32)
    assert got == rows.ravel().tolist()
