"""The control streams of the MoE prefill's work-list operators (``artlite.moe.ctl``, the operators' ``streams``: C++ in
``_native``; no NPU), followed block by block as a shim's TileControl runs them."""

import itertools
from dataclasses import dataclass, field

import numpy as np
import pytest

from artlite import _native, txn
from artlite.moe import ctl
from artlite.moe import expert_gemm as EG
from artlite.moe import gather as MGA
from artlite.moe.expert_gemm import ExpertGemmOperator, M
from artlite.moe.gather import CHAIN, ROW_BDS, CombineOperator, GatherNormOperator
from artlite.moe.plan import CHUNK, Plan
from artlite.operators.design import COLS

from .plans import random_plan

MM2S1 = (txn.MM2S, 1)


@dataclass
class Block:
    """What a block of a stream does: from word ``start`` on ``size`` words, once its BD has acquired ``acquire`` (lock,
    value); the other BDs it writes (their words after it) and the tasks it queues (channel, BD, repeat, token)."""

    start: int
    size: int
    acquire: tuple[int, int] | None
    bds: dict[int, list[int]] = field(default_factory=dict)
    tasks: list[tuple[tuple[int, int], int, int, bool]] = field(default_factory=list)


def _acquire(w7: int) -> tuple[int, int] | None:
    return (w7 & 15, -(w7 >> 5 & 0x7F) & 0x7F) if w7 >> 12 & 1 else None


def _release(w7: int) -> tuple[int, int]:
    return w7 >> 13 & 15, w7 >> 18 & 0x7F


def _address(bd: list[int]) -> int:
    return bd[1] | (bd[2] & 0xFFFF) << 32


def _packet(bd: list[int]) -> int | None:
    return bd[2] >> 19 & 31 if bd[2] & txn.BD_PACKET else None


def _walk(words: np.ndarray, at: int, bds: tuple[int, int]) -> list[Block]:
    """Follow a stream: block 0 (from word 0, its first stream header the fill's), then the block each block's push of a
    block BD queues."""
    queues = {txn.QUEUE[d][c]: (d, c) for d in (txn.S2MM, txn.MM2S) for c in (0, 1)}
    regs = [[0] * 8 for _ in range(txn.SHIM_BDS)]
    out = []
    start, size, acquire, first = 0, None, None, True
    while start is not None:
        i, nxt, b = start, None, Block(start, 0, acquire)
        while i < (words.size if size is None else start + size):
            if first:
                first = False
            else:
                assert words[i] & 0x1F == ctl.CID and int(words[i]).bit_count() % 2
                i += 1
            n, addr = ((int(words[i]) >> 20) & 3) + 1, int(words[i]) & 0xFFFFF
            data = [int(x) for x in words[i + 1:i + 1 + n]]
            if addr in queues:
                (x,) = data
                if queues[addr] == MM2S1 and x & 15 in bds:
                    w = regs[x & 15]
                    nxt = (_address(w) - at) // 4, w[0], _acquire(w[7])
                else:
                    b.tasks.append((queues[addr], x & 15, (x >> 16 & 0xFF) + 1, bool(x >> 31)))
            else:
                bd, q = divmod(addr - txn.SHIM_BD0, txn.BD_BYTES)
                assert 0 <= bd < txn.SHIM_BDS and q % 4 == 0 and q // 4 + n <= 8
                regs[bd][q // 4:q // 4 + n] = data
                if bd not in bds:
                    b.bds[bd] = list(regs[bd])
            i += 1 + n
            if size is None and nxt is not None:  # (block 0 ends with its push)
                size = i - start
        b.size = i - start
        out.append(b)
        start, size, acquire = nxt if nxt is not None else (None, None, None)
    return out


def _chain(b: Block, bd: int) -> list[list[int]]:
    """A task's BDs."""
    out = [b.bds[bd]]
    while out[-1][7] & txn.BD_USE_NEXT:
        out.append(b.bds[out[-1][7] >> 27 & 15])
    return out


def _wait(b: Block, words: np.ndarray, at: int, times: int) -> None:
    """Block 0's wait: a task that streams its own padding ``times`` times (0: no task), packets that write the task's BD
    as it is."""
    assert len(b.tasks) == (times > 0)
    if times:
        ((channel, bd, repeat, token),) = b.tasks
        w = b.bds[bd]
        i, n = divmod(_address(w) - at, 4)
        assert (channel, repeat, token, n) == (MM2S1, times, False, 0) and _packet(w) is None and _acquire(w[7]) is None
        end = i + w[0]
        assert 0 < i < end <= b.size
        while i < end:
            assert words[i] & 0x1F == ctl.CID and int(words[i]).bit_count() % 2
            q, r = divmod((int(words[i + 1]) & 0xFFFFF) - txn.SHIM_BD0 - txn.BD_BYTES * bd, 4)
            size = (int(words[i + 1]) >> 20 & 3) + 1
            assert r == 0 and 0 <= q and words[i + 2:i + 2 + size].tolist() == w[q:q + size]
            i += 2 + size
        assert i == end


def _columns(op: object, at: int, bds: tuple[int, int], *work: object, waits: int = 0, **kw: object) -> list[list[Block]]:
    """An operator's streams walked, column by column, each pair's ``waits`` later than the one's before; their words
    within the ranges it says it wrote."""
    out = np.full((COLS, op.cb_words), 0xDEADBEEF, np.uint32)
    ranges = op.streams(*work, out=out, at=at, **kw)
    untouched = np.ones(out.nbytes, bool)
    for offset, n in ranges:
        assert untouched[offset:offset + n].all()
        untouched[offset:offset + n] = False
    assert (out.view(np.uint8).reshape(-1)[untouched].reshape(-1, 4) == np.array([0xDEADBEEF], "<u4").view(np.uint8)).all()
    res = []
    for c in range(COLS):
        blocks = _walk(out[c], at + 4 * c * op.cb_words, bds)
        assert blocks[0].size == op.b0_words and blocks[0].start == 0
        _wait(blocks[0], out[c], at + 4 * c * op.cb_words, waits * (c // 2))
        assert all(a.start + a.size == b.start for a, b in itertools.pairwise(blocks))
        assert (4 * c * op.cb_words, 4 * (blocks[-1].start + blocks[-1].size)) in ranges
        res.append(blocks[1:])
    return res


def test_stream() -> None:
    """A stream of two bodies (the first block one, then the other) with address slots and acquires: block 0 fills a
    whole object (b0_words) and queues block 1; every block's tail writes the next block's BD (in the two ``bds`` in turn:
    its length and address the next block's, its lock bits) and pushes it; the slots' words hold bases + offsets; an
    empty body; the blocks cover the stream; one that has no room raises."""
    at, bds = 0x8012_3450_0000, (5, 14)

    def bd(i: int) -> int:
        return txn.SHIM_BD0 + txn.BD_BYTES * i

    t0 = ctl.template(ctl.ctl(bd(9), [64, 0, 0x4000_0000, 0]), [(3, 4, 0, 16)])  # (packets writing data BDs' words)
    t1 = ctl.template(ctl.ctl(bd(10), [32, 0, 0, 0]) + ctl.ctl(bd(11), [0, 0, 0x4018_0000, 0]),
                      [(3, 4, 1, -8), (9, 10, 0, 0), (8, -1, 1, 0)])
    bodies = np.array([0, 1, 2, 1, 0, 1], np.int32)
    bases = np.array([[0xAB_0000_1000 * (i + 1), 0x12_3456_7000 + i] for i in range(bodies.size)], np.uint64)
    locks = [(2, 0), (3, 1), (2, 5), (3, 0), (2, 63), (2, 0)]
    blocks = ctl.blocks([t0, t1, ctl.template([], [])], b0_words=40, bds=bds)
    out = np.zeros(4096, np.uint32)
    acquire = ctl.acquire(*np.array(locks).T)
    n = _native.ctl_stream(blocks, out, at, bodies, bases, acquire)
    walked = _walk(out[:n], at, bds)
    assert walked[0].start == 0 and walked[0].size == 40 and len(walked) == bodies.size + 1
    assert sum(b.size for b in walked) == n and all(a.start + a.size == b.start for a, b in itertools.pairwise(walked))
    for i, b in enumerate(walked[1:]):
        lk, v = locks[i]
        assert b.acquire == ((lk, v) if v else None)
        assert b.size == (len(t0[0]), len(t1[0]), 0)[bodies[i]] + (ctl.NEXT_WORDS if i + 1 < bodies.size else 0)
        want = {}
        x, y = (int(q) for q in bases[i])
        if bodies[i] == 0:
            want = {9: (64, (x + 16) & 0xFFFFFFFF, 0x4000_0000 | (x + 16) >> 32)}
        elif bodies[i] == 1:
            want = {10: (32, (y - 8) & 0xFFFFFFFF, (y - 8) >> 32), 11: (y & 0xFFFFFFFF, x & 0xFFFFFFFF, 0x4018_0000 | x >> 32)}
        assert {k: tuple(w[:3]) for k, w in b.bds.items()} == want
    assert not out[n:].any()
    assert _native.ctl_stream(blocks, out[:n], at, bodies, bases, acquire) == n
    with pytest.raises(_native.Error, match="room for"):
        _native.ctl_stream(blocks, out[:n - 1], at, bodies, bases, acquire)
    with pytest.raises(_native.Error, match="block 3"):
        _native.ctl_stream(blocks, out, at, bodies + 1, bases, acquire)


@pytest.mark.parametrize("scales", [False, True])
def test_gather_streams(scales: bool) -> None:
    """The gathered norm: each block's chain reads a token group of its chunk's valid rows (the padding rows' tokens the
    chunk's first), a chunk's first block pushes the drain of its groups' panels into its slot, with a token for the
    column's last, once the drain before in its set is done."""
    rng = np.random.default_rng(1)
    cap = 5
    plan = random_plan(rng, cap=cap, E=160)
    plan.rows[:] = rng.integers(0, 4096, plan.rows.shape)
    op = GatherNormOperator(E=2048, eps=1e-6, cap=cap, scales=scales)
    x, xp, at = 0x7F01_2345_6000, 0x7F80_0000_0000, 0x7E00_0000_4000
    assert op.groups(plan).tolist() == [sum(-(-int(s) // CHAIN) for s in plan.sizes[c]) for c in range(COLS)]
    for c, blocks in enumerate(_columns(op, at, MGA.BLOCK_BDS, plan, x=x, pitch=4096, xp=xp)):
        it = iter(blocks)
        for k in range(plan.counts[c]):
            groups = -(-int(plan.sizes[c, k]) // CHAIN)
            for g in range(groups):
                b = next(it)
                tasks = {t[0]: t[1:] for t in b.tasks}
                (bd, repeat, token) = tasks.pop(MM2S1)
                chain = _chain(b, bd)
                assert (repeat, token) == (1, False) and len(chain) == CHAIN and set(b.bds) >= set(ROW_BDS)
                want = x + 4096 * plan.rows[c, k, CHAIN * g:CHAIN * (g + 1)].astype(np.int64)
                assert [_address(w) for w in chain] == want.tolist()
                assert all(w[0] == op.row_words and _packet(w) == ctl.XID for w in chain)
                assert bool(tasks) == (g == 0) and (b.acquire is not None) == (g == 0)
                if g == 0:
                    bd, repeat, token = tasks.pop((txn.S2MM, 0))
                    assert b.acquire == (MGA.LOCKS[k % 2], 1) == _release(b.bds[bd][7]) and not tasks
                    assert bd == MGA.DRAIN_BDS[k % 2] and repeat == 1 and token == (k + 1 == plan.counts[c])
                    assert _address(b.bds[bd]) == xp + 2 * op.slot * (c * cap + k)
                    assert b.bds[bd][0] == groups * op.group // 2
        assert next(it, None) is None


@pytest.mark.parametrize(("K", "two"), [(8, False), (16, False), (6, False), (8, True)])
def test_combine_streams(K: int, two: bool) -> None:
    """The combine: the rows of Y that its blocks' chains push arrive token by token, slot 0 .. K - 1 (the core weighs a
    token's i-th row with its i-th weight), each in its layout's runs; ``two`` (Inkling's): per token its rows of Y, then
    of Y2; the tokens past the chunk's: the first token's first row."""
    layouts = [(18, 1, 4, 32, 128), (6, 4, 3, 32, 96)] if two else [(8, 2, 4, 32, 128)]  # (passes, vp, tiles, run, row)
    op = CombineOperator(E=2304 if two else 2048, T=256, ds_pitch=288 if two else 256, y_layout=layouts[0], K=K,
                         **({"y2": layouts[1]} if two else {}))
    n = 250
    pos = np.random.default_rng(K).permutation(40 * CHUNK)[:n * K].astype(np.int32).reshape(n, K)
    ys = (0x7F00_0000_0000, 0x7F20_0000_0000)[:len(layouts)]
    every = np.concatenate([pos, np.full((op.T - n, K), pos[0, 0])])
    for c, blocks in enumerate(_columns(op, 0x7E01_2345_6000, MGA.BLOCK_BDS, pos, y=ys)):
        got = []
        for b in blocks:
            ((channel, bd, repeat, token),) = b.tasks
            assert (channel, repeat, token) == (MM2S1, 1, False) and b.acquire is None
            chain = _chain(b, bd) if ROW_BDS[0] in b.bds else []
            assert len(chain) == CHAIN and all(_packet(w) == ctl.XID for w in chain)
            got += chain
        want = []  # (address, words, a run's words, the runs, the words between their starts)
        for t in range(c * op.T // COLS, (c + 1) * op.T // COLS):
            for y, (passes, vp, tiles, run, row) in zip(ys, layouts):
                for q in every[t]:
                    g, j = divmod(int(q), CHUNK)
                    b, r = divmod(j, EG.Y_BLOCK)
                    want.append((y + 2 * (g * passes * vp * CHUNK * row + b * passes * vp * EG.Y_BLOCK * row + r * row),
                                 passes * vp * tiles * run // 2, tiles * run // 2, passes * vp, EG.Y_BLOCK * row // 2))
        assert [(_address(w), w[0], w[3] >> 20, w[4] >> 20 & 0x3FF, (w[4] & 0xFFFFF) + 1) for w in got] == want


def test_y_rows() -> None:
    """A down's mini-block ``drain_taps`` and ``y_rows`` invert each other and match ``CombineOperator.row_tap``."""
    op = ExpertGemmOperator(cap=1, **GEMMS["down"])
    passes, vp, tiles, run, row = op.y_layout
    pv, yb = passes * vp, EG.Y_BLOCK
    y = np.zeros(op.c_slot, np.int32)
    want = np.arange(CHUNK * passes * vp * tiles * run, dtype=np.int32).reshape(CHUNK, passes, tiles, vp, run)
    # (simulate each drain tap writing its C objects in pass-major [p, v] order)
    for (t0, n), tap in zip(((0, M), (M, 2 * M)), op.drain_taps()):
        s0, _, s2, s3 = tap.sizes
        d0, _, d2, _ = tap.strides
        assert (s0, s2, s3) == (pv, n // yb, yb * row)
        for p in range(passes):
            for v in range(vp):
                obj = np.zeros((n, row), np.int32)
                obj[:, :tiles * run] = want[t0:t0 + n, p, :, v, :].reshape(n, tiles * run)
                for b in range(s2):
                    at = tap.offset + (p * vp + v) * d0 + b * d2
                    y[at:at + s3] = obj[b * yb:(b + 1) * yb].reshape(-1)
    assert np.array_equal(op.y_rows(y), want.reshape(CHUNK, -1))
    # (Combine's row_tap gathers the same runs of a token's row from its mini-block offset)
    comb = CombineOperator(E=2048, T=256, ds_pitch=256, y_layout=op.y_layout, K=8)
    rt = comb.row_tap()
    assert rt.sizes == (1, 1, pv, tiles * run) and rt.strides == (0, 0, yb * row, 1)
    for tok in (0, 7, 8, 63, 64, 191):
        b, r = divmod(tok, yb)
        base = b * pv * yb * row + r * row
        gathered = np.stack([y[base + i * rt.strides[2]:base + i * rt.strides[2] + rt.sizes[3]] for i in range(pv)])
        got = gathered.reshape(passes, vp, tiles, run).transpose(0, 2, 1, 3).reshape(-1)
        assert np.array_equal(got, want[tok].reshape(-1))


# expert GEMMs (``ExpertGemmOperator``'s arguments): MiniCPM5's Q4_K gate / up and Q6_K down (26 C objects per chunk and
# channel: the most of any file), Inkling's units (an expert's parts: one weight task, 3 BDs)
GEMMS = {"gu": {"kind": "gu", "fmt": "Q4_K", "R": 16, "row_tiles": 32, "G": 1, "K": 2048, "tile_bytes": 9216, "kc": 1024,
                "kc_group": 2, "out": 512},
         "down": {"kind": "down", "fmt": "Q6_K", "R": 10, "row_tiles": 52, "G": 4, "K": 1024, "tile_bytes": 9216,
                  "kc": 1024, "kc_group": 1, "out": 2048},
         "unit": {"kind": "gu", "fmt": "NVFP4", "R": 16, "row_tiles": 64, "G": 1, "K": 2304, "tile_bytes": 9216,
                  "kc": 1024, "kc_group": 3, "out": 1024, "act": "situ", "expert_halves": 1, "qt": 1}}


@dataclass
class Tasks:
    """A chunk's tasks: its weights' (packet id, BDs, repeat), its inputs' (BDs, repeat) with the block that has them, its
    drains' (channel -> BD, repeat)."""

    weights: list[tuple[int | None, list[list[int]], int]] = field(default_factory=list)
    inputs: tuple[int, list[list[int]], int] | None = None
    drains: dict[int, tuple[list[int], int]] = field(default_factory=dict)


def _run(blocks: list[Block], op: ExpertGemmOperator, plan: Plan, c: int) -> list[Tasks]:
    """Column c's blocks run with every drain as late as the locks allow, and as early: a BD is written only when no task
    may still read it, a lock never holds more than its range, the k-th block with drains starts chunk k. Returns the
    chunks' tasks."""
    n, shared = int(plan.counts[c]), int(plan.shared[c])
    own = [c % 2 == 0 or k >= shared for k in range(n)]  # (chunks whose weights come through the column's channel)
    held = {lk: [(-1, 1)] for lk in EG.LOCKS}  # (per lock the releases not acquired: the chunk they end, their number)
    done, users = 0, {}  # (chunks surely done; per BD its last task's channel and chunk)
    out, k, a = [Tasks() for _ in range(n)], 0, 0  # (a: the inputs pushed)
    for b in blocks:
        if b.acquire is not None:
            lk, v = b.acquire
            of, have = held[lk].pop(0)
            assert v == have, (of, v, have)
            done = max(done, of + 1)
        if not b.tasks:  # (an empty block: an acquire alone)
            assert not b.bds and b.acquire is not None
            continue
        for bd in b.bds:  # (a chunk's weights have left the shim before the next block, and by then its inputs)
            channel, of = users.get(bd, (None, -1))
            passed = of < k and own[of] and channel in (MM2S1, (txn.MM2S, 0))
            assert of < done or passed, f"block {k}: BD {bd} of chunk {of} written, chunks done {done}"
        for channel, bd, repeat, token in b.tasks:
            chain = _chain(b, bd)
            of = k
            if channel == MM2S1:
                out[k].weights.append((_packet(chain[0]), chain, repeat))
                assert k == 0 or not shared or c % 2 == 0 or done >= shared, "weights from two columns"
            elif channel == (txn.MM2S, 0):
                of, a = a, a + 1
                out[of].inputs = k, chain, repeat
            else:
                lk, v = _release(chain[0][7])
                assert len(chain) == 1 and v == 1 and token == (k + 1 == n) and lk == EG.LOCKS[k % 2]
                out[k].drains[channel[1]] = chain[0], repeat
                if held[lk] and held[lk][-1][0] == k:
                    held[lk][-1] = k, held[lk][-1][1] + repeat
                else:
                    held[lk].append((k, repeat))
                assert sum(m for _, m in held[lk]) <= EG.MAX_REPEAT, f"block {k}: lock {lk} holds {held[lk]}"
            while bd is not None:
                users[bd] = channel, of
                w7 = b.bds[bd][7]
                bd = w7 >> 27 & 15 if w7 & txn.BD_USE_NEXT else None
        k += 1
    assert k == a == n
    return out


@pytest.mark.parametrize("pairs", [True, False])
@pytest.mark.parametrize("name", GEMMS)
def test_expert_streams(name: str, pairs: bool) -> None:
    """The experts' GEMMs: each chunk's A strips (the marker for rows 64 .. of a chunk without them, but the column's
    last), pushed by the chunk's block or the one before it (``a_bds``), its drains into its slot and its expert's
    weights, a pair's once, to both columns, from the even one, whose chunks pass in the same order in both; the blocks
    run without writing a BD in use or a lock past its range (``_run``)."""
    cap = 6
    op = ExpertGemmOperator(cap=cap, **GEMMS[name])
    *_, ahead = op.a_bds
    assert ahead == (name != "down")
    rng = np.random.default_rng(3)
    assert 0 < op.stagger * 3 <= 256
    for op.STAGGER_FROM in (cap + 1, 1, 1, 3):
        plan = random_plan(rng, cap=cap, E=160)
        if not pairs:
            plan.shared[:] = 0
        slab, a, c_, at, half = 0x7F01_0000_0000, 0x7F80_0000_0000, 0x7FA0_0000_0000, 0x7E00_0000_8000, 3 << 20
        runs = rng.permutation(1 << 16)[:160].astype(np.int64) * 4096
        kw = [{"stride": 0}, {"stride": 9 << 20}, {"runs": runs}][int(rng.integers(3))]
        base = [slab + (int(runs[e]) if "runs" in kw else e * (kw["stride"] or 2 * half)) for e in range(160)]
        waits = op.stagger if max((plan.sizes[c] > M).sum() for c in range(COLS)) >= op.STAGGER_FROM else 0
        out = _columns(op, at, EG.BLOCK_BDS, plan, waits=waits, slab=slab, half_bytes=half, a=a, c=c_, **kw)
        chains = op.w_chains(half)
        for c, blocks in enumerate(out):
            n, shared = int(plan.counts[c]), int(plan.shared[c])
            assert len(blocks) == n + (c % 2 and 0 < shared < n)
            marker = at + 4 * ((c + 1) * op.cb_words - EG.MARKER)
            for k, t in enumerate(_run(blocks, op, plan, c)):
                e, slot = int(plan.experts[c, k]), c * cap + k
                active = plan.sizes[c, k] > M or k + 1 == n
                follows = c % 2 == 1 and k < shared
                assert len(t.weights) == (0 if follows else len(chains))
                for (packet, bds, repeat), taps in zip(t.weights, chains):
                    assert packet == (ctl.PAIR if k < shared else ctl.XID) and repeat == taps[0].sizes[0]
                    assert all(_packet(w) == packet for w in bds)
                    assert [_address(w) for w in bds] == [base[e] + 2 * t.offset - op.hdr_skip for t in taps]
                    assert [w[0] for w in bds] == [t.sizes[1] * t.sizes[2] * t.sizes[3] // 2 for t in taps]
                block, strips, repeat = t.inputs
                early = ahead and k and (c % 2 == 0 or k > shared)
                assert block == k - early and repeat == op.a_pieces
                assert [_address(w) for w in strips] == [
                    a + 2 * (slot * op.a_slot + r * op.a_strip) if r == 0 or active else marker for r in range(3)]
                piece = op.a_strip // 2 // op.a_pieces
                assert [w[0] for w in strips] == [piece if r == 0 or active else 18 for r in range(3)]
                step = 2 * op.a_taps()[0].strides[0]
                assert all(w[6] == ((repeat - 1) << 20 | (step // 4 - 1)) for w in strips[:1 + 2 * active])
                drains = op.drain_taps()[:1 + active]
                assert set(t.drains) == set(range(len(drains)))
                for ch, tap in enumerate(drains):
                    bd, repeat = t.drains[ch]
                    assert _address(bd) == c_ + 2 * (slot * op.c_slot + tap.offset) and repeat == tap.sizes[0]


def test_expert_streams_refuse() -> None:
    """An expert without a run (a pool's image), a column without chunks, a plan of more pairs than a chunk."""
    op = ExpertGemmOperator(cap=2, **GEMMS["gu"])
    plan = random_plan(np.random.default_rng(0), cap=2, E=8)
    kw = {"slab": 1 << 40, "half_bytes": 1 << 20, "a": 1 << 41, "c": 1 << 42, "at": 1 << 43,
          "out": np.zeros((COLS, op.cb_words), np.uint32)}
    runs = np.arange(8) * 4096
    op.streams(plan, runs=runs, **kw)
    runs[plan.experts[0, 0]] = -1
    with pytest.raises(_native.Error, match="without a run"):
        op.streams(plan, runs=runs, **kw)
    for field_, i, v, match in (("counts", 3, 0, "column 3"), ("sizes", (2, 0), CHUNK + 1, "a chunk of 193")):
        bad = random_plan(np.random.default_rng(0), cap=2, E=8)
        getattr(bad, field_)[i] = v
        with pytest.raises(_native.Error, match=match):
            op.streams(bad, **kw)


def test_weights() -> None:
    """The combine's weights: a token's K, at ``shared_w`` the shared expert's (its gate's sigmoid, or 1), zeros else and
    for the tokens past the chunk's; the rows' other words as they were."""
    rng = np.random.default_rng(0)
    T, n, K, pitch = 20, 13, 6, 64
    w, gate = rng.random((n, K)).astype(np.float32), rng.standard_normal(n * 5).astype(np.float32) * 4
    raw = np.full(T * pitch + 16, 7, np.float32)
    rows = raw[-raw.ctypes.data % 64 // 4:][:T * pitch]
    for g in (None, gate):
        _native.moe_weights(w, T, rows, pitch, MGA.wt_row(K), MGA.shared_w(K), g, 5)
        want = np.full((T, pitch), 7, np.float32)
        want[:, :16] = 0
        want[:n, :K] = w
        want[:n, 8] = 1 if g is None else (1 / (1 + np.exp(-gate[::5].astype(np.float64)))).astype(np.float32)
        assert np.array_equal(rows.reshape(T, pitch), want)
    _native.moe_weights(w, T, rows, pitch, 16)
    assert not rows.reshape(T, pitch)[:, 8].any()
    with pytest.raises(_native.Error, match="moe_weights"):
        _native.moe_weights(w, T, rows[1:], pitch, 16)


def test_route() -> None:
    """The control route (``ctl.ROUTE``) takes nothing the operators' configurations use: South 7's third slot (their data
    ids in the first two), the decode route's arbiter and msel (``decode.route.check_route``), a stream id of its own."""
    from artlite.decode import route as MR

    regs = dict(ctl.ROUTE)
    assert set(regs) == {MR.SW_SOUTH7_SLOT1 + 4, MR.SW_MASTER_TILE_CTRL}
    assert regs[MR.SW_SOUTH7_SLOT1 + 4] & 0xFF == MR.CTL_ARB | MR.CTL_MSEL << 4
    assert len({ctl.CID, ctl.XID, ctl.PAIR}) == 3
