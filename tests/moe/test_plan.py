"""The MoE prefill's routing and its chunks (``artlite.moe.plan``; C++ in ``_native``, no NPU) against the oracle and by
their definition."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from artlite import _native
from artlite.decode.route import centred_bias, column_experts
from artlite.moe import plan as MP
from artlite.moe.expert_gemm import N_GROUPS
from artlite.moe.gather import GatherNormOperator
from artlite.moe.plan import BAND, CHUNK, STRIP
from artlite.operators.design import COLS

from ..np_ops import sigmoid
from . import ref
from .plans import random_plan, rows_of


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


@pytest.mark.parametrize("n", [511, 512, 513, 767, 1025, 4097])
def test_route_slices(n: int) -> None:
    """Both routings of n tokens (from 512 on in slices on several threads) = those of their pieces of 100 tokens
    (the calling thread alone), bit for bit, also from two threads at once (one of them then routes alone)."""
    E, per, pitch = 256, 32, 40
    rng = np.random.default_rng(n)
    lg = (rng.standard_normal((n, COLS * pitch)) * 2).astype(np.float32)
    bias, dsc = (rng.random(E) * 0.1).astype(np.float32), rng.uniform(0.5, 2, E)

    def route(t0: int, t1: int) -> list[np.ndarray]:
        out = [np.empty((t1 - t0, 8), t) for t in (np.int32, np.float32, np.int32, np.float64)]
        rows = lg[t0:t1].reshape(-1)
        _native.moe_route(rows, t1 - t0, lg.shape[1], per, pitch, E, out[0], out[1], False)
        _native.moe_route_bias(rows, t1 - t0, lg.shape[1], per, pitch, E, bias, dsc, out[2], out[3])
        return out

    want = [np.concatenate(x) for x in zip(*(route(t, min(t + 100, n)) for t in range(0, n, 100)), strict=True)]
    with ThreadPoolExecutor(2) as pool:
        got = [route(0, n), *pool.map(lambda _: route(0, n), range(8))]
    for x in got:
        assert all(np.array_equal(a, b) for a, b in zip(x, want, strict=True))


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


@pytest.mark.parametrize("chunk", [CHUNK, 128])
@pytest.mark.parametrize(("K", "E", "T"), [(8, 256, 24), (8, 256, 2048), (16, 160, 1), (16, 160, 24), (16, 160, 4096),
                                           (4, 32, 1024)])
def test_plan(K: int, E: int, T: int, chunk: int) -> None:
    """A routing's chunks: every (token, slot) pair once, at its ``pos`` row of its expert's chunk; an expert's pairs in
    token order, ceil(r / chunk) chunks of equal whole bands (the last one: the rest) where those leave a band of every
    strip free, else of ``chunk``; an even column's first ``shared`` chunks and the next column's of the same experts, one
    after the other, as many as there are; columns within one chunk of each other; a chunk's rows by strips
    (``strip_rows``), those without a pair its first token. A column's chunks and gathered row groups within their
    fields of ``expert_gemm.N_PARAM``. The same plan in the arrays of a larger one."""
    rng = np.random.default_rng(T)
    ids, _ = MP.route(rng.standard_normal((T, E)).astype(np.float32) + np.linspace(0, 3, E, dtype=np.float32), K)
    cap = -(-(E + -(-T * K // chunk)) // COLS)
    plan = MP.Plan.of(ids, cap=cap, E=E, chunk=chunk)
    counts, pairs = plan.counts, np.bincount(ids.ravel(), minlength=E)
    assert cap < 1 << N_GROUPS and GatherNormOperator.groups(plan).max() < 1 << 12
    assert np.ptp(counts) <= 1 and counts.sum() == (-(-pairs // chunk)).sum()
    assert plan.shared.sum() == (-(-pairs // chunk) // 2 * 2).sum() and (plan.shared <= counts).all()
    assert (plan.shared[::2] == plan.shared[1::2]).all() and np.ptp(plan.shared) <= 1
    g, j = np.divmod(plan.pos, chunk)
    c, k = np.divmod(g, cap)
    assert np.unique(plan.pos).size == ids.size
    assert (plan.experts[c, k] == ids).all() and (plan.rows[c, k, j] == np.arange(T)[:, None]).all()
    filled = np.zeros((COLS, cap), np.int64)
    np.add.at(filled, (c, k), 1)
    assert (filled == plan.sizes).all()  # (0 past the counts)
    for col, n in enumerate(counts):
        assert (plan.sizes[col, :n] >= 1).all()
        for kk in range(n):
            r, at = plan.rows[col, kk], rows_of(plan.sizes[col, kk], chunk=chunk)
            assert (np.diff(r[at]) > 0).all() and (np.delete(r, at) == r[0]).all()
        if col % 2 == 0:
            m = plan.shared[col]
            assert (plan.experts[col, :m] == plan.experts[col + 1, :m]).all()
            assert (plan.sizes[col, :m] >= plan.sizes[col + 1, :m]).all()
            assert (plan.rows[col, :m].max(1) < plan.rows[col + 1, :m, 0]).all()
    for e in np.flatnonzero(pairs):
        s, r = np.sort(plan.sizes[plan.experts == e])[::-1], int(pairs[e])
        s, n = s[s > 0], -(-r // chunk)
        d = -(-r // n // BAND) * BAND
        d = d if d <= chunk - chunk // STRIP * BAND else chunk
        assert s.tolist() == [d] * (n - 1) + [r - (n - 1) * d]
    again = MP.Plan.of(ids, cap=cap, E=E, out=MP.Plan.empty(cap=cap, T=T + 7, K=K, chunk=chunk))
    assert (again.pos == plan.pos).all() and (again.sizes == plan.sizes).all()
    assert all((a[plan.sizes > 0] == b[plan.sizes > 0]).all() for a, b in ((again.experts, plan.experts),
                                                                          (again.rows, plan.rows)))


@pytest.mark.parametrize("strips", [2, 3])
def test_strip_rows(strips: int) -> None:
    """A chunk's pairs by strips: up to a strip's rows in the first one; more: every strip but the last ones with pairs
    whole bands, as many as the bands dealt evenly need."""
    n = np.arange(1, strips * STRIP + 1)
    rows = MP.strip_rows(n, strips * STRIP)
    assert (rows.sum(1) == n).all() and (rows[:STRIP, 0] == n[:STRIP]).all() and not rows[:STRIP, 1:].any()
    more, bands = rows[STRIP:], -(-n[STRIP:] // BAND)
    assert (more[:, 0] == -(-bands // strips) * BAND).all() and (np.diff(more, axis=1) <= 0).all()
    assert ((more % BAND != 0).sum(1) <= 1).all() and more.max() == STRIP


def test_marks() -> None:
    """The markers of a plan's strips in a gate / up's inputs: all ones in the first panel after a computed strip's bands
    with rows; a computed strip without rows (a column's last chunk's) counts as one band, its first panel zeros; the
    rows with pairs, an inactive strip and the slots past a column's chunks as they were."""
    cap, group, panel = 6, 8 * 64 * 9 // 8, 72
    plan = random_plan(np.random.default_rng(7), cap=cap, E=64)
    slot = CHUNK // 8 * group
    raw = np.full(COLS * cap * slot + 64, 0x5A, np.uint8)
    a = raw[-raw.ctypes.data % 64:][:COLS * cap * slot]
    _native.moe_marks(plan.chunks, a, slot=slot, group=group)
    a = a.reshape(COLS, cap, CHUNK // STRIP, STRIP // BAND, 2 * group)
    kinds = set()
    for c in range(COLS):
        for k in range(cap):
            active = k < plan.counts[c] and (plan.sizes[c, k] > STRIP or k + 1 == plan.counts[c])
            for s, n in enumerate(MP.strip_rows(plan.sizes[c, k])):
                bands = max(-(-n // BAND), 1) if active or (s == 0 and k < plan.counts[c]) else STRIP // BAND + 1
                strip = a[c, k, s]
                if bands < STRIP // BAND:
                    assert (strip[bands, :panel] == 0xFF).all()
                assert (strip[:bands, :] == 0x5A).all() or (n == 0 and not strip[0, :panel].any())
                assert (strip[bands + 1:] == 0x5A).all() and (strip[:, 2 * 64:] == 0x5A).all()
                kinds.add((bool(n), min(bands, STRIP // BAND)))
    assert kinds >= {(False, 1), *((True, b) for b in range(1, STRIP // BAND + 1))}
    with pytest.raises(_native.Error, match="moe_marks"):
        _native.moe_marks(plan.chunks, a.reshape(-1)[64:], slot=slot, group=group)


@pytest.mark.parametrize("T", [1, 9])
def test_plan_idle_columns(T: int) -> None:
    """Tokens that choose the same 6 experts (Flint's top 6: fewer chunks than columns): the other columns take a row of
    the first chunk, so that every column's streams have a chunk; the tokens' rows are the experts' own."""
    ids = np.tile(np.array([5, 9, 200, 3, 77, 14], np.int32), (T, 1))
    plan = MP.Plan.of(ids, cap=4, E=256)
    assert plan.counts.tolist() == [1] * COLS and plan.shared.tolist() == [0] * COLS
    assert plan.sizes[:, 0].tolist() == [T] * 6 + [1] * 2 and not plan.sizes[:, 1:].any()
    assert plan.experts[:, 0].tolist() == [3, 5, 9, 14, 77, 200, 3, 3]
    assert (plan.rows[6:, 0] == 0).all()
    g, j = np.divmod(plan.pos, CHUNK)
    assert g[0].tolist() == [4 * c for c in (1, 2, 5, 0, 4, 3)]
    assert (g == g[0]).all() and (j == np.arange(T)[:, None]).all()


def test_plan_refuses() -> None:
    """More chunks than the columns' slots, an expert id past E, arrays of another shape."""
    ids = np.arange(64, dtype=np.int32).reshape(4, 16)
    assert MP.Plan.of(ids, cap=8, E=64).counts.tolist() == [8] * COLS
    for bad, kw in ((ids, {"cap": 7, "E": 64}), (ids, {"cap": 8, "E": 63}),
                    (ids, {"cap": 8, "E": 64, "out": MP.Plan.empty(cap=8, T=3, K=16)})):
        with pytest.raises(_native.Error, match="moe_plan"):
            MP.Plan.of(bad, **kw)
