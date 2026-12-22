"""The MoE prefill's routing and its chunks (``artlite.moe.plan``; C++ in ``_native``, no NPU) against the oracle and by
their definition."""

import numpy as np
import pytest

from artlite import _native
from artlite.decode.route import centred_bias, column_experts
from artlite.moe import plan as MP
from artlite.moe.expert_gemm import N_GROUPS
from artlite.moe.gather import GatherNormOperator
from artlite.moe.plan import CHUNK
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
    token order, ceil(r / CHUNK) chunks; an even column's first ``shared`` chunks and the next column's of the same
    experts, two whole chunks or a whole one and the expert's last, as many as there are; columns within one chunk of
    each other; padding rows the chunk's first token. A column's chunks and gathered row groups within their fields of
    ``expert_gemm.N_PARAM``. The same plan in the arrays of a larger one."""
    rng = np.random.default_rng(T)
    ids, _ = MP.route(rng.standard_normal((T, E)).astype(np.float32) + np.linspace(0, 3, E, dtype=np.float32), K)
    cap = -(-(E + -(-T * K // CHUNK)) // COLS)
    plan = MP.Plan.of(ids, cap=cap, E=E)
    counts, pairs = plan.counts, np.bincount(ids.ravel(), minlength=E)
    assert cap < 1 << N_GROUPS and GatherNormOperator.groups(plan).max() < 1 << 12
    assert np.ptp(counts) <= 1 and counts.sum() == (-(-pairs // CHUNK)).sum()
    assert plan.shared.sum() == (-(-pairs // CHUNK) // 2 * 2).sum() and (plan.shared <= counts).all()
    assert (plan.shared[::2] == plan.shared[1::2]).all() and np.ptp(plan.shared) <= 1
    g, j = np.divmod(plan.pos, CHUNK)
    c, k = np.divmod(g, cap)
    assert np.unique(plan.pos).size == ids.size
    assert (plan.experts[c, k] == ids).all() and (plan.rows[c, k, j] == np.arange(T)[:, None]).all()
    filled = np.zeros((COLS, cap), np.int64)
    np.add.at(filled, (c, k), 1)
    assert (filled == plan.sizes).all()  # (0 past the counts)
    for col, n in enumerate(counts):
        assert (plan.sizes[col, :n] >= 1).all()
        for kk in range(n):  # (padding rows: the chunk's first token; valid rows in token order)
            r, size = plan.rows[col, kk], plan.sizes[col, kk]
            assert (r[size:] == r[0]).all() and (np.diff(r[:size]) > 0).all()
        if col % 2 == 0:
            m = plan.shared[col]
            assert (plan.experts[col, :m] == plan.experts[col + 1, :m]).all() and (plan.sizes[col, :m] == CHUNK).all()
            assert (plan.rows[col, :m, -1] < plan.rows[col + 1, :m, 0]).all()
    again = MP.Plan.of(ids, cap=cap, E=E, out=MP.Plan.empty(cap=cap, T=T + 7, K=K))
    assert (again.pos == plan.pos).all() and (again.sizes == plan.sizes).all()
    assert all((a[plan.sizes > 0] == b[plan.sizes > 0]).all() for a, b in ((again.experts, plan.experts),
                                                                          (again.rows, plan.rows)))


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
