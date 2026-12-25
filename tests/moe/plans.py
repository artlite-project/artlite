"""Plans of given chunks (``artlite.moe.plan.Plan``) for the tests of the work-list operators."""

from collections.abc import Sequence

import numpy as np

from artlite.moe.plan import BAND, CHUNK, STRIP, Plan, strip_rows


def plan_of(experts: Sequence[Sequence[int]], sizes: Sequence[Sequence[int]], *, cap: int,
            shared: Sequence[int] | None = None, rows: np.ndarray | None = None) -> Plan:
    """Per column its chunks' experts and pairs, the first ``shared[c]`` of them halves of pairs; ``rows`` (columns, cap,
    CHUNK): their tokens (default token 0's)."""
    cols = len(experts)
    p = Plan.empty(cap=cap, T=1, K=1)
    p.pos[:], p.experts[:], p.sizes[:], p.rows[:] = 0, 0, 0, 0 if rows is None else rows
    p.shared[:] = 0 if shared is None else shared
    for c in range(cols):
        n = len(experts[c])
        assert n == len(sizes[c]) and all(1 <= s <= CHUNK for s in sizes[c])
        p.counts[c], p.experts[c, :n], p.sizes[c, :n] = n, experts[c], sizes[c]
    return p


def rows_of(size: int, whole: int = 1) -> np.ndarray:
    """The rows of a chunk of ``size`` pairs: those with a pair, or those of their groups of ``whole`` rows."""
    return np.concatenate([s * STRIP + np.arange(-(-n // whole) * whole) for s, n in enumerate(strip_rows(size))])


def computed(op: object, plan: Plan, c: int, k: int) -> np.ndarray:
    """The rows of column c's chunk k that an expert GEMM computes: its pairs' bands, or (a C tile in halves) all of its
    active strips'."""
    if op.bands:
        return rows_of(plan.sizes[c, k], BAND)
    return np.arange(CHUNK if plan.sizes[c, k] > STRIP or k + 1 == plan.counts[c] else STRIP)


def random_plan(rng: np.random.Generator, *, cap: int, E: int, active: float = 0.5) -> Plan:
    """Chunks of random experts in columns of 1 .. cap, some of them pairs (two whole chunks, or a whole one and one of
    any size), a share ``active`` of the others of more than one MAC row's tokens; the first two columns cap chunks, half
    of them pairs."""
    from artlite.moe.expert_gemm import M
    from artlite.operators.design import COLS

    counts = rng.integers(1, cap + 1, COLS)
    counts[:2] = cap
    shared = np.repeat([rng.integers(0, min(counts[c], counts[c + 1]) + 1) for c in range(0, COLS, 2)], 2)
    shared[:2] = cap // 2
    experts = [rng.integers(0, E, n) for n in counts]
    sizes = [np.where(rng.random(n) < active, rng.integers(M + 1, CHUNK + 1, n), rng.integers(1, M + 1, n)) for n in counts]
    for c in range(0, COLS, 2):
        experts[c + 1][:shared[c]] = experts[c][:shared[c]]
        sizes[c][:shared[c]] = CHUNK
    return plan_of(experts, sizes, cap=cap, shared=shared)
