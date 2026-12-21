"""Offline hot-expert ordering for ``--moe-slots``: a JSON ``{layer: [expert ids]}`` (``--moe-prewarm``) from a route
trace, and a study of how often a layer's experts are co-activated (the layout's hot head and co-activation cluster
order, ``order``). A trace is JSONL: per line a layer's decoded routing, ``{"layer": L, "experts": [[e, ...], ...]}``
(each inner list one step's or chunk's experts); ``plan`` ranks each layer's experts by activation frequency (the hot
head first) and lists the co-activation tail.

No NPU: use with a trace dumped by ``artlite-cli``'s routing instrumentation or collected offline (the model's own
weights are not read here).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def read_trace(path: str) -> dict[int, list[list[int]]]:
    """The layers' routed expert lists of a JSONL trace (``{"layer", "experts"}`` per line)."""
    out: dict[int, list[list[int]]] = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i + 1}: {e}") from None
            layer, experts = int(rec["layer"]), rec["experts"]
            out.setdefault(layer, []).extend([int(e) for e in row] for row in experts)
    return out


def layer_plan(rows: list[list[int]], n_experts: int) -> dict[str, object]:
    """One layer's plan: the experts by descending activation count (``ranked``), the top-95% hot head and the
    co-activation of the rest (``pairs``: the strongest pairs of experts of the tail, as [e, f, count])."""
    counts = np.zeros(n_experts, np.int64)
    for row in rows:
        counts[np.asarray(row, np.int64)] += 1
    ranked = np.argsort(-counts, kind="stable").tolist()
    ranked = [int(e) for e in ranked if 0 <= e < n_experts and counts[e] > 0] or list(range(n_experts))
    total = int(counts.sum()) or 1
    acc, head = 0, 0
    for e in ranked:
        acc += int(counts[e])
        head += 1
        if acc >= 0.95 * total:
            break
    head = max(1, min(head, n_experts))
    tail = ranked[head:]
    tail_set = set(tail)
    co: dict[tuple[int, int], int] = {}
    for row in rows:
        sel = sorted(e for e in set(row) if e in tail_set)
        for i, a in enumerate(sel):
            for b in sel[i + 1:]:
                co[(a, b)] = co.get((a, b), 0) + 1
    pairs = sorted(((c, a, b) for (a, b), c in co.items()), reverse=True)[:64]
    return {"ranked": ranked, "counts": [int(counts[e]) for e in ranked], "hot_head": head,
            "hot": ranked[:head], "pairs": [[a, b, c] for c, a, b in pairs]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="artlite-moe-order", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="a prewarm JSON and a co-activation study from a route trace")
    p.add_argument("trace", help="route trace JSONL ({layer, experts})")
    p.add_argument("--n-experts", type=int, default=256)
    p.add_argument("--out", required=True, help="JSON of the plan per layer")
    p.add_argument("--prewarm", help="JSON {layer: [expert ids]} for --moe-prewarm")
    p.add_argument("--budget", type=int, default=0,
                   help="total slots over the layers (default 0: no plan); writes --slots")
    p.add_argument("--slots", help="JSON {layer: slots} for --moe-slot-plan (with --budget)")
    a = ap.parse_args(argv)
    trace = read_trace(a.trace)
    if not trace:
        ap.error("empty trace")
    plan = {str(L): layer_plan(rows, a.n_experts) for L, rows in sorted(trace.items())}
    Path(a.out).write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    if a.prewarm:
        order = {str(L): p["ranked"][:p["hot_head"]] for L, p in plan.items()}
        Path(a.prewarm).write_text(json.dumps(order) + "\n", encoding="utf-8")
    if a.budget and a.slots:
        # (the hot head of each layer scaled to the budget: at least 1 slot, at most the layer's active experts)
        heads = {L: p["hot_head"] for L, p in plan.items()}
        total = max(sum(heads.values()), 1)
        slots = {L: max(1, round(h * a.budget / total)) for L, h in heads.items()}
        Path(a.slots).write_text(json.dumps({str(L): c for L, c in sorted(slots.items())}) + "\n", encoding="utf-8")
    print(f"{len(plan)} layers -> {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
