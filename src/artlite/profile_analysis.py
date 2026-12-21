"""Analysis helpers for NPU profiling output (artlite.profiling).

- ``synthesize_kernel_slices(events, phys_mlir_text)`` turns the raw
  marker/signal events produced by mlir-aie's ``parse_trace`` (event0/event1
  are 1-cycle-remote B/E pulse pairs, which look like meaningless 1-us slivers
  in perfetto) into "X" (complete) slices spanning event0 -> event1, named
  with the kernel function(s) of the tile they were measured on (recovered
  from the placed MLIR). Timestamps stay in NPU cycles (see note in args).

It is pure Python on parsed JSON-style event lists, so it also works as a
library for downstream analysis scripts.
"""

import re
from collections import defaultdict


def kernel_names_by_tile(mlir_text: str) -> dict[tuple[int, int], list[str]]:
    """Map (col, row) of placed tiles to the kernel functions they call.

    Works on any MLIR containing ``aie.tile(c, r)``, ``aie.core(%t)`` blocks
    and ``func.call @name`` inside them (e.g. design.mlir.prj/
    input_with_addresses.mlir).
    """
    tiles: dict[str, tuple[int, int]] = {}
    for m in re.finditer(r"(%\S+)\s*=\s*aie\.tile\((\d+),\s*(\d+)\)", mlir_text):
        tiles[m.group(1)] = (int(m.group(2)), int(m.group(3)))

    result: dict[tuple[int, int], list[str]] = {}
    for m in re.finditer(
        r"aie\.core\((%\S+?)(?:\s*,|\))[^\{]*\{(.*?)\n\s*aie\.end[^\n]*\n\s*\}",
        mlir_text,
        re.DOTALL,
    ):
        tile = tiles.get(m.group(1))
        if tile is None:
            continue
        body = m.group(2)
        names = []
        for cm in re.finditer(r"func\.call\s+@([\w.$:]+)", body):
            fn = cm.group(1)
            if fn not in names:
                names.append(fn)
        result[tile] = names
    return result


def _pid_tile(events: list[dict]) -> dict[int, tuple[int, int] | None]:
    """pid -> (col, row) from the process_name metadata events.

    mlir-aie's process metadata names look like "core_trace for tile(row,col)"
    (note: row first, column second).
    """
    out: dict[int, tuple[int, int] | None] = {}
    for e in events:
        if e.get("ph") != "M" or e.get("name") != "process_name":
            continue
        name = e.get("args", {}).get("name", "")
        # mlir-aie names processes like "core_trace for tile2,0" where the
        # numbers are "row,col".
        m = re.search(r"tile\(?(\d+),(\d+)\)?", name)
        out[int(e["pid"])] = (
            (int(m.group(2)), int(m.group(1))) if m else None
        )  # -> (col, row)
    return out


def synthesize_kernel_slices(
    events: list[dict], kernels_by_tile: dict[tuple[int, int], list[str]]
) -> list[dict]:
    """Append "X" complete slices for every event0 -> event1 window.

    Existing B/E pulse events are kept; the synthesized slices are what you
    should look at in perfetto. Slice ``name`` lists the tile's kernel
    functions; ``args`` carry the tile, duration in cycles, and a
    ``window_class`` ("shortest"/"longest") separating the typical
    init/zeroing kernel window from the compute kernel window when a tile has
    two kernels with clearly separated durations.
    """
    tiles = _pid_tile(events)

    # collect pulse timestamps per pid
    pulses: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for e in events:
        if e.get("ph") == "B" and e.get("name") in ("INSTR_EVENT_0", "INSTR_EVENT_1"):
            pulses[int(e["pid"])].append((float(e["ts"]), e["name"]))

    new_events: list[dict] = []
    for pid, seq in pulses.items():
        seq.sort(key=lambda x: x[0])
        loc = tiles.get(pid)
        names: list[str] = (
            kernels_by_tile.get(loc, []) if loc is not None else []
        )
        label = "/".join(names) if names else "kernel"
        new_events.append(
            {
                "name": "thread_name",
                "ph": "M",
                "pid": pid,
                "tid": 9,
                "args": {"name": f"kernel windows ({label})"},
            }
        )

        windows: list[tuple[float, float]] = []  # (ts, dur)
        i = 0
        while i < len(seq) - 1:
            if seq[i][1] == "INSTR_EVENT_0":
                j = i + 1
                while j < len(seq) and seq[j][1] != "INSTR_EVENT_1":
                    j += 1
                if j >= len(seq):
                    break
                windows.append((seq[i][0], seq[j][0] - seq[i][0]))
                i = j + 1
            else:
                i += 1
        if not windows:
            continue

        durs = [d for _, d in windows]
        lo, hi = min(durs), max(durs)
        split = (lo * hi) ** 0.5  # geometric midpoint
        bimodal = hi > 4 * lo and len(names) > 1

        for ts, dur in windows:
            cls = "n/a"
            if bimodal:
                cls = "zero/init (short)" if dur <= split else "compute (long)"
            new_events.append(
                {
                    "name": label,
                    "cat": "npu_kernel_window",
                    "ph": "X",
                    "ts": ts,
                    "dur": dur,
                    "pid": pid,
                    "tid": 9,
                    "args": {
                        "cycles": int(dur),
                        "tile": f"({loc[0]},{loc[1]})" if loc else "?",
                        "window_class": cls,
                    },
                }
            )
    return events + new_events

