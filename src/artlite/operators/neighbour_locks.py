"""The locks a library's cores acquire in a neighbour's memory module: a configuration without the array reset
(``fused.program``) holds those cores in reset and flushes those locks first.

A core waiting on a lock when its design ends leaves the acquire pending in the lock's module; holding the core in
reset does not cancel it, and the first release of that lock by a later design is taken by it (a hang: the swallowed
release's object never reaches its consumer). A flush of the lock grants it: a core that still runs then goes on with
the previous design's buffer, and its result enters the next design's stream (wrong output). A tile's own locks are
flushed by its control packets (``fused.ctrlpkt.Loader(reused=True)``) after its core's reset, but a neighbour's packets may
arrive before the waiting core's (a core north of the lock, or in another column), so those cores are held in reset and
their locks flushed before any packet.

The locks are those the cores' control code acquires (``build_dir.CoreEntry.locks``; entries that share a device: the
first one's alone, ``fused.design.render``). The kernels (``kernel.o``) are not read: those of a library's operators take
no locks.
"""

import json
from collections import defaultdict

from .. import cache
from ..build_dir import CORE_TABLE, Build, Temps

_DIRECTION = {0: (0, -1), 1: (-1, 0), 2: (0, 1)}  # (lock id // 16: south, west, north: (col, row) offsets)

Census = dict[int, list[tuple[tuple[int, int], tuple[int, int], int]]]  # (entry -> [(core tile, lock's tile, lock)])


def load(build: Build) -> Census | None:
    """The ``census`` of a library's build, which the build keeps (``keep``; a design first built as no library: now)."""
    try:
        with open(build.neighbour_locks) as f:
            return {int(e): [((c, r), (lc, lr), k) for c, r, lc, lr, k in v] for e, v in json.load(f).items()}
    except (OSError, ValueError):
        pass
    with build.files(CORE_TABLE) as temps:
        return keep(build, temps)


def keep(build: Build, temps: Temps) -> Census | None:
    """The ``census`` of ``temps``, written into the build (``Build.neighbour_locks``)."""
    out = census(temps)
    if out is not None:
        cache.write_text(build.neighbour_locks,
                         json.dumps({e: [[*t, *lt, k] for t, lt, k in v] for e, v in out.items()}))
    return out


def census(temps: Temps) -> Census | None:
    """Per runlist entry of the library built in ``temps``, the neighbours' locks its cores acquire (None: no files of a
    build)."""
    if not temps.table:
        return None
    out: Census = defaultdict(list)
    for core, entry in temps.table.items():
        for k in entry.locks if core.entry >= 0 else ():
            if k < 48:
                dc, dr = _DIRECTION[k // 16]
                out[core.entry].append(((core.col, core.row), (core.col + dc, core.row + dr), k % 16))
    return dict(out)
