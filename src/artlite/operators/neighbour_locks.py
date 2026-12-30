"""The locks a library's cores acquire in a neighbour's memory module: a configuration without the array reset
(``fused.program``) holds those cores in reset and flushes those locks first.

A core waiting on a lock when its design ends leaves the acquire pending in the lock's module; holding the core in
reset does not cancel it, and the first release of that lock by a later design is taken by it (a hang: the swallowed
release's object never reaches its consumer). A flush of the lock grants it: a core that still runs then goes on with
the previous design's buffer, and its result enters the next design's stream (wrong output). A tile's own locks are
flushed by its control packets (``fused.ctrlpkt.Loader(reused=True)``) after its core's reset, but a neighbour's packets may
arrive before the waiting core's (a core north of the lock, or in another column), so those cores are held in reset and
their locks flushed before any packet.

The lock ids come from the cores' code: aiecc leaves each core's object among the build's intermediates
(``Temps.core_objects``; entries that share a device: the first one's alone, ``fused.design.render``), and its acquires
name their lock by an immediate (a core tile's 0-15 the south module's, 16-31 the west's, 32-47 the north's, 48-63 the
tile's own: mlir-aie's ``getLockLocalBaseIndex``). The kernels (``kernel.o``) are not read: those of a library's
operators take no locks.
"""

import json
import os
from collections import defaultdict

from .. import cache
from ..build_dir import CORES, Build, Core, Temps
from . import objdump

_DIRECTION = {0: (0, -1), 1: (-1, 0), 2: (0, 1)}  # (lock id // 16: south, west, north: (col, row) offsets)

Census = dict[int, list[tuple[tuple[int, int], tuple[int, int], int]]]  # (entry -> [(core tile, lock's tile, lock)])


def load(build: Build) -> Census | None:
    """The ``census`` of a library's build, which the build keeps (``keep``; a design first built as no library: now)."""
    try:
        with open(build.neighbour_locks) as f:
            return {int(e): [((c, r), (lc, lr), k) for c, r, lc, lr, k in v] for e, v in json.load(f).items()}
    except (OSError, ValueError):
        pass
    with build.files(CORES) as temps:
        return keep(build, temps)


def keep(build: Build, temps: Temps) -> Census | None:
    """The ``census`` of ``temps``, written into the build (``Build.neighbour_locks``)."""
    out = census(temps)
    if out is not None:
        cache.write_text(build.neighbour_locks,
                         json.dumps({e: [[*t, *lt, k] for t, lt, k in v] for e, v in out.items()}))
    return out


def census(temps: Temps) -> Census | None:
    """Per library entry with a device of its own, its cores' acquires of a neighbour's lock, from aiecc's per-core
    objects; None when there are none."""
    top = temps.project()
    objects: dict[str, Core] = {os.path.relpath(path, top): core for core, paths in temps.core_objects().items()
                                if core.entry >= 0 for path in paths}
    if not objects:
        return None
    found = objdump.functions_of(sorted(objects), cwd=top)  # (relative to it: no spaces in the file heads)
    out: Census = defaultdict(list)
    for path, core in objects.items():
        for k in sorted({k for f in found.get(path, {}).values() for k in f.acquires}):
            if k < 48:
                dc, dr = _DIRECTION[k // 16]
                out[core.entry].append(((core.col, core.row), (core.col + dc, core.row + dr), k % 16))
    return dict(out)
