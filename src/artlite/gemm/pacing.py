"""Pacing: the PACE word, and the paced cores' idle (``GemmQOperator(pace=)``, ``GemmQdOperator(pace=)``).

Some laptops' power delivery asserts PROCHOT while the array runs MMULs and streams weights at a prefill GEMM's rate (a
Krackan Point laptop: every Q4_K GEMM item, on any power source, within about a millisecond; the whole SoC then runs
at its lowest clocks, the GEMMs 2.3x slower). A paced design reads the scratchpad parameter ``PACE`` (a level per
class, ``PACE_BITS`` each) on the cores that set its rate (``pace_cores``): before each acquire of its input the core
idles ``PACE_IDLE[level]`` sixteenths of the cycles it worked since the previous acquire returned (the tile's timer),
and the array follows it through its FIFOs: duty 1 .. 0.38, with every core's current and the weight stream's. Level 0
runs the unpaced code (``prefill.pace``: the levels a machine needs, by timing).

A class is a GEMM's role (``PACE_ROLES``: the prefill's ``gemm.WHICH`` values) and its tile kind (planar or not).
"""

from collections.abc import Callable
from typing import Literal, overload

from ..iron import Buffer, Kernel, ObjectFifoHandle, ScratchpadParameter, arith
from ..iron.controlflow import else_, if_
from ..iron.recorder import Val

PACE = "gq_pace"  # the scratchpad parameter of paced designs: PACE_BITS per class, class c at bit PACE_BITS c
PACE_BITS = 3
PACE_ROLES = ("qkv", "o", "gu", "down")  # a class per role and tile kind
PACE_CLASSES = tuple(f"{r}{k}" for r in PACE_ROLES for k in ("", ".planar"))  # class 2 i + planar
PACE_IDLE = (0, 2, 4, 6, 9, 13, 18, 26)  # sixteenths of its work a paced core idles per level: duty 1 .. 0.38
PACE_CAP = 1 << 16  # cycles: a longer interval between two acquires holds a pause (between dispatches), not work

# a paced core's ``pc``: the PACE parameter, its timestamp buffer, the kernels ``_pace0`` / ``_pace1``
type PaceArgs = tuple[ScratchpadParameter, Buffer, Kernel, Kernel]


def pace_class(which: str, planar_tiles: bool) -> int:
    """The pace class of a prefill GEMM of role ``which`` (``PACE_ROLES``) on planar tiles or not."""
    return 2 * PACE_ROLES.index(which) + int(planar_tiles)


def pace_word(levels: dict[int, int]) -> int:
    """The ``PACE`` parameter of the levels per class (0 .. len(PACE_IDLE) - 1)."""
    assert all(0 <= c < len(PACE_CLASSES) and 0 <= v < len(PACE_IDLE) for c, v in levels.items()), levels
    return sum(v << PACE_BITS * c for c, v in levels.items())


def pace_levels(word: int) -> dict[int, int]:
    """The nonzero levels per class of a ``PACE`` word."""
    m = (1 << PACE_BITS) - 1
    return {c: word >> PACE_BITS * c & m for c in range(len(PACE_CLASSES)) if word >> PACE_BITS * c & m}


class Paced:
    """A paced core's input FIFO (``pc``: the PACE parameter's handle, the core's timestamp buffer, the kernels
    ``_pace0`` / ``_pace1``) at a level: each acquire idles first (its level's share of the work since the core's previous
    one returned) and notes when it returned."""

    def __init__(self, h: ObjectFifoHandle, pc: PaceArgs, level: Val):
        self.h, self.level = h, level
        _, self.st, self.k0, self.k1 = pc

    @overload
    def acquire(self, n: Literal[1]) -> Val: ...

    @overload
    def acquire(self, n: int) -> list[Val]: ...

    def acquire(self, n: int) -> Val | list[Val]:
        self.k1(self.st, self.level)
        x = self.h.acquire(n)
        self.k0(self.st)
        return x

    def release(self, n: int) -> None:
        self.h.release(n)


type Input = ObjectFifoHandle | Paced  # a core's input FIFO in its item (``run_paced``)


def run_paced(pc: PaceArgs | None, cls: int | None, body: Callable[..., None], *inputs: ObjectFifoHandle) -> None:
    """A worker's item: ``body`` of its input FIFOs' handles; on the core ``pc`` is given to (``_pace_args``) in two
    copies, the one of the paced handles at a nonzero level of the class (level 0 runs the unpaced code: a branch per
    item)."""
    if pc is None:
        body(*inputs)
        return
    assert cls is not None, "a paced core of an unpaced design"
    level = (pc[0].read() >> PACE_BITS * cls) & ((1 << PACE_BITS) - 1)
    with if_(arith.ne(level, 0)) as branch:
        body(*(Paced(h, pc, level) for h in inputs))
    with else_(branch):
        body(*inputs)
