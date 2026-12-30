"""Loops and branches of a core's function."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterator

from ..array import model as M
from .recorder import Val, core, operand


def range_(start: Val | int, stop: Val | int | None = None, step: int = 1, *, unroll: bool = True,
           hardware: bool = False) -> Iterator[Val]:
    """A loop over ``range(start, stop, step)`` (a generator: the body of the Python loop over it is the loop's body);
    yields its variable. ``unroll=False``: it stays rolled; ``hardware``: a zero-overhead loop although it calls nothing
    (``model.For``)."""
    if stop is None:
        start, stop = 0, start
    rec = core()
    bounds = [operand(x) for x in (start, stop, step)]
    var = rec.value()
    stmt = M.For(var.ref, *bounds, [], unroll, hardware)
    rec.emit(stmt)
    with rec.into(stmt.body):
        yield var


def forever_() -> Iterator[None]:
    """A loop that never ends (a generator, as ``range_``)."""
    rec = core()
    stmt = M.Forever([])
    rec.emit(stmt)
    with rec.into(stmt.body):
        yield None


@contextlib.contextmanager
def if_(condition: Val) -> Generator[M.If]:
    """``with if_(value):`` a branch; ``with else_(branch):`` its other side."""
    if not isinstance(condition, Val):
        raise TypeError(f"a branch on {condition!r}, which is no value of the core")
    rec = core()
    stmt = M.If(condition.ref, [])
    rec.emit(stmt)
    with rec.into(stmt.then):
        yield stmt


@contextlib.contextmanager
def else_(branch: M.If) -> Generator[None]:
    with core().into(branch.orelse):
        yield
