"""The recorder of a core's function: its values, statements and blocks.

A core's function runs once; every operation it makes (a kernel call, a FIFO's acquire, a loop, an i32 operation, a
parameter's read) appends one statement of the model to the current block. A value is a ``Val``, the name of a
statement's result, numbered in order of definition per core; a constant is a plain int.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections import Counter
from collections.abc import Generator
from typing import TYPE_CHECKING, NoReturn, override

import numpy as np

from ..array import model as M

if TYPE_CHECKING:
    from .objectfifo import ObjectFifoHandle


class Val:
    """A core's i32 value (or an object of a FIFO): the result ``ref`` ("%n") of a recorded statement. ``//``: by a power
    of two, rounded down. What Python itself would have to know (a truth value, an index, ``==``) raises: ``arith.eq``,
    ``controlflow.if_``."""

    __slots__ = ("ref",)
    __hash__ = object.__hash__

    def __init__(self, ref: str) -> None:
        self.ref = ref

    def __add__(self, other: Val | int) -> Val:
        return self if is_int(other, 0) else let("add", self, other)

    __radd__ = __add__

    def __sub__(self, other: Val | int) -> Val:
        return self if is_int(other, 0) else let("sub", self, other)

    def __rsub__(self, other: int) -> Val:
        return let("sub", other, self)

    def __mul__(self, other: Val | int) -> Val:
        return self if is_int(other, 1) else let("mul", self, other)

    __rmul__ = __mul__

    def __floordiv__(self, other: int) -> Val:
        if other <= 0 or other & (other - 1):
            raise NotImplementedError(f"a core's division by {other}: not a power of two")
        return self >> other.bit_length() - 1

    def __rshift__(self, other: int) -> Val:
        """The arithmetic shift."""
        return self if is_int(other, 0) else let("shr", self, other)

    def __and__(self, other: Val | int) -> Val:
        return let("and", self, other)

    __rand__ = __and__

    def __lt__(self, other: Val | int) -> Val:
        return let("lt", self, other)

    def __le__(self, other: Val | int) -> Val:
        return let("le", self, other)

    def __gt__(self, other: Val | int) -> Val:
        return let("gt", self, other)

    def __ge__(self, other: Val | int) -> Val:
        return let("ge", self, other)

    @override
    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        raise TypeError("a core's value is not known here: arith.eq")

    def __bool__(self) -> NoReturn:
        raise TypeError("a core's value is not known here: controlflow.if_")

    def __index__(self) -> NoReturn:
        raise TypeError("a core's value is not known here")


def is_int(x: Val | int, value: int) -> bool:
    return isinstance(x, int) and x == value


def operand(x: object) -> int | str:
    """``x`` as a statement's operand: a constant, a value's name or a buffer's "@name"."""
    if isinstance(x, int | np.integer):
        return int(x)
    ref = getattr(x, "ref", None)
    if isinstance(ref, str):
        return ref
    raise TypeError(f"not an operand of a core's statement: {x!r}")


class Core:
    """The statements of one core's body."""

    def __init__(self) -> None:
        self.body: list[M.Statement] = []
        self.block = self.body
        self.values = 0
        self.held: Counter[ObjectFifoHandle] = Counter()  # the most objects the core holds of an end (0: it only releases)

    def value(self) -> Val:
        self.values += 1
        return Val(f"%{self.values}")

    def emit(self, stmt: M.Statement) -> None:
        self.block.append(stmt)

    @contextlib.contextmanager
    def into(self, block: list[M.Statement]) -> Generator[None]:
        outer, self.block = self.block, block
        try:
            yield
        finally:
            self.block = outer


_core: contextvars.ContextVar[Core | None] = contextvars.ContextVar("core", default=None)  # (per thread)


def core() -> Core:
    if (rec := _core.get()) is None:
        raise RuntimeError("an operation of a core outside a core's function")
    return rec


@contextlib.contextmanager
def recording(rec: Core) -> Generator[Core]:
    token = _core.set(rec)
    try:
        yield rec
    finally:
        _core.reset(token)


def let(op: str, *args: object) -> Val:
    """A statement ``var = op(args)`` (``array.cores.OPERATIONS``, "load")."""
    rec = core()
    ops = [operand(a) for a in args]
    var = rec.value()
    rec.emit(M.Let(var.ref, op, ops))
    return var
