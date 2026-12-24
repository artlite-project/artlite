"""The buffer arguments of a program (``ArgSpec``): what operators declare and the runtime allocates and checks."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import DTypeLike


class ArgDirection(StrEnum):
    IN = "in"
    OUT = "out"


class _ArgSpec(NamedTuple):
    direction: ArgDirection
    shape: tuple[int, ...]
    dtype: np.dtype
    heads: int
    pitch: int
    bound: bool


class ArgSpec(_ArgSpec):
    """Describes one buffer argument for an RTC operator.

    The ``shape`` is the *logical* shape used for allocation sizing.
    At dispatch time only the total element count (``math.prod(shape)``)
    and ``dtype`` (any numpy dtype-like, kept as ``np.dtype``) are validated —
    callers may pass arrays with any shape as long as size and dtype match.

    A library's run may pass a smaller buffer or another layout where the argument says so (``fused.Library.items``):
    ``bound``, it is sized for the most positions a library supports (a prefill's ``positions_bound``), and a run passes
    the positions its parameters reach; ``heads`` > 1, it holds that many blocks ``pitch`` bytes apart (the KV heads of
    a cache sized for those positions), which a run places at the pitch of its buffer.
    """

    __slots__ = ()

    def __new__(cls, direction: ArgDirection | str, shape: tuple[int, ...], dtype: DTypeLike, *, heads: int = 1,
                pitch: int = 0, bound: bool = False) -> Self:
        return super().__new__(cls, direction, shape, np.dtype(dtype), heads, pitch, bound)

    def __getnewargs_ex__(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """(for ``pickle`` and ``copy``: an operator goes pickled to the processes that render)"""
        return self[:3], {"heads": self.heads, "pitch": self.pitch, "bound": self.bound}

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize
