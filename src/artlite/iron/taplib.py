"""``TensorAccessPattern``: a strided walk of a tensor, which a DMA transfer follows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import override


def _zero_leading_unit_strides(sizes: Sequence[int], strides: Sequence[int], start: int = 0) -> list[int]:
    """``strides`` with 0 for every leading dimension of size 1 (the last one excepted): one form per walk."""
    strides = list(strides)
    for i in range(start, len(sizes) - 1):
        if sizes[i] != 1:
            break
        strides[i] = 0
    return strides


class TensorAccessPattern:
    """The elements of a tensor of shape ``tensor_dims`` from ``offset`` on, in the order of ``sizes`` and ``strides``
    (elements), outermost first; ``padding``: the (before, after) zeros a memory tile's DMA adds to each dimension."""

    def __init__(self, tensor_dims: Sequence[int], offset: int, sizes: Sequence[int], strides: Sequence[int],
                 padding: tuple[tuple[int, int], ...] | None = None) -> None:
        dims, sizes, strides = [int(d) for d in tensor_dims], [int(s) for s in sizes], [int(s) for s in strides]
        if not sizes or len(strides) != len(sizes) or min(sizes) < 1 or min(strides) < 0:
            raise ValueError(f"not an access pattern: sizes {sizes}, strides {strides}")
        if not dims or min(dims) < 1 or not 0 <= offset < math.prod(dims):
            raise ValueError(f"offset {offset} outside a tensor of shape {dims}")
        self.tensor_dims = tuple(dims)
        self.offset = int(offset)
        self.sizes = tuple(sizes)
        self.strides = tuple(_zero_leading_unit_strides(sizes, strides))
        self.padding = padding

    @classmethod
    def full(cls, tensor_dims: Sequence[int]) -> TensorAccessPattern:
        """All of a tensor, in order."""
        strides = [math.prod(tensor_dims[i + 1:]) for i in range(len(tensor_dims))]
        return cls(tensor_dims, 0, tensor_dims, strides)

    @property
    def rank(self) -> int:
        return len(self.sizes)

    @property
    def transformation_dims(self) -> tuple[tuple[int, int], ...]:
        return tuple(zip(self.sizes, self.strides))

    @property
    def padded_sizes(self) -> tuple[int, ...]:
        if self.padding is None:
            return self.sizes
        return tuple(b + s + a for (b, a), s in zip(self.padding, self.sizes))

    def pad(self, padding: Sequence[Sequence[int]]) -> TensorAccessPattern:
        pads = tuple((int(b), int(a)) for b, a in padding)
        if self.padding is not None or len(pads) != self.rank or min(min(p) for p in pads) < 0:
            raise ValueError(f"padding {pads} of a pattern of rank {self.rank}")
        if not any(b or a for b, a in pads):
            return self
        return TensorAccessPattern(self.tensor_dims, self.offset, self.sizes, self.strides, pads)

    @override
    def __repr__(self) -> str:
        pad = "" if self.padding is None else f", padding={self.padding}"
        return (f"TensorAccessPattern({self.tensor_dims}, {self.offset}, {list(self.sizes)}, "
                f"{list(self.strides)}{pad})")


def shim_dims(tap: TensorAccessPattern) -> tuple[int, list[int], list[int]]:
    """A shim BD's (offset, sizes, strides) of ``tap``: four dimensions, a repeat (leading stride 0) kept outermost."""
    if tap.padding is not None:
        raise ValueError("a shim DMA cannot pad")
    if tap.rank > 4:
        raise NotImplementedError(f"a shim walk of {tap.rank} dimensions (coalescing)")
    sizes, strides = list(tap.sizes), list(tap.strides)
    at = int(tap.rank > 1 and strides[0] == 0 and sizes[0] != 1)
    fill = 4 - tap.rank
    sizes[at:at] = [1] * fill
    strides[at:at] = [0] * fill
    return tap.offset, sizes, _zero_leading_unit_strides(sizes, strides, start=at)
