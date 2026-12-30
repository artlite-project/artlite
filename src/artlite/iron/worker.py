"""``Worker``: a core's function and what it uses."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

from .device import Tile
from .objectfifo import ObjectFifo, ObjectFifoHandle
from .resources import Buffer


def flatten(args: Sequence[object]) -> Iterator[object]:
    """The leaves of nested lists and tuples."""
    for arg in args:
        if isinstance(arg, list | tuple):
            yield from flatten(arg)
        else:
            yield arg


class Worker:
    """The core ``tile`` runs ``core_fn(*fn_args)``, for ever unless ``while_true`` is False (a function that loops itself,
    or a core that sleeps after it). ``fn_args``: FIFO handles, buffers, kernels, parameters, plain values, and lists of
    them; what the function uses is among them."""

    def __init__(self, core_fn: Callable[..., None], fn_args: Sequence[object] = (), *, tile: Tile,
                 while_true: bool = True, stack_size: int = 1024) -> None:
        self.core_fn = core_fn
        self.fn_args = fn_args
        self.args = list(flatten(fn_args))
        self.tile = tile
        self.while_true = while_true
        self.stack_size = stack_size
        for arg in self.args:
            if isinstance(arg, ObjectFifoHandle):
                arg.endpoint = self
            elif isinstance(arg, Buffer):
                if arg.tile is None:
                    arg.tile, arg.owner = tile, self
                elif arg.owner not in (None, self):
                    raise ValueError(f"buffer {arg.name}: two workers take it, so it needs a tile")
            elif isinstance(arg, ObjectFifo):
                raise TypeError(f"{arg.name}: a worker takes a FIFO's handle (prod() or cons())")
