"""The ring variant's memory tiles (``AttnOperator(ring=)``): dedicated buffers and tasks in place of the forwards of
streams A and B."""

from typing import TYPE_CHECKING

from ml_dtypes import bfloat16

from ...iron import Bd, Buffer, Lock, ObjectFifo
from ...iron.device import Tile
from ...iron.flow import Task
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from .shape import Shape

if TYPE_CHECKING:
    from .attention import AttnOperator

MT_BYTES = 0x80000 - 8192  # a memory tile's for the ring variant's buffers


def mt_bytes(shape: Shape, *, ring: int, window: int, qb: int) -> int:
    """Bytes of a column's memory tile the ring variant takes: the held history and the ring (K and V), the pass's
    Q units and SEG, the output join's objects."""
    s = shape
    return ((ring + window + 1) * 3 * s.used + (2 * qb * s.qh * s.qp + 2) * s.unit + 2 * 4 * qb * s.nd * 72)


def ring_groups(shape: Shape, window: int, qb: int) -> int:
    """The most history groups (the chunk's first included) a ring variant's memory tiles hold beside its ring."""
    s = shape
    rest = (window + 1) * 3 * s.used + (2 * qb * s.qh * s.qp + 2) * s.unit + 2 * 4 * qb * s.nd * 72
    return (MT_BYTES - rest) // (3 * s.used)


class RingMemtile:
    """The memory tile of column ``c`` in the ring variant: buffers of its own (the held history and a ring of win + 1
    groups after it, the pass's Q units and SEG) between the shim's streams A and B and the cores', and the tasks the
    runtime sequence starts once per dispatch. A writes the history, then each pass's group into slot b % R (a group's K
    records only: the fills leave out the padding); it sends the history and the whole ring every pass (the cores skip the
    slots outside their window). B writes its history, then per pass the Q units and SEG, then the group's V, each object of
    two units re-laid in the order the cores read (a BD per object); it sends them in order. A slot is written again once
    the pass before the last that reads it ended (credits: 2). The tasks end with the dispatch's last pass."""

    def __init__(self, attn: "AttnOperator", c: int, *, a: tuple[ObjectFifo, ObjectFifo], b: tuple[ObjectFifo, ObjectFifo]):
        """``a``, ``b``: the streams' FIFOs (from the shim, to the cores)."""
        s, slots = attn.shape, attn.ring + attn.win + 1
        self.attn, self.tile = attn, Tile(c, 1)
        self.a_in, self.b_in = (f.cons(tile=self.tile) for f, _ in (a, b))
        self.a_out, self.b_out = (f.prod(tile=self.tile) for _, f in (a, b))
        self.ends = [self.a_in, self.a_out, self.b_in, self.b_out]
        self.n_qs = (2 * attn.qb * s.qh * s.qp + 2) * s.unit // 2  # (bf16 of a pass's Q units and SEG)

        def buffer(name: str, n: int) -> Buffer:
            return Buffer(array((n,), bfloat16), name=f"rg_{name}{c}", tile=self.tile)
        self.k, self.q, self.v = buffer("k", slots * s.used), buffer("q", self.n_qs), buffer("v", slots * s.used // 2)
        inits = {"k_ready": 0, "k_free": 2, "q_ready": 0, "q_free": 1, "q_mid": 0, "v_ready": 0, "v_free": 2, "v_mid": 0}
        self.locks = {n: Lock(self.tile, init=v, name=f"rg_{n}{c}") for n, v in inits.items()}

    def start(self) -> list[Task]:
        """Start the tasks (in the runtime sequence; the caller frees them after the drains)."""
        s, hold, passes, lock = self.attn.shape, self.attn.ring, self.attn.n_pass, self.locks
        slots, ring = hold + self.attn.win + 1, self.attn.win + 1
        ks, vs, ob = s.used, s.used // 2, s.unit  # (bf16 of a group's K, of its V, of an object of two units)
        per_group = vs // ob  # (V objects)

        def whole(buffer: Buffer, at: int, n: int) -> TensorAccessPattern:
            return TensorAccessPattern(buffer.type.shape, at, [n], [1])

        def relaid(buffer: Buffer, at: int) -> TensorAccessPattern:  # (an object [slice][d-block], in the cores' order)
            return TensorAccessPattern(buffer.type.shape, at, [4, s.nd // 2, 72], [72, 288, 1])

        def turns(n: int, name: str) -> list[dict[str, Lock]]:  # (of n BDs, the first takes the credit, the last gives it)
            free, mid, ready = (lock[f"{name}_{x}"] for x in ("free", "mid", "ready"))
            if n == 1:
                return [{"acquire": free, "release": ready}]
            return [{"acquire": free, "release": mid}, *({} for _ in range(n - 2)), {"acquire": mid, "release": ready}]

        q_bds = [Bd(self.q, tap=relaid(self.q, i * ob), **t) for i, t in enumerate(turns(self.n_qs // ob, "q"))]
        v_bds = [Bd(self.v, tap=relaid(self.v, hold * vs + i * ob), iteration=(ring, vs), **t)
                 for i, t in enumerate(turns(per_group, "v"))]
        tasks = [
            self.a_in.task(Bd(self.k, tap=whole(self.k, 0, hold * ks))),
            self.a_in.task(Bd(self.k, tap=whole(self.k, hold * ks, ks), acquire=lock["k_free"], release=lock["k_ready"],
                              iteration=(ring, ks)), runs=passes),
            self.a_out.task(Bd(self.k, tap=whole(self.k, 0, slots * ks), acquire=lock["k_ready"], release=lock["k_free"]),
                            runs=passes),
            self.b_in.task(Bd(self.v, tap=relaid(self.v, 0), iteration=(hold * per_group, ob)), runs=hold * per_group),
            self.b_in.task(*q_bds, *v_bds, runs=passes),
            self.b_out.task(Bd(self.q, tap=whole(self.q, 0, self.n_qs), acquire=lock["q_ready"], release=lock["q_free"]),
                            Bd(self.v, tap=whole(self.v, 0, slots * vs), acquire=lock["v_ready"], release=lock["v_free"]),
                            runs=passes)]
        for task in tasks:
            task.start()
        return tasks
