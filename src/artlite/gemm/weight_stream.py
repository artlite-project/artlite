"""A weight stream of a GemmQd: the tiles of one format that every pass reads, on their way from the shim through the
column's memtile (``Dataflow``'s walks) to its dequantizing core, which writes their k-tiles as D objects for the MAC
cores. ``WeightStream`` holds what a stream has of its own on that core: its kernels (their source rendered for its
geometry, under its prefix), its buffers and its FIFOs; ``StreamCore`` is the stream inside the core's program, whose
loops over K chunks, super-blocks and k-tiles the operators (``gemm_qd``, ``moe.expert_gemm``) put together.

A GEMM has one stream, or two where its gate / up blocks have two tile formats (``Geometry.up``): the pass's gate rows,
then its up rows, each over the whole K or, where the A strip is not resident, a K chunk at a time in turn
(``Dataflow.turns``). The two streams share a shim channel (packets of the ids ``STREAM_IDS``) and take a channel of the
memtile each."""

import itertools
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from ml_dtypes import bfloat16

from ..array.model import MemType
from ..formats import FORMATS, KT, kernel_template, slot
from ..formats.common import DqKernels, table_copies, table_type
from ..iron import Buffer, Kernel, ObjectFifo, ObjectFifoHandle
from ..iron.controlflow import range_
from ..iron.device import Tile
from ..iron.recorder import Val
from ..iron.types import array
from ..operators import templating
from ..operators.design import COLS
from . import design_parts as DP
from .dataflow import Dataflow
from .geometry import Geometry
from .pacing import Input

_DQ = kernel_template(templating.source("artlite/gemm/gemm_dq.cc.jinja"))  # (with the slots' fragments)
STREAM_IDS = (3, 2)  # the stream ids of a GEMM's two weight streams on their one shim channel
KERNELS = ("hdr", "sb", "dq", "chunk", "qt")  # a stream's kernels (``DqKernels``), those it has, in the workers' arguments


def d_type(geo: Geometry) -> MemType:
    """A D object: a k-tile's ``nm`` rows as bfp16ebs8 panels."""
    return array((geo.nm * KT * 9 // 8,), np.uint8)


def dq_source(geo: Geometry, p: str, *, dq_core: bool, kts: int = 1) -> str:
    """The dequantizing kernels (``extern "C"`` functions) of a geometry's weights under the prefix p; dq_core: GemmQd's
    (GemmQ dequantizes on its MAC cores, ``kts`` k-tiles a call: ``geometry.L1Plan``)."""
    variables: dict[str, object] = {"p": p, "fmt": geo.fmt, "nsb": geo.nsb, "R": geo.R, "tiles": geo.tiles,
                                    "TR": geo.TR, "tq": geo.tq, "us": geo.us, "k": KT, "ablate": geo.ablate,
                                    "planar": geo.planar, "dqb": dq_core, "kts": kts}
    if dq_core:
        variables |= {"nd": geo.n, "n_mac": geo.nm, "halves": geo.dq_halves, "hu": geo.hdr_units,
                      "planes": FORMATS[geo.fmt].planes, "hp0": geo.hdr_plane0,
                      "hs": geo.hdr_slot_words, **slot(geo.fmt).qd_template_vars(geo)}
    else:
        variables |= {"nd": geo.n, "n_mac": geo.n, "halves": 1}
    return _DQ.render(**variables)


@dataclass(frozen=True)
class WeightStream:
    """A stream (module docstring) of the geometry's weights: ``p`` its kernels' prefix; ``tag`` tells its buffers' and
    FIFOs' names from those of the GEMM's other stream; ``states``: the header slots and scale workspaces its core holds
    (an expert's down: one per half)."""

    geo: Geometry
    p: str
    tag: str = ""
    states: int = 1

    @cached_property
    def flow(self) -> Dataflow:
        return Dataflow.make(self.geo)

    def source(self) -> str:
        """The stream's kernels."""
        return dq_source(self.geo, self.p, dq_core=True)

    # ------------------------------------------------------------------
    # The core's memory
    # ------------------------------------------------------------------

    @staticmethod
    def scratch(geo: Geometry, tag: str = "", states: int = 1) -> dict[str, tuple[int, int]]:
        """(count, bytes) of a stream's buffers besides its weight objects (``Slot.qd_scratch``), by role: the name and the
        stream's tag."""
        return {key + tag: (states if key in ("ws", "hb") else n, b) for key, (n, b) in slot(geo.fmt).qd_scratch(geo).items()}

    def _bf16(self, key: str) -> MemType:
        return array((self.scratch(self.geo)[key][1] // 2,), bfloat16)

    @cached_property
    def types(self) -> dict[str, MemType]:
        """The types of the core's weight objects, scale workspace and header slots, by their roles (``scratch``)."""
        return {"B": array((self.flow.b_l1,), np.int32), "ws": self._bf16("ws"), "hb": self._bf16("hb")}

    @cached_property
    def kernels(self) -> DqKernels:
        t = self.types
        return slot(self.geo.fmt).qd_kernels(self.geo, lambda name, args: Kernel(f"{self.p}_{name}", args),
                                             B_l1_ty=t["B"], ws_ty=t["ws"], hb_ty=t["hb"], D_ty=d_type(self.geo))

    @cached_property
    def _named(self) -> list[tuple[str, Kernel]]:
        return [(n, k) for n in KERNELS if (k := getattr(self.kernels, n)) is not None]

    # ------------------------------------------------------------------
    # The design
    # ------------------------------------------------------------------

    def fifos(self, name: str, *, depth: int, packet: int = 0, channel: int | None = None
              ) -> tuple[list[ObjectFifo], list[ObjectFifo]]:
        """Per column the stream's fill into the memtile (``<name>_<c>``; ``w_res``: a pass's weights, one deep, sent once
        per token chunk), forwarded to the core (``<name>1_<c>``, ``depth`` objects) in the k-tile objects' order.
        packet: the fill's packets have this id; channel: the memtile's S2MM channel it takes."""
        df, name = self.flow, name + self.tag
        l2_ty, l1_ty = (array((n,), np.int32) for n in (df.b_obj, df.b_l1))
        how = {"packet": packet} if packet else {}
        port = {} if channel is None else {"channel": channel}
        l3 = [ObjectFifo(l2_ty, name=f"{name}_{c}", depth=1 if df.geo.w_res else 2, from_stream_per_cons=df.b_wdims, **how)
              for c in range(COLS)]
        l1 = [l3[c].cons(**port).forward(obj_type=l1_ty, name=f"{name}1_{c}", depth=depth, tile=Tile(c, 1),
                                         to_stream=df.b_rdims, repeat_count=df.b_repeat if df.b_repeat > 1 else None)
              for c in range(COLS)]
        return l3, l1

    def arguments(self, name: str, c: int) -> list[Kernel | Buffer]:
        """Column c's worker arguments of the stream after its weights' FIFO: its kernels, its buffers
        (``<name>_<role>_<c>``; a second state's role: + "1")."""
        dk, t = self.kernels, self.types
        out: list[Kernel | Buffer] = [k for _, k in self._named]
        for s in range(self.states):
            out += [Buffer(t[key], name=f"{name}_{key}{self.tag}{s or ''}_{c}") for key in ("ws", "hb")]
        if dk.ex_ty is not None:
            out.append(Buffer(dk.ex_ty, name=f"{name}_ex{self.tag}_{c}", initial_value=dk.ex_init))
        if dk.table is not None:  # (a lookup table's two copies, in two regions: ``gemm_qd.place_around``)
            out += [Buffer(table_type(copy), name=f"{name}_{key}{self.tag}_{c}", initial_value=copy)
                    for key, copy in zip(("tab", "tabb"), table_copies(dk.table), strict=True)]
        return out

    @property
    def n_arguments(self) -> int:
        """How many ``arguments`` there are."""
        dk = self.kernels
        return len(self._named) + 2 * self.states + (dk.ex_ty is not None) + 2 * (dk.table is not None)

    def core(self, b: Input, d: ObjectFifoHandle, args: Sequence[Kernel | Buffer]) -> "StreamCore":
        """The stream in its core's program: ``b`` its weights' consumer, ``d`` the D objects' producer, ``args`` its
        ``arguments``."""
        at, n = len(self._named), 2 * self.states
        named = dict(zip((name for name, _ in self._named), args))
        states = args[at:at + n]
        return StreamCore(self, b, d, named, list(zip(states[::2], states[1::2])), tuple(args[at + n:]))


def split_arguments[T](streams: Sequence[WeightStream], args: Sequence[T]) -> list[list[T]]:
    """A worker's arguments of its ``streams`` in turn (each its weights' FIFO, then its ``arguments``) as a list each."""
    at = [0, *itertools.accumulate(1 + w.n_arguments for w in streams)]
    assert at[-1] == len(args), (at, len(args))
    return [list(args[i:j]) for i, j in itertools.pairwise(at)]


@dataclass(frozen=True)
class StreamCore:
    """A ``WeightStream`` in its core's program: ``kernels`` by name, ``states`` its (scale workspace, header slots),
    ``extra`` the dequant's last arguments. The methods emit the loops of a part of a pass."""

    stream: WeightStream
    b: Input
    d: ObjectFifoHandle
    kernels: dict[str, Kernel]
    states: list[tuple[Buffer, Buffer]]
    extra: tuple[Buffer, ...]

    def header(self, unit: int, s: int = 0) -> None:
        """A header unit, one k-tile slot per weight object, into state s."""
        dk, (ws, hb) = self.stream.kernels, self.states[s]
        for kt in range_(4):
            b = self.b.acquire(1)
            self.kernels["hdr"](b, hb if dk.collect else ws, *([unit] if dk.unit else []), kt)
            self.b.release(1)

    def headers(self) -> None:
        """A K chunk's header units, in turn for every state (``moe.expert_gemm``'s order of the halves)."""
        for unit in range(self.stream.geo.hdr_units):
            for s in range(len(self.states)):
                self.header(unit, s)

    def shared_header(self, s: int = 0) -> None:
        """The header unit of a tile that the pass's row tiles share (``Geometry.shared_tiles``) into state s, its records
        moved to super-block 0's rows."""
        assert self.stream.geo.hdr_units == 1
        self.header(0, s)
        self.kernels["qt"](self.states[s][1])

    def expand(self) -> None:
        """What the format computes once per K chunk from its header (Q6_K: d of the rows)."""
        if "chunk" in self.kernels:
            for ws, hb in self.states:
                self.kernels["chunk"](hb, ws)

    def super_block(self, sb: Val | int, s: int = 0, *, kts: Iterable[int] | None = None,
                    q: Val | None = None) -> None:
        """Super-block sb's k-tiles (kts: these alone, by constants) into D objects, from state s's scales (q: the K chunk in
        the header unit's group, ``Geometry.hg``)."""
        ws, hb = self.states[s]
        sbk = self.kernels.get("sb")
        if self.stream.kernels.units:  # (one weight object: the super-block's unit)
            b = self.b.acquire(1)
            if sbk is not None:
                sbk(b, ws, hb, sb)
            for kt in range_(4) if kts is None else kts:
                self._k_tile(b, ws, sb, kt)
            self.b.release(1)
            return
        if sbk is not None:  # (the super-block's records, just before its k-tiles)
            sbk(hb, ws, sb, *([] if q is None else [q]))
        if kts is None:
            for kt in range_(4):
                b = self.b.acquire(1)
                self._k_tile(b, ws, sb, kt)
                self.b.release(1)
            return
        mine = set(kts)
        for kt in range(4):  # (the others' weight objects taken, not read)
            b = self.b.acquire(1)
            if kt in mine:
                self._k_tile(b, ws, sb, kt)
            self.b.release(1)

    def _k_tile(self, b: Val, ws: Buffer, sb: Val | int, kt: Val | int) -> None:
        n = self.stream.geo.dq_halves  # (halves: the k-tile's rows as two D objects)
        for h in range(n):
            d = self.d.acquire(1)
            self.kernels["dq"](b, ws, d, sb, kt, *([h] if n > 1 else []), *self.extra)
            self.d.release(1)

    def chunk(self, sbs: Iterator[Val], *, tail: bool = False) -> None:
        """A K chunk: its header, then the super-blocks sbs of every state (tail: a ``Region.qt`` input's last chunk, whose
        header records move to super-block 0's rows)."""
        self.headers()
        if tail and "qt" in self.kernels:
            self.kernels["qt"](self.states[0][1])
        self.expand()
        for sb in sbs:
            for s in range(len(self.states)):
                self.super_block(sb, s)

    def sweep(self, turns: int = 1) -> None:
        """A pass's tiles over the whole K, or over one of its ``turns`` parts of whole K chunks."""
        g = self.stream.geo
        assert turns == 1 or g.hg == 1 and not g.tail and g.n_full % turns == 0, "a turn: whole K chunks"
        if g.hg > 1:  # (a header unit per group of K chunks, then its chunks: runs of groups of as many)
            for _ in range_(g.n_kc // g.kc_group):
                for chunks, units in g.hdr_runs:
                    for _ in range_(units):
                        self.header(0)
                        for q in range_(chunks):
                            for sb in range_(g.nsb):
                                self.super_block(sb, q=q)
            return
        qt = "qt" in self.kernels
        for sbs in DP.k_chunks(g.n_full // turns, g.nsb, tail=0 if qt else g.tail):
            self.chunk(sbs)
        if qt and g.tail:
            self.chunk(range_(g.tail), tail=True)
