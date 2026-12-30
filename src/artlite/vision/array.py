"""The static array design that the vision and DiT overlays share (``ArrayDesign``: ``vision.design.VisionDesign``,
``dit.design.DitDesign``), compiled once and run by host-built transactions:
- column c's memtile: a heap buffer over its tensors; shim c MM2S 0 -> memtile c S2MM 4 (fills) and memtile c MM2S 4
  -> shim c S2MM 0 (drains); memtile c MM2S 5 looped back to its S2MM 5, a static landing chain without locks (the
  gate);
- core (c, r): A from memtile c MM2S r, its outputs to memtile c S2MM r, the B stream of row r (shim ``B_SHIM[r]``
  MM2S 1, broadcast to the row's 8 cores), its MM2S 1 into its own TileControl (code pages: ``paging.loop_flow``), and a
  worker that runs the overlay's main (``<prefix>_main``) on its pinned L1 buffers;
- the runtime sequence, a probe (never run: the transactions are built on the host) whose awaited tasks make the array
  builder route the memtiles' task-complete tokens; ``check_endpoints`` checks the shim channels.

A design gives its core program, its pinned buffers and each core's locks and DMA chains (``core_dma``); its device
links the code pages with ``link_pages``."""

from abc import abstractmethod
from collections.abc import Mapping
from types import ModuleType
from typing import ClassVar

import numpy as np
from ml_dtypes import bfloat16

from .. import txn
from ..array.model import MemType, Module
from ..build_dir import Build
from ..iron import S2MM, Bd, Buffer, DmaChannel, Flow, Kernel, Program, Runtime, RuntimeData, TileDma, Worker
from ..iron.device import Tile
from ..iron.taplib import TensorAccessPattern as TAP
from ..iron.types import array
from ..operators import paging
from ..operators.base import ArgDirection, ArgSpec, ArtcOperator
from ..operators.design import COLS, ROWS

STACK = 1280  # (a core's stack; the DiT core's group-norm prologue, K_GNA, needs ~1.2 KB)
B_SHIM = (0, 2, 4, 6)  # (the shim columns of the rows' B streams)


def link_pages(build: Build, *, prefix: str, pages: Mapping[object, tuple[str, ...]],
               calls: Mapping[str, tuple[str, ...]] | None = None, state: int, wake: int) -> paging.Pager:
    """The code pages (``pages``: name -> entry points, the first called from the main loop ``<prefix>_run``; ``calls``:
    other callers' callees) of the compiled design ``build``, the same on every core; state: the L1 address of
    the pager's state words, wake: its core lock."""
    return paging.link(build, pages=pages, pager=f"{prefix}_pg_self",
                       calls={f"{prefix}_run": tuple(e[0] for e in pages.values())} | dict(calls or {}),
                       roots=(f"{prefix}_main",), stack=STACK,
                       cores=[(c, r + 2) for c in range(COLS) for r in range(ROWS)], state=state, wake=wake)


class ArrayDesign(ArtcOperator):
    """The static design (module docstring)."""

    ENDPOINTS: ClassVar[dict[str, tuple[int, int]]] = {"D": (txn.MM2S, 0), "B": (txn.MM2S, 1), "O": (txn.S2MM, 0)}
    CORE: ClassVar[ModuleType]  # (the core program: its prefix ``P`` and ``source(win=)``)
    PREFIX: ClassVar[str]  # (of the buffers', flows' and locks' names)
    HEAP: ClassVar[int]  # (memtile bytes of the heap buffer, the probe's tasks; the gate's landing words are at HEAP)
    GATE_WORDS: ClassVar[int]  # (the words of a gate BD)
    GATE_BD: ClassVar[int]
    PROBE_A: ClassVar[bool]  # (the probe awaits a task on the A channels too)
    L1_BUFS: ClassVar[tuple[tuple[str, int, int], ...]]  # (per core: (name, bytes, L1 address), the main's arguments)

    def __init__(self, *, win: str = "") -> None:
        """win: a region of the core program between event0 / event1 (counter windows: its ``WINS``)."""
        super().__init__()
        self.win = win

    def get_kernel_src(self) -> str:
        return self.CORE.source(win=self.win)

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec(ArgDirection.IN, (4096,), bfloat16), ArgSpec(ArgDirection.OUT, (4096,), bfloat16)]

    @abstractmethod
    def core_dma(self, c: int, r: int, t: Tile, bufs: dict[str, Buffer], a: Flow, b: Flow, o: Flow) -> TileDma:
        """Core (c, r)'s locks and DMA chains on tile t: its buffers ``bufs`` (by ``L1_BUFS``' names), its A, B and
        output flows."""

    def get_design(self) -> Module:
        i32 = np.int32
        p, heap_bytes = self.PREFIX, self.HEAP

        def ty(n: int) -> MemType:
            return array((n // 4,), i32)
        k_main = Kernel(f"{self.CORE.P}_main", [ty(n) for _, n, _ in self.L1_BUFS])
        mems = [Tile(c, 1) for c in range(COLS)]
        shims = [Tile(c, 0) for c in range(COLS)]
        cores = [[Tile(c, r + 2) for r in range(ROWS)] for c in range(COLS)]
        heap = [Buffer(type=ty(heap_bytes), tile=mems[c], name=f"{p}_heap_{c}", address=0) for c in range(COLS)]
        d_in = [Flow(shims[c], mems[c], src_channel=0, dst_channel=4, name=f"{p}_din{c}") for c in range(COLS)]
        d_out = [Flow(mems[c], shims[c], src_channel=4, dst_channel=0, name=f"{p}_dout{c}") for c in range(COLS)]
        b = [Flow(shims[B_SHIM[r]], [cores[c][r] for c in range(COLS)], src_channel=1, name=f"{p}_b{r}")
             for r in range(ROWS)]
        a = {(c, r): Flow(mems[c], cores[c][r], src_channel=r, dst_channel=0, name=f"{p}_a{c}_{r}")
             for c in range(COLS) for r in range(ROWS)}
        o = {(c, r): Flow(cores[c][r], mems[c], src_channel=0, dst_channel=r, name=f"{p}_o{c}_{r}")
             for c in range(COLS) for r in range(ROWS)}
        gate = [Flow(mems[c], mems[c], src_channel=5, dst_channel=5, name=f"{p}_gate{c}") for c in range(COLS)]
        loops = [paging.loop_flow(cores[c][r]) for c in range(COLS) for r in range(ROWS)]
        flows = d_in + d_out + b + list(a.values()) + list(o.values()) + gate + loops
        dmas, workers = [], []
        for c in range(COLS):  # (the gate's words land in a scratch buffer: a static chain, no locks)
            gs = Buffer(type=ty(64), tile=mems[c], name=f"{p}_gs_{c}", address=heap_bytes)
            dmas.append(TileDma(mems[c], [DmaChannel(S2MM, 5, [
                Bd(gs, tap=TAP((16,), 0, [self.GATE_WORDS], [1]), bd_id=self.GATE_BD)])]))
        for c in range(COLS):
            for r in range(ROWS):
                t = cores[c][r]
                bufs = {n: Buffer(type=ty(sz), tile=t, name=f"{p}_{n}_{c}_{r}", address=at)
                        for n, sz, at in self.L1_BUFS}
                dmas.append(self.core_dma(c, r, t, bufs, a[c, r], b[r], o[c, r]))

                def core_fn(*args: Buffer | Kernel) -> None:
                    main = args[-1]
                    assert isinstance(main, Kernel)
                    main(*args[:-1])
                workers.append(Worker(core_fn, [*(bufs[n] for n, _, _ in self.L1_BUFS), k_main], tile=t,
                                      stack_size=STACK, while_true=False))
        ty_arg = array((4096,), bfloat16)

        def seq(X: RuntimeData, Y: RuntimeData) -> None:
            # (the probe: awaited tasks on the memtile channels the transactions await; never run)
            tasks = []
            for c in range(COLS):
                eps = [d_in[c].endpoint(mems[c]), d_out[c].endpoint(mems[c])] + \
                    [o[c, r].endpoint(mems[c]) for r in range(ROWS)]
                if self.PROBE_A:
                    eps += [a[c, r].endpoint(mems[c]) for r in range(ROWS)]
                for ep in eps:
                    task = ep.task(Bd(heap[c], tap=TAP((heap_bytes // 4,), 0, [256], [1])), wait=True)
                    task.start()
                    tasks.append(task)
                d_in[c].fill(X, tap=TAP((4096,), 0, [1, 1, 1, 512], [0, 0, 0, 1]))
                d_out[c].drain(Y, tap=TAP((4096,), 0, [1, 1, 1, 512], [0, 0, 0, 1]), wait=True)
            for r in range(ROWS):
                b[r].fill(X, tap=TAP((4096,), 0, [1, 1, 1, 512], [0, 0, 0, 1]))
            for task in tasks:
                task.await_()
                task.free()
        rt = Runtime(seq, [ty_arg, ty_arg])
        for f in flows:
            rt.add_flow(f)
        for d in dmas:
            rt.add_tile_dma(d)
        return Program(rt, workers=workers).resolve_program()

    def check_endpoints(self, insts: np.ndarray) -> None:
        """The probe's memtile token controllers are ``txn.MEM_CONTROLLER_ID`` (the transactions assume it)."""
        for name, f in txn.decode(insts):
            if name == "maskwrite32" and f["mask"] in (0x1F00, 0xFF00) and (f["addr"] >> 20) & 31 == 1:
                assert (f["value"] >> 8) & 0xFF == txn.MEM_CONTROLLER_ID, f
