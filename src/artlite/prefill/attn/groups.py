"""``GroupAttnOperator``: the causal attention of a chunk of a model with two KV heads (``Shape.per`` 4: a KV head's 16
or 8 query heads on four columns) and 128 dims a head, a cache group at a time.

Four row blocks of 8 queries stay on a core through a pass: a token group of the column's 4 query heads (32 queries a
pass: a token group a core row), or two of its 2 heads (64 queries); every pass streams the cache groups from position 0
up to the pass's, 64 keys each. A KV head's groups come on two streams, each broadcast to its 16 cores (a core's two
input channels): a group is blocks (L1 objects) of 4608 B, the even ones on stream A, the odd ones on stream B, so both
carry the same bytes (K alone on one stream would bound a group by its bytes). With hi + lo K (``Shape.kp`` 2) they are
[K0 K1 K2 K3 V0 V1], a K block two records' hi and lo planes, a V block four records; with single K [K0 K1 V0 V1], a K
block four records too. The pass's Q units go ahead of its groups and its output gates behind them, split over the two
streams as well. One memtile walk serves every block: [plane or record or head 4][d-block 16] -> [d-block pair 8][4]
[d-block 2].

Per group (``groups.cc.jinja``; cycles: the loops' schedules):

- the scores of each K block (hi + lo: 356 cycles for 4 x 8 queries x 16 keys, single: 449 for 32 keys): four
  accumulator chains at a time from the rows' bias on, whose epilogue stores the softmax's terms, v = bf16(A) and
  g = A - v + h, where the vector slot is idle;
- P = 2^(v - 144) (g^2 + s^2) of the group's 32 tiles as bfp16 panels (166): 2^f of f = A - v in [-1/2, 1/2] is a
  square plus a constant up to a factor that o / l cancels (0.19% at most, 0.25% rms with the bf16 roundings), so that
  64 lanes keep two constants in registers; the row sums on the MMUL (64);
- o += P V over the group's two V blocks in one loop (609): o is read and written once per 64 keys.

A row's reference is its largest score of the pass's first K block, at A = 160; a score 80 or more above it (log2
units) moves it (``refer``: o, l and the group's earlier tiles rescaled, the K block computed again), so a row's P stay
within fp32 and its terms down to 2^-126 below 2^16 times its largest count. Scores of any size: a reference far away
(the sinks of MiniCPM5's last layers, up to 10^5) is found in two or three rounds. The keys after a query are masked in
the pass's last group only.

The operands: QS holds per pass and column [its heads' Q units | their gates], each [heads 0, 1 or 2, 3][token group 4]
[head 2][d-block 16], with 2 heads [head][token group 8][d-block 16] (a half of the heads is a prep core's:
``PrepOperator``, ``Shape.per`` 4), A the output as the O GEMM's panels. The design does not depend on T: with
``t_param`` the cores read the chunk's T from that scratchpad parameter, and the runtime sequence's middle is a periodic
region (``periodic``). A pass's fixed cost is its Q units and gates on the streams (~10 us of a pass's ~33 at position
0, where it has 1 .. 32 groups)."""

from collections.abc import Iterable

import numpy as np
from aie.dialects import arith
from aie.dialects.aiex import npu_write32
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    Program,
    Runtime,
    ScratchpadParameter,
    TaskGroup,
    Worker,
    sync_parameters,
)
from aie.iron.controlflow import forever_, range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from ...npu_regs import EVENT_LOCK_STALL, EVENT_MEMORY_STALL, window_counter_writes
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, div_i32, plus_i32, range32, steps, stream_walk
from ...operators.fused import repeat
from ...operators.kernel_source import kernel_prefix
from ...operators.l1_layout import REGION, pin_l1_buffers
from ...operators.util import Attr, mask64, regions
from .shape import P_FG, P_FO, Shape

_ATTN = templating.load("artlite/prefill/attn/groups.cc.jinja")

BLOCK = 4608  # bytes of a stream object: a block of a cache group, a core's Q units or gates of a pass
STACK = 2048
TOP, RAISE, BASE = 160, 240, 144  # A of a row's reference, of a score that moves it; the exponent base of P
H, S = 1.4765625, 1.421875  # 2^f ~ c ((f + H)^2 + S^2) on [-1/2, 1/2] (bf16 values; the least largest error)
PASSES_IN_FLIGHT = 2  # passes whose fills are queued at a time (4 BDs each on a stream's shim)
TILES = 4096  # bytes of the tiles of a group's even (odd) K objects


class GroupAttnOperator(ArtcOperator):
    """The attention of T tokens at p0, a cache group's start, on the cache that already holds their K and V (module
    docstring). Runtime sequence: QS (``n_qs`` bf16), KV (the layer's cache: 2 KV heads of ``kv_bytes``, ``kv_pad`` past
    them), A (T x the query heads x 128 as bfp16 panels [T / 8][head][16]). Parameters ``params``; ``part``: the item's
    place in a larger chunk whose attention runs as items of T tokens (its parameters are its own: ``_<part>``)."""

    pfx = kernel_prefix("pag")
    # (stats builds, ``ablate`` "ev_..": core counters 0: cycles in the region, 1: its lock (memory) stalls, 2: all
    # cycles, 3: regions; ``npu_regs.window_counter_writes``)

    def __init__(self, *, T: int, shape: Shape, kv_bytes: int, kv_pad: int = 0, part: int = 0, t_param: str = "",
                 periodic: bool = False, ablate: tuple[str, ...] = ()):
        """``ablate`` (timing experiments): kernel bodies compiled out ("qk", "pv": wrong results); "ev_qk", "ev_pv",
        "ev_group": an event window around each call or group, the cores' counters programmed ("memstall": memory
        instead of lock stalls in counter 1)."""
        s = shape
        assert (s.hd, s.per, s.qp, s.pp) == (128, 4, 1, 1) and s.qh in (2, 4) and s.kp in (1, 2), s
        assert not (s.gate or s.sink) and s.gp in (0, 1) and (s.used, s.pg) == (2 * BLOCK, 64), s
        self.pq, self.m = s.queries, s.pg // s.queries  # (``AttnOperator``'s: a pass's queries, passes a cache group)
        assert T % s.pg == 0 and T <= 64 * self.pq
        self.T, self.shape, self.kv_bytes, self.kv_pad = T, s, kv_bytes, kv_pad
        self.part, self.t_param, self.periodic, self.ablate = part, t_param, periodic, tuple(ablate)
        self.n_pass = T // self.pq
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    def _pn(self, name: str) -> str:
        return f"{name}_{self.part}" if self.part else name

    def params(self, p0: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk at p0: the cache groups every pass streams first (the history and the
        chunk's first), the bf16 offset of the chunk's second."""
        s = self.shape
        assert p0 % s.pg == 0, p0
        fg = p0 // s.pg + 1
        return {self._pn(P_FG): fg} | ({self._pn(P_FO): s.group // 2 * fg} if self.T > s.pg else {})

    def workspace(self) -> dict[str, int]:
        return regions([("bias", 1024), ("l", 1024), ("inv", 512), ("st", 64)])

    def get_kernel_src(self) -> str:
        s = self.shape
        return _ATTN.render(p=self.pfx, w=Attr(self.workspace()), ND=s.nd, KP=s.kp, TOP=TOP, RAISE=RAISE, BASE=BASE,
                            H=H, S=S, RAISE_BITS=int(np.array(RAISE, bfloat16).view(np.uint16)), GATE=s.gp > 0, QH=s.qh,
                            DT=TILES // 2, DV=BLOCK // 72 - s.nd // 2,
                            tri=f"{mask64(lambda q, k: k > q):016X}", ablate=self.ablate)

    @property
    def n_qs(self) -> int:
        """bf16 of QS: per pass and column its Q units, then its gates (``Shape.tgu`` bytes a token group)."""
        return self.T // 8 * COLS * self.shape.tgu // 2

    @property
    def n_kv(self) -> int:
        return (self.shape.kvh * self.kv_bytes + self.kv_pad) // 2

    @property
    def n_a(self) -> int:
        return self.T * COLS * self.shape.qh * self.shape.hd * 9 // 16

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.n_qs,), bfloat16),
                ArgSpec("in", (self.n_kv,), bfloat16, heads=self.shape.kvh, pitch=self.kv_bytes, bound=True),
                ArgSpec("out", (self.n_a,), bfloat16)]

    def l1_layout(self) -> dict[str, list[int]]:
        """Core byte addresses by 16 KB region: the stack, the streams' first objects and the output; their second
        objects, P and the workspace; Q (the gates) and o of the pairs' first row blocks; o of the second ones and the
        tiles. So no hot loop reads and writes one region at a time, nor (with single K, where a stream's first object
        always holds a group's K, its second one V) one that the streams fill: a group's V arrive during its scores, the
        next one's K during P V (all in all 80 of a group's 2070 cycles against a region per stream)."""
        k, v, q, o = STACK, REGION, 2 * REGION, 3 * REGION - REGION // 2  # (o: 8 KB on either side of a boundary)
        lay = {"ga_a": [k, v], "ga_b": [k + BLOCK, v + BLOCK], "ga_or": [k + 2 * BLOCK], "ga_pp": [v + 2 * BLOCK],
               "ga_ws": [v + 2 * BLOCK + BLOCK // 2], "ga_q": [q], "ga_wo": [o], "ga_ta": [o + REGION],
               "ga_tb": [o + REGION + TILES]}
        assert lay["ga_ws"][0] + self.workspace()["size"] <= q and lay["ga_or"][0] + BLOCK <= v and q + BLOCK <= o
        return lay

    def _passes(self) -> Iterable[int]:
        """The runtime sequence's passes, with ``periodic`` their middle a periodic region (``fused.repeat``: two
        passes, one or two cache groups) after the first two (no part of the chunk's later groups in the first)."""
        return repeat.periodic(self.n_pass, head=2, tail=0) if self.periodic else range(self.n_pass)

    def get_mlir_artifact(self) -> Module:
        p, s, T, n_pass = self.pfx, self.shape, self.T, self.n_pass
        bf, u8 = np.dtype[bfloat16], np.dtype[np.uint8]
        u_ty = np.ndarray[(BLOCK // 2,), bf]
        om_ty = np.ndarray[(4 * BLOCK // 2,), bf]
        ws_ty = np.ndarray[(self.workspace()["size"] // 4,), np.dtype[np.float32]]
        o_ty = np.ndarray[(REGION // 4,), np.dtype[np.float32]]
        t_ty, pp_ty = np.ndarray[(TILES // 2,), bf], np.ndarray[(BLOCK // 2,), u8]
        i32 = np.int32
        k_qsel = Kernel(f"{p}_qsel", "kernel.o", [u_ty, u_ty, u_ty, i32, i32, i32, i32])
        k_init = Kernel(f"{p}_init", "kernel.o", [ws_ty, o_ty, u_ty, t_ty, t_ty, i32, i32])
        k_qk = Kernel(f"{p}_qk", "kernel.o", [u_ty, u_ty, ws_ty, t_ty, i32, i32, i32])
        k_pv = Kernel(f"{p}_pv", "kernel.o", [u_ty, ws_ty, o_ty, t_ty, pp_ty])
        k_fin = Kernel(f"{p}_fin", "kernel.o", [ws_ty, o_ty, u_ty, u_ty])
        p_fg, p_fo = ScratchpadParameter(self._pn(P_FG), i32), ScratchpadParameter(self._pn(P_FO), i32)
        p_t = ScratchpadParameter(self.t_param, i32) if self.t_param else None
        gates = s.gp > 0

        # a KV head's streams from the shims of its first two columns, through their memtiles
        walk = stream_walk(BLOCK // 2, [(8, 72), (4, 16 * 36), (72, 1)])
        streams = [(h, x) for h in range(s.kvh) for x in range(2)]
        col = {(h, x): s.per * h + x for h, x in streams}
        l3 = {hx: ObjectFifo(u_ty, name=f"ga_l{'ab'[hx[1]]}{hx[0]}", depth=2) for hx in streams}
        l1 = {hx: l3[hx].cons(depth=6).forward(tile=Tile(col[hx], 1), obj_type=u_ty, depth=6,
                                               name=f"ga_{'ab'[hx[1]]}{hx[0]}", to_stream=walk) for hx in streams}
        # the outputs: a pass's 4 cores joined, each (the walk's segments) [pair 2][d-block pair 8][row block 2][d-block
        # 2] -> [head 4][d-block 16], or (a pair a head's token groups) [token group 2][head 2][d-block 16]
        pair, block = (2, 32 * 36), (2, 72)
        order = stream_walk(BLOCK // 2, [*((pair, block) if s.qh == 4 else (block, pair)), (8, 4 * 36), (72, 1)])
        o3 = [ObjectFifo(om_ty, name=f"ga_o{c}", depth=2, to_stream=order) for c in range(COLS)]
        o1 = [o3[c].prod().join([BLOCK // 2 * r for r in range(4)], tile=Tile(c, 1), depths=[1] * 4,
                                obj_types=[u_ty] * 4, names=[f"ga_or{c}_{r}" for r in range(4)]) for c in range(COLS)]

        def core(a_h, b_h, o_h, qsel, init, qk, pv, fin, q, ws, wo, ta, tb, pp, fg, _fo, t_p, jb, r):
            def pick() -> None:  # (a pass's Q units or gates: 8 objects a stream, the core keeps its two; the KV head's
                # columns 0, 1 on stream 0, 2, 3 on stream 1)
                for i in range_(8):
                    ua, ub = a_h.acquire(1), b_h.acquire(1)
                    qsel(ua, ub, q, i, 4 * (jb & 1) + (r >> 1), r & 1, jb >> 1)
                    a_h.release(1)
                    b_h.release(1)

            for _ in forever_():
                for b in range32(n_pass) if t_p is None else steps(n_pass, t_p, self.pq):
                    pick()
                    init(ws, wo, q, ta, tb, b, r)
                    # (read after the dispatch's first object: the host wrote it before the fills)
                    n = arith.addi(fg.read(), div_i32(b, 2) if self.m == 2 else b)
                    last = plus_i32(n, -1)
                    for g in range32(n):
                        left = arith.subi(last, g)
                        for i in range(s.kp):
                            for j, (f, t) in enumerate(((a_h, ta), (b_h, tb))):
                                k = f.acquire(1)
                                qk(q, k, ws, t, 2 * i + j, g, left)
                                f.release(1)
                        va = a_h.acquire(1)
                        b_h.acquire(1)
                        pv(va, ws, wo, ta, pp)
                        a_h.release(1)
                        b_h.release(1)
                    if gates:
                        pick()
                    out = o_h.acquire(1)
                    fin(ws, wo, q, out)
                    o_h.release(1)

        workers = []  # (p_fo: declared at every T, although only the sequence of T > 64 reads it: one device)
        l1_types = {"ga_q": u_ty, "ga_ws": ws_ty, "ga_wo": o_ty, "ga_ta": t_ty, "ga_tb": t_ty, "ga_pp": pp_ty}
        for c in range(COLS):
            h, jb = divmod(c, s.per)
            for r in range(4):
                bufs = [Buffer(ty, name=f"{n}{c}_{r}") for n, ty in l1_types.items()]
                workers.append(Worker(core, [l1[h, 0].cons(depth=2), l1[h, 1].cons(depth=2), o1[c][r].prod(),
                                             k_qsel, k_init, k_qk, k_pv, k_fin, *bufs, p_fg, p_fo, p_t, jb, r],
                                      tile=Tile(c, 2 + r), stack_size=STACK, dynamic_objfifo_lowering=True,
                                      while_true=False))

        n_qs, n_kv, n_a = self.n_qs, self.n_kv, self.n_a
        half = 4 * BLOCK // 2  # (bf16 of a column's Q units, or gates, of a pass)
        blk = half * (2 if gates else 1)
        ow, ot = BLOCK // 4, COLS * s.qh * BLOCK // 8  # (bf16 of two heads' o of a token group, of all heads')

        def groups(h: int, x: int, n: int) -> TensorAccessPattern:
            """The blocks of n cache groups on stream x of KV head h."""
            return TensorAccessPattern((n_kv,), h * self.kv_bytes // 2 + x * BLOCK // 2,
                                       [1, s.objects * n, 2, BLOCK // 4], [0, s.a_bytes // 2, BLOCK // 4, 1])

        def seq(QS, KV, A, lh, oh):
            sync_parameters()
            if any(a.startswith("ev_") for a in self.ablate):
                stall = EVENT_MEMORY_STALL if "memstall" in self.ablate else EVENT_LOCK_STALL
                ctrl = window_counter_writes(stall=stall)
                for c in range(COLS):
                    for r in range(4):
                        for reg, val in ctrl:
                            npu_write32(reg, val, column=c, row=r + 2)
            tg = TaskGroup()
            for c in range(COLS):  # (per token group the column's heads)
                oh[c].drain(A, TensorAccessPattern((n_a,), c * s.qh // 2 * ow, [1, T // 8, s.qh // 2, ow],
                                                   [0, ot, ow, 1]), group=tg, wait=True)
            inflight = []
            for b in self._passes():
                tp = TaskGroup()
                for (h, x), f in zip(streams, lh, strict=True):
                    # [column 2][18,432 B], of the KV head's columns 2 x, 2 x + 1
                    q0 = (b * COLS + s.per * h + 2 * x) * blk
                    q = [ChainPart(QS, TensorAccessPattern((n_qs,), q0 + i * half, [1, 2, 8, BLOCK // 4],
                                                           [0, blk, BLOCK // 4, 1])) for i in range(2 if gates else 1)]
                    hist = ChainPart(KV, groups(h, x, 1), length_parameter=p_fg)
                    own = [ChainPart(KV, groups(h, x, b // self.m), offset_parameter=p_fo)] if b >= self.m else []
                    chained_fill(f, QS, [q[0], hist, *own, *q[1:]], tp, wait=True)
                inflight.append(tp)
                if len(inflight) >= PASSES_IN_FLIGHT:
                    inflight.pop(0).finish()
            for tp in inflight:
                tp.finish()
            tg.finish()

        rt = Runtime(seq, [np.ndarray[(n_qs,), bf], np.ndarray[(n_kv,), bf], np.ndarray[(n_a,), bf],
                           [l3[hx].prod(tile=Tile(col[hx], 0)) for hx in streams],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        module = Program(NPU2(), rt, workers=workers).resolve_program()
        lay = self.l1_layout()

        def at(name: str) -> list[int] | None:
            return next((v for k, v in lay.items() if name.startswith(k)), None)

        pin_l1_buffers(module, fifo=lambda name, depth: at(name), buffer=lambda name: (at(name) or [None])[0])
        return module
