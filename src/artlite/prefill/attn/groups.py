"""``GroupAttnOperator``: the causal attention of a chunk of a model, a cache group at a time: a core takes 64 queries of one
query head through a pass (8 row blocks of 8 queries), which streams the cache groups from position 0 up to the pass's.

The cores (``Turns``): four slots of two columns, a slot's 8 cores on the cache streams of one KV head: its query heads
(8 of 16, one of 3) and as many token groups of 64 as the cores then hold. More KV heads than slots (8: Llama's) take
turns, fewer (2: MiniCPM5's) have several slots, for their other query heads or for more token groups. So the DDR carries
4 KV heads' streams for 32 cores, two thirds of what it can: at most half of what a column per KV head reads for the same
queries (``AttnOperator``: its long prompts are bound by those bytes). Slots of 16 cores would read half of it, but a
slot's cores get their Q units (and gates) one after the other on its streams, 1152 cycles each (2304): with 16 cores,
the time of 5 (10) of a pass's groups. A pass's block of token groups is the turns' (``Turns.turns`` passes); a chunk's
last block may lack token groups (short chunks: the cores without queries skip every group, their outputs zeros in the
operands' padding).

The streams: a KV head's cache groups come on two streams, each broadcast to the slot's cores (their two input channels):
stream A the first half of every cache object (K records, then V records), B the second. A memtile's object is one
period, its halves [K (hi + lo: twice) | V] with a walk each (``l1_layout.walk_parts``): K by record pairs, each
interleaved per d-block pair, V by d-block pairs over its half's records. The pass's Q units go ahead of the groups and
its output gates behind them, split over the two streams, in whole periods too (their rows come out in the K order or in
the V order: the kernel ``pick``; a gate per head: rows of 1152 bytes that end with the slot's heads' gates, ``gate``). A
layer's sinks, scores with no value, are a chunk's first period on both streams; ``fin`` adds a row's to its l.

Per group (``groups.cc.jinja``; cycles of the schedules at 128 dims a head, 64 keys, single K):

- the scores of each K object (412 for 64 queries x 16 keys): four accumulator chains at a time from the rows' bias on,
  whose epilogue stores the softmax's terms, v = bf16(A) and g = A - v + h, where the vector slot is idle;
- P = 2^(v - 144) (g^2 + s^2) of a batch's 16 tiles as bfp16 panels (101): 2^f of f = A - v in [-1/2, 1/2] is a square
  plus a constant up to a factor that o / l cancels (0.19% at most, 0.25% rms with the bf16 roundings), so that 64 lanes
  keep two constants in registers; the row sums on the MMUL, once a group (111);
- o += P V over all the group's records, a half of the d-block pairs at a time (555 each, 512 MMULs): o is read and
  written once per group.

A group takes ~3650 cycles on the NPU (2300 bound by its streams, 9216 bytes each).

A row's reference is its largest score of the pass's first K object, at A = 160; a score 80 or more above it (log2 units)
moves it (``refer``: o, l and the group's earlier terms rescaled, the object's scores computed again), so a row's P stay
within fp32 and its terms down to 2^-126 below 2^16 times its largest count. Scores of any size: a reference far away
(the sinks of MiniCPM5's last layers, up to 10^5) is found in two or three rounds. The keys after a query are masked in
its own cache group only; the later groups of its pass are skipped.

The operands: QS holds per 8 tokens every query head's Q unit, then their gates (``PrepOperator(plain=True)``; per value
as panels, per head as bf16, a column's [token 8][head] after another), A the output as the O GEMM's panels, per 8 tokens
every head's; both to whole blocks of token groups; SK the sinks (``sinks``). The design does not depend on T: with
``t_param`` the cores read the chunk's T from that scratchpad parameter, and the runtime sequence's middle is a periodic
region (``periodic``)."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from aie.dialects import arith
from aie.dialects.aie import T as IrT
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
from aie.iron.controlflow import forever_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from ...npu_regs import EVENT_LOCK_STALL, window_counter_writes
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, MAX_BD_ITER, ROWS, ceildiv_i32, div_i32, plus_i32, range32, times_i32
from ...operators.fused import repeat
from ...operators.kernel_source import kernel_prefix
from ...operators.l1_layout import REGION, pin_l1_buffers, walk_parts
from ...operators.util import Attr, mask64, regions, rup
from .shape import P_FG, P_FO, Shape

_ATTN = templating.load("artlite/prefill/attn/groups.cc.jinja")

QUERIES = 64  # a core's queries of a pass: its token group
BLOCK = 4608  # bytes of a stream's half of a cache object
OBJ = BLOCK // 2  # bytes of an L1 object of a stream
PANEL = 72  # bytes of a bfp16 panel
STACK = 2048
SLOT, SLOTS = 2 * ROWS, COLS // 2  # the cores of a slot (two columns', a column a stream of its KV head's cache)
TOP, RAISE, BASE = 160, 240, 144  # A of a row's reference, of a score that moves it; the exponent base of P
H, S = 1.4765625, 1.421875  # 2^f ~ c ((f + H)^2 + S^2) on [-1/2, 1/2] (bf16 values; the least largest error)
KAPPA = 4.2003  # 1 / c (the mean of ((f + H)^2 + S^2) / 2^f)
PASSES_IN_FLIGHT = 2  # passes whose fills are queued at a time (up to 6 BDs each on a stream's shim)
# the time of an item (``GroupAttnOperator.seconds``; measured at T 1024 and 2048, positions 0 .. 61440, within 2%): a
# pass, a cache record it streams (by the dims of a head: single K panels, hi + lo)
PASS_S, RECORD_S = 9e-6, {128: (0.2525e-6, 0.383e-6), 64: (0.165e-6, 0.2535e-6)}


@dataclass(frozen=True)
class Turns:
    """What a pass's cores compute, of COLS / ``per`` KV heads with ``n_h`` query heads each: core i of a slot takes query
    head i % ``heads`` and token group i // ``heads`` from the slot's first (``turn``) on."""

    per: int
    n_h: int

    @cached_property
    def heads(self) -> int:  # query heads of a slot in a pass
        return math.gcd(self.n_h, SLOT)

    @cached_property
    def parts(self) -> int:  # as many of a KV head's query heads at a time
        return self.n_h // self.heads

    @cached_property
    def kv(self) -> tuple[int, int]:  # turns of the KV heads (more than slots), slots of a KV head (fewer)
        kvh = COLS // self.per
        return max(kvh // SLOTS, 1), max(SLOTS // kvh, 1)

    @cached_property
    def copies(self) -> int:  # slots that take the same query heads in a block, for other token groups
        return math.lcm(self.parts, self.kv[1]) // self.parts

    @cached_property
    def groups(self) -> int:  # token groups of a block
        return SLOT // self.heads * self.copies

    @cached_property
    def turns(self) -> int:  # passes of a block
        return self.kv[0] * self.parts * self.copies // self.kv[1]

    def turn(self, slot: int, t: int) -> tuple[int, int, int]:
        """(the KV head, the first query head, the block's first token group) of a slot's cores in turn t."""
        kv_turns, kv_slots = self.kv
        t, w = divmod(t, kv_turns)
        h = kv_turns * slot // kv_slots + w
        copy, part = divmod(slot % kv_slots + kv_slots * t, self.parts)
        return h, self.n_h * h + self.heads * part, SLOT // self.heads * copy

    def run(self, i: int, n: int) -> tuple[int, int, bool]:
        """Cores i .. i + n - 1 of a slot: (the first one's query head, its token group, whether the others are the next
        query heads of that group: else the next token groups of that head), from the slot's first."""
        g, head = divmod(i, self.heads)
        assert self.heads % n == 0 or self.heads == 1, (self, n)
        return head, g, self.heads > 1


class GroupAttnOperator(ArtcOperator):
    """The attention of T tokens at p0, a cache group's start, on the cache that already holds their K and V (module
    docstring). Runtime sequence: QS (``n_qs`` bf16), KV (the layer's cache: the KV heads' ``kv_bytes`` each, ``kv_pad``
    past them), A (T x the query heads x hd as bfp16 panels [T / 8][head][hd / 8]), with ``Shape.sink`` SK (``n_sk``
    bf16). Parameters ``params``; ``part``: the
    item's place in a larger chunk whose attention runs as items of T tokens (its parameters are its own: ``_<part>``)."""

    pfx = kernel_prefix("pag")
    # (stats builds, ``ablate`` "ev_group": an event window around each group, core counters 0: cycles in it, 1: its lock
    # stalls, 2: all cycles, 3: groups; ``npu_regs.window_counter_writes``)

    def __init__(self, *, T: int, shape: Shape, kv_bytes: int, kv_pad: int = 0, part: int = 0, t_param: str = "",
                 periodic: bool = False, ablate: tuple[str, ...] = ()):
        s = shape
        assert self.takes(s) and T % s.pg == 0 and T <= self.most(s), (T, s)
        self.turns = Turns(s.per, s.per * s.qh)
        self.blocks = -(-T // (QUERIES * self.turns.groups))
        self.T, self.shape, self.kv_bytes, self.kv_pad = T, s, kv_bytes, kv_pad
        self.part, self.t_param, self.periodic, self.ablate = part, t_param, periodic, tuple(ablate)
        super().__init__()

    @staticmethod
    def takes(s: Shape) -> bool:
        """Whether the operator computes the attention of a model's shape: single Q and P panels; a stream's cores hold
        query heads or token groups in a row, a slot's token groups are the same in every turn (its cores' constants);
        with sinks its heads too; with a gate per head whole columns' heads."""
        t = Turns(s.per, s.per * s.qh)
        return (s.hd in (64, 128) and (s.qp, s.pp) == (1, 1) and s.kp in (1, 2) and s.gp in (0, 1)
                and s.used == 2 * BLOCK and t.heads in (1, SLOT // 2, SLOT) and (t.copies == 1 or t.turns == 1)
                and not (s.sink and t.turns > 1) and not (s.gate and (s.gp or t.heads % s.qh or s.qh not in (2, 4))))

    @staticmethod
    def most(s: Shape) -> int:
        """The tokens of an item at most: its blocks are a BD's iterations."""
        return MAX_BD_ITER * QUERIES * Turns(s.per, s.per * s.qh).groups

    @property
    def n_pass(self) -> int:
        return self.blocks * self.turns.turns

    def records(self, p0: int) -> int:
        """The cache records of a KV head that the passes of an item at p0 stream."""
        s, t = self.shape, self.turns
        per_block = [min(self.T, (b + 1) * t.groups * QUERIES) // s.pg for b in range(self.blocks)]
        return t.turns * (self.blocks * (p0 // s.pg) + sum(per_block)) * s.rg

    def seconds(self, p0: int) -> float:
        """The time of an item at p0."""
        s = self.shape
        return PASS_S * self.n_pass + RECORD_S[s.hd][s.kp - 1] * self.records(p0)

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

    # the cores' buffers

    def workspace(self) -> dict[str, int]:
        return regions([("bias", 2048), ("st", 64)] + ([("gate", 2 * QUERIES)] if self.shape.gate else []))

    @property
    def _p_bytes(self) -> int:
        """Bytes of a group's P panels (its records x 8 row blocks) and of l behind them."""
        return 8 * self.shape.rg * PANEL + 512

    @property
    def _t_bytes(self) -> int:
        """Bytes of a batch's tiles: a quarter of the group's records x 8 row blocks."""
        return 2 * self.shape.rg * 256

    @property
    def _out_bytes(self) -> int:
        """Bytes of a core's output of a pass: the O GEMM's panels of its queries."""
        return 8 * self.shape.nd * PANEL

    def l1_layout(self) -> dict[str, list[int]]:
        """Core byte addresses by 16 KB region, so that the loads and stores of one cycle lie in different ones (Q | K | the
        tiles, P | V | o's two halves: a pair's first and second row blocks), and what the streams fill meanwhile in
        another where one is free.

        128 dims a head: L1 holds no output object beside the rest: P, l and the batch's tiles lie in it (``fin`` has
        read l when it writes the output). A cache group is an even number of objects on a stream, so the streams'
        first objects hold the V of a group's first d-block pairs and their second ones the others': o begins half a
        region off, its first pairs in regions 1 and 2, its last in 2 and 3, the first objects in region 3 and the
        second in region 1 (~100 of a group's ~3650 cycles are bank conflicts, ~290 with the four in region 1)."""
        s = self.shape
        q, qb, objs = STACK, 8 * s.qunit, 2 * OBJ
        if s.hd == 128:
            out = q + qb
            second = out + self._out_bytes
            o = second + objs
            first = o + 4096 * s.nd // 2
            ws = first + objs
            assert self._p_bytes + self._t_bytes <= self._out_bytes and ws + self.workspace()["size"] <= 4 * REGION
            return {"ga_q": [q], "ga_or": [out], "ga_a": [first, second], "ga_b": [first + OBJ, second + OBJ],
                    "ga_ws": [ws], "ga_wo": [o]}
        a, t, o = REGION, 2 * REGION, 3 * REGION - 4096 * s.nd // 4  # (o: a half on either side of 3 REGION)
        out = a + 2 * objs
        ws = out + self._out_bytes
        assert q + qb + self._p_bytes <= a and ws + self.workspace()["size"] <= t and t + self._t_bytes <= o
        return {"ga_q": [q], "ga_pp": [q + qb], "ga_a": [a, a + OBJ], "ga_b": [a + objs, a + objs + OBJ], "ga_or": [out],
                "ga_ws": [ws], "ga_t": [t], "ga_wo": [o]}

    @property
    def _stream_step(self) -> int:
        """Bytes from an object of stream A to the same one of stream B (``l1_layout``)."""
        lay = self.l1_layout()
        (step,) = {b - a for a, b in zip(lay["ga_a"], lay["ga_b"], strict=True)}
        return step

    def get_kernel_src(self) -> str:
        s = self.shape
        return _ATTN.render(p=self.pfx, w=Attr(self.workspace()), ND=s.nd, KP=s.kp, TOP=TOP, RAISE=RAISE, BASE=BASE,
                            H=H, S=S, RAISE_BITS=int(np.array(RAISE, bfloat16).view(np.uint16)), GATE=s.gp > 0,
                            HGATE=s.gate, SINK=s.sink, HEADS=self.turns.heads, QH=s.qh,
                            TO=self._p_bytes if s.hd == 128 else 0, DV=self._stream_step // PANEL - s.rg,
                            tri=f"{mask64(lambda q, k: k > q):016X}", ablate=self.ablate)

    # the arguments

    @property
    def tokens(self) -> int:
        """The tokens of QS and A: T, to whole blocks of token groups."""
        return self.blocks * self.turns.groups * QUERIES

    @property
    def n_qs(self) -> int:
        """bf16 of QS: per 8 tokens the heads' Q units, then their gates (``Shape.tgu`` bytes a column)."""
        return self.tokens // 8 * COLS * self.shape.tgu // 2

    @property
    def n_kv(self) -> int:
        return (self.shape.kvh * self.kv_bytes + self.kv_pad) // 2

    @property
    def n_a(self) -> int:
        return self.tokens * COLS * self.shape.qh * self.shape.hd * 9 // 16

    @property
    def n_sk(self) -> int:
        """bf16 of the SK argument (``Shape.sink``): a period of a stream, the layer's sinks (``sinks``) first."""
        return self.shape.objects * BLOCK // 2

    def sinks(self, sk: np.ndarray) -> np.ndarray:
        """The SK argument's bytes (uint8) of a layer's sinks (heads,): fp32, in log2 units, as the exponents that a row's
        bias completes to their terms in P's units (the walk of a period leaves its first 144 bytes in place)."""
        out = np.zeros(self.n_sk // 2, np.float32)
        assert sk.size <= 36
        out[:sk.size] = np.asarray(sk, np.float64) / np.log(2) - BASE + np.log2(KAPPA)
        return out.view(np.uint8)

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.n_qs,), bfloat16),
                ArgSpec("in", (self.n_kv,), bfloat16, heads=self.shape.kvh, pitch=self.kv_bytes, bound=True),
                ArgSpec("out", (self.n_a,), bfloat16),
                *([ArgSpec("in", (self.n_sk,), bfloat16)] if self.shape.sink else [])]

    def _periods(self, halves: int) -> tuple[int, int]:
        """Halves of a cache object ahead of or behind a pass's groups on a stream, the padding behind them to whole
        periods."""
        return halves, rup(halves, self.shape.objects) - halves

    @property
    def _q_halves(self) -> int:
        """A stream's halves of its cores' Q units of a pass (or of their gates per value)."""
        return SLOT // 2 * 8 * self.shape.qunit // BLOCK

    @property
    def _g_halves(self) -> int:
        """A stream's halves of a pass's gates."""
        return self._q_halves if self.shape.gp else 2 if self.shape.gate else 0

    def get_mlir_artifact(self) -> Module:
        p, s, t = self.pfx, self.shape, self.turns
        bf, i32 = np.dtype[bfloat16], np.int32
        u_ty = np.ndarray[(OBJ // 2,), bf]
        l3_ty = np.ndarray[((s.kp + 1) * BLOCK // 2,), bf]
        q_ty = np.ndarray[(8 * s.qunit // 2,), bf]
        out_ty = np.ndarray[(self._out_bytes // 2,), bf]
        ws_ty = np.ndarray[(self.workspace()["size"] // 4,), np.dtype[np.float32]]
        o_ty = np.ndarray[(4096 * s.nd // 8,), np.dtype[np.float32]]
        own = s.hd == 128  # (P and the tiles in the output object: ``l1_layout``)
        pp_ty = out_ty if own else np.ndarray[(self._p_bytes // 2,), bf]
        t_ty = out_ty if own else np.ndarray[(self._t_bytes // 2,), bf]
        k_pick = Kernel(f"{p}_pick", "kernel.o", [u_ty, q_ty, i32, i32])
        k_init = Kernel(f"{p}_init", "kernel.o", [ws_ty, o_ty, q_ty, pp_ty, t_ty, i32, i32, i32])
        k_qk = Kernel(f"{p}_qk", "kernel.o", [q_ty, u_ty, ws_ty, i32, i32, i32])
        k_pv = Kernel(f"{p}_pv", "kernel.o", [u_ty, ws_ty, o_ty, i32, i32])
        k_fin = Kernel(f"{p}_fin", "kernel.o", [ws_ty, o_ty, q_ty, out_ty])
        k_gate = Kernel(f"{p}_gate", "kernel.o", [u_ty, ws_ty, i32, i32]) if s.gate else None
        k_sink = Kernel(f"{p}_sink", "kernel.o", [u_ty, ws_ty, i32, i32]) if s.sink else None
        p_fg, p_fo = ScratchpadParameter(self._pn(P_FG), i32), ScratchpadParameter(self._pn(P_FO), i32)
        p_t = ScratchpadParameter(self.t_param, i32) if self.t_param else None
        # (a stream's L1 objects of a pass's Q units, of its gates)
        n_q, n_g = (sum(self._periods(n)) * BLOCK // OBJ for n in (self._q_halves, self._g_halves))
        m = s.pg // QUERIES  # (token groups a cache group)
        gc = -(-t.groups // m)  # (cache groups of a pass's token groups)

        # a slot's streams from its columns' shims, through their memtiles
        streams = [(k, x) for k in range(SLOTS) for x in range(2)]
        col = {(k, x): 2 * k + x for k, x in streams}
        l3 = {kx: ObjectFifo(l3_ty, name=f"ga_l{'ab'[kx[1]]}{kx[0]}", depth=2) for kx in streams}
        l1 = {kx: l3[kx].cons(depth=4).forward(tile=Tile(col[kx], 1), obj_type=u_ty, depth=2,
                                               name=f"ga_{'ab'[kx[1]]}{kx[0]}") for kx in streams}
        o3 = [ObjectFifo(np.ndarray[(ROWS * self._out_bytes // 2,), bf], name=f"ga_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([self._out_bytes // 2 * r for r in range(ROWS)], tile=Tile(c, 1), depths=[1] * ROWS,
                                obj_types=[out_ty] * ROWS, names=[f"ga_or{c}_{r}" for r in range(ROWS)])
              for c in range(COLS)]

        def core(a_h, b_h, o_h, pick, init, qk, pv, fin, gate, sink, q, ws, wo, *rest):
            *sc, fg, _fo, t_p, x, me, group, head, j_head = rest

            def own(n: int, fn: Kernel, to: Buffer, arg: int) -> None:  # (of n objects of the core's stream its own part)
                for i in range32(n):
                    u = (a_h.acquire(1), b_h.acquire(1))[x]
                    fn(u, to, i, arg)
                    a_h.release(1)
                    b_h.release(1)

            for _ in forever_():
                if s.sink:
                    own(s.objects * BLOCK // OBJ, sink, ws, head)
                n_block = self.blocks if t_p is None else ceildiv_i32(t_p.read(), QUERIES * t.groups)
                for b in range32(n_block):
                    for _turn in range32(t.turns, unroll=False) if t.turns > 1 else (0,):
                        own(n_q, pick, q, me)
                        out = o_h.acquire(1)
                        # (the parameters read after the dispatch's first object: the host wrote them before the fills)
                        first = plus_i32(fg.read(), -1)  # (the pass's groups before the chunk's)
                        last = arith.constant(IrT.i32(), self.T // s.pg) if t_p is None else div_i32(t_p.read(), s.pg)
                        n = arith.addi(first, arith.minui(times_i32(plus_i32(b, 1), gc), last))
                        init(ws, wo, q, *(sc or (out, out)), plus_i32(arith.addi(first, times_i32(b, gc)), group // m), n,
                             8 * (group % m))
                        for g in range32(n):
                            for j in range(2):
                                for y, f in enumerate((a_h, b_h)):
                                    for e in range(s.kp):
                                        k = f.acquire(1)
                                        qk(q, k, ws, 2 * j + y, e, g)
                                        f.release(1)
                            for j in range(2):
                                va = a_h.acquire(1)
                                b_h.acquire(1)
                                pv(va, ws, wo, j, g)
                                a_h.release(1)
                                b_h.release(1)
                        if s.gp:
                            own(n_g, pick, q, me)
                        elif s.gate:
                            own(n_g, gate, ws, j_head)
                        fin(ws, wo, q, out)
                        o_h.release(1)

        workers = []  # (p_fo: declared at every T, although only the sequence of T > pg reads it: one device)
        l1_types = {"ga_q": q_ty, "ga_ws": ws_ty, "ga_wo": o_ty} | ({} if own else {"ga_pp": pp_ty, "ga_t": t_ty})
        for c in range(COLS):
            k, j = divmod(c, 2)
            for r in range(ROWS):
                i = ROWS * j + r
                bufs = [Buffer(ty, name=f"{n}{c}_{r}") for n, ty in l1_types.items()]
                workers.append(Worker(core, [l1[k, 0].cons(depth=2), l1[k, 1].cons(depth=2), o1[c][r].prod(),
                                             k_pick, k_init, k_qk, k_pv, k_fin, k_gate, k_sink, *bufs, p_fg, p_fo, p_t,
                                             *divmod(i, SLOT // 2), t.turn(k, 0)[2] + i // t.heads,
                                             t.turn(k, 0)[1] + i % t.heads, i % t.heads],
                                      tile=Tile(c, 2 + r), stack_size=STACK, dynamic_objfifo_lowering=True,
                                      while_true=False))

        def seq(QS, KV, A, *rest):
            *sk, lh, oh = rest
            self._sequence(QS, KV, A, *sk, lh=dict(zip(streams, lh, strict=True)), oh=oh, p_fg=p_fg, p_fo=p_fo)

        rt = Runtime(seq, [*(np.ndarray[(n,), bf] for n in (self.n_qs, self.n_kv, self.n_a, *([self.n_sk] * s.sink))),
                           [l3[kx].prod(tile=Tile(col[kx], 0)) for kx in streams],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        module = Program(NPU2(), rt, workers=workers).resolve_program()
        lay = self.l1_layout()

        def at(name: str) -> list[int] | None:
            return next((v for k, v in lay.items() if name.startswith(k)), None)

        pin_l1_buffers(module, fifo=lambda name, depth: at(name), buffer=lambda name: (at(name) or [None])[0])
        # (a half's rows, records or row blocks, of ``row`` elements: pairs of d-blocks of ``pair``)
        row, pair = s.unit // 4, PANEL
        k_walk = [(BLOCK // 4 // row, 2 * row), (s.nd // 2, pair), (2, row), (pair, 1)]
        v_walk = [(s.nd // 2, pair), (BLOCK // 2 // row, row), (pair, 1)]
        walk_parts(module, {f"ga_l{'ab'[x]}{k}" for k, x in streams},
                   [(BLOCK // 2, w) for w in [k_walk] * s.kp + [v_walk]])
        return module

    def _blocks(self) -> Iterable[int]:
        """The runtime sequence's blocks, with ``periodic`` their middle a periodic region (``fused.repeat``) after the
        first two (no part of the chunk's later groups in the first), a last one short of token groups on its own."""
        short = self.T < self.tokens
        return repeat.periodic(self.blocks, head=2, tail=int(short)) if self.periodic else range(self.blocks)

    def _sequence(self, QS: object, KV: object, A: object, SK: object = None, *, lh: dict, oh: list, p_fg: object,
                  p_fo: object) -> None:
        s, t = self.shape, self.turns
        n_qs, n_kv, n_a = self.n_qs, self.n_kv, self.n_a
        heads, uw, aw = COLS * s.qh, s.qunit // 2, PANEL // 2 * s.nd  # (bf16: a Q unit or gates, a unit of A)
        qw = COLS * s.tgu // 2  # (bf16 of 8 tokens in QS)
        gc = -(-t.groups * QUERIES // s.pg)

        def rows(size: int, turn: tuple[int, int], start: int, repeats: int, *, i: int, step: int, unit: int
                 ) -> TensorAccessPattern:
            """The units (``unit`` elements, the heads' side by side, 8 tokens' ``step`` apart, from ``start`` on) of the
            queries of cores i .. i + 3 of a (slot, turn), [core][row block 8], in ``repeats`` blocks."""
            _, first, group = t.turn(*turn)
            head, g, along = t.run(i, ROWS)
            return TensorAccessPattern((size,), start + 8 * (group + g) * step + (first + head) * unit,
                                       [repeats, ROWS, 8, unit] if along else [repeats, 1, 8 * ROWS, unit],
                                       [8 * t.groups * step if repeats > 1 else 0, unit if along else 0, step, 1])

        def gate_rows(turn: tuple[int, int], b: int, x: int) -> TensorAccessPattern:
            """The rows of BLOCK / 4 bytes that end with the gates of a (slot, turn)'s heads, of the 8 groups of 8 tokens
            of stream x's cores."""
            _, first, group = t.turn(*turn)
            at = 8 * (b * t.groups + group + t.run(ROWS * x, ROWS)[1]) * qw + heads * uw + 8 * (first + t.heads)
            return TensorAccessPattern((n_qs,), at - BLOCK // 8, [1, 1, 8, BLOCK // 8], [0, 0, qw, 1])

        def padding(halves: int) -> list[ChainPart]:
            """The padding of ``halves`` halves of cache objects to whole periods (any bytes)."""
            n = 2 * self._periods(halves)[1]
            return [ChainPart(QS, TensorAccessPattern((n_qs,), 0, [1, 1, n, BLOCK // 4], [0, 0, BLOCK // 4, 1]))] if n else []

        def cache(h: int, x: int, n: int) -> TensorAccessPattern:
            """Stream x's halves of the objects of n cache groups of KV head h."""
            return TensorAccessPattern((n_kv,), h * self.kv_bytes // 2 + x * BLOCK // 2,
                                       [1, s.objects * n, 2, BLOCK // 4], [0, s.a_bytes // 2, BLOCK // 4, 1])

        sync_parameters()
        if "ev_group" in self.ablate:
            for c in range(COLS):
                for r in range(ROWS):
                    for reg, val in window_counter_writes(stall=EVENT_LOCK_STALL):
                        npu_write32(reg, val, column=c, row=r + 2)
        tg = TaskGroup()
        for c in range(COLS):
            k, j = divmod(c, 2)
            chained_fill(oh[c], A, [rows(n_a, (k, u), 0, self.blocks, i=ROWS * j, step=heads * aw, unit=aw)
                                    for u in range(t.turns)], tg, wait=True)
        inflight = []
        for b in self._blocks():
            own = min((b + 1) * gc, self.T // s.pg) - 1  # (the chunk's groups of the pass after its first)
            for u in range(t.turns):
                tp = TaskGroup()
                for (k, x), f in lh.items():
                    h = t.turn(k, u)[0]
                    q, *gates = [ChainPart(QS, rows(n_qs, (k, u), b * t.groups * 8 * qw + z * heads * uw, 1, i=ROWS * x,
                                                    step=qw, unit=uw)) for z in range(1 + (s.gp > 0))]
                    if s.gate:
                        gates = [ChainPart(QS, gate_rows((k, u), b, x))]
                    hist = ChainPart(KV, cache(h, x, 1), length_parameter=p_fg)
                    late = [ChainPart(KV, cache(h, x, own), offset_parameter=p_fo)] if own else []
                    sinks = [ChainPart(SK, TensorAccessPattern((self.n_sk,), 0, [1, 1, 2 * s.objects, BLOCK // 4],
                                                               [0, 0, BLOCK // 4, 1]))] if s.sink and b == u == 0 else []
                    chained_fill(f, QS, [*sinks, q, *padding(self._q_halves), hist, *late, *gates,
                                         *(padding(self._g_halves) if gates else [])], tp, wait=True)
                inflight.append(tp)
                if len(inflight) >= PASSES_IN_FLIGHT:
                    inflight.pop(0).finish()
        for tp in inflight:
            tp.finish()
        tg.finish()
