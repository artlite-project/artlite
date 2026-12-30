"""``GroupAttnOperator``: the causal attention of a chunk of a model, a cache group at a time: a core takes 64 queries of
one query head through a pass (8 row blocks of 8 queries; hi + lo Q: 32, their panels in the same L1), which streams the
cache groups from position 0 up to the pass's.

The cores (``Turns``): four slots of two columns, a slot's 8 cores on the cache streams of one KV head: its query heads
(8 of 16, one of 3) and as many token groups (a core's queries) as the cores then hold. More KV heads than slots (8:
Llama's, Qwen3's) take turns, fewer (2: MiniCPM5's) have several slots, for their other query heads or for more token
groups. So the DDR carries 4 KV heads' streams for 32 cores, two thirds of what it can with single K (all of it with
hi + lo K and Q): at most half of what a column per KV head reads for the same queries (``AttnOperator``: its long prompts
are bound by those bytes). Slots of 16 cores would read half of it for nothing: the cores bind with single K, and with
hi + lo K and Q they are within 4% of the streams (the cycles below). A pass's block of token groups is the turns'
(``Turns.turns`` passes); a chunk's last block may lack token groups (short chunks: the cores without queries skip every
group, their outputs zeros in the operands' padding).

The streams: a KV head's cache groups come on two streams, each broadcast to the slot's cores (their two input channels):
stream A the first half of every cache object (K records, then V records), B the second. A memtile's object is one
period, its halves [K (hi + lo: twice) | V] with a walk each (``l1_layout.walk_parts``): K by record pairs, each
interleaved per d-block pair, V by d-block pairs over its half's records (``_v_rows``). The pass's Q units go ahead of the
groups and its output gates behind them, split over the two streams, in whole periods too (their rows come out in the K
order or in the V order: the kernel ``pick``; a gate per head: rows of 1152 bytes that end with the slot's heads' gates,
``gate``). A layer's sinks, scores with no value, are a chunk's first period on both streams; ``fin`` adds a row's to its
l.

Per group (``groups.cc.jinja``) four batches of its records, a K object each (single K: the streams' in turn; hi + lo: one
of either stream, whose record pairs then hold both planes of a record):

- the scores: four accumulator chains at a time from the rows' bias on, each panel popped right before its first use
  (``scores_steps``: few live at a time, so the loop issues a MAC a cycle also with both planes of K and Q, whose bias
  one chain adds to all their products), their epilogue storing the softmax's terms, v = bf16(A) and g = A - v + h, where
  the vector slot is idle;
- P = 2^(v - 144) (g^2 + s^2) of the batch's tiles as bfp16 panels: 2^f of f = A - v in [-1/2, 1/2] is a square plus a
  constant up to a factor that o / l cancels (0.19% at most, 0.25% rms with the bf16 roundings), so that 64 lanes keep
  two constants in registers;

then the row sums on the MMUL, once a group, and o += P V over all its records, a half of the d-block pairs at a time: o
is read and written once per group. Cycles of the schedules at 128 dims a head, 64 keys: a batch 541 (hi + lo K 811; hi +
lo K and Q, 32 queries: 614), a half's P V 555 for 512 MMULs (32 queries: 310 for 256), the row sums 111 (74). On the NPU
a group takes ~3650 cycles with single K, whose two streams of 9216 bytes take 2300, ~4750 with hi + lo K (3456), ~3500
with hi + lo K and Q: there the streams bind.

A row's reference is its largest score of the pass's first batch, at A = 160; a score 80 or more above it (log2 units)
moves it (``refer``: o, l and the group's earlier terms rescaled, the batch's scores computed again), so a row's P stay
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
from ml_dtypes import bfloat16

from ...array.model import Module
from ...iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    ObjectFifoHandle,
    Program,
    Runtime,
    RuntimeData,
    ScratchpadParameter,
    TaskGroup,
    Worker,
    arith,
    sync_parameters,
)
from ...iron.controlflow import forever_, range_
from ...iron.device import Tile
from ...iron.registers import npu_write32
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...npu_regs import EVENT_LOCK_STALL, window_counter_writes
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, MAX_BD_ITER, ROWS, ceildiv_i32
from ...operators.fused import repeat
from ...operators.kernel_source import kernel_prefix
from ...operators.l1_layout import REGION, pin_l1_buffers, walk_parts
from ...operators.util import Attr, mask64, regions, rup
from .shape import P_FG, P_FO, Shape

_ATTN = templating.load("artlite/prefill/attn/groups.cc.jinja")

BLOCK = 4608  # bytes of a stream's half of a cache object
OBJ = BLOCK // 2  # bytes of an L1 object of a stream
PANEL = 72  # bytes of a bfp16 panel
SLOT, SLOTS = 2 * ROWS, COLS // 2  # the cores of a slot (two columns', a column a stream of its KV head's cache)
TOP, RAISE, BASE = 160, 240, 144  # A of a row's reference, of a score that moves it; the exponent base of P
H, S = 1.4765625, 1.421875  # 2^f ~ c ((f + H)^2 + S^2) on [-1/2, 1/2] (bf16 values; the least largest error)
KAPPA = 4.2003  # 1 / c (the mean of ((f + H)^2 + S^2) / 2^f)
PASSES_IN_FLIGHT = 2  # passes whose fills are queued at a time (up to 6 BDs each on a stream's shim)
# the time of an item (``GroupAttnOperator.seconds``; measured at T 64 .. 2048, positions 0 .. 61440, within 3% rms): a
# pass, a cache record it streams by (the dims of a head, the planes of K, of Q)
PASS_S = 11e-6
RECORD_S = {(128, 1, 1): 0.251e-6, (128, 2, 1): 0.328e-6, (128, 2, 2): 0.242e-6, (64, 1, 1): 0.163e-6,
            (64, 2, 1): 0.207e-6}


@dataclass(frozen=True)
class Turns:
    """What a pass's cores compute, of COLS / ``per`` KV heads with ``n_h`` query heads each: core i of a slot takes query
    head ``core(i)[0]`` and token group ``core(i)[1]`` from the slot's first (``turn``) on."""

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

    def core(self, i: int) -> tuple[int, int]:
        """(query head, token group) of core i of a slot, from the slot's first: a column's cores take the query heads
        of a token group, where the slot has as many, else the token groups of a head (one run of units in a BD)."""
        if self.heads >= ROWS:
            return i % self.heads, i // self.heads
        return divmod(i, SLOT // self.heads)

    def column(self, j: int) -> tuple[int, int, bool]:
        """Column j of a slot: (its first core's query head and token group, whether the others take the next query heads
        of that group: else the next token groups of that head), from the slot's first."""
        return *self.core(ROWS * j), self.heads >= ROWS


def scores_steps(kp: int, qp: int) -> list[tuple[str, str] | tuple[int, str, str]]:
    """The statements of the scores' loop (``groups.cc.jinja``; an iteration a pair of d-blocks): ("q" or "k", a panel):
    the next panel of its stream (q [plane][row block][d-block], k [record, or with ``kp`` 2 plane][d-block]); (a chain,
    a panel of q, one of k): their product. A panel is popped right before its first use: so few of them live at a time
    that the loop keeps to its bound."""
    twice = (0, 1)
    qs = [f"{z}{b}{d}" for z in range(qp) for b in range(2 * kp) for d in twice]
    ks = [f"{r}{d}" for r in twice for d in twice]
    if kp == 1:  # (a chain a record and a row block)
        macs = [(2 * r + b, f"0{b}{d}", f"{r}{d}") for d in twice for r in twice for b in twice]
    elif qp == 1:  # (a chain a row block: both planes of a record)
        macs = [(b, f"0{b}{d}", f"{z}{d}") for d in twice for b in range(4) for z in twice]
    else:  # (hi x hi, hi x lo, lo x hi)
        macs = [(b, f"{y}{b}{d}", f"{z}{d}") for y, z in ((0, 0), (0, 1), (1, 0)) for d in twice for b in range(4)]
    steps, popped = [], {"q": 0, "k": 0}
    for mac in macs:
        for name, order, panel in (("k", ks, mac[2]), ("q", qs, mac[1])):
            at = order.index(panel) + 1
            steps += [(name, x) for x in order[popped[name]:at]]
            popped[name] = max(popped[name], at)
        steps.append(mac)
    return steps


class GroupAttnOperator(ArtcOperator):
    """The attention of T tokens at p0, a cache group's start, on the cache that already holds their K and V (module
    docstring). Runtime sequence: QS (``n_qs`` bf16), KV (the layer's cache: the KV heads' ``kv_bytes`` each, ``kv_pad``
    past them), A (T x the query heads x hd as bfp16 panels [T / 8][head][hd / 8]), with ``Shape.sink`` SK (``n_sk``
    bf16). Parameters ``params``; ``part``: the item's place in a larger chunk whose attention runs as items of T tokens
    (its parameters are its own: ``_<part>``)."""

    pfx = kernel_prefix("pag")
    # (stats builds, ``ablate`` "ev_group": an event window around each group, core counters 0: cycles in it, 1: its lock
    # stalls, 2: all cycles, 3: groups; ``npu_regs.window_counter_writes``)

    def __init__(self, *, T: int, shape: Shape, kv_bytes: int, kv_pad: int = 0, part: int = 0, t_param: str = "",
                 periodic: bool = False, ablate: tuple[str, ...] = ()):
        s = shape
        assert self.takes(s) and T % s.pg == 0 and T <= self.most(s), (T, s)
        self.turns, self.nb = Turns(s.per, s.per * s.qh), self.row_blocks(s)
        self.blocks = -(-T // (8 * self.nb * self.turns.groups))
        self.T, self.shape, self.kv_bytes, self.kv_pad = T, s, kv_bytes, kv_pad
        self.part, self.t_param, self.periodic, self.ablate = part, t_param, periodic, tuple(ablate)
        super().__init__()

    @staticmethod
    def row_blocks(s: Shape) -> int:
        """A core's row blocks of 8 queries of a pass: its token group (hi + lo Q: half as many in the same L1)."""
        return 8 // s.qp

    @classmethod
    def takes(cls, s: Shape) -> bool:
        """Whether the operator computes the attention of a model's shape: single P panels, single Q or, at 128 dims a
        head with hi + lo K, hi + lo Q (no gates or sinks); a pass's token groups are whole cache groups, a slot's the
        same in every turn (its cores' constants); with sinks its heads too; with a gate per head 128 dims a head and
        whole columns' heads."""
        t = Turns(s.per, s.per * s.qh)
        return (s.hd in (64, 128) and s.pp == 1 and s.kp in (1, 2) and s.gp in (0, 1) and s.used == 2 * BLOCK
                and (s.qp == 1 or (s.hd, s.qp, s.kp) == (128, 2, 2) and not (s.gate or s.gp or s.sink))
                and 8 * cls.row_blocks(s) * t.groups % s.pg == 0 and (t.copies == 1 or t.turns == 1)
                and not (s.sink and t.turns > 1)
                and not (s.gate and (s.hd != 128 or s.gp or t.heads < ROWS or s.qh not in (2, 4))))

    @classmethod
    def most(cls, s: Shape) -> int:
        """The tokens of an item at most: its blocks are a BD's iterations."""
        return MAX_BD_ITER * 8 * cls.row_blocks(s) * Turns(s.per, s.per * s.qh).groups

    @property
    def n_pass(self) -> int:
        return self.blocks * self.turns.turns

    def records(self, p0: int) -> int:
        """The cache records of a KV head that the passes of an item at p0 stream."""
        s, t = self.shape, self.turns
        per_block = [min(self.T, (b + 1) * t.groups * 8 * self.nb) // s.pg for b in range(self.blocks)]
        return t.turns * (self.blocks * (p0 // s.pg) + sum(per_block)) * s.rg

    def seconds(self, p0: int) -> float:
        """The time of an item at p0."""
        s = self.shape
        return PASS_S * self.n_pass + RECORD_S[s.hd, s.kp, s.qp] * self.records(p0)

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
        return regions([("bias", 256 * self.nb), ("st", 64)] + ([("gate", 16 * self.nb)] if self.shape.gate else []))

    @property
    def _p_bytes(self) -> int:
        """Bytes of a group's P panels (its records x the row blocks) and of l behind them."""
        return self.nb * (self.shape.rg * PANEL + 64)

    @property
    def _t_bytes(self) -> int:
        """Bytes of a batch's tiles: a quarter of the group's records x the row blocks."""
        return self.nb * self.shape.rg // 4 * 256

    @property
    def _o_bytes(self) -> int:
        """Bytes of o: fp32 of the queries' values."""
        return self.nb * self.shape.nd * 256

    @property
    def _out_bytes(self) -> int:
        """Bytes of a core's output of a pass: the O GEMM's panels of its queries."""
        return self.nb * self.shape.nd * PANEL

    @property
    def _stack(self) -> int:
        """Bytes of a core's stack: with hi + lo Q the scores' loop keeps vectors there, and the rare part's frame lies on
        top of it."""
        return 2048 * self.shape.qp

    @property
    def _in_out(self) -> bool:
        """Whether P, l and the batch's tiles lie in the output object (``l1_layout``)."""
        return self._o_bytes == 2 * REGION

    def l1_layout(self) -> dict[str, list[int]]:
        """Core byte addresses by 16 KB region, so that the loads and stores of one cycle lie in different ones (Q | K |
        the tiles, P | V | o's two halves: a pair's first and second row blocks), and what the streams fill meanwhile in
        another where one is free.

        64 queries of 128 dims: L1 holds no output object beside the rest: P, l and the batch's tiles lie in it (``fin``
        has read l when it writes the output). A cache group is an even number of objects on a stream, so the streams'
        first objects hold the V of a group's first d-block pairs and their second ones the others': o begins half a
        region off, its first pairs in regions 1 and 2, its last in 2 and 3, the first objects in region 3 and the
        second in region 1 (~100 of a group's ~3650 cycles are bank conflicts, ~290 with the four in region 1)."""
        q, qb, objs = self._stack, self.nb * self.shape.qunit, 2 * OBJ
        if self._in_out:
            out = q + qb
            second = out + self._out_bytes
            o = second + objs
            first = o + self._o_bytes
            ws = first + objs
            assert self._p_bytes + self._t_bytes <= self._out_bytes and ws + self.workspace()["size"] <= 4 * REGION
            return {"ga_q": [q], "ga_or": [out], "ga_a": [first, second], "ga_b": [first + OBJ, second + OBJ],
                    "ga_ws": [ws], "ga_wo": [o]}
        a, t, o = REGION, 2 * REGION, 3 * REGION - self._o_bytes // 2  # (o: a half on either side of 3 REGION)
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
        s, step = self.shape, self._stream_step // PANEL
        return _ATTN.render(p=self.pfx, w=Attr(self.workspace()), ND=s.nd, KP=s.kp, QP=s.qp, NB=self.nb, TOP=TOP,
                            RAISE=RAISE, BASE=BASE, H=H, S=S, RAISE_BITS=int(np.array(RAISE, bfloat16).view(np.uint16)),
                            GATE=s.gp > 0, HGATE=s.gate, SINK=s.sink, HEADS=self.turns.heads, QH=s.qh,
                            TO=self._p_bytes if self._in_out else 0, DS=step, DV=step - s.rg, V_ROWS=self._v_rows, INK=False,
                            STEPS=scores_steps(s.kp, s.qp), tri=f"{mask64(lambda q, k: k > q):016X}", ablate=self.ablate)

    @property
    def _v_rows(self) -> list[int]:
        """The rows of ND panels (V records) of a stream's half of a V object in the order of the memtile's walk: that of
        P's batches. Those of hi + lo K are a K object of either stream: with a record an object (128 dims a head) records
        0 and 2 of a half, then 1 and 3."""
        return [0, 2, 1, 3] if (self.shape.kp, self.shape.nd) == (2, 16) else list(range(64 // self.shape.nd))

    # the arguments

    @property
    def tokens(self) -> int:
        """The tokens of QS and A: T, to whole blocks of token groups."""
        return self.blocks * self.turns.groups * 8 * self.nb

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
        return SLOT // 2 * self.nb * self.shape.qunit // BLOCK

    @property
    def _g_halves(self) -> int:
        """A stream's halves of a pass's gates."""
        return self._q_halves if self.shape.gp else 2 if self.shape.gate else 0

    def get_design(self) -> Module:
        p, s, t, nb = self.pfx, self.shape, self.turns, self.nb
        bf, i32 = bfloat16, np.int32
        u_ty = array((OBJ // 2,), bf)
        l3_ty = array(((s.kp + 1) * BLOCK // 2,), bf)
        q_ty = array((nb * s.qunit // 2,), bf)
        out_ty = array((self._out_bytes // 2,), bf)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        o_ty = array((self._o_bytes // 4,), np.float32)
        pp_ty = out_ty if self._in_out else array((self._p_bytes // 2,), bf)
        t_ty = out_ty if self._in_out else array((self._t_bytes // 2,), bf)
        k_pick = Kernel(f"{p}_pick", [u_ty, q_ty, i32, i32])
        k_init = Kernel(f"{p}_init", [ws_ty, o_ty, q_ty, pp_ty, t_ty, i32, i32, i32])
        k_qk = Kernel(f"{p}_qk", [q_ty, u_ty, ws_ty, i32, i32])
        k_pv = Kernel(f"{p}_pv", [u_ty, ws_ty, o_ty, i32, i32])
        k_fin = Kernel(f"{p}_fin", [ws_ty, o_ty, q_ty, out_ty])
        k_gate = Kernel(f"{p}_gate", [u_ty, ws_ty, i32, i32]) if s.gate else None
        k_sink = Kernel(f"{p}_sink", [u_ty, ws_ty, i32, i32]) if s.sink else None
        p_fg, p_fo = ScratchpadParameter(self._pn(P_FG), i32), ScratchpadParameter(self._pn(P_FO), i32)
        p_t = ScratchpadParameter(self.t_param, i32) if self.t_param else None
        # (a stream's L1 objects of a pass's Q units, of its gates)
        n_q, n_g = (sum(self._periods(n)) * BLOCK // OBJ for n in (self._q_halves, self._g_halves))
        m = s.pg // (8 * nb)  # (token groups a cache group)
        gc = t.groups // m  # (cache groups of a pass's token groups)

        # a slot's streams from its columns' shims, through their memtiles
        streams = [(k, x) for k in range(SLOTS) for x in range(2)]
        col = {(k, x): 2 * k + x for k, x in streams}
        l3 = {kx: ObjectFifo(l3_ty, name=f"ga_l{'ab'[kx[1]]}{kx[0]}", depth=2) for kx in streams}
        l1 = {kx: l3[kx].cons(depth=4).forward(tile=Tile(col[kx], 1), obj_type=u_ty, depth=2,
                                               name=f"ga_{'ab'[kx[1]]}{kx[0]}") for kx in streams}
        o3 = [ObjectFifo(array((ROWS * self._out_bytes // 2,), bf), name=f"ga_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([self._out_bytes // 2 * r for r in range(ROWS)], tile=Tile(c, 1), depths=[1] * ROWS,
                                obj_types=[out_ty] * ROWS, names=[f"ga_or{c}_{r}" for r in range(ROWS)])
              for c in range(COLS)]

        def core(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, pick: Kernel, init: Kernel,
                 qk: Kernel, pv: Kernel, fin: Kernel, gate: Kernel | None, sink: Kernel | None, q: Buffer, ws: Buffer,
                 wo: Buffer, *rest: Buffer | ScratchpadParameter | int | None) -> None:
            *sc, fg, _fo, t_p, x, me, group, head, j_head = rest
            assert isinstance(group, int)

            def own(n: int, fn: Kernel, to: Buffer, arg: int) -> None:  # (of n objects of the core's stream its own part)
                for i in range_(n):
                    u = (a_h.acquire(1), b_h.acquire(1))[x]
                    fn(u, to, i, arg)
                    a_h.release(1)
                    b_h.release(1)

            for _ in forever_():
                if s.sink:
                    own(s.objects * BLOCK // OBJ, sink, ws, head)
                n_block = self.blocks if t_p is None else ceildiv_i32(t_p.read(), 8 * nb * t.groups)
                for b in range_(n_block):
                    for _turn in range_(t.turns, unroll=False) if t.turns > 1 else (0,):
                        own(n_q, pick, q, me)
                        out = o_h.acquire(1)
                        # (the parameters read after the dispatch's first object: the host wrote them before the fills)
                        first = fg.read() - 1  # (the pass's groups before the chunk's)
                        last = self.T // s.pg if t_p is None else t_p.read() // s.pg
                        n = first + arith.minimum((b + 1) * gc, last)
                        init(ws, wo, q, *(sc or (out, out)), first + b * gc + group // m, n,
                             nb * (group % m))
                        for g in range_(n):
                            for j in range(4):  # (the batches: a K object of one of the streams, hi + lo: of both)
                                of = (a_h, b_h) if s.kp == 2 else (a_h, b_h)[j % 2:][:1]
                                ks = [f.acquire(1) for f in of]
                                qk(q, ks[0], ws, j, g)
                                for f in of:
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
        l1_types = {"ga_q": q_ty, "ga_ws": ws_ty, "ga_wo": o_ty} | (
            {} if self._in_out else {"ga_pp": pp_ty, "ga_t": t_ty})
        for c in range(COLS):
            k, j = divmod(c, 2)
            _, first, group = t.turn(k, 0)
            for r in range(ROWS):
                i = ROWS * j + r
                head, g = t.core(i)
                bufs = [Buffer(ty, name=f"{n}{c}_{r}") for n, ty in l1_types.items()]
                workers.append(Worker(core, [l1[k, 0].cons(depth=2), l1[k, 1].cons(depth=2), o1[c][r].prod(),
                                             k_pick, k_init, k_qk, k_pv, k_fin, k_gate, k_sink, *bufs, p_fg, p_fo, p_t,
                                             *divmod(i, SLOT // 2), group + g, first + head, head],
                                      tile=Tile(c, 2 + r), stack_size=self._stack,
                                      while_true=False))

        def seq(QS: RuntimeData, KV: RuntimeData, A: RuntimeData, *rest: RuntimeData | list[ObjectFifoHandle]) -> None:
            *sk, lh, oh = rest
            assert isinstance(lh, list) and isinstance(oh, list)
            self._sequence(QS, KV, A, *sk, lh=dict(zip(streams, lh, strict=True)), oh=oh, p_fg=p_fg, p_fo=p_fo)

        rt = Runtime(seq, [*(array((n,), bf) for n in (self.n_qs, self.n_kv, self.n_a, *([self.n_sk] * s.sink))),
                           [l3[kx].prod(tile=Tile(col[kx], 0)) for kx in streams],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        module = Program(rt, workers=workers).resolve_program()
        lay = self.l1_layout()

        def at(name: str) -> list[int] | None:
            return next((v for k, v in lay.items() if name.startswith(k)), None)

        pin_l1_buffers(module, fifo=lambda name, depth: at(name), buffer=lambda name: (at(name) or [None])[0])
        # (a half's rows, records or row blocks, of ``row`` elements: pairs of d-blocks of ``pair``)
        row, pair = s.unit // 4, PANEL
        k_walk = [(BLOCK // 4 // row, 2 * row), (s.nd // 2, pair), (2, row), (pair, 1)]
        in_order = self._v_rows == list(range(BLOCK // 2 // row))
        v_walk = [(s.nd // 2, pair), *([(BLOCK // 2 // row, row)] if in_order else [(2, row), (2, 2 * row)]), (pair, 1)]
        walk_parts(module, {f"ga_l{'ab'[x]}{k}" for k, x in streams},
                   [(BLOCK // 2, w) for w in [k_walk] * s.kp + [v_walk]])
        return module

    def _blocks(self) -> Iterable[int]:
        """The runtime sequence's blocks, with ``periodic`` their middle a periodic region (``fused.repeat``) after the
        first two (no part of the chunk's later groups in the first), a last one short of token groups on its own."""
        short = self.T < self.tokens
        return repeat.periodic(self.blocks, head=2, tail=int(short)) if self.periodic else range(self.blocks)

    def _sequence(self, QS: RuntimeData, KV: RuntimeData, A: RuntimeData, SK: RuntimeData | None = None, *,
                  lh: dict[tuple[int, int], ObjectFifoHandle], oh: list[ObjectFifoHandle], p_fg: ScratchpadParameter,
                  p_fo: ScratchpadParameter) -> None:
        s, t, nb = self.shape, self.turns, self.nb
        n_qs, n_kv, n_a = self.n_qs, self.n_kv, self.n_a
        heads, uw, aw = COLS * s.qh, s.qunit // 2, PANEL // 2 * s.nd  # (bf16: a Q unit or gates, a unit of A)
        qw = COLS * s.tgu // 2  # (bf16 of 8 tokens in QS)
        gc = t.groups * 8 * nb // s.pg

        def rows(size: int, turn: tuple[int, int], start: int, *, repeats: int, j: int, step: int, unit: int
                 ) -> TensorAccessPattern:
            """The units (``unit`` elements, the heads' side by side, 8 tokens' ``step`` apart, from ``start`` on) of the
            queries of a (slot, turn)'s column j, [core][row block], in ``repeats`` blocks."""
            _, first, group = t.turn(*turn)
            head, g, along = t.column(j)
            return TensorAccessPattern((size,), start + nb * (group + g) * step + (first + head) * unit,
                                       [repeats, ROWS, nb, unit] if along else [repeats, 1, nb * ROWS, unit],
                                       [nb * t.groups * step if repeats > 1 else 0, unit if along else 0, step, 1])

        def gate_rows(turn: tuple[int, int], b: int, x: int) -> TensorAccessPattern:
            """The rows of BLOCK / 4 bytes that end with the gates of a (slot, turn)'s heads, of the 8 groups of 8 tokens
            of stream x's cores."""
            _, first, group = t.turn(*turn)
            at = nb * (b * t.groups + group + t.column(x)[1]) * qw + heads * uw + 8 * (first + t.heads)
            return TensorAccessPattern((n_qs,), at - BLOCK // 8, [1, 1, nb, BLOCK // 8], [0, 0, qw, 1])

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
            chained_fill(oh[c], A, [rows(n_a, (k, u), 0, repeats=self.blocks, j=j, step=heads * aw, unit=aw)
                                    for u in range(t.turns)], tg, wait=True)
        inflight = []
        for b in self._blocks():
            own = min((b + 1) * gc, self.T // s.pg) - 1  # (the chunk's groups of the pass after its first)
            for u in range(t.turns):
                tp = TaskGroup()
                for (k, x), f in lh.items():
                    h = t.turn(k, u)[0]
                    q, *gates = [ChainPart(QS, rows(n_qs, (k, u), b * t.groups * nb * qw + z * heads * uw, repeats=1,
                                                    j=x, step=qw, unit=uw)) for z in range(1 + (s.gp > 0))]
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
