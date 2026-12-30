"""``InkGroupAttnOperator``: Inkling's prefill attention a cache group at a time (``groups``' cores and kernels: 32
queries of one query head a core, single Q and K, a KV head's two streams for the 8 cores of a slot), with its relative
bias, its rows' sinks and, for a sliding-window visit, its window.

A pass takes a block of 256 tokens (8 token groups of 32) of one query head per slot: 6 passes a block (2 KV heads of 3
query heads a slot). It streams the cache groups in order: the far ones, then ``NEAR`` near ones: those from ``WG`` groups
(1024 positions) before the block's first up to its last, whatever the position, the only ones a query sees within the
relative bias's 1024 distances. A sliding-window visit streams the near ones alone, the keys 1024 or more positions
before a query masked in the window's first group; a full one the far ones too, from position 0 on (at least one: a BD's
length), without bias. Groups before position 0 (the caches start with a guard of ``WG`` groups) and after a core's own
are skipped, their objects consumed. A chunk at position 0 (``first``) streams none before group 0: block b its last
4 b + 4 near groups up to ``NEAR``, no far one before block 5. The cores tell it by its position: one design for both.

The bias. T = R E of a row block's R panels (16 dims, hi + lo) and the table E's: scores of the row's 1024 distances,
by tiles of 8 distances. E lies in DDR as panels [entry tile][dim block 2] by falling distance, an object of 8 tiles a near
group (``e_table``): object j holds the distances 1023 - 64 j .. 960 - 64 j, zeros past the table on either side. A core
keeps the last ``RING`` objects in a ring: what its 32 queries need of a group, 96 distances, ends 32 tg distances (its token
group tg of the block) before the object that came with the group. Per batch of 16 keys T is computed on the MMUL for the 4
row blocks (three entry tiles each, from the row block's own tile on), and each row of a bias tile is a window of 8 of its
row of T, one entry further a row (``shear``): the score accumulators start there, so the bias costs no pass over the
scores.

Every object of the streams is ``OBJ`` bytes, two rows of 8 pieces of 144 bytes in DDR, moved by one memtile walk to 8
pairs of pieces: a batch's two K records, two V records, a pair of row blocks' Q units, half an object's E [hi | lo], so
that all of them follow each other in any order. Of a cache object's four, stream A takes the first and the third, stream
B the others; E goes on stream A, two objects ahead of their two groups (an even number: the objects of the two streams'
FIFOs, two each in L1, keep a constant distance). A pass's head on each stream: its cores' Q units, their R panels, their
rows' sinks (the prep's QS, ``ink.InkPrepOperator``).

L1 (``l1_layout``) holds all of it with the bias tiles in the output buffer (one: the pass's end writes the output there)
and the ring in halves over three regions."""

import math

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
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...operators import bfp16
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, MAX_BD_ITER, ROWS, ceildiv_i32, stream_walk
from ...operators.fused import repeat
from ...operators.kernel_source import kernel_prefix
from ...operators.l1_layout import L1_BYTES, REGION, pin_l1_buffers
from ...operators.util import Attr, mask64, regions
from .groups import _ATTN, KAPPA, OBJ, PANEL, SLOT, SLOTS, TOP, H, S, scores_steps
from .ink import HEADS, QS_UNITS
from .shape import P_IF, P_INO, P_P8, P_SW, Shape

# a row's reference stays where its largest score of its first keys lies at A = FRESH (scores of clipped queries and keys, of
# any sign: few rows move); RAISE: the A of a score that moves it; BASE: the exponent base of P, a square,
# below every A that counts beside the least reference's (2^v is exact from the base on)
FRESH, RAISE, BASE = (TOP - 16, TOP + 48), 224, 121
NB = 4  # a core's row blocks of 8 queries
BLOCK_T = 256  # tokens of a pass's block: SLOT token groups of 8 NB
REL = 1024  # the distances of the relative bias, the window of a sliding-window visit
HEAD_OBJS = SLOT // 4 * NB + 3  # objects of a pass's head on a stream: the Q units' pairs, two of R, one of sinks
RING = 6  # objects of E a core holds
E_BACK = 4  # of them before a near group's own pair: what the first one's window needs
HALF_E = OBJ // 2  # bytes of a half of one: 4 entry tiles
PASS_S, NEAR_S, FAR_S = 58e-6, 2.3e-6, 1.46e-6  # the time of a pass with ``NEAR`` near groups, of one of them, of a far one
PASSES_IN_FLIGHT = 2  # passes whose fills are queued at a time


def tiles_steps() -> list[tuple[str, str] | tuple[int, str, str]]:
    """The statements of the bias tiles' loop (``groups.cc.jinja``; an iteration a row block): (a stream, its next panel);
    (a chain, a panel of R, one of E): their product."""
    chain = [("h0", "e{}0"), ("l0", "e{}0"), ("h1", "e{}1"), ("l1", "e{}1"), ("h0", "f{}0"), ("h1", "f{}1")]
    macs = [(i, r, e.format(i)) for t in range(len(chain) + 4) for i in range(3) if 0 <= t - 2 * i < len(chain)
            for r, e in chain[t - 2 * i:][:1]]
    left = {"rs": ["h0", "h1", "l0", "l1"], "es": [f"{z}{i}{d}" for i in range(3) for z in "ef" for d in "01"]}
    steps = []
    for mac in macs:
        for name, panel in (("rs", mac[1]), ("es", mac[2])):
            while panel in left[name]:
                steps.append((name, left[name].pop(0)))
        steps.append(mac)
    return steps


class InkGroupAttnOperator(ArtcOperator):
    """The attention of T tokens at p0, a cache group's start, on the cache that already holds their K and V (module
    docstring). Runtime sequence: QS (the prep's parts of ``sub`` tokens one after another), KV (the visit's caches from
    their guard of ``WG`` groups on: ``kv_bytes`` a KV head, ``kv_pad`` past them), A (T x the query heads x hd as bfp16
    panels [T / 8][head][hd / 8]), E (``e_table``). ``swa``: a sliding-window visit (its positions, ``REL``), ``wrap``:
    its caches a ring of that many groups. Parameters ``params``; with ``t_param`` the cores read T from that scratchpad
    parameter (one design for every T), with ``periodic`` the runtime sequence's middle is a periodic region
    (``fused.repeat``). ``first``: the item of a chunk at position 0, and of no other."""

    pfx = kernel_prefix("pig")
    STACK = 1920

    def __init__(self, *, T: int, shape: Shape, kv_bytes: int, kv_pad: int = 0, sub: int = 0, swa: int = 0, wrap: int = 0,
                 t_param: str = "", periodic: bool = False, first: bool = False, ablate: tuple[str, ...] = ()):
        s = shape
        assert (s.hd, s.kp, s.qp, s.pp, s.per, s.used) == (128, 1, 1, 1, 1, 2 * 2 * OBJ), s
        assert T % s.pg == 0 and T <= MAX_BD_ITER * BLOCK_T and swa in (0, REL), (T, swa)
        self.sub = sub or T
        assert T % self.sub == 0 and (self.sub == T or self.sub % (BLOCK_T // 2) == 0), (T, sub)
        self.T, self.shape, self.kv_bytes, self.kv_pad, self.swa, self.wrap = T, s, kv_bytes, kv_pad, swa, wrap
        self.t_param, self.periodic, self.first, self.ablate = t_param, periodic, first, tuple(ablate)
        self.blocks = -(-T // BLOCK_T)
        self.wg, self.gc = REL // s.pg, BLOCK_T // s.pg  # (cache groups: of the bias's reach, of a block)
        self.near = self.wg + self.gc
        super().__init__()

    @property
    def turns(self) -> int:
        """The passes of a block."""
        return COLS // SLOTS * HEADS

    def skipped(self, b: int) -> int:
        """The near groups that a pass of block b does not stream (``first``: those before position 0)."""
        return max(0, self.wg - self.gc * b) if self.first else 0

    def far_groups(self, p0: int) -> int:
        """The far groups that the passes of an item at p0 stream."""
        if self.first:
            return 0 if self.swa else self.turns * self.gc * math.comb(max(0, self.blocks - self.wg // self.gc), 2)
        far = 0 if self.swa else self.blocks * max(1, p0 // self.shape.pg - self.wg) + self.gc * math.comb(self.blocks, 2)
        return self.turns * far

    def seconds(self, p0: int) -> float:
        """The time of an item at p0."""
        none = self.turns * sum(self.skipped(b) for b in range(self.blocks))
        return PASS_S * self.n_pass + FAR_S * self.far_groups(p0) - NEAR_S * none

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    # the cores' buffers

    def workspace(self) -> dict[str, int]:
        return regions([("bias", 256 * NB), ("st", 128), ("sk", 32 * NB), ("ring", 64), ("win", 3 * HALF_E)])

    @property
    def _out_bytes(self) -> int:
        return NB * self.shape.nd * PANEL

    def l1_layout(self) -> dict[str, int | list[int]]:
        """Core byte addresses by 16 KB region: the stack, Q (R behind it) and P in the first, the streams' objects and
        the workspace in the second, the output object with the bias tiles, o's first half in the third, o's second half
        and the tiles in the last; the ring's halves in what is left of the first three."""
        s = self.shape
        q = self.STACK
        pp = q + NB * (s.qunit + 4 * PANEL)
        assert pp + NB * (s.rg * PANEL + 64) <= REGION, pp
        a, out, o = REGION, 2 * REGION, 3 * REGION - 32 * NB * s.nd * 4
        ws = a + 4 * OBJ
        t = o + 64 * NB * s.nd * 4
        return {"gi_q": q, "gi_pp": pp, "gi_a": [a, a + OBJ], "gi_b": [a + 2 * OBJ, a + 3 * OBJ], "gi_ws": ws, "gi_or": [out],
                "gi_wo": o, "gi_t": t}

    def _l1(self, name: str) -> int:
        """The byte address of ``l1_layout``'s ``name`` (a list's: of its first object)."""
        at = self.l1_layout()[name]
        return at[0] if isinstance(at, list) else at

    def ring(self) -> list[int]:
        """The byte addresses of the halves of the ring's objects (two an object)."""
        ws, out, o, t = self._l1("gi_ws"), self._l1("gi_or"), self._l1("gi_wo"), self._l1("gi_t")
        free = [(self._l1("gi_pp") + NB * (self.shape.rg * PANEL + 64), REGION),
                (ws + self.workspace()["size"], 2 * REGION), (out + 512 * NB, out + self._out_bytes),
                (out + self._out_bytes, o), (t + 768 * NB, L1_BYTES - 512)]
        at = [x for a, b in free for x in range(-(-a // 64) * 64, b - HALF_E + 1, HALF_E)]
        assert len(at) >= 2 * RING, at
        return at[:2 * RING]

    def get_kernel_src(self) -> str:
        s, w = self.shape, self.workspace()
        ws = self._l1("gi_ws")
        return _ATTN.render(p=self.pfx, w=Attr(w), ND=s.nd, KP=1, QP=1, NB=NB, TOP=TOP, RAISE=RAISE, BASE=BASE, H=H, S=S,
                            RAISE_BITS=int(np.array(RAISE, bfloat16).view(np.uint16)), GATE=False, HGATE=False, SINK=False,
                            HEADS=1, QH=HEADS, TO=0, DS=2 * OBJ // PANEL, DV=0, V_ROWS=[0, 1, 2, 3],
                            STEPS=scores_steps(1, 1), T_STEPS=tiles_steps(),
                            tri=f"{mask64(lambda q, k: k > q):016X}", INK=True, SWA=self.swa, NEAR=self.near, WG=self.wg,
                            BLOCK_PG=self.gc, RING=[a - ws for a in self.ring()], UNITS=math.log2(KAPPA) - BASE, FRESH=FRESH,
                            ablate=self.ablate)

    # the arguments

    @property
    def n_pass(self) -> int:
        return self.blocks * self.turns

    @property
    def tokens(self) -> int:
        """The tokens of A, and of QS where it is one part: T, to whole blocks."""
        return self.blocks * BLOCK_T

    @property
    def n_qs(self) -> int:
        """bf16 of QS (a short part's columns are read ``BLOCK_T`` / 2 tokens at a time: past the last one's)."""
        return (COLS * self.T + max(0, self.tokens - self.sub)) // 8 * QS_UNITS * self.shape.qunit // 2

    @property
    def n_kv(self) -> int:
        return (self.shape.kvh * self.kv_bytes + self.kv_pad) // 2

    @property
    def n_a(self) -> int:
        return self.tokens * COLS * HEADS * self.shape.hd * 9 // 16

    @property
    def n_e(self) -> int:
        return self.near * OBJ // 2

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.n_qs,), bfloat16),
                ArgSpec("in", (self.n_kv,), bfloat16, heads=self.shape.kvh, pitch=self.kv_bytes, bound=True),
                ArgSpec("out", (self.n_a,), bfloat16), ArgSpec("in", (self.n_e,), bfloat16)]

    def e_table(self, E: np.ndarray) -> np.ndarray:
        """The E argument (bf16) of a layer's relative-bias table E (16, extent) fp32: per near group an object [hi, lo]
        [entry tile 8][dim block 2] of panels [entry 8][dim 8], the entries by falling distance from ``REL`` - 1 on (zeros:
        distances past the table, before 0)."""
        rel, ext = E.shape
        assert rel == 16 and ext <= REL
        x = np.zeros((64 * self.near, 16), np.float32)
        x[REL - 1 - np.arange(ext)] = E.T
        hi = bfp16.values(x)
        tiles = np.stack([bfp16.block_bytes(v.reshape(-1, 8, 8, 2, 8)) for v in (hi, x - hi)], 1)
        # (near group, plane, tile, entry, dim block, 9)
        return np.ascontiguousarray(tiles.transpose(0, 1, 2, 4, 3, 5)).reshape(-1).view(bfloat16)

    def params(self, p0: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk at p0: p0 / 8 (the cores'), the bf16 offset of its first near group in the
        KV argument, a full visit's far groups of the first block (at least one)."""
        s = self.shape
        g = p0 // s.pg
        assert p0 % s.pg == 0 and self.first == (p0 == 0), (p0, self.first)
        if self.swa:
            return {P_P8: p0 // 8, P_SW: s.group // 2 * (g % self.wrap if self.wrap else g)}
        at = {P_P8: p0 // 8, P_INO: s.group // 2 * g}
        return at if self.first else at | {P_IF: max(1, g - self.wg)}  # (``first``: no command reads it)

    # the design

    def get_design(self) -> Module:
        p, s = self.pfx, self.shape
        bf, f32, i32 = bfloat16, np.float32, np.int32
        lay, w = self.l1_layout(), self.workspace()
        u_ty = array((OBJ // 2,), bf)
        q_ty = array(((self._l1("gi_pp") - self._l1("gi_q")) // 2,), bf)
        out_ty = array((self._out_bytes // 2,), bf)
        pp_ty = array((NB * (s.rg * PANEL + 64) // 2,), bf)
        ws_ty = array((w["size"] // 4,), f32)
        o_ty = array((64 * NB * s.nd,), f32)
        t_ty = array((192 * NB,), f32)
        k_pick = Kernel(f"{p}_pick", [u_ty, ws_ty, q_ty, i32, i32])
        k_ering = Kernel(f"{p}_ering", [u_ty, ws_ty])
        k_init = Kernel(f"{p}_init", [ws_ty, o_ty, q_ty, pp_ty, t_ty, out_ty] + [i32] * 5)
        k_qk = Kernel(f"{p}_qk", [u_ty, ws_ty, i32, i32])
        k_pv = Kernel(f"{p}_pv", [u_ty, ws_ty, o_ty, i32])
        k_fin = Kernel(f"{p}_fin", [ws_ty, o_ty, q_ty, out_ty])
        p_p8 = ScratchpadParameter(P_P8, i32)
        p_at = ScratchpadParameter(P_SW if self.swa else P_INO, i32)
        p_t = ScratchpadParameter(self.t_param, i32) if self.t_param else None
        p_far = None if self.swa else ScratchpadParameter(P_IF, i32)

        streams = [(k, x) for k in range(SLOTS) for x in range(2)]
        col = {(k, x): 2 * k + x for k, x in streams}
        walk = stream_walk(OBJ // 2, [(8, PANEL), (2, OBJ // 4), (PANEL, 1)])
        l3 = {kx: ObjectFifo(u_ty, name=f"gi_l{'ab'[kx[1]]}{kx[0]}", depth=2) for kx in streams}
        l1 = {kx: l3[kx].cons(depth=8).forward(tile=Tile(col[kx], 1), obj_type=u_ty, depth=2, to_stream=walk,
                                               name=f"gi_{'ab'[kx[1]]}{kx[0]}") for kx in streams}
        o3 = [ObjectFifo(array((ROWS * self._out_bytes // 2,), bf), name=f"gi_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([self._out_bytes // 2 * r for r in range(ROWS)], tile=Tile(c, 1), depths=[1] * ROWS,
                                obj_types=[out_ty] * ROWS, names=[f"gi_or{c}_{r}" for r in range(ROWS)])
              for c in range(COLS)]

        def core(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, pick: Kernel, ering: Kernel,
                 init: Kernel, qk: Kernel, pv: Kernel, fin: Kernel, q: Buffer, pp: Buffer, ws: Buffer, wo: Buffer,
                 t: Buffer, p8: ScratchpadParameter, t_p: ScratchpadParameter | None, _at: ScratchpadParameter,
                 _far: ScratchpadParameter | None, x: int, me: int, *_ring: Buffer) -> None:
            for _ in forever_():
                for b in range_(self.blocks if t_p is None else ceildiv_i32(t_p.read(), BLOCK_T)):
                    for _turn in range_(self.turns, unroll=False):
                        for i in range_(HEAD_OBJS):
                            u = (a_h.acquire(1), b_h.acquire(1))[x]
                            pick(u, ws, q, i, me)
                            a_h.release(1)
                            b_h.release(1)
                        out = o_h.acquire(1)
                        # (the parameters read after the dispatch's first object: the host wrote them before the fills)
                        lead = p8.read() // (s.pg // 8) - self.wg
                        first = arith.eq(lead, -self.wg)
                        before = b * self.gc - self.wg  # (at position 0: < 0, the groups before it)
                        none = arith.select(first, arith.maximum(0 - before, 0), 0)
                        far = 0 if self.swa else arith.select(first, arith.maximum(before, 0),
                                                              arith.maximum(lead, 1) + b * self.gc)
                        groups = self.T // s.pg if t_p is None else t_p.read() // s.pg
                        init(ws, wo, q, pp, t, out, SLOT // 2 * x + me, b, groups, far - none, lead)
                        for _ in range_(arith.minimum(none, E_BACK)):
                            ering(a_h.acquire(1), ws)
                            a_h.release(1)
                        for g in range_(far + self.near - none):
                            j = g - far
                            pair = (j >= 0) & arith.eq(j & 1, 0)
                            for _ in range_(pair * 2):  # (two near groups' E)
                                ering(a_h.acquire(1), ws)
                                a_h.release(1)
                            for i in range(2):
                                k = a_h.acquire(1)
                                b_h.acquire(1)
                                qk(k, ws, 2 * i, g)
                                qk(k, ws, 2 * i + 1, g)
                                a_h.release(1)
                                b_h.release(1)
                            for i in range(2):
                                v = a_h.acquire(1)
                                b_h.acquire(1)
                                pv(v, ws, wo, i)
                                a_h.release(1)
                                b_h.release(1)
                        fin(ws, wo, q, out)
                        o_h.release(1)

        workers = []
        # (the ring's halves outside the output object are no buffer's: placeholders keep the compiler's own out of them)
        holes = {f"gi_h{i}_": a for i, a in enumerate(self.ring()) if not 0 <= a - self._l1("gi_or") < self._out_bytes}
        lay |= holes
        types = {"gi_q": q_ty, "gi_pp": pp_ty, "gi_ws": ws_ty, "gi_wo": o_ty, "gi_t": t_ty}
        half_ty = array((HALF_E // 4,), f32)
        for c in range(COLS):
            k, x = divmod(c, 2)
            for r in range(ROWS):
                bufs = [Buffer(ty, name=f"{n}{c}_{r}") for n, ty in types.items()]
                rest = [Buffer(half_ty, name=f"{n}{c}_{r}") for n in holes]
                workers.append(Worker(core, [l1[k, 0].cons(depth=2), l1[k, 1].cons(depth=2), o1[c][r].prod(), k_pick, k_ering,
                                             k_init, k_qk, k_pv, k_fin, *bufs, p_p8, p_t, p_at, p_far, x, r, *rest],
                                      tile=Tile(c, 2 + r), stack_size=self.STACK,
                                      while_true=False))

        def seq(QS: RuntimeData, KV: RuntimeData, A: RuntimeData, E: RuntimeData, lh: list[ObjectFifoHandle],
                oh: list[ObjectFifoHandle]) -> None:
            self._sequence(QS, KV, A, E, lh=dict(zip(streams, lh, strict=True)), oh=oh, p_at=p_at, p_far=p_far)

        rt = Runtime(seq, [*(array((n,), bf) for n in (self.n_qs, self.n_kv, self.n_a, self.n_e)),
                           [l3[kx].prod(tile=Tile(col[kx], 0)) for kx in streams],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        module = Program(rt, workers=workers).resolve_program()

        def at(name: str) -> int | list[int] | None:
            return next((v for k, v in lay.items() if name.startswith(k)), None)

        pin_l1_buffers(module, fifo=lambda name, depth: at(name), buffer=at)
        return module

    def _sequence(self, QS: RuntimeData, KV: RuntimeData, A: RuntimeData, E: RuntimeData, *,
                  lh: dict[tuple[int, int], ObjectFifoHandle], oh: list[ObjectFifoHandle], p_at: ScratchpadParameter,
                  p_far: ScratchpadParameter | None) -> None:
        s, ob = self.shape, OBJ // 2
        n_kv, grp, uw, aw = self.n_kv, s.group // 2, s.qunit // 2, PANEL // 2 * s.nd

        def head(b: int, h: int, x: int) -> list[TensorAccessPattern]:
            """The Q units, R panels and sinks of query head h's rows of stream x's cores in block b."""
            t = b * BLOCK_T + x * BLOCK_T // 2
            part = min(t // self.sub, self.T // self.sub - 1)  # (past a short chunk's end: any bytes)
            t -= part * self.sub
            c, j = divmod(h, HEADS)
            at = ((part * COLS + c) * self.sub + t) // 8 * QS_UNITS * uw
            ink = at + HEADS * uw
            return [TensorAccessPattern((self.n_qs,), o, [1, 1, SLOT // 2 * NB, n], [0, 0, QS_UNITS * uw, 1])
                    for o, n in ((at + j * uw, uw), (ink + 2 * PANEL * j, 2 * PANEL), (ink + 6 * PANEL + 16 * j, PANEL))]

        def cache(h: int, x: int, first: int, n: int, times: int = 1) -> TensorAccessPattern:
            """Stream x's objects of n cache groups of KV head h from group ``first`` of the argument on, ``times`` such
            transfers."""
            return TensorAccessPattern((n_kv,), h * self.kv_bytes // 2 + first * grp + x * ob,
                                       [times, s.objects * n, 2, ob], [n * grp if times > 1 else 0, s.a_bytes // 2, 2 * ob, 1])

        sync_parameters()
        tg = TaskGroup()
        for c in range(COLS):
            k, x = divmod(c, 2)
            rows, line = SLOT // 2 * NB, COLS * HEADS * aw  # (of 8 tokens)
            oh[c].drain(A, TensorAccessPattern((self.n_a,), self.turns * k * aw + x * rows * line,
                                               [self.blocks, self.turns, rows, aw],
                                               [2 * rows * line if self.blocks > 1 else 0, aw, line, 1]), group=tg, wait=True)
        inflight = []
        # (a part of the prep: two blocks, a period)
        head_b = self.wg // self.gc + 2 if self.first else 2
        for b in repeat.periodic(self.blocks, head=head_b, tail=0) if self.periodic else range(self.blocks):
            none = self.skipped(b)
            far = self.gc * b  # (the cache groups, from the argument's first one on, before the pass's near ones)
            at, late = (far + none, max(0, far - self.wg)) if self.first else (far, far)
            hist, n_near = self.wg if self.first else 0, self.near - none
            for u in range(self.turns):
                tp = TaskGroup()
                for (k, x), f in lh.items():
                    h = self.turns * k + u
                    kvh = h // HEADS
                    parts = [ChainPart(QS, tap) for tap in head(b, h, x)]
                    if not (self.swa or self.first):
                        parts.append(ChainPart(KV, cache(kvh, x, self.wg, 1), length_parameter=p_far))
                    if x:  # (stream B: the rest of the pass's groups in one transfer)
                        n = n_near + (0 if self.swa else late)
                        parts.append(ChainPart(KV, cache(kvh, x, at if self.swa else hist, n), offset_parameter=p_at))
                        chained_fill(f, QS, parts, tp, wait=True)
                        continue
                    if late and not self.swa:
                        parts.append(ChainPart(KV, cache(kvh, x, hist, late), offset_parameter=p_at))
                    if none:
                        parts.append(ChainPart(E, TensorAccessPattern((self.n_e,), (none - E_BACK) * ob, [1, 1, E_BACK, ob],
                                                                      [0, 0, ob, 1])))
                    chained_fill(f, QS, parts, tp)
                    chained_fill(f, E, [
                        ChainPart(E, TensorAccessPattern((self.n_e,), none * ob, [n_near // 2, 1, 2, ob], [2 * ob, 0, ob, 1])),
                        ChainPart(KV, cache(kvh, x, at, 2, n_near // 2), offset_parameter=p_at)], tp, wait=True)
                inflight.append(tp)
                if len(inflight) >= PASSES_IN_FLIGHT:
                    inflight.pop(0).finish()
        for tp in inflight:
            tp.finish()
        tg.finish()


__all__ = ["InkGroupAttnOperator"]
