"""An MoE layer's gathered streams in the prefill: the rows each column's control stream reads at data-dependent
addresses (``ctl``: per group of ``CHAIN`` rows a block that rewrites the chain's row BDs and pushes it; the rows
straight into the column's core, one row an object).

- ``GatherNormOperator`` (the experts' inputs, XP): column c's chunks' rows of the residual x (bf16, its tokens per
  ``plan.Plan``) as RMSNorm(x) w panels, chunk k into the column's slot k: the post-attention norm's arithmetic
  (``prefill.norm``: bf16 x, 1 / rms as bf16 hi + lo) on each gathered token group of 8, so the panels match the
  norm's own panels (those of the router and the shared expert) for the same token. Only a chunk's groups of valid rows
  (the last one padded with the chunk's first token) are gathered and drained: the rest of its slot keeps finite panels
  of earlier layers and markers (``expert_gemm``'s ``bands``), whose outputs are never read. ``scales`` (Inkling's NVFP4
  experts): each row group's panels times its chunk's expert's gate / up scale (``group_scales``: per column a table
  after the norm weight in the weight object, which the core holds; 1 / rms times the scale before its hi + lo split).
  Chunk k's first block pushes its drain (BD set k % 2, released lock ``LOCKS`` k % 2; its block waits for chunk k - 2's
  drain by that lock), the last one with a token the sequence waits for. A chunk is of ``chunk`` pairs (the plan's).

  ``width`` (a hidden size padded to E columns, gpt-oss's 2880 to 3072): rows of ``width`` bf16 are gathered (the row
  source's pitch: ``streams``'), normed over ``width``, and their panels are E columns wide, ones past ``width`` (the
  constant column of GEMMs whose weights hold their biases). Eight such rows and their 1 / rms leave no L1 for a second
  buffer of rows, so the core takes a token group in halves (``HALF`` rows an x object, two of them: the next half
  arrives while this one's panels are computed), holds the weight object and writes the half's half panels (4 tokens x
  8 columns, 36 B), which the column's memtile joins into the group's panel rows, the drain's stream as above.
- ``CombineOperator`` (the experts' outputs): per token t of the chunk (column c: tokens c T / COLS ..) the delta w_s
  ds_t + sum_i w_i y_(pos[t, i]) as bf16 (the routed experts' rows of Y, gathered, and the shared expert's down ds; the
  weights fp32, as bf16 hi + lo products into an fp32 sum, rounded once), for the residual norm that adds it. Without a
  shared expert (``ds_pitch`` 0: Inkling's) a token's DS row is its weights alone and the sum starts from zero. Y's
  values are bf16 or, ``y_bfp16``, bfp16ebs8 blocks of 8, which the core multiplies by the weight on the MMUL
  (the weight's bfp16 hi and lo parts times the identity, two products on the fp32 sum's 8 x 8 tiles). A row of Y
  is read as its runs in its mini-block (``expert_gemm.ExpertGemmOperator.y_layout``: one per pass and C object,
  ``Y_BLOCK`` rows apart), through the column's memtile, which sends it on in output order. A token's ds row ends in
  its weights (``wt_row(K)`` fp32 [w_0 .. w_K-1, 0 .., w_s at ``shared_w(K)``, 0 ..]: 64 bytes for up to 8 experts, 128
  for up to 16, dedicated cache lines past the GEMM's outputs, which the host writes per layer): a column's input is one
  strided transfer.

Both read their per-layer lists from the host (``plan``): the gather norm the column's row groups (``groups``: bits 8 ..
of the scratchpad parameter ``expert_gemm.N_PARAM`` c), the combine the weights.
"""

from __future__ import annotations

import functools

import numpy as np
from ml_dtypes import bfloat16

from .. import _native, txn
from ..array.model import Module
from ..iron import (
    S2MM,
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
    sync_parameters,
)
from ..iron.controlflow import range_
from ..iron.device import Tile
from ..iron.registers import npu_maskwrite32, npu_sync, npu_write32
from ..iron.taplib import TensorAccessPattern
from ..iron.types import array
from ..operators import templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.chain import ChainPart, chained_fill
from ..operators.design import COLS, ceildiv_i32, stream_walk
from ..operators.kernel_source import kernel_prefix
from . import ctl
from .expert_gemm import N_GROUPS, N_PARAM, Y_BLOCK
from .plan import CHUNK, STRIP, Plan

CHAIN = 8  # rows per block (a token group)
HALF = CHAIN // 2  # (the gather norm's ``width``: the rows of an x object, half a group)
ROW_BDS = (6, 7, 9, 10, 11, 12, 13, 15)  # a chain's row BDs (the sequences' own: 0 .. 2)
BLOCK_BDS = (5, 14)
DRAIN_BDS, LOCKS = (4, 8), (2, 3)  # (the gather norm's per-chunk drains: two sets, a shim lock each)
DRAIN_WORDS = 2 * 6 + 3  # (a chunk's drain BD and push)

_SRC = templating.load("artlite/moe/gather.cc.jinja")


def shared_w(K: int) -> int:
    """The index of the shared expert's weight in a token's weights of the combine, after the K routed experts' (8 for K
    up to 8, 16 up to 16)."""
    assert 1 <= K <= 16, K
    return 8 if K <= 8 else 16


def wt_row(K: int) -> int:
    """fp32 per token of the combine's weights for K routed experts: whole cache lines up to past ``shared_w``."""
    return 2 * shared_w(K)


class _Gathered(ArtcOperator):
    """The common part: E (the hidden size), the row source rows' bytes, the control stream's BDs."""

    p = kernel_prefix("mg")

    plain = False  # (GatherNormOperator's: the rows not normed)

    width = 0  # (GatherNormOperator's: the rows' columns, normed into panels of E)

    half = False  # (GatherNormOperator's: the design of half token groups)

    scales = False  # (GatherNormOperator's: per row group a scale)
    n_groups = 0

    shared = True  # (the combine's: a shared expert's ds rows)

    y_bfp16 = False  # (the combine's: Y's rows as bfp16ebs8 blocks of 8 values)

    K = 8  # (the combine's experts per token: its weights' layout; the gather norm's source holds the combine's
    # kernels too, as for up to 8)

    def __init__(self, *, E: int, eps: float = 1e-6, ds_pitch: int = 0):
        self.E, self.eps, self.ds_pitch = E, eps, ds_pitch
        super().__init__()

    def get_kernel_src(self) -> str:
        return _SRC.render(p=self.p, E=self.E, C=256, eps=repr(self.eps), WT=wt_row(self.K), SW=shared_w(self.K),
                           COLS=COLS, DP=self.ds_pitch or self.E // COLS, plain=self.plain, scales=self.scales,
                           NG=self.n_groups, shared=self.shared, y_bfp16=self.y_bfp16, half=self.half, W=self.width)

    @property
    def row_n(self) -> int:
        """bf16 of a gathered row."""
        return self.E

    @property
    def row_words(self) -> int:
        return self.row_n // 2

    @property
    def b0_words(self) -> int:
        """Block 0: one row object."""
        return self.row_words

    @property
    def _templates(self) -> list[ctl.Template]:
        """The blocks (``ctl.template``; bases: a chain's 8 rows): the first writes the chain's row BDs whole, the
        later ones their address words; both push the chain."""
        first: list[int] = []
        slots = []
        for j in range(CHAIN):
            slots.append((len(first) + 3, len(first) + 4, j, 0))
            first += ctl.bd_packets(ROW_BDS[j], self.row_bd_words(j))
        first += ctl.push(txn.MM2S, 1, ROW_BDS[0])
        later: list[int] = []
        for j in range(CHAIN):
            later += ctl.ctl(txn.SHIM_BD0 + txn.BD_BYTES * ROW_BDS[j] + 4, [0, txn.bd_packet_bits(ctl.XID)])
        later += ctl.push(txn.MM2S, 1, ROW_BDS[0])
        return [ctl.template(first, slots), ctl.template(later, [(4 * j + 2, 4 * j + 3, j, 0) for j in range(CHAIN)])]

    def row_tap(self) -> TensorAccessPattern:
        """A gathered row from its address: one run."""
        n = self.row_n
        return TensorAccessPattern((1, n), 0, [1, 1, 1, n], [0, 0, 0, 1])

    def row_bd_words(self, j: int) -> list[int]:
        """A row BD's words: one row (its address 0: the stream's blocks write it), chained to the next row BD of its
        chain (the last: none)."""
        return ctl.bd_words(0, self.row_tap(), packet=ctl.XID, next_bd=ROW_BDS[j + 1] if j + 1 < CHAIN else None)

    @staticmethod
    def stream_words(rows: int) -> int:
        """Words of the blocks of ``rows`` rows at most."""
        blocks = -(-rows // CHAIN)
        return 2 * CHAIN * 6 + blocks * (CHAIN * 4 + 3 + ctl.NEXT_WORDS)

    def _route(self) -> None:
        for c in range(COLS):
            for reg, val in ctl.ROUTE:
                npu_write32(reg, val, column=c, row=0)


class GatherNormOperator(_Gathered):
    """XP of an MoE layer: per column its chunks' gathered rows normed (module docstring; ``plain``: as they are, a PARO
    layer's rotated copy of its normed input, ``prefill.rotate``'s rows_out, the weight unused). ``cap``: chunks per
    column at most. Arguments: the control streams (per column ``cb_words``), the norm weight (E bf16), XP (out).
    ``width`` (default E; a multiple of 64, E one of 256; not with ``plain`` or ``scales``): rows of ``width`` bf16, the
    panels E columns wide with ones past ``width``, 1 / rms over ``width`` (module docstring); ``chunk``: the pairs of a
    chunk (the plan's)."""

    def __init__(self, *, E: int, eps: float, cap: int, plain: bool = False, scales: bool = False, width: int = 0,
                 chunk: int = CHUNK):
        assert not (plain and scales)
        assert chunk % STRIP == 0 and chunk % CHAIN == 0, chunk
        self.cap, self.plain, self.scales, self.chunk = cap, plain, scales, chunk
        self.width = width or E
        self.half = self.width < E
        assert self.width == E or (0 < self.width < E and self.width % 64 == 0 and E % 256 == 0
                                   and not (plain or scales)), (width, E)
        self.n_groups = cap * chunk // CHAIN if scales else 0
        super().__init__(E=E, eps=eps)

    @property
    def row_n(self) -> int:
        return self.width

    @property
    def b0_words(self) -> int:
        """Block 0: one object of the rows' FIFO."""
        return (HALF if self.half else 1) * self.row_words

    @staticmethod
    def groups(plan: Plan) -> np.ndarray:
        """(COLS,) the row groups of each column's chunks (``expert_gemm.N_PARAM``'s field from bit ``N_GROUPS``)."""
        return (-(-plan.sizes // CHAIN)).sum(1)

    def group_scales(self, plan: Plan, scales: np.ndarray) -> np.ndarray:
        """(``scales``) The GS argument (COLS, n_groups) fp32: per column its chunks' row groups times the scale of the
        chunk's expert (scales (E,))."""
        out = np.zeros((COLS, self.n_groups), np.float32)
        for c, n in enumerate(plan.counts):
            g = np.repeat(np.asarray(scales, np.float32)[plan.experts[c, :n]], -(-plan.sizes[c, :n] // CHAIN))
            out[c, :g.size] = g
        return out

    @property
    def slot(self) -> int:
        """bf16 units of a chunk's panels."""
        return self.chunk * self.E * 9 // 16

    @property
    def group(self) -> int:
        """bf16 units of a token group's panels."""
        return 8 * self.E * 9 // 16

    @property
    def cb_words(self) -> int:
        return -(-(self.b0_words + self.stream_words(self.cap * self.chunk) + self.cap * DRAIN_WORDS) // 16) * 16

    @functools.cached_property
    def _blocks(self) -> _native.CtlBlocks:
        """The streams' blocks (``_native.moe_gather_streams``): a chunk's later ones (``_templates``), then its first
        ones, by (the stream's first block, drain set, the last chunk's), whose bases are its 8 rows, its slot's address,
        its drain's words and its strips' rows: the drain BD whole and its push, the rows' BDs (the stream's first block:
        whole) and the chain's push."""
        templates = self._templates
        out = [templates[1]]
        # (a chunk's rows by strips, ``plan.strip_rows``: [strip][row][a row's part of its group's panels], whose second
        # size, the rows a strip has, and length, the last strip's end, the stream writes)
        part = self.group // CHAIN
        assert part // 2 < 1 << 10, f"hidden size {self.E}: a row's part of {part // 2} words, one BD dimension"
        tap = TensorAccessPattern((1, 2), 0, [1, self.chunk // STRIP, STRIP, part], [0, STRIP * part, part, 1])
        for first in (False, True):
            for parity in (0, 1):
                for last in (False, True):
                    words: list[int] = []
                    slots = []
                    rel = ctl.bd_words(0, tap, release=(LOCKS[parity], 1))
                    slots += [(len(words) + 3, len(words) + 4, CHAIN, 0), (len(words) + 2, -1, CHAIN + 1, 0),
                              (len(words) + 8, -1, CHAIN + 2, rel[4] - (tap.sizes[2] << 20))]
                    words += ctl.bd_packets(DRAIN_BDS[parity], rel)
                    words += ctl.push(txn.S2MM, 0, DRAIN_BDS[parity], token=last)
                    base_t, base_s = templates[0 if first else 1]
                    off = len(words)
                    words += base_t.tolist()
                    slots += [(lo + off, hi + off, b, o) for lo, hi, b, o in base_s.tolist()]
                    out.append(ctl.template(words, slots))
        return ctl.blocks(out, b0_words=self.b0_words, bds=BLOCK_BDS)

    def streams(self, plan: Plan, *, x: int, pitch: int, xp: int, out: np.ndarray, at: int) -> list[tuple[int, int]]:
        """The control streams of ``plan``'s chunks, column c's into out[c] (uint32, (COLS, ``cb_words``): the first
        argument, at device address ``at``): token t's row at device address x + t pitch, column c's chunk k into slot c
        cap + k of XP at ``xp``. Returns the byte ranges of the argument it wrote (offset, bytes)."""
        assert plan.rows.shape[2] == self.chunk, (plan.rows.shape, self.chunk)
        words = _native.moe_gather_streams(self._blocks, plan.chunks, x=x, pitch=pitch, xp=xp, slot=2 * self.slot,
                                           group=self.group // 2, locks=LOCKS, out=out, at=at)
        return [(4 * c * self.cb_words, 4 * n) for c, n in enumerate(words)]

    def get_arg_spec(self) -> list[ArgSpec]:
        gs = [ArgSpec("in", (2 * COLS * self.n_groups,), bfloat16)] if self.scales else []
        return [ArgSpec("in", (COLS * self.cb_words * 2,), bfloat16), ArgSpec("in", (self.E,), bfloat16), *gs,
                ArgSpec("out", (COLS * self.cap * self.slot,), bfloat16)]

    def _sequence(self, xf: list[ObjectFifo], wf: list[ObjectFifo], pf: list[ObjectFifo], workers: list[Worker]) -> Module:
        """The design of ``workers``: per column the control stream's and the rows' fill (``xf``), the weight's (``wf``)
        and the drain of the panels (``pf``), whose BDs and pushes the stream writes."""
        E, cap, ng, bf = self.E, self.cap, self.n_groups, bfloat16
        n_cb, n_xp = COLS * self.cb_words * 2, COLS * cap * self.slot

        def seq(CB: RuntimeData, W: RuntimeData, *rest: RuntimeData | list[ObjectFifoHandle]) -> None:
            GS = rest[0] if self.scales else None
            xh, wh = rest[-3:-1]
            assert isinstance(xh, list) and isinstance(wh, list)
            sync_parameters()
            self._route()
            for c in range(COLS):  # (the drains' locks free, their tokens to the controller)
                for lk in LOCKS:
                    npu_write32(txn.SHIM_LOCK0 + 16 * lk, 1, column=c, row=0)
                npu_maskwrite32(txn.CTRL[txn.S2MM][0], txn.CONTROLLER_ID << 8, 0x1F00, column=c, row=0)
            tg = TaskGroup()
            for c in range(COLS):
                if self.half:  # (the weight's columns, in rows of at most 1023 words)
                    wr = next(n for n in range(1024, 0, -64) if self.width % n == 0)
                    n_w = self.width
                else:
                    wr = 1024 if E % 1024 == 0 else 768  # (a shim BD's rows of at most 1023 words; Inkling's 2304)
                    n_w = E
                wt = TensorAccessPattern((E,), 0, [1, 1, n_w // wr, wr], [0, 0, wr, 1])
                if self.scales:
                    chained_fill(wh[c], W, [ChainPart(W, wt), ChainPart(GS, TensorAccessPattern(
                        (2 * COLS * ng,), 2 * c * ng, [1, 1, 1, 2 * ng], [0, 0, 0, 1]))], tg)
                else:
                    wh[c].fill(W, wt, group=tg)
                xh[c].fill(CB, TensorAccessPattern((n_cb,), 2 * c * self.cb_words, [1, 1, 1, 2 * self.b0_words],
                                                   [0, 0, 0, 1]), packet=ctl.CID, group=tg)
            tg.finish()
            for c in range(COLS):  # (the last chunk's drain: its token)
                npu_sync(S2MM, 0, column=c, row=0)

        rt = Runtime(seq, [array((n_cb,), bf), array((E,), bf),
                           *([array((2 * COLS * ng,), bf)] if self.scales else []), array((n_xp,), bf),
                           [xf[c].prod(tile=Tile(c, 0), channel=1) for c in range(COLS)],
                           [wf[c].prod(tile=Tile(c, 0), channel=0) for c in range(COLS)],
                           [pf[c].cons(tile=Tile(c, 0)) for c in range(COLS)]])
        return Program(rt, workers=workers).resolve_program()

    def _half_design(self) -> Module:
        """``width``'s design: a column's core takes its row groups in halves (module docstring)."""
        E, W, p, bf = self.E, self.width, self.p, bfloat16
        rows_ty = array((HALF * W,), bf)
        w_ty = array((W,), bf)
        half_ty = array((256 // 8 * 36 // 2,), bf)  # (a chunk of 256 columns: 32 half panels)
        group_ty = array((E // 8 * 36,), bf)  # (a token group's panels)
        st_ty = array((4 * 32 + 64,), np.float32)
        full, tail, pad = W // 256, W % 256, E // 256 - -(-W // 256)  # (chunks of columns: whole, partly, past W)
        k_sq = Kernel(f"{p}_sq", [rows_ty, st_ty])
        k_b = Kernel(f"{p}_hb", [rows_ty, w_ty, st_ty, half_ty, np.int32])
        k_t = Kernel(f"{p}_ht", [rows_ty, w_ty, st_ty, half_ty]) if tail else None
        k_o = Kernel(f"{p}_ho", [half_ty]) if pad else None
        pg = [ScratchpadParameter(f"{N_PARAM}{c}", np.int32) for c in range(COLS)]
        xf = [ObjectFifo(rows_ty, name=f"mgx{c}", depth=2, packet=ctl.XID) for c in range(COLS)]
        wf = [ObjectFifo(w_ty, name=f"mgw{c}", depth=1) for c in range(COLS)]

        def panels(c: int) -> tuple[ObjectFifo, ObjectFifo]:  # (the halves' half panels [half][panel][36 B] -> a group)
            rows = ObjectFifo(group_ty, name=f"mgr{c}", depth=2)
            (halves,) = rows.prod().join([0], tile=Tile(c, 1), obj_types=[half_ty], depths=[2], names=[f"mgp{c}"],
                                         from_stream=[stream_walk(E // 8 * 36, [(2, 18), (E // 8, 36), (18, 1)])])
            return halves, rows

        pf = [panels(c) for c in range(COLS)]

        def core(x_f: ObjectFifoHandle, w_f: ObjectFifoHandle, p_f: ObjectFifoHandle, ksq: Kernel, kb: Kernel,
                 kt: Kernel | None, ko: Kernel | None, st: Buffer, prm: ScratchpadParameter) -> None:
            w = w_f.acquire(1)
            n = (prm.read() // (1 << N_GROUPS)) & 0xFFF  # (the column's row groups: ``N_PARAM``'s)
            for _ in range_(n):
                for _h in range_(2):
                    g = x_f.acquire(1)
                    ksq(g, st)
                    for kc in range_(full):
                        o = p_f.acquire(1)
                        kb(g, w, st, o, kc)
                        p_f.release(1)
                    if kt is not None:
                        o = p_f.acquire(1)
                        kt(g, w, st, o)
                        p_f.release(1)
                    if ko is not None:
                        for _k in range_(pad):
                            o = p_f.acquire(1)
                            ko(o)
                            p_f.release(1)
                    x_f.release(1)
            w_f.release(1)

        workers = [Worker(core, [xf[c].cons(), wf[c].cons(), pf[c][0].prod(), k_sq, k_b, k_t, k_o,
                                 Buffer(st_ty, name=f"mg_st{c}"), pg[c]],
                          tile=Tile(c, 2), stack_size=1024, while_true=False)
                   for c in range(COLS)]
        return self._sequence(xf, wf, [f[1] for f in pf], workers)

    def get_design(self) -> Module:
        if self.half:
            return self._half_design()
        E, p, ng = self.E, self.p, self.n_groups
        bf = bfloat16
        row_ty = array((E,), bf)
        wo_ty = array((E + 2 * ng,), bf)  # (the weight; scales: then the column's group scales)
        grp_ty = array((8 * E,), bf)
        pan_ty = array((256 // 8 * 36,), bf)  # (a chunk of 256 columns: 32 panels)
        st_ty = array((256 + 64 + (16 if self.scales else 0),), np.float32)
        k_w = Kernel(f"{p}_w", [st_ty] if self.scales else [wo_ty, row_ty])
        k_row = Kernel(f"{p}_row", [row_ty, grp_ty, st_ty, np.int32])
        k_b = Kernel(f"{p}_b", [grp_ty, wo_ty if self.scales else row_ty, st_ty, pan_ty, np.int32])
        pg = [ScratchpadParameter(f"{N_PARAM}{c}", np.int32) for c in range(COLS)]
        xf = [ObjectFifo(row_ty, name=f"mgx{c}", depth=2, packet=ctl.XID) for c in range(COLS)]
        wf = [ObjectFifo(wo_ty, name=f"mgw{c}", depth=1) for c in range(COLS)]
        pf = [ObjectFifo(pan_ty, name=f"mgp{c}", depth=2) for c in range(COLS)]

        def core(x_f: ObjectFifoHandle, w_f: ObjectFifoHandle, p_f: ObjectFifoHandle, kw: Kernel, krow: Kernel,
                 kb: Kernel, *rest: Buffer | ScratchpadParameter) -> None:
            *wb, st, g, prm = rest  # (wb: the weight's copy; none with scales)
            w = w_f.acquire(1)
            if self.scales:  # (the object held: the weight and the scales)
                kw(st)
                wb = (w,)
            else:
                kw(w, wb[0])
                w_f.release(1)
            n = (prm.read() // (1 << N_GROUPS)) & 0xFFF  # (the column's row groups: ``N_PARAM``'s)
            for _ in range_(n):
                for t in range_(8):
                    x = x_f.acquire(1)
                    krow(x, g, st, t)
                    x_f.release(1)
                for kc in range_(E // 256):
                    o = p_f.acquire(1)
                    kb(g, wb[0], st, o, kc)
                    p_f.release(1)
            if self.scales:
                w_f.release(1)

        workers = [Worker(core, [xf[c].cons(), wf[c].cons(), pf[c].prod(), k_w, k_row, k_b,
                                 *([] if self.scales else [Buffer(row_ty, name=f"mg_w{c}")]),
                                 Buffer(st_ty, name=f"mg_st{c}"), Buffer(grp_ty, name=f"mg_g{c}"), pg[c]],
                          tile=Tile(c, 2), stack_size=1024, while_true=False)
                   for c in range(COLS)]
        return self._sequence(xf, wf, pf, workers)


def ds_row(ds_pitch: int, K: int) -> int:
    """bf16 per token of the combine's DS: the shared down's output row (COLS blocks of ds_pitch; 0: none), then the
    weights of K routed experts (``wt_row`` fp32)."""
    return COLS * ds_pitch + 2 * wt_row(K)


class CombineOperator(_Gathered):
    """The delta of an MoE layer's T tokens (module docstring): arguments the control streams (per column ``cb_words``),
    DS (per token its shared-down row and weights: ``ds_row``), the output (T rows of ``out_pitch`` bf16). Column c takes
    tokens c T / COLS .. ; ``ds_pitch``: the shared down's column pitch, 0 without a shared expert (DS: the weights alone);
    ``y_layout``: Y's mini-blocks (``ExpertGemmOperator.y_layout``), their values bf16 or (``y_bfp16``) bfp16ebs8 blocks
    of 8 (the down's option of that name; E a multiple of 64); K: the experts per token, at most 16 (their weights the
    first K, the shared expert's at ``shared_w(K)``). ``t_param``: a scratchpad parameter of the chunk's tokens in
    ``t_unit``s (default COLS; MoE's ``moe.gemm.CHUNK_PARAM``), which the cores' token loop reads: one device for every
    T (``item_params``). ``out_pitch``: bf16 from a token's row of the output to the next's (0: E; a hidden size E padded
    to more columns, gpt-oss's 2880 to 3072): the output is T rows of ``out_pitch``, the columns past E never written."""

    def __init__(self, *, E: int, T: int, ds_pitch: int, y_layout: tuple[int, int, int, int, int], K: int,
                 t_param: str = "", t_unit: int = 0, y_bfp16: bool = False, out_pitch: int = 0):
        assert T % COLS == 0 and ds_pitch % 32 == 0 and 1 <= K <= 16
        self.T, self.y_layout, self.K = T, tuple(y_layout), K
        self.out_pitch = out_pitch or E
        assert self.out_pitch >= E and self.out_pitch % 2 == 0, (out_pitch, E)  # (rows from whole words)
        self.t_param, self.t_unit = t_param, t_unit
        self.shared = ds_pitch > 0
        self.y_bfp16 = y_bfp16
        passes, vp, tiles, run, row = self.y_layout
        assert passes * vp * tiles * run >= E and run % 2 == 0 and row >= tiles * run
        if y_bfp16:  # (a DMA moves whole words, 32 values of blocks: a pass's row, and where vp reorders them a tile's run)
            assert E % 64 == 0 and tiles * run % 32 == 0 and row % 32 == 0, (E, self.y_layout)
            assert vp == 1 or run % 32 == 0, f"bfp16 rows of Y in runs of {run} values: not whole words"
        super().__init__(E=E, ds_pitch=ds_pitch)

    def _units(self, values: int) -> int:
        """bf16 units of ``values`` values of Y."""
        return values * 9 // 16 if self.y_bfp16 else values

    @property
    def row_n(self) -> int:
        passes, vp, tiles, run, _ = self.y_layout
        return self._units(passes * vp * tiles * run)

    def row_tap(self) -> TensorAccessPattern:
        """A row of Y from its address (``streams``): passes x vp runs of tiles x run values, a mini-block's tokens
        (``Y_BLOCK`` rows of ``row`` values) apart."""
        passes, vp, tiles, run, row = self.y_layout
        return TensorAccessPattern((1, 1 << 30), 0, [1, 1, passes * vp, self._units(tiles * run)],
                                   [0, 0, self._units(Y_BLOCK * row), 1])

    @functools.cached_property
    def _blocks(self) -> _native.CtlBlocks:
        return ctl.blocks(self._templates, b0_words=self.b0_words, bds=BLOCK_BDS)

    def streams(self, pos: np.ndarray, *, y: int, out: np.ndarray, at: int) -> list[tuple[int, int]]:
        """The control streams that gather the rows ``pos`` (``plan.Plan.pos``: (n, K), n <= T tokens; the others read
        the first token's first row, weighted zero) of Y (``y``: its device address), column c's into out[c]
        (uint32, (COLS, ``cb_words``): the first argument, at device address ``at``). Returns the byte ranges of the
        argument it wrote (offset, bytes)."""
        passes, vp, _, _, row = self.y_layout
        rb = 2 * self._units(row)  # (bytes)
        # (a place, chunk slot * CHUNK + token, is row place % Y_BLOCK of Y's mini-block place // Y_BLOCK)
        words = _native.moe_combine_streams(self._blocks, pos, T=self.T, tokens=Y_BLOCK, y=y,
                                            span=passes * vp * Y_BLOCK * rb, row=rb, out=out, at=at)
        return [(4 * c * self.cb_words, 4 * n) for c, n in enumerate(words)]

    @property
    def cb_words(self) -> int:
        return -(-(self.b0_words + self.stream_words(self.T // COLS * self.K)) // 16) * 16

    def item_params(self) -> dict[str, int]:
        unit = self.t_unit or COLS
        assert self.T % unit == 0, (self.T, unit)
        return {self.t_param: self.T // unit} if self.t_param else {}

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (COLS * self.cb_words * 2,), bfloat16),
                ArgSpec("in", (self.T * ds_row(self.ds_pitch, self.K),), bfloat16),
                ArgSpec("out", (self.T * self.out_pitch,), bfloat16)]

    def get_design(self) -> Module:
        E, p, T, dp = self.E, self.p, self.T, self.ds_pitch
        bf = bfloat16
        row_ty = array((self.row_n,), bf)
        dr = ds_row(dp, self.K)
        obj_ty = array((dr,), bf)  # (a token's ds row and weights)
        acc_ty = array((E,), np.float32)
        k_cs = Kernel(f"{p}_cs", [obj_ty, acc_ty])
        k_cy = Kernel(f"{p}_cy", [row_ty, obj_ty, acc_ty, np.int32])
        out_ty = array((E,), bf)
        k_co = Kernel(f"{p}_co", [acc_ty, out_ty])
        # (Y's rows: shim -> memtile -> the core in output order: per pass, tile and C object its run)
        passes, vp, tiles, run, _ = self.y_layout
        if self.y_bfp16 and vp == 1:  # (output order already: a pass's row whole, as a tile's run of blocks may end
            tiles, run = 1, tiles * run  # inside a word)
        run = self._units(run)
        order = stream_walk(self.row_n, [(passes, vp * tiles * run), (tiles, run), (vp, tiles * run), (run, 1)])
        y3 = [ObjectFifo(row_ty, name=f"mcy{c}", depth=2, packet=ctl.XID) for c in range(COLS)]
        yf = [y3[c].cons().forward(obj_type=row_ty, name=f"mcy1{c}", depth=2, tile=Tile(c, 1), to_stream=order)
              for c in range(COLS)]
        df = [ObjectFifo(obj_ty, name=f"mcd{c}", depth=2) for c in range(COLS)]
        of = [ObjectFifo(out_ty, name=f"mco{c}", depth=2) for c in range(COLS)]
        tpc = T // COLS
        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None
        unit = self.t_unit or COLS
        if p_t is not None:
            assert (unit % COLS == 0) if unit >= COLS else (COLS % unit == 0), (unit, COLS)

        def core(y_f: ObjectFifoHandle, d_f: ObjectFifoHandle, o_f: ObjectFifoHandle, cs: Kernel, cy: Kernel,
                 co: Kernel, acc: Buffer, t_p: ScratchpadParameter | None) -> None:
            if t_p is not None:
                n = t_p.read()
                trips = (n * (unit // COLS) if unit > COLS else n) if unit >= COLS else \
                    ceildiv_i32(n, COLS // unit)
            else:
                trips = None
            for _ in (range_(trips) if trips is not None else range_(tpc)):
                d = d_f.acquire(1)
                cs(d, acc)
                for i in range_(self.K):
                    y = y_f.acquire(1)
                    cy(y, d, acc, i)
                    y_f.release(1)
                d_f.release(1)
                o = o_f.acquire(1)
                co(acc, o)
                o_f.release(1)

        workers = [Worker(core, [yf[c].cons(), df[c].cons(), of[c].prod(), k_cs, k_cy, k_co,
                                 Buffer(acc_ty, name=f"mc_acc{c}"), p_t],
                          tile=Tile(c, 2), stack_size=1024, while_true=False)
                   for c in range(COLS)]
        pitch = self.out_pitch
        n_cb, n_ds, n_o = COLS * self.cb_words * 2, T * dr, T * pitch
        # (a column's output rows: at a pitch of E one run; else a row apart, a row in ``runs`` of at most 1023 words,
        # a shim BD's limit)
        if pitch == E:
            o_sizes, o_strides = [1, 1, tpc, E], [0, 0, E, 1]
        else:
            runs = next(n for n in range(1, 9) if E % (2 * n) == 0 and E // (2 * n) <= 1023)
            o_sizes, o_strides = [1, tpc, runs, E // runs], [0, pitch, E // runs, 1]

        def seq(CB: RuntimeData, DS: RuntimeData, O: RuntimeData, yh: list[ObjectFifoHandle],
                dh: list[ObjectFifoHandle], oh: list[ObjectFifoHandle]) -> None:
            if p_t is not None:
                sync_parameters()
            self._route()
            tg = TaskGroup()
            for c in range(COLS):
                t0 = c * tpc
                yh[c].fill(CB, TensorAccessPattern((n_cb,), 2 * c * self.cb_words, [1, 1, 1, 2 * self.b0_words],
                                                   [0, 0, 0, 1]), packet=ctl.CID, group=tg)
                dh[c].fill(DS, TensorAccessPattern((n_ds,), t0 * dr, [1, 1, 1, tpc * dr], [0, 0, 0, 1]), group=tg)
                oh[c].drain(O, TensorAccessPattern((n_o,), t0 * pitch, o_sizes, o_strides), group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((n_cb,), bf), array((n_ds,), bf), array((n_o,), bf),
                           [y3[c].prod(tile=Tile(c, 0), channel=1) for c in range(COLS)],
                           [df[c].prod(tile=Tile(c, 0), channel=0) for c in range(COLS)],
                           [of[c].cons(tile=Tile(c, 0)) for c in range(COLS)]])
        return Program(rt, workers=workers).resolve_program()
