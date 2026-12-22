"""An MoE layer's gathered streams in the prefill: the rows each column's control stream reads at data-dependent
addresses (``ctl``: per group of ``CHAIN`` rows a block that rewrites the chain's row BDs and pushes it; the rows
straight into the column's core, one 4 KB row an object).

- ``GatherNormOperator`` (the experts' inputs, XP): column c's chunks' rows of the residual x (bf16, its tokens per
  ``plan.Plan``) as RMSNorm(x) w panels, chunk k into the column's slot k: the post-attention norm's arithmetic
  (``prefill.norm``: bf16 x, 1 / rms as bf16 hi + lo) on each gathered token group of 8, so the panels match the
  norm's own panels (those of the router and the shared expert) for the same token. Only a chunk's groups of valid rows (the last one padded
  with the chunk's first token) are gathered and drained: the rest of its slot keeps finite panels of earlier layers,
  whose outputs are never read. ``scales`` (Inkling's NVFP4 experts): each row group's panels times its chunk's
  expert's gate / up scale (``group_scales``: per column a table after the norm weight in the weight object, which the
  core holds; 1 / rms times the scale before its hi + lo split). Chunk k's first block pushes its drain (BD set k % 2, released lock ``LOCKS`` k % 2;
  its block waits for chunk k - 2's drain by that lock), the last one with a token the sequence waits for.
- ``CombineOperator`` (the experts' outputs): per token t of the chunk (column c: tokens c T / COLS ..) the delta w_s
  ds_t + sum_i w_i y_(pos[t, i]) as bf16 (the routed experts' rows of Y, gathered, and the shared expert's down ds; the
  weights fp32, as bf16 hi + lo products into an fp32 sum, rounded once), for the residual norm that adds it. A row of Y
  is read as the runs of its chunk slot's pass-major layout (``expert_gemm.ExpertGemmOperator.y_layout``), through the
  column's memtile, which sends it on in output order. ``y2``: a second down's outputs per slot (Inkling's unit 2, which
  has a separate Y and layout with the same row length), summed with the same weight: per token a block of the first Y's
  rows, then one of the second's (each block rewriting its row BDs whole); the first layout in output order as it
  arrives, the second's runs (pass, C object, tile; of 32 or 16 values) added at their output offsets by the core. A
  token's ds row ends in its weights (``wt_row(K)`` fp32 [w_0 .. w_K-1, 0 .., w_s at ``shared_w(K)``, 0 ..]: 64 bytes
  for up to 8 experts, 128 for up to 16, dedicated cache lines past the GEMM's outputs, which the host writes per
  layer): a column's input is one strided transfer.

Both read their per-layer lists from the host (``plan``): the gather norm the column's row groups (bits 8 .. of the
scratchpad parameter ``expert_gemm.N_PARAM`` c), the combine the weights.
"""

import functools

import numpy as np
from aie.dialects._aiex_ops_gen import npu_sync as _npu_sync
from aie.dialects.aiex import _as_i32, npu_maskwrite32, npu_write32
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    Packet,
    Port,
    Program,
    Runtime,
    ScratchpadParameter,
    TaskGroup,
    Transport,
    Worker,
    sync_parameters,
)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from .. import txn
from ..operators import templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.chain import ChainPart, chained_fill
from ..operators.design import COLS, ceildiv_i32, range32, stream_walk, times_i32
from ..operators.kernel_source import kernel_prefix
from . import ctl
from .expert_gemm import CHUNK, N_GROUPS, N_PARAM

CHAIN = 8  # rows per block (a token group)
ROW_BDS = (6, 7, 9, 10, 11, 12, 13, 15)  # a chain's row BDs (the sequences' own: 0 .. 2)
BLOCK_BDS = (5, 14)
DRAIN_BDS, LOCKS = (4, 8), (2, 3)  # (the gather norm's per-chunk drains: two sets, a shim lock each)
DRAIN_WORDS = 2 * 6 + 3  # (a chunk's drain BD and push)

_SRC = templating.load("artlite/moe/gather.cc.jinja")
_Y2 = templating.load("artlite/moe/combine_y2.cc.jinja")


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

    scales = False  # (GatherNormOperator's: per row group a scale)
    n_groups = 0

    K = 8  # (the combine's experts per token: its weights' layout; the gather norm's source holds the combine's
    # kernels too, as for up to 8)

    def __init__(self, *, E: int, eps: float = 1e-6, ds_pitch: int = 0):
        self.E, self.eps, self.ds_pitch = E, eps, ds_pitch
        super().__init__()

    def get_kernel_src(self) -> str:
        return _SRC.render(p=self.p, E=self.E, C=256, eps=repr(self.eps), WT=wt_row(self.K), SW=shared_w(self.K),
                           COLS=COLS, DP=self.ds_pitch or self.E // COLS, plain=self.plain, scales=self.scales,
                           NG=self.n_groups)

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

    @functools.cached_property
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
        pk = txn.bd_packet_bits(ctl.XID)
        for j in range(CHAIN):
            later += [ctl._HDR, ctl._ctl_header(txn.SHIM_BD0 + txn.BD_BYTES * ROW_BDS[j] + 4, 2), 0, pk]
        later += ctl.push(txn.MM2S, 1, ROW_BDS[0])
        return [ctl.template(first, slots), ctl.template(later, [(4 * j + 2, 4 * j + 3, j, 0) for j in range(CHAIN)])]

    def row_tap(self) -> TensorAccessPattern:
        """A gathered row from its address: one run."""
        return TensorAccessPattern((1, self.E), 0, [1, 1, 1, self.E], [0, 0, 0, 1])

    def row_bd_words(self, j: int) -> list[int]:
        """A row BD's words: one row (its address 0: the stream's blocks write it), chained to the next row BD of its
        chain (the last: none)."""
        return ctl.bd_words(0, self.row_tap(), packet=ctl.XID, next_bd=ROW_BDS[j + 1] if j + 1 < CHAIN else None)

    def stream(self, rows: np.ndarray, *, cb: int, out: np.ndarray | None = None) -> np.ndarray:
        """The control stream (uint32 words, at device address ``cb``; into ``out``, else a new array) gathering the
        rows at device addresses ``rows`` (in order, a multiple of CHAIN): block 1 writes the chain's row BDs whole,
        block k + 1 their address words for rows CHAIN k .. and pushes the chain (``ctl.assemble``)."""
        rows = np.asarray(rows, np.int64).reshape(-1, CHAIN)
        blocks = np.ones(rows.shape[0], np.int32)
        blocks[0] = 0
        out = np.empty(self.cb_words, np.uint32) if out is None else out
        return out[:ctl.assemble(out, self._templates, blocks, rows, base=cb, b0_words=self.b0_words, bds=BLOCK_BDS)]

    @staticmethod
    def stream_words(rows: int) -> int:
        """Words of a stream of ``rows`` rows at most (``stream``)."""
        blocks = -(-rows // CHAIN)
        return 2 * CHAIN * 6 + blocks * (CHAIN * 4 + 3 + ctl.NEXT_WORDS)

    def _route(self) -> None:
        for c in range(COLS):
            for reg, val in ctl.ROUTE:
                npu_write32(reg, val, column=c, row=0)


class GatherNormOperator(_Gathered):
    """XP of an MoE layer: per column its chunks' gathered rows normed (module docstring; ``plain``: as they are, a PARO
    layer's rotated copy of its normed input, ``prefill.rotate``'s rows_out, the weight unused). ``cap``: chunks per
    column at most. Arguments: the control streams (per column ``cb_words``), the norm weight (E bf16), XP (out)."""

    def __init__(self, *, E: int, eps: float, cap: int, plain: bool = False, scales: bool = False):
        assert not (plain and scales)
        self.cap, self.plain, self.scales = cap, plain, scales
        self.n_groups = cap * CHUNK // CHAIN if scales else 0
        super().__init__(E=E, eps=eps)

    def group_scales(self, sizes: list[np.ndarray], scales: list[np.ndarray]) -> np.ndarray:
        """(``scales``) The GS argument (COLS, n_groups) fp32: per column its chunks' row groups (ceil(size / CHAIN)
        each) times the chunk's scale (sizes[c], scales[c]: per chunk of column c)."""
        out = np.zeros((COLS, self.n_groups), np.float32)
        for c in range(COLS):
            g = np.repeat(np.asarray(scales[c], np.float32), -(-np.asarray(sizes[c], np.int64) // CHAIN))
            out[c, :g.size] = g
        return out

    @property
    def slot(self) -> int:
        """bf16 units of a chunk's panels."""
        return CHUNK * self.E * 9 // 16

    @property
    def group(self) -> int:
        """bf16 units of a token group's panels."""
        return 8 * self.E * 9 // 16

    @property
    def cb_words(self) -> int:
        return -(-(self.b0_words + self.stream_words(self.cap * CHUNK) + self.cap * DRAIN_WORDS) // 16) * 16

    @functools.cached_property
    def _drain_templates(self) -> dict[tuple[bool, int, bool], ctl.Template]:
        """(first block of the stream, drain set, the last chunk's) -> a chunk's first block (bases: its 8 rows, its
        slot's address, its drain's words): the drain BD whole and its push, the rows' BDs (the stream's first block:
        whole) and the chain's push."""
        out = {}
        for first in (False, True):
            for parity in (0, 1):
                for last in (False, True):
                    words: list[int] = []
                    slots = []
                    rel = ctl.bd_words(0, TensorAccessPattern((1, 2), 0, [1, 1, 1, 2], [0, 0, 0, 1]),
                                       release=(LOCKS[parity], 1))
                    slots += [(len(words) + 3, len(words) + 4, CHAIN, 0), (len(words) + 2, -1, CHAIN + 1, 0)]
                    words += ctl.bd_packets(DRAIN_BDS[parity], rel)
                    words += ctl.push(txn.S2MM, 0, DRAIN_BDS[parity], token=last)
                    base_t, base_s = self._templates[0 if first else 1]
                    off = len(words)
                    words += base_t.tolist()
                    slots += [(lo + off, hi + off, b, o) for lo, hi, b, o in base_s.tolist()]
                    out[first, parity, last] = ctl.template(words, slots)
        return out

    def streams(self, rows: list[np.ndarray], sizes: list[np.ndarray], *, cb: list[int], xp: list[int],
                out: list[np.ndarray]) -> list[np.ndarray]:
        """The columns' control streams (uint32 words; their blocks computed together): per column its chunks' rows
        (n, CHUNK) (the device addresses of their rows; padding: the chunk's first), their valid rows ``sizes`` (n),
        the stream's device address ``cb``, the column's XP slots from device address ``xp`` and its output array: per
        chunk its groups of valid rows (``ctl.assemble``; its first block also pushes its drain); returns each column's
        words."""
        n = np.array([len(s) for s in sizes])
        assert ((1 <= n) & (n <= self.cap)).all()
        g = -(-np.concatenate(sizes).astype(np.int64) // CHAIN)  # (groups per chunk)
        assert (g >= 1).all()
        col = np.repeat(np.arange(len(n)), n)  # (per chunk: its column, its index there)
        kk = np.arange(g.size) - np.repeat(np.cumsum(n) - n, n)
        k = np.repeat(np.arange(g.size), g)  # (per block its chunk, its group in the chunk)
        first = np.cumsum(g) - g
        j = np.arange(k.size) - first[k]
        bases = np.empty((k.size, CHAIN + 2), np.int64)
        bases[:, :CHAIN] = np.concatenate([np.asarray(r, np.int64) for r in rows]).reshape(g.size, -1, CHAIN)[k, j]
        bases[:, CHAIN] = (np.asarray(xp, np.int64)[col] + 2 * self.slot * kk)[k]
        bases[:, CHAIN + 1] = g[k] * self.group // 2  # (the drain's words)
        ts = [self._templates[1], *self._drain_templates.values()]  # (the drain templates by (first, parity, last))
        blocks = np.zeros(k.size, np.int32)
        blocks[first] = 1 + 4 * (kk == 0) + 2 * (kk % 2) + (kk == n[col] - 1)
        lk, start = np.zeros(k.size, np.int64), np.zeros(k.size, np.int64)
        lk[first], start[first] = np.array(LOCKS)[kk % 2], 1
        ends = np.cumsum(np.bincount(col[k], minlength=len(n)))
        res = []
        for c, (a, b) in enumerate(zip([0, *ends[:-1]], ends)):
            w = ctl.assemble(out[c], ts, blocks[a:b], bases[a:b], base=cb[c], b0_words=self.b0_words, bds=BLOCK_BDS,
                             acquire=(lk[a:b], start[a:b]))
            res.append(out[c][:w])
        return res

    def get_arg_spec(self) -> list[ArgSpec]:
        gs = [ArgSpec("in", (2 * COLS * self.n_groups,), bfloat16)] if self.scales else []
        return [ArgSpec("in", (COLS * self.cb_words * 2,), bfloat16), ArgSpec("in", (self.E,), bfloat16), *gs,
                ArgSpec("out", (COLS * self.cap * self.slot,), bfloat16)]

    def get_mlir_artifact(self) -> Module:
        E, p, cap, ng = self.E, self.p, self.cap, self.n_groups
        bf = np.dtype[bfloat16]
        row_ty = np.ndarray[(E,), bf]
        wo_ty = np.ndarray[(E + 2 * ng,), bf]  # (the weight; scales: then the column's group scales)
        grp_ty = np.ndarray[(8 * E,), bf]
        pan_ty = np.ndarray[(256 // 8 * 36,), bf]  # (a chunk of 256 columns: 32 panels)
        st_ty = np.ndarray[(256 + 64 + (16 if self.scales else 0),), np.dtype[np.float32]]
        k_w = Kernel(f"{p}_w", "kernel.o", [st_ty] if self.scales else [wo_ty, row_ty])
        k_row = Kernel(f"{p}_row", "kernel.o", [row_ty, grp_ty, st_ty, np.int32])
        k_b = Kernel(f"{p}_b", "kernel.o", [grp_ty, wo_ty if self.scales else row_ty, st_ty, pan_ty, np.int32])
        pg = [ScratchpadParameter(f"{N_PARAM}{c}", np.int32) for c in range(COLS)]
        xf = [ObjectFifo(row_ty, name=f"mgx{c}", depth=2, transport=Transport.dma(Packet(ctl.XID))) for c in range(COLS)]
        wf = [ObjectFifo(wo_ty, name=f"mgw{c}", depth=1) for c in range(COLS)]
        pf = [ObjectFifo(pan_ty, name=f"mgp{c}", depth=2) for c in range(COLS)]

        def core(x_f, w_f, p_f, kw, krow, kb, *rest):
            *wb, st, g, prm = rest  # (wb: the weight's copy; none with scales)
            w = w_f.acquire(1)
            if self.scales:  # (the object held: the weight and the scales)
                kw(st)
                wb = (w,)
            else:
                kw(w, wb[0])
                w_f.release(1)
            n = (prm.read() // (1 << N_GROUPS)) & 0xFFF  # (the column's row groups: ``N_PARAM``'s)
            for _ in range32(n):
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
                          tile=Tile(c, 2), stack_size=1024, while_true=False, dynamic_objfifo_lowering=True)
                   for c in range(COLS)]
        n_cb, n_xp = COLS * self.cb_words * 2, COLS * cap * self.slot

        def seq(CB, W, *rest):
            GS = rest[0] if self.scales else None
            xh, wh = rest[-3:-1]
            sync_parameters()
            self._route()
            for c in range(COLS):  # (the drains' locks free, their tokens to the controller)
                for lk in LOCKS:
                    npu_write32(txn.SHIM_LOCK0 + 16 * lk, 1, column=c, row=0)
                npu_maskwrite32(txn.CTRL[txn.S2MM][0], txn.CONTROLLER_ID << 8, 0x1F00, column=c, row=0)
            tg = TaskGroup()
            for c in range(COLS):
                wr = 1024 if E % 1024 == 0 else 768  # (a shim BD's rows of at most 1023 words; Inkling's hidden 2304)
                wt = TensorAccessPattern((E,), 0, [1, 1, E // wr, wr], [0, 0, wr, 1])
                if self.scales:
                    chained_fill(wh[c], W, [ChainPart(W, wt), ChainPart(GS, TensorAccessPattern(
                        (2 * COLS * ng,), 2 * c * ng, [1, 1, 1, 2 * ng], [0, 0, 0, 1]))], tg)
                else:
                    wh[c].fill(W, wt, group=tg)
                xh[c].fill(CB, TensorAccessPattern((n_cb,), 2 * c * self.cb_words, [1, 1, 1, 2 * self.b0_words],
                                                   [0, 0, 0, 1]), packet=(0, ctl.CID), group=tg)
            tg.finish()
            for c in range(COLS):  # (the last chunk's drain: its token)
                _npu_sync(_as_i32(c), _as_i32(0), _as_i32(txn.S2MM), _as_i32(0), _as_i32(1), _as_i32(1))

        rt = Runtime(seq, [np.ndarray[(n_cb,), bf], np.ndarray[(E,), bf],
                           *([np.ndarray[(2 * COLS * ng,), bf]] if self.scales else []), np.ndarray[(n_xp,), bf],
                           [xf[c].prod(tile=Tile(c, 0), port=Port.dma(1)) for c in range(COLS)],
                           [wf[c].prod(tile=Tile(c, 0), port=Port.dma(0)) for c in range(COLS)],
                           [pf[c].cons(tile=Tile(c, 0)) for c in range(COLS)]])
        return Program(NPU2(), rt, workers=workers).resolve_program()


def ds_row(ds_pitch: int, K: int) -> int:
    """bf16 per token of the shared down's output rows: COLS blocks of ds_pitch, then the weights of K routed experts
    (``wt_row`` fp32)."""
    return COLS * ds_pitch + 2 * wt_row(K)


class CombineOperator(_Gathered):
    """The delta of an MoE layer's T tokens (module docstring): arguments the control streams (per column ``cb_words``),
    DS (per token its shared-down row and weights: ``ds_row``), the output (T rows of E bf16). Column c takes tokens c T
    / COLS .. ; ``ds_pitch``: the shared down's column pitch; ``y_layout``: Y's chunk slots
    (``ExpertGemmOperator.y_layout``); K: the experts per token, at most 16 (their weights the first K, the shared
    expert's at ``shared_w(K)``). ``t_param``: a scratchpad parameter of the chunk's tokens in ``t_unit``s (default
    COLS; MoE's ``moe.gemm.CHUNK_PARAM``), which the cores' token loop reads: one device for every T
    (``item_params``)."""

    def __init__(self, *, E: int, T: int, ds_pitch: int, y_layout: tuple[int, int, int, int, int], K: int,
                 y2: tuple[int, int, int, int, int] | None = None, t_param: str = "", t_unit: int = 0):
        assert T % COLS == 0 and ds_pitch % 32 == 0 and 1 <= K <= 16
        self.T, self.y_layout, self.K = T, tuple(y_layout), K
        self.y2 = tuple(y2) if y2 is not None else None
        self.t_param, self.t_unit = t_param, t_unit
        passes, vp, tiles, run, row = self.y_layout
        assert passes * vp * tiles * run >= E and run % 2 == 0 and row >= tiles * run
        if self.y2 is not None:  # (the first in output order; the second's runs of 32: the kernel's vectors)
            p2, v2, t2, r2, _ = self.y2
            assert (vp == 1 or tiles == 1) and K == CHAIN and r2 in (16, 32) and p2 * v2 * t2 * r2 == self.row_n, self.y2
        super().__init__(E=E, ds_pitch=ds_pitch)

    def get_kernel_src(self) -> str:
        src = super().get_kernel_src()
        if self.y2 is None:
            return src
        p2, v2, t2, r2, _ = self.y2
        return src + "\n" + _Y2.render(p=self.p, P=p2, V=v2, TL=t2, RUN=r2)

    @property
    def row_n(self) -> int:
        passes, vp, tiles, run, _ = self.y_layout
        return passes * vp * tiles * run

    def row_tap(self, layout: tuple[int, int, int, int, int] | None = None) -> TensorAccessPattern:
        """A row of Y from its address (``ExpertGemmOperator.y_offset``): passes x vp runs of tiles x run values, a
        chunk's tokens (rows of ``row`` values) apart (``layout``: default the first Y's)."""
        passes, vp, tiles, run, row = layout or self.y_layout
        return TensorAccessPattern((1, 1 << 30), 0, [1, 1, passes * vp, tiles * run], [0, 0, CHUNK * row, 1])

    @functools.cached_property
    def _templates(self) -> list[ctl.Template]:
        """(``y2``: per Y a block that writes the chain's row BDs whole, the rows its layout's, and pushes it)"""
        if self.y2 is None:
            return super()._templates
        out = []
        for lay in (self.y_layout, self.y2):
            words: list[int] = []
            slots = []
            for j in range(CHAIN):
                slots.append((len(words) + 3, len(words) + 4, j, 0))
                words += ctl.bd_packets(ROW_BDS[j], ctl.bd_words(0, self.row_tap(lay), packet=ctl.XID,
                                                                  next_bd=ROW_BDS[j + 1] if j + 1 < CHAIN else None))
            words += ctl.push(txn.MM2S, 1, ROW_BDS[0])
            out.append(ctl.template(words, slots))
        return out

    def stream(self, rows: np.ndarray, *, cb: int, out: np.ndarray | None = None) -> np.ndarray:
        """(``y2``: rows (tokens, 2 K): per token its K rows of the first Y, then its K of the second)"""
        if self.y2 is None:
            return super().stream(rows, cb=cb, out=out)
        rows = np.asarray(rows, np.int64).reshape(-1, CHAIN)
        blocks = (np.arange(rows.shape[0]) % 2).astype(np.int32)
        out = np.empty(self.cb_words, np.uint32) if out is None else out
        return out[:ctl.assemble(out, self._templates, blocks, rows, base=cb, b0_words=self.b0_words, bds=BLOCK_BDS)]

    @property
    def cb_words(self) -> int:
        if self.y2 is not None:  # (whole blocks)
            n = 2 * self.T // COLS
            return -(-(self.b0_words + n * (len(self._templates[0][0]) + ctl.NEXT_WORDS)) // 16) * 16
        return -(-(self.b0_words + self.stream_words(self.T // COLS * self.K)) // 16) * 16

    def item_params(self) -> dict[str, int]:
        unit = self.t_unit or COLS
        assert self.T % unit == 0, (self.T, unit)
        return {self.t_param: self.T // unit} if self.t_param else {}

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (COLS * self.cb_words * 2,), bfloat16),
                ArgSpec("in", (self.T * ds_row(self.ds_pitch, self.K),), bfloat16),
                ArgSpec("out", (self.T * self.E,), bfloat16)]

    def get_mlir_artifact(self) -> Module:
        E, p, T, dp = self.E, self.p, self.T, self.ds_pitch
        bf = np.dtype[bfloat16]
        row_ty = np.ndarray[(self.row_n,), bf]
        dr = ds_row(dp, self.K)
        obj_ty = np.ndarray[(dr,), bf]  # (a token's ds row and weights)
        acc_ty = np.ndarray[(E,), np.dtype[np.float32]]
        k_cs = Kernel(f"{p}_cs", "kernel.o", [obj_ty, acc_ty])
        k_cy = Kernel(f"{p}_cy", "kernel.o", [row_ty, obj_ty, acc_ty, np.int32])
        k_cy2 = Kernel(f"{p}_cy2", "kernel.o", [row_ty, obj_ty, acc_ty, np.int32]) if self.y2 else None
        out_ty = np.ndarray[(E,), bf]
        k_co = Kernel(f"{p}_co", "kernel.o", [acc_ty, out_ty])
        # (Y's rows: shim -> memtile -> the core in output order: per pass, tile and C object its run)
        passes, vp, tiles, run, _ = self.y_layout
        order = stream_walk(self.row_n, [(passes, vp * tiles * run), (tiles, run), (vp, tiles * run), (run, 1)])
        y3 = [ObjectFifo(row_ty, name=f"mcy{c}", depth=2, transport=Transport.dma(Packet(ctl.XID))) for c in range(COLS)]
        yf = [y3[c].cons().forward(obj_type=row_ty, name=f"mcy1{c}", depth=2, tile=Tile(c, 1), to_stream=order)
              for c in range(COLS)]
        df = [ObjectFifo(obj_ty, name=f"mcd{c}", depth=2) for c in range(COLS)]
        of = [ObjectFifo(out_ty, name=f"mco{c}", depth=2) for c in range(COLS)]
        tpc = T // COLS
        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None
        unit = self.t_unit or COLS
        if p_t is not None:
            assert (unit % COLS == 0) if unit >= COLS else (COLS % unit == 0), (unit, COLS)

        def core(y_f, d_f, o_f, cs, cy, co, acc, t_p, *cy2):
            if t_p is not None:
                n = t_p.read()
                trips = (times_i32(n, unit // COLS) if unit > COLS else n) if unit >= COLS else \
                    ceildiv_i32(n, COLS // unit)
            else:
                trips = None
            for _ in (range32(trips) if trips is not None else range_(tpc)):
                d = d_f.acquire(1)
                cs(d, acc)
                for k_y in (cy, *cy2):  # (the first Y's rows, then the second's)
                    for i in range_(self.K):
                        y = y_f.acquire(1)
                        k_y(y, d, acc, i)
                        y_f.release(1)
                d_f.release(1)
                o = o_f.acquire(1)
                co(acc, o)
                o_f.release(1)

        workers = [Worker(core, [yf[c].cons(), df[c].cons(), of[c].prod(), k_cs, k_cy, k_co,
                                 Buffer(acc_ty, name=f"mc_acc{c}"), p_t, *([k_cy2] if k_cy2 else [])],
                          tile=Tile(c, 2), stack_size=1024, while_true=False, dynamic_objfifo_lowering=True)
                   for c in range(COLS)]
        n_cb, n_ds, n_o = COLS * self.cb_words * 2, T * dr, T * E

        def seq(CB, DS, O, yh, dh, oh):
            if p_t is not None:
                sync_parameters()
            self._route()
            tg = TaskGroup()
            for c in range(COLS):
                t0 = c * tpc
                yh[c].fill(CB, TensorAccessPattern((n_cb,), 2 * c * self.cb_words, [1, 1, 1, 2 * self.b0_words],
                                                   [0, 0, 0, 1]), packet=(0, ctl.CID), group=tg)
                dh[c].fill(DS, TensorAccessPattern((n_ds,), t0 * dr, [1, 1, 1, tpc * dr], [0, 0, 0, 1]), group=tg)
                oh[c].drain(O, TensorAccessPattern((n_o,), t0 * E, [1, 1, tpc, E], [0, 0, E, 1]), group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [np.ndarray[(n_cb,), bf], np.ndarray[(n_ds,), bf], np.ndarray[(n_o,), bf],
                           [y3[c].prod(tile=Tile(c, 0), port=Port.dma(1)) for c in range(COLS)],
                           [df[c].prod(tile=Tile(c, 0), port=Port.dma(0)) for c in range(COLS)],
                           [of[c].cons(tile=Tile(c, 0)) for c in range(COLS)]])
        return Program(NPU2(), rt, workers=workers).resolve_program()
