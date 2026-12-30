"""An MoE model's MoE blocks in its chunk prefill (``prefill.chunks.ChunkPrefill``; qwen35's ``QwenPrefill``): per
layer, after the post-attention norm with lo panels (PXM: per token [x hi | x lo] panels, ``PrefillNormOperator(lo=True)``)

1. the router (LG: fp32 logits, ``gemm.router``) — a piece of the program ends here;
2. the shared expert's gate / up (HS) and down (DS, rows of ``gather.ds_row``: COLS ``pitch``, then the
   token's weights; ``gemm``) — while this piece runs, the host routes the chunk (``host_route``: the logits fetched,
   the top k, ``plan.Plan``, the gathered norm's control streams, the chunk counts as scratchpad parameters) before
   the next piece starts;
3. over the chunk the gathered norm (XP, ``gather.GatherNormOperator``) — while it runs, the host writes the rest of the
   experts' work (``host_streams``: the expert GEMMs' and the combine's control streams, the weights into DS) — then the
   experts' gate / up (H) and down (Y: rows of bfp16 blocks where the down's layout allows them, else bf16;
   ``expert_gemm``), the combine (DL: the delta per token, ``gather.CombineOperator``), which reading Y bounds;

then the model's residual norm adds DL. ``plain``: the block's input comes as [hi | lo] panels (PXM) and as bf16 rows
(PXR), which the gather takes plain (Qwen4's hyper-connections: the mixer's output, ``prefill.hc.mix``). PARO (``paro``:
rotated inputs, ``decode.rotated``): the norm's x / rms as bf16 blocks, its rotated copy (the experts' gate / up
rotation) as [hi | lo] panels (XR: the router's and the shared expert's A, their rows folded into it;
``prefill.rotate``'s hilo: one panel of x' flips the top 8 of 2-3% of the tokens a layer) and as bf16 rows (PXR: its
rows_out), which the gather takes plain; the experts' h rotated in place before their downs (``slot_rot``). The router
and the shared expert's GEMMs run one item each over the chunk (from ``sub`` tokens on: their token chunks a scratchpad
parameter, ``params``; an item per sub-chunk would pay each item's pipeline fill and drain). The buffers are the
chunk's, shared by the layers (one layer's block in flight). ``cap``: chunks per column at most (the worst case of a
chunk of ``max_t`` tokens: ceil((E + max_t k / CHUNK) / COLS)).

The routing is the model's (``plan.route``): softmax or sigmoid gating; with a bias per expert (``bias``: minicpm5_moe)
the top k by sigmoid(l) + bias, the biases centred as the decode cores hold them (``decode.route.centred_bias``), the
weights times ``scale``. The router's rows are in ``decode.route.column_experts``' order (quads of experts where
``decode.route.quads``)."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from .. import _native, txn
from ..decode.image import Region, TileImage
from ..decode.route import centred_bias, quads
from ..operators.base import ArtcOperator
from ..operators.design import COLS
from ..prefill import gemm as PG
from ..prefill.chunks import CHUNK_T, SUB_T
from ..prefill.norm import PrefillNormOperator
from ..prefill.row_group import row_group_gemm
from . import gemm as MG
from . import plan as MP
from .expert_gemm import N_GROUPS, N_ITEMS, N_PARAM, ExpertGemmOperator
from .gather import CHAIN, CombineOperator, GatherNormOperator, ds_row, shared_w, wt_row
from .plan import CHUNK
from .pool import ExpertPool
from .slot_rot import SlotRotOperator

if TYPE_CHECKING:
    from .._native import Buffer
    from ..operators.fused.elf import FusedElf
    from ..overlay import OverlayDevice


class MoEPrefill:
    """The MoE blocks of ``layers`` of an image (``moe.image``'s MoE regions) for chunks of ``sizes`` tokens
    (sub-chunks of at most ``sub``); ``gating``: the routing's weights ("softmax", "sigmoid": ``plan``); a shared expert
    without a gate row (``gemm.gated``) weighs 1."""

    def __init__(self, image: TileImage, *, layers: list[int], sizes: tuple[int, ...], sub: int, eps: float,
                 gating: str = "softmax", paro: int = 0, plain: bool = False,
                 bias: dict[int, np.ndarray] | None = None, scale: float = 1.0):
        """paro: a PARO checkpoint's (rotated inputs: module docstring's "PARO"), the bytes of a token's row of the
        rotated copy's hi and lo panels (XR); plain: the gather's rows plain from PXR (module docstring); bias: per
        layer of ``layers`` the experts' selection biases (E,) as the file has them (sigmoid gating), or None; scale:
        the routed weights' factor."""
        cfg = image.cfg
        self.img, self.layers, self.sub, self.eps, self.gating, self.paro = image, layers, sub, eps, gating, paro
        self.plain = plain or bool(paro)  # (the gather's rows from PXR, as they are)
        self.H, self.E, self.K = cfg.hidden_size, cfg.n_experts, cfg.n_experts_used
        self.F, self.Fs = cfg.expert_ffn, cfg.shared_ffn
        assert bias is None or gating == "sigmoid", gating
        assert bias is not None or not quads(self.E), "quads of experts in the router's rows: the biased routing's"
        self.bias = None if bias is None else {L: centred_bias(bias[L]) for L in layers}
        assert self.bias is None or all(b.size == self.E for b in self.bias.values()), self.E
        self.scale = scale
        # (where each expert's logit is in a token's row of LG: runs of E / COLS from a column's pitch on, or quads)
        self.offsets = MP.router_offsets(self.E, MG.router_pitch(image.region(layers[0], "moe_in"))) \
            if quads(self.E) else None
        self.gated = MG.gated(image.region(layers[0], "moe_in"))
        self.gate = MG.router_gate(image.region(layers[0], "moe_in")) if self.gated else 0  # (LG's shared gate logit)
        max_t = max(sizes)
        self.cap = -(-(self.E + -(-max_t * self.K // CHUNK)) // COLS)
        # (the fields of a column's scratchpad parameter, ``expert_gemm.N_PARAM``: its chunks in the bits below
        # N_GROUPS, its gathered row groups in the 12 bits from there)
        assert self.cap < 1 << N_GROUPS and self.cap * CHUNK // CHAIN < 1 << 12, (self.cap, self.K, max_t)
        assert CHUNK % CHAIN == 0 and self.K <= 16, self.K
        self.pitch = MG.shared_pitch(image, layers)
        # (a layer's host step's arrays, written again by the next one's)
        self._routing = np.empty((max_t, self.K), np.int32), np.empty((max_t, self.K), np.float32)
        self._plan = MP.Plan.empty(cap=self.cap, T=max_t, K=self.K)
        self._gemms: dict = {}
        self._ops: dict = {}
        self.gnorm = GatherNormOperator(E=self.H, eps=eps, cap=self.cap, plain=self.plain)
        self.srot = SlotRotOperator(K=self.F, cap=self.cap) if paro else None
        self.gu = {L: self._op(ExpertGemmOperator.of("gu", image.region(L, "exp_gu"), cap=self.cap, out=self.F))
                   for L in layers}
        self.dn = {L: self._op(self._down(image.region(L, "exp_down"))) for L in layers}
        self.comb = {(T, op.y_layout): CombineOperator(
            E=self.H, T=T, ds_pitch=self.pitch, y_layout=op.y_layout, K=self.K,
            t_param=CHUNK_T, t_unit=1, y_bfp16=op.c_blocks,
        ) for T in sizes for op in self.dn.values()}
        self.y_slot = 2 * max(op.c_slot for op in self.dn.values())  # (bytes of a chunk's Y)
        # (the post-attention norm with lo panels: the out projection's output at the prefill's column pitch)
        dp = {t: PG.d_pitch(image, t) for t in {min(T, sub) for T in sizes}}
        self.ln = {t: PrefillNormOperator(T=t, E=self.H, eps=eps, lo=True, t_param=SUB_T,
                                          **({"d_pitch": p} if p != self.H // COLS else {})) for t, p in dp.items()}

    def _down(self, region: Region) -> ExpertGemmOperator:
        """A layer's experts' down: its rows of Y as bfp16 blocks where its layout allows them (``y_fits_bfp16``)."""
        op = ExpertGemmOperator.of("down", region, cap=self.cap, out=self.H)
        return ExpertGemmOperator.of("down", region, cap=self.cap, out=self.H, y_bfp16=True) if op.y_fits_bfp16 else op

    def _op(self, op: ExpertGemmOperator) -> ExpertGemmOperator:
        """One object per distinct design (the layers share them)."""
        key = (op.kind, op.geo, op.cap, op.c_blocks)
        return self._ops.setdefault(key, op)

    # ------------------------------------------------------------------
    # Operators and buffers
    # ------------------------------------------------------------------

    def gemms(self, L: int, T: int) -> SimpleNamespace:
        """Layer L's GEMMs of a chunk of T tokens: the router, the shared gate / up and down; from ``sub`` tokens on one
        item each over the whole chunk (their token chunks a scratchpad parameter: ``params``)."""
        mi = self.img.region(L, "moe_in")
        whole = T >= self.sub
        return SimpleNamespace(router=MG.router(mi, T, ops=self._gemms, whole=whole),
                               sgu=MG.shared_gate_up(mi, T, width=self.Fs, ops=self._gemms, whole=whole),
                               sdown=row_group_gemm(self.img.region(L, "sdown"), T, pitch=self.pitch,
                                                    row=ds_row(self.pitch, self.K), ops=self._gemms,
                                                    mc_param=MG.CHUNK_PARAM if whole else "",
                                                    mc_unit=MG.CHUNK_UNIT if whole else 0))

    def params(self, T: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk of T tokens: the whole-chunk GEMMs' token chunks (``gemms``; the
        combines' ``CHUNK_T`` and the norms' ``SUB_T`` are the model's: ``ChunkPrefill.chunk_params``)."""
        assert T < self.sub or T % MG.CHUNK_UNIT == 0, T
        return {MG.CHUNK_PARAM: T // MG.CHUNK_UNIT} if T >= self.sub else {}

    def rows(self) -> dict[str, int]:
        """Bytes per token of the per-token buffers."""
        return dict(self._rows)

    @functools.cached_property
    def _rows(self) -> dict[str, int]:
        """(``rows``: each host step reads them, and the router's GEMM plan takes ~0.1 ms to build)"""
        g = self.gemms(self.layers[0], self.sub)
        x = {"XR": self.paro} if self.paro else {"PXM": 2 * self.H * 9 // 8}  # (the A, the rows)
        if self.plain:
            x["PXR"] = 2 * self.H
        return x | {"LG": 2 * g.router.op.N, "HS": self.Fs * 9 // 8, "DS": 2 * ds_row(self.pitch, self.K),
                    "DL": 2 * self.H}

    def fixed(self) -> dict[str, int]:
        """Bytes of the chunk-independent buffers (the control streams, XP, H, Y)."""
        gu, dn = self.gu.values(), self.dn.values()  # (the layers' formats differ: the largest of each)
        return {"CBG": 4 * COLS * self.gnorm.cb_words, "CBU": 4 * COLS * max(op.cb_words for op in gu),
                "CBD": 4 * COLS * max(op.cb_words for op in dn),
                "CBC": 4 * COLS * max(op.cb_words for op in self.comb.values()),
                **({"CBR": 4 * COLS * self.srot.cb_words} if self.srot else {}),
                "XP": 2 * COLS * self.cap * self.gnorm.slot, "H": 2 * COLS * self.cap * max(op.c_slot for op in gu),
                "Y": COLS * self.cap * self.y_slot}

    def items(self, L: int, T: int, *, tok: Callable[[str, int, ArtcOperator, int, int], str],
              sl: Callable[[str, int, ArtcOperator, int], str], w: Callable[[PG.Gemm], str], norm: str, ro: str = ""
              ) -> tuple[list[tuple], tuple[int, int, int]]:
        """Layer L's block for a chunk of T tokens (after its norm with lo panels, before the residual norm that adds
        DL): the runlist items and the three that start a piece (the shared expert's, the gathered norm's: after
        ``host_route``, the expert GEMMs': after ``host_streams``). ``tok(buf, j, op, i, row)`` / ``sl(buf, off, op,
        i)``: the prefill's slices; ``w(gemm)``: a GEMM's weight slice; ``norm``: the post-attention norm weight's
        slice; ``ro`` (``paro``): the slice of the downs' rotation objects (``SlotRotOperator``)."""
        g = self.gemms(L, T)
        rb = self.rows()
        xa = "XR" if self.paro else "PXM"  # (the router's and the shared expert's A: a PARO layer's rotated copy)
        rl: list[tuple] = []
        r = g.router
        rl.append((r.op, tok(xa, 0, r.op, 0, rb[xa]), w(r), tok("LG", 0, r.op, 2, rb["LG"])))
        i_shared = len(rl)
        rl.append((g.sgu.op, tok(xa, 0, g.sgu.op, 0, rb[xa]), w(g.sgu), tok("HS", 0, g.sgu.op, 2, rb["HS"])))
        rl.append((g.sdown.op, tok("HS", 0, g.sdown.op, 0, rb["HS"]), w(g.sdown), tok("DS", 0, g.sdown.op, 2, rb["DS"])))
        i_experts = len(rl)
        gu, dn = self.gu[L], self.dn[L]
        cb = self.comb[T, dn.y_layout]
        rl.append((self.gnorm, sl("CBG", 0, self.gnorm, 0), norm, sl("XP", 0, self.gnorm, 2)))
        i_gemms = len(rl)
        rl.append((gu, sl("CBU", 0, gu, 0), sl("XP", 0, gu, 1), sl("H", 0, gu, 2)))
        if self.srot is not None:  # (the experts' h rotated in place for their downs)
            sr = self.srot
            rl.append((sr, sl("CBR", 0, sr, 0), ro, sl("H", 0, sr, 2), sl("H", 0, sr, 3)))
        rl.append((dn, sl("CBD", 0, dn, 0), sl("H", 0, dn, 1), sl("Y", 0, dn, 2)))
        rl.append((cb, sl("CBC", 0, cb, 0), sl("DS", 0, cb, 1), sl("DL", 0, cb, 2)))
        return rl, (i_shared, i_experts, i_gemms)

    @property
    def operators(self) -> list[ArtcOperator]:
        return [self.gnorm, *self._ops.values(), *self.comb.values(), *([self.srot] if self.srot else [])]

    # ------------------------------------------------------------------
    # The host step
    # ------------------------------------------------------------------

    def host_route(self, L: int, *, n: int, T: int, dev: OverlayDevice, lib: FusedElf, pool: ExpertPool | None = None,
                   bufs: Mapping[str, Buffer] | None = None) -> None:
        """Route the n valid tokens of a chunk of T from layer L's logits (LG) and write what the gathered norm needs:
        its control streams (CBG), the chunk counts (``lib``'s scratchpad parameters); ``host_streams`` writes the
        rest. ``pool``: the image's expert pool (``moe.pool``): the runs of the chunk's experts, in its slots or its
        ring (``ExpertPool.route``). ``bufs``: the device buffers the program's items address by name (default the
        device's: a chunk of a group, ``QwenPrefill.run_group``, reads its own residual)."""
        self._bufs = dev.buffers if bufs is None else bufs
        nb = n * self.rows()["LG"]
        dev.fetch("LG", 0, nb)
        lg = dev.view("LG")[:nb].view(np.float32).reshape(n, -1)
        ids, wts = MP.route(lg, self.K, E=self.E, per_col=self.E // COLS, pitch=lg.shape[1] // COLS, gating=self.gating,
                            bias=None if self.bias is None else self.bias[L], scale=self.scale, offsets=self.offsets,
                            out=self._routing)
        plan = MP.Plan.of(ids, cap=self.cap, E=self.E, out=self._plan)
        self._streams("CBG", self.gnorm, plan, dev=dev, lib=lib, x=self._addr(lib, "PXR" if self.plain else "PX"),
                      pitch=2 * self.H, xp=self._addr(lib, "XP"))
        counts = plan.counts | self.gnorm.groups(plan) << N_GROUPS
        if self.srot is not None:
            counts |= self.srot.items(plan) << N_ITEMS
        lib.set_params({f"{N_PARAM}{c}": int(v) for c, v in enumerate(counts)})
        runs = None if pool is None else pool.route(L, np.bincount(ids.reshape(-1), minlength=self.E))
        self._routed = (L, n, plan, wts, lg.reshape(-1)[self.gate:] if self.gated else None, runs, pool)

    def host_streams(self, L: int, *, n: int, T: int, dev: OverlayDevice, lib: FusedElf) -> None:
        """The rest of layer L's routed work (after ``host_route``): the markers in XP, the expert GEMMs' and the combine's
        control streams (CBU, CBD, CBC; PARO: the slot rotation's CBR), the weights (DS rows' last ``gather.wt_row(K)``
        fp32: the shared down writes the rest of them); an expert pool's packs of the layer done (``ExpertPool.ready``)."""
        L_, n_, plan, wts, gate, runs, pool = self._routed
        assert (L_, n_) == (L, n), (L_, L)
        addr = functools.partial(self._addr, lib)
        write = functools.partial(self._streams, dev=dev, lib=lib)
        dn, first = self.dn[L], self.img.region(L, "exp_gu")
        self.gu[L].marks(plan, self._bufs["XP"].map())
        for name, op, region, a, c in (("CBU", self.gu[L], first, "XP", "H"),
                                       ("CBD", dn, self.img.region(L, "exp_down"), "H", "Y")):
            # (an expert pool: each expert's run, from the image's first byte; the region's place in a run)
            slab = region.offset if runs is None else region.offset - first.offset
            write(name, op, plan, slab=addr("W", slab), half_bytes=region.col_stride, a=addr(a), c=addr(c), runs=runs)
        write("CBC", self.comb[T, dn.y_layout], plan.pos, y=addr("Y"))
        if self.srot is not None:
            write("CBR", self.srot, plan, h=addr("H"))
        row = self.rows()["DS"]
        _native.moe_weights(wts, T, dev.view("DS")[2 * COLS * self.pitch:T * row].view(np.float32), row // 4,
                            wt_row(self.K), shared_w(self.K), gate, self.rows()["LG"] // 4)
        if pool is not None:
            pool.ready()

    def _streams(self, name: str, op: GatherNormOperator | ExpertGemmOperator | CombineOperator | SlotRotOperator,
                 work: MP.Plan | np.ndarray, *, dev: OverlayDevice, lib: FusedElf,
                 **kw: int | np.ndarray | None) -> None:
        """An operator's control streams (``op.streams`` of ``work``, the plan or its rows) into its buffer."""
        out = dev.view(name)[:4 * COLS * op.cb_words].view(np.uint32).reshape(COLS, -1)
        for offset, nbytes in op.streams(work, out=out, at=self._addr(lib, name), **kw):
            dev.flush(name, offset, nbytes)

    def _addr(self, lib: FusedElf, name: str, off: int = 0) -> int:
        """A device buffer's device address (+ off bytes; ``host_route``'s buffers)."""
        return txn.device_address(self._bufs[name], off, lib._ctx)

    # ------------------------------------------------------------------
    # Time estimates
    # ------------------------------------------------------------------

    def layer_seconds(self, L: int, T: int, *, weight_s: float, row_s: float) -> float:
        """Estimated time of layer L's block for a chunk of T tokens: the experts' weights (an expert per chunk of
        CHUNK pairs: about min(E, T k) experts' slabs at weight_s per byte), the gathered rows and the outputs at
        row_s per byte."""
        slab = sum(self.img.region(L, r).col_bytes for r in ("exp_gu", "exp_down")) * 2  # (an expert: two halves)
        pairs = T * self.K
        chunks = min(self.E, pairs) + pairs / CHUNK
        rows = pairs * (2 * self.H + self.H * 9 / 8 + 2 * self.H + 2 * self.F * 9 / 8 +
                        4 * self.dn[L].c_slot / CHUNK)
        return chunks * slab * weight_s + rows * row_s
