"""Inkling's MoE in the prefill (``prefill.InklingPrefill``'s FFN; ``artlite.moe``'s work-list operators on
``image``'s expert units of 512, 512 and 128 channels of h; NVFP4, Q8_0 or Q4_0 tiles, a gate / up's Q5_K, a down's
Q5_0 or Q5_1). Per visit, after its FFN norm (XR: rms(x) ffn_norm as [hi | lo] bfp16 panels; XF: the FFN's input x as
bf16 rows):

1. the router (``artlite.moe.gemm.router``: its F32 rows as BFP16 planes against XR, one item over the chunk that
   reads each weight k-tile once and sums both planes' products and each expert's pair into fp32 logits, LG; the
   decode's router takes x hi + lo too: single panels changed 2% of the top-8 sets a visit and 2.6x the prefill's KL
   to decode steps) — a piece of the program ends there;
2. the host's routing (``host_route``): the top 8 of sigmoid(l) + exp_probs_b (ties: the lower id), the weights
   sigmoid(l) / (their sum + 1e-20) times ``expert_weights_scale`` and the expert's down scale
   (``decode.route.top_k_bias``, the decode's); the chunks (``moe.plan.Plan``) and what the gathered norm reads: its
   control streams (CBG), its row groups' gate / up scales (GS: the experts' NVFP4 tensor scales, which the decode
   applies in its GEMVs), the columns' chunk counts; while the NPU runs the gathered norm, the host writes the rest
   (``host_streams``): the control streams of the experts' GEMMs (CBU0 .., CBD) and of the combine (CBC), the weights
   (DS);
3. the gathered norm (XP: rms(x) ffn_norm times the expert's gate / up scale); the experts' gate / up (EH, h =
   situ(gate, up)) in items of equal passes over the units' tail groups in order, as few as a chunk's drains fit their
   lock's range (``gate_ups``: NVFP4 2 of 18 passes, the first unit 0 and an eighth of unit 1, Q8_0 3 of 24), one
   design; Q5_K units end in zero windows: an item each, at its first column, over the spare columns of the one
   before; the experts' down (EY: units 0 and 1 as the two halves, unit 2 the third part; rows of bfp16ebs8 blocks of
   8 values, as reading them bounds the combine, in mini-blocks of tokens: ``expert_gemm``; bf16 where a tile's rows
   are no whole blocks: Q5_0's 13, Q5_1's 12); the combine (DL: per token sum_i w_i EY_i, bf16 rows; one per size and
   the downs' layouts: NVFP4's, Q8_0's, ...), which the FFN's post conv takes.

The buffers are the chunk's, shared by the visits (one visit's block in flight). ``cap``: chunks per column at most
(a chunk of ``max(sizes)`` tokens: ceil((E + max_t k / CHUNK) / COLS))."""

import functools
from collections.abc import Callable

import numpy as np

from artlite import _native, txn
from artlite.decode.route import top_k_bias
from artlite.moe import gemm as MG
from artlite.moe import plan as MP
from artlite.moe.expert_gemm import MAX_REPEAT, N_GROUPS, N_PARAM, ExpertGemmOperator
from artlite.moe.gather import CombineOperator, GatherNormOperator, ds_row, wt_row
from artlite.moe.plan import CHUNK
from artlite.operators.base import ArtcOperator
from artlite.operators.design import COLS
from artlite.operators.fused import Library
from artlite.overlay import OverlayDevice
from artlite.prefill import gemm as PG
from artlite.prefill.chunks import CHUNK_T

from .image import EXPERT_UNITS, InklingImage


class InkMoE:
    """The MoE blocks of an Inkling image's physical ``layers`` for chunks of ``sizes`` tokens in sub-chunks of at most
    ``sub`` (module docstring)."""

    def __init__(self, image: InklingImage, *, layers: list[int], sizes: tuple[int, ...], sub: int, eps: float):
        cfg = image.cfg
        self.img, self.cfg, self.layers, self.sub = image, cfg, list(layers), sub
        self.H, self.E, self.K = cfg.hidden_size, cfg.n_experts, cfg.n_experts_used
        self.cap = -(-(self.E + -(-max(sizes) * self.K // CHUNK)) // COLS)
        # (a visit's host step's arrays, written again by the next one's)
        self._routing = np.empty((max(sizes), self.K), np.int32), np.empty((max(sizes), self.K), np.float32)
        self._plan = MP.Plan.empty(cap=self.cap, T=max(sizes), K=self.K)
        self._gemms: dict = {}
        self._ops: dict = {}
        self.gnorm = GatherNormOperator(E=self.H, eps=eps, cap=self.cap, scales=True)
        lb = cfg.situ_linear_beta
        self.units, self.gemm_items = {}, {}
        for L in self.layers:
            dn, third = image.region(L, "exp_dn0"), image.region(L, "exp_dn2")
            gu, (gus, width) = image.region(L, "exp_gu0"), self.gate_ups(L)
            ops = {f"gu{n}": self._op(ExpertGemmOperator.of("gu", gu, cap=self.cap, out=width, expert_halves=1, act="situ",
                                                            situ_lb=lb, row_tiles=n)) for n, *_ in gus}
            down = functools.partial(ExpertGemmOperator.of, "down", dn, cap=self.cap, out=self.H, third=third,
                                     a_pitch=width if width != cfg.expert_ffn else 0)
            op = down()  # (its rows of Y as bfp16 blocks where its layout allows them)
            ops["dn"] = self._op(down(y_bfp16=True) if op.y_fits_bfp16 else op)
            self.units[L] = ops
            # (per item: its control stream, its operator, its slab's offset in the image, where its weights and columns
            # are (``ExpertGemmOperator.streams``), A, C)
            uo = image.unit_offsets(L)
            run = {"half_bytes": uo[1], "stride": uo[-1]}
            self.gemm_items[L] = [(f"CBU{i}", f"gu{row_tiles}", slab, {**run, "col0": col0, "parts": parts}, "XP", "EH")
                                  for i, (row_tiles, slab, col0, parts) in enumerate(gus)] + \
                [("CBD", "dn", dn.offset, {**run, "third": third.offset - dn.offset}, "EH", "EY")]
        # (the router's fp32 logits per token and column: the column's experts first)
        self.router_pitch = MG.router_pitch(image.region(self.layers[0], "router"))
        self.comb = {}
        for u in self.units.values():
            for T in sizes:
                key = (T, u["dn"].y_layout, u["dn"].c_blocks)
                if key not in self.comb:
                    self.comb[key] = CombineOperator(E=self.H, T=T, ds_pitch=0, y_layout=key[1], K=self.K, y_bfp16=key[2])
        # the host's tables per layer: exp_probs_b, the downs' scales times expert_weights_scale, the gate / up scales
        g = image.gguf

        def vec(name: str, default: float = 1.0) -> np.ndarray:  # (a layer without NVFP4 experts has no scales)
            if name not in g:
                return np.full(self.E, default)
            return np.asarray(g.tensor(name).dequantize(), np.float64).reshape(-1)

        self.tab = {L: (vec(f"blk.{L}.exp_probs_b.bias", 0.0).astype(np.float32),
                        vec(f"blk.{L}.ffn_down_exps.scale") * cfg.expert_weights_scale,
                        vec(f"blk.{L}.ffn_gate_up_exps.scale").astype(np.float32)) for L in self.layers}

    def gate_ups(self, L: int) -> tuple[list[tuple[int, int, int, tuple[tuple[int, int], ...]]], int]:
        """Layer L's gate / up items (module docstring): (row tiles, their slab's offset, their first column of EH, their
        passes' places: (bytes after the slab, passes) per unit), and EH's columns."""
        rs = [self.img.region(L, f"exp_gu{u}") for u in range(len(EXPERT_UNITS))]
        b, qg = rs[0].blocks[0], rs[0].qg
        passes = [r.blocks[0].tiles // qg for r in rs]
        out = 8 * (qg * b.R // 16)  # (a pass's columns)
        group = (qg * rs[0].n_kc - qg + 1) * rs[0].tile_bytes  # (a tail group: its row tiles' full chunks, its tail tile)
        if any(p * out != n for p, (_, n) in zip(passes, EXPERT_UNITS)):
            return ([(r.blocks[0].tiles, r.offset, h0, ()) for r, (h0, _) in zip(rs, EXPERT_UNITS)],
                    max(h0 + p * out for p, (h0, _) in zip(passes, EXPERT_UNITS)))
        total = sum(passes)
        items = next(n for n in range(1, total + 1) if total % n == 0 and 2 * total // n <= MAX_REPEAT)
        per = total // items
        where = [(r.offset, p) for r, n in zip(rs, passes) for p in range(n)]
        out_items = []
        for i in range(items):
            mine = where[i * per:(i + 1) * per]
            first = [(at + p * group, sum(a == at for a, _ in mine)) for j, (at, p) in enumerate(mine)
                     if not j or at != mine[j - 1][0]]
            assert len(first) <= 2, (L, first)
            out_items.append((per * qg, first[0][0], i * per * out, tuple((at - first[0][0], n) for at, n in first)))
        return out_items, total * out

    def _op(self, op: ExpertGemmOperator) -> ExpertGemmOperator:
        """One object per distinct design (the layers share them)."""
        return self._ops.setdefault((op.kind, op.fmt, op.R, op.N, op.G, op.passes, op.cap, op.a_pitch), op)

    def _combine(self, L: int, T: int) -> CombineOperator:
        """Layer L's combine of T tokens: of its down's rows."""
        dn = self.units[L]["dn"]
        return self.comb[(T, dn.y_layout, dn.c_blocks)]

    @property
    def operators(self) -> list[ArtcOperator]:
        return [self.gnorm, *self._ops.values(), *self.comb.values()]

    # ------------------------------------------------------------------
    # Operators and buffers
    # ------------------------------------------------------------------

    def router(self, L: int, T: int) -> PG.Gemm:
        """Layer L's router over a chunk of T tokens, its A panels [x hi | x lo] (``PrefillNormOperator(lo=True)``;
        from a sub-chunk on its cores read T from ``CHUNK_T``)."""
        return MG.router(self.img.region(L, "router"), T, ops=self._gemms, whole=T >= self.sub, mc_param=CHUNK_T,
                         mc_unit=1)

    def rows(self) -> dict[str, int]:
        """Bytes per token of the per-token buffers (LG: the router's rows, per column its experts' fp32 logits; DS: the
        combine's weights; DL: the delta)."""
        return {"XR": 2 * self.H * 9 // 8, "LG": 4 * COLS * self.router_pitch, "DS": 2 * ds_row(0, self.K),
                "DL": 2 * self.H}

    def fixed(self) -> dict[str, int]:
        """Bytes of the chunk-independent buffers (the control streams, GS, XP, EH, EY: the layers' largest)."""
        out = {"CBG": 4 * COLS * self.gnorm.cb_words, "CBC": 4 * COLS * max(c.cb_words for c in self.comb.values()),
               "GS": 4 * COLS * self.gnorm.n_groups, "XP": 2 * COLS * self.cap * self.gnorm.slot}
        for L, items in self.gemm_items.items():
            ops = self.units[L]
            for name, op, _, _, _, c in items:
                o = ops[op]
                out[name] = max(out.get(name, 0), 4 * COLS * o.cb_words)
                out[c] = max(out.get(c, 0), 2 * COLS * self.cap * o.c_slot)
        return out

    def items(self, L: int, T: int, *, sl: Callable[[str, int, ArtcOperator, int], str], norm: str) -> list[tuple]:
        """Layer L's block for a chunk of T tokens after its router (the host's routing before the first): the
        gathered norm, the units' GEMMs, the combine. ``sl(buf, off, op, i)``: the prefill's slices; ``norm``: the
        FFN norm weight's slice."""
        u = self.units[L]
        g = self.gnorm
        cb = self._combine(L, T)
        rl = [(g, sl("CBG", 0, g, 0), norm, sl("GS", 0, g, 2), sl("XP", 0, g, 3))]
        for name, op, _, _, a, c in self.gemm_items[L]:
            o = u[op]
            rl.append((o, sl(name, 0, o, 0), sl(a, 0, o, 1), sl(c, 0, o, 2)))
        rl.append((cb, sl("CBC", 0, cb, 0), sl("DS", 0, cb, 1), sl("DL", 0, cb, 2)))
        return rl

    # ------------------------------------------------------------------
    # The host step
    # ------------------------------------------------------------------

    def logits(self, *, n: int, dev: OverlayDevice) -> np.ndarray:
        """The n valid tokens' router logits (n, E) fp32 (``host_route``'s)."""
        rows = self._router_rows(n=n, dev=dev)
        return rows.reshape(n, COLS, self.router_pitch)[:, :, :self.E // COLS].reshape(n, self.E)

    def _router_rows(self, *, n: int, dev: OverlayDevice) -> np.ndarray:
        """The n valid tokens' router rows (n, COLS router_pitch) fp32 (LG)."""
        rb = 4 * COLS * self.router_pitch
        dev.fetch("LG", 0, n * rb)
        return dev.view("LG")[:n * rb].view(np.float32).reshape(n, -1)

    def host_route(self, L: int, *, n: int, xf: str, dev: OverlayDevice, lib: Library,
                   buf: Callable[[str], tuple[str, int]] | None = None) -> None:
        """Route the n valid tokens of a chunk from layer L's logits (LG) and write what the gathered norm needs
        (module docstring's step 2): the plan, its control streams (the gathered norm reads XF's rows, ``xf``: its
        buffer), the row groups' scales and the chunk counts; ``host_streams`` writes the rest. ``buf``: a buffer name's
        device buffer and offset (the prefill's pooled buffers)."""
        bias, dsc, gsc = self.tab[L]
        ids, wts = top_k_bias(self._router_rows(n=n, dev=dev), self.K, bias, dsc, E=self.E, per_col=self.E // COLS,
                              pitch=self.router_pitch, out=self._routing)
        plan = MP.Plan.of(ids, cap=self.cap, E=self.E, out=self._plan)
        g = self.gnorm
        addr = functools.partial(self._addr, dev=dev, lib=lib, buf=buf)
        self._write("CBG", g, plan, dev=dev, at=addr("CBG"), x=addr(xf), pitch=2 * self.H, xp=addr("XP"))
        gs = g.group_scales(plan, gsc)
        dev.view("GS")[:gs.nbytes] = gs.view(np.uint8).reshape(-1)
        dev.flush("GS", 0, gs.nbytes)
        counts = plan.counts | g.groups(plan) << N_GROUPS
        lib.set_params({f"{N_PARAM}{c}": int(v) for c, v in enumerate(counts)})
        self._routed = (L, n, plan, wts)

    def host_streams(self, L: int, *, n: int, T: int, dev: OverlayDevice, lib: Library,
                     buf: Callable[[str], tuple[str, int]] | None = None) -> None:
        """The rest of layer L's routed work (after ``host_route``): the markers in XP, the control streams of the units'
        GEMMs and of the combine, the weights into DS."""
        L_, n_, plan, wts = self._routed
        assert (L_, n_) == (L, n), (L_, L)
        addr = functools.partial(self._addr, dev=dev, lib=lib, buf=buf)
        u = self.units[L]
        b, o = buf("XP") if buf is not None else ("XP", 0)
        op = u[self.gemm_items[L][0][1]]
        op.marks(plan, dev.view(b)[o:o + 2 * COLS * self.cap * op.a_slot])
        for name, op, slab, where, a, c in self.gemm_items[L]:
            self._write(name, u[op], plan, dev=dev, at=addr(name), slab=addr("W") + slab, a=addr(a), c=addr(c), **where)
        self._write("CBC", self._combine(L, T), plan.pos, dev=dev, at=addr("CBC"), y=addr("EY"))
        row = 2 * ds_row(0, self.K)
        _native.moe_weights(wts, T, dev.view("DS")[:T * row].view(np.float32), row // 4, wt_row(self.K))

    def _write(self, name: str, op: ExpertGemmOperator | GatherNormOperator | CombineOperator,
               work: MP.Plan | np.ndarray, *, dev: OverlayDevice, at: int,
               **kw: int | tuple[tuple[int, int], ...]) -> None:
        """An operator's control streams (``op.streams`` of ``work``, the plan or its rows) into its buffer ``name`` (at
        device address ``at``), their bytes flushed (the buffers hold the largest chunk's)."""
        out = dev.view(name)[:4 * COLS * op.cb_words].view(np.uint32).reshape(COLS, -1)
        for offset, nbytes in op.streams(work, out=out, at=at, **kw):
            dev.flush(name, offset, nbytes)

    @staticmethod
    def _addr(name: str, *, dev: OverlayDevice, lib: Library, buf: Callable[[str], tuple[str, int]] | None) -> int:
        """A buffer's device address (``buf``: a name's device buffer and offset)."""
        b, o = buf(name) if buf is not None else (name, 0)
        return txn.device_address(dev.buffers[b], o, lib._ctx)


__all__ = ["InkMoE"]
