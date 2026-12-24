"""Inkling's MoE in the prefill (``prefill.InklingPrefill``'s FFN; ``artlite.moe``'s work-list operators on
``image``'s expert units of 512, 512 and 128 channels of h, NVFP4). Per visit, after its FFN norm (XN: single bfp16
panels of rms(x) ffn_norm; XF: the FFN's input x as bf16 rows):

1. the router (``prefill.gemm.plan_phase``'s "router": its F32 rows as BFP16 planes, each expert's pair summed into
   fp32 logits) against x hi and x lo (XR: the FFN norm's [hi | lo] panels; LG, LG2, which the host sums: the decode's
   router takes x hi + lo too; single panels changed 2% of the top-8 sets a visit and 2.6x the prefill's KL to decode
   steps) — a piece of the program ends there;
2. the host's routing (``host_route``): the top 8 of sigmoid(l) + exp_probs_b (ties: the lower id), the weights
   sigmoid(l) / (their sum + 1e-20) times ``expert_weights_scale`` and the expert's down scale
   (``decode.route.top_k_bias``, the decode's); the chunks (``moe.plan.Plan``) and what the gathered norm reads: its
   control streams (CBG), its row groups' gate / up scales (GS: the experts' NVFP4 tensor scales, which the decode
   applies in its GEMVs), the columns' chunk counts; while the NPU runs the gathered norm, the host writes the rest
   (``host_streams``): the control streams of the experts' GEMMs (CBU0 .., CBD01, CBD2) and of the combine (CBC), the
   weights (DS);
3. the gathered norm (XP: rms(x) ffn_norm times the expert's gate / up scale); the experts' gate / up (EH, h = situ(gate,
   up)) in items of equal passes over the units' tail groups in order, as few as a chunk's drains fit their lock's range
   (``gate_ups``: NVFP4 2 of 18 passes, the first unit 0 and an eighth of unit 1, Q8_0 3 of 24), one design; UD-Q4_K_M's
   Q5_K units end in zero windows: an item each, at its first column, over the spare columns of the one before; their
   downs, which read EH at its pitch (Y01: units 0 and 1 as the two halves, row groups of 2; Y2: unit 2's, row groups
   of 8, from column 1024); the combine (DL: per token sum_i w_i (Y01_i + Y2_i), bf16 rows; one per size and the downs'
   layouts: NVFP4's, Q8_0's), which the FFN's post conv takes.

The buffers are the chunk's, shared by the visits (one visit's block in flight). ``cap``: chunks per column at most
(a chunk of ``max(sizes)`` tokens: ceil((E + max_t k / CHUNK) / COLS))."""

import functools
from collections.abc import Callable

import numpy as np

from artlite import _native, txn
from artlite.decode.route import top_k_bias
from artlite.moe import plan as MP
from artlite.moe.expert_gemm import MAX_REPEAT, N_GROUPS, N_PARAM, ExpertGemmOperator
from artlite.moe.gather import CombineOperator, GatherNormOperator, ds_row, wt_row
from artlite.moe.plan import CHUNK
from artlite.operators.design import COLS
from artlite.prefill import gemm as PG

from .image import EXPERT_UNITS


class InkMoE:
    """The MoE blocks of an Inkling image's physical ``layers`` for chunks of ``sizes`` tokens in sub-chunks of at most
    ``sub`` (module docstring)."""

    def __init__(self, image: object, *, layers: list[int], sizes: tuple[int, ...], sub: int, eps: float):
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
            gu, (gus, width) = image.region(L, "exp_gu0"), self.gate_ups(L)
            ops = {f"gu{n}": self._op(ExpertGemmOperator.of("gu", gu, cap=self.cap, out=width, expert_halves=1, act="situ",
                                                            situ_lb=lb, row_tiles=n)) for n, *_ in gus}
            dn01, dn2 = image.region(L, "exp_dn0"), image.region(L, "exp_dn2")
            ops["dn01"] = self._op(ExpertGemmOperator.of("down", dn01, cap=self.cap, out=self.H, a_pitch=width))
            ops["dn2"] = self._op(ExpertGemmOperator.of("down", dn2, cap=self.cap, out=self.H, expert_halves=1, a_pitch=width))
            self.units[L] = ops
            # (per item: its control stream, its operator, its slab's offset in the image, where its weights and columns
            # are (``ExpertGemmOperator.streams``), A, C)
            uo = image.unit_offsets(L)
            run = {"half_bytes": uo[1], "stride": uo[-1]}
            self.gemm_items[L] = [(f"CBU{i}", f"gu{row_tiles}", slab, {**run, "col0": col0, "parts": parts}, "XP", "EH")
                                  for i, (row_tiles, slab, col0, parts) in enumerate(gus)] + \
                [("CBD01", "dn01", dn01.offset, run, "EH", "Y01"),
                 ("CBD2", "dn2", dn2.offset, {**run, "col0": EXPERT_UNITS[2][0]}, "EH", "Y2")]
        self.comb = {}
        for u in self.units.values():
            for T in sizes:
                key = (T, u["dn01"].y_layout, u["dn2"].y_layout)
                if key not in self.comb:
                    self.comb[key] = CombineOperator(E=self.H, T=T, ds_pitch=0, y_layout=key[1], K=self.K, y2=key[2])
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

    @property
    def operators(self) -> list[object]:
        return [self.gnorm, *self._ops.values(), *self.comb.values()]

    # ------------------------------------------------------------------
    # Operators and buffers
    # ------------------------------------------------------------------

    def router(self, L: int, t: int) -> PG.PhasePlan:
        """Layer L's router over sub-chunks of t tokens, its A panels [x hi | x lo] (``PrefillNormOperator(lo=True)``):
        an item per half (``lo_off``), the host sums their logits (``logits``)."""
        return PG.plan_phase(self.img, self.img.region(L, "router"), t, ops=self._gemms, a_width=2 * self.H)

    @property
    def lo_off(self) -> int:
        """Bytes from a token group's x hi panels to its x lo panels (the router's second item's A)."""
        return self.H // 8 * 72

    def rows(self, t: int) -> dict[str, int]:
        """Bytes per token of the per-token buffers (LG: the router's rows at sub-chunks of t; DS: the combine's
        weights; DL: the delta)."""
        lg = 2 * self.router(self.layers[0], t).layout.N
        return {"XR": 2 * self.H * 9 // 8, "LG": lg, "LG2": lg, "DS": 2 * ds_row(0, self.K),
                "DL": 2 * self.H}

    def fixed(self) -> dict[str, int]:
        """Bytes of the chunk-independent buffers (the control streams, GS, XP, EH, Y01, Y2: the layers' largest)."""
        out = {"CBG": 4 * COLS * self.gnorm.cb_words, "CBC": 4 * COLS * max(c.cb_words for c in self.comb.values()),
               "GS": 4 * COLS * self.gnorm.n_groups, "XP": 2 * COLS * self.cap * self.gnorm.slot}
        for L, items in self.gemm_items.items():
            ops = self.units[L]
            for name, op, _, _, _, c in items:
                o = ops[op]
                out[name] = max(out.get(name, 0), 4 * COLS * o.cb_words)
                out[c] = max(out.get(c, 0), 2 * COLS * self.cap * o.c_slot)
        return out

    def items(self, L: int, T: int, *, sl: object, norm: str) -> list[tuple]:
        """Layer L's block for a chunk of T tokens after its router (the host's routing before the first): the
        gathered norm, the units' GEMMs, the combine. ``sl(buf, off, op, i)``: the prefill's slices; ``norm``: the
        FFN norm weight's slice."""
        u = self.units[L]
        g = self.gnorm
        cb = self.comb[(T, u["dn01"].y_layout, u["dn2"].y_layout)]
        rl = [(g, sl("CBG", 0, g, 0), norm, sl("GS", 0, g, 2), sl("XP", 0, g, 3))]
        for name, op, _, _, a, c in self.gemm_items[L]:
            o = u[op]
            rl.append((o, sl(name, 0, o, 0), sl(a, 0, o, 1), sl(c, 0, o, 2)))
        rl.append((cb, sl("CBC", 0, cb, 0), sl("DS", 0, cb, 1), sl("DL", 0, cb, 2)))
        return rl

    # ------------------------------------------------------------------
    # The host step
    # ------------------------------------------------------------------

    def logits(self, L: int, *, n: int, t: int, dev: object) -> np.ndarray:
        """The n valid tokens' router logits (n, E) fp32: the sums of x hi's (LG) and x lo's (LG2), ``host_route``'s."""
        (hi, lo), lay = self._router_rows(L, n=n, t=t, dev=dev)
        c0, per = lay["col0"], lay["per_col"]
        a, b = (r.reshape(n, COLS, lay["pitch"])[:, :, c0:c0 + per] for r in (hi, lo))
        return (a + b).reshape(n, self.E)

    def _router_rows(self, L: int, *, n: int, t: int, dev: object) -> tuple[list[np.ndarray], dict[str, int]]:
        """The n valid tokens' router rows (n, row) fp32 of x hi (LG) and x lo (LG2), and where their logits lie
        (``decode.route.top_k_bias``' layout: the router's layout at sub-chunks of t)."""
        lay = self.router(L, t).layout
        rb = 2 * lay.N
        rows = []
        for name in ("LG", "LG2"):
            dev.fetch(name, 0, n * rb)
            rows.append(dev.view(name)[:n * rb].view(np.float32).reshape(n, -1))
        return rows, {"E": self.E, "per_col": self.E // COLS, "pitch": lay.pitch // 2, "col0": lay.off["router"] // 2}

    def host_route(self, L: int, *, n: int, T: int, t: int, xf: str, dev: object, lib: object,
                   buf: Callable[[str], tuple[str, int]] | None = None) -> None:
        """Route the n valid tokens of a chunk of T from layer L's logits (LG) and write what the gathered norm needs
        (module docstring's step 2): the plan, its control streams (the gathered norm reads XF's rows, ``xf``: its
        buffer), the row groups' scales and the chunk counts; ``host_streams`` writes the rest. ``buf``: a buffer name's
        device buffer and offset (the prefill's pooled buffers)."""
        bias, dsc, gsc = self.tab[L]
        (hi, lo), lay = self._router_rows(L, n=n, t=t, dev=dev)
        ids, wts = top_k_bias(hi, self.K, bias, dsc, lo=lo, out=self._routing, **lay)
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

    def host_streams(self, L: int, *, n: int, T: int, dev: object, lib: object,
                     buf: Callable[[str], tuple[str, int]] | None = None) -> None:
        """The rest of layer L's routed work (after ``host_route``): the control streams of the units' GEMMs and of the
        combine, the weights into DS."""
        L_, n_, plan, wts = self._routed
        assert (L_, n_) == (L, n), (L_, L)
        addr = functools.partial(self._addr, dev=dev, lib=lib, buf=buf)
        u = self.units[L]
        for name, op, slab, where, a, c in self.gemm_items[L]:
            self._write(name, u[op], plan, dev=dev, at=addr(name), slab=addr("W") + slab, a=addr(a), c=addr(c), **where)
        self._write("CBC", self.comb[(T, u["dn01"].y_layout, u["dn2"].y_layout)], plan.pos, dev=dev, at=addr("CBC"),
                    y=(addr("Y01"), addr("Y2")))
        row = 2 * ds_row(0, self.K)
        _native.moe_weights(wts, T, dev.view("DS")[:T * row].view(np.float32), row // 4, wt_row(self.K))

    def _write(self, name: str, op: object, work: object, *, dev: object, at: int, **kw: object) -> None:
        """An operator's control streams (``op.streams`` of ``work``, the plan or its rows) into its buffer ``name`` (at
        device address ``at``), their bytes flushed (the buffers hold the largest chunk's)."""
        out = dev.view(name)[:4 * COLS * op.cb_words].view(np.uint32).reshape(COLS, -1)
        for offset, nbytes in op.streams(work, out=out, at=at, **kw):
            dev.flush(name, offset, nbytes)

    @staticmethod
    def _addr(name: str, *, dev: object, lib: object, buf: Callable[[str], tuple[str, int]] | None) -> int:
        """A buffer's device address (``buf``: a name's device buffer and offset)."""
        b, o = buf(name) if buf is not None else (name, 0)
        return txn.device_address(dev.buffers[b], o, lib._ctx)


__all__ = ["InkMoE"]
