"""``PrepOperator``: the attention's prep (Q, K, V of a chunk into the attention's operands and the cache's records;
module docstring of ``prefill.attn``)."""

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
    sync_parameters,
)
from ...iron.controlflow import forever_, range_
from ...iron.device import Tile
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...operators import kmath, templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, MAX_BD_ITER, steps, stream_walk
from ...operators.kernel_source import kernel_prefix
from ...operators.util import Attr, bf16_hilo, regions
from ..gemm import Layout
from .shape import P_CS, P_KV, P_KVR, Shape

_PREP = templating.load("artlite/prefill/attn/prep.cc.jinja")


def _cores(T: int, pg: int) -> tuple:
    """The Q / K / V core bodies the designs share over T tokens (``t_p``: the parameter that holds them, ``steps``):
    with a norm its weights first (``k_prm``: from the B stream's first object), a Q core's objects of 8 tokens, the K
    and V objects of a cache group (``pg`` positions)."""
    rg = pg // 8

    def prm(b_h: ObjectFifoHandle, fn: Kernel | None, ws: Buffer) -> None:
        if fn is not None:
            w = b_h.acquire(1)
            fn(w, ws)
            b_h.release(1)

    def core_q(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fn: Kernel, ws: Buffer, n: int,
               k_prm: Kernel | None, t_p: ScratchpadParameter | None) -> None:
        for _ in forever_():
            prm(b_h, k_prm, ws)
            for _ in steps(T // 8, t_p, 8):
                x = a_h.acquire(1)
                cs = b_h.acquire(1)
                out = o_h.acquire(1)
                for h in range(n):
                    fn(x, cs, ws, out, h, n)
                o_h.release(1)
                b_h.release(1)
                a_h.release(1)

    def core_k(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fn: Kernel, ws: Buffer,
               k_prm: Kernel | None, t_p: ScratchpadParameter | None) -> None:
        for _ in forever_():
            prm(b_h, k_prm, ws)
            for _ in steps(T // pg, t_p, pg):
                out = o_h.acquire(1)
                for r in range_(rg):
                    x = a_h.acquire(1)
                    cs = b_h.acquire(1)
                    fn(x, cs, ws, out, r)
                    b_h.release(1)
                    a_h.release(1)
                o_h.release(1)

    def core_v(a_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fn: Kernel, t_p: ScratchpadParameter | None) -> None:
        for _ in forever_():
            for _ in steps(T // pg, t_p, pg):
                out = o_h.acquire(1)
                for r in range_(rg):
                    x = a_h.acquire(1)
                    fn(x, out, r)
                    a_h.release(1)
                o_h.release(1)

    return core_q, core_k, core_v


class PrepOperator(ArtcOperator):
    """The attention prep of T tokens (module docstring). Runtime sequence: G (the qkv GEMM's output, ``layout``), CS
    (``cs_table`` of every position, as bf16 pairs), QS (per column and token group of 8 its heads' Q units, then their
    gates; with ``plain`` per token group every column's Q units, then every column's gates:
    ``groups.GroupAttnOperator``'s), KV (the layer's cache: COLS KV heads of ``kv_bytes`` each, ``kv_pad`` bytes past
    them); with ``norm`` (Qwen3: q and k RMS-normed per head with weights per dim before RoPE, ``eps``) NW, the layer's
    [q_norm | k_norm] fp32 (``nw_bytes``: the B stream's first object, before the cos / sin rows). Parameters
    ``params``."""

    STACK = 1024
    pfx = kernel_prefix("pap")

    def __init__(self, *, T: int, shape: Shape, layout: Layout, kv_bytes: int, cs_positions: int, kv_pad: int = 0,
                 norm: bool = False, eps: float = 1e-6, kv0: int = 0, wrap: int = 0, t_param: str = "",
                 plain: bool = False, kv_params: tuple[str, str] = (P_KV, P_KVR)):
        """``kv0``: the bytes of a KV head's cache before its group 0 (a sliding-window cache's guard); ``wrap``: the cache
        a ring of that many groups (``decode.attn_overlay.CacheKind.wrap``: group g at slot g % wrap, a chunk within one
        turn of it), its offset ``P_KVR`` (the other caches' ``P_KV`` in the same programs); ``kv_params``: the names of
        the two (a drafter's preps in a model's programs: ``P_DKV``, ``P_DKVR``); ``t_param``: the scratchpad parameter
        holding T, which the cores' loops read (the sizes' programs then differ in their runtime sequence)."""
        s = shape
        assert T % s.pg == 0 and T // s.pg <= 64 and {"q", "k", "v"} <= set(layout.off)
        assert s.qh in (2, 3, 4, 8) and s.used % 1152 == 0 and s.per in (1, 2, 4)
        assert s.per == 1 or (s.qh in (2, 4) and s.hd % (s.per * 32) == 0), "columns sharing a KV head: 2 or 4 heads each"
        assert not (s.gate or s.gp) or (s.per > 1 and "g" in layout.off), "the gates: the cores such columns leave free"
        assert s.gp in (0, 1) and (plain or s.per < 4), "four columns a KV head: the groups' attention"
        self.T, self.shape, self.layout, self.kv_bytes, self.cs_positions = T, s, layout, kv_bytes, cs_positions
        self.kv_pad, self.norm, self.eps, self.kv0, self.wrap, self.t_param = kv_pad, norm, eps, kv0, wrap, t_param
        self.plain, self.p_kv = plain, kv_params[wrap > 0]
        self.nq = [-(-s.qh // 2), s.qh // 2]  # (the Q cores' heads)
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    @staticmethod
    def nw_bytes(hd: int) -> int:
        """Bytes of a layer's NW object (the B stream's objects: 8 positions' cos / sin; its weights 8 hd)."""
        return 8 * 2 * hd * 2

    def workspace(self) -> dict[str, int]:
        hd = self.shape.hd
        return regions([("row", 4 * hd), ("stage", 32 * hd)] + ([("nrm", 8 * hd)] if self.norm else []))

    def get_kernel_src(self) -> str:
        p = self.pfx
        s = self.shape
        return _PREP.render(p=p, HD=s.hd, ND=s.nd, KP=s.kp, QP=s.qp, KREC=s.rec.k_bytes, QUNIT=s.qunit,
                            qc=bf16_hilo(s.scale), w=Attr(self.workspace()), NORM=self.norm, eps=repr(self.eps),
                            GATE=s.gate, QH=s.qh, GP=s.gp, tmax=repr(kmath.SIGMOID.t_max))

    @property
    def n_cs(self) -> int:
        return self.cs_positions * 2 * self.shape.hd

    @property
    def n_qs(self) -> int:
        """bf16 of the QS argument (class docstring)."""
        return self.T // 8 * COLS * self.shape.tgu // 2

    @property
    def n_kv(self) -> int:
        return (self.shape.kvh * self.kv_bytes + self.kv_pad) // 2

    def get_arg_spec(self) -> list[ArgSpec]:
        nw = [ArgSpec("in", (self.nw_bytes(self.shape.hd) // 2,), bfloat16)] if self.norm else []
        return [ArgSpec("in", (self.T * self.layout.N,), bfloat16), ArgSpec("in", (self.n_cs,), bfloat16, bound=True),
                ArgSpec("out", (self.n_qs,), bfloat16),
                ArgSpec("out", (self.n_kv,), bfloat16, heads=self.shape.kvh, pitch=self.kv_bytes, bound=True), *nw]

    def params(self, p0: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk at position p0 (a group start)."""
        assert p0 + self.T <= self.cs_positions
        return {P_CS: 2 * self.shape.hd * p0, **self.kv_offset(p0)}

    def kv_offset(self, p0: int) -> dict[str, int]:
        """The parameter of the cache at position p0 (a group start)."""
        s, g = self.shape, p0 // self.shape.pg
        assert p0 % s.pg == 0
        if self.wrap:
            assert g % self.wrap + self.T // s.pg <= self.wrap, (p0, self.T, "a chunk across the ring's wrap")
            g %= self.wrap
        return {self.p_kv: s.group // 2 * g}

    def get_design(self) -> Module:
        return self._column_design() if self.shape.per == 1 else self._shared_design()

    def _column_design(self) -> Module:
        """One column per KV head (``Shape.per`` 1): Q cores (c, 2), (c, 3), K (c, 4), V (c, 5)."""
        p, T, lay, s = self.pfx, self.T, self.layout, self.shape
        hd, N, pitch, nq = s.hd, lay.N, lay.pitch, self.nq
        bf = bfloat16
        q_ty = [array((8 * n * hd,), bf) for n in nq]  # 8 rows of a Q core's heads
        row_ty = array((8 * hd,), bf)  # 8 rows of K or V
        cs_ty = array((8 * 2 * hd,), bf)  # 8 positions x [cos | sin] fp32
        qo_ty = [array((n * s.qunit // 2,), bf) for n in nq]
        kg_ty = array((s.kp * s.used // 2,), bf)  # a group's K objects (their records)
        vg_ty = array((s.used // 2,), bf)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        k_q = Kernel(f"{p}_q0", [q_ty[0], cs_ty, ws_ty, qo_ty[0], np.int32, np.int32])
        k_q1 = Kernel(f"{p}_q1", [q_ty[1], cs_ty, ws_ty, qo_ty[1], np.int32, np.int32])
        k_k = Kernel(f"{p}_k", [row_ty, cs_ty, ws_ty, kg_ty, np.int32])
        k_v = Kernel(f"{p}_v", [row_ty, vg_ty, np.int32])
        k_prm = Kernel(f"{p}_prm", [cs_ty, ws_ty]) if self.norm else None
        p_cs, p_kv = ScratchpadParameter(P_CS, np.int32), ScratchpadParameter(self.p_kv, np.int32)
        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None
        n_tg, n_grp = T // 8, T // s.pg

        # per column and token group [Q core 0's rows | Q core 1's | K rows | V rows], split in the memtile
        sizes = [8 * nq[0] * hd, 8 * nq[1] * hd, 8 * hd, 8 * hd]
        offs = [sum(sizes[:i]) for i in range(4)]
        a3 = [ObjectFifo(array((sum(sizes),), bf), name=f"lp_a{c}", depth=2) for c in range(COLS)]
        a1 = [a3[c].cons().split(offs, tile=Tile(c, 1), depths=[2] * 4, obj_types=[*q_ty, row_ty, row_ty],
                                 names=[f"lp_a{c}_{i}" for i in range(4)]) for c in range(COLS)]
        b = [ObjectFifo(cs_ty, name=f"lp_b{c}", depth=2) for c in range(COLS)]
        # the Q cores' units joined per token group; the K and V cores' group objects joined per group
        o3 = [ObjectFifo(array((s.qh * s.qunit // 2,), bf), name=f"lp_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([0, nq[0] * s.qunit // 2], tile=Tile(c, 1), depths=[2, 2], obj_types=qo_ty,
                                names=[f"lp_o{c}_{i}" for i in range(2)]) for c in range(COLS)]
        g3 = [ObjectFifo(array((s.objects * s.used // 2,), bf), name=f"lp_g{c}", depth=2) for c in range(COLS)]
        g1 = [g3[c].prod().join([0, s.kp * s.used // 2], tile=Tile(c, 1), depths=[2, 2], obj_types=[kg_ty, vg_ty],
                                names=[f"lp_k{c}", f"lp_v{c}"]) for c in range(COLS)]

        core_q, core_k, core_v = _cores(T, s.pg)
        workers = []
        for c in range(COLS):
            for i, fn in enumerate((k_q, k_q1)):
                workers.append(Worker(core_q, [a1[c][i].cons(), b[c].cons(), o1[c][i].prod(), fn,
                                               Buffer(ws_ty, name=f"lp_ws{c}_{i}"), nq[i], k_prm, p_t],
                                      tile=Tile(c, 2 + i), stack_size=self.STACK,
                                      while_true=False))
            workers.append(Worker(core_k, [a1[c][2].cons(), b[c].cons(), g1[c][0].prod(), k_k,
                                           Buffer(ws_ty, name=f"lp_ws{c}_k"), k_prm, p_t],
                                  tile=Tile(c, 4), stack_size=self.STACK,
                                  while_true=False))
            workers.append(Worker(core_v, [a1[c][3].cons(), g1[c][1].prod(), k_v, p_t], tile=Tile(c, 5),
                                  stack_size=self.STACK, while_true=False))
        n_cs, n_kv, n_qs = self.n_cs, self.n_kv, self.n_qs
        uw, qw = s.qunit // 2, s.qh * s.qunit // 2  # (bf16: a Q unit, a column's units of a token group)
        hb, g2, o2, ow, k0b = self.kv_bytes // 2, s.group // 2, s.a_bytes // 2, s.used // 2, self.kv0 // 2

        n_nw = self.nw_bytes(hd) // 2

        def seq(G: RuntimeData, CS: RuntimeData, QS: RuntimeData, KV: RuntimeData,
                *rest: RuntimeData | list[ObjectFifoHandle]) -> None:
            *nw, ah, bh, oh, gh = rest
            assert isinstance(ah, list) and isinstance(bh, list) and isinstance(oh, list) and isinstance(gh, list)
            sync_parameters()
            tg = TaskGroup()
            for c in range(COLS):
                for t0 in range(0, n_tg, MAX_BD_ITER):  # (a chained fill repeats at most MAX_BD_ITER times: that many token groups)
                    q0, k0 = c * pitch + lay.off["q"] + 8 * t0 * N, c * pitch + lay.off["k"] + 8 * t0 * N
                    nt = min(MAX_BD_ITER, n_tg - t0)
                    chained_fill(ah[c], G, [
                        TensorAccessPattern((T * N,), q0, [nt, 1, 8, nq[0] * hd], [8 * N, 0, N, 1]),
                        TensorAccessPattern((T * N,), q0 + nq[0] * hd, [nt, 1, 8, nq[1] * hd], [8 * N, 0, N, 1]),
                        TensorAccessPattern((T * N,), k0, [nt, 2, 8, hd], [8 * N, lay.off["v"] - lay.off["k"], N, 1])],
                        tg)
                cs = TensorAccessPattern((n_cs,), 0, [1, 1, 1, T * 2 * hd], [0, 0, 0, 1])
                if nw:
                    chained_fill(bh[c], CS, [ChainPart(nw[0], TensorAccessPattern((n_nw,), 0, [1, 1, 1, n_nw], [0, 0, 0, 1])),
                                             ChainPart(CS, cs, offset_parameter=p_cs)], tg)
                else:
                    bh[c].fill(CS, cs, offset_parameter=p_cs, group=tg)
                at, step = (c * qw, COLS * qw) if self.plain else (c * n_tg * qw, qw)
                oh[c].drain(QS, TensorAccessPattern((n_qs,), at, [1, n_tg, s.qh, uw], [0, step, uw, 1]), group=tg, wait=True)
                # per group its objects' records (rows of 576 elements: a shim BD's inner dimension <= 1023 words)
                gh[c].drain(KV, TensorAccessPattern((n_kv,), c * hb + k0b, [n_grp, s.objects, ow // 576, 576],
                                                    [g2, o2, 576, 1]), offset_parameter=p_kv, group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((T * N,), bf), array((n_cs,), bf), array((n_qs,), bf),
                           array((n_kv,), bf), *([array((n_nw,), bf)] if self.norm else []),
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(a3)],
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(b)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(g3)]])
        return Program(rt, workers=workers).resolve_program()

    def _shared_design(self) -> Module:
        """Several columns per KV head (``Shape.per`` 2 or 4): column c = per h + j takes its heads' Q (cores (c, 2),
        (c, 3): one or two heads each); KV head h's K records from its columns' parts of K on core (per h, 4), its V
        records on (per h + 1, 5); each column's gates (sigmoids of its heads' logits, after its Q units in QS) on a
        core that K and V leave free ((per h, 5), the other columns' (c, 4)): a value per head (``Shape.gate``), or one
        per value of a head (``Shape.gp``), whose logits the memtile sends in the panels' order."""
        p, T, lay, s = self.pfx, self.T, self.layout, self.shape
        hd, N, pitch, qh, nq, per = s.hd, lay.N, lay.pitch, s.qh, self.nq, s.per
        bf = bfloat16
        gate = s.gate or s.gp > 0
        gn = qh * hd if s.gp else qh  # (gate logits a token and column)
        q_ty = [array((8 * n * hd,), bf) for n in nq]  # 8 rows of a Q core's heads
        row_ty = array((8 * hd,), bf)  # 8 rows of K or V (every column's part)
        gi_ty = array((8 * gn,), bf)  # 8 rows of the column's gate logits
        cs_ty = array((8 * 2 * hd,), bf)
        qo_ty = [array((n * s.qunit // 2,), bf) for n in nq]
        go_ty = array((s.gw // 2,), bf)
        kg_ty = array((s.kp * s.used // 2,), bf)
        vg_ty = array((s.used // 2,), bf)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        k_q = [Kernel(f"{p}_q{i}", [q_ty[i], cs_ty, ws_ty, qo_ty[i], np.int32, np.int32]) for i in range(2)]
        k_k = Kernel(f"{p}_k", [row_ty, cs_ty, ws_ty, kg_ty, np.int32])
        k_v = Kernel(f"{p}_v", [row_ty, vg_ty, np.int32])
        k_g = Kernel(f"{p}_{'gp' if s.gp else 'g'}", [gi_ty, go_ty]) if gate else None
        k_prm = Kernel(f"{p}_prm", [cs_ty, ws_ty]) if self.norm else None
        p_cs, p_kv = ScratchpadParameter(P_CS, np.int32), ScratchpadParameter(self.p_kv, np.int32)
        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None
        n_tg, n_grp = T // 8, T // s.pg

        def parts(j: int) -> list[tuple[object, int]]:  # (per column the memtile object's pieces: rows 2 .. 5)
            kv = [(row_ty, 8 * hd)] if j < 2 else []
            g = [(gi_ty, 8 * gn)] if gate else []
            return [(q_ty[0], 8 * nq[0] * hd), (q_ty[1], 8 * nq[1] * hd), *(kv + g if j == 0 else g + kv)]

        # (a gate per value: [d-block of the column's heads][row 8][8] of the logits' rows)
        gwalk = stream_walk(8 * gn, [(gn // 8, 8), (8, gn), (8, 1)]) if s.gp else None
        a1, o1, kvo = {}, {}, {}
        for c in range(COLS):
            j = c % per
            pc = parts(j)
            offs = [sum(n for _, n in pc[:i]) for i in range(len(pc))]
            a3 = ObjectFifo(array((sum(n for _, n in pc),), bf), name=f"lp_a{c}", depth=2)
            a1[c] = (a3, a3.cons().split(offs, tile=Tile(c, 1), depths=[2] * len(pc), obj_types=[t for t, _ in pc],
                                         names=[f"lp_a{c}_{i}" for i in range(len(pc))],
                                         to_stream=[gwalk if t is gi_ty else None for t, _ in pc]))
            o3 = ObjectFifo(array((s.tgu // 2,), bf), name=f"lp_o{c}", depth=2)
            jo = [0, nq[0] * s.qunit // 2] + ([qh * s.qunit // 2] if gate else [])
            o1[c] = (o3, o3.prod().join(jo, tile=Tile(c, 1), depths=[2] * len(jo),
                                        obj_types=qo_ty + ([go_ty] if gate else []),
                                        names=[f"lp_o{c}_{i}" for i in range(len(jo))]))
            if j < 2:
                kvo[c] = ObjectFifo(kg_ty if j == 0 else vg_ty, name=f"lp_g{c}", depth=2)
        b = [ObjectFifo(cs_ty, name=f"lp_b{c}", depth=2) for c in range(COLS)]

        core_q, core_k, core_v = _cores(T, s.pg)

        def core_g(a_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fn: Kernel, t_p: ScratchpadParameter | None) -> None:
            for _ in forever_():
                for _ in steps(n_tg, t_p, 8):
                    x = a_h.acquire(1)
                    out = o_h.acquire(1)
                    fn(x, out)
                    o_h.release(1)
                    a_h.release(1)

        workers = []
        for c in range(COLS):
            j, sp, jn = c % per, a1[c][1], o1[c][1]
            for i in range(2):
                workers.append(Worker(core_q, [sp[i].cons(), b[c].cons(), jn[i].prod(), k_q[i],
                                               Buffer(ws_ty, name=f"lp_ws{c}_{i}"), nq[i], k_prm, p_t],
                                      tile=Tile(c, 2 + i), stack_size=self.STACK,
                                      while_true=False))
            if j == 0:
                workers.append(Worker(core_k, [sp[2].cons(), b[c].cons(), kvo[c].prod(), k_k,
                                               Buffer(ws_ty, name=f"lp_ws{c}_k"), k_prm, p_t],
                                      tile=Tile(c, 4), stack_size=self.STACK,
                                      while_true=False))
            elif j == 1:
                workers.append(Worker(core_v, [sp[3 if gate else 2].cons(), kvo[c].prod(), k_v, p_t], tile=Tile(c, 5),
                                      stack_size=self.STACK, while_true=False))
            if gate:
                workers.append(Worker(core_g, [sp[3 if j == 0 else 2].cons(), jn[2].prod(), k_g, p_t],
                                      tile=Tile(c, 5 if j == 0 else 4), stack_size=2 * self.STACK,  # (the sigmoid's frame)
                                      while_true=False))
        n_cs, n_kv, n_qs, n_nw = self.n_cs, self.n_kv, self.n_qs, self.nw_bytes(hd) // 2
        tw, uw = s.tgu // 2, s.qunit // 2  # (bf16 of a column's token group in QS, of a Q unit)
        hb, g2, o2, ow, k0b = self.kv_bytes // 2, s.group // 2, s.a_bytes // 2, s.used // 2, self.kv0 // 2

        def seq(G: RuntimeData, CS: RuntimeData, QS: RuntimeData, KV: RuntimeData,
                *rest: RuntimeData | list[ObjectFifoHandle]) -> None:
            *nw, ah, bh, oh, gh = rest
            assert isinstance(ah, list) and isinstance(bh, list) and isinstance(oh, list) and isinstance(gh, list)
            sync_parameters()
            tg = TaskGroup()
            for c in range(COLS):
                h, j = divmod(c, per)
                for t0 in range(0, n_tg, MAX_BD_ITER):  # (a chained fill repeats at most MAX_BD_ITER times: that many token groups)
                    nt = min(MAX_BD_ITER, n_tg - t0)
                    q0 = c * pitch + lay.off["q"] + 8 * t0 * N
                    pieces = [TensorAccessPattern((T * N,), q0, [nt, 1, 8, nq[0] * hd], [8 * N, 0, N, 1]),
                              TensorAccessPattern((T * N,), q0 + nq[0] * hd, [nt, 1, 8, nq[1] * hd], [8 * N, 0, N, 1])]
                    kv = [TensorAccessPattern((T * N,), per * h * pitch + lay.off["k" if j == 0 else "v"] + 8 * t0 * N,
                                              [nt, 8, per, hd // per], [8 * N, N, pitch, 1])] if j < 2 else []
                    g = [TensorAccessPattern((T * N,), c * pitch + lay.off["g"] + 8 * t0 * N, [nt, 1, 8, gn],
                                             [8 * N, 0, N, 1])] if gate else []
                    chained_fill(ah[c], G, pieces + (kv + g if j == 0 else g + kv), tg)
                cs = TensorAccessPattern((n_cs,), 0, [1, 1, 1, T * 2 * hd], [0, 0, 0, 1])
                if nw:
                    chained_fill(bh[c], CS, [ChainPart(nw[0], TensorAccessPattern((n_nw,), 0, [1, 1, 1, n_nw], [0, 0, 0, 1])),
                                             ChainPart(CS, cs, offset_parameter=p_cs)], tg)
                else:
                    bh[c].fill(CS, cs, offset_parameter=p_cs, group=tg)
                if not self.plain:
                    oh[c].drain(QS, TensorAccessPattern((n_qs,), c * n_tg * tw, [1, 1, n_tg, tw], [0, 0, tw, 1]), group=tg,
                                wait=True)
                elif not gate:
                    oh[c].drain(QS, TensorAccessPattern((n_qs,), c * tw, [1, n_tg, qh, uw], [0, COLS * tw, uw, 1]), group=tg,
                                wait=True)
                else:  # (per token group the column's Q units, then its gates behind every column's)
                    gn2 = s.gw // 2 // qh  # (bf16 of a head's)
                    for t0 in range(0, n_tg, MAX_BD_ITER):
                        nt, at = min(MAX_BD_ITER, n_tg - t0), COLS * tw * t0
                        chained_fill(oh[c], QS, [
                            TensorAccessPattern((n_qs,), at + c * qh * uw, [nt, 1, qh, uw], [COLS * tw, 0, uw, 1]),
                            TensorAccessPattern((n_qs,), at + (COLS * uw + c * gn2) * qh, [nt, 1, qh, gn2],
                                                [COLS * tw, 0, gn2, 1])], tg, wait=True)
                if j >= 2:
                    continue
                if j == 0:  # (the KV head's K objects of each group; its V object: the second column's)
                    pat = TensorAccessPattern((n_kv,), h * hb + k0b, [n_grp, s.kp, ow // 576, 576], [g2, o2, 576, 1])
                else:
                    pat = TensorAccessPattern((n_kv,), h * hb + k0b + s.kp * o2, [1, n_grp, ow // 576, 576],
                                              [0, g2, 576, 1])
                gh[2 * h + j].drain(KV, pat, offset_parameter=p_kv, group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((T * N,), bf), array((n_cs,), bf), array((n_qs,), bf),
                           array((n_kv,), bf), *([array((n_nw,), bf)] if self.norm else []),
                           [a1[c][0].prod(tile=Tile(c, 0)) for c in range(COLS)],
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(b)],
                           [o1[c][0].cons(tile=Tile(c, 0)) for c in range(COLS)],
                           [f.cons(tile=Tile(c, 0)) for c, f in kvo.items()]])
        return Program(rt, workers=workers).resolve_program()
