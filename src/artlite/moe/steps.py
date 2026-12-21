"""A step's MoE layers on the decode overlay (qwen35moe's, flint's): the transfers of an MoE layer's FFN
(``MoeTransfers.build``) and its metadata objects (``meta_writes``: per layer the route object's and expert objects'
templates, the combine's).

An MoE layer (``decode.design``'s "MoE") after its residual's drains into moe_in's x: moe_in (normed: the shared expert's gate
/ up, the router's logits, a gated shared expert's gate logit) | the route object (XCH: the logits of every column; the
helper core's routing: ``moe.route``; its control packets out to CP, streamed back into the shim's TileControl: the expert
slab's BDs pushed by the array) | sdown (the shared expert's down, times its gate where it has one, into the residual) |
the expert object (CP, after the routing's drain: the column's items; its sub-phases on the main core: gate / up, down into
acc) | the combine (PART: the columns' partials of the slice, into the residual, then out).

sdown's input is the shared expert's h (Fs = ``shared_ffn``: Fs / 8 values of each column) in the side chunk: at Fs = kc
its one chunk; at Fs = kc / 2 (the 35B-A3B's 512, row groups of 2) [h | h]: h's input objects twice (a packed step's h
of less than an object: h through one object's payload, the k past the chunk's unread).

A design of 8 slots (``moe.route``'s): the route object is two (slots 0 .. 3, 4 .. 7: ``M_RHALF``; a step of 4 slots at
most fills the first), the routing's objects ``cp_bytes``, the expert object at their metadata (``route.rbuf_meta``), the
second control task after it (``route.TASK2_AT``: it waits for shim lock ``LOCK_CH``, the first chain's last item read),
and acc's objects come as slots 0 .. 3 (from the attention cores), then rounds of two slots (the helpers' x panels).
"""

from typing import Any, Protocol

import numpy as np

from .. import txn
from ..decode import phases as mp
from ..decode.protocol import (
    B_F32,
    B_GU,
    B_KEEP,
    B_PAIR,
    DIMS_OBJ,
    F_COMB,
    F_GU,
    F_MAIN,
    F_ROUTE,
    M_FLAGS,
    M_NRA,
    M_NS,
    M_NT,
    M_NX,
    M_RBASE,
    M_RHALF,
    M_RSTR,
    M_RTDN,
    M_RTGU,
    META,
    XB,
    XPAY,
)
from ..operators.design import COLS
from ..overlay import Sequence
from . import route as MR


def cp_bytes(slots: int) -> int:
    """A column's routing objects in CP (a design of ``slots``; the expert object starts at their metadata,
    ``route.rbuf_meta``, and ends past them: its templates)."""
    return 128 * MR.rbuf_objects(slots)


CP_BYTES = cp_bytes(4)  # (a design of 4 slots)
# moe_in's blocks' B_* bits (``decode.design``'s "MoE"; ``phases.groups``' block_flags): the shared expert's gate / up, the
# router's planes (their fp32 sums out), a gated shared expert's gate row (its logit kept)
MOE_BLOCKS = {"sgu": B_GU, "router": B_PAIR | B_F32, "sgate": B_PAIR | B_KEEP}


class MoeOverlay(Protocol):
    """What the transfers take of a model's decode overlay (``decode.model.ModelOverlay``): its device, hidden size,
    config (``n_experts``, ``shared_ffn``), image, its design's slots, the buffers per MoE layer (``xch``: its route
    objects, by layer: the MoE layers; ``cp``: per column its routing's objects and expert object; ``part``: the
    combine's objects, ``part_col`` bytes per column), the phases' input regions (``inp``) and its fills (``_weights``: a
    region-major image's A fills of a phase, ``_inputs``, ``_values_to``, ``_weight_run``; ``_sp``: a phase's slots per
    input k block); ``expert_pool``: its expert pool (``moe.pool``; None: every expert resident), whose steps are cut
    after each MoE layer's routing."""

    dev: Any
    H: int
    SLOTS: int
    cfg: Any
    image: Any
    xch: dict[int, int]
    cp: dict[int, int]
    part: int
    part_col: int
    inp: dict
    expert_pool: Any
    les: dict[int, int] | None  # (LES: per MoE layer its column 0's LES region in ACT; XB bytes a column; None: off)

    def _weights(self, seq: Sequence, phase: tuple[int, str], gi: int) -> None: ...

    def _inputs(self, seq: Sequence, rg: Any, S: int, phase: tuple[int, str] | None = None) -> None: ...

    def _values_to(self, seq: Sequence, c: int, phase: tuple[int, str], *, e0: int, n: int, S: int,
                   whole: bool = False) -> None: ...

    def _sp(self, S: int, phase: tuple[int, str] | None = None) -> int: ...

    def _weight_run(self, seq: Sequence, phases: list[tuple[int, str]]) -> None: ...


class MoeRot(Protocol):
    """A rotated overlay's part of an MoE layer (``decode.rotated``; qwen35's ``paro_steps``): moe_in's input fills (its
    rotated copy), the combine's metadata objects (``comb``: per layer, ACT offsets of the columns' XB each; ``comb_meta``
    their words), its rotation objects' A fills and its outputs (the next layer's copies)."""

    comb: dict[int, int]

    def moe_in_fill(self, seq: Sequence, st: Any, L: int) -> None: ...

    def comb_rotations(self, seq: Sequence, L: int) -> None: ...

    def comb_meta(self, L: int, S: int) -> np.ndarray: ...

    def comb_out(self, seq: Sequence, c: int, L: int, S: int) -> None: ...


class MoeTransfers:
    """The MoE layers' transfers and metadata of the decode overlay ``ov``."""

    def __init__(self, ov: MoeOverlay):
        self.ov = ov

    def meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """Per layer its route object's and expert objects' templates, the combine's."""
        ov = self.ov
        out = []
        rot = getattr(ov, "comb", None)  # (rotated experts: per layer its combine's metadata, ``MoeRot``)
        cpb = cp_bytes(ov.SLOTS)
        for L in ov.xch:  # (the MoE layers)
            gu, dn = ov.image.region(L, "exp_gu"), ov.image.region(L, "exp_down")
            hr = int((L, "exp_rot") in ov.image._index)  # (a half's rotation object after its gate / up tiles)
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS] = F_MAIN | F_ROUTE, S
            a = ov.dev.address("W", gu.offset)
            m[M_RBASE:M_RBASE + 2] = np.array([a & 0xFFFFFFFF, a >> 32], np.uint32).view(np.int32)
            m[M_RSTR], m[M_RTGU], m[M_RTDN] = gu.col_stride, gu.n_rt * gu.n_kc + hr, dn.n_rt * dn.n_kc
            assert gu.col_stride % 4 == 0 and 2 * ov.cfg.n_experts * gu.col_stride < 1 << 32
            for h in range(2 if ov.SLOTS == 8 else 1):  # (8 slots: a route object per 4 slots, M_RHALF; the second's
                # written at every S, as every other phase's: unread in steps of 4 slots at most)
                m[M_RHALF] = h
                out.append((ov.xch[L] + h * XB, m.copy().view(np.uint8)))
            mg = mp.groups(gu, F_GU, S, slots=ov.SLOTS)[0].meta
            mg[M_NRA] = hr  # (counted in M_NT: ``decode.design``'s hrot)
            mg[M_NT] += hr
            tpl = np.concatenate([mg, mp.groups(dn, 0, S, slots=ov.SLOTS)[0].meta]).view(np.uint8)
            for c in range(COLS):  # (the expert object's payload: the gate / up and down templates)
                out.append((ov.cp[L] + c * (cpb + XB) + cpb, tpl))
            if getattr(ov, "les", None) is not None:  # (LES: the missing pass's object its own region)
                for c in range(COLS):
                    out.append((ov.les[L] + c * XB + 4 * MR.tpl_at(ov.SLOTS), tpl))
            if rot is not None:
                out += [(rot[L] + c * XB, ov.comb_meta(L, S).view(np.uint8)) for c in range(COLS)]
        if rot is None:
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS], m[M_NX] = F_MAIN | F_COMB, S, 2 * S
            out += [(ov.part + c * ov.part_col, m.view(np.uint8)) for c in range(COLS)]
        return out

    def route_objects(self, S: int) -> int:
        """A step's route objects per MoE layer: a design of 8 slots' one per 4 slots (``M_RHALF``), else one."""
        return 2 if self.ov.SLOTS == 8 and S > 4 else 1

    def route(self, seq: Sequence) -> None:
        """A step's start: the control packets' route and the routing's shim locks."""
        locks = (MR.LOCK_CP, MR.LOCK_DONE) + ((MR.LOCK_CH,) if self.ov.SLOTS == 8 else ())
        for c in range(COLS):
            MR.control_route(seq.txn, c)
            for lk in locks:
                seq.txn.write32(txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * lk), 0)

    def build(self, seq: Sequence, L: int, S: int, to: tuple[int, str] | None, run: list[tuple[int, str]] | None, *,
              rot: "MoeRot | None" = None, st: Any = None) -> None:
        """An MoE layer after its residual's drains into moe_in's x: moe_in, the route object (the control packets' round
        trip: the drain releases LOCK_CP, the control task acquires it; the array's A task), sdown, the expert object (after
        the routing's drain), then ``run``'s weights (after the array's last packet: LOCK_DONE), the partials into PART, the
        combine; its residual -> ``to`` (None: it stays in res, a hyper-connections combine's, ``decode.hc``). ``rot``: rotated inputs (``MoeRot``; st the step's plan): moe_in's input its
        copy, the combine's rotation objects after the experts' A objects, its metadata the layer's, its outputs the next
        layer's copies."""
        ov = self.ov
        dev, h8, hs = ov.dev, ov.H // COLS, ov.cfg.shared_ffn // COLS  # (hs: the shared expert's h of a column)
        assert ov.image.kc in (ov.cfg.shared_ffn, 2 * ov.cfg.shared_ffn), ov.cfg.shared_ffn
        cpb, s8, nr = cp_bytes(ov.SLOTS), ov.SLOTS == 8, self.route_objects(S)
        ov._weights(seq, (L, "moe_in"), 0)
        seq.sync()
        if rot is not None:
            rot.moe_in_fill(seq, st, L)
        else:
            ov._inputs(seq, ov.inp[(L, "moe_in")][0], S)
        for c in range(COLS):  # (per slot: the shared expert's h, then the router's 32 logits (fp32); a route object per 4
            # slots)
            ov._values_to(seq, c, (L, "sdown"), e0=hs * c, n=hs, S=S)
            for h in range(nr):
                n = min(S - 4 * h, 4) if s8 else S
                seq.drain("C", c, dev.address("ACT", ov.xch[L] + h * XB + 4 * META + 128 * c), n * 128, (32, n, 256, 32))
        seq.sync()
        cut = ov.expert_pool is not None  # (an expert pool: the step cut after the routing, ``moe.pool``)
        for c in range(COLS):
            cp = ov.cp[L] + c * (cpb + XB)
            for h in range(nr):
                seq.fill("X", c, dev.address("ACT", ov.xch[L] + h * XB), XB)
            seq.drain("C", c, dev.address("ACT", cp), cpb, release=(MR.LOCK_CP, 1))
            if not cut:
                seq.fill("X", c, dev.address("ACT", cp), 4 * MR.PACKET_WORDS, packet=False, acquire=(MR.LOCK_CP, 1))
                seq.device_task("A", c)
        if cut:  # (the cut once the routing's objects are in DDR, nothing in flight: a part that ended with sdown's
            # weights on their way to the cores, its inputs too or not, changed some of the step's values by an ulp in
            # every power mode, turbo too, where its order in one dispatch is exact; in the clock-gated modes words on
            # their way from a shim are lost or repeated besides (the aie2p-coding skill). The host reads the packets,
            # rewrites their addresses and queues the next part: sdown's weights (not in the run before: ``ModelOverlay``
            # runs), then the packets into the shims' TileControl again, whose A tasks follow them)
            seq.sync()
            seq.cut()
            for c in range(COLS):
                MR.control_route(seq.txn, c)
                seq.txn.write32(txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * MR.LOCK_CP), 1)
                seq.txn.write32(txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * MR.LOCK_DONE), 0)
            ov._weight_run(seq, [(L, "sdown")])
            for c in range(COLS):
                cp = ov.cp[L] + c * (cpb + XB)
                seq.fill("X", c, dev.address("ACT", cp), 4 * MR.PACKET_WORDS, packet=False, acquire=(MR.LOCK_CP, 1))
                seq.device_task("A", c)
        les = cut and getattr(ov, "les", None) is not None  # (LES: the routing cut split the layer's experts into the
        # resident and the missing pass; two parts: the resident pass (sdown, the resident object, its marker object
        # drained: the sync waits for the resident experts), then the missing pass (the host packs the misses meanwhile),
        # the partials and the combine)
        ov._weights(seq, (L, "sdown"), 0)
        rg = ov.inp[(L, "sdown")][0]
        if 2 * ov.cfg.shared_ffn == ov.image.kc:  # (its x [h | h]: h's input objects twice)
            nh = 2 * ov._sp(S, (L, "sdown")) * ov.cfg.shared_ffn  # (h's bytes)
            for c in range(COLS):
                if nh % XPAY == 0:  # (the metadata object and h's objects, then h's objects again)
                    seq.fill("X", c, dev.address("ACT", rg.off), XB + nh // XPAY * XB, DIMS_OBJ)
                    seq.fill("X", c, dev.address("ACT", rg.off + XPAY), nh // XPAY * XB, DIMS_OBJ if nh > XPAY else None)
                    continue
                # (a packed step's h of less than an object: one object, its header any words, h through its payload)
                assert XPAY % (2 * nh) == 0, nh
                seq.fill("X", c, dev.address("ACT", rg.off), 2 * XB - XPAY)
                seq.fill("X", c, dev.address("ACT", rg.off + XB), nh, repeat=XPAY // nh)
        else:
            ov._inputs(seq, rg, S, (L, "sdown"))
        seq.sync()
        for c in range(COLS):  # (the expert object; 8 slots: then the second control task, after the first chain)
            cp = ov.cp[L] + c * (cpb + XB)
            seq.fill("X", c, dev.address("ACT", cp + 4 * MR.rbuf_meta(ov.SLOTS)), XB)
            if s8 and not les:
                seq.fill("X", c, dev.address("ACT", cp + 4 * MR.TASK2_AT), 4 * MR.PACKET_WORDS, packet=False,
                         acquire=(MR.LOCK_CH, 1))
                seq.device_task("A", c)
            if les and s8:  # (LES: the resident pass's packets: its chain 0's task the cut block's; chain 1's here)
                seq.fill("X", c, dev.address("ACT", cp + 4 * MR.TASK2_AT), 4 * MR.PACKET_WORDS, packet=False,
                         acquire=(MR.LOCK_CH, 1))
                seq.device_task("A", c)
        if les:  # (the resident pass's marker: one C object a column, drained into the layer's LES region's marker: the
            # sync waits for it, the resident experts are through; then the pack cut)
            for c in range(COLS):
                seq.drain("C", c, dev.address("ACT", ov.les[L] + c * XB + MR.les_mark(ov.SLOTS)), 128)
            seq.sync()
            for c in range(COLS):
                seq.device_done("A", c)
            seq.cut()  # (the pack cut: ``Cuts.pack_les``, the misses' packs)
            for c in range(COLS):
                MR.control_route(seq.txn, c)
                seq.txn.write32(txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * MR.LOCK_CP), 1)
                seq.txn.write32(txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * MR.LOCK_DONE), 0)
                seq.txn.write32(txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * MR.LOCK_CH), 0)
            for c in range(COLS):  # (the missing pass: its packets (the LES region's, the host's at the routing cut; the
                # fill acquires LOCK_CP: the cut's lock) and metadata object, the array's tasks on A; 8 slots: its second
                # chain's task acquires LOCK_CH)
                lesc = ov.les[L] + c * XB
                seq.fill("X", c, dev.address("ACT", lesc + 4 * MR.les_pk_word(ov.SLOTS)), 4 * MR.PACKET_WORDS,
                         packet=False, acquire=(MR.LOCK_CP, 1))
                seq.device_task("A", c)
                seq.fill("X", c, dev.address("ACT", lesc), XB)
                if s8:
                    seq.fill("X", c, dev.address("ACT", lesc + 4 * (MR.les_pk_word(ov.SLOTS) + MR.TASK2_AT)),
                             4 * MR.PACKET_WORDS, packet=False, acquire=(MR.LOCK_CH, 1))
                    seq.device_task("A", c)
        for c in range(COLS):  # (the array's packets are through: later host pushes on A keep their order)
            lock = txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * MR.LOCK_DONE)
            seq.txn.maskpoll32(lock, 1, 0x3F)
            seq.txn.write32(lock, 0)
        if rot is not None:
            rot.comb_rotations(seq, L)
        if run:
            ov._weight_run(seq, run)
            # (its tasks queued behind the experts' without a wait: a wait for one of them would hold the transaction
            # until a later phase consumed it, before the drains and the combine's fills that phase waits for)
            if any(seq.array_tasks("A", c) < 1 + s8 for c in range(COLS)):
                raise txn.HardwareLimitError(f"layer {L}: the weight run after the experts outgrows the A queue")
        pc = ov.part_col
        # (acc's objects, per 128 rows k, slot, 4 of 32 rows -> PART[k / 2][slot][k % 2][c] ..; 8 slots: slots 0 .. 3,
        # then 4, 5 and 6, 7, those of the step)
        runs = [(0, min(S, 4))] + [(s0, min(S - s0, 2)) for s0 in range(4, S, 2)] if s8 else [(0, S)]
        for c in range(COLS):
            for s0, n in runs:
                seq.drain("C", c, dev.address("ACT", ov.part + XB + 2 * XPAY * s0 + 2 * h8 * c), 4 * n * h8,
                          (h8 // 2, n, XPAY // 2, XPAY // 4), COLS, (pc // 4, COLS))
        seq.sync()
        for c in range(COLS):  # (the partials are in DDR: the experts' tasks are complete)
            seq.device_done("A", c)
            if rot is not None:  # (the layer's metadata object, then the partials: objects XPAY apart, ``DIMS_OBJ``)
                seq.fill("X", c, dev.address("ACT", ov.comb[L] + c * XB), XB, DIMS_OBJ)
                seq.fill("X", c, dev.address("ACT", ov.part + c * pc + XPAY), 2 * S * XB, DIMS_OBJ)
            else:
                seq.fill("X", c, dev.address("ACT", ov.part + c * pc), (1 + 2 * S) * XB, DIMS_OBJ)
        for c in range(COLS):
            if rot is not None:
                rot.comb_out(seq, c, L, S)
            elif to is not None:  # (8 slots: the residual as x lies, ``_values_to``'s whole)
                ov._values_to(seq, c, to, e0=h8 * c, n=h8, S=S, whole=s8)
