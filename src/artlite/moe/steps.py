"""A step's MoE layers on the decode overlay (qwen35moe's, flint's, minicpm5_moe's): the transfers of an MoE layer's FFN
(``MoeTransfers.build``) and its metadata objects (``meta_writes``: per layer the route object's and expert objects'
templates, the combine's).

An MoE layer (``decode.design``'s "MoE") after its residual's drains into moe_in's x: moe_in (normed: the shared expert's gate
/ up, the router's logits, a gated shared expert's gate logit) | the route object (XCH: the logits of every column; the
helper core's routing: ``decode.route``; its control packets out to CP, streamed back into the shim's TileControl: the
expert slab's BDs pushed by the array) | sdown (the shared expert's down, times its gate where it has one, into the
residual) | the expert object (CP, after the routing's drain: the column's items; its sub-phases on the main core: gate /
up, down into acc) | the combine (PART: the columns' partials of the slice, into the residual, then out).

sdown's input is the shared expert's h (Fs = ``shared_ffn``: Fs / 8 values of each column) in the side chunk: at Fs = kc
its one chunk; at Fs = kc / 2 (the 35B-A3B's 512, row groups of 2) [h | h]: h's input objects twice (a packed step's h
of less than an object: h through one object's payload, the k past the chunk's unread).

Two chains of items (``decode.route``'s ``chains``: more than 32 experts in a step): the routing's objects are
``cp_bytes``, the expert object lies at their metadata (``decode.route``'s ``rbuf_meta``), in steps that may need it
(``step_chains``) the second control task goes after it (its ``TASK2_AT``: it waits for shim lock ``LOCK_CH``, the first
chain's last item read).

A design of 8 slots: the route object is two (slots 0 .. 3, 4 .. 7: ``M_RHALF``; a step of 4 slots at most fills the
first), and acc's objects come as slots 0 .. 3 (from the attention cores), then rounds of two slots (the helpers' x
panels).

A routing with a bias (``decode.route.render``'s ``bias``): the route object's payload starts with the experts' biases
(``bias_write``, once at load), and a column's logits are quads of experts, which its drain puts in id order.

No shared expert (gpt-oss's: ``shared_ffn`` 0): moe_in holds the router alone, nothing between the route object and the
expert object. An expert half in several parts (``decode.design``'s ``parts``): its slab regions "exp_gu", "exp_down",
"exp_gu1", "exp_down1", .., alike but for their weights, take the first ones' templates. A column's slice of no whole
number of 128 pairs (384: ``cparts``) comes in thirds, a combine's object each.
"""

from typing import Any, Protocol

import numpy as np

from .. import txn
from ..decode import phases as mp
from ..decode import route as MR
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
    M_RSTEP,
    M_RSTR,
    M_RTDN,
    M_RTGU,
    META,
    XB,
    XPAY,
)
from ..operators.design import COLS
from ..overlay import Sequence


def cp_bytes(chains: int) -> int:
    """A column's routing objects in CP (their items in ``chains``; the expert object starts at their metadata,
    ``decode.route.rbuf_meta``, and ends past them: its templates)."""
    return 128 * MR.rbuf_objects(chains)


CP_BYTES = cp_bytes(1)
# moe_in's blocks' B_* bits (``decode.design``'s "MoE"; ``phases.groups``' block_flags): the shared expert's gate / up, the
# router's planes (their fp32 sums out), a gated shared expert's gate row (its logit kept)
MOE_BLOCKS = {"sgu": B_GU, "router": B_PAIR | B_F32, "sgate": B_PAIR | B_KEEP}


class MoeOverlay(Protocol):
    """What the transfers take of a model's decode overlay (``decode.model.ModelOverlay``): its device, hidden size,
    config (``n_experts``, ``shared_ffn``), image, its design's slots, the buffers per MoE layer (``xch``: its route
    objects, by layer: the MoE layers; ``cp``: per column its routing's objects and expert object; ``part``: the
    combine's objects, ``part_col`` bytes per column), the phases' input regions (``inp``) and its fills
    (``phase_weights``: a region-major image's A fills of a phase, ``input_fills``, ``values_to``, ``weight_run``;
    ``sp``: a phase's slots per input k block); ``mailbox``: on an expert pool (``moe.pool``) its steps' waits for the
    host, one after each MoE layer's routing (``moe.mailbox.Mailbox``; None: every expert resident)."""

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
    mailbox: Any

    def phase_weights(self, seq: Sequence, phase: tuple[int, str], gi: int) -> None: ...

    def input_fills(self, seq: Sequence, rg: Any, S: int, phase: tuple[int, str] | None = None) -> None: ...

    def values_to(self, seq: Sequence, c: int, phase: tuple[int, str], *, e0: int, n: int, S: int,
                   whole: bool = False) -> None: ...

    def sp(self, S: int, phase: tuple[int, str] | None = None) -> int: ...

    def weight_run(self, seq: Sequence, phases: tuple[tuple[int, str], ...]) -> None: ...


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
        self.chains = MR.chains(ov.SLOTS, ov.cfg.n_experts_used)
        self.cpb = cp_bytes(self.chains)
        self.quads = MR.quads(ov.cfg.n_experts)
        # (the logits' first byte in a route object: after the biases where the experts come in quads)
        self.lg = 4 * (META + (ov.cfg.n_experts if self.quads else 0))

    @property
    def cparts(self) -> int:
        """The combine's objects per slot of a column's slice: its halves, or thirds (``decode.design``'s CPARTS)."""
        return 2 if self.ov.H // COLS % 256 == 0 else 3

    @property
    def part_col(self) -> int:
        """PART's bytes per column: the combine's metadata object, then per slot and part (``cparts``) of the column's slice the
        8 columns' partials of it ([slot][part][column][hidden / 8 / parts] fp32 on the slot's grid: one object's payload
        each, ``decode.design``'s "MoE")."""
        n = self.cparts
        assert self.ov.H * 4 == n * XPAY, "a part of a slot's slice of the 8 columns in one X object's payload"
        return XB + n * self.ov.SLOTS * XPAY

    def slabs(self, L: int) -> list[tuple[str, str]]:
        """The slab regions (gate / up, down) of an expert half's parts in layer L (module docstring)."""
        names = [("exp_gu", "exp_down")]
        while self.ov.image.has_region(L, f"exp_gu{len(names)}"):
            names.append((f"exp_gu{len(names)}", f"exp_down{len(names)}"))
        return names

    @property
    def route_bytes(self) -> int:
        """The bytes of a layer's route objects in XCH: one, a design of 8 slots' two (``M_RHALF``), or where the experts
        come in quads the room of what the columns drain (32 logits of each slot a column, zeros past the experts': the
        object's fill reads its XB bytes alone)."""
        slots = self.ov.SLOTS
        return max(XB, self.lg + 4 * 32 * COLS * slots) if self.quads else XB * (2 if slots == 8 else 1)

    def meta_writes(self, S: int, *, rot: MoeRot | None = None) -> list[tuple[int, np.ndarray]]:
        """Per layer its route object's and expert objects' templates, the combine's (``rot``: rotated experts')."""
        ov = self.ov
        out = []
        cpb = self.cpb
        items = MR.step_items(ov.cfg.n_experts, ov.cfg.n_experts_used, S)
        assert items <= MR.max_items(self.chains), f"{S} slots: up to {items} runs of experts a column"
        for L in ov.xch:  # (the MoE layers)
            gu, dn = ov.image.region(L, "exp_gu"), ov.image.region(L, "exp_down")
            hr = int(ov.image.has_region(L, "exp_rot"))  # (a half's rotation object after its gate / up tiles)
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS] = F_MAIN | F_ROUTE, S
            a = ov.dev.address("W", gu.offset)
            m[M_RBASE:M_RBASE + 2] = np.array([a & 0xFFFFFFFF, a >> 32], np.uint32).view(np.int32)
            np_ = len(self.slabs(L))  # (a half's tiles: of all its parts)
            m[M_RSTR], m[M_RTGU], m[M_RTDN] = gu.col_stride, np_ * gu.n_rt * gu.n_kc + hr, np_ * dn.n_rt * dn.n_kc
            m[M_RSTEP] = 0 if ov.image.pool else 2 * gu.col_stride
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
            if rot is not None:
                out += [(rot.comb[L] + c * XB, rot.comb_meta(L, S).view(np.uint8)) for c in range(COLS)]
        if rot is None:
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS], m[M_NX] = F_MAIN | F_COMB, S, self.cparts * S
            out += [(ov.part + c * ov.part_col, m.view(np.uint8)) for c in range(COLS)]
        return out

    def bias_write(self, L: int, bias: np.ndarray, *, centred: bool = True) -> tuple[int, np.ndarray]:
        """MoE layer L's route object's biases (``centred``: ``decode.route.centred_bias``, a selection's; else as they are:
        the logits', which their softmax takes too): (their ACT offset, bytes)."""
        b = MR.centred_bias(bias) if centred else np.asarray(bias, np.float32).reshape(-1)
        assert b.size == self.ov.cfg.n_experts, b.shape
        return self.ov.xch[L] + 4 * META, b.view(np.uint8)

    def route_objects(self, S: int) -> int:
        """A step's route objects per MoE layer: a design of 8 slots' one per 4 slots (``M_RHALF``), else one."""
        return 2 if self.ov.SLOTS == 8 and S > 4 else 1

    def route(self, seq: Sequence) -> None:
        """A step's start: the control packets' route, the routing's shim locks and, on an expert pool, its mailbox."""
        locks = (MR.LOCK_CP, MR.LOCK_DONE) + ((MR.LOCK_CH,) if self.chains == 2 else ())
        for c in range(COLS):
            MR.control_route(seq.txn, c)
            for lk in locks:
                seq.txn.write32(txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * lk), 0)
        if self.ov.mailbox is not None:
            self.ov.mailbox.start(seq)

    def build(self, seq: Sequence, L: int, S: int, to: tuple[int, str] | None, run: tuple[tuple[int, str], ...] | None,
              *, rot: "MoeRot | None" = None, st: Any = None) -> None:
        """An MoE layer after its residual's drains into moe_in's x: moe_in, the route object (the control packets' round
        trip: the drain releases LOCK_CP, the control task acquires it; the array's A task), sdown, the expert object (after
        the routing's drain), then ``run``'s weights (after the array's last packet: LOCK_DONE), the partials into PART, the
        combine; its residual -> ``to`` (None: it stays in res, a hyper-connections combine's, ``decode.hc``). On an expert
        pool the packets come after the expert object, once the host said go (``mailbox``), and the object's fill acquires
        LOCK_CP: the transaction itself waits for nothing between the routing and them. ``rot``: rotated inputs
        (``MoeRot``; st the step's plan): moe_in's input its copy, the combine's rotation objects after the experts' A
        objects, its metadata the layer's, its outputs the next layer's copies."""
        ov = self.ov
        dev, h8, hs = ov.dev, ov.H // COLS, ov.cfg.shared_ffn // COLS  # (hs: the shared expert's h of a column; 0: none)
        assert not hs or ov.image.kc in (ov.cfg.shared_ffn, 2 * ov.cfg.shared_ffn), ov.cfg.shared_ffn
        cpb, s8, nr = self.cpb, ov.SLOTS == 8, self.route_objects(S)
        tasks = MR.step_chains(ov.cfg.n_experts, ov.cfg.n_experts_used, S)
        lg, quads = self.lg, self.quads  # (a column's logits in a route object: 32 of each slot, or quads)
        ov.phase_weights(seq, (L, "moe_in"), 0)
        seq.sync()
        if rot is not None:
            rot.moe_in_fill(seq, st, L)
        else:
            ov.input_fills(seq, ov.inp[(L, "moe_in")][0], S)
        for c in range(COLS):  # (per slot: the shared expert's h, then the router's 32 logits (fp32); a route object per 4
            # slots)
            if hs:
                ov.values_to(seq, c, (L, "sdown"), e0=hs * c, n=hs, S=S)
            for h in range(nr):
                n = min(S - 4 * h, 4) if s8 else S
                seq.drain("C", c, dev.address("ACT", ov.xch[L] + h * XB + lg + (16 if quads else 128) * c), n * 128,
                          (4, 8, 32 * n, 32) if quads else (32, n, 256, 32))
        seq.sync()
        mail = ov.mailbox
        if mail is not None:
            seq.restart("X", "C")
        for c in range(COLS):
            cp = ov.cp[L] + c * (cpb + XB)
            for h in range(nr):
                seq.fill("X", c, dev.address("ACT", ov.xch[L] + h * XB), XB)
            seq.drain("C", c, dev.address("ACT", cp), cpb, release=(MR.LOCK_CP, 1))
            if mail is None:
                seq.fill("X", c, dev.address("ACT", cp), 4 * MR.PACKET_WORDS, packet=False, acquire=(MR.LOCK_CP, 1))
                seq.device_task(c)
        if mail is not None:
            mail.arm(seq, L)
        if hs:
            ov.phase_weights(seq, (L, "sdown"), 0)
        if not hs:
            pass
        elif 2 * ov.cfg.shared_ffn == ov.image.kc:  # (its x [h | h]: h's input objects twice)
            rg, nh = ov.inp[(L, "sdown")][0], 2 * ov.sp(S, (L, "sdown")) * ov.cfg.shared_ffn  # (h's bytes)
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
            ov.input_fills(seq, ov.inp[(L, "sdown")][0], S, (L, "sdown"))
        if mail is None:
            seq.sync()
        for c in range(COLS):  # (the expert object, then the second control task where the step has two, after the
            # first chain; on a pool all the packets)
            cp = ov.cp[L] + c * (cpb + XB)
            seq.fill("X", c, dev.address("ACT", cp + 4 * MR.rbuf_meta(self.chains)), XB,
                     acquire=None if mail is None else (MR.LOCK_CP, 1))
            if mail is not None:
                mail.hold(seq, c, dev.address("ACT", cp), tasks)
            elif tasks == 2:
                seq.fill("X", c, dev.address("ACT", cp + 4 * MR.TASK2_AT), 4 * MR.PACKET_WORDS, packet=False,
                         acquire=(MR.LOCK_CH, 1))
                seq.device_task(c)
        for c in range(COLS):  # (the array's packets are through: later host pushes on A keep their order)
            lock = txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * MR.LOCK_DONE)
            seq.txn.maskpoll32(lock, 1, 0x3F)
            seq.txn.write32(lock, 0)
        if mail is not None:  # (two chains: the second control task may still wait for the first one's reads; no X fill
            # comes before the sync on acc's drains, whose data those reads bring)
            seq.restart("X", "C", done=True)
        if rot is not None:
            rot.comb_rotations(seq, L)
        if run:
            ov.weight_run(seq, run)
            # (its tasks queued behind the experts' without a wait: a wait for one of them would hold the transaction
            # until a later phase consumed it, before the drains and the combine's fills that phase waits for)
            if any(seq.array_tasks(c) < tasks for c in range(COLS)):
                raise txn.HardwareLimitError(f"layer {L}: the weight run after the experts outgrows the A queue")
        pc, np_ = ov.part_col, self.cparts
        # (acc's objects, per 128 rows k, slot, 4 of 32 rows -> PART[k / 2][slot][k % 2][c] ..; 8 slots: slots 0 .. 3,
        # then 4, 5 and 6, 7, those of the step)
        runs = [(0, min(S, 4))] + [(s0, min(S - s0, 2)) for s0 in range(4, S, 2)] if s8 else [(0, S)] if np_ == 2 else []
        for c in range(COLS):
            if np_ == 3:  # (acc's objects per destination column, slot, third, 4 of 32 rows)
                n = 4 * h8 // 3
                seq.drain("C", c, dev.address("ACT", ov.part + XB + n * c), S * 3 * n,
                          (n // 4, 3, XPAY // 4, 3 * XPAY // 4), COLS, (pc // 4, COLS))
            for s0, n in runs:
                seq.drain("C", c, dev.address("ACT", ov.part + XB + 2 * XPAY * s0 + 2 * h8 * c), 4 * n * h8,
                          (h8 // 2, n, XPAY // 2, XPAY // 4), COLS, (pc // 4, COLS))
        seq.sync()
        for c in range(COLS):  # (the partials are in DDR: the experts' tasks are complete)
            seq.device_done(c)
            if rot is not None:  # (the layer's metadata object, then the partials: objects XPAY apart, ``DIMS_OBJ``)
                seq.fill("X", c, dev.address("ACT", rot.comb[L] + c * XB), XB, DIMS_OBJ)
                seq.fill("X", c, dev.address("ACT", ov.part + c * pc + XPAY), np_ * S * XB, DIMS_OBJ)
            else:
                seq.fill("X", c, dev.address("ACT", ov.part + c * pc), (1 + np_ * S) * XB, DIMS_OBJ)
        for c in range(COLS):
            if rot is not None:
                rot.comb_out(seq, c, L, S)
            elif to is not None:  # (8 slots: the residual as x lies, ``values_to``'s whole)
                ov.values_to(seq, c, to, e0=h8 * c, n=h8, S=S, whole=s8)
