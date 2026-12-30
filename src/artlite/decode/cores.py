"""The decode overlay's core programs (``DecodeOverlayOperator``'s ``OverlayCores``): the main core's (c, 4) and the
helper's (c, 3) loops, which call the kernels of ``design.cc.jinja`` (``design.main``, ``design.collect``,
``design.emit``; the helper's ``design.helper``) as often as the state words (``protocol.STATE``) say. Every count is
set by the helper's ``hbegin`` (``design.hbegin.cc.jinja``) from a phase's metadata object, or by ``begin``
(``design.main.cc.jinja``) from another core's object; ``begin`` clears the counts below S_FLAGS, a feature's own counts
too. Per X object, in order (the X and A objects each loop takes; ``tests/decode/protocol_model.py`` walks the same order
on a step's transaction):

  begin                     the X object (a phase's metadata: the helper's K_BEGIN command fills the state)
  psums     S_NPS           (post) X: a header's partial sums object
  hxr       S_NHI           (hc) X: the partial sums, x gamma and inject objects (the helper's), their C objects
  ccoef     S_NCF           (states, not hc) X: an F_COEF phase's partial sums object
  psq       S_NPQ           (rot) X: an F_PSQ phase's partial sums object
  nbegin    S_NNO x         (norm_objs) A: a norm-weight object, then
   strip_n    S_NXN           X: the input objects under it (``nbegin`` sets S_NXN), 1 + S_NXS1 strips each (packed)
  strip     S_NXP           X: the input objects without norm weights (1 + S_NXS1 strips each)
  (moe) S_NSUB passes: S_NSUBC ``sub``, S_NLS ``lstrip``, then inputs, emits and tiles (an expert object's sub-phases:
        ``hexpert`` sets them; its A objects the array's own tasks)
  inputs    S_NIN           the sum panels and 1 / rms (``input`` / ``inv``: the helper's)
  tiles     S_NT            A: per weight tile ``cmd`` / ``tile`` / ``collect``, then ``emits`` (S_NE C objects, S_NM M
                            objects); 16 slots: ``tiles16`` (S_NT1, S_NTM1: one tile ahead); 8 slots MoE S_NHA8, hc
                            S_NHM, qtails S_NQGU: the helper's rounds after a tile
  hcombc    S_NHA x S_NHC   (hc) A: a combine's stream object, X: its objects under it
  cink      S_NINK x        (ink) A: the taps, X: S_NPART history objects (``cinkh``); then S_NIQB A (``cips``)
  rote      S_NRA x S_NGA   (rot) A: an F_ROTE phase's rotation objects
  rotx      S_NRX x S_NRP   (rot) X: an F_ROTX phase's slice objects, A: their rotation objects (S_NWP ``wpupd``)
  skip      S_NSKIP         X: another core's objects (``xgate``: a q object's gates)
            S_NASKIP        A: another core's objects
            S_NEGRP, S_NETL (ink) X and S_NEGA A per group, then the tail's A objects (EGRP)
  relay     S_NR            R -> C: a model core's outputs

The helper's loop: per command ``htask`` and its answer (``hpost`` / ``hmix``: hc's mixes after it; the model core's
work, K_HELP).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..iron import Buffer, Kernel, ObjectFifoHandle, Worker
from ..iron.controlflow import forever_, range_
from ..iron.device import Tile
from ..iron.recorder import Val
from .protocol import (
    S_NASKIP,
    S_NCF,
    S_NE,
    S_NEGA,
    S_NEGRP,
    S_NETL,
    S_NGA,
    S_NHA,
    S_NHA8,
    S_NHC,
    S_NHI,
    S_NHM,
    S_NIN,
    S_NINK,
    S_NIQB,
    S_NLS,
    S_NM,
    S_NNO,
    S_NPART,
    S_NPQ,
    S_NPS,
    S_NQGU,
    S_NR,
    S_NRA,
    S_NRP,
    S_NRX,
    S_NSKIP,
    S_NSUB,
    S_NSUBC,
    S_NT,
    S_NT1,
    S_NTM1,
    S_NWP,
    S_NXN,
    S_NXP,
    S_NXS1,
)

if TYPE_CHECKING:
    from .design import DecodeOverlayOperator


def named_worker(fn: Callable[..., None], args: dict[str, object], *, tile: Tile, stack_size: int,
                 while_true: bool) -> Worker:
    """A Worker whose function takes its arguments by name: ``args`` in order (the order places the buffers)."""
    names = tuple(args)
    return Worker(lambda *a: fn(**dict(zip(names, a, strict=True))), list(args.values()), tile=tile,
                  stack_size=stack_size, while_true=while_true)


class OverlayCores:
    """The main and helper cores' programs of ``DecodeOverlayOperator`` (a mixin: the design's features as its
    attributes)."""

    def _main_core(self: DecodeOverlayOperator, *, a_f: ObjectFifoHandle, x_f: ObjectFifoHandle, c_f: ObjectFifoHandle,
                   cmd_f: ObjectFifoHandle, res_f: ObjectFifoHandle, m_f: ObjectFifoHandle | None = None,
                   r_f: ObjectFifoHandle | None = None, sub: Kernel | None = None, lstrip: Kernel | None = None,
                   qgu: Kernel | None = None, acc: Buffer | None = None, hres: Buffer | None = None,
                   hacc8c: Kernel | None = None, acc4: Kernel | None = None, win_out: Buffer | None = None,
                   win_in: Buffer | None = None, hacc: Buffer | None = None, xgate: Kernel | None = None,
                   psq: Kernel | None = None, rote: Kernel | None = None, rotx: Kernel | None = None,
                   wpupd: Kernel | None = None, ccoef: Kernel | None = None, cinkh: Kernel | None = None,
                   cink: Kernel | None = None, cips: Kernel | None = None, hxr: Kernel | None = None,
                   hcombc: Kernel | None = None, hemit: Kernel | None = None, htmixc: Kernel | None = None,
                   begin: Kernel, nbegin: Kernel | None = None, strip_n: Kernel | None = None, strip: Kernel,
                   inp: Kernel, inv: Kernel, tcmd: Kernel, tile: Kernel, collect: Kernel, emit: Kernel, relay: Kernel,
                   psums: Kernel | None = None, ws: Buffer, xp: Buffer, xs: Buffer, col: int,
                   **placed: Buffer) -> None:
        """The main core's program (a Worker's: ``named_worker``): per phase its metadata, which the helper's command
        turns into the state words (``protocol.STATE``), then the objects and commands they count. placed: buffers no
        code here names, read through their addresses (the activation table's copies, the gather tables, the pager's
        state words and the column's page store); 16 slots: tcmd is ``cmdn``, a tile's command, the next one's before
        this one's collect (``tiles16``)."""
        s16, i_st = self.slots == 16, self.workspace()["st"] // 4
        wins = (win_out, win_in, hacc) if s16 else ()  # (16 slots: the window buffers, the helper's accumulators)
        ea = tuple(b for b in (acc, hres) if b is not None)  # (collect's and emit's last arguments: moe's acc buffer,
        # 8 slots' hres)

        def n(word: int) -> Val:  # a count of the state words
            return ws[i_st + word]

        def command(call: Callable[[Val], None]) -> None:  # a strip of the input object: the helper's command
            c = cmd_f.acquire(1)
            call(c)
            cmd_f.release(1)

        def answer() -> None:
            res_f.acquire(1)
            res_f.release(1)

        def ask(call: Callable[[Val], None]) -> None:  # a command and its answer
            command(call)
            answer()

        def x_asks(word: int, k: Kernel) -> None:  # per X object a command k(x, ws, cmd)
            for _ in range_(n(word)):
                x = x_f.acquire(1)
                ask(lambda c, x=x: k(x, ws, c))
                x_f.release(1)

        def strips(call: Callable[[Val], None]) -> None:
            # (packed: the object's strips, the next command before an answer)
            command(call)
            if self.packed:
                for _ in range_(n(S_NXS1)):
                    ask(call)
            answer()

        def emits() -> None:
            for f, word in [(c_f, S_NE)] + ([(m_f, S_NM)] if m_f is not None else []):
                for _ in range_(n(word)):
                    o = f.acquire(1)
                    emit(ws, o, *ea)
                    f.release(1)

        def hemits() -> None:  # (hc: the C objects of the helper's command before, ``hemit``; no M object is pending)
            assert hemit is not None
            for _ in range_(n(S_NE)):
                o = c_f.acquire(1)
                hemit(ws, o)
                c_f.release(1)

        def inputs() -> None:  # the sum panels, the 1 / rms
            for _ in range_(n(S_NIN)):
                c = cmd_f.acquire(1)
                inp(ws, c, xs)
                cmd_f.release(1)
                r = res_f.acquire(1)
                inv(r, ws)
                res_f.release(1)

        def tiles16() -> None:  # (16 slots) tile i + 1's command before tile i's collect: the helper runs it meanwhile
            # (two A objects held; the helper's partial rows in its accumulators, a row tile's by its parity: ``htask``'s
            # K_TILE). Our half reads the A object the helper's last command named (``cmdn``): the last tile acquires
            # none: it holds its object, and ``array.lower`` refuses an acquire of no more objects than a core holds
            for _ in range_(n(S_NT1)):  # (once: a phase with tiles)
                a = a_f.acquire(1)
                command(lambda k, a=a: tcmd(a, ws, k, xs))
                for _ in range_(n(S_NTM1)):
                    w = a_f.acquire(2)
                    tile(ws, xp, xs)
                    r = res_f.acquire(1)
                    command(lambda k, w=w: tcmd(w[1], ws, k, xs))
                    collect(r, ws, *ea, *wins)
                    res_f.release(1)
                    a_f.release(1)
                    emits()
                tile(ws, xp, xs)
                r = res_f.acquire(1)
                collect(r, ws, *ea, *wins)
                res_f.release(1)
                a_f.release(1)
                emits()

        def tiles() -> None:
            if s16:
                return tiles16()
            for _ in range_(n(S_NT)):
                a = a_f.acquire(1)
                c = cmd_f.acquire(1)
                tcmd(a, ws, c, xs)
                cmd_f.release(1)
                tile(a, ws, xp, xs)
                r = res_f.acquire(1)
                collect(r, ws, *ea, *wins)
                res_f.release(1)
                a_f.release(1)
                if acc4 is not None:  # (8 slots: a down tile's acc, slots 4 .. 7 on the helper meanwhile; hc: or an hcu
                    # stream's rows complete, the helper's mix)
                    assert hacc8c is not None
                    for _ in range_(n(S_NHA8)):
                        command(lambda c: hacc8c(ws, c))
                        acc4(ws, acc)
                        answer()
                if htmixc is not None:  # (hc: an hcu stream's rows complete: the helper's mix)
                    for _ in range_(n(S_NHM)):
                        ask(lambda c: htmixc(ws, c))
                if qgu is not None:  # (a group of gate / up row tiles through: its epilogue on the helper)
                    for _ in range_(n(S_NQGU)):
                        ask(lambda c: qgu(ws, c))
                emits()  # (after the last tile: the phase's last outputs too)

        for _ in forever_():
            x = x_f.acquire(1)
            c = cmd_f.acquire(1)
            begin(x, ws, c, col, *wins[:1])  # (a phase's metadata: the helper's command fills our state)
            cmd_f.release(1)
            answer()
            x_f.release(1)
            if psums is not None:
                for _ in range_(n(S_NPS)):  # (a header: the partial sums object)
                    x = x_f.acquire(1)
                    psums(x, ws)
                    x_f.release(1)
            if hxr is not None:  # (hc: the partial sums objects, the helper's coefficient sets; an hcu's x gamma objects,
                # staged on the helper for its mix, before its states (the host fills them before the down's sync); a
                # combine's inject object (the helper's streams' weights; the Engram's: its partial sums, then its value;
                # an Engram sums phase's objects, its sums out after its last: a combine runs no pass of its own, whose
                # emits would send them again). One loop: 320 B less of control code)
                for _ in range_(n(S_NHI)):
                    x = x_f.acquire(1)
                    ask(lambda c, x=x: hxr(x, ws, c))
                    hemits()
                    x_f.release(1)
            if ccoef is not None:
                x_asks(S_NCF, ccoef)  # (F_COEF: the partial sums object, the helper's coefficient sets)
            if psq is not None:
                x_asks(S_NPQ, psq)  # (rotated x: the partial sums object)
            if nbegin is not None:
                assert strip_n is not None
                for _ in range_(n(S_NNO)):  # the input under its norm-weight objects (the helper's work)
                    a = a_f.acquire(1)
                    nbegin(a, ws)
                    for _ in range_(n(S_NXN)):
                        x = x_f.acquire(1)
                        strips(lambda c, x=x, a=a: strip_n(x, a, ws, c))
                        x_f.release(1)
                    a_f.release(1)
            for _ in range_(n(S_NXP)):  # or without
                x = x_f.acquire(1)
                strips(lambda c, x=x: strip(x, ws, c))
                x_f.release(1)
            if self.moe:  # (the object's own passes, or an expert object's sub-phases, which the helper sets up)
                assert sub is not None and lstrip is not None
                for _ in range_(n(S_NSUB)):
                    for _ in range_(n(S_NSUBC)):
                        ask(lambda c: sub(ws, c))
                    for _ in range_(n(S_NLS)):  # (a down's input: strips from the hold buffer)
                        ask(lambda c: lstrip(ws, c))
                    inputs()
                    emits()  # (the routing's objects, the combine's residual)
                    tiles()  # (a PARO gate / up's last: its hold buffer's rotation object, the helper's ``hrot``)
            else:
                inputs()
                if psums is not None:
                    emits()  # (a header: the updated residual slice)
                tiles()
            if hcombc is not None:  # (hc: a combine, after its inject object, ``hxr``) per stream its object under the
                # next mixer's gamma (A; the Engram's: per stream an A object, the stream's history object before its
                # own): updated by the helper, out with its x gamma; the sums last
                for _ in range_(n(S_NHA)):
                    a = a_f.acquire(1)
                    for _ in range_(n(S_NHC)):
                        x = x_f.acquire(1)
                        ask(lambda c, x=x, a=a: hcombc(x, a, ws, c))
                        hemits()
                        x_f.release(1)
                    a_f.release(1)
            if self.ink:  # (F_INK) the residual stream's step on the phase's rows, per part of the step (several
                # sequences' slots): its history window out, the helper's step (its history: X, the taps: A); then the
                # next mix's partial sums (the queries: the next A object), cur's slice and the partial sums out
                assert cinkh is not None and cink is not None and cips is not None
                for _ in range_(n(S_NINK)):
                    a = a_f.acquire(1)
                    for _ in range_(n(S_NPART)):
                        x = x_f.acquire(1)
                        cinkh(x, ws)
                        emits()
                        ask(lambda c, x=x, a=a: cink(a, x, ws, c))
                        x_f.release(1)
                    a_f.release(1)
                    for _ in range_(n(S_NIQB)):
                        a = a_f.acquire(1)
                        ask(lambda c, a=a: cips(a, ws, c))
                        emits()  # (cur's slice, the partial sums; a bank's copy, the message mixes' sums)
                        a_f.release(1)
            if rote is not None:
                assert rotx is not None
                for _ in range_(n(S_NRA)):  # (F_ROTE) the residual's rotated copies, per rotation object
                    a = a_f.acquire(1)
                    for _ in range_(n(S_NGA)):
                        ask(lambda c, a=a: rote(a, ws, c))
                        emits()
                    a_f.release(1)
                for _ in range_(n(S_NRX)):  # (F_ROTX) the column's slice, per X object
                    x = x_f.acquire(1)
                    for _ in range_(n(S_NRP)):
                        a = a_f.acquire(1)
                        if wpupd is not None:
                            for _ in range_(n(S_NWP)):  # (an R phase's first: the residual's update, its sums)
                                wpupd(a, ws)
                                emits()
                        for _ in range_(n(S_NGA)):
                            ask(lambda c, x=x, a=a: rotx(x, a, ws, c))
                            emits()
                        a_f.release(1)
                    x_f.release(1)
            for _ in range_(n(S_NSKIP)):  # the other cores' X objects (gate: a q object's gates)
                x = x_f.acquire(1)
                if xgate is not None:
                    xgate(x, ws, xp)
                x_f.release(1)
            for _ in range_(n(S_NASKIP)):  # and A objects
                a_f.acquire(1)
                a_f.release(1)
            if self.ink:  # (interleaved: per group an X object and its A objects, then the tail's A objects: EGRP)
                for _ in range_(n(S_NEGRP)):
                    x_f.acquire(1)
                    x_f.release(1)
                    for _ in range_(n(S_NEGA)):
                        a_f.acquire(1)
                        a_f.release(1)
                for _ in range_(n(S_NETL)):
                    a_f.acquire(1)
                    a_f.release(1)
            if r_f is not None:
                for _ in range_(n(S_NR)):  # the model core's outputs -> C
                    r = r_f.acquire(1)
                    o = c_f.acquire(1)
                    if self.gate:
                        relay(r, o, ws, xp)
                    else:
                        relay(r, o)
                    c_f.release(1)
                    r_f.release(1)

    @staticmethod
    def _helper_core(*, cmd_f: ObjectFifoHandle, res_f: ObjectFifoHandle, htask: Kernel, hs: Buffer, sq: Buffer,
                     xp: Buffer, hpost: Kernel | None = None, hmix: Kernel | None = None, hmx: Buffer | None = None,
                     hacc: Buffer | None = None, hres: Buffer | None = None, oh: Buffer | None = None,
                     ist: Buffer | None = None, hst: Buffer | None = None, hk: Kernel | None = None,
                     hb: Buffer | None = None, **placed: Buffer) -> None:
        """The helper's program (a Worker's: ``named_worker``): per command its task and its answer. hpost: hc, an hcu
        tile's mix after its answer (8 slots: the mix of the rows placed before it after the command's release, hmix, as
        hmx counts it: the main core's next command meanwhile); hacc: 16 slots, the accumulators of its partial
        rows; hres, oh: 8 slots, the one-hot panels; ist: ink, the column's states; hst, hk, hb: help_flag, the count of
        the model core's work, its kernel and buffer; placed: the pager's state words, the grid tables."""
        ha = [b for b in (hacc, hres, oh, ist, hst) if b is not None]  # (htask's arguments after xp)
        for _ in forever_():
            c = cmd_f.acquire(1)
            r = res_f.acquire(1)
            htask(c, r, hs, sq, xp, *ha)
            res_f.release(1)
            if hmix is not None:
                assert hpost is not None
                hpost(c, hmx)
            elif hpost is not None:
                hpost(c, xp)
            cmd_f.release(1)
            if hmix is not None:
                assert hmx is not None
                for _ in range_(hmx[0]):
                    hmix(hmx, hres)
            if hst is not None:
                assert hk is not None
                for _ in range_(hst[0]):  # (the model core's work, K_HELP)
                    hk(hb, xp)
