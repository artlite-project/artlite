"""The decode overlay's paged code (``DecodeOverlayOperator``'s ``OverlayPages``): which kernels are code pages and
their ids (the paged formats' GEMV pages from 1, then the helper's pages in ``helper_feature_pages``' order: the
routing's, the residual stream's, a combine's, the Engram's, QSA's, an hcd's and an hcu's, the model's; the main core's
``att_page``), the second entries of the format pages (``pgh``, ``pgm``, ``pgq``, ``pgp``, ``pgx``, the experts' acc),
the page stores in the memtiles (``pg_store``, a store per core half: ``pg_split``) and their links (``page_store``,
``operators.paging``), the transaction that loads them (``page_prologue``, ``load_pages``) and the program's pager
buffers, locks and flows (``_page_parts``).

Where code goes, for every model on the overlay (``python -m tests.program_memory APP`` shows each core's room; the
schedule ledger's core rows keep it per commit):

- resident on the main and helper cores: the control code, the per-tile path (the GEMV dispatcher, a tile's command,
  its collect and the resident fallback, the slots' epilogues) and the kernels that every phase runs. Per-phase code
  in a page would cost two page loads a phase (its page, then the format's again);
- a paged format is a page of each core half; per-tile work of one format is an entry of its page, ``optional`` where
  the caller has a resident fallback (``pgx``: a page without room for it drops it, ``paging.link`` reports that);
- the work of a command or phase of its own (once a layer or a step) is a page of its own on the core that runs it
  (``helper_feature_pages``, ``att_page``), loaded once per use (86 cycles + ~0.39 us per KB of code), never resident;
- the resident code is closed: whatever is added to it shrinks every page's room by its bytes, so it moves as many
  bytes into a page. The model cores (GDN, attention) are full on the MoE designs and keep their own code.
"""

import dataclasses
import functools
import os
import sys

import numpy as np
from aie.iron import Buffer, Lock
from aie.iron.device import Tile

from .. import settings, txn
from ..formats import slot
from ..formats.common import table_copies
from ..operators import paging
from ..operators.design import COLS
from ..overlay import OverlayDevice
from . import gemv
from .protocol import PG_BD, PG_CH, PG_PAGE_ID, PG_REQ_ID, PG_STATE, PG_STORE, PG_STORE_BYTES, PG_WAKE

# paged formats whose pages a memtile channel's free BDs hold: one channel for both core halves next to a dense design of 4
# slots (BDs 4 .. 23, two per format), a channel per core half in a design of 8 (BDs 10 .. 23, 34 .. 47)
PG_ONE_CHANNEL, PG_SPLIT = 10, 14
HELPER_BDS = 20  # (``pg_split``) the helpers' pages' BDs, the formats' and the others' (``helper_pages``): 28 .. 47, past an
# MoE design's memtile channels' BDs 24 .. 27 (4 and 8 slots; ``paging``'s store check refuses a BD the design configures)
QSA_STORE_PAGES = 3  # (``pg_store``) the helpers' page store's room for QSA's five pages, in pages of PG_ROOM
PG_ROOM = 3968  # (bytes) a page's code at most: a design of 8 slots leaves its main core ~3920 B past the resident code
QSA_PAGES = ("IDX", "SCORE", "SEL", "GTH", "GUN")  # (QSA's pooled keys, scores, selection, the gather's outputs and units)


class OverlayPages:
    """The paged code of ``DecodeOverlayOperator`` (a mixin: the design's features and formats as its attributes)."""

    @property
    def route_page(self) -> bool:
        """(moe) Whether the routing is a page of the helper (after the paged formats' pages: their ids from 1): a rotated
        design's, whose helper holds the rotations (``rote`` ..), a states design's (the mixes, the residual stream), or a
        design of 8 slots' (the experts' accumulators and the strips of 8 slots)."""
        return self.moe and (self.rot or self.states or self.slots == 8) and bool(self.paged)

    def helper_feature_pages(self) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """The helper's pages past the paged formats', in the order of their ids (after the formats': ``helper_page``):
        (name, entries, the resident kernel that calls them). ROUTE (``route_page``); a residual stream's INK (the step,
        the partial sums, the coefficient sets) and MIX (the blends); a combine's HCC (``hcomb``, ``hinj``, ``hengh``:
        phases without tiles), the Engram's sums and gates ENG and QSA's five (``QSA_PAGES``), at 8 slots an hcd's state
        work HCD and an hcu's HCU (resident at 4 slots: ``hsstrip``); the model's (``model_pages``)."""
        p, task = self.pfx, f"{self.pfx}_htask"
        out = [("ROUTE", (f"{p}_pgr_route",), f"{p}_hbegin")] if self.route_page else []
        if self.ink:
            out += [("INK", (f"{p}_pgr_ink",), task), ("MIX", (f"{p}_pgr_mix",), task)]
        if self.hc:
            out += [("HCC", (f"{p}_pgr_hcc",), task), ("ENG", (f"{p}_pgr_eng",), task)]
            out += [(n, (f"{p}_pgr_{n.lower()}",), task) for n in QSA_PAGES if self.qsa]
            if self.slots == 8 and self.paged:
                out += [("HCD", (f"{p}_pgr_hcd", f"{p}_pgr_hcoef"), task), ("HCU", (f"{p}_pgr_hcu",), task)]
        return (*out, *self.model_pages)

    def helper_page(self, name: str) -> int:
        """The id of the helper's page ``name`` (``helper_feature_pages``), 0: none."""
        names = [n for n, _, _ in self.helper_feature_pages()]
        return len(self.pages) + 1 + names.index(name) if name in names else 0

    @property
    def ink_page(self) -> int:
        """(states) The id of the helper's INK page, MIX the next (``helper_feature_pages``), 0: none."""
        return self.helper_page("INK")

    @property
    def hc_page(self) -> int:
        """(hc) The id of the helper's HCC page, ENG and QSA's the next (``helper_feature_pages``), 0: none."""
        return self.helper_page("HCC")

    @property
    def hcs_page(self) -> int:
        """(hc, 8 slots) The id of the helper's HCD page, HCU the next (``helper_feature_pages``), 0: their work resident
        (``hsstrip``)."""
        return self.helper_page("HCD")

    @property
    def model_pages(self) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """The model's pages of the helper (name, entries, the resident kernel that calls them), the last of
        ``helper_feature_pages``."""
        return ()

    @property
    def model_page(self) -> int:
        """The id of the model's first page of the helper (``model_pages``), 0: none."""
        return self.helper_page(self.model_pages[0][0]) if self.model_pages else 0

    @property
    def pg_pairs(self) -> bool:
        """Whether ``slots``' B_PAIR blocks (an F32 matrix's: BFP16 tiles) are the BFP16 page's second entry
        (``pgp_bfp16``): an MoE design of 8 slots, its main core's program memory for the experts' epilogues."""
        return self.moe and self.ls == 8 and (self.wide or self.rg) and "BFP16" in self.paged

    @property
    def att_page(self) -> int:
        """The main core's page of the attention's gates (``mgate``'s and ``mrelay``'s work: phases without tiles; its id
        after the formats' pages), 0: resident. An MoE design of 8 slots: its main core's program memory for the experts'
        epilogues."""
        return len(self.pages) + 1 if self.gate and self.moe and self.slots == 8 and self.paged else 0

    @property
    def pgh_pages(self) -> tuple[tuple[str, ...], ...]:
        """(hc, 8 slots) The main core's format pages whose second entry places an hcu tile's rows into the hold
        buffer's ring (``pgh``, ``cbody``): those of the hcu phases' formats (``hcu``)."""
        if not (self.hc and self.slots == 8 and self.paged):
            return ()
        hcu = set(self.hcu or self.paged)
        return tuple(g for g in self.pages if set(g) & hcu)

    @property
    def pgm_pages(self) -> tuple[tuple[str, ...], ...]:
        """(hc, 8 slots: ``hcs_page``) The helper's format pages whose second entry mixes an hcu's rows (``pgm``, after
        the GEMV's; ``hmix``, K_HTMIX): those of the hcu phases' formats (``hcu``), and with one of them every page of
        the experts' downs (``xacc``: their entry after it, at one index on every page)."""
        if not self.hcs_page:
            return ()
        hcu, pacc = set(self.hcu or self.paged), set(self.pacc)
        out = {g for g in self.pages if set(g) & hcu}
        if any(set(g) & pacc for g in out):
            out |= {g for g in self.pages if set(g) & pacc}
        return tuple(g for g in self.pages if g in out)

    @property
    def helper_pages(self) -> int:
        """(paged formats) The helper's pages past the formats' (``helper_feature_pages``)."""
        return len(self.helper_feature_pages())

    @property
    def pg_split(self) -> bool:
        """Whether each core half's pages have a dedicated memtile channel (``pg_channels``), their BDs in both halves of
        the memtile's BDs alike: a design of 8 slots, an MoE design of more than 4 paged formats, or of fewer whose
        pages, the helper's (hyper-connections' eight) among them, are more than PG_CH's BDs from PG_BD on."""
        n = len(self.pages)
        return self.slots >= 8 or (self.moe and (n > 4 or 2 * n + self.helper_pages > 48 - PG_BD))

    @property
    def pg_channels(self) -> tuple[int, int]:
        """The memtile MM2S channel of each core half's pages: PG_CH (odd: BDs 24-47) for up to 4 paged formats or an MoE
        design, else 4 (even: BDs 0-23; a dense design's memtile channels take BDs 0-3 and 24-39 of them); ``pg_split``: 4
        and 5."""
        if self.pg_split:
            return 4, 5
        ch = PG_CH if len(self.pages) <= 4 or self.moe else 4
        return ch, ch

    @property
    def pg_store(self) -> tuple[int, int, int]:
        """(first BD, store address, bytes) of the page store: PG_BD, PG_STORE, PG_STORE_BYTES for up to 4 paged
        formats; of more, a BD per format and core half up to the channel's last (``pg_channels``' parity: 47 or 23), and
        per format and core half its page's stream (control packets: 1.5 B per byte of code and data, the code at most
        ``PG_ROOM``) plus 6 KB per paged format with a gather table (its two 2 KB copies), and the helpers' pages past
        those (``helper_store_pages``, ``pg_halves``), the store ending at the memtile's end
        (``pg_split``: the first BD of the main cores' pages; the helpers' end at BD 47, their bytes the second half)."""
        n = len(self.pages)
        if n <= 4 and not self.tables and not self.pg_split:
            return PG_BD, PG_STORE, PG_STORE_BYTES
        if not self.pg_split and n > PG_ONE_CHANNEL:
            raise ValueError(f"{n} paged formats: a design of 4 slots holds the pages of {PG_ONE_CHANNEL} (its memtile "
                             f"channel's BDs; a design of 8 slots, a channel per core half: {PG_SPLIT})")
        page, m = self.pg_store_page, int(bool(self.att_page))  # (m: the main cores' pages past the formats')
        size = max(0xC000, 2 * page * (len(self.paged) + m)) + 0x3000 * len([f for f in self.tables if f in self.paged])
        size += self.helper_store_pages * page
        ch = self.pg_channels[0]
        assert self.pg_split or not m
        return 24 * (ch % 2) + 24 - (n + m if self.pg_split else 2 * n + self.helper_pages), 0x80000 - size, size

    @property
    def helper_store_pages(self) -> int:
        """(``pg_store``) The helpers' page store's room past the formats' pages, in pages of PG_ROOM: QSA's five
        pages' (``QSA_STORE_PAGES``), an hcd's and an hcu's (``hcs_page``), the model's (``model_pages``)."""
        return QSA_STORE_PAGES * int(self.qsa > 0) + 2 * int(bool(self.hcs_page)) + len(self.model_pages)

    @property
    def pg_store_page(self) -> int:
        """Bytes of a page's stream at most (``pg_store``), its state and wake words included."""
        return -(-(3 * PG_ROOM // 2 + 64) // 64) * 64

    def pg_halves(self) -> tuple[tuple[int, int, int, int], ...]:
        """Per page store (``pg_split``: per core half, the bytes halved: ``page_store`` splits them by the streams)
        (channel, first BD, store address, bytes)."""
        bd0, base, size = self.pg_store
        if not self.pg_split:
            return ((self.pg_channels[0], bd0, base, size),)
        qp = self.helper_store_pages * self.pg_store_page  # (the helpers' pages past the formats')
        n, main = len(self.pages), (size - qp) // 2
        return ((4, bd0, base, main), (5, 48 - n - self.helper_pages, base + main, size - main))

    def _page_spec(self) -> paging.PageSpec:
        """The pager of the paged formats (main core: half 0, helper: half 1)."""
        (h0, c0), (h1, c1) = (paging.request(stream_id=i, channel=ch) for i, ch in zip(PG_REQ_ID, self.pg_channels))
        bd0 = self.pg_store[0]
        bd1 = self.pg_halves()[1][1] if self.pg_split else bd0 + len(self.pages)
        return paging.PageSpec(state=0x70000 + PG_STATE, wake=PG_WAKE, hdr=(h0, h1), bd0=(bd0, bd1), ctl=(c0, c1),
                               check=self.page_check)

    @property
    def page_check(self) -> bool:
        """(``ARTLITE_PAGE_CHECK``) The main and helper cores check their calls of page entries (``paging.PageSpec``)."""
        return bool(self.paged) and settings.PAGE_CHECK.get()

    def page_store(self) -> tuple[paging.Store, ...] | None:
        """The compiled design's page stores (the paged formats' pages of the main cores, then of the helpers; ``pg_split``:
        a store per core half), checked against the design's configuration; None without paged formats."""
        if not self.paged:
            return None
        wd = os.path.dirname(self.program.insts_path)
        fp = f"{self.pfx}m"

        def pager(h: int, row: int, stack: int) -> paging.Pager:
            pages = gemv.page_entries(fp, self.pages, h)
            calls = {f"{fp}_mmv": tuple(e for es in pages.values() for e in es)}
            hcm = h == 1 and bool(self.hcs_page)
            pgm = {gemv.page_name(g): f"{self.pfx}_pgm_{'_'.join(f.lower() for f in g)}" for g in self.pgm_pages} \
                if hcm else {}
            if pgm:  # (8 slots: an hcu's mix, ``hmix``, K_HTMIX: the page of its tiles' format's second entry, in since
                # the tile's answer)
                assert not self.qtails, "hc: no qtails designs (``pgq``, the pages' second entries)"
                for name, entry in pgm.items():
                    pages[name] = (*pages[name], entry)
                calls[f"{self.pfx}_hmix"] = calls[f"{self.pfx}_hbegin"] = tuple(pgm.values())
            for name, entries, caller in self.helper_feature_pages() if h == 1 else ():
                pages[name] = entries
                calls[caller] = (*calls.get(caller, ()), *entries)
            if h == 1 and self.qtails and self.moe:  # (a gate / up group's epilogue: an entry of every format's page, the
                # page of its tiles' format is in: ``hqgu``)
                pgq = {gemv.page_name(g): f"{self.pfx}_pgq_{'_'.join(f.lower() for f in g)}" for g in self.pages}
                for name, entry in pgq.items():
                    pages[name] = (*pages[name], entry)
                calls[f"{self.pfx}_htask"] = (*calls.get(f"{self.pfx}_htask", ()), *pgq.values())
            if h == 0 and self.pg_pairs:  # (the B_PAIR blocks: the BFP16 page's second entry)
                name = gemv.page_name(next(g for g in self.pages if "BFP16" in g))
                pages[name] = (*pages[name], f"{self.pfx}_pgp_bfp16")
                calls[f"{self.pfx}_slots"] = pages[name][1:]
            if h == 0 and self.att_page:  # (the attention's gates: the main core's page after the formats')
                pages["ATT"] = (f"{self.pfx}_pgr_mgate", f"{self.pfx}_pgr_mrelay")
                calls[f"{self.pfx}_mgate"] = pages["ATT"][:1]
                calls[f"{self.pfx}_mrelay"] = pages["ATT"][1:]
            pgx = {gemv.page_name((f,)): f"{self.pfx}_pgx_{f.lower()}" for f, _ in self.xpages} if h == 0 else {}
            for name, entry in pgx.items():  # (an expert format's page: its tiles' collect, where it has room)
                assert len(pages[name]) == 1, f"{name}: collect calls the page's entry 1"
                pages[name] = (*pages[name], entry)
            if pgx:
                calls[f"{self.pfx}_collect"] = tuple(pgx.values())
            pgh = {gemv.page_name(g): f"{self.pfx}_pgh_{'_'.join(f.lower() for f in g)}" for g in self.pgh_pages} \
                if h == 0 else {}
            for name, entry in pgh.items():  # (8 slots: an hcu tile's placement, ``cbody``: its format's page's second
                # entry, in since the tile's GEMV)
                assert len(pages[name]) == 1, f"{name}: cbody calls the page's entry 1"
                pages[name] = (*pages[name], entry)
            if pgh:
                cb = f"{self.pfx}_cbody" if self.xpages else f"{self.pfx}_collect"
                calls[cb] = (*calls.get(cb, ()), *pgh.values())
            pacc = {gemv.page_name((f,)): f"{self.pfx}_{'pga' if h == 0 else 'pha'}_{f.lower()}" for f in self.pacc}
            pha = 1 + bool(set(pacc) & set(pgm))
            for name, entry in pacc.items():  # (8 slots: a down tile's acc, the main core's entry 2, the helper's
                # entry 1 or 2 after pgm; slot 1 empty where the page lacks an entry there: ``acc4``, K_HACC8)
                k = 2 if h == 0 else pha
                if len(pages[name]) == 1 and k == 2:
                    pages[name] = (*pages[name], "")
                assert len(pages[name]) == k, f"{name}: {entry} is entry {k}"
                pages[name] = (*pages[name], entry)
            if pacc:
                caller = f"{self.pfx}_acc4" if h == 0 else f"{self.pfx}_htask"
                calls[caller] = (*calls.get(caller, ()), *pacc.values())
            return paging.link(wd, pages=pages, pager=f"{fp}_pg_request", calls=calls,
                               roots=(f"{self.pfx}_tile", *[f"{self.pfx}_collect"] * bool(pgx or pgh),
                                      *[f"{self.pfx}_acc4"] * bool(self.pacc),
                                      *[f"{self.pfx}_mgate", f"{self.pfx}_mrelay"] * bool(self.att_page)) if h == 0 else
                               (f"{self.pfx}_htask", *[f"{self.pfx}_hmix"] * hcm,
                                *dict.fromkeys(c for _, _, c in self.model_pages)), stack=stack,
                               cores=[(c, row) for c in range(COLS)], state=PG_STATE, wake=PG_WAKE,
                               stream_id=PG_PAGE_ID[h], optional=tuple(pgx.values()), check=self.page_check)
        pagers = []
        for h, (row, stack) in enumerate(zip((self.MAIN_ROW, self.HELPER_ROW), self.stacks)):
            pg = pager(h, row, stack)
            data = {f: tuple((a - 0x70000, t) for a, t in zip(self.tab[h], table_copies(slot(f).mmv_table(f))))
                    for f in self.paged if f in self.tables}  # (a format with a table gets a separate page)
            pagers.append(dataclasses.replace(pg, data=data) if data else pg)
        halves = self.pg_halves()
        groups = [tuple(pagers)] if len(halves) == 1 else [(pg,) for pg in pagers]
        if len(halves) == 2:  # (the halves' bytes as their streams take them, the main cores' first: the helpers' pages
            # past the formats' outgrow ``pg_halves``' even share where small formats' pages leave the main half room,
            # Qwen4 UD-IQ2_XS's eight beside its three gather tables; the BDs and the store's bytes are the design's)
            (c0, b0, base, size0), (c1, b1, _, size1) = halves
            main = 4 * sum(pagers[0].stream(n).size for n in pagers[0].pages)
            halves = ((c0, b0, base, main), (c1, b1, base + main, size0 + size1 - main))
        stores = tuple(paging.Store(base=base, size=size, channel=ch, bd0=bd0, pagers=g)
                       for (ch, bd0, base, size), g in zip(halves, groups))
        for store in stores:
            store.check(wd, range(COLS))
        return stores

    def page_prologue(self, stores: tuple[paging.Store, ...]) -> np.ndarray:
        """The transaction that makes the pages loadable: the stores and their BDs in every memtile, every paging core's
        state words cleared (a configuration rewrites the slot's start with the startup code)."""
        t = txn.Txn()
        for store in stores:
            store.load(t, range(COLS))
        self.clear_states(t, (self.MAIN_ROW, self.HELPER_ROW))
        return t.words()

    def clear_states(self, t: txn.Txn, rows: tuple[int, ...]) -> None:
        """The paging cores' state words cleared in every column (``page_check``: the main and helper cores' trap words
        too)."""
        for c in range(COLS):
            for row in rows:
                t.write32(txn.tile_address(c, row, PG_STATE), 0)
                if self.page_check and row in (self.MAIN_ROW, self.HELPER_ROW):
                    t.write32(txn.tile_address(c, row, PG_STATE + 4 * paging.TRAP), 0)

    def load_pages(self, dev: OverlayDevice) -> None:
        """The pages loadable before each of ``dev``'s dispatches (``OverlayDevice.set_prologue``; a hang's report names
        each core's: ``watch_pages``); ``page_check``: a dispatch in which a main or helper core called an entry its page
        lacks raises after it (``paging.traps``)."""
        if (stores := self.page_store()) is None:
            return
        dev.set_prologue(self.page_prologue(stores))
        pagers = [pg for store in stores for pg in store.pagers]
        dev.watch_pages(pagers)
        if self.page_check:
            dev.after = functools.partial(_check_traps, dev, pagers)

    def _page_parts(self) -> tuple[dict[int, list[Buffer]], dict[int, list[Buffer]], list[Lock], list]:
        """(paged formats) Per column the main core's state words and the column's page store, the helper's state words
        (placed buffers), the cores' wake locks and their page and request flows."""
        P, mr, hr = self.PREFIX, self.MAIN_ROW, self.HELPER_ROW
        pg_main, pg_help, locks, flows = {}, {}, [], []
        st_ty = np.ndarray[(paging.STATE_WORDS + self.page_check,), np.dtype[np.int32]]  # (``page_check``: the trap)
        for c in range(COLS) if self.paged else ():
            mem, main, helper = Tile(c, 1), Tile(c, mr), Tile(c, hr)
            store = Buffer(np.ndarray[(self.pg_store[2] // 4,), np.dtype[np.int32]], tile=mem, name=f"{P}_pgstore{c}",
                           address=self.pg_store[1])
            pg_main[c] = [Buffer(st_ty, tile=main, name=f"{P}_pgst{c}_{mr}", address=PG_STATE), store]
            pg_help[c] = [Buffer(st_ty, tile=helper, name=f"{P}_pgst{c}_{hr}", address=PG_STATE)]
            locks += [Lock(main, lock_id=PG_WAKE, init=0, name=f"{P}_pgw{c}_{mr}"),
                      Lock(helper, lock_id=PG_WAKE, init=0, name=f"{P}_pgw{c}_{hr}")]
            for h, t in enumerate((main, helper)):
                flows += [paging.page_flow(mem, t, channel=self.pg_channels[h], stream_id=PG_PAGE_ID[h]),
                          paging.request_flow(t, mem, stream_id=PG_REQ_ID[h])]
        return pg_main, pg_help, locks, flows


def _check_traps(dev: OverlayDevice, pagers: list[paging.Pager]) -> None:
    """(``OverlayPages.load_pages``) Raise when a core of ``pagers`` recorded a call of an entry its page lacks; a driver
    that reads no AIE tiles (Linux's own, XRT) turns the check off."""
    try:
        found = paging.traps(dev.read_word, pagers)
    except NotImplementedError as e:
        dev.after = None
        sys.stderr.write(f"ARTLITE_PAGE_CHECK: no check of the page entries' calls: {e}\n")
        return
    if found:
        raise paging.PagingError("; ".join(found))
