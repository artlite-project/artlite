"""The decode overlay's paged code (``DecodeOverlayOperator``'s ``OverlayPages``): which kernels are code pages and
their ids (the paged formats' GEMV pages from 1, then the helper's pages: ``route_page``, ``ink_page``, ``hc_page`` and
QSA's, ``hcs_page``, ``model_pages``; the main core's ``att_page``), the second entries of the format pages (``pgh``,
``pgm``, ``pgq``, ``pgp``, ``pgx``, the experts' acc), the page stores in the memtiles (``pg_store``, a store per core
half: ``pg_split``) and their links (``page_store``, ``operators.paging``), the transaction that loads them
(``page_prologue``) and the program's pager buffers, locks and flows (``_page_parts``).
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
QSA_STORE_PAGES = 3  # (``pg_store``) the helpers' page store's room for QSA's five pages, in pages of PG_ROOM
PG_ROOM = 3968  # (bytes) a page's code at most: a design of 8 slots leaves its main core ~3920 B past the resident code


class OverlayPages:
    """The paged code of ``DecodeOverlayOperator`` (a mixin: the design's features and formats as its attributes)."""

    @property
    def route_page(self) -> bool:
        """(moe) Whether the routing is a page of the helper (after the paged formats' pages: their ids from 1): a rotated
        design's, whose helper holds the rotations (``rote`` ..), a states design's (the mixes, the residual stream), or a
        design of 8 slots' (the experts' accumulators and the strips of 8 slots)."""
        return self.moe and (self.rot or self.states or self.slots == 8) and bool(self.paged)

    @property
    def ink_page(self) -> int:
        """(states) The first of the helper's two pages of the residual stream's work (``pgr_ink``: the step, the partial
        sums, the coefficient sets; then ``pgr_mix``: the blends; their ids after the formats' and the routing's pages), 0:
        none."""
        return len(self.pages) + 1 + int(self.route_page) if self.ink else 0

    @property
    def hc_page(self) -> int:
        """(hc) The helper's page of a combine's work (``hcomb``, ``hinj``, ``hengh``: phases without tiles; its id after
        the formats' and the routing's pages; the Engram's sums and gates the next; QSA's pooled keys, scores, selection
        and the gather's outputs and units the five after, ``pgr_idx``, ``pgr_score``, ``pgr_sel``, ``pgr_gth``,
        ``pgr_gun``), 0: none."""
        return len(self.pages) + 1 + int(self.route_page) if self.hc else 0

    @property
    def hcs_page(self) -> int:
        """(hc, 8 slots) The helper's page of an hcd's state work (``pgr_hcd``, ``pgr_hcoef``) and the next of an hcu's
        (``pgr_hcu``), their ids after QSA's (``hc_page``): its program memory at 8 slots, the slots 4 .. 7 work and the
        GDN core's turns resident; 0: resident (``hsstrip``)."""
        return self.hc_page + 2 + 5 * int(self.qsa > 0) if self.hc and self.slots == 8 and self.paged else 0

    @property
    def model_pages(self) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """The model's pages of the helper (name, entries, the resident kernel that calls them), their ids after the
        design's (``model_page``)."""
        return ()

    @property
    def model_page(self) -> int:
        """The id of the model's first page of the helper (``model_pages``)."""
        return len(self.pages) + 1 + self.helper_pages - len(self.model_pages)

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
        hcu, xacc = set(self.hcu or self.paged), set(self.xacc)
        out = {g for g in self.pages if set(g) & hcu}
        if any(set(g) & xacc for g in out):
            out |= {g for g in self.pages if set(g) & xacc}
        return tuple(g for g in self.pages if g in out)

    @property
    def helper_pages(self) -> int:
        """(paged formats) The helper's pages past the formats': the routing's (``route_page``), the residual stream's two
        (``ink_page``), a combine's, the Engram's and QSA's five (``hc_page``), at 8 slots an hcd's and an hcu's
        (``hcs_page``), the model's (``model_pages``)."""
        return int(self.route_page) + 2 * int(self.ink) + (2 + 5 * int(self.qsa > 0)) * int(bool(self.hc)) + \
            2 * int(bool(self.hcs_page)) + len(self.model_pages)

    @property
    def pg_split(self) -> bool:
        """Whether each core half's pages have a dedicated memtile channel (``pg_channels``), their BDs in both halves of
        the memtile's BDs alike: a design of 8 slots, an MoE design of more than 4 paged formats."""
        return self.slots >= 8 or (self.moe and len(self.pages) > 4)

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
        return 24 * (ch % 2) + 24 - (n + m if self.pg_split else 2 * n), 0x80000 - size, size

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
        """Per page store (``pg_split``: per core half) (channel, first BD, store address, bytes)."""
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
        wd = os.path.dirname(self._program.insts_path)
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
                calls[f"{self.pfx}_hmix"] = tuple(pgm.values())
            if h == 1 and self.route_page:  # (the routing: the helper's page after the formats', ``route_page``)
                pages["ROUTE"] = calls[f"{self.pfx}_hbegin"] = (f"{self.pfx}_pgr_route",)
            if pgm:
                calls[f"{self.pfx}_hbegin"] = (*calls.get(f"{self.pfx}_hbegin", ()), *pgm.values())
            if h == 1 and self.hc_page:  # (a combine's work and the Engram's: the helper's pages after those, ``hc_page``)
                pages["HCC"] = (f"{self.pfx}_pgr_hcc",)
                pages["ENG"] = (f"{self.pfx}_pgr_eng",)
                calls[f"{self.pfx}_htask"] = (f"{self.pfx}_pgr_hcc", f"{self.pfx}_pgr_eng")
                if self.qsa:  # (QSA's pooled keys, scores, selection and gather: the ones after them)
                    for name in ("IDX", "SCORE", "SEL", "GTH", "GUN"):
                        pages[name] = (f"{self.pfx}_pgr_{name.lower()}",)
                        calls[f"{self.pfx}_htask"] += pages[name]
                if self.hcs_page:  # (8 slots: an hcd's and an hcu's state work, ``hcs_page``)
                    pages["HCD"] = (f"{self.pfx}_pgr_hcd", f"{self.pfx}_pgr_hcoef")
                    pages["HCU"] = (f"{self.pfx}_pgr_hcu",)
                    calls[f"{self.pfx}_htask"] += pages["HCD"] + pages["HCU"]
            if h == 1 and self.ink_page:  # (the residual stream's work: the helper's page after those, ``ink_page``)
                pages["INK"] = (f"{self.pfx}_pgr_ink",)
                pages["MIX"] = (f"{self.pfx}_pgr_mix",)
                calls[f"{self.pfx}_htask"] = (f"{self.pfx}_pgr_ink", f"{self.pfx}_pgr_mix")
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
            for name, entries, caller in self.model_pages if h == 1 else ():  # (the model's, ``model_pages``)
                pages[name] = entries
                calls[caller] = (*calls.get(caller, ()), *entries)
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
            xacc = {gemv.page_name((f,)): f"{self.pfx}_{'pga' if h == 0 else 'pha'}_{f.lower()}" for f in self.xacc}
            for name, entry in xacc.items():  # (8 slots: a down tile's acc, the page's entry after pgx; the helper's
                # second, its command's: ``acc4``, K_HACC8)
                k = 2 - h + (name in pgm)
                assert len(pages[name]) == k, f"{name}: {entry} is entry {k}"
                pages[name] = (*pages[name], entry)
            if xacc:
                caller = f"{self.pfx}_acc4" if h == 0 else f"{self.pfx}_htask"
                calls[caller] = (*calls.get(caller, ()), *xacc.values())
            return paging.link(wd, pages=pages, pager=f"{fp}_pg_request", calls=calls,
                               roots=(f"{self.pfx}_tile", *[f"{self.pfx}_collect"] * bool(pgx or pgh),
                                      *[f"{self.pfx}_acc4"] * bool(self.xacc),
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
        """The pages loadable before each of ``dev``'s dispatches (``OverlayDevice.set_prologue``); ``page_check``: a
        dispatch in which a main or helper core called an entry its page lacks raises after it (``paging.traps``)."""
        if (stores := self.page_store()) is None:
            return
        dev.set_prologue(self.page_prologue(stores))
        if self.page_check:
            dev.after = functools.partial(_check_traps, dev, [pg for store in stores for pg in store.pagers])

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
