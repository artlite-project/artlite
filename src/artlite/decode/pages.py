"""The decode overlay's paged code (``DecodeOverlayOperator``'s ``OverlayPages``): which kernels are code pages and
their ids (the paged formats' GEMV pages from 1, then the helper's pages in ``helper_feature_pages``' order: the
routing's, the residual stream's, a combine's, the Engram's, QSA's, an hcd's and an hcu's, the model's; the main core's
``att_page``), the format pages' further entries, a tile's work past its GEMV (``tile_entries``),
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

from __future__ import annotations

import dataclasses
import functools
import itertools
import sys
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from .. import settings, txn
from ..formats import slot
from ..formats.common import table_copies
from ..iron import Buffer, Lock, PacketFlow
from ..iron.device import Tile
from ..iron.types import array
from ..operators import cdo, paging
from ..operators.design import COLS
from ..overlay import OverlayDevice
from . import gemv
from .protocol import PG_BD, PG_CH, PG_PAGE_ID, PG_REQ_ID, PG_STATE, PG_STORE, PG_STORE_BYTES, PG_WAKE

if TYPE_CHECKING:
    from .design import DecodeOverlayOperator

# paged formats whose pages a memtile channel's free BDs hold: one channel for both core halves next to a dense design of 4
# slots (BDs 4 .. 23, two per format), a channel per core half in a design of 8 (BDs 10 .. 23, 34 .. 47)
PG_ONE_CHANNEL, PG_SPLIT = 10, 14
HELPER_BDS = 20  # (``pg_split``) the helpers' pages' BDs, the formats' and the others' (``helper_pages``): 28 .. 47, past an
# MoE design's memtile channels' BDs 24 .. 27 (4 and 8 slots; ``paging``'s store check refuses a BD the design configures)
QSA_STORE_PAGES = 3  # (``pg_store``) the helpers' page store's room for QSA's five pages, in pages of PG_ROOM
DOWN_STORE = 2048  # (``pg_store``) the page stores' room for the entries ``pga`` and ``pha`` of a down format's ``dacc``
PG_ROOM = 3968  # (bytes) a page's code as the store is sized for (``DOWN_STORE``: the pages that may hold more); an MoE design
# of 8 slots leaves its main core 3.9 .. 4.7 KB past the resident code
QSA_PAGES = ("IDX", "SCORE", "SEL", "GTH", "GUN")  # (QSA's pooled keys, scores, selection, the gather's outputs and units)


class OverlayPages:
    """The paged code of ``DecodeOverlayOperator`` (a mixin: the design's features and formats as its attributes)."""

    @property
    def route_page(self: DecodeOverlayOperator) -> bool:
        """(moe) Whether the routing is a page of the helper (after the paged formats' pages: their ids from 1): a rotated
        design's, whose helper holds the rotations (``rote`` ..), a states design's (the mixes, the residual stream), or a
        design of 8 slots' (the experts' accumulators and the strips of 8 slots)."""
        return self.moe and (self.rot or self.states or self.slots == 8) and bool(self.paged)

    def helper_feature_pages(self: DecodeOverlayOperator) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """The helper's pages past the paged formats', in the order of their ids (after the formats': ``helper_page``):
        (name, entries, the resident kernel that calls them). ROUTE (``route_page``); a residual stream's INK (the step,
        the partial sums, the coefficient sets) and MIX (the blends); a combine's HCC (``hcomb``, ``hinj``, ``hengh``:
        phases without tiles), the Engram's sums and gates ENG and QSA's five (``QSA_PAGES``), at 8 slots an hcd's state
        work HCD and an hcu's HCU (resident at 4 slots: ``hsstrip``); the model's (``model_pages``)."""
        p, task = self.pfx, f"{self.pfx}_htask"
        out: list[tuple[str, tuple[str, ...], str]]
        out = [("ROUTE", (f"{p}_pgr_route",), f"{p}_hbegin")] if self.route_page else []
        if self.ink:
            out += [("INK", (f"{p}_pgr_ink",), task), ("MIX", (f"{p}_pgr_mix",), task)]
        if self.hc:
            out += [("HCC", (f"{p}_pgr_hcc",), task), ("ENG", (f"{p}_pgr_eng",), task)]
            out += [(n, (f"{p}_pgr_{n.lower()}",), task) for n in QSA_PAGES if self.qsa]
            if self.slots == 8 and self.paged:
                out += [("HCD", (f"{p}_pgr_hcd", f"{p}_pgr_hcoef"), task), ("HCU", (f"{p}_pgr_hcu",), task)]
        return (*out, *self.model_pages)

    def helper_page(self: DecodeOverlayOperator, name: str) -> int:
        """The id of the helper's page ``name`` (``helper_feature_pages``), 0: none."""
        names = [n for n, _, _ in self.helper_feature_pages()]
        return len(self.pages) + 1 + names.index(name) if name in names else 0

    @property
    def ink_page(self: DecodeOverlayOperator) -> int:
        """(states) The id of the helper's INK page, MIX the next (``helper_feature_pages``), 0: none."""
        return self.helper_page("INK")

    @property
    def hc_page(self: DecodeOverlayOperator) -> int:
        """(hc) The id of the helper's HCC page, ENG and QSA's the next (``helper_feature_pages``), 0: none."""
        return self.helper_page("HCC")

    @property
    def hcs_page(self: DecodeOverlayOperator) -> int:
        """(hc, 8 slots) The id of the helper's HCD page, HCU the next (``helper_feature_pages``), 0: their work resident
        (``hsstrip``)."""
        return self.helper_page("HCD")

    @property
    def model_pages(self: DecodeOverlayOperator) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """The model's pages of the helper (name, entries, the resident kernel that calls them), the last of
        ``helper_feature_pages``."""
        return ()

    @property
    def model_page(self: DecodeOverlayOperator) -> int:
        """The id of the model's first page of the helper (``model_pages``), 0: none."""
        return self.helper_page(self.model_pages[0][0]) if self.model_pages else 0

    @functools.cached_property
    def tile_entries(self: DecodeOverlayOperator) -> tuple[dict[str, dict[tuple[str, ...], str]], ...]:
        """Per core half the format pages' entries past the GEMV's: kind -> page (its formats) -> its kernel. The main
        core's: "pgx" an expert down tile's collect (``xpages``; optional), "pga" a down tile's acc of slots 0 .. 3
        (``dpages``), "pgh" an hcu tile's placement (``pgh_pages``), "pgp" the B_PAIR blocks (``pg_pairs``); the helper's:
        "pgm" an hcu's mix (``pgm_pages``), "pha" a down tile's acc of slots 4 .. 7, "pgq" a gate / up group's epilogue
        (every format's: ``hqgu``)."""
        def of(kind: str, pages: Iterable[tuple[str, ...]]) -> dict[tuple[str, ...], str]:
            return {g: f"{self.pfx}_{kind}_{'_'.join(g).lower()}" for g in pages}

        downs = [g for g, _, _ in self.dpages]
        return ({"pgx": of("pgx", [(f,) for f in self.xpages]), "pga": of("pga", downs), "pgh": of("pgh", self.pgh_pages),
                 "pgp": {g: f"{self.pfx}_pgp_bfp16" for g in self.pages if self.pg_pairs and "BFP16" in g}},
                {"pgm": of("pgm", self.pgm_pages), "pha": of("pha", downs),
                 "pgq": of("pgq", self.pages if self.qtails and self.moe else ())})

    @functools.cached_property
    def entry_index(self: DecodeOverlayOperator) -> dict[str, int]:
        """The kinds of ``tile_entries`` -> their entry's index (the GEMV's: 0), one on every page that has the kind: the
        first where none of these pages has another. pgx's is its own on every page: ``collect`` takes a page with that
        entry for one that collects the tile."""
        out: dict[str, int] = {}
        for kinds in self.tile_entries:
            used: dict[int, set[tuple[str, ...]]] = {}
            for kind, entries in kinds.items():
                mine = set(self.pages if kind == "pgx" and entries else entries)
                if mine:
                    i = next(i for i in itertools.count(1) if not used.get(i, set()) & mine)
                    used[i] = used.get(i, set()) | mine
                    out[kind] = i
        return out

    @property
    def pg_words(self: DecodeOverlayOperator) -> int:
        """The pager's state words (``paging.PageSpec.words``): the page's id and as many entries as a page has."""
        return max(paging.STATE_WORDS, 2 + max(self.entry_index.values(), default=0))

    @property
    def pg_pairs(self: DecodeOverlayOperator) -> bool:
        """Whether ``slots``' B_PAIR blocks (an F32 matrix's: BFP16 tiles) are an entry of the BFP16 page
        (``pgp_bfp16``): an MoE design of 8 slots, its main core's program memory for the experts' epilogues."""
        return self.moe and self.ls == 8 and (self.wide or self.rg) and "BFP16" in self.paged

    @property
    def att_page(self: DecodeOverlayOperator) -> int:
        """The main core's page of the attention's gates (``mgate``'s and ``mrelay``'s work: phases without tiles; its id
        after the formats' pages), 0: resident. An MoE design of 8 slots: its main core's program memory for the experts'
        epilogues."""
        return len(self.pages) + 1 if self.gate and self.moe and self.slots == 8 and self.paged else 0

    @property
    def pgh_pages(self: DecodeOverlayOperator) -> tuple[tuple[str, ...], ...]:
        """(hc, 8 slots) The main core's format pages with an entry that places an hcu tile's rows into the hold
        buffer's ring (``pgh``, ``cend``): those of the hcu phases' formats (``hcu``)."""
        if not (self.hc and self.slots == 8 and self.paged):
            return ()
        hcu = set(self.hcu or self.paged)
        return tuple(g for g in self.pages if set(g) & hcu)

    @property
    def pgm_pages(self: DecodeOverlayOperator) -> tuple[tuple[str, ...], ...]:
        """(hc, 8 slots: ``hcs_page``) The helper's format pages with an entry that mixes an hcu's rows (``pgm``;
        ``hmix``, K_HTMIX): those of the hcu phases' formats (``hcu``)."""
        hcu = set(self.hcu or self.paged) if self.hcs_page else set()
        return tuple(g for g in self.pages if set(g) & hcu)

    @property
    def helper_pages(self: DecodeOverlayOperator) -> int:
        """(paged formats) The helper's pages past the formats' (``helper_feature_pages``)."""
        return len(self.helper_feature_pages())

    @property
    def pg_split(self: DecodeOverlayOperator) -> bool:
        """Whether each core half's pages have a dedicated memtile channel (``pg_channels``), their BDs in both halves of
        the memtile's BDs alike: a design of 8 slots, an MoE design of more than 4 paged formats, or of fewer whose
        pages, the helper's (hyper-connections' eight) among them, are more than PG_CH's BDs from PG_BD on."""
        n = len(self.pages)
        return self.slots >= 8 or (self.moe and (n > 4 or 2 * n + self.helper_pages > 48 - PG_BD))

    @property
    def pg_channels(self: DecodeOverlayOperator) -> tuple[int, int]:
        """The memtile MM2S channel of each core half's pages: PG_CH (odd: BDs 24-47) for up to 4 paged formats or an MoE
        design, else 4 (even: BDs 0-23; a dense design's memtile channels take BDs 0-3 and 24-39 of them); ``pg_split``: 4
        and 5."""
        if self.pg_split:
            return 4, 5
        ch = PG_CH if len(self.pages) <= 4 or self.moe else 4
        return ch, ch

    @property
    def pg_store(self: DecodeOverlayOperator) -> tuple[int, int, int]:
        """(first BD, store address, bytes) of the page store: PG_BD, PG_STORE, PG_STORE_BYTES for up to 4 paged
        formats; of more, a BD per format and core half up to the channel's last (``pg_channels``' parity: 47 or 23), and
        per format and core half its page's stream (control packets: 1.5 B per byte of code and data, the code at most
        ``PG_ROOM``) plus 6 KB per paged format with a gather table (its two 2 KB copies), the entries of an expert
        down's tiles (``DOWN_STORE``) and the helpers' pages past those (``helper_store_pages``, ``pg_halves``), the store
        ending at the memtile's end (``pg_split``: the first BD of the main cores' pages; the helpers' end at BD 47, their
        bytes the second half)."""
        n = len(self.pages)
        if n <= 4 and not self.tables and not self.pg_split:
            return PG_BD, PG_STORE, PG_STORE_BYTES
        if not self.pg_split and n > PG_ONE_CHANNEL:
            raise ValueError(f"{n} paged formats: a design of 4 slots holds the pages of {PG_ONE_CHANNEL} (its memtile "
                             f"channel's BDs; a design of 8 slots, a channel per core half: {PG_SPLIT})")
        page, m = self.pg_store_page, int(bool(self.att_page))  # (m: the main cores' pages past the formats')
        size = max(0xC000, 2 * page * (len(self.paged) + m)) + 0x3000 * len([f for f in self.tables if f in self.paged])
        size += self.helper_store_pages * page + DOWN_STORE * sum(not whole for _, _, whole in self.dpages)
        ch = self.pg_channels[0]
        assert self.pg_split or not m
        return 24 * (ch % 2) + 24 - (n + m if self.pg_split else 2 * n + self.helper_pages), 0x80000 - size, size

    @property
    def helper_store_pages(self: DecodeOverlayOperator) -> int:
        """(``pg_store``) The helpers' page store's room past the formats' pages, in pages of PG_ROOM: QSA's five
        pages' (``QSA_STORE_PAGES``), an hcd's and an hcu's and, one, a combine's and the Engram's (``hcs_page``), the
        model's (``model_pages``)."""
        return QSA_STORE_PAGES * int(self.qsa > 0) + 3 * int(bool(self.hcs_page)) + len(self.model_pages)

    @property
    def pg_store_page(self: DecodeOverlayOperator) -> int:
        """Bytes of a page's stream at most (``pg_store``), its state and wake words included."""
        return -(-(3 * PG_ROOM // 2 + 64) // 64) * 64

    def pg_halves(self: DecodeOverlayOperator) -> tuple[tuple[int, int, int, int], ...]:
        """Per page store (``pg_split``: per core half, the bytes halved: ``page_store`` splits them by the streams)
        (channel, first BD, store address, bytes)."""
        bd0, base, size = self.pg_store
        if not self.pg_split:
            return ((self.pg_channels[0], bd0, base, size),)
        qp = self.helper_store_pages * self.pg_store_page  # (the helpers' pages past the formats')
        n, main = len(self.pages), (size - qp) // 2
        return ((4, bd0, base, main), (5, 48 - n - self.helper_pages, base + main, size - main))

    def _page_spec(self: DecodeOverlayOperator) -> paging.PageSpec:
        """The pager of the paged formats (main core: half 0, helper: half 1)."""
        (h0, c0), (h1, c1) = (paging.request(stream_id=i, channel=ch) for i, ch in zip(PG_REQ_ID, self.pg_channels))
        bd0 = self.pg_store[0]
        bd1 = self.pg_halves()[1][1] if self.pg_split else bd0 + len(self.pages)
        return paging.PageSpec(state=0x70000 + PG_STATE, wake=PG_WAKE, hdr=(h0, h1), bd0=(bd0, bd1), ctl=(c0, c1),
                               check=self.page_check, words=self.pg_words)

    @property
    def page_check(self: DecodeOverlayOperator) -> bool:
        """(``ARTLITE_PAGE_CHECK``) The main and helper cores check their calls of page entries (``paging.PageSpec``)."""
        return bool(self.paged) and settings.PAGE_CHECK.get()

    def page_store(self: DecodeOverlayOperator) -> tuple[paging.Store, ...] | None:
        """The compiled design's page stores (the paged formats' pages of the main cores, then of the helpers; ``pg_split``:
        a store per core half), checked against the design's configuration; None without paged formats."""
        if not self.paged:
            return None
        build = self.program.build
        fp = f"{self.pfx}m"

        def pager(h: int, row: int, stack: int) -> paging.Pager:
            pages = gemv.page_entries(fp, self.pages, h)
            calls = {f"{fp}_mmv": tuple(e for es in pages.values() for e in es)}

            def called(caller: str, entries: Iterable[str]) -> None:
                calls[f"{self.pfx}_{caller}"] = (*calls.get(f"{self.pfx}_{caller}", ()), *entries)

            kinds = self.tile_entries[h]
            at = {g: {self.entry_index[kind]: entries[g] for kind, entries in kinds.items() if g in entries}
                  for g in self.pages}
            for g, more in at.items():
                pages[gemv.page_name(g)] += tuple(more.get(i, "") for i in range(1, max(more, default=0) + 1))
            for kind, entries in kinds.items():  # (each entry's callers, while the page of the tile's format is in)
                for caller in {"pgx": ("collect",), "pga": ("acc4",), "pgh": ("cend",),
                               "pgp": ("slots",), "pgm": ("hmix", "hbegin"), "pha": ("htask",), "pgq": ("htask",)}[kind]:
                    if entries:
                        called(caller, entries.values())
            for name, entries, caller in self.helper_feature_pages() if h == 1 else ():
                pages[name] = entries
                calls[caller] = (*calls.get(caller, ()), *entries)
            if h == 0 and self.att_page:  # (the attention's gates: the main core's page after the formats')
                pages["ATT"] = (f"{self.pfx}_pgr_mgate", f"{self.pfx}_pgr_mrelay")
                called("mgate", pages["ATT"][:1])
                called("mrelay", pages["ATT"][1:])
            roots = [f"{self.pfx}_htask", *[f"{self.pfx}_hmix"] * bool(self.hcs_page),
                     *dict.fromkeys(c for _, _, c in self.model_pages)] if h == 1 else \
                [f"{self.pfx}_tile", *[f"{self.pfx}_collect"] * bool(self.xpages or self.pgh_pages),
                 *[f"{self.pfx}_acc4"] * bool(self.dpages),
                 *[f"{self.pfx}_mgate", f"{self.pfx}_mrelay"] * bool(self.att_page)]
            return paging.link(build, pages=pages, pager=f"{fp}_pg_request", calls=calls, roots=tuple(roots), stack=stack,
                               cores=[(c, row) for c in range(COLS)], state=PG_STATE, wake=PG_WAKE,
                               stream_id=PG_PAGE_ID[h], optional=tuple(kinds.get("pgx", {}).values()),
                               check=self.page_check, words=self.pg_words)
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
        values = cdo.values(build.pdi())
        for store in stores:
            store.check(values, range(COLS))
        return stores

    def page_prologue(self: DecodeOverlayOperator, stores: tuple[paging.Store, ...]) -> np.ndarray:
        """The transaction that makes the pages loadable: the stores and their BDs in every memtile, every paging core's
        state words cleared (a configuration rewrites the slot's start with the startup code)."""
        t = txn.Txn()
        for store in stores:
            store.load(t, range(COLS))
        self.clear_states(t, (self.MAIN_ROW, self.HELPER_ROW))
        return t.words()

    def clear_states(self: DecodeOverlayOperator, t: txn.Txn, rows: tuple[int, ...]) -> None:
        """The paging cores' state words cleared in every column (``page_check``: the main and helper cores' trap words
        too)."""
        for c in range(COLS):
            for row in rows:
                t.write32(txn.tile_address(c, row, PG_STATE), 0)
                if self.page_check and row in (self.MAIN_ROW, self.HELPER_ROW):
                    t.write32(txn.tile_address(c, row, PG_STATE + 4 * self.pg_words), 0)

    def load_pages(self: DecodeOverlayOperator, dev: OverlayDevice) -> None:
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

    def _page_parts(self: DecodeOverlayOperator) -> tuple[dict[int, list[Buffer]], dict[int, list[Buffer]], list[Lock],
                                                          list[PacketFlow]]:
        """(paged formats) Per column the main core's state words and the column's page store, the helper's state words
        (placed buffers), the cores' wake locks and their page and request flows."""
        P, mr, hr = self.PREFIX, self.MAIN_ROW, self.HELPER_ROW
        pg_main, pg_help, locks, flows = {}, {}, [], []
        st_ty = array((self.pg_words + self.page_check,), np.int32)  # (``page_check``: the trap)
        for c in range(COLS) if self.paged else ():
            mem, main, helper = Tile(c, 1), Tile(c, mr), Tile(c, hr)
            store = Buffer(array((self.pg_store[2] // 4,), np.int32), tile=mem, name=f"{P}_pgstore{c}",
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
