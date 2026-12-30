"""The decode design of the attention models (``AttentionDecodeOperator``): the shared decode overlay (``decode.design``)
with the attention cores (``decode.attn``) on row ``ATTN_ROW`` of every column: ``Llama``, ``Gemma 4``, ``LFM3`` and
``Flint``'s operators add their GEMV options, the cores come from here. A model's ``attn`` (None: without the cores) fixes
the chain (``CHAIN`` columns per KV head) and the cache objects (``tile_bytes``). An MoE design (Flint) holds acc (the
experts' sums, ``decode.design``'s "MoE") in the attention workspace past its persistent words (``ACC_AT``: from ``y`` on,
scratch that the attention core writes before it reads it in each sub-step, idle in the MoE phases).

A model whose attention cores' kernels exceed their program memory (``PAGES``: LFM3's chain of 2 with two kinds, the gate
and the conv; Flint's chain of 2 with two kinds, 32 query rows and the sinks) runs them as code pages (``operators.paging``,
the memtile transport; ``decode.attn.page_entries``): page 1 prepares a sub-step's queries (~3 KB), page 2 runs it over the
cache (~11 KB; LFM3's page 3 the conv); each attention sub-step loads pages 1 and 2 (~1.3 + 4.5 us). Their store is in
each memtile (``PG_STORE``, channel ``PG_CH``'s BDs from ``PG_BD``), loaded before a dispatch whenever stale
(``page_store``, ``page_prologue``). Paged formats beside them (Inkling's: its MoE's formats and kernels exceed the main
and helper cores' memory) page on memtile channel 4 instead (``pg_channels``: the even half's top BDs, a store below the
attention's)."""


import numpy as np
from aie.ir import Module
from aie.iron import Buffer, Lock, ObjectFifo, Worker
from aie.iron.device import Tile

from .. import txn
from ..operators import cdo, paging
from ..operators.design import COLS
from . import counts
from .attn import ATT, TOKEN_ATT, Attn, page_calls, page_entries
from .design import DecodeOverlayOperator, _Streams
from .pages import PG_ROOM
from .protocol import PG_BD, PG_CH, PG_STATE, PG_STORE, PG_STORE_BYTES, PG_WAKE, SLOTS

OP_PAGE_ID, OP_REQ_ID = 5, 6  # the attention cores' pages' and requests' stream ids (``PAGES``)
PG_BDS_MAX = 24 - 8  # the formats' pages' BDs beside them: the even half's, less the A and X FIFOs' at its bottom


class AttentionDecodeOperator(DecodeOverlayOperator):
    """The decode overlay with attention cores. ``attn``: their shapes (None: without); the rest: ``DecodeOverlayOperator``'s
    options. A model's operator sets ``PREFIX`` and ``CHAIN`` and passes its design options to ``super().__init__``."""

    META_KINDS = (ATT, TOKEN_ATT)  # (the attention cores')
    CHAIN: int  # (columns per KV head; this and the next: a model's class, or its instance by ``attn``)
    ATTN_STACK = 3072
    ATTN_ROW = 5
    ATTN_A_DEPTH = 1  # (the attention cores' cache objects in L1: 2: one arrives while the core works on the other)
    PAGES: bool = False  # (the attention cores' program as code pages: module docstring)

    def __init__(self, *, attn: Attn | None, tile_bytes: int, **design: object):
        assert attn is None or (attn.a_bytes == tile_bytes and attn.chain == self.CHAIN)
        self.attn = attn
        if attn is not None:
            attn.a_depth = self.ATTN_A_DEPTH
            if self.PAGES:
                hdr, ctl = paging.request(stream_id=OP_REQ_ID, channel=PG_CH)
                attn.pages = paging.PageSpec(state=0x70000 + PG_STATE, wake=PG_WAKE, hdr=(hdr,), bd0=(PG_BD,), ctl=(ctl,))
        super().__init__(tile_bytes=tile_bytes, **design)
        assert not self.moe or (attn is not None and attn.moe), "an MoE design: its attention cores pass the MoE layers"
        if self.paged and self.attn_pages:
            assert not self.pg_split, "paged formats beside the attention's: one channel"
            if self.pg_bds > PG_BDS_MAX:
                raise NotImplementedError(f"{len(self.pages)} code pages of tile formats ({', '.join(self.paged)}): with its "
                                          f"attention paged too, a design holds {(PG_BDS_MAX - self.helper_pages) // 2}")

    @property
    def attn_pages(self) -> bool:
        """Whether the attention cores' code is pages (``PAGES``)."""
        return self.attn is not None and self.PAGES

    @property
    def pg_split(self) -> bool:
        """(beside the attention cores' pages, a design of 4 slots: the formats' one store, on channel 4, at the top of
        the even half's BDs, however many, ``pg_store``: Inkling's UD-Q4_K_M takes five)"""
        return self.slots == 8 if self.attn_pages and self.paged else super().pg_split

    @property
    def pg_channels(self) -> tuple[int, int]:
        """(beside the attention cores' pages on PG_CH: the formats' on channel 4, module docstring)"""
        return (4, 4) if self.attn_pages and self.paged else super().pg_channels

    @property
    def pg_store(self) -> tuple[int, int, int]:
        """(beside the attention cores' pages: the even half's top BDs, a BD per page and core half; the store below the
        attention's, sized by the formats: a shared page's code at most theirs)"""
        if not (self.attn_pages and self.paged):
            return super().pg_store
        n = self.pg_bds
        page = -(-(3 * PG_ROOM // 2 + 64) // 64) * 64  # (a page's stream: ``DecodeOverlayOperator.pg_store``)
        streams = n + 2 * (len(self.paged) - len(self.pages))
        size = max(PG_STORE_BYTES, page * streams) + 0x3000 * len([f for f in self.tables if f in self.paged])
        return 24 - n, PG_STORE - size, size

    @property
    def mt_top(self) -> int:
        """(the attention cores' pages: their store at PG_STORE, the formats' below it, ``pg_store``)"""
        return min(super().mt_top, PG_STORE) if self.attn_pages else super().mt_top

    @property
    def pg_bds(self) -> int:
        """(paged formats) Their pages' BDs: a page's per core half, the helper's other pages (``helper_pages``)."""
        return 2 * len(self.pages) + self.helper_pages

    def get_mlir_artifact(self) -> Module:
        self._aws = {}  # (made per program: ``_aws_of``)
        return super().get_mlir_artifact()

    def _aws_of(self, c: int) -> Buffer:
        """Column c's attention workspace (an MoE design's main core holds its acc there: ``_acc``)."""
        if c not in self._aws:
            n = self.attn.workspace()["size"] // 4
            self._aws[c] = Buffer(np.ndarray[(n,), np.dtype[np.int32]], name=f"{self.PREFIX}_aws{c}",
                                  initial_value=np.zeros(n, np.int32), tile=Tile(c, self.ATTN_ROW))
        return self._aws[c]

    @property
    def ACC_AT(self) -> int:
        """(moe) acc in the attention workspace from y on (module docstring)."""
        if not self.moe:
            return 0
        aw = self.attn.workspace()
        assert aw["y"] + (SLOTS * self.hidden + 32) * 4 <= aw["size"], aw
        return aw["y"]

    def _acc_type(self) -> type:
        return np.ndarray[(self.attn.workspace()["size"] // 4,), np.dtype[np.int32]]

    def _acc(self, c: int) -> Buffer:
        return self._aws_of(c)

    @property
    def attn_skip(self) -> counts.PhaseSkip:
        """How the attention core skips the main core's phases (an ink design's: its F_STATES and F_INK phases too)."""
        return self.phase_skip(states=self.attn.states)

    def _extra_src(self, p: str) -> str:
        if self.attn is None:
            return ""
        return self.attn.render(p, skip=self.attn_skip)

    def _x_payloads(self, p: str) -> tuple[str, tuple[str, ...]]:
        types, members = super()._x_payloads(p)
        if self.attn is None:
            return types, members
        at, am = self.attn.x_payloads(p)
        return types + at, members + am

    @property
    def d_cols(self) -> list[int]:
        return list(range(COLS)) if self.attn is not None else []

    def _core_buffers(self) -> dict[int, list] | None:
        """Per column the buffers of the attention core that its kernels reach through their addresses (``Attn.workers(
        extra=)``; ``PAGES``: the pager's state words and wake lock per core, its store and routes per column)."""
        if self.attn is None or not self.PAGES:
            return None
        extra = {}
        P, st_ty = self.PREFIX, np.ndarray[(paging.STATE_WORDS,), np.dtype[np.int32]]
        for c in range(COLS):
            mem, core = Tile(c, 1), Tile(c, self.ATTN_ROW)
            store = Buffer(np.ndarray[(PG_STORE_BYTES // 4,), np.dtype[np.int32]], tile=mem, name=f"{P}_apgstore{c}",
                           address=PG_STORE)
            extra[c] = [Buffer(st_ty, tile=core, name=f"{P}_pgst{c}", address=PG_STATE), store]
            self._locks.append(Lock(core, lock_id=PG_WAKE, init=0, name=f"{P}_pgw{c}"))
            self._flows += [paging.page_flow(mem, core, channel=PG_CH, stream_id=OP_PAGE_ID),
                            paging.request_flow(core, mem, stream_id=OP_REQ_ID)]
        return extra

    def page_store(self) -> tuple[paging.Store, ...] | None:
        """(``PAGES``) The compiled design's page stores, per place in a KV head's chain (the columns of one place have one
        control code, whose size moves the resident code: even columns, odd columns), checked against the design's
        configuration."""
        if self.attn is None or not self.PAGES:
            return super().page_store()
        formats = super().page_store() or ()  # (paged formats beside them: channel 4's store)
        build = self.program.build
        values = cdo.values(build.pdi())
        p = self.pfx
        calls = page_calls(p, self.attn)
        stubs = tuple(calls)
        stores = []
        for j in range(self.attn.chain):
            cols = range(j, COLS, self.attn.chain)
            pg = paging.link(build, pages=page_entries(p, self.attn.conv is not None), pager=f"{p}_pg_request", calls=calls,
                             roots=(f"{p}_abegin", f"{p}_anb", *stubs), stack=self.ATTN_STACK,
                             cores=[(c, self.ATTN_ROW) for c in cols], state=PG_STATE, wake=PG_WAKE,
                             stream_id=OP_PAGE_ID)
            store = paging.Store(base=PG_STORE, size=PG_STORE_BYTES, channel=PG_CH, bd0=PG_BD, pagers=(pg,))
            store.check(values, cols)
            stores.append(store)
        return (*stores, *formats)

    def page_prologue(self, stores: tuple[paging.Store, ...]) -> np.ndarray:
        """(``PAGES``) The transaction that makes the pages loadable: each chain place's store and its BDs in its
        columns' memtiles, the attention cores' state words cleared (a configuration rewrites the slot's start with the
        startup code)."""
        if self.attn is None or not self.PAGES:
            return super().page_prologue(stores)
        t = txn.Txn()
        chain = self.attn.chain
        for j, store in enumerate(stores[:chain]):
            store.load(t, range(j, COLS, chain))
        for store in stores[chain:]:  # (the paged formats' stores)
            store.load(t, range(COLS))
        self.clear_states(t, (self.ATTN_ROW, *((self.MAIN_ROW, self.HELPER_ROW) if self.paged else ())))
        return t.words()

    def _extra_workers(self, s: _Streams) -> tuple[list[Worker], list[tuple[int, ObjectFifo]]]:
        if self.attn is None:
            return [], []
        return self.attn.workers(s, prefix=self.PREFIX, row=self.ATTN_ROW, stack=self.ATTN_STACK,
                                 extra=self._core_buffers(),
                                 aws=[self._aws_of(c) for c in range(COLS)] if self.moe else None)
