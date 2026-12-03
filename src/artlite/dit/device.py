"""The DiT overlay on the NPU (``DitDevice``): its hardware context, DDR images (``vision.images.ImageStore``), the
command kinds' pages (``paging``: an image of two B slots each, the same for every core), the GEMMs' and attentions'
commands, the weight images, and dispatches of ``seq.DitSeq`` programs (``Dispatch``)."""

from __future__ import annotations

import os

import numpy as np

from ..operators import paging
from ..operators.design import COLS, ROWS
from ..overlay import OverlayDevice, Transaction
from ..vision.images import ImageStore
from ..vision.weights.jobs import job_arrays, pack_arrays
from . import attn as A
from . import core as K
from . import design as D
from . import gemm as G
from .seq import DitSeq, ShimTask, Task


def pages(work_dir: str) -> paging.Pager:
    """The pages (``core.PAGES``: each enters ``dit_ext_<name>``, which the main loop ``dit_run`` calls) of the compiled
    design in ``work_dir``, the same on every core."""
    p, names = K.P, tuple(K.PAGES.values())
    return paging.link(work_dir, pages={n: (f"{p}_ext_{n}",) for n in names}, pager=f"{p}_pg_self",
                       calls={f"{p}_run": tuple(f"{p}_ext_{n}" for n in names)}, roots=(f"{p}_main",),
                       stack=D.STACK, cores=[(c, r + 2) for c in range(COLS) for r in range(ROWS)],
                       state=D.L1["ext"], wake=D.L_WAKE)


class DitDevice(ImageStore):
    """The compiled design, its DDR images by name, the pages' images (``pages``: their device addresses by name)."""

    def __init__(self, design: D.DitDesign | None = None) -> None:
        self.design = design or D.DitDesign()
        super().__init__(OverlayDevice(self.design))
        self.pager = pages(os.path.dirname(self.dev._prog.insts_path))
        self.pages = {}
        for name in K.PAGES.values():
            self.alloc(f"_page_{name}", 2 * D.Q)
            self.write(f"_page_{name}", self.pager.slots(name, words=D.Q // 8, n=4))
            self.pages[name] = self.address(f"_page_{name}")
        for junk in (0, 1):
            self.alloc(f"_nop{junk}", D.Q)
            self.write(f"_nop{junk}", G.nop(junk))

    def commands(self, name: str, g: G.Gemm) -> dict[tuple[int, int, int], int]:
        """The GEMM's command slots (``gemm.Gemm.cmd_keys``) in image ``name``: their device addresses."""
        keys = g.cmd_keys()
        self.alloc(name, len(keys) * D.Q)
        for i, key in enumerate(keys):
            self.write(name, g.command(key), i * D.Q)
        return {k: self.address(name, i * D.Q) for i, k in enumerate(keys)}

    def attn_commands(self, name: str, a: A.Attn) -> dict[int, int]:
        """The attention's command slots (role 0, 1: ``attn.Attn.command``) in image ``name``: their device addresses."""
        self.alloc(name, 2 * D.Q)
        for role in (0, 1):
            self.write(name, a.command(role), role * D.Q)
        return {role: self.address(name, role * D.Q) for role in (0, 1)}

    def weights(self, name: str, g: G.Gemm, w: object, *, threads: int = 0) -> list[int]:
        """W (N, K) packed into the core rows' weight images ``name``_r (headers zero): their device addresses."""
        for r in range(ROWS):
            self.alloc(f"{name}_{r}", g.w_bytes())
        jobs = g.jobs(w, [(f"{name}_{r}", 0) for r in range(ROWS)])
        pack_arrays(job_arrays(jobs, self.span), self.dev.view, threads=threads)
        return [self.address(f"{name}_{r}") for r in range(ROWS)]

    def headers(self, name: str, g: G.Gemm, *, bias: np.ndarray | None = None, gate: np.ndarray | None = None,
                fac: np.ndarray | None = None, v: np.ndarray | None = None) -> None:
        """The weight images' pass headers: per output channel (W's row) bias, gate, factors and the norm's v (N each,
        or None: zeros); the bytes the cores read (``gemm.HDR_BYTES``)."""
        assert g.hdr
        for r in range(ROWS):
            rows = g.weight_rows(r).reshape(g.npass, -1)[:, :g.pc]
            for p in range(g.npass):
                vecs = (None if x is None else np.asarray(x)[rows[p]] for x in (bias, gate, fac, v))
                self.write(f"{name}_{r}", G.header(*vecs)[:G.HDR_BYTES], p * (1 + g.nbs) * D.Q)

    def qkv_headers(self, name: str, g: G.Gemm, *, q_norm: np.ndarray, k_norm: np.ndarray,
                    c: np.ndarray | None = None, v: np.ndarray | None = None) -> None:
        """An Out.QKV GEMM's pass headers (``gemm.qkv_header``): Q's passes q_norm and the scores' scale, K's k_norm
        and their head's mean key c (H, 128: K smoothing; None: zeros), V's none; each the norm's v of its rows (N; a
        norm GEMM). q_norm, k_norm: a head's 128 weights."""
        scale = np.log2(np.e) / np.sqrt(D.PASS)
        for r in range(ROWS):
            rows = g.weight_rows(r).reshape(g.npass, D.PASS)
            for p in range(g.npass):
                kind, head = g.pass_head(r, p)
                vp = None if v is None else np.asarray(v)[rows[p]]
                h = (G.qkv_header(q_norm, K.QKV_Q, scale, v=vp),
                     G.qkv_header(k_norm, K.QKV_K, c=None if c is None else c[head], v=vp),
                     G.qkv_header(None, K.QKV_V, v=vp))[kind]
                self.write(f"{name}_{r}", h[:G.HDR_BYTES], p * (1 + g.nbs) * D.Q)

    def seq(self, *, nr: int = 2, tile_writes: tuple = ()) -> Dispatch:
        """A dispatch (nr: its output rings' chunks: ``gemm.Gemm.max_nr`` of its GEMMs)."""
        return Dispatch(self, nr=nr, tile_writes=tile_writes)

    def run(self, tr: Transaction) -> None:
        self.dev.dispatch(tr)


class Dispatch:
    """A dispatch under construction: GEMMs (``gemm``) and attentions (``attn``) into one transaction, each after its
    kind's page where the cores hold another one (B slots 0 and 1: a NOP first where the B slots so far are odd; a
    dispatch starts knowing no page: another hardware context may have run since the last one), the cores' A / B parity
    across them; NOP commands at the end so that the cores' A objects and B slots are even: every dispatch starts at
    slot 0 of both, also after a configuration (another context's run) restarts the cores and their chains."""

    def __init__(self, npu: DitDevice, *, nr: int = 2, tile_writes: tuple = ()) -> None:
        self.npu, self.s, self.par = npu, DitSeq(nr=nr, tile_writes=tile_writes), [0]
        self.page: str | None = None

    def _slots(self) -> tuple[int, int]:
        """The cores' A objects and B slots so far, mod 2."""
        f = self.s.flows
        return f["core", 0, 0, "a"] // D.A_OBJ % 2, f["core", 0, 0, "b"] // D.Q % 2

    def _b(self, address: int, nbytes: int) -> None:
        for r in range(ROWS):
            self.s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": address, "nbytes": nbytes}]))

    def _nop(self, junk: int) -> None:
        """A NOP command (``junk``: an A object taken and given back)."""
        self._b(self.npu.address(f"_nop{junk}"), D.Q)
        for c in range(COLS):
            for r in range(ROWS):
                self.s.core(c, r, a=junk, b=1)
                if junk:
                    self.s.mem(c, 1, r, Task([{"addr": 0, "nwords": D.A_OBJ // 4}]))
        self.par[0] = (self.par[0] + junk - 1) % 2

    def _page(self, kind: int) -> None:
        name = K.PAGES[kind]
        if self.page == name:
            return
        if self._slots()[1]:
            self._nop(0)
        self._b(self.npu.pages[name], 2 * D.Q)
        for c in range(COLS):
            for r in range(ROWS):
                self.s.core(c, r, b=2)
        self.page = name

    def gemm(self, g: G.Gemm, **addrs: object) -> None:
        self._page(g.kind)
        g.issue(self.s, par=self.par, **addrs)

    def attn(self, a: A.Attn, **addrs: object) -> None:
        self._page(K.K_ATTN)
        a.issue(self.s, par=self.par, **addrs)

    def words(self) -> np.ndarray:
        """The transaction's words (``seq.DitSeq.finish``), after the closing NOPs."""
        a, b = self._slots()
        assert (a - b) % 2 == self.par[0]
        for junk in ([a] if b else [1, 0] if a else []):
            self._nop(junk)
        return self.s.finish()

    def transaction(self) -> Transaction:
        return Transaction(self.npu.dev, self.words())


__all__ = ["Dispatch", "DitDevice"]
