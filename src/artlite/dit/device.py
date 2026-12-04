"""The DiT overlay on the NPU (``DitDevice``): its hardware context, DDR images (``vision.images.ImageStore``), the
command kinds' pages (``paging``: an image of two B slots each, the same for every core), the GEMMs' and attentions'
commands, the weight images, and dispatches of ``seq.DitSeq`` programs (``Dispatch``)."""

from __future__ import annotations

import os

import numpy as np

from ..operators import paging
from ..operators.design import COLS, ROWS
from ..overlay import OverlayDevice, Streamed, Transaction
from ..vision.images import ImageStore
from ..vision.weights.jobs import job_arrays, pack_arrays
from . import attn as A
from . import conv as C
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

    def vattn_commands(self, name: str, a: A.VAttn) -> dict[int, int]:
        """The VAE attention's command slots (role 0, 1) in image ``name``: their device addresses."""
        self.alloc(name, 2 * D.Q)
        for role in (0, 1):
            self.write(name, a.command(role), role * D.Q)
        return {role: self.address(name, role * D.Q) for role in (0, 1)}

    def conv_commands(self, name: str, c: C.Conv, vec: np.ndarray | None) -> tuple[list[int], list[int]]:
        """The convolution's command and header slots per core row (``conv.Conv.command`` / ``header``: vec the bias, a
        group norm's (gamma, beta)) in image ``name``: their device addresses."""
        self.alloc(name, 2 * ROWS * D.Q)
        for r in range(ROWS):
            self.write(name, c.command(r), 2 * r * D.Q)
            self.write(name, c.header(r, vec), (2 * r + 1) * D.Q)
        return ([self.address(name, 2 * r * D.Q) for r in range(ROWS)],
                [self.address(name, (2 * r + 1) * D.Q) for r in range(ROWS)])

    def conv_weights(self, name: str, c: C.Conv, w: object, *, wx: object = None, threads: int = 0) -> list[int]:
        """W (cout, cin, k, k) (and the shortcut's Wx) packed into the slices' weight images ``name``_i: their device
        addresses."""
        for i in range(c.s):
            self.alloc(f"{name}_{i}", c.w_bytes())
        jobs = c.jobs(w, [(f"{name}_{i}", 0) for i in range(c.s)], wx=wx)
        pack_arrays(job_arrays(jobs, self.span), self.dev.view, threads=threads)
        return [self.address(f"{name}_{i}") for i in range(c.s)]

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
        self.write_headers(name, g, G.header_slots(g, bias=bias, gate=gate, fac=fac, v=v))

    def qkv_headers(self, name: str, g: G.Gemm, *, q_norm: np.ndarray, k_norm: np.ndarray,
                    c: np.ndarray | None = None, v: np.ndarray | None = None) -> None:
        """An Out.QKV GEMM's pass headers (``gemm.qkv_slots``)."""
        self.write_headers(name, g, G.qkv_slots(g, q_norm=q_norm, k_norm=k_norm, c=c, v=v))

    def write_headers(self, name: str, g: G.Gemm, block: np.ndarray) -> None:
        """The header slots ``block`` (``gemm.header_slots``: (ROWS, passes, ``gemm.HDR_BYTES``)) into the weight images
        ``name``_r, only their bytes flushed (a step rewrites the headers of weight images of megabytes)."""
        assert g.hdr and block.shape == (ROWS, g.npass, G.HDR_BYTES), block.shape
        stride = (1 + g.nbs) * D.Q
        lines = (np.arange(g.npass, dtype=np.int64)[:, None] * stride + np.arange(0, G.HDR_BYTES, 64)).ravel()
        for r in range(ROWS):
            self.view(f"{name}_{r}")[:g.npass * stride].reshape(g.npass, stride)[:, :G.HDR_BYTES] = block[r]
            self.flush_lines(f"{name}_{r}", lines)

    def seq(self, *, nr: int = 2, tile_writes: tuple = ()) -> Dispatch:
        """A dispatch (nr: its output rings' chunks: ``gemm.Gemm.max_nr`` of its GEMMs)."""
        return Dispatch(self, nr=nr, tile_writes=tile_writes)

    def run(self, tr: Transaction | Streamed) -> None:
        self.dev.dispatch(tr)

    def submit(self, tr: Transaction | Streamed) -> None:
        """Start a dispatch and return (``wait``: its end; the host prepares the next meanwhile)."""
        self.dev.submit(tr)

    def wait(self) -> None:
        self.dev.wait()

    def settle(self) -> None:
        """Wait for a submitted dispatch, if any: an exception (Ctrl-C between dispatches) never leaves one running
        while the process unwinds."""
        if self.dev.running:
            self.dev.wait()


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

    def vattn(self, a: A.VAttn, **addrs: object) -> None:
        """The VAE decoder's attention (``attn.VAttn.issue``)."""
        self._page(K.K_VATT)
        a.issue(self.s, **addrs)
        na, nb = a.ab()
        self.par[0] = (self.par[0] + na - nb) % 2

    def conv(self, c: C.Conv, **addrs: object) -> None:
        """A convolution or a group norm (``conv.Conv.issue``)."""
        self._page(c.kind)
        c.issue(self.s, **addrs)
        na, nb = c.ab()
        self.par[0] = (self.par[0] + na - nb) % 2

    def words(self) -> np.ndarray:
        """The transaction's words (``seq.DitSeq.finish``), after the closing NOPs."""
        a, b = self._slots()
        assert (a - b) % 2 == self.par[0]
        for junk in ([a] if b else [1, 0] if a else []):
            self._nop(junk)
        return self.s.finish()

    def transaction(self) -> Transaction | Streamed:
        """The transaction in a buffer of its own, or its words streamed (``OverlayDevice.transaction``)."""
        return self.npu.dev.transaction(self.words())


__all__ = ["Dispatch", "DitDevice"]
