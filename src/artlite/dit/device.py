"""The DiT overlay on the NPU (``DitDevice``): its hardware context, DDR images (``vision.images.ImageStore``), the
GEMMs' commands and weight images, and dispatches of ``seq.DitSeq`` programs (``Dispatch``)."""

from __future__ import annotations

import numpy as np

from ..operators.design import COLS, ROWS
from ..overlay import OverlayDevice, Transaction
from ..vision.images import ImageStore
from ..vision.weights.jobs import job_arrays, pack_arrays
from . import design as D
from . import gemm as G
from .seq import DitSeq, ShimTask


class DitDevice(ImageStore):
    """The compiled design and its DDR images by name."""

    def __init__(self, design: D.DitDesign | None = None):
        self.design = design or D.DitDesign()
        super().__init__(OverlayDevice(self.design))
        self.alloc("_nop", D.Q)
        self.write("_nop", G.nop())

    def commands(self, name: str, g: G.Gemm) -> dict[tuple[int, int], int]:
        """The GEMM's command slots (per tile bands and first junk count) in image ``name``: their device addresses."""
        keys = sorted({(s.nbr, j) for s in g.strips for j in (0, 1)})
        self.alloc(name, len(keys) * D.Q)
        for i, (nbr, j) in enumerate(keys):
            self.write(name, g.command(nbr, j), i * D.Q)
        return {k: self.address(name, i * D.Q) for i, k in enumerate(keys)}

    def weights(self, name: str, g: G.Gemm, w: object, *, threads: int = 0) -> list[int]:
        """W (N, K) packed into the core rows' weight images ``name``_r (headers zero): their device addresses."""
        for r in range(ROWS):
            self.alloc(f"{name}_{r}", g.w_bytes())
        jobs = g.jobs(w, [(f"{name}_{r}", 0) for r in range(ROWS)])
        pack_arrays(job_arrays(jobs, self.span), self.dev.view, threads=threads)
        return [self.address(f"{name}_{r}") for r in range(ROWS)]

    def headers(self, name: str, g: G.Gemm, *, bias: np.ndarray | None = None, gate: np.ndarray | None = None,
                fac: np.ndarray | None = None) -> None:
        """The weight images' pass headers: per output channel bias, gate, factors (N each, or None: zeros)."""
        assert g.hdr
        for r in range(ROWS):
            for p in range(g.npass):
                ch = slice((r * g.npass + p) * D.PASS, (r * g.npass + p + 1) * D.PASS)
                vecs = (None if v is None else np.asarray(v)[ch] for v in (bias, gate, fac))
                self.write(f"{name}_{r}", G.header(*vecs), p * (1 + g.nkt) * D.Q)

    def seq(self, *, nr: int = 2, tile_writes: tuple = ()) -> Dispatch:
        """A dispatch (nr: its output rings' chunks: ``gemm.Gemm.max_nr`` of its GEMMs)."""
        return Dispatch(self, nr=nr, tile_writes=tile_writes)

    def run(self, tr: Transaction) -> None:
        self.dev.dispatch(tr)


class Dispatch:
    """A dispatch under construction: GEMMs (``gemm``) into one transaction, the cores' A / B parity across them, a NOP
    command at the end where it is odd (every dispatch starts and ends even)."""

    def __init__(self, npu: DitDevice, *, nr: int = 2, tile_writes: tuple = ()):
        self.npu, self.s, self.par = npu, DitSeq(nr=nr, tile_writes=tile_writes), [0]

    def gemm(self, g: G.Gemm, **addrs: object) -> None:
        g.issue(self.s, par=self.par, **addrs)

    def transaction(self) -> Transaction:
        if self.par[0]:
            for r in range(ROWS):
                self.s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": self.npu.address("_nop"), "nbytes": D.Q}]))
                for c in range(COLS):
                    self.s.core(c, r, b=1)
            self.par[0] = 0
        return Transaction(self.npu.dev, self.s.finish())


__all__ = ["Dispatch", "DitDevice"]
