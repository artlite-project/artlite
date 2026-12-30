"""The vision overlay on the NPU (``VisionDevice``): its hardware context, DDR images (``images``), the roles' pages
(``paging``: one image of two B slots per role, the same for every core), and dispatches of ``seq.Seq`` programs."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future

import numpy as np

from ..build_dir import Build
from ..operators import paging
from ..overlay import OverlayDevice, Transaction
from . import core as K
from . import design as D
from .array import link_pages
from .images import ImageStore
from .roles import ROLES, SPECS
from .seq import Seq


def role_pages(build: Build) -> paging.Pager:
    """The roles' pages (``roles.SPECS``: entries ``vision_ext_<role>``, then the role's ``more``, called from the main
    loop ``vision_run``; the GEMM calls the epilogues named by ``RoleSpec.gemm_calls``) of the compiled design
    ``build``, the same on every core."""
    p = K.P
    pages = {r: (f"{p}_ext_{r}", *(f"{p}_{e}" for e in SPECS[r].more)) for r in ROLES}
    gemm_calls = dict.fromkeys(f"{p}_{e}" for r in ROLES for e in SPECS[r].gemm_calls)
    return link_pages(build, prefix=p, pages=pages, calls={f"{p}_gemm": tuple(gemm_calls)}, state=D.L1["ext"],
                      wake=D.L_WAKE)


class VisionDevice(ImageStore):
    """The compiled design, its DDR images by name (``ImageStore``), the roles' pages and the dispatches of ``seq.Seq``
    programs."""

    def __init__(self, *, layout: dict | None = None):
        """layout: another device's ``layout()`` (a cached build's): its buffers allocated together, before this one's
        own images take a chunk alone (``restore``)."""
        self.design = D.VisionDesign()
        super().__init__(OverlayDevice(self.design))
        if layout is not None:
            self.restore(layout)
        self._packing: Future[None] | None = None  # (``pack_behind``)
        self.pager = role_pages(self.dev.build)
        nop = np.zeros(D.Q // 4, np.int32)
        nop[K.C_KIND] = K.K_NOP
        self.alloc("_nop", D.Q)
        self.write("_nop", nop.view(np.uint8))
        self.pages = self.load_pages(self.pager, ROLES, words=D.Q // 4, n=2)

    def read(self, name: str, nbytes: int | None = None, offset: int = 0) -> np.ndarray:
        """An image's bytes, fetched from the device (after the packing in progress)."""
        self.packed()
        return super().read(name, nbytes, offset)

    def seq(self) -> Seq:
        return Seq(nop=self.address("_nop"), pages=self.pages)

    def transaction(self, seq: Seq) -> Transaction:
        return Transaction(self.dev, seq.finish())

    def run(self, tr: Transaction) -> None:
        self.packed()
        self.dev.dispatch(tr)

    def pack_behind(self, pack: Callable[[], None]) -> None:
        """Run ``pack`` (weight images: ``weights.Slots``, the native packer without the GIL) on a thread while the
        caller goes on; the next dispatch waits for it (``packed``)."""
        self.packed()
        done: Future[None] = Future()

        def run() -> None:
            try:
                pack()
                done.set_result(None)
            except BaseException as e:  # noqa: BLE001 (raised by ``packed``)
                done.set_exception(e)
        threading.Thread(target=run, name="vision-pack").start()
        self._packing = done

    def packed(self) -> None:
        """Until ``pack_behind``'s packing is done (its error raised here)."""
        if self._packing is not None:
            done, self._packing = self._packing, None
            done.result()

    def warm(self) -> None:
        """An empty dispatch: the first one after new host buffers takes ~0.15 s more than later ones (a model's load
        ends with it, so that its first step does not)."""
        self.run(self.transaction(self.seq()))
