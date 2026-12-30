"""The DiT overlay on the NPU (``DitDevice``): its hardware context, DDR images (``vision.images.ImageStore``), the
command kinds' pages (``paging``: an image of two B slots each, the same for every core), the GEMMs' and attentions'
commands, the weight images, and dispatches of ``seq.DitSeq`` programs (``Dispatch``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields

import numpy as np

from ..build_dir import Build
from ..operators import paging
from ..operators.design import COLS, ROWS
from ..overlay import OverlayDevice, Streamed, Transaction
from ..vision.array import link_pages
from ..vision.images import ImageStore
from ..vision.weights.algebra import Wt
from ..vision.weights.jobs import job_arrays, pack_arrays
from . import attn as A
from . import conv as C
from . import core as K
from . import design as D
from . import gemm as G
from .pieces import Pieces, replay, symbols
from .seq import DitSeq, ShimTask, Task

VALUES = {"vk", "st_rbs", "fence", "fence_res"}  # (the ops' ``issue`` keywords that are no addresses)

# (a value of an ``issue`` keyword: a device address, several by core row or slice, or by role or command key; a
# number of ``VALUES``)
type Keyword = int | list[int] | dict[int, int] | dict[tuple[int, int, int], int]


def pages(build: Build) -> paging.Pager:
    """The pages (``core.PAGES``: each enters ``dit_ext_<name>``, which the main loop ``dit_run`` calls) of the compiled
    design ``build``, the same on every core."""
    p, names = K.P, tuple(K.PAGES.values())
    return link_pages(build, prefix=p, pages={n: (f"{p}_ext_{n}",) for n in names}, state=D.L1["ext"], wake=D.L_WAKE)


class DitDevice(ImageStore):
    """The compiled design, its DDR images by name, the pages' images (``pages``: their device addresses by name)."""

    def __init__(self) -> None:
        self.design = D.DitDesign()
        super().__init__(OverlayDevice(self.design))
        self.pager = pages(self.dev.build)
        self.pages = self.load_pages(self.pager, K.PAGES.values(), words=D.Q // 8, n=4)
        for junk in (0, 1):
            self.alloc(f"_nop{junk}", D.Q)
            self.write(f"_nop{junk}", G.nop(junk))
        self.pieces = Pieces()

    def commands(self, name: str, g: G.Gemm) -> dict[tuple[int, int, int], int]:
        """The GEMM's command slots (``gemm.Gemm.cmd_keys``) in image ``name``: their device addresses."""
        keys = g.cmd_keys()
        self.alloc(name, len(keys) * D.Q)
        for i, key in enumerate(keys):
            self.write(name, g.command(key), i * D.Q)
        return {k: self.address(name, i * D.Q) for i, k in enumerate(keys)}

    def attn_commands(self, name: str, a: A.Attn | A.VAttn) -> dict[int, int]:
        """The attention's command slots (role 0, 1: ``attn.Attn.command``, ``attn.VAttn.command``) in image ``name``:
        their device addresses."""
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

    def conv_weights(self, name: str, c: C.Conv, w: Wt | np.ndarray, *, wx: Wt | np.ndarray | None = None) -> list[int]:
        """W (cout, cin, k, k) (and the shortcut's Wx) packed into the slices' weight images ``name``_i: their device
        addresses."""
        for i in range(c.s):
            self.alloc(f"{name}_{i}", c.w_bytes())
        jobs = c.jobs(w, [(f"{name}_{i}", 0) for i in range(c.s)], wx=wx)
        pack_arrays(job_arrays(jobs, self.span), self.dev.view)
        return [self.address(f"{name}_{i}") for i in range(c.s)]

    def weights(self, name: str, g: G.Gemm, w: Wt | np.ndarray) -> list[int]:
        """W (N, K) packed into the core rows' weight images ``name``_r (headers zero): their device addresses."""
        for r in range(ROWS):
            self.alloc(f"{name}_{r}", g.w_bytes())
        jobs = g.jobs(w, [(f"{name}_{r}", 0) for r in range(ROWS)])
        pack_arrays(job_arrays(jobs, self.span), self.dev.view)
        return [self.address(f"{name}_{r}") for r in range(ROWS)]

    def headers(self, name: str, g: G.Gemm, *, bias: np.ndarray | None = None, gate: np.ndarray | None = None,
                fac: np.ndarray | None = None, v: np.ndarray | None = None) -> None:
        """The weight images' pass headers: per output channel (W's row) bias, gate, factors and the norm's v (N each,
        or None: zeros); the bytes the cores read (``gemm.HDR_BYTES``)."""
        self.write_headers(name, g, G.header_slots(g, bias=bias, gate=gate, fac=fac, v=v))

    def qkv_headers(self, name: str, g: G.Gemm, *, q_norm: np.ndarray, k_norm: np.ndarray,
                    v: np.ndarray | None = None) -> None:
        """An Out.QKV GEMM's pass headers (``gemm.qkv_slots``), with no K smoothing."""
        self.write_headers(name, g, G.qkv_slots(g, q_norm=q_norm, k_norm=k_norm, v=v))

    def write_headers(self, name: str, g: G.Gemm, block: np.ndarray) -> None:
        """The header slots ``block`` (``gemm.header_slots``: (ROWS, passes, ``gemm.HDR_BYTES``)) into the weight images
        ``name``_r, only their bytes flushed (a step rewrites the headers of weight images of megabytes)."""
        assert g.hdr and block.shape == (ROWS, g.npass, G.HDR_BYTES), block.shape
        stride = (1 + g.nbs) * D.Q
        lines = (np.arange(g.npass, dtype=np.int64)[:, None] * stride + np.arange(0, G.HDR_BYTES, 64)).ravel()
        for r in range(ROWS):
            self.view(f"{name}_{r}")[:g.npass * stride].reshape(g.npass, stride)[:, :G.HDR_BYTES] = block[r]
            self.flush_lines(f"{name}_{r}", lines)

    def seq(self, *, nr: int = 2) -> Dispatch:
        """A dispatch (nr: its output rings' chunks: ``gemm.Gemm.max_nr`` of its GEMMs)."""
        if self.pieces.nbytes > Pieces.LIMIT:
            self.pieces = Pieces()
        return Dispatch(self, nr=nr)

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
    slot 0 of both, also after a configuration (another context's run) restarts the cores and their chains.

    An op's words are built once per state of the dispatch and replayed (``pieces``; ``REPLAY`` False: each op issued,
    the timeline's, which follows the pushes): after a replay ``s`` counts its flows and locks, the rest of it is loaded
    from the state's number when an op has to be issued."""

    REPLAY = True

    def __init__(self, npu: DitDevice, *, nr: int = 2) -> None:
        self.npu, self.s, self.par = npu, DitSeq(nr=nr), [0]
        self.page: str | None = None
        self.pieces = npu.pieces
        self._at: tuple[int, np.ndarray] | None = None  # (the state's number and the BDs by name; None: not taken yet)
        self._loaded = True  # (whether ``s`` is in that state)
        self._symbolic: dict[str, int] | None = None  # (while an op is issued for its piece: the images' addresses)

    def _slots(self) -> tuple[int, int]:
        """The cores' A objects and B slots so far, mod 2."""
        f = self.s.flows
        return f["core", 0, 0, "a"] // D.A_OBJ % 2, f["core", 0, 0, "b"] // D.Q % 2

    def _b(self, address: int, nbytes: int) -> None:
        for r in range(ROWS):
            self.s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": address, "nbytes": nbytes}]))

    def _address(self, name: str) -> int:
        """A NOP's or a page's device address (symbolic while its op's piece is made)."""
        if self._symbolic is not None:
            return self._symbolic[name]
        return self.npu.pages[name] if name in self.npu.pages else self.npu.address(name)

    def _nop(self, junk: int) -> None:
        """A NOP command (``junk``: an A object taken and given back)."""
        self._b(self._address(f"_nop{junk}"), D.Q)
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
        self._b(self._address(name), 2 * D.Q)
        for c in range(COLS):
            for r in range(ROWS):
                self.s.core(c, r, b=2)
        self.page = name

    def _op(self, kind: int, op: G.Gemm | A.Attn | A.VAttn | C.Conv, addrs: dict[str, Keyword],
            issue: Callable[[dict[str, Keyword]], object]) -> None:
        """An op of the command ``kind`` at ``addrs`` (its ``issue``'s keywords): its page, then its tasks."""
        if not self.REPLAY:
            self._page(kind)
            issue(addrs)
            return
        images = ("_nop0", "_nop1", *self.npu.pages)
        bases, places = [self._address(n) for n in images], []
        for name, v in addrs.items():
            if name in VALUES:
                places.append((name, v))
                continue
            many = tuple(v) if isinstance(v, dict) else len(v) if isinstance(v, list) else None
            bases += v.values() if isinstance(v, dict) else v if isinstance(v, list) else [v]
            places.append((name, many))
        pieces = self.pieces
        if self._at is None:
            self._at = self._state()
        key = (type(op), *(getattr(op, f.name) for f in fields(op)), *places)
        at, bds = self._at
        p = pieces.get(at, key)
        if p is None:
            self._load()
            n, s = self.s.t.n_ops, self.s
            flows, locks = dict(s.flows), dict(s.locks)
            sym = iter(symbols(len(bases)))
            self._symbolic = {n: next(sym) for n in images}
            try:
                self._page(kind)
                issue({name: v if name in VALUES else {k: next(sym) for k in v} if isinstance(v, dict) else
                       [next(sym) for _ in v] if isinstance(v, list) else next(sym) for name, v in addrs.items()})
            finally:
                self._symbolic = None
            after, names = self._state()
            p = pieces.keep(at, key, s.t.take(n), before=bds, after=after, names=names,
                            flows=[(k, d) for k, v in s.flows.items() if (d := v - flows.get(k, 0))],
                            locks=[(k, d) for k, v in s.locks.items() if (d := v - locks.get(k, 0))])
        else:
            for k, d in p.flows:
                self.s.flows[k] += d
            for k, d in p.locks:
                self.s.locks[k] += d
            self._loaded = False
        self._at = p.after, replay(self.s.t, p, bases=bases, bds=bds)
        _, self.page, self.par[0] = pieces.state(p.after)

    def _state(self) -> tuple[int, np.ndarray]:
        """The dispatch's state: its number (``pieces.Pieces.number``) and the BDs by name."""
        state, bds = self.s.state()
        return self.pieces.number((state, self.page, self.par[0])), bds

    def _load(self) -> None:
        """``s`` in the state of the ops so far."""
        if not self._loaded:
            assert self._at is not None  # (a replay set it)
            self.s.load(self.pieces.state(self._at[0])[0], self._at[1])
            self._loaded = True

    def gemm(self, g: G.Gemm, **addrs: Keyword) -> None:
        self._op(g.kind, g, addrs, lambda at: g.issue(self.s, par=self.par, **at))

    def attn(self, a: A.Attn, **addrs: Keyword) -> None:
        self._op(K.K_ATTN, a, addrs, lambda at: a.issue(self.s, par=self.par, **at))

    def vattn(self, a: A.VAttn, **addrs: Keyword) -> None:
        """The VAE decoder's attention (``attn.VAttn.issue``)."""
        self._op(K.K_VATT, a, addrs, lambda at: self._counted(a, at))

    def conv(self, c: C.Conv, **addrs: Keyword) -> None:
        """A convolution or a group norm (``conv.Conv.issue``)."""
        self._op(c.kind, c, addrs, lambda at: self._counted(c, at))

    def _counted(self, op: A.VAttn | C.Conv, addrs: dict[str, Keyword]) -> None:
        """An op whose ``issue`` leaves the cores' A / B parity to its counts (``ab``)."""
        op.issue(self.s, **addrs)
        na, nb = op.ab()
        self.par[0] = (self.par[0] + na - nb) % 2

    def words(self) -> np.ndarray:
        """The transaction's words (``seq.DitSeq.finish``), after the closing NOPs."""
        self._load()
        a, b = self._slots()
        assert (a - b) % 2 == self.par[0]
        for junk in ([a] if b else [1, 0] if a else []):
            self._nop(junk)
        return self.s.finish()

    def transaction(self) -> Transaction | Streamed:
        """The transaction in a buffer of its own, or its words streamed (``OverlayDevice.transaction``)."""
        return self.npu.dev.transaction(self.words())


__all__ = ["Dispatch", "DitDevice"]
