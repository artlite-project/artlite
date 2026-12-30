"""The host side every model's decode overlay shares (``ModelOverlay``; the attention models' skeleton:
``decode.attn_overlay``; the head_dim-256 gated attention's, qwen35's and Spark-X's: ``decode.attn256_overlay``): the
weight image's buffer (a ``WeightBuffer``'s adopted, or packed at ``load``), the buffers' layout (``take``), the
residual-slice objects (F_LOADR), the phases' K-group input regions (``InputRegion``) and their metadata objects, a K
group's input fills, the drains of a column's outputs into a phase's x and of the LM head's into LOGITS, a column-major
image's weight runs, the transaction of a step per slot count, first layer and pattern of sub-steps (``StepKey``; built
at its first use or ahead: ``prepare``) and its vectorized BD patches (``bd_words``), a step's x and logits, the LM head
alone (``logits_of``); a sequence's state as host copies (a prompt cache's: ``read_records`` / ``write_records``, the KV
caches' records of positions; ``snapshot`` / ``restore``, the rest).

Several sequences on the device (``sequences``): each has its own buffers of ``SEQ`` (its caches) and its ``VRing``;
``select`` makes one the overlay's (its buffers under their plain names: what a step of one sequence, a prompt and the
state copies work on), and a step's slots may be several sequences' (``decode.step.Part``: a step's ``position`` as its
parts, of a model whose overlay joins them, ``_join``): one stream of the weights for all of them.

A model's overlay supplies its config and image classes (``CONFIG``, ``IMAGE``), its design (``op``), its phases and
their flags (``_flags``; its own metadata words: ``_meta``), its static objects (``_load``), the layout of its
buffers (``_plan``: ``_layout``'s buffers, ``loadr``, the phases' input regions, its attention's; then ``_sizes``), a
step's transaction (``_build``), its sub-steps (``subs``, repeating every ``period`` positions), per-step patches
(``_set_position``: with ``AHEAD`` it takes ``ahead`` and returns whether the step was patched) and ring bookkeeping
(``_ran``), the LM head's phase alone (``_lm_phase``), its caches' rows (``cache_rows``) and rings (``rings``).

Map: the buffers' layout ``take``, ``_add_inputs``, ``_sizes``; a phase's metadata objects ``_groups``
(``phases.groups``), ``_meta``, ``sp`` (M_SP: the input's slots per k block), written per slot count by ``_metas`` /
``_meta_writes``; its transfers ``input_fills`` (``protocol.input_fill``: the X objects the cores count,
``decode.counts``), ``values_to`` / ``_logits_out`` (drains), ``weight_run`` / ``_group_fills`` (A fills); a step's
transaction ``_transaction`` (``_build`` per ``StepKey``) and its patches ``_set_position``, ``_set_parts``,
``bd_words``; the LM head of a design of 16 slots in row ranges ``_lm_ranges``, ``_lm_meta_writes``, ``_lm_ranged``.
"""

import contextlib
import functools
import time
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, NamedTuple

import numpy as np
from ml_dtypes import bfloat16

from .. import _native, txn
from ..formats import has_tile_format, tile_format
from ..gguf_model import GGUFFile, tensor_f32
from ..operators.design import COLS
from ..operators.util import rup
from ..overlay import OverlayDevice, Piece, Sequence, Transaction, Transactions, WeightBuffer
from ..txn import HardwareLimitError
from . import phases as mp
from .design import WIN_FLOATS, DecodeOverlayOperator
from .head import LogitsOrder
from .image import Region, TileImage
from .protocol import (
    BC_COL,
    BC_ID,
    C_LEN,
    DIMS_OBJ,
    M_SP,
    M_WIN,
    META,
    NX_PER_NORM,
    OBJ_K,
    STAGED_X,
    XB,
    XPAY,
    input_fill,
    interleave,
    packed_slots,
    post_input_fill,
    post_region_bytes,
    region_bytes,
    staged_cell,
    staged_fill,
    staged_region_bytes,
)
from .screen import Screen, Screened, ScreenedRow
from .step import Part
from .vring import VRing


def paged_formats(gguf: GGUFFile, fmts: set[str], *, wide: bool = False, rot: bool = False,
                  nbytes: dict[str, int] | None = None, slots: int = 4) -> tuple[str, ...]:
    """The formats whose kernels are code pages (``DecodeOverlayOperator(paged=)``): the main cores' program memory holds
    the kernels of three formats; of four (Llama's Q3_K_M: Q3_K, Q4_K, Q5_K, Q6_K; Qwen3.6-35B-A3B's Q4_K, Q6_K,
    BFP16 with its drafter's Q4_0) the one of the most bytes in the file stays and the others share a page slot (two would leave the slot less than a page: the pager and the paged
    dispatch take ~0.5 KB); of five or more (Occamy's Q3_K, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q8_0, BFP16), or of four in an
    MoE design with tiles of more than 16 rows (``wide``: Occamy's attention layers alone), all are pages: their dispatch
    and an MoE's wide frame (the downs' row groups of 32) leave no room for a resident one next to the slot. A page loads
    when a tile of another paged format comes (Q3_K_M: Q5_K and Q4_K in the first layers, Q4_K for the rest, the LM
    head's Q6_K, a few per step). By the whole file: the same choice for any layers and vocabulary the overlay runs.
    A screened head's Q6_KH (``decode.screen``: tiles of 27 rows, read once a step) is always a page, and with it
    every format but the largest: three resident ones with its wide frame overflow a main core of 4096 hidden (Qwen3.5
    9B's layers of Q4_K and Q6_K alone: by 0.4 KB of program and 1.6 KB of data memory). A rotated design (``rot``:
    ``decode.design``'s "Rotated inputs", the rounds' kernels) holds two formats' kernels; of three all are pages
    (qwen35's PARO checkpoints: their P4_128, the GDN a / b rows' BFP16, the head plane's Q4_0, whose page beside a
    resident P4_128 is 0.3 KB short). A design of 8 or 16 slots (``slots``) holds two formats' kernels; past two, all are
    pages (Qwen3.5 9B's three overflow the main core's program by 0.7 KB, and one of them beside a page slot leaves the
    slot 0.1 KB short of a page). ``nbytes``: the formats' bytes to rank them by (default: the file's tensors'; an image's
    own where the file holds others it reads none of: a checkpoint's F16 embeddings)."""
    if len(fmts) < (2 if "Q6_KH" in fmts else 3 if rot or slots >= 8 else 4):
        return ()
    if len(fmts) > 4 or wide or rot or (slots >= 8 and len(fmts) > 2):
        return tuple(sorted(fmts))
    if nbytes is None:
        nbytes = dict.fromkeys(fmts, 0)
        for _, qtype, _, n in gguf.tensor_info.values():
            if has_tile_format(qtype) and tile_format(qtype) in nbytes:
                assert n is not None  # (a type with a tile format: its tensors' sizes are known)
                nbytes[tile_format(qtype)] += n
    return tuple(sorted(sorted(fmts, key=lambda f: -nbytes[f])[1:]))



@dataclass
class InputRegion:
    """A K group's input region in ACT: [metadata object | x] (``protocol.region_bytes``; a header's:
    ``protocol.post_region_bytes``; ``staged``: ``protocol.staged_region_bytes``), its input elements k0 .. k0 + K."""

    off: int
    k0: int
    K: int
    post: bool = False
    staged: bool = False
    x0: int = XB  # (x's offset in the region: after the metadata object; a rotated input's after its partial sums object;
    # a staged x's first cell)


def build_ahead(build: Callable[[], None], later: list[Callable[[], None]] | None) -> None:
    """Run ``build``, one of what a dispatch builds at its first use, now, or leave it to ``later`` (a caller that runs
    its list's builds one at a time between the dispatches)."""
    if later is None:
        build()
    else:
        later.append(build)


def step_transactions(value: Any) -> list[Transaction]:
    """A kept step's transactions (``overlay.Transactions``' release): its ``tr``, or its parts' (a tuple of them: a
    transaction they share once)."""
    parts = value if isinstance(value, tuple) else (value,)
    return list({id(v.tr): v.tr for v in parts}.values())


@dataclass(eq=False)
class HostRecords:
    """Host copies of an overlay's KV records of positions start .. end - 1 (``ModelOverlay.read_records``): per cache
    kind (``ModelOverlay.cache_rows``) its positions per group and the groups that hold those positions, (rows, groups,
    bytes per group) uint8 from group start // positions per group on."""

    start: int
    end: int
    parts: list[tuple[int, np.ndarray]]

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for _, a in self.parts)

    def cut(self, end: int) -> "HostRecords":
        """The records of positions start .. end - 1 alone (end <= self.end; copies: the rest is freed)."""
        assert self.start <= end <= self.end
        parts = []
        for pg, a in self.parts:
            b = np.empty((a.shape[0], -(-end // pg) - self.start // pg, a.shape[2]), np.uint8)
            b[:] = a[:, :b.shape[1]]
            parts.append((pg, b))
        return HostRecords(self.start, end, parts)


class CacheRows(NamedTuple):
    """One kind of KV cache in KV (``ModelOverlay.cache_rows``): the byte offset of each row (a KV head's cache of a layer;
    a row's groups follow each other from its offset), the bytes of a group, the positions of a group."""

    offsets: np.ndarray
    group_bytes: int
    positions: int


def nbytes_of(x: object) -> int:
    """Bytes of the objects with ``nbytes`` (arrays, ``HostRecords``, ``Snapshot``) in nested lists, tuples and dicts."""
    if isinstance(x, dict):
        return sum(nbytes_of(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(nbytes_of(v) for v in x)
    n = getattr(x, "nbytes", 0)
    return n if isinstance(n, int) else 0


@dataclass
class Snapshot:
    """What continuing a sequence needs of an overlay besides its caches' records before a position (``ModelOverlay.
    snapshot``): the open records' rings (their bytes), the ``VRing`` that says which records they hold, the last step's
    slot count, the records of the groups around the position (``open``: first position, end, their records), and the
    model's own state (``extra``)."""

    rings: np.ndarray
    vring: VRing
    last_s: int
    open: tuple[int, int, HostRecords]
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return self.rings.nbytes + self.open[2].nbytes + nbytes_of(self.extra)


class StepKey(NamedTuple):
    """What selects a step's transaction: its slots, whether it runs the LM head, the overlay's variant (``_variant``:
    its first layer, a model's own after it), its attention's sub-steps (``subs``) and which of its two buffers it is
    (``AHEAD``: the next step's is patched while one runs)."""

    S: int
    logits: bool
    variant: tuple
    subs: tuple
    b: int


@dataclass(frozen=True)
class AheadStep:
    """A step patched while the previous one ran (``ModelOverlay._run``): the step runs as it is when it has this key (of
    buffer 0), position (several sequences' step: its parts) and ring state; ``b``: the buffer it is in."""

    key: StepKey
    position: int | tuple[Part, ...]
    ring_state: tuple
    st: Any
    b: int

    def matches(self, key: StepKey, position: int | tuple[Part, ...], ring_state: tuple) -> bool:
        return self.key == key and self.position == position and self.ring_state == ring_state


class ModelOverlay:
    """A GGUF model on its decode overlay (module docstring). ``layers``: the layers to run (default: all; tests run
    slices), ``vocab``: LM rows (default: the vocabulary), ``weights``: the image's buffer allocated ahead (its image's
    layers and vocabulary), ``image``: an image laid out already (a drafter's view of its model's image: ``w_of``)."""

    CONFIG: ClassVar[Any]  # the model's config class (``from_gguf``)
    IMAGE: ClassVar[Callable[..., TileImage]]  # its image class: (gguf, cfg, layers=, vocab=)
    # (the next step's position patched into a second transaction while a step runs: ``_run``. The model's ``_set_position``
    # takes ``ahead`` and returns False when it did not patch the step, its ``_build`` the buffer ``b`` of the two
    # transactions)
    AHEAD: bool = False
    AHEAD_PREPARED: ClassVar[bool] = True  # (``prepare`` builds both buffers' transactions; else the second at its first use)
    # what selects a step's transaction besides its slots, LM head and sub-steps (``StepKey.variant``): the attributes that
    # ``_build`` reads, which are the running step's: its first layer (``_mode``), a model's own after it
    VARIANT: ClassVar[tuple[str, ...]] = ("start",)
    # the phases whose input the helper norms (a hidden size of part of a K chunk: their inputs' padding k kept zero,
    # ``_clear_pads``)
    NORMED: ClassVar[frozenset[str]] = frozenset()
    # the buffers that each sequence has a separate copy of (``sequences``: sequence s > 0's as ``seq_name``); (): the model's
    # overlay holds one sequence
    SEQ: ClassVar[tuple[str, ...]] = ()
    # the packer's threads where ``load`` packs the image (no ``weights``; 0: one per physical core)
    PACK_THREADS: ClassVar[int] = 0
    rings = (0, 0)  # (byte offset, bytes) in KV of the attention layers' rings (``vring``), set by ``_plan``
    # (an MoE model's image of an expert pool: its ``moe.pool.ExpertPool`` and its steps' ``moe.mailbox.Mailbox``, set at
    # ``load``)
    expert_pool: Any = None
    mailbox: Any = None
    # a model's overlay sets: its design, the residual-slice objects' offset in ACT, the positions its caches hold and
    # the positions after which the attention's sub-steps repeat
    op: DecodeOverlayOperator
    loadr: int
    max_positions: int
    period: int

    def __init__(self, gguf: GGUFFile, *, layers: list[int] | None, vocab: int | None, weights: WeightBuffer | None,
                 image: TileImage | None = None, sequences: int = 1):
        if sequences < 1 or (sequences > 1 and not self.SEQ):
            raise ValueError(f"{sequences} sequences: {type(self).__name__} holds one")
        self.gguf = gguf
        self.cfg = cfg = weights.image.cfg if weights is not None else self.CONFIG.from_gguf(gguf)
        self.layers = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)
        self.weights = weights
        self.w_of: ModelOverlay | None = None  # (the overlay whose weight buffer ``load`` adopts: ``image``'s)
        if weights is not None:
            assert weights.image.layers == self.layers and vocab in (None, weights.image.vocab)
            self.image = weights.image
        else:
            self.image = image or self.IMAGE(gguf, cfg, layers=self.layers, vocab=vocab)
        self.H, self.vocab, self.T = cfg.hidden_size, self.image.vocab, self.image.tile_bytes
        assert self.vocab % (COLS * C_LEN) == 0, "the logits drain whole C objects per column"
        self.start = self.layers[0]  # (the layer whose input is x: ``_mode``)
        self.inp: dict[tuple[int, str], list[InputRegion]] = {}  # phase -> its K groups' input regions
        self.dev: OverlayDevice | None = None
        self.sequences, self.seq = sequences, 0  # (the sequences the device holds; the selected one: ``select``)
        # (the attention layers' rings: which open records they hold, which caches a prefill wrote; per sequence, ``vring``
        # the selected one's)
        self.vrings = [VRing() for _ in range(sequences)]
        self.vring = self.vrings[0]
        # (overlays that hold the same sequences beside this one, selected with it: a drafter's records of each)
        self.followers: list[ModelOverlay] = []
        self._layout: dict[str, int] = {}  # (buffer -> bytes so far: ``take``)
        # (StepKey -> a step's transaction: built at its first use, ``_transaction``; a full heap releases it)
        self._steps = Transactions(release=step_transactions)
        self._pieces: dict[Hashable, Piece] = {}  # (the parts that several of them have: ``Sequence.part``)
        self._metas_s: tuple[int, int] = (0, 0)  # (the S and start the phases' metadata objects were written for)
        self._meta_bytes: dict[tuple[int, int], tuple] = {}  # (S, start) -> the objects' ACT bytes (``_metas``)
        self._meta_diffs: dict[tuple, tuple] = {}  # (two keys of those) -> the second's bytes that differ, their lines
        self.last_s = 1
        self.screen: Screen | None = None  # (a screened LM head's host side: ``_logits``)
        self._lm_runs = 0  # (dispatches of logits so far: a ``Screened`` head reads its own buffers)
        self._tr_lm: Transaction | None = None
        self._ahead: AheadStep | None = None  # (the next step, patched while one runs)
        # the host seconds of the last step's one-time work: its transaction's first build and patch tables, a prompt's states
        # turned into the decode's (``note_once``): not a step's time (``models.drafts``' planner)
        self.once_s = 0.0
        self._once_t = 0.0  # (the one-time work before the step's ``_run``)
        self._ran_keys: set[StepKey] = set()
        self._pads: list[tuple[int, int, int]] | None = None  # (``_clear_pads``)
        self._lm_order: LogitsOrder | None = None  # (``_npu_logits``)
        self._dirty: set[int] = set()  # (the packed-slot layouts whose padding a step of more slots wrote over)

    @property
    def SLOTS(self) -> int:
        """Token slots of the design."""
        return self.op.slots

    @property
    def n_loadr(self) -> int:
        """A column's F_LOADR objects of a step: one a slot (a design of 16 slots: its residual slice [slot 16][H / 8]
        fp32 in payloads, ``_write_loadr``)."""
        return 16 * 4 * (self.H // COLS) // XPAY if self.SLOTS == 16 else self.SLOTS

    def _input(self, L: int) -> tuple[int, str]:
        """The phase that reads layer L's input (L = -1: the LM head)."""
        raise NotImplementedError

    def _tap(self, L: int) -> tuple[int, str]:
        """The input region whose x is layer L's tap (``tap_x``): its first phase's (for a rotated overlay, a separate plain
        copy: ``decode.rotated``)."""
        return self._input(L)

    def tap_x(self, L: int) -> int:
        """ACT offset of the x of layer L's tap (``_tap``; L = -1: the LM head): the residual stream that layer read, as
        [hidden / 8][slot][8] bf16 for the slots ``sp`` of its step (a DFlash2 drafter reads it in place)."""
        rg = self.inp[self._tap(L)][0]
        return rg.off + rg.x0

    def tap_regions(self, L: int) -> list[tuple[int, int]]:
        """(ACT offset of its x, its K) of each K group's region of layer L's tap (``tap_x``: the first's; a design of 16
        slots has K groups of 2048, each region its metadata object before its x)."""
        return [(rg.off + rg.x0, rg.K) for rg in self.inp[self._tap(L)]]

    def phase_bits(self, phase: tuple[int, str], sp: int) -> list[np.ndarray]:
        """A phase's plain input x of sp slots a k block, per K group's region (a design of 16 slots has a region per
        group of 2048): views [k block][slot sp][8] of bf16 bits into ACT (the NPU's writes read first)."""
        out = []
        for rg in self.inp[phase]:
            off, n = rg.off + rg.x0, 2 * sp * rg.K
            self.dev.fetch("ACT", off, n)
            out.append(self.dev.view("ACT")[off:off + n].view(np.uint16).reshape(-1, sp, 8))
        return out

    def phase_rows(self, phase: tuple[int, str], sp: int, rows: slice | range | list[int]) -> np.ndarray:
        """The rows (slots) ``rows`` of a phase's plain input x of sp slots a k block: (len(rows), K) bf16 bits, copies."""
        v = np.concatenate(self.phase_bits(phase, sp))[:, rows]
        return np.ascontiguousarray(v.transpose(1, 0, 2)).reshape(v.shape[1], -1)

    def tap_rows(self, taps: tuple[int, ...], n: int) -> np.ndarray:
        """The x of the layers ``taps``' first phase (``tap_x``) of the last step's first n slots: (n, taps, K) bf16
        bits, copies (a block drafter's injection of a sequence's rows from a dedicated staging region: a model of
        several sequences, whose next step is another's too)."""
        return np.stack([self.phase_rows(self._tap(L), self.sp(self.last_s, self._input(L)), slice(0, n))
                         for L in taps], 1)

    def move_tap_slots(self, L: int, S: int, src: list[int]) -> None:
        """After a step of S slots: layer L's tap of the slots ``src`` moved to its first slots."""
        for rg, x in zip(self.inp[self._tap(L)], self.phase_bits(self._tap(L), self.sp(S)), strict=True):
            x[:, :len(src)] = x[:, src].copy()
            self.dev.flush("ACT", rg.off + rg.x0, x.nbytes)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def f32(self, name: str) -> np.ndarray:
        """A tensor of the file as a flat fp32 copy."""
        return tensor_f32(self.gguf, name)

    def _flags(self, L: int, name: str) -> int:
        """The flags of a phase (``decode.design``'s F_*)."""
        raise NotImplementedError

    def take(self, buf: str, n: int) -> int:
        """n bytes (64-aligned) at the end of buffer ``buf``'s layout (a key of ``_layout``): their offset."""
        off = self._layout[buf]
        self._layout[buf] = off + rup(n)
        return off

    def _add_inputs(self, phase: tuple[int, str], *, post: bool = False, extra: int = 0, staged: bool = False) -> None:
        """The input regions of a phase's K groups (``phases.group_chunks``) in ACT; ``extra``: bytes per input element
        past a region's x (e.g. a sink of padding outputs); ``staged``: x in cells (``protocol.staged_region_bytes``:
        an input of the design's slots per k block that several producers write)."""
        r = self.image.region(*phase)
        regs = []
        for k0, g in mp.group_chunks(r, self.SLOTS):
            K = mp.group_K(r, k0, g)
            n = staged_region_bytes(K, self.SLOTS) if staged else post_region_bytes(K) if post else region_bytes(K, self.SLOTS)
            regs.append(InputRegion(self.take("ACT", n + extra * K), k0 * r.kc, K, post, staged,
                                    STAGED_X if staged else XB))
        self.inp[phase] = regs

    def staged(self, phase: tuple[int, str]) -> bool:
        """Whether a phase's input x is staged."""
        return self.inp[phase][0].staged

    def x_slot(self, phase: tuple[int, str], e: int, S: int) -> tuple[int, int, int]:
        """(ACT offset of input element e's k block in a phase's x of a step of S slots (a staged x: of its cell), the
        bytes of x left in its K group from there on, the K group's x bytes of a design's slots: where a sink past it
        starts)."""
        sp = self.sp(S, phase)
        for rg in self.inp[phase]:
            if rg.k0 <= e < rg.k0 + rg.K:
                at = rg.off + rg.x0 + (staged_cell(self.SLOTS) * ((e - rg.k0) // 8) if rg.staged else 2 * sp * (e - rg.k0))
                return at, 2 * sp * (rg.k0 + rg.K - e), 2 * self.SLOTS * rg.K
        raise ValueError(e)

    def _sizes(self) -> None:
        """The buffers' sizes (``sizes``): the layout's (64 bytes at least), LOGITS [slot][vocab] bf16."""
        self.sizes = {k: max(v, 64) for k, v in self._layout.items()} | {"LOGITS": 2 * self.SLOTS * self.vocab}

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(self, *, also: Mapping[str, int] | None = None) -> None:
        """Compile the design, allocate the buffers, pack the weight image (or adopt the ``WeightBuffer``'s), write the
        static objects. ``also``: buffers of the overlay's device that others use (a prefill's own, a drafter's on the
        model's device), allocated with the overlay's (``OverlayDevice.alloc_all``)."""
        img, sizes = self.image, {**self.sizes, **(also or {})}
        sizes |= {self.seq_name(b, s): self.sizes[b] for b in self.SEQ for s in range(1, self.sequences)}
        if self.weights is not None or self.w_of is not None:
            device, buf = self.weights.buffer() if self.w_of is None else (self.w_of.dev.device, self.w_of.dev.buffers["W"])
            self.dev = dev = OverlayDevice(self.op, device=device)
            dev.adopt("W", buf)
            dev.alloc_all(sizes)
        else:
            self.dev = dev = OverlayDevice(self.op)
            dev.alloc_all({"W": img.nbytes, **sizes})
            img.pack(dev.view("W"), threads=self.PACK_THREADS)  # (straight into DRAM: no flush)
        dev.alias = self._alias()
        act = dev.view("ACT")
        for c in range(COLS):
            for s in range(self.n_loadr):
                act[self.loadr + (c * self.n_loadr + s) * XB:][:4 * META] = mp.loadr_meta(s).view(np.uint8)
        self._load()
        dev.flush("ACT")
        self.op.load_pages(dev)
        self.reset()

    def _load(self) -> None:
        """The model's static objects (ACT is flushed after)."""

    def reset(self) -> None:
        """A new sequence (the selected one starts over). The KV caches keep their bytes: a step or chunk reads only the
        positions before its own, which are written by then (zeroing them would flush the whole cache: milliseconds)."""
        self.vring.clear()

    def _alias(self) -> dict[str, str]:
        """The plain names of ``SEQ`` as the selected sequence's buffers (``OverlayDevice.alias``)."""
        return {b: self.seq_name(b, self.seq) for b in self.SEQ} if self.seq else {}

    @staticmethod
    def seq_name(buf: str, s: int) -> str:
        """The name of sequence s's buffer ``buf`` (of ``SEQ``) on the device (sequence 0's: ``buf``)."""
        return f"{buf}.{s}" if s else buf

    def select(self, s: int) -> None:
        """Make sequence s the overlay's: its buffers of ``SEQ`` under their plain names (``OverlayDevice.alias``) and
        its ``vring``, which a step of one sequence, a prompt's chunks and the state copies (``snapshot``,
        ``read_records``, ...) work on (and its ``followers``'). No copy: every sequence's caches stay on the
        device."""
        if not 0 <= s < self.sequences:
            raise ValueError(f"sequence {s} of {self.sequences}")
        if s != self.seq:
            self.seq, self.vring, self._ahead = s, self.vrings[s], None
            if self.dev is not None:  # (before ``load``: its device takes the selection)
                self.dev.alias = self._alias()
        for f in self.followers:
            f.select(s)

    def ready(self) -> None:
        """Until the weight image is packed (``WeightBuffer``)."""
        if self.weights is not None:
            self.weights.wait()
        if self.w_of is not None:
            self.w_of.ready()

    # ------------------------------------------------------------------
    # The transaction of a step
    # ------------------------------------------------------------------

    def _meta(self, L: int, name: str, rg: InputRegion, m: np.ndarray) -> np.ndarray:
        """The metadata object of a K group (``phases.groups``' words, the model's own added)."""
        return m

    def _groups(self, L: int, name: str, S: int) -> list[mp.Group]:
        """The K groups of a phase for S slots (``phases.groups``)."""
        return mp.groups(self.image.region(L, name), self._flags(L, name), S, slots=self.SLOTS)

    def _meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """The phases' metadata objects for S slots: (ACT offset, bytes) each."""
        return [(rg.off, self._meta(L, name, rg, gr.meta).view(np.uint8))
                for (L, name), regs in self.inp.items() for rg, gr in zip(regs, self._groups(L, name, S))]

    def _metas(self, S: int) -> None:
        """The phases' metadata objects for S slots (from layer ``start`` on): a generation with drafts changes S every
        few steps: after another S of the same start only the bytes that differ, a few words per phase, are written and
        flushed; the objects' span takes ~6 ms to flush."""
        key = (S, self.start)
        idx, val = self._meta_of(S)
        if self._metas_s in self._meta_bytes and self._metas_s[1] == self.start:
            if (ch := self._meta_diffs.get((self._metas_s, key))) is None:
                new = np.flatnonzero(val != self._meta_bytes[self._metas_s][1])
                ch = self._meta_diffs[self._metas_s, key] = (idx[new], val[new], np.unique(idx[new] & ~63))
            self.dev.view("ACT")[ch[0]] = ch[1]
            self.dev.flush_at("ACT", ch[2])
        else:
            self.dev.view("ACT")[idx] = val
            self.dev.flush("ACT", int(idx[0]), int(idx[-1]) + 1 - int(idx[0]))
        self._metas_s = key

    def _meta_of(self, S: int) -> tuple[np.ndarray, np.ndarray]:
        """``_meta_writes``' bytes (ACT offsets, values) for S slots, kept per S and start."""
        key = (S, self.start)
        if (w := self._meta_bytes.get(key)) is None:
            writes = self._meta_writes(S)[::-1]  # (a byte written twice: the last write's)
            idx, first = np.unique(np.concatenate([o + np.arange(b.size) for o, b in writes]), return_index=True)
            val = np.concatenate([b for _, b in writes])[first]
            w = self._meta_bytes[key] = (idx, val)
        return w

    def sp(self, S: int, phase: tuple[int, str] | None = None) -> int:
        """The slots of an input k block in a step of S slots (``protocol.packed_slots`` in a packed design) of a phase's
        input."""
        return packed_slots(S) if self.op.packed else self.SLOTS

    @property
    def a_bds(self) -> int:
        """The host's BDs on A (an MoE design's 3: BD 3 is the experts', ``decode.route``)."""
        return self.op.BD_COUNT.get("A", txn.QUEUE_DEPTH)

    def weight_run(self, seq: Sequence, phases: list[tuple[int, str]] | tuple[tuple[int, str], ...], *,
                    image: TileImage | None = None, buf: str = "W", blocks: slice = slice(None)) -> None:
        """The A fills of consecutive GEMV phases of a column-major image (default: the model's, in W): per column one
        run of it (their norm-weight data regions and tiles; one per layout block, ``TileImage.runs``; ``blocks``: of
        these runs only those).

        After an attention's cache fills a run's first block goes before the sync of the attention's inputs (A keeps
        streaming it while the attention waits for them), its later ones after the attention's X objects: a column's
        cache range and two tail objects hold three of A's 4 queued tasks, and a fifth task waits for the oldest, the
        cache's, which the core consumes only with those X objects (once the range outgrows the buffers on its way: a
        hang). Where A has 3 BDs for the host (an MoE design's), the whole run goes after the X objects."""
        img = image or self.image
        first = phases[0]
        norm = (first[0], first[1] + "_norm")
        r0 = img.region(*norm) if img.has_region(*norm) else img.region(*first)
        for r, n in img.runs(r0, img.region(*phases[-1]))[blocks]:
            for c in range(COLS):
                seq.fill("A", c, self.dev.address(buf, r.offset + c * r.col_stride), n)

    def input_fills(self, seq: Sequence, rg: InputRegion, S: int, phase: tuple[int, str] | None = None) -> None:
        """The X fills of a K group's input (``protocol.input_fill``, a header's ``post_input_fill``) of a phase."""
        sp = self.sp(S, phase)
        if rg.staged:  # (the metadata object, then x's objects from the cells)
            assert sp == self.SLOTS and not rg.post, (phase, sp)
            fills = [(rg.off, XB, DIMS_OBJ), (rg.off + XB, *staged_fill(rg.K, self.SLOTS))]
        else:
            fills = [(rg.off, *(post_input_fill(rg.K, sp) if rg.post else input_fill(rg.K, sp, self.SLOTS)))]
        for off, nbytes, dims in fills:
            if self.op.bcast and phase != self._input(self.start):  # (a step's first phase: ``design``'s "Broadcast inputs")
                seq.fill("X", BC_COL, self.dev.address("ACT", off), nbytes, dims, packet=BC_ID)
                continue
            for c in range(COLS):
                seq.fill("X", c, self.dev.address("ACT", off), nbytes, dims)

    def values_to(self, seq: Sequence, c: int, phase: tuple[int, str], *, e0: int, n: int, S: int,
                   whole: bool = False) -> None:
        """n output values per slot of column c (objects (j, slot) of C_LEN values) -> the input elements e0 .. e0 + n
        of a phase's plain x ([k block][slot sp][8]). whole: the outputs as x lies (a residual of a design of 8 slots)."""
        sp = self.sp(S, phase)
        for rg in self.inp[phase]:
            a, b = max(e0, rg.k0), min(e0 + n, rg.k0 + rg.K)
            if whole:
                if a < b:
                    seq.drain("C", c, self.dev.address("ACT", rg.off + rg.x0 + 2 * sp * (a - rg.k0)), 2 * sp * (b - a))
                continue
            j = a
            while j < b:  # (repeated BDs: at most 64 iterations)
                m = min(b - j, 64 * C_LEN)
                assert (j - rg.k0) % C_LEN == 0 and m % C_LEN == 0, (j, rg.k0, m)
                nobj = m // C_LEN
                seq.drain("C", c, self.dev.address("ACT", rg.off + rg.x0 + 2 * sp * (j - rg.k0)), S * 2 * C_LEN,
                          (4, 8, 4 * sp, 4), nobj, (4 * sp * 8, nobj))
                j += m

    def _logits_out(self, seq: Sequence, c: int, S: int) -> None:
        """Column c's LM head outputs (vocab / 8 per slot) -> LOGITS [slot][vocab] bf16."""
        per = self.vocab // COLS
        seq.drain("C", c, self.dev.address("LOGITS", 2 * per * c), S * 2 * per,
                  (C_LEN // 2, S, self.vocab // 2, C_LEN // 2))

    def _lm_region(self) -> Region:
        """The LM head's tile region."""
        return self.image.region(-1, "lm")

    def _lm_ranges(self) -> None:
        """(16 slots) The LM head's ranges of row tiles: of a head of several K groups, as many as the memtile's rows
        buffer holds the windows of (``decode.design``'s "Row windows (16 slots)": two a tile of more than 16 rows), a
        multiple of 64 (whole C objects of the logits); each a phase of its own metadata objects (``lm_meta``: per range
        and K group) over the head's input."""
        region = self._lm_region()
        self.lm_ranges = [(0, region.n_rt)]
        if self.SLOTS != 16 or len(self.inp[(-1, "lm")]) == 1:
            return
        R = max(b.R for b in region.blocks)
        per = self.op.rows_bytes // (4 * WIN_FLOATS * (2 if R > 16 else 1))
        m = per // 64 * 64
        assert m, (per, R)
        self.lm_ranges = [(t, min(m, region.n_rt - t)) for t in range(0, region.n_rt, m)]
        self.lm_meta = self.take("ACT", len(self.lm_ranges) * len(self.inp[(-1, "lm")]) * XB)

    def _lm_meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """(16 slots) The LM head's ranges' metadata objects for S slots (``_lm_ranges``): (ACT offset, bytes) each."""
        if len(self.lm_ranges) < 2:
            return []
        region, sp, out = self._lm_region(), self.sp(S, (-1, "lm")), []
        for j, (t0, m) in enumerate(self.lm_ranges):
            for g, gr in enumerate(mp.groups(mp.row_range(region, t0, m), self._flags(-1, "lm"), S, slots=self.SLOTS)):
                gr.meta[M_SP] = sp
                out.append((self.lm_meta + (j * len(self.inp[(-1, "lm")]) + g) * XB, gr.meta.view(np.uint8)))
        return out

    def _group_fills(self, seq: Sequence, c: int, region: Region, gr: mp.Group, *, norm: int | None,
                     buf: str = "W") -> None:
        """(16 slots) Column c's A fills of a K group: its row windows' memtile tasks (``M_WIN``: before its tiles), its k
        range's norm-weight objects (a normed phase's: its weights at NORM offset ``norm``; every group normed), its tiles
        (in ``buf``)."""
        dev = self.dev
        if gr.meta[M_WIN]:
            self.op.win_tasks(seq, c, region, gr.meta)
        if norm is not None:
            nw = NX_PER_NORM * OBJ_K  # (weights of an object)
            seq.fill("A", c, dev.address("NORM", norm + 2 * region.kc * gr.k0), -(-gr.K // nw) * self.T,
                     (self.T // 16, 4, self.T // 16, nw // 2))
        for o, n, dims, rep, it in mp.a_reads(region, c, gr):
            seq.fill("A", c, dev.address(buf, o), n, dims, rep, it)

    def _lm_ranged(self, seq: Sequence, S: int, norm: int, buf: str = "W") -> None:
        """(16 slots) The LM head of several K groups in its ranges (``_lm_ranges``): per range and K group its A fills
        (``_group_fills``: its weights from NORM offset ``norm``, its tiles in ``buf``), its metadata object and the head's
        input x; per range the logits of its rows into LOGITS."""
        dev, region = self.dev, self._lm_region()
        regs, sp = self.inp[(-1, "lm")], self.sp(S, (-1, "lm"))
        for j, (t0, m) in enumerate(self.lm_ranges):
            sub = mp.row_range(region, t0, m)
            for gi, (rg, gr) in enumerate(zip(regs, mp.groups(sub, self._flags(-1, "lm"), 1, slots=self.SLOTS), strict=True)):
                for c in range(COLS):
                    self._group_fills(seq, c, sub, gr, norm=norm, buf=buf)
                if j == 0 and gi == 0:
                    seq.sync()  # (its producers' drains)
                nbytes, dims = input_fill(rg.K, sp, self.SLOTS)
                meta = self.lm_meta + (j * len(regs) + gi) * XB
                for at, n, d in ((meta, XB, None), (rg.off + XPAY, nbytes - XB, dims)):
                    if self.op.bcast:  # (``decode.design``'s "Broadcast inputs")
                        seq.fill("X", BC_COL, dev.address("ACT", at), n, d, packet=BC_ID)
                        continue
                    for c in range(COLS):
                        seq.fill("X", c, dev.address("ACT", at), n, d)
            per, R = self.vocab // COLS, sub.blocks[0].R
            nv = mp.valid_rows(sub)[0]
            for c in range(COLS):
                seq.drain("C", c, dev.address("LOGITS", 2 * (per * c + t0 * R)), S * 2 * nv,
                          (C_LEN // 2, S, self.vocab // 2, C_LEN // 2))

    def _build(self, S: int, lm: bool, subs: tuple, b: int) -> Any:
        """The transaction of a step of S slots (``lm``: with the LM head; ``subs``: the attention's sub-steps; ``b``: which
        of its two buffers, ``AHEAD``): an object with the ``Transaction`` ``tr`` (and what ``_set_position`` patches)."""
        raise NotImplementedError

    def subs(self, p: int, S: int) -> tuple:
        """The attention's sub-steps of a step at p .. p + S - 1 (the key of its transaction)."""
        raise NotImplementedError

    def passes(self, p: int, S: int) -> int:
        """The passes over a KV cache of a step at p .. p + S - 1."""
        return len(self.subs(p, S))

    def _join(self, parts: tuple[Part, ...]) -> tuple:
        """The sub-steps of a step of several sequences' slots (``parts``; the key of its transaction): each part's own
        (``subs``) from its first slot on. A model whose overlay runs such steps (``SEQ``) supplies it and
        ``_set_parts``."""
        raise NotImplementedError

    def _joint_subs(self, S: int) -> set[tuple]:
        """The sub-step patterns (``_join``) of every step of S slots of two or more sequences: each way to deal the
        slots to them, each part at each kind of position (``subs`` over ``period``)."""
        at: dict[int, dict[tuple, int]] = {}  # (per part size: a position per pattern of the part's sub-steps)
        for n in range(1, S):
            for p in range(self.period):
                at.setdefault(n, {}).setdefault(self.subs(p, n), p)
        out: set[tuple] = set()

        def deal(left: int, parts: tuple[Part, ...]) -> None:
            if not left:
                out.add(self._join(parts))
                return
            if len(parts) < self.sequences:
                for n in range(1, min(left, S - 1) + 1):
                    for p in at[n].values():
                        deal(left - n, (*parts, Part(len(parts), p, n)))

        deal(S, ())
        return out

    def _set_position(self, st: Any, p: int, ahead: bool = False) -> bool:
        """A step's position-dependent objects and transfers (the patches of its transaction ``st``). ``ahead``: while
        the previous step runs (``AHEAD``), only objects of st's own buffer: False when the step needs more (it is
        patched again before it runs); True: patched."""
        raise NotImplementedError

    def _set_parts(self, st: Any, parts: tuple[Part, ...], ahead: bool = False) -> bool:
        """``_set_position`` of a step of several sequences' slots: each sub-step's objects and transfers by its
        sequence and position."""
        raise NotImplementedError

    def _ran(self, p: int, S: int, seq: int | None = None) -> None:
        """After a step of S slots at p (of sequence ``seq``; None: the selected one): the rings it wrote."""

    def _ring_state(self, seq: int | None = None) -> tuple:
        """What ``_set_position`` reads besides the position (a step patched ahead runs only if it is unchanged: a
        prefill, a reset or a rewind in between patch it again), of sequence ``seq`` (None: the selected one)."""
        vring = self.vring if seq is None else self.vrings[seq]
        return (frozenset(vring.from_prefill),
                tuple(sorted((L, tuple(sorted(d.items()))) for L, d in vring.slots.items())))

    def _ahead_state(self) -> tuple:
        """``_ring_state`` as the step just patched ahead assumed it (``AHEAD``: what the patch took for values the model
        writes only before the step): the step runs as patched when ``_ring_state`` is this then."""
        return self._ring_state()

    def _key(self, S: int, logits: bool, subs: tuple, b: int = 0) -> StepKey:
        """The key of a step's transaction (buffer ``b``)."""
        return StepKey(S, logits, self._variant(), subs, b)

    def _transaction(self, key: StepKey) -> Any:
        """The transaction of a step: built at its first use, as its key's variant, and again after the process gave it
        up for room in the device heap (``overlay.Transactions``; its next run is a first one again: ``once_s``)."""
        if key not in self._steps:
            self._ran_keys.discard(key)
            with self._as(key.variant):
                self._steps[key] = self._build(key.S, key.logits, key.subs, key.b)
        return self._steps[key]

    def _variant(self) -> tuple:
        """The running step's ``VARIANT``."""
        return tuple([getattr(self, name) for name in self.VARIANT])

    @contextlib.contextmanager
    def _as(self, variant: tuple) -> Generator[None]:
        """The attributes of ``VARIANT`` as another step's than the running one (a step built ahead of its run)."""
        running = self._variant()
        try:
            for name, value in zip(self.VARIANT, variant, strict=True):
                setattr(self, name, value)
            yield
        finally:
            for name, value in zip(self.VARIANT, running, strict=True):
                setattr(self, name, value)

    def _variant_ahead(self, p: int, S: int) -> tuple:
        """``_variant`` of the step of S slots at p that follows the running one (``AHEAD``)."""
        return self._variant()

    def _mode(self, start: int | None) -> int:
        """Set the step's first layer (None: the first of ``layers``)."""
        start = self.layers[0] if start is None else start
        assert start in self.layers, start
        self.start = start
        return start

    def prepare(self, S: int, logits: bool = True, start: int | None = None, *, position: int = 0,
                later: list[Callable[[], None]] | None = None) -> None:
        """Build the transactions of a step of S slots at the positions from ``position`` on (``keys``; from layer
        ``start`` on) and its metadata ahead (a step builds them at its first use: a step before ``position``, or one
        whose sub-steps change past the periods, as QSA's do). ``later``: takes their builds instead (``build_ahead``)."""
        self._mode(start)
        self._prepare_keys(self.keys(S, logits, position=position), later)

    def _prepare_keys(self, keys: Iterable[StepKey], later: list[Callable[[], None]] | None) -> None:
        for key in keys:
            build_ahead(functools.partial(self._prepare_key, key), later)

    def _prepare_key(self, key: StepKey) -> None:
        with self._as(key.variant):
            self._meta_of(key.S)
        self._transaction(key)

    def keys(self, S: int, logits: bool = True, *, position: int = 0) -> list[StepKey]:
        """The transactions the steps of S slots at the positions from ``position`` on run (from the layer ``_mode``
        set), in the order of the positions: one per variant and pattern of sub-steps that a position has, over a
        ``period`` from each of ``periods``, where the step fits the caches; an overlay of several sequences: those of
        their joint steps too, which run with logits."""
        at = [(self._variant_ahead(p, S), self.subs(p, S)) for a in self.periods(position)
              for p in range(a, min(a + self.period, self.max_positions - S + 1))]
        if self.sequences > 1 and logits:
            at += [(self._variant(), subs) for subs in self._joint_subs(S)]
        return [StepKey(S, logits, variant, subs, b) for variant, subs in dict.fromkeys(at)
                for b in range(2 if self.AHEAD and self.AHEAD_PREPARED else 1)]

    def periods(self, position: int) -> tuple[int, ...]:
        """The first positions of the periods whose steps' sub-steps (``subs``) are every step's from ``position`` on."""
        return (position,)

    def patch_ahead(self, S: int, p: int) -> None:
        """Patch the step of S slots at p (with logits) and write its phases' metadata objects (``_metas``) while another
        hardware context's dispatch runs (a drafter's, before the round's step): that step's ``_run`` then patches
        nothing, unless what ``_set_position`` reads changed meanwhile."""
        if p + S > self.max_positions:
            return
        if self._metas_s != (S, self.start):
            self._metas(S)
        subs = self.subs(p, S)
        key = self._key(S, True, subs)
        st, once = self._transaction(key), self._once_t
        self._set_position(st, p)
        self._once_t = once  # (while another dispatch runs: none of the step's time)
        self._ahead = AheadStep(key, p, self._ring_state(), st, 0)

    @staticmethod
    def bd_words(words: np.ndarray, at: np.ndarray, address: np.ndarray, nbytes: np.ndarray) -> None:
        """``txn.bd_words`` of many BDs at once: length in words, address low, high at words[at ..] (the word's packet
        bits stay: a fill on a packet-switched stream keeps its header)."""
        if (bad := _native.bd_words(words, at, address, nbytes)) >= 0:
            raise HardwareLimitError(f"a BD at word {int(at[bad])} of {words.size}: {int(nbytes[bad])} bytes at "
                                     f"{int(address[bad]):#x}: words inside the transaction, the address 48 bits")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def _write_loadr(self, x: np.ndarray) -> None:
        """The slots' residual slices (F_LOADR payloads, fp32) of x (S, hidden) fp32."""
        S, h8, n = x.shape[0], self.H // COLS, self.n_loadr
        lr = self.dev.view("ACT")[self.loadr:self.loadr + COLS * n * XB].reshape(COLS, n, XB)
        if self.SLOTS == 16:  # (per column [slot 16][H / 8], the slots past S zero)
            res = np.zeros((COLS, 16, h8), np.float32)
            res[:, :S] = x.reshape(S, COLS, h8).transpose(1, 0, 2)
            lr[:, :, 4 * META:] = res.reshape(COLS, n, XPAY // 4).view(np.uint8)
        else:
            lr[:, :S, 4 * META:4 * META + 4 * h8] = \
                x.reshape(S, COLS, h8).transpose(1, 0, 2).view(np.uint8).reshape(COLS, S, -1)
        self.dev.flush("ACT", self.loadr, COLS * n * XB)

    def _write_input(self, rg: InputRegion, xi: np.ndarray) -> None:
        """A plain input's x (``protocol.interleave``, as bytes) -> the x of its (first) K group's region."""
        assert xi.size <= 2 * self.SLOTS * rg.K, (xi.size, rg.K)  # (x past the group: ``_write_phase_input``)
        self.dev.view("ACT")[rg.off + rg.x0:rg.off + rg.x0 + xi.size] = xi
        self.dev.flush("ACT", rg.off + rg.x0, xi.size)

    def _write_phase_input(self, phase: tuple[int, str], x: np.ndarray, S: int) -> None:
        """A phase's plain input x (S, K) fp32 -> each K group's region its k range (a design of 16 slots: the first
        layer's input phase in groups of 2048)."""
        sp = self.sp(S, phase)
        for rg in self.inp[phase]:
            self._write_input(rg, interleave(x[:, rg.k0:rg.k0 + rg.K], sp).view(np.uint8).reshape(-1))

    def _read_input(self, rg: InputRegion, slot: int, n: int) -> np.ndarray:
        """The first n input elements of a plain input's region in the last step, of a slot ([k block][slot sp][8] bf16:
        ``protocol.interleave``): bf16 values as fp32."""
        sp, off = self.sp(self.last_s), rg.off + rg.x0
        self.dev.fetch("ACT", off, 2 * sp * n)
        v = self.dev.view("ACT")[off:off + 2 * sp * n].view(np.uint16).reshape(-1, sp, 8)[:, slot]
        return np.ascontiguousarray(v.reshape(-1)).view(bfloat16).astype(np.float32)

    def _logits(self, S: int) -> np.ndarray | Screened:
        """The last step's logits (S, vocab) bf16, the tokens' in id order (a view of the NPU's buffer, valid until the
        next dispatch). A screened head's (``screen``): fp32, the logits that matter exact (``Screened``: each slot's
        row computed when it is taken, from the NPU's buffers of this dispatch)."""
        x = self._npu_logits(S)
        if self.screen is None:
            return x
        self._lm_runs += 1
        return Screened(self.screen, x, self._lm_x(S), lambda n=self._lm_runs: self._lm_runs == n)

    def _npu_logits(self, S: int) -> np.ndarray:
        """The cores' logits of the last step (S, vocab) bf16: the LM rows of the vocabulary (an image's rows padded to
        whole C objects per column are cut off); of an image whose LM rows are not in id order (``order``: a drafter
        head's, ``decode.head``) in id order, the ids' rows, in a buffer valid until the next dispatch as the NPU's (the
        head's table rows left out)."""
        self.dev.fetch("LOGITS", 0, 2 * S * self.vocab)
        x = self.dev.view("LOGITS")[:2 * S * self.vocab].view(bfloat16).reshape(S, self.vocab)
        if (order := self.image.order) is not None:
            if self._lm_order is None:
                self._lm_order = LogitsOrder(order, self.SLOTS)
            return self._lm_order(x.view(np.uint16)).view(bfloat16)
        return x[:, :min(self.vocab, self.cfg.vocab_size)]

    def _lm_x(self, S: int) -> np.ndarray:
        """The residuals (S, hidden) the LM head read in the last dispatch of S slots (bf16 values, fp32; a copy)."""
        x = self.phase_rows((-1, "lm"), self.sp(S, (-1, "lm")), slice(0, S))[:, :self.H]
        return np.ascontiguousarray(x).view(bfloat16).astype(np.float32)

    def _clear_pads(self, sp: int) -> None:
        """Before a step whose inputs are laid out for sp slots: zero the padding k of the normed phases' inputs
        (``NORMED``: the input regions whose K, whole chunks of zero-padded weights, runs past the hidden size; the
        helper's norm squares every input element) if a step of more slots wrote there since (the layout's padding
        bytes [2 sp H, 2 sp K) of a region's x); then the layouts of fewer slots than sp are the dirty ones."""
        if self._pads is None:
            self._pads = [(rg.off, max(self.H - rg.k0, 0), rg.K) for (L, name), regs in self.inp.items()
                          if name in self.NORMED for rg in regs if rg.k0 + rg.K > self.H]
        if not self._pads:
            return
        if sp in self._dirty:
            act = self.dev.view("ACT")
            for off, lo, K in self._pads:
                a, b = off + XB + 2 * sp * lo, off + XB + 2 * sp * K
                act[a:b] = 0
                self.dev.flush("ACT", a, b - a)
        self._dirty = (self._dirty - {sp}) | {self.sp(s) for s in range(1, self.SLOTS + 1) if self.sp(s) < sp}

    def note_once(self, t0: float) -> None:
        """One-time work of the next step since ``t0`` (``time.perf_counter``): left out of its time (``once_s``)."""
        self._once_t += time.perf_counter() - t0

    def _run(self, S: int, position: int | tuple[Part, ...], logits: bool, *,
             meanwhile: Callable[[], None] | None = None,
             again: Callable[[], None] | None = None) -> np.ndarray | Screened | None:
        """Dispatch the step of S slots at ``position`` (its inputs written; several sequences' slots: its parts, the
        slots in their order): its transaction (built at its first use), patched (or patched ahead, while the previous
        step ran: ``AHEAD``); then, while it runs, the next step's (S slots at position + S, each part's after its
        own, the same logits: a decode's next step) into the other buffer, and ``meanwhile`` (host work: a drafter's
        dispatch patches its model's next step, ``patch_ahead``); the logits (``_logits``) or None. On an expert pool a
        step may run again (``mailbox``): from what it reads as it was before the run, ``again``'s part (the model's
        inputs and state) and the position's words, some of which a run rewrites in place (QSA's gather)."""
        parts = tuple(position) if isinstance(position, (tuple, list)) else None
        if parts is not None:
            if not self.SEQ:
                raise NotImplementedError(f"{type(self).__name__}: a step's slots are one sequence's")
            # (an overlay of one sequence, 16 slots: its two parts of 8 positions)
            assert sum(q.n for q in parts) == S and (len({q.seq for q in parts}) == len(parts) or self.SLOTS == 16), parts
            assert all(q.n > 0 and 0 <= q.seq < self.sequences for q in parts), parts
            position = parts

        # (from here on a position is a tuple exactly when the step has parts)
        def subs(at: int | tuple[Part, ...]) -> tuple:
            return self._join(at) if isinstance(at, tuple) else self.subs(at, S)

        def state(at: int | tuple[Part, ...], ahead: bool = False) -> tuple:
            if not isinstance(at, tuple):
                return self._ahead_state() if ahead else self._ring_state()
            return tuple(self._ring_state(q.seq) for q in at)

        def patch(st: Any, at: int | tuple[Part, ...], ahead: bool = False) -> bool:
            if not isinstance(at, tuple):
                return self._set_position(st, at, ahead=True) if ahead else self._set_position(st, at)
            return self._set_parts(st, at, ahead=ahead)

        self._clear_pads(self.sp(S))
        key = self._key(S, logits, subs(position))
        before, t = self._once_t, time.perf_counter()
        b = 0  # (the buffer of the step that runs)
        if self._ahead is not None and self._ahead.matches(key, position, state(position)):
            st, b = self._ahead.st, self._ahead.b
        else:
            st = self._transaction(key)
            patch(st, position)
        self._ahead = None
        # (one-time: the work before the step, and its patch's: all of it at the transaction's first run)
        self.once_s = before + (time.perf_counter() - t if key not in self._ran_keys else self._once_t - before)
        self._once_t = 0.0
        self._ran_keys.add(key)
        self.ready()
        if self.mailbox is None:
            self.dev.submit(st.tr)
        else:  # (returns once the last experts are in their slots)
            def rerun() -> None:
                if again is not None:
                    again()
                patch(st, position)

            self.mailbox.run(st.tr, S, rerun)
        try:
            if isinstance(position, tuple):
                for q in position:
                    self._ran(q.position, q.n, q.seq)
                nxt_at = tuple(Part(q.seq, q.position + q.n, q.n) for q in position)
            else:
                self._ran(position, S)
                nxt_at = position + S
            runs = tuple((q.position, q.n) for q in nxt_at) if isinstance(nxt_at, tuple) else ((nxt_at, S),)
            if self.AHEAD and all(p + n <= self.max_positions for p, n in runs):
                variant = self._variant() if isinstance(nxt_at, tuple) else self._variant_ahead(nxt_at, S)
                nkey = StepKey(S, logits, variant, subs(nxt_at), 1 - b)
                nxt = self._transaction(nkey)
                if patch(nxt, nxt_at, ahead=True):
                    self._ahead = AheadStep(nkey._replace(b=0), nxt_at, state(nxt_at, ahead=True), nxt, 1 - b)
                self._once_t = 0.0  # (while the step runs: none of the next step's time)
            if meanwhile is not None:
                meanwhile()
        finally:
            self.dev.wait()
        self.last_s = S
        return self._logits(S) if logits else None

    def _lm_phase(self, seq: Sequence) -> None:
        """The LM head's phase alone for one slot (``logits_of``): its weights, input fills, logits drains."""
        raise NotImplementedError

    def logits_of(self, x: np.ndarray) -> np.ndarray | ScreenedRow:
        """The LM head alone (one dispatch): the logits (vocab) bf16 of a last layer's output x (hidden), e.g. a
        prompt's last token from the prefill (a view of the NPU's buffer, valid until the next dispatch)."""
        rg = self.inp[(-1, "lm")][0]
        assert not rg.post, "the LM head reads x (not a header's residual parts)"
        if self._metas_s != (1, self.start):
            self._metas(1)
        if self._tr_lm is None:
            seq = Sequence(self.op, inputs=("X",))
            self._lm_phase(seq)
            seq.sync(fills=True)
            self._tr_lm = Transaction(self.dev, seq.words())
        self._clear_pads(self.sp(1))
        self._write_phase_input((-1, "lm"), np.asarray(x, np.float32).reshape(1, -1), 1)
        self.ready()
        self.dev.dispatch(self._tr_lm)
        return self._logits(1)[0]

    # ------------------------------------------------------------------
    # A sequence's state
    # ------------------------------------------------------------------

    def cache_rows(self) -> list[CacheRows]:
        """The KV caches in KV, per kind."""
        return []

    def read_records(self, start: int, end: int) -> HostRecords:
        """Host copies of the caches' records of positions start .. end - 1 (the groups that hold them)."""
        dev, kv, parts = self.dev, self.dev.view("KV"), []
        for offs, gb, pg in self.cache_rows():
            g0, g1 = start // pg, -(-end // pg)
            a = np.empty((len(offs), g1 - g0, gb), np.uint8)
            for i, o in enumerate(offs):
                dev.fetch("KV", o + g0 * gb, (g1 - g0) * gb)
                a[i] = kv[o + g0 * gb:o + g1 * gb].reshape(g1 - g0, gb)
            parts.append((pg, a))
        return HostRecords(start, end, parts)

    def write_records(self, records: HostRecords, start: int, end: int) -> None:
        """The caches' records of positions start .. end - 1 from ``records`` (which hold them; whole groups, so the
        positions around them in their groups too)."""
        assert records.start <= start and end <= records.end
        if end <= start:
            return
        dev, kv = self.dev, self.dev.view("KV")
        for (offs, gb, pg), (_, a) in zip(self.cache_rows(), records.parts, strict=True):
            g0, g1, r0 = start // pg, -(-end // pg), records.start // pg
            for i, o in enumerate(offs):
                kv[o + g0 * gb:o + g1 * gb] = a[i, g0 - r0:g1 - r0].reshape(-1)
                dev.flush("KV", o + g0 * gb, (g1 - g0) * gb)
        self._ahead = None

    def snapshot(self, position: int) -> Snapshot:
        """What continuing a sequence from ``position`` needs of the overlay besides its caches' records before it: the
        open records' rings (their bytes, ``vring``), the records of the groups that hold positions position - SLOTS ..
        position (the open records: after a prefill their V panels are the exact values the rings hold otherwise,
        and the steps re-encode them; a drafter's rows that are not records yet) and the last step's slot count
        (``restore``)."""
        o, n = self.rings
        self.dev.fetch("KV", o, n)
        lo, hi = max(position - self.SLOTS, 0), min(position + 1, self.max_positions)
        rings = np.empty((n,), np.uint8)
        rings[:] = self.dev.view("KV")[o:o + n]
        return Snapshot(rings, self.vring.copy(), self.last_s, (lo, hi, self.read_records(lo, hi)))

    def restore(self, snapshot: Snapshot) -> None:
        """Back to a ``snapshot`` (the caches hold the records of the positions before it)."""
        o, n = self.rings
        self.dev.view("KV")[o:o + n] = snapshot.rings
        self.dev.flush("KV", o, n)
        lo, hi, records = snapshot.open
        self.write_records(records, lo, hi)
        self.vring.assign(snapshot.vring)
        self.last_s, self._ahead = snapshot.last_s, None
