"""The apps' host-built transactions, dumped and compared: the refactoring check of the overlays' host side (``pytest
--dump-designs`` + ``design_diff.py`` check the designs): the language models' decode overlays and the media encoders on
the vision overlay, and the prefill libraries' programs.

    python tests/txn_dump.py DIR [--only REGEX]    # per app present: its overlay on a fake device, a scripted run
                                                    # (decode steps; images, a video, clips); per dispatch the
                                                    # transaction's words and digests of the host buffers the NPU reads
    python tests/txn_dump.py DIR --libraries [--only REGEX]  # per library app of ``apps.py`` (its skeleton): its
                                                    # library's blocks and every runlist key's program
    python tests/txn_dump.py --restore [--only REGEX]  # the media apps' state caches: a run that builds and saves, then
                                                    # the same run restored: identical dispatches
    python tests/txn_dump.py --diff BEFORE AFTER   # per app the first dispatch that differs, with its first differing
                                                    # operations decoded; per library its differing blocks and pieces

Each app is dumped by a process of its own, ``ARTLITE_COMPILE_JOBS`` at a time (``dump_apps``).

The fake device runs the real ``OverlayDevice``, ``Transaction`` and ``Sequence`` on numpy buffers with fixed device
addresses (in allocation order); a dispatch is recorded instead of run; the design is not compiled (its program a
stand-in, its code pages left out) and the weight image is not packed (no transaction depends on its bytes). No NPU
device is opened. A buffer of more than ``DIGEST_MAX`` bytes (the weight image, large KV caches) is recorded by size
only: the host writes into it only at load (the image) or not at all in these runs (the caches). A language model whose
file is missing runs from its skeleton (``skeletons.py``: its weights read as zeros). The vision overlay's
design compiles for real (cached builds; its role pages link from it), only its program is a stand-in, and the media
models' weights are packed as usual (their digests cover them); their state caches are bypassed.

A library (``--libraries``) is built as its app builds it (cached builds; compiled where none is) and loaded on a fake
device (``Library.load``: its control program cut into blocks, ``fused.program``). Recorded: per entry digests of its
block (the configuration, its RunOp as cut, BDs, parameters, repeat regions), and per runlist key of the prefill its
program assembled in pieces (``Assembler.bounds`` at the key's splits) on fixed buffer addresses, at position 0 and at a
later one (other splits), there with two copies of each repeat region: per piece its words' digest with its cores'
parameter words (their scratchpad slots; the values are the chunk's). Equal blocks give equal programs; a change of how
blocks are cut (their configurations) keeps the programs.
"""

import argparse
import contextlib
import hashlib
import importlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np

from artlite import _native, txn
from artlite.build_dir import Build
from artlite.decode import route as moe_route
from artlite.decode.image import TileImage
from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights
from artlite.model_config import (
    QwenConfig,
    assistant_of,
    checkpoint,
    decision_gguf,
    decision_mmproj,
    flint_gguf,
    gemma_gguf,
    gpt_oss_gguf,
    inkling_gguf,
    inkling_mmproj_of,
    lfm3_gguf,
    lfm3a_mmproj,
    lfm3vl_mmproj,
    llama_gguf,
    minicpm5_gguf,
    minicpmv_mmproj,
    moss_image_dir,
    occamy_gguf,
    qwen3_gguf,
    qwen4_gguf,
    qwen_dflash_of,
    qwen_dspine_of,
    qwen_gguf,
    qwen_mtp_of,
    sd15_dir,
    spark_gguf,
    swift_gguf,
    unsloth_qwen_gguf,
)
from artlite.operators import cdo
from artlite.overlay import OverlayDevice
from artlite.runtime import ContextArray

BASE = 1 << 40  # the first buffer's device address (then STRIDE apart: every buffer fits, addresses stay < 2^48)
STRIDE = 1 << 38
DIGEST_MAX = 256 << 20


class _Buffer:
    def __init__(self, size: int, paddr: int):
        self.size, self.paddr = size, paddr
        self._a = np.zeros(size, np.uint8)

    def map(self) -> np.ndarray:
        return self._a

    def write(self, data: np.ndarray) -> None:
        self._a[:data.size] = data

    def paddr_in(self, context: object) -> int:
        return self.paddr

    def sync_to_device(self, *args: object) -> None:
        pass

    def sync_from_device(self, *args: object) -> None:
        pass

    def sync_lines(self, *args: object) -> None:
        pass


class _Log:
    """The dispatches of a run: (label, transaction words, [(buffer size, digest or None)])."""

    def __init__(self, digests: bool = True):
        self.label, self.digests = "", digests
        self.entries: list[tuple[str, np.ndarray, list[tuple[int, str | None]]]] = []

    def record(self, insts: _Buffer, buffers: list[_Buffer]) -> None:
        w = insts.map().view(np.uint32)
        words = w[:int(w[3]) // 4].copy()  # (header word 3: the transaction's bytes)
        bufs = [(b.size, hashlib.sha256(b.map()).hexdigest()[:16] if self.digests and b.size <= DIGEST_MAX else None)
                for b in buffers]
        self.entries.append((self.label, words, bufs))


class _Device:
    def __init__(self):
        self.n = 0

    def _alloc(self, size: int, small_pages: bool = False) -> _Buffer:
        self.n += 1
        return _Buffer(size, BASE + self.n * STRIDE)

    alloc_host_buffer = alloc_user_buffer = alloc_insts_buffer = _alloc

    def alloc_host_buffers(self, sizes: list[int], small_pages: Sequence[int] = ()) -> list[_Buffer]:
        return [self._alloc(n) for n in sizes]


class _Kernel:
    def __init__(self, log: _Log):
        self.log = log

    def dispatch(self, insts: _Buffer, buffers: list[_Buffer], **kw: object) -> None:
        self.log.record(insts, buffers)

    def dispatch_async(self, insts: _Buffer, buffers: list[_Buffer], **kw: object) -> None:
        self.log.record(insts, buffers)

    def dispatch_wait(self, **kw: object) -> None:
        pass


class _NoBuild:
    """The build of a design that was not compiled."""

    def pdi(self) -> bytes:
        return b""

    def insts(self) -> np.ndarray:
        return np.zeros(0, np.uint32)


class _Program:
    def __init__(self, device: _Device, log: _Log, build: Build | _NoBuild):
        self.device, self.context, self.build = device, None, build
        self.array = ContextArray()
        self._k = _Kernel(log)

    def ensure_loaded(self) -> None:
        pass

    def kernel(self) -> _Kernel:
        return self._k

    def watch(self, words: Iterable[tuple[int, int, int]]) -> None:  # (a hang's report: none here)
        pass


@contextlib.contextmanager
def fake_npu(*, digests: bool = True) -> Iterator[Callable[[object], _Log]]:
    """Within: ``attach(op)`` gives a decode design's operator a fake program (on one fake device) and returns the log
    of its dispatches (``digests``: with its buffers' digests). The NPU's turn is a no-op, the weight image is not
    packed, what reads the compiled design (the checks of its endpoints and of the MoE routes, a drafter's turns in its
    model's hardware context) does not run."""
    with mock.patch.object(_native, "turn_enter", lambda: None), \
            mock.patch.object(_native, "turn_leave", lambda: None), \
            mock.patch.object(_native, "turn_foreign", lambda: 0), \
            mock.patch.object(TileImage, "pack", lambda self, out, **kw: False), \
            mock.patch.object(cdo, "values", lambda pdi: {}), \
            mock.patch.object(OverlayDevice, "_join", lambda self, host: None), \
            mock.patch.object(moe_route, "check_route", lambda values, cols: None):  # (the compiled design's)
        dev, log = _Device(), _Log(digests)

        def attach(op: object) -> _Log:
            op.program = _Program(dev, log, _NoBuild())
            op.check_endpoints = lambda insts: None  # (the compiled design's: none here)
            op.page_store = lambda: None  # (code pages: linked from the compiled design)
            return log

        yield attach


@contextlib.contextmanager
def fake_vision(cache: str | None = None) -> Iterator[_Log]:
    """Within: the vision overlay's devices on one fake device, the log of their dispatches. The vision design compiles
    for real (a cached build: its role pages link from it), only its program is a stand-in; the media models' state
    caches neither restore nor save (every run builds its programs; ``cache``: a directory they use, the run restores
    what an earlier one saved there); their weights pack as usual."""
    from artlite.vision import device as vision_device
    from artlite.vision import shell, state

    real = vision_device.OverlayDevice
    dev, log = _Device(), _Log()

    def overlay_device(op: object, **kw: object) -> object:
        if not isinstance(op.program, _Program):
            op.compile()
            op.program = _Program(dev, log, op.program.build)
        return real(op, **kw)

    with contextlib.ExitStack() as stack:
        for name, value in (("turn_enter", lambda: None), ("turn_leave", lambda: None), ("turn_foreign", lambda: 0)):
            stack.enter_context(mock.patch.object(_native, name, value))
        stack.enter_context(mock.patch.object(vision_device, "OverlayDevice", overlay_device))
        if cache is None:
            for name in ("load_state", "save_state"):
                stack.enter_context(mock.patch.object(shell, name, lambda *a, **kw: None))
        else:
            stack.enter_context(mock.patch.object(state, "root", lambda: cache))
        yield log


# ----------------------------------------------------------------------------------------------------------------
# The runs: per app family a scripted sequence of steps (slot counts 1 .. 4, record and group boundaries, steps without
# logits, a reset); x: fixed random embeddings
# ----------------------------------------------------------------------------------------------------------------

def _steps(long: int, most: int = 4) -> list[tuple[int, int, bool]]:
    """(S, position, logits) of a contiguous run: slot counts 1 .. 4 (``most``, if fewer) across record (8) and group (32)
    boundaries, steps without logits, then steps of the most up to ``long`` (logits every 16th)."""
    out, p = [], 0
    for S, lg in ((1, True), (4, True), (3, False), (2, True), (4, True), (4, True), (1, True), (4, True), (4, True),
                  (4, True), (2, True), (3, True), (1, False), (4, True), (3, True), (4, True), (2, True), (4, True)):
        out.append((min(S, most), p, lg))
        p += min(S, most)
    while p + most <= long:
        out.append((most, p, len(out) % 16 == 0))
        p += most
    return out


def _x(rng: np.random.Generator, S: int, H: int) -> np.ndarray:
    return rng.standard_normal((S, H)).astype(np.float32)


def _run_plain(ov: object, log: _Log, step: Callable[[np.ndarray, int, bool], object], *, lm: bool = True) -> None:
    rng = np.random.default_rng(0)
    ov.load()
    for rnd, long in enumerate((600, 40)):
        for S, p, logits in _steps(long, min(4, ov.SLOTS)):
            log.label = f"round {rnd} S={S} p={p} logits={logits}"
            step(_x(rng, S, ov.H), p, logits)
        ov.reset()
    if lm:
        log.label = "logits_of"
        ov.logits_of(_x(rng, 1, ov.H)[0])


def _llama(path: str, kv_k: str, *, readout: bool = False) -> Callable[[Callable[[object], _Log]], None]:
    """``readout``: a readout model's image (no LM head, its half regions unpaired: ``Qwen3`` of a readout model)."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.llama.image import LlamaImage
        from models.llama.overlay import LlamaOverlay
        from models.readouts import READOUT_VOCAB

        g = open_weights(path)
        ov = LlamaOverlay(g, kv_k=kv_k, image=LlamaImage(g, vocab=READOUT_VOCAB, pairs=False) if readout else None)
        log = attach(ov.op)
        _run_plain(ov, log, lambda x, p, lg: ov.step(x, p, logits=lg), lm=False)

    return run


def _run_sequences(ov: object, log: _Log, step: Callable[..., object]) -> None:
    """Three sequences on the device: alternated steps (``select``), then joint steps (parts of 1 .. 2 slots at
    separate positions, every split of the slots), one starting over in between; ``step(x, position, logits)``."""
    from artlite.decode.step import Part

    rng = np.random.default_rng(0)
    ov.load()
    pos, most = [0, 0, 0], min(4, ov.SLOTS)
    for i, S in enumerate((1, 4, 3, 2, 4, 1, 2, 3, 4, 4, 1, 3)):
        s, S = i % 3, min(S, most)
        log.label = f"sequence {s} S={S} p={pos[s]}"
        ov.select(s)
        step(_x(rng, S, ov.H), pos[s], i % 4 != 2)
        pos[s] += S
    for i in range(48):
        take = [(s, 1 + (i + s) % 2) for s in ((0, 1, 2), (2, 0), (1,), (1, 2, 0), (0, 2))[i % 5]]
        while sum(n for _, n in take) > most:
            s, n = take.pop()
            take += [(s, n - 1)] if n > 1 else []
        parts = tuple(Part(s, pos[s], n) for s, n in take)
        log.label = f"joint {i}: {parts}"
        step(_x(rng, sum(n for _, n in take), ov.H), parts, i % 5 != 3)
        for s, n in take:
            pos[s] += n
        if i == 20:  # (sequence 1 starts over)
            ov.select(1)
            ov.reset()
            pos[1] = 0


def _llama_sequences(path: str) -> Callable[[Callable[[object], _Log]], None]:
    def run(attach: Callable[[object], _Log]) -> None:
        from models.llama.overlay import LlamaOverlay

        ov = LlamaOverlay(GGUFFile(path), sequences=3)
        _run_sequences(ov, attach(ov.op), lambda x, p, lg: ov.step(x, p, logits=lg))

    return run


def _lfm(path: str) -> Callable[[Callable[[object], _Log]], None]:
    def run(attach: Callable[[object], _Log]) -> None:
        from models.lfm.overlay import LfmOverlay

        ov = LfmOverlay(GGUFFile(path))
        log = attach(ov.op)
        _run_plain(ov, log, lambda x, p, lg: ov.step(x, p, logits=lg))

    return run


def _lfm_sequences(path: str) -> Callable[[Callable[[object], _Log]], None]:
    def run(attach: Callable[[object], _Log]) -> None:
        from models.lfm.overlay import LfmOverlay

        ov = LfmOverlay(GGUFFile(path), max_positions=1024, sequences=3)
        _run_sequences(ov, attach(ov.op), lambda x, p, lg: ov.step(x, p, logits=lg))

    return run


def _gemma(path: str) -> Callable[[Callable[[object], _Log]], None]:
    def run(attach: Callable[[object], _Log]) -> None:
        from models.gemma4.gemma import BATCH
        from models.gemma4.overlay import GemmaOverlay

        ov = GemmaOverlay(GGUFFile(path), max_positions=4096 + BATCH)
        log = attach(ov.op)
        rng = np.random.default_rng(1)
        e_shape = (len(ov.layers), ov.cfg.per_layer_dim)

        def step(x: np.ndarray, p: int, lg: bool) -> None:
            e = rng.standard_normal((x.shape[0], *e_shape)).astype(np.float32)
            ov.step(x, e, p, logits=lg)

        _run_plain(ov, log, step, lm=False)

    return run


def _gemma_mtp(path: str) -> Callable[[Callable[[object], _Log]], None]:
    """Gemma with its MTP drafter (``assistant_of``: the app's default where its file is): after each model step with
    logits a draft of 3 steps at the next position (the first from the model's hidden state), the model's steps past
    the sliding window's first wrap; a reset, then again."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.gemma4.draft import GemmaDraft
        from models.gemma4.gemma import BATCH
        from models.gemma4.overlay import GemmaOverlay

        ov = GemmaOverlay(GGUFFile(path), max_positions=4096 + BATCH)
        drafter = GemmaDraft(ov, GGUFFile(assistant_of(path)))
        log = attach(ov.op)
        rng = np.random.default_rng(1)
        e_shape = (len(ov.layers), ov.cfg.per_layer_dim)
        ov.load(also=drafter.sizes)
        drafter.load()
        for rnd, long in enumerate((600, 40)):
            for S, p, lg in _steps(long):
                log.label = f"round {rnd} S={S} p={p} logits={lg}"
                ov.step(_x(rng, S, ov.H), rng.standard_normal((S, *e_shape)).astype(np.float32), p, logits=lg)
                for d in range(3) if lg else ():
                    log.label = f"draft round {rnd} p={p + S} step {d}"
                    drafter.step(_x(rng, 1, ov.H)[0], _x(rng, 1, ov.H)[0] if d == 0 else None, p + S)
            ov.reset()
            drafter.reset()

    return run


def _gemma_sequences(path: str) -> Callable[[Callable[[object], _Log]], None]:
    """(``_run_sequences``; every third step with its slots' per-layer projections given: without their phase)"""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.gemma4.overlay import GemmaOverlay

        ov = GemmaOverlay(GGUFFile(path), max_positions=1024, sequences=3)
        rng, n = np.random.default_rng(1), 0
        layers, d = len(ov.layers), ov.cfg.per_layer_dim

        def step(x: np.ndarray, p: object, lg: bool) -> None:
            nonlocal n
            n += 1
            e = rng.standard_normal((x.shape[0], layers, d)).astype(np.float32) if d else None
            kept = rng.integers(0, 1 << 16, (x.shape[0], layers, d)).astype(np.uint16) if d and n % 3 == 0 else None
            ov.step(x, e, p, logits=lg, p=kept)

        _run_sequences(ov, attach(ov.op), step)

    return run


def _flint_sequences(path: str) -> Callable[[Callable[[object], _Log]], None]:
    def run(attach: Callable[[object], _Log]) -> None:
        from models.flint.overlay import FlintOverlay

        ov = FlintOverlay(GGUFFile(path), max_positions=1024, sequences=3)
        _run_sequences(ov, attach(ov.op), lambda x, p, lg: ov.step(x, p, logits=lg))

    return run


def _flint(path: str, wrap: int) -> Callable[[Callable[[object], _Log]], None]:
    """Flint: plain steps; with its sliding-window caches a ring of ``wrap`` groups (``CacheKind.wrap``): steps of 1 .. 4
    slots across the ring's wraps (1024 and 2048 positions), a snapshot and its restore, a reset."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.flint.overlay import FlintOverlay

        ov = FlintOverlay(GGUFFile(path), max_positions=2560 if wrap else 4096, **({"wrap": wrap} if wrap else {}))
        log = attach(ov.op)
        if not wrap:
            _run_plain(ov, log, lambda x, p, lg: ov.step(x, p, logits=lg))
            return
        rng = np.random.default_rng(3)
        ov.load()
        p, i, snap = 0, 0, None
        while p + 4 <= 2300:
            S = (1, 4, 3, 2, 4)[i % 5] if p < 200 or 980 < p < 1100 or p > 2000 else 4
            log.label = f"S={S} p={p}"
            ov.step(_x(rng, S, ov.H), p, logits=i % 4 == 0)
            if p >= 1100 and snap is None:
                snap = (p + S, ov.snapshot(p + S))
            p, i = p + S, i + 1
        ov.restore(snap[1])
        log.label = f"restored S=1 p={snap[0]}"
        ov.step(_x(rng, 1, ov.H), snap[0])
        ov.reset()
        for p in range(0, 40, 4):
            log.label = f"after reset S=4 p={p}"
            ov.step(_x(rng, 4, ov.H), p)

    return run


def _minicpm5(path: str, *, kv_k: str = "single", sequences: int = 1) -> Callable[[Callable[[object], _Log]], None]:
    """MiniCPM5: steps of 1 .. 4 slots."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.minicpm5.overlay import MiniCPM5Overlay

        ov = MiniCPM5Overlay(GGUFFile(path), max_positions=1024, kv_k=kv_k, sequences=sequences)
        (_run_plain if sequences == 1 else _run_sequences)(ov, attach(ov.op), lambda x, p, lg: ov.step(x, p, logits=lg))

    return run


def _gpt_oss(path: str, *, kv_k: str = "hilo", sequences: int = 1, wrap: int = 0,
             ) -> Callable[[Callable[[object], _Log]], None]:
    """gpt-oss: steps of 1 .. 4 slots; ``wrap``: the sliding-window rings' groups, across their first two wraps, then a
    snapshot's restore."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.gpt_oss.overlay import GptOssOverlay

        ov = GptOssOverlay(GGUFFile(path), max_positions=2048 if wrap else 1024, kv_k=kv_k, sequences=sequences, wrap=wrap)
        log = attach(ov.op)

        def step(x: np.ndarray, p: int, logits: bool) -> None:
            ov.step(x, p, logits=logits)

        if sequences > 1:
            _run_sequences(ov, log, step)
            return
        if not wrap:
            _run_plain(ov, log, step, lm=False)
            return
        rng = np.random.default_rng(4)
        ov.load()
        snap = None
        for i, p in enumerate(range(0, 2 * 128 * wrap + 64, 4)):
            log.label = f"S=4 p={p}"
            step(_x(rng, 4, ov.H), p, i % 8 == 0)
            if snap is None and p >= 128 * wrap + 8:
                snap = (p + 4, ov.snapshot(p + 4))
        ov.restore(snap[1])
        log.label = f"restored S=1 p={snap[0]}"
        step(_x(rng, 1, ov.H), snap[0], False)

    return run


def _spark_sequences(path: str) -> Callable[[Callable[[object], _Log]], None]:
    def run(attach: Callable[[object], _Log]) -> None:
        from models.spark.overlay import SparkOverlay

        ov = SparkOverlay(GGUFFile(path), max_positions=1024, sequences=3)
        _run_sequences(ov, attach(ov.op), lambda x, p, lg: ov.step(x, p, logits=lg))

    return run


def _spark(path: str) -> Callable[[Callable[[object], _Log]], None]:
    """Spark-X: steps of 1 .. 8 slots across the window's start (511) and the sliding-window rings' first wrap (82
    groups: 2624 positions), a snapshot and its restore, a reset."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.spark.overlay import SparkOverlay

        ov = SparkOverlay(GGUFFile(path), max_positions=3072)
        log = attach(ov.op)
        rng = np.random.default_rng(2)
        ov.load()
        p, i, snap = 0, 0, None
        while p + 8 <= 2900:
            S = (1, 8, 3, 5, 8, 2, 7, 8, 4, 6)[i % 10] if p < 600 or p > 2600 else 8
            log.label = f"S={S} p={p}"
            ov.step(_x(rng, S, ov.H), p, logits=i % 4 == 0)
            if p >= 700 and snap is None:
                snap = (p + S, ov.snapshot(p + S))
            p, i = p + S, i + 1
        ov.restore(snap[1])
        log.label = f"restored S=1 p={snap[0]}"
        ov.step(_x(rng, 1, ov.H), snap[0])
        ov.reset()
        for p in range(0, 40, 4):
            log.label = f"after reset S=4 p={p}"
            ov.step(_x(rng, 4, ov.H), p)
        log.label = "logits_of"
        ov.logits_of(_x(rng, 1, ov.H)[0])

    return run


def _qwen_step(ov: object, rng: np.random.Generator, S: int, p: int, **kw: object) -> None:
    """A step of S random rows (Qwen4's: and of the Engram's gathered rows)."""
    eng = ov.hc.eng if ov.hc is not None else None
    rows = None if eng is None else _x(rng, S, ov.image.region(eng, "ekv").K)
    ov.step(_x(rng, S, ov.H), p, engram=rows, **kw)


def _qwen_steps(ov: object, log: _Log, rng: np.random.Generator) -> None:
    """A qwen35 overlay's main steps: committing steps, lazy steps accepting some of their tokens, a reset between rounds;
    then a prompt's hand-off (the conv states in GHDR, the rings from the prefill's caches, a snapshot restored) and,
    where steps of 8 slots may branch, branching steps."""
    for rnd in range(2):
        p = 0
        # (S, commit, accepted): committing steps, lazy steps accepting some of their tokens
        for S, commit, n in ((1, True, 1), (4, True, 4), (4, False, 2), (3, False, 3), (2, False, 1), (4, True, 4),
                             (1, False, 1), (4, False, 4), (4, False, 0), (4, True, 4), (3, False, 2)):
            S = min(S, ov.SLOTS)
            n = min(n, S)
            log.label = f"round {rnd} S={S} p={p} commit={commit} accept={n}"
            _qwen_step(ov, rng, S, p, logits=True, commit=commit)
            ov.accept(S if commit else n)
            p += S if commit else n
        while rnd == 0 and p + 4 <= 600:  # (then committing steps of 4, logits every 16th)
            S = min(4, ov.SLOTS)
            log.label = f"round {rnd} S={S} p={p} commit=True accept={S}"
            _qwen_step(ov, rng, S, p, logits=p % 64 == 0, commit=True)
            ov.accept(S)
            p += S
        ov.reset()
    # a prompt's hand-off: the prefill's conv states and open V records, a decode step after it at p0 (a block's
    # start or inside one), the states carried to a second prompt chunk and back, a snapshot restored later
    dev = ov.dev
    for p0 in (40, 45):
        ov.conv.fresh()
        for name in ("GHDR", "GSTATE"):
            if name in dev.buffers:
                dev.view(name)[:] = rng.integers(0, 256, dev.view(name).size, np.uint8)
                dev.flush(name)
        ov.vring.from_prefill.update(ov.fatt)
        p = p0
        for i, (S, commit, n) in enumerate(((3, False, 2), (4, True, 4), (2, False, 2), (4, False, 1), (1, True, 1))):
            S = min(S, ov.SLOTS)
            n = min(n, S)
            log.label = f"prompt {p0} S={S} p={p} commit={commit} accept={n}"
            _qwen_step(ov, rng, S, p, logits=True, commit=commit)
            ov.accept(S if commit else n)
            p += S if commit else n
            if i == 1:
                snap, snap_at = ov.snapshot(p), p
        digest, arrays = hashlib.sha256(), {**snap.extra, "rings": snap.rings}  # (the snapshot's arrays by name)
        for k in sorted(arrays):
            if isinstance(arrays[k], np.ndarray):
                digest.update(arrays[k].tobytes())
        ov.restore(snap)
        p = snap_at
        for S, commit, n in ((4, True, 4), (4, False, 3)):
            S = min(S, ov.SLOTS)
            n = min(n, S)
            log.label = f"restored {digest.hexdigest()[:8]} S={S} p={p} commit={commit} accept={n}"
            _qwen_step(ov, rng, S, p, logits=True, commit=commit)
            ov.accept(S if commit else n)
            p += S if commit else n
        while p % 8 or ov.cur.nrep:  # (a prefill continues from a block's start: the states fully accepted)
            _qwen_step(ov, rng, 1, p, logits=False, commit=True)
            ov.accept(1)
            p += 1
        ov.conv.for_prefill()
        log.label = f"after a prompt chunk p={p}"
        _qwen_step(ov, rng, min(4, ov.SLOTS), p, logits=True, commit=True)
        ov.accept(min(4, ov.SLOTS))
        ov.reset()
    if getattr(ov, "can_branch", False):  # (steps of 8: chains and trees of two branches inside the slots' 8 positions)
        p, cands = 0, ((0, 1), (1, 2), (3, 2), (5, 2), (0, 2), (2, 1), (4, 1), (6, 1))
        for i in range(24):
            branch = next(((c, L) for c, L in cands[i % len(cands):] + cands[:i % len(cands)]
                           if p % 8 + c + L <= 7), None) if i % 5 != 4 else None
            n = (5, 3, 6, 2, 7, 1)[i % 6]
            log.label = f"branch S=8 p={p} branch={branch} accept={n}"
            _qwen_step(ov, rng, 8, p, logits=True, commit=False, branch=branch)
            ov.accept(n)
            p += n
        ov.reset()


def _qwen_readout(path: str) -> Callable[[Callable[[object], _Log]], None]:
    """A causal qwen35 readout model's steps (a prompt's tokens no chunk takes) on its image: no LM head, its half
    regions unpaired, no drafter (``Qwen`` of a readout model)."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.qwen35.image import QwenImage
        from models.qwen35.overlay import QwenOverlay
        from models.readouts import READOUT_VOCAB

        g = open_weights(path)
        ov = QwenOverlay(g, max_positions=4096, image=QwenImage(g, mtp=False, vocab=READOUT_VOCAB, pairs=False),
                         drafts=False)
        log = attach(ov.op)
        ov.load()
        _qwen_steps(ov, log, np.random.default_rng(2))

    return run


def _qwen(path: str, *, draft: str | None = None, dflash: str | None = None, spine: bool = False
          ) -> Callable[[Callable[[object], _Log]], None]:
    """A qwen35 model's run; ``draft``: its MTP drafter ("": the file's own block, else a drafter file), ``dflash``: a
    block drafter's file, DFlash2's or (``spine``) DSpine's on the model's design of 16 slots (the drafter's steps follow
    the model's)."""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.qwen35.draft import QwenDraft, draft_formats, draft_gate_up
        from models.qwen35.overlay import QwenOverlay
        from models.qwen35.qwen import app_image, block_drafter, drafts_eight

        gguf = open_weights(path)
        mtp = GGUFFile(draft) if draft else None
        if dflash:  # (the image ``NpuQwen`` lays out: the drafter's head rows; DSpine's model on the design of 16 slots)
            cfg = QwenConfig.from_gguf(gguf)
            image = app_image(gguf, cfg, mtp=False, dflash=dflash, eight=drafts_eight(gguf, cfg))
            ov = QwenOverlay(gguf, max_positions=4096, image=image, drafts=True, slots=16 if spine else None)
        elif draft is not None:
            ov = QwenOverlay(gguf, max_positions=4096, drafts=True, formats=draft_formats(mtp) if mtp else (),
                             gate_up=draft_gate_up(mtp) if mtp else ())
        else:
            ov = QwenOverlay(gguf, max_positions=4096)
        log = attach(ov.op)
        rng = np.random.default_rng(2)
        ov.load()
        if draft is not None:
            drafter = QwenDraft(ov, mtp)
            drafter.load()
            _qwen_mtp(ov, drafter, log, rng)
        elif dflash:
            drafter = block_drafter(ov, dflash)
            attach(drafter.op)
            drafter.load()
            (_qwen_dspine if spine else _qwen_dflash)(ov, drafter, log, rng)
        else:
            _qwen_steps(ov, log, rng)

    return run


def _qwen4(app: str) -> Callable[[Callable[[object], _Log]], None]:
    """Qwen4's run with its MTP block or its DFlash2 drafter, as ``apps.unbuilt`` gives the app (the drafter's steps follow
    the model's)."""
    def run(attach: Callable[[object], _Log]) -> None:
        with _apps()[0].unbuilt(app) as b:
            ov, pf, rng = b.overlay, b.prefill, np.random.default_rng(2)
            log = attach(ov.op)
            ov.load()
            drafter = pf.fp.d if pf.fp is not None else pf.dp.d
            if pf.fp is not None:
                attach(drafter.op)
            drafter.load()
            (_qwen_dflash if pf.fp is not None else _qwen_mtp)(ov, drafter, log, rng)

    return run


def _qwen_mtp(ov: object, drafter: object, log: _Log, rng: np.random.Generator) -> None:
    """The MTP drafter's steps (its rows: [token embedding | the model's hidden state before]), between the model's: a
    step of every slot count, with and without logits, then the main steps."""
    for rnd in range(2):
        p = 0
        for S, lg in ((1, True), (2, False), (4, True), (3, True), (ov.SLOTS, True), (1, False), (ov.SLOTS, False),
                      (2, True), (1, True), (4, False)):
            S = min(S, ov.SLOTS)
            log.label = f"draft round {rnd} S={S} p={p} logits={lg}"
            drafter.step(_x(rng, S, ov.H), _x(rng, S, drafter.h_width), p, logits=lg)
            p += S
        p = 0
        for S, n in ((1, 1), (4, 3), (ov.SLOTS, 5), (2, 2), (4, 1)):
            S, n = min(S, ov.SLOTS), min(n, S)
            log.label = f"model round {rnd} S={S} p={p}"
            _qwen_step(ov, rng, S, p, logits=True, commit=S == 1)
            ov.accept(S if S == 1 else n)
            p += n
            log.label = f"draft after round {rnd} S={n} p={p - n}"
            drafter.step(_x(rng, n, ov.H), _x(rng, n, drafter.h_width), p - n, logits=True)
        drafter.reset()
        ov.reset()
    _qwen_steps(ov, log, rng)


def _qwen_dflash(ov: object, drafter: object, log: _Log, rng: np.random.Generator) -> None:
    """The DFlash2 drafter's dispatches: the injection of the kept rows of a model's step (S slots, ``keep`` of them,
    from the slots ``src`` where they are not the first: ``DFlashDrafting.move_taps``) with the block, an injection alone,
    a block alone, rings wrapping past their window."""
    from types import SimpleNamespace

    from models.dflash import DFlashDrafting, Injection

    H = ov.H
    for rnd in range(2):
        p = 0
        if rnd:  # (a prompt's end at 2300: the ring's slots wrap within the rounds)
            ov.conv.fresh()
            ov.vring.from_prefill.update(ov.fatt)
            p = drafter.next = 2300
        # (S, keep, whether a block follows, the slots of the kept rows when not the first ones)
        rounds = [(1, 1, True, None), (8, 5, True, None), (8, 8, True, None), (8, 3, False, None), (4, 4, True, None),
                  (8, 6, True, [0, 1, 2, 5, 6, 7]), (8, 7, True, [1, 2, 3, 4, 5, 6, 7]), (2, 2, True, None)]
        rounds += [(8, 8, True, None)] * (14 if rnd else 20)
        for S, keep, block, src in rounds:
            log.label = f"model step S={S} p={p} accept={keep}"
            _qwen_step(ov, rng, S, p, logits=False, commit=S == 1)
            ov.accept(keep)
            if src is not None:
                fd = DFlashDrafting(SimpleNamespace(overlay=ov, dflash=drafter, cfg=ov.cfg))
                fd.inj = Injection(S, keep, p, src)
                fd.move_taps()
            log.label = f"dflash S={S} keep={keep} q={p} block={block} p={p + keep}"
            drafter.step(S, keep, p, _x(rng, 8, H) if block else None, p + keep)
            p += keep
        log.label = f"dflash block alone p={p}"
        drafter.step(0, 0, 0, _x(rng, 8, H), p)
        drafter.reset()
        ov.reset()
    _qwen_steps(ov, log, rng)


def _qwen_dspine(ov: object, drafter: object, log: _Log, rng: np.random.Generator) -> None:
    """The DSpine drafter's dispatches on the model's design of 16 slots: the injection of the kept rows of a model's step
    (S slots, ``keep`` of them; past 8 the attention core's two parts) with the block of 16 (its anchor's code), an
    injection alone, a block alone."""
    H = ov.H
    p = 0
    rounds = [(1, 1, True), (16, 11, True), (16, 16, True), (12, 3, False), (9, 9, True), (8, 8, True), (16, 6, True),
              (2, 2, True), (10, 8, True)]
    rounds += [(16, 16, True)] * 12
    for i, (S, keep, block) in enumerate(rounds):
        log.label = f"model step S={S} p={p} accept={keep}"
        _qwen_step(ov, rng, S, p, logits=False, commit=S == 1)
        ov.accept(keep)
        log.label = f"dspine S={S} keep={keep} q={p} block={block} p={p + keep}"
        drafter.step(S, keep, p, _x(rng, 16, H) if block else None, p + keep, anchor=1000 + i)
        p += keep
    log.label = f"dspine block alone p={p}"
    drafter.step(0, 0, 0, _x(rng, 16, H), p, anchor=7)
    drafter.reset()
    ov.reset()
    _qwen_steps(ov, log, rng)


def _image(rng: np.random.Generator, w: int, h: int) -> object:
    from PIL import Image

    return Image.fromarray(rng.integers(0, 256, (h, w, 3), np.uint8))


def _vision(pkg: str, sizes: tuple[tuple[int, int], ...], *, video: tuple[int, int] | None = None,
            frames: int = 3) -> Callable[[str], Callable[[_Log], None]]:
    """An image encoder's run: images of ``sizes`` (w, h); ``video``: then ``frames`` frames of that size (in pairs, an
    odd last one alone)."""
    def make(path: str) -> Callable[[_Log], None]:
        def run(log: _Log) -> None:
            npu = importlib.import_module(f"models.{pkg}.npu")
            rng = np.random.default_rng(3)
            log.label = "load"
            enc = npu.NpuVision(path)
            for w, h in sizes:
                log.label = f"image {w}x{h}"
                enc.embeddings(_image(rng, w, h))
            if video is not None:
                log.label = f"video {frames} frames {video[0]}x{video[1]}"
                enc.pairs(rng.integers(0, 256, (frames, video[1], video[0], 3), np.uint8))

        return run

    return make


def _audio(path: str) -> Callable[[_Log], None]:
    def run(log: _Log) -> None:
        from models.lfm3a.npu import NpuAudio

        rng = np.random.default_rng(4)
        log.label = "load"
        enc = NpuAudio(path)
        for seconds in (1.5, 7.0):
            log.label = f"clip {seconds} s"
            enc.embeddings((0.1 * rng.standard_normal(int(16000 * seconds))).astype(np.float32))

    return run


def _diffusion(path: str) -> Callable[[_Log], None]:
    """Stable Diffusion 1.5's UNet step (two timesteps, a new context between them) and VAE decode."""
    def run(log: _Log) -> None:
        from models.sd15 import npu

        rng = np.random.default_rng(5)
        log.label = "load"
        unet, vae = npu.load(path)
        context = rng.standard_normal((2, 77, 768)).astype(np.float32)
        latents = rng.standard_normal((2, 4, 64, 64)).astype(np.float32)
        for step, t in enumerate((981.0, 481.0)):
            log.label = f"unet step {step}"
            unet(latents, t, context)
        log.label = "unet new context"
        unet(latents, 1.0, context + 1.0)
        log.label = "vae"
        vae(latents[:1])

    return run


def _qwen_sequences(path: str) -> Callable[[Callable[[object], _Log]], None]:
    """(``_run_sequences``; the image as a model of several sequences takes it: no MTP block. A joint step's tokens:
    accepted, each sequence's first slot)"""
    def run(attach: Callable[[object], _Log]) -> None:
        from models.qwen35.image import QwenImage
        from models.qwen35.overlay import QwenOverlay

        gguf = GGUFFile(path)
        ov = QwenOverlay(gguf, max_positions=1024, sequences=3,
                         image=QwenImage(gguf, QwenConfig.from_gguf(gguf), mtp=False))

        def step(x: np.ndarray, p: object, lg: bool) -> None:
            ov.step(x, p, logits=lg)
            for q in p if isinstance(p, tuple) else ():
                ov.accept(q.n, q.seq)

        _run_sequences(ov, attach(ov.op), step)

    return run


MEDIA_APPS: dict[str, tuple[str, Callable[[str], Callable[[_Log], None]]]] = {
    "qwen3vl-d3-lite": (decision_mmproj("d3-lite"), _vision("qwen3vl", ((224, 224), (640, 480)))),
    "minicpmv-4.7": (minicpmv_mmproj(), _vision("minicpmv", ((448, 448), (1024, 640)))),
    "lfm3vl-2B": (lfm3vl_mmproj(), _vision("lfm3vl", ((256, 256), (640, 480)), video=(320, 256))),
    "lfm3vl-2B-packed": (lfm3vl_mmproj(), _vision("lfm3vl", ((256, 256),), video=(256, 224), frames=5)),  # (two pairs
    # of 56 tokens a run: ``Layout.two``)
    "inkling2v": (inkling_mmproj_of(inkling_gguf()) or "", _vision("inkling2v", ((224, 224), (640, 480)))),
    "lfm3a-audio-2B": (lfm3a_mmproj(), _audio),
    "sd15": (sd15_dir(), lambda path: _diffusion(path)),
}

APPS: dict[str, tuple[str, Callable[[str], Callable[[Callable[[object], _Log]], None]]]] = {
    "llama-1B-Q4_K_M": (llama_gguf("Q4_K_M", "1B"), lambda p: _llama(p, "single")),
    "llama-1B-Q4_K_M-hilo": (llama_gguf("Q4_K_M", "1B"), lambda p: _llama(p, "hilo")),
    "llama-3B-Q4_K_M": (llama_gguf("Q4_K_M", "3B"), lambda p: _llama(p, "single")),
    "llama-3B-Q4_K_M-sequences": (llama_gguf("Q4_K_M", "3B"), _llama_sequences),
    "llama-8B-Q4_K_S": (llama_gguf("Q4_K_S", "8B"), lambda p: _llama(p, "single")),
    "qwen3-0.6B-Q4_1": (qwen3_gguf("0.6B"), lambda p: _llama(p, "hilo")),
    "qwen3-0.6B-PARO": (checkpoint("qwen3-0.6B-paro"), lambda p: _llama(p, "hilo")),  # (a checkpoint directory)
    "qwen3-embedding-4B-Q4_K_M": (qwen3_gguf("embedding-4B"), lambda p: _llama(p, "hilo")),  # (half regions in pairs)
    "qwen3-embedding-4B-Q4_K_M-readout": (qwen3_gguf("embedding-4B"), lambda p: _llama(p, "hilo", readout=True)),
    "gemma-E4B-Q4_0": (gemma_gguf("Q4_0"), _gemma),
    "gemma-E4B-Q4_0-sequences": (gemma_gguf("Q4_0"), _gemma_sequences),
    "gemma-E4B-Q4_0-mtp": (gemma_gguf("Q4_0"), _gemma_mtp),
    "qwen-1B-Q4_K_M": (qwen_gguf("Q4_K_M", "1B"), _qwen),
    "kev-4B": (decision_gguf("kev"), _qwen),  # (half regions in pairs, a design of 4 slots)
    "kev-4B-Q4_K_M": (decision_gguf("kev"), _qwen_readout),
    "moss-image-text-encoder": (os.path.join(moss_image_dir(), "text_encoder"), _qwen_readout),
    "qwen-4B-Q4_K_M": (qwen_gguf("Q4_K_M", "4B"), _qwen),
    "qwen-0.8B-IQ4_NL": (qwen_gguf("IQ4_NL", "0.8B", org="unsloth"), _qwen),
    "qwen-9B-Q4_K_M": (qwen_gguf("Q4_K_M", "9B"), _qwen),
    "qwen3.5-0.8B-PARO": (checkpoint("qwen3.5-0.8B-paro"), _qwen),  # (a checkpoint directory: its inputs rotated)
    "qwen-27B-Q4_K_M": (qwen_gguf("Q4_K_M", "27B"), _qwen),
    "qwen-27B-Q4_K_M-sequences": (qwen_gguf("Q4_K_M", "27B"), _qwen_sequences),
    "qwen-35B-A3B-Q4_K_M": (qwen_gguf("Q4_K_M", "35B-A3B"), _qwen),
    "occamy-1.0-APEX": (occamy_gguf(), _qwen),
    "swift-1.5-APEX": (swift_gguf(), _qwen),
    "qwen-35B-A3B-mtp": (qwen_gguf("Q4_K_M", "35B-A3B"), lambda p: _qwen(p, draft=qwen_mtp_of(p))),
    "swift-1.5-APEX-mtp": (swift_gguf(), lambda p: _qwen(p, draft="")),
    "qwen-3.8-27B-dflash": (qwen_gguf("Q4_K_M", "3.8-27B"), lambda p: _qwen(p, dflash=qwen_dflash_of(p))),
    "qwen-3.8-27B-dspine": (qwen_gguf("Q4_K_M", "3.8-27B"), lambda p: _qwen(p, dflash=qwen_dspine_of(p), spine=True)),
    "qwen-3.8-27B-UD-IQ4_XS-dflash": (unsloth_qwen_gguf("UD-IQ4_XS"), lambda p: _qwen(p, dflash=qwen_dflash_of(p))),
    **{app: (qwen4_gguf(), lambda _, app=app: _qwen4(app))
       for app in ("qwen4-35B-A3B-UD-IQ4_XS", "qwen4-35B-A3B-UD-IQ4_XS-dflash", "qwen4-35B-A3B-UD-IQ4_XS-dflash-pool")},
    "lfm3-QAD-Q4_0": (lfm3_gguf("QAD-Q4_0"), _lfm),
    "lfm3-Q4_K_M": (lfm3_gguf("Q4_K_M"), _lfm),
    "lfm3-QAD-Q4_0-sequences": (lfm3_gguf("QAD-Q4_0"), _lfm_sequences),
    "spark-4B-Q4_K_M": (spark_gguf("4B"), _spark),
    "spark-1.7B-Q4_K_M": (spark_gguf("1.7B"), _spark),
    "spark-1.7B-Q4_K_M-sequences": (spark_gguf("1.7B"), _spark_sequences),
    "spark-4B-bartowski-Q4_K_M": (spark_gguf("4B", "Q4_K_M", "bartowski"), _spark),
    "flint-int4": (flint_gguf(), lambda p: _flint(p, 0)),
    "flint-int4-ring": (flint_gguf(), lambda p: _flint(p, 16)),
    "flint-int4-sequences": (flint_gguf(), _flint_sequences),
    "minicpm5-Q4_K_M": (minicpm5_gguf(), _minicpm5),
    "minicpm5-Q4_K_M-hilo": (minicpm5_gguf(), lambda p: _minicpm5(p, kv_k="hilo")),
    "minicpm5-Q4_K_M-sequences": (minicpm5_gguf(), lambda p: _minicpm5(p, sequences=3)),
    "minicpm5-1B-Q4_K_M": (minicpm5_gguf(size="1B"), lambda p: _llama(p, "single")),
    "minicpm5-1B-Q4_K_M-hilo": (minicpm5_gguf(size="1B"), lambda p: _llama(p, "hilo")),
    "minicpm5-2B-Q4_K_M": (minicpm5_gguf(size="2B"), lambda p: _llama(p, "single")),
    "gpt-oss-Q4_K_M": (gpt_oss_gguf(), _gpt_oss),
    "gpt-oss-Q4_K_M-single": (gpt_oss_gguf(), lambda p: _gpt_oss(p, kv_k="single")),
    "gpt-oss-Q4_K_M-ring": (gpt_oss_gguf(), lambda p: _gpt_oss(p, wrap=4)),
    "gpt-oss-Q4_K_M-sequences": (gpt_oss_gguf(), lambda p: _gpt_oss(p, sequences=3)),
}


def _record(path: str, make: Callable[[str], Callable[[Callable[[object], _Log]], None]]) -> _Log:
    """The dispatches of an app's run on the fake device."""
    with fake_npu() as attach:
        logs: list[_Log] = []

        def attach_logged(op: object) -> _Log:
            logs.append(attach(op))
            return logs[-1]

        make(path)(attach_logged)
    return logs[0]


def _record_media(path: str, make: Callable[[str], Callable[[_Log], None]], cache: str | None = None) -> _Log:
    with fake_vision(cache) as log:
        make(path)(log)
    return log


def restore_check(only: str | None) -> int:
    """Per media app: a run that builds and saves its state, then the same run restored from it, on fresh fake devices;
    their dispatches' words and buffers must be identical."""
    bad = 0
    for app, (path, make) in MEDIA_APPS.items():
        if (only and not re.search(only, app)) or not os.path.exists(path):
            continue
        with tempfile.TemporaryDirectory() as cache:
            built = _record_media(path, make, cache).entries
            assert any(os.scandir(cache)), f"{app}: no state saved"
            from artlite.vision import shell

            def no_save(*a: object, **kw: object) -> None:
                raise AssertionError("the state was rebuilt, not restored")

            with mock.patch.object(shell, "save_state", no_save):
                restored = _record_media(path, make, cache).entries
        same = len(built) == len(restored) and all(
            a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2] == b[2] for a, b in zip(built, restored, strict=True))
        print(f"{app}: restored run {'identical' if same else 'DIFFERS'} ({len(built)} / {len(restored)} dispatches)")
        bad += not same
    return 1 if bad else 0


# ----------------------------------------------------------------------------------------------------------------
# The prefill libraries (``--libraries``): per library app of ``apps.py`` its blocks and programs (module docstring)
# ----------------------------------------------------------------------------------------------------------------

LATER = 16384  # the later position of a key's second program (the last a chunk of its size starts at, if fewer)


def _apps() -> tuple[ModuleType, ModuleType]:
    """``tests.apps`` and ``tests.skeletons`` (this file run as a script: its directory is on sys.path, the package's not)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("tests.apps"), importlib.import_module("tests.skeletons")


def _digest(*parts: object) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()[:16]


def _block(blk: object) -> dict[str, object]:
    """A library block's parts (``program.Block``), each as a digest: its configurations without their first four words,
    the PDI load that ``Assembler.assemble`` writes."""
    run, reg, q = blk.run, blk.regions, blk.quiet
    return {"config": _digest(blk.config[4:], blk.n_config),
            "run": _digest(run.words, run.n_ops), "bd_words": _digest(run.bd_words), "params": _digest(run.params),
            "bd_arg": _digest(blk.bd_arg), "bd_rel": _digest(blk.bd_rel), "design": blk.design,
            "packets": _digest(*(x for w, p in blk.packets for x in (w, p))), "ports": _digest(sorted(
                (t, sorted(r.items())) for t, r in blk.ports.items())),
            "quiet": None if q is None else _digest(
                q.config[4:], q.n_config, *(x for w, p in q.packets for x in (w, p)), sorted(q.tiles), sorted(q.cores),
                sorted((t, sorted(r.items())) for t, r in q.ports.items()), q.early, q.far,
                sorted((t, sorted(k)) for t, k in q.dma_locks.items())),
            "regions": None if reg is None else _digest(reg.run.words, reg.run.n_ops, reg.run.bd_words, reg.run.params,
                                                        reg.bd_arg, reg.bd_rel, reg.spans, reg.ops)}


def _fake_buffers(runlists: Iterable[list[tuple]]) -> dict[str, SimpleNamespace]:
    """A buffer per name the runlists address, as large as its largest reference, at fixed addresses (in the order of
    first reference, 1 MB apart)."""
    from artlite.operators.fused.layout import parse_name

    need: dict[str, int] = {}
    for rl in runlists:
        for op, *names in rl:
            for spec, name in zip(op.get_arg_spec(), names, strict=True):
                base, start, end = parse_name(name)
                need[base] = max(need.get(base, 0), start + spec.nbytes if end is None else end)
    out, at = {}, BASE
    for name, n in need.items():
        out[name] = SimpleNamespace(size=n, paddr=at)
        at += (-(-n >> 20) + 1) << 20
    return out


def _pieces(asm: object, items: list, cuts: Iterable[int]) -> list[list]:
    """A program's pieces as ``Library.run`` dispatches them (from parity 1, a fresh assembler's): per piece its items'
    bounds, words and the digest of its words and its cores' parameter words."""
    from artlite.operators.fused.program import PIECE_BYTES

    bounds = asm.bounds(items, set(cuts), PIECE_BYTES)
    asm.parity, out = 1, []
    for a, b in itertools.pairwise(bounds):
        words = asm.assemble(items[a:b])
        out.append([a, b, int(words.size), _digest(words, asm.params)])
    return out


def _programs(pf: object, lib: object) -> list[dict[str, object]]:
    """Every runlist key's program at position 0 and at a later one (with two copies of each repeat region)."""
    from artlite.prefill.chunks import PIECE_BUDGET_S

    asm, bufs, out = lib._asm, _fake_buffers(pf.runlists.values()), []
    for key, rl in pf.runlists.items():
        T = key if isinstance(key, int) else key[1]
        entries = [e for e, _ in lib.items(rl, bufs)]
        reps = {rl[i][0]: 2 for i, e in enumerate(entries) if asm.blocks[e].regions is not None}
        later = min(LATER, pf.ov.max_positions - T) // pf.group * pf.group
        for p0, repeats in ((0, None), *(((later, reps or None),) if later > 0 else ())):
            cuts = pf._cuts(T, p0, None if isinstance(key, int) else key, PIECE_BUDGET_S)
            out.append({"key": repr(key), "p0": p0, "repeats": 2 if repeats else 0,
                        "pieces": _pieces(asm, lib.items(rl, bufs, repeats=repeats), cuts)})
    return out


def _library(app: str) -> dict[str, object] | None:
    """An app's library (None: the app has none): built (``apps.py``'s builder from its skeleton, the library alone
    compiled), loaded on a fake device, its blocks and programs."""
    from artlite import parallel_compile

    apps, _ = _apps()
    if not apps.APPS[app][0]:  # (no model file: the vision and the DiT overlay)
        return None
    with apps.unbuilt(app) as b:
        pf = b.prefill
    if pf is None:
        return None
    parallel_compile.compile_all([pf.lib])
    with mock.patch("artlite.Device", _Device):
        lib = pf.lib.load()
    blocks = [{"class": type(op).__name__, **_block(lib._asm.blocks[e])} for e, (op, *_) in enumerate(lib.runlist)]
    return {"blocks": blocks, "programs": _programs(pf, lib)}


def dump_libraries(out: str, only: str | None) -> None:
    os.makedirs(out, exist_ok=True)
    apps, _ = _apps()
    for app in apps.APPS:
        if only and not re.search(only, app):
            continue
        t0 = time.perf_counter()
        try:
            got = _library(app)
        except AssertionError as e:  # (a cut the assembler refuses: ``fused.repeat.unroll``'s copies)
            print(f"{app}: FAILED: {e}", flush=True)
            continue
        if got is None:
            continue
        with open(os.path.join(out, f"lib-{app}.json"), "w") as f:
            json.dump(got, f, indent=0)
        pieces = sum(len(p["pieces"]) for p in got["programs"])
        print(f"{app}: {len(got['blocks'])} blocks, {len(got['programs'])} programs ({pieces} pieces), "
              f"{time.perf_counter() - t0:.1f} s", flush=True)


def dump(out: str, only: str | None) -> None:
    os.makedirs(out, exist_ok=True)
    runs = [(app, path, lambda p, m=make: _record(p, m)) for app, (path, make) in APPS.items()]
    runs += [(app, path, lambda p, m=make: _record_media(p, m)) for app, (path, make) in MEDIA_APPS.items()]
    for app, path, record in runs:
        if only and not re.search(only, app):
            continue
        if not os.path.exists(path) and app in APPS:
            with contextlib.suppress(FileNotFoundError):
                path = _apps()[1].path(path)
        if not os.path.exists(path):
            print(f"{app}: {path} missing, skipped")
            continue
        entries = record(path).entries
        np.savez_compressed(os.path.join(out, f"{app}.npz"), *[w for _, w, _ in entries])
        with open(os.path.join(out, f"{app}.json"), "w") as f:
            json.dump([{"label": lb, "words": hashlib.sha256(w).hexdigest()[:16], "n": int(w.size), "buffers": bufs}
                       for lb, w, bufs in entries], f, indent=0)
        print(f"{app}: {len(entries)} dispatches, {sum(w.size for _, w, _ in entries) * 4 >> 10} KB of words")


def _entries(d: str, name: str) -> list[dict]:
    with open(os.path.join(d, name)) as f:
        return json.load(f)


def _first_ops(a: np.ndarray, b: np.ndarray, n: int = 3) -> str:
    oa, ob = txn.op_offsets(a[4:]), txn.op_offsets(b[4:])
    for i, ((pa, ca), (pb, cb)) in enumerate(zip(oa, ob, strict=False)):
        na = (oa[i + 1][0] if i + 1 < len(oa) else a.size - 4) - pa
        nb = (ob[i + 1][0] if i + 1 < len(ob) else b.size - 4) - pb
        if ca != cb or not np.array_equal(a[4 + pa:4 + pa + na], b[4 + pb:4 + pb + nb]):
            da, db = txn.decode(a), txn.decode(b)
            return f"operation {i} of {len(oa)} / {len(ob)}: {da[i:i + n]} vs {db[i:i + n]}"
    return f"operation counts {len(oa)} vs {len(ob)}"


def _diff_library(app: str, a: dict, b: dict) -> int:
    """A library's blocks and programs before / after: what differs (1) or that all are identical (0)."""
    msgs = []
    if len(a["blocks"]) != len(b["blocks"]):
        msgs.append(f"{len(a['blocks'])} vs {len(b['blocks'])} blocks")
    blocks = [(e, x["class"], [k for k in x if x[k] != y.get(k)])
              for e, (x, y) in enumerate(zip(a["blocks"], b["blocks"], strict=False)) if x != y]
    if blocks:
        msgs.append(f"{len(blocks)} of {len(a['blocks'])} blocks differ (" + "; ".join(
            f"entry {e} {c}: {', '.join(k)}" for e, c, k in blocks[:4]) + (", ..." if len(blocks) > 4 else "") + ")")
    pa, pb = a["programs"], b["programs"]
    if [(p["key"], p["p0"]) for p in pa] != [(p["key"], p["p0"]) for p in pb]:
        msgs.append("other runlist keys")
    else:
        progs = [(x, y) for x, y in zip(pa, pb, strict=True) if x != y]
        if progs:
            x, y = progs[0]
            i = next((i for i, (u, v) in enumerate(zip(x["pieces"], y["pieces"], strict=False)) if u != v),
                     min(len(x["pieces"]), len(y["pieces"])))
            at = x["pieces"][i] if i < len(x["pieces"]) else None
            msgs.append(f"{len(progs)} of {len(pa)} programs differ (first: key {x['key']} at {x['p0']}, piece {i} of "
                        f"{len(x['pieces'])} / {len(y['pieces'])}" + (f": items {at[0]}..{at[1]})" if at else ")"))
    if msgs:
        print(f"{app}: " + "; ".join(msgs))
        return 1
    print(f"{app}: {len(a['blocks'])} blocks, {len(pa)} programs ({sum(len(p['pieces']) for p in pa)} pieces) "
          "identical")
    return 0


def diff(before: str, after: str) -> int:
    bad = 0
    for name in sorted(f for f in os.listdir(before) if f.endswith(".json")):
        app = name[:-5]
        if not os.path.exists(os.path.join(after, name)):
            print(f"{app}: only before")
            bad += 1
            continue
        if name.startswith("lib-"):
            with open(os.path.join(before, name)) as fa, open(os.path.join(after, name)) as fb:
                bad += _diff_library(app, json.load(fa), json.load(fb))
            continue
        ea, eb = _entries(before, name), _entries(after, name)
        if len(ea) != len(eb):
            print(f"{app}: {len(ea)} vs {len(eb)} dispatches")
            bad += 1
        for i, (x, y) in enumerate(zip(ea, eb, strict=False)):
            if x == y:
                continue
            bad += 1
            msg = f"{app}: dispatch {i} ({x['label']} / {y['label']}) differs"
            if x["words"] != y["words"]:
                wa = np.load(os.path.join(before, f"{app}.npz"))[f"arr_{i}"]
                wb = np.load(os.path.join(after, f"{app}.npz"))[f"arr_{i}"]
                msg += f": words, {_first_ops(wa, wb)}"
            if x["buffers"] != y["buffers"]:
                msg += f": buffers {[j for j, (p, q) in enumerate(zip(x['buffers'], y['buffers'], strict=False)) if p != q]}"
            print(msg)
            break
        else:
            if len(ea) == len(eb):
                print(f"{app}: {len(ea)} dispatches identical")
    for name in sorted(f for f in os.listdir(after) if f.endswith(".json") and not os.path.exists(os.path.join(before, f))):
        print(f"{name[:-5]}: only after")
        bad += 1
    return 1 if bad else 0


def dump_apps(out: str, *, libraries: bool, only: str | None) -> int:
    """``dump`` / ``dump_libraries`` of each selected app in a process of its own (``--app``), ``ARTLITE_COMPILE_JOBS``
    at a time (default: one per CPU), numpy's BLAS on one thread in each: a process's BLAS starts a thread per CPU,
    and the processes' threads together stall each other (a PARO image's inverses: 47 s alone, 47 min among 32 such
    processes). Their builds share the machine's CPUs (``admission.cpus``). Returns the failed processes'
    count."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from artlite import parallel_compile

    names = list(_apps()[0].APPS) if libraries else [*APPS, *MEDIA_APPS]
    names = [n for n in names if not only or re.search(only, n)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, os.path.abspath(__file__), out, *(["--libraries"] if libraries else [])]
    failed = 0
    with ThreadPoolExecutor(max(1, min(parallel_compile.jobs(), len(names)))) as pool:
        runs = {pool.submit(subprocess.run, [*cmd, "--app", n], env=env, capture_output=True, text=True): n
                for n in names}
        for done in as_completed(runs):
            r = done.result()
            if r.stdout.strip():
                print(r.stdout.strip(), flush=True)
            if r.returncode:
                failed += 1
                print(f"{runs[done]}: FAILED (exit {r.returncode}):\n{r.stderr[-3000:]}", flush=True)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--diff", action="store_true", help="compare two dumps")
    ap.add_argument("--restore", action="store_true", help="the media apps built, saved, restored: runs compared")
    ap.add_argument("--libraries", action="store_true", help="the prefill libraries' blocks and programs")
    ap.add_argument("--only", help="the apps whose names match (a regular expression)")
    ap.add_argument("--app", help="(internal) dump this app alone, in this process")
    a = ap.parse_args()
    if a.diff:
        sys.exit(diff(*a.dirs))
    if a.restore:
        sys.exit(restore_check(a.only))
    if a.app:
        (dump_libraries if a.libraries else dump)(a.dirs[0], f"^{re.escape(a.app)}$")
        return
    os.makedirs(a.dirs[0], exist_ok=True)
    sys.exit(1 if dump_apps(a.dirs[0], libraries=a.libraries, only=a.only) else 0)


if __name__ == "__main__":
    main()
