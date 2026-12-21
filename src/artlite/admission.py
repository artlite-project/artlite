"""What a build takes of the machine: the memory it needs (the build memory model, ``build_memory``) and the CPUs its
core compiles run on, which every Artlite process shares (``cpus``). ``admit`` is what a build waits in."""

from __future__ import annotations

import contextlib
import os
import random
import threading
import time
from collections.abc import Iterator

from . import cache, portable, settings

# The build memory model (``build_memory``), fitted to ``python -m tests.build_memory`` with the pinned toolchain (the
# peaks of aiecc's process tree): aiecc lowers a whole design in one process, its memory growing with the design's
# MLIR, while up to -j core compiles (Peano) run beside it, each growing with the design too (a fused library's 155 MB
# design: 16.5 GiB at -j1, 33.1 GiB at -j32); a render process (``render_mlir``) holds an interpreter with aie.iron. A
# toolchain bump refits them (the update-deps skill).
AIECC_BASE = 160 << 20
AIECC_PER_MLIR_BYTE = 128
CORE_COMPILE = 32 << 20
CORE_PER_MLIR_BYTE = 3.5
RENDER_PROCESS = 256 << 20
MEMORY_LEFT = 1 << 30  # (the free memory the builds leave to the rest of the system)
LARGEST_DESIGN = 160_000_000  # (bytes of the largest design.mlir an app builds: a fused prefill library's)


def core_memory(mlir_bytes: int) -> int:
    """A core compile's estimated peak memory in a build of a design.mlir of ``mlir_bytes``."""
    return CORE_COMPILE + int(CORE_PER_MLIR_BYTE * mlir_bytes)


def build_memory(mlir_bytes: int, threads: int) -> int:
    """A build's estimated peak memory: aiecc on a design.mlir of ``mlir_bytes`` with ``threads`` core compiles at
    once."""
    return AIECC_BASE + AIECC_PER_MLIR_BYTE * mlir_bytes + threads * core_memory(mlir_bytes)


class _Memory:
    """The builds' admission by memory (``ARTLITE_COMPILE_JOBS`` unset): a build waits while its estimate
    (``build_memory``) and the running builds' exceed the free memory (``portable.available_memory``, less
    ``MEMORY_LEFT``), and gets fewer aiecc threads where that holds fewer core compiles; one build always runs. The
    running builds' estimates count whole although the free memory already lacks what they hold: a margin."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._held = 0
        self._running = 0

    @contextlib.contextmanager
    def admit(self, mlir_bytes: int, threads: int) -> Iterator[int]:
        with self._cv:
            while True:
                free = portable.available_memory()
                if free is None:
                    j = threads
                    break
                room = free - MEMORY_LEFT - self._held
                j = int(max(1, min(threads, (room - build_memory(mlir_bytes, 0)) // core_memory(mlir_bytes))))
                if build_memory(mlir_bytes, j) <= room or not self._running:
                    break
                self._cv.wait(1.0)
            need = build_memory(mlir_bytes, j)
            self._held += need
            self._running += 1
        try:
            yield j
        finally:
            with self._cv:
                self._held -= need
                self._running -= 1
                self._cv.notify_all()


_memory = _Memory()
# (what a model's cold load builds need beside its weights: its largest build with one core compile, ``MEMORY_LEFT``;
# ``overlay.WeightBuffer.deferred``)
LOAD_BUILDS = build_memory(LARGEST_DESIGN, 1) + MEMORY_LEFT


def cpu_slots() -> list[str]:
    """The machine's CPUs as lock files, one per CPU in the cache's common directory (``cpus``)."""
    paths = [cache.common("cpus", str(k)) for k in range(os.cpu_count() or 1)]
    os.makedirs(os.path.dirname(paths[0]), exist_ok=True)
    return paths


@contextlib.contextmanager
def cpus(want: int) -> Iterator[int]:
    """Up to ``want`` of the machine's CPUs, at least one (waiting while none is free), held meanwhile: how many. Every
    Artlite process takes them from the same lock files (``cpu_slots``): a build's aiecc core compiles (``admit``) and
    a fused ELF's render processes (``render_mlir``). Processes that compile at once (a test session's shards, a tool
    run as a process per app) so share the CPUs instead of each sizing its work to all of them (32 such processes would
    run 32 core compiles each on 32 CPUs). A process that ends releases its CPUs with its descriptors."""
    paths = cpu_slots()
    start = random.randrange(len(paths))  # (concurrent takers start apart)
    with contextlib.ExitStack() as held:
        got = 0
        while True:
            for k in range(len(paths)):
                if got == want:
                    break
                with contextlib.ExitStack() as one:
                    if one.enter_context(portable.file_lock(paths[(start + k) % len(paths)], wait=False)):
                        held.enter_context(one.pop_all())
                        got += 1
            if got:
                break
            time.sleep(0.25)
        yield got


@contextlib.contextmanager
def admit(mlir_bytes: int, threads: int | None) -> Iterator[int]:
    """A build of a design.mlir of ``mlir_bytes`` whose aiecc would run ``threads`` core compiles (None: the CPU
    count): once the free memory holds it (``_Memory``; ``ARTLITE_COMPILE_JOBS`` given: at once), with the aiecc
    threads it gets, at most the machine's free CPUs (``cpus``)."""
    want = threads or os.cpu_count() or 1
    if settings.COMPILE_JOBS.get():
        with cpus(want) as j:
            yield j
        return
    with _memory.admit(mlir_bytes, want) as j, cpus(j) as got:
        yield got
