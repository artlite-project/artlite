"""What a build takes of the machine: the memory it needs (the build memory model, ``build_memory``) and the CPUs its
links run on, which every Artlite process shares (``cpus``). ``admit`` is what a build waits in."""

import contextlib
import os
import random
import threading
import time
from collections.abc import Generator

from . import cache, portable, settings

# The build memory model (``build_memory``), fitted to ``python -m tests.build_memory``: the array builder holds a design
# and its configuration in this process, its memory growing with the design's text, while up to ``threads`` links run
# beside it; a render process (``render_designs``) holds an interpreter
BUILD_BASE = 224 << 20
BUILD_PER_DESIGN_BYTE = 28
LINK = 44 << 20
RENDER_PROCESS = 256 << 20
MEMORY_LEFT = 1 << 30  # (the free memory the builds leave to the rest of the system)
LARGEST_DESIGN = 60_000_000  # (bytes of the largest design an app builds: a fused prefill library's)


def build_memory(design_bytes: int, threads: int) -> int:
    """A build's estimated peak memory: a design's text of ``design_bytes``, with ``threads`` links at once."""
    return BUILD_BASE + BUILD_PER_DESIGN_BYTE * design_bytes + threads * LINK


class _Memory:
    """The builds' admission by memory (``ARTLITE_COMPILE_JOBS`` unset): a build waits while its estimate
    (``build_memory``) and the running builds' exceed the free memory (``portable.available_memory``, less
    ``MEMORY_LEFT``), and links fewer programs at once where that holds fewer; one build always runs. The
    running builds' estimates count whole although the free memory already lacks what they hold: a margin."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._held = 0
        self._running = 0

    @contextlib.contextmanager
    def admit(self, design_bytes: int, threads: int) -> Generator[int]:
        with self._cv:
            while True:
                free = portable.available_memory()
                if free is None:
                    j = threads
                    break
                room = free - MEMORY_LEFT - self._held
                j = int(max(1, min(threads, (room - build_memory(design_bytes, 0)) // LINK)))
                if build_memory(design_bytes, j) <= room or not self._running:
                    break
                self._cv.wait(1.0)
            need = build_memory(design_bytes, j)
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
# (what a model's cold load builds need beside its weights: its largest build with one link at a time, ``MEMORY_LEFT``;
# ``overlay.WeightBuffer.deferred``)
LOAD_BUILDS = build_memory(LARGEST_DESIGN, 1) + MEMORY_LEFT


def cpu_slots() -> list[str]:
    """The machine's CPUs as lock files, one per CPU in the cache's common directory (``cpus``)."""
    paths = [cache.common("cpus", str(k)) for k in range(os.cpu_count() or 1)]
    os.makedirs(os.path.dirname(paths[0]), exist_ok=True)
    return paths


@contextlib.contextmanager
def cpus(want: int) -> Generator[int]:
    """Up to ``want`` of the machine's CPUs, at least one (waiting while none is free), held meanwhile: how many. Every
    Artlite process takes them from the same lock files (``cpu_slots``): a build's links (``admit``) and
    a fused ELF's render processes (``render_designs``). Processes that compile at once (a test session's shards, a tool
    run as a process per app) so share the CPUs instead of each sizing its work to all of them (32 such processes would
    run 32 links each on 32 CPUs). A process that ends releases its CPUs with its descriptors."""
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
def admit(design_bytes: int, threads: int | None) -> Generator[int]:
    """A build of a design's text of ``design_bytes`` that would link ``threads`` programs at once (None: the CPU count):
    once the free memory holds it (``_Memory``; ``ARTLITE_COMPILE_JOBS`` given: at once), with the links at once it gets,
    at most the machine's free CPUs (``cpus``)."""
    want = threads or os.cpu_count() or 1
    if settings.COMPILE_JOBS.get():
        with cpus(want) as j:
            yield j
        return
    with _memory.admit(design_bytes, want) as j, cpus(j) as got:
        yield got
