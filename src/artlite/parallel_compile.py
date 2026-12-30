"""Parallel compilation: the single place where Artlite compiles several designs at once.

Compiling an operator has two parts:

- **rendering** (``build_spec()``): Python writes the kernel source and the array design, in the calling thread (a
  pool of threads would only share its interpreter lock). The result is a ``BuildSpec`` of plain strings (picklable,
  hashable).
- **building** (``operators.build.build``): clang++ and the array builder write ``<kind>_<key>/`` in the toolchain's cache
  directory (``artlite.cache``). Concurrent builds of one key wait for each other on a lock file and
  then find the cache, so a build may run in any thread or process.

This module runs the builds on one process-wide pool of ``jobs()`` threads (``ARTLITE_COMPILE_JOBS``,
default: the CPU count, a build admitted once the free memory holds it: ``admission``; 1 builds serially). The builds'
links and the render processes take the machine's CPUs, which every Artlite process shares
(``admission.cpus``):

- ``compile_all(operators)``: compile ArtcOperators and fused ELFs (``FusedOperator``, ``Library``), the
  builds in parallel (their ``compile()`` runs it for one). Use it wherever several designs are compiled
  before any of them runs (apps, scripts, experiments). A design whose build the render manifest knows is
  not rendered (``operators.render_cache``).
- ``parallel_map(fn, items)``: other compile-like work (kernel-only compiles, variant builds).
- ``render_designs(operators)``: render many operators' designs at once in processes (a library's designs).
- ``pack_later(build)``: pack the files of a finished compile on the pool, ahead of the builds that wait there (their
  plain files, hundreds of MB for a prefill's library, do not pile up), while the caller goes on.

Background builds and building ahead of a run: ``precompile``. In planning mode (``planning``) ``compile_all`` hands
its specs over instead of building.

A task already running on the pool runs a nested ``parallel_map`` / ``compile_all`` inline.
"""

from __future__ import annotations

import gc
import heapq
import itertools
import os
import pickle
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

from . import cache_gc, portable, settings
from .admission import MEMORY_LEFT, RENDER_PROCESS, cpus
from .build_dir import Build
from .operators.build import build, keeps_temps
from .planning import no_device, planned, planning_active  # noqa: F401 (no_device: for ``fused/elf.py``)

if TYPE_CHECKING:
    from . import Device
    from .operators.base import ArtcOperator
    from .operators.fused.elf import FusedElf

PACKING, FOREGROUND, BACKGROUND = 0, 1, 2  # pool priorities


def jobs() -> int:
    """Concurrent builds: ``ARTLITE_COMPILE_JOBS``, default the CPU count (fewer at a time where the free memory holds
    fewer: ``admission.admit``)."""
    return settings.COMPILE_JOBS.get() or os.cpu_count() or 1


def link_jobs(concurrent: int) -> int:
    """The links at once for one of ``concurrent`` simultaneous builds (they share the CPUs)."""
    return max(1, (os.cpu_count() or 1) // max(1, concurrent))


def render_processes(n: int) -> int:
    """Processes that render n operators' designs at once (``render_designs``): ``jobs()``, fewer where the free memory
    holds fewer (``ARTLITE_COMPILE_JOBS`` unset)."""
    width = min(jobs(), n)
    free = portable.available_memory()
    if settings.COMPILE_JOBS.get() or free is None:
        return width
    return int(max(1, min(width, (free - MEMORY_LEFT) // RENDER_PROCESS)))


class _Pool:
    """Worker threads taking tasks by priority, then in submission order (a build waits for its
    subprocesses most of its time, so threads suffice)."""

    def __init__(self, workers: int):
        self.workers = workers
        self._heap: list[tuple[int, int, Future, Callable[[], Any]]] = []
        self._cv = threading.Condition()
        self._seq = itertools.count()
        for i in range(workers):
            threading.Thread(target=self._work, name=f"artlite-compile-{i}", daemon=True).start()

    def submit(self, fn: Callable[[], Any], *, priority: int = FOREGROUND) -> Future:
        fut: Future = Future()
        with self._cv:
            heapq.heappush(self._heap, (priority, next(self._seq), fut, fn))
            self._cv.notify()
        return fut

    def _work(self) -> None:
        _local.in_pool = True
        while True:
            with self._cv:
                while not self._heap:
                    self._cv.wait()
                _, _, fut, fn = heapq.heappop(self._heap)
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn())
            except BaseException as exc:  # noqa: BLE001 (handed to the waiter)
                fut.set_exception(exc)


_local = threading.local()
_pool: _Pool | None = None
_pool_lock = threading.Lock()


def get_pool() -> _Pool:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = _Pool(jobs())
        return _pool


def parallel_map[T, R](fn: Callable[[T], R], items: Iterable[T], *, limit: int | None = None) -> list[R]:
    """``[fn(item) for item in items]`` on the pool: results in order. Every call finishes before an
    exception (the first one) is raised. limit: at most this many of these items at a time (default:
    the pool's ``jobs()``)."""
    items = list(items)
    width = min(limit or jobs(), jobs(), len(items))
    if width <= 1 or getattr(_local, "in_pool", False):
        return [fn(item) for item in items]
    pool = get_pool()
    slots = threading.BoundedSemaphore(width)
    futs = []
    for item in items:
        slots.acquire()
        fut = pool.submit(lambda item=item: fn(item))
        fut.add_done_callback(lambda _: slots.release())
        futs.append(fut)
    errors = [f.exception() for f in futs]
    first = next((e for e in errors if e is not None), None)
    if first is not None:
        raise first
    return [f.result() for f in futs]


_packing: list[Future] = []


def pack_later(build: Build) -> None:
    """``Build.pack`` on the pool, unless the files are to stay plain (``keeps_temps``). A process that ends first leaves
    them to the cache's cleaning."""
    if not keeps_temps():
        _packing.append(get_pool().submit(build.pack, priority=PACKING))


def finish_packing() -> None:
    """Wait for what ``pack_later`` started."""
    while _packing:
        _packing.pop().exception()


def _show_temps(builds: Iterable[Build]) -> None:
    """``ARTLITE_SAVE_TEMPS``: the builds' files plain, each directory printed once in a process."""
    for b in builds:
        if b.path not in _shown:
            _shown.add(b.path)
            b.unpack()
            print(f"{b.info().get('label')}: the files of its compile: {b.temps}", file=sys.stderr)


_shown: set[str] = set()

RENDER_PROCESSES_FROM = 16  # operators to render, at least, for render_designs to start processes (~1 s to start them)
_RENDERED = ("_design_text", "_kernel_source")  # what ArtcOperator.design_text caches, and the kernel_source it names


def render_designs(operators: Sequence[ArtcOperator]) -> None:
    """Render the designs of those of ``operators`` that have none yet (``design_text``), and the kernel sources it names,
    in ``render_processes`` processes, since rendering is Python (one design at a time per process): a fused ELF's
    designs. Each operator goes to a process pickled and comes back as what it cached (``_RENDERED``); the processes
    start as ``python -c`` with this process's environment and ``sys.path`` (not multiprocessing's, which imports the
    caller's main script again). Fewer than ``RENDER_PROCESSES_FROM`` operators, or any that does not pickle, are left
    to render here."""
    todo = [op for op in operators if "_design_text" not in op.__dict__]
    width = render_processes(len(todo))
    if len(todo) < RENDER_PROCESSES_FROM or width <= 1:
        return
    try:
        blobs = [pickle.dumps(op) for op in todo]
    except (pickle.PicklingError, TypeError, AttributeError):
        return
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    cmd = [sys.executable, "-c", "from artlite.parallel_compile import _render_worker; _render_worker()"]
    rendered: list[dict[str, object]] = [{}] * len(todo)
    errors: list[BaseException] = []
    pending = iter(range(len(todo)))
    lock = threading.Lock()

    def serve() -> None:  # (one process, fed an operator at a time)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
            assert proc.stdin is not None and proc.stdout is not None
            try:
                while not errors:
                    with lock:
                        i = next(pending, None)
                    if i is None:
                        break
                    pickle.dump(blobs[i], proc.stdin)
                    proc.stdin.flush()
                    ok, value = pickle.load(proc.stdout)
                    if not ok:
                        raise value
                    rendered[i] = value
            except BaseException as exc:  # noqa: BLE001 (raised by the caller)
                errors.append(exc if not isinstance(exc, EOFError) else RuntimeError("a render process exited"))
            finally:
                proc.stdin.close()

    with cpus(width) as width:  # (the processes the machine's free CPUs hold)
        threads = [threading.Thread(target=serve, name=f"artlite-render-{i}") for i in range(width)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    if errors:
        raise errors[0]
    for op, cached in zip(todo, rendered, strict=True):
        for key, value in cached.items():
            op.__dict__.setdefault(key, value)


def _render_worker() -> None:
    """A render_designs process: renders each pickled operator it reads from stdin, answering (True, what it cached) or
    (False, the exception) on the original stdout; whatever rendering prints goes to stderr."""
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    while True:
        try:
            blob = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            op = pickle.loads(blob)
            op.design_text()
            answer: tuple[bool, object] = (True, {k: op.__dict__[k] for k in _RENDERED if k in op.__dict__})
        except Exception as exc:  # noqa: BLE001 (handed to the caller)
            answer = (False, exc)
        try:
            data = pickle.dumps(answer)
        except Exception:  # noqa: BLE001 (an exception that does not pickle)
            data = pickle.dumps((False, RuntimeError(repr(answer[1]))))
        answers.write(data)
        answers.flush()


def compile_all(operators: Sequence[ArtcOperator | FusedElf], *, device: Device | None = None) -> None:
    """Compile ArtcOperators and fused ELFs: render each (in this thread) unless the render manifest knows its
    build (``operators.render_cache``), build them in parallel, then attach the builds. ``device`` goes to the
    ArtcOperators."""
    from .operators import render_cache

    ops = list(operators)
    builds = [render_cache.lookup(op) for op in ops]  # (a hit is built: nothing to render, plan or build)
    todo = [i for i, b in enumerate(builds) if b is None]
    specs = [ops[i].build_spec() for i in todo]
    if planning_active():
        for i, spec in zip(todo, specs):
            planned(spec, render_cache.entry_of(ops[i]))
        for op in ops:
            op._mark_planned()
        return
    if specs:
        # a rendered design's ``artlite.iron`` objects are reference cycles that hold the operator (its core and
        # sequence functions are closures over it) until the cycle collector runs; meanwhile a dropped operator keeps
        # its hardware context, and the device has 16 for all processes (CREATE_HWCTX fails with EINVAL)
        gc.collect()
    width = min(jobs(), len(specs))
    cache_gc.note_use()
    built = parallel_map(lambda spec: build(spec, link_jobs=link_jobs(width) if width > 1 else None), specs)
    for i, b in zip(todo, built):
        render_cache.store(render_cache.entry_of(ops[i]), b)
        builds[i] = b
    done = [b for b in builds if b is not None]
    if keeps_temps():
        _show_temps(done)
    for op, b in zip(ops, done, strict=True):
        op._attach(b, device)
    for b in dict.fromkeys(built):
        pack_later(b)
