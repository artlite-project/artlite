"""Parallel compilation: the single place where Artlite compiles several designs at once.

Compiling an operator has two parts:

- **rendering** (``build_spec()``): Python builds the kernel source and the MLIR design. aie.iron is
  not thread-safe, so this runs in the calling thread. The result is a ``BuildSpec`` of plain
  strings (picklable, hashable).
- **building** (``operators.build.build``): clang++ and aiecc subprocesses write ``<kind>_<key>/`` in the
  toolchain's cache directory (``artlite.cache``). Concurrent builds of one key wait for each other on a lock file and
  then find the cache, so a build may run in any thread or process.

This module runs the builds on one process-wide pool of ``jobs()`` threads (``ARTLITE_COMPILE_JOBS``,
default: the CPU count, a build admitted once the free memory holds it: ``admit``, ``build_memory``; 1 builds
serially). The builds' aiecc core compiles and the render processes take the machine's CPUs, which every Artlite
process shares (``cpus``):

- ``compile_all(operators)``: compile ArtcOperators and fused ELFs (``FusedOperator``, ``Library``), the
  builds in parallel (their ``compile()`` runs it for one). Use it wherever several designs are compiled
  before any of them runs (apps, scripts, experiments). A design whose build the render manifest knows is
  not rendered (``operators.render_cache``).
- ``parallel_map(fn, items)``: other compile-like work (kernel-only compiles, variant builds).
- ``render_mlir(operators)``: render many operators' MLIR at once in processes (a library's designs).
- ``BuildQueue``: background builds that wait behind the foreground ones (the tests' precompilation).
- ``Precompiler(cmds)``: run commands (tests, an app, a script) in planning mode in subprocesses
  (``ARTLITE_PLANNING=1``: every ``compile()`` hands its spec to this process instead of building, the
  first access to a device raises ``PlanStop``; their subprocesses inherit it and plan too) and build the designs
  they render in the background, so that the real run finds them in the cache. Rendering runs on one thread per
  process (aie.iron), so several commands (a test session's shards) render at once.
  The test session does this for the selected tests (``tests/conftest.py``). From a shell:
  ``python -m artlite.parallel_compile CMD ...`` builds everything CMD would compile, then exits.

A task already running on the pool runs a nested ``parallel_map`` / ``compile_all`` inline.
"""

from __future__ import annotations

import contextlib
import gc
import heapq
import itertools
import os
import pickle
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection, Listener
from typing import TYPE_CHECKING, Any

from . import portable, settings
from .operators.build import BuildSpec, build, buildable

if TYPE_CHECKING:
    from . import Device
    from .operators.base import ArtcOperator
    from .operators.fused.elf import FusedElf

FOREGROUND, BACKGROUND = 0, 1  # pool priorities


def jobs() -> int:
    """Concurrent builds: ``ARTLITE_COMPILE_JOBS``, default the CPU count (fewer at a time where the free memory holds
    fewer: ``admit``)."""
    return settings.COMPILE_JOBS.get() or os.cpu_count() or 1


def aiecc_jobs(concurrent: int) -> int:
    """aiecc compile threads for one of ``concurrent`` simultaneous builds (they share the CPUs)."""
    return max(1, (os.cpu_count() or 1) // max(1, concurrent))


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
    from . import cache  # (which imports operators, which import this module)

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


def render_processes(n: int) -> int:
    """Processes that render n operators' designs at once (``render_mlir``): ``jobs()``, fewer where the free memory
    holds fewer (``ARTLITE_COMPILE_JOBS`` unset)."""
    width = min(jobs(), n)
    free = portable.available_memory()
    if settings.COMPILE_JOBS.get() or free is None:
        return width
    return int(max(1, min(width, (free - MEMORY_LEFT) // RENDER_PROCESS)))


class _Pool:
    """Worker threads taking tasks by priority, then in submission order (a build thread only waits
    for its subprocesses, so threads suffice)."""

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


def _get_pool() -> _Pool:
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
    pool = _get_pool()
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


RENDER_PROCESSES_FROM = 16  # operators to render, at least, for render_mlir to start processes (~1 s to start them)
_RENDERED = ("_mlir_text", "_kernel_source")  # what ArtcOperator.mlir_text caches, and the kernel_source it names


def render_mlir(operators: Sequence[ArtcOperator]) -> None:
    """Render the MLIR of those of ``operators`` that have none yet (``mlir_text``), and the kernel sources it names,
    in ``render_processes`` processes, since aie.iron renders on one thread per process: a fused ELF's designs. Each operator
    goes to a process pickled and comes back as what it cached (``_RENDERED``); the processes start as ``python -c``
    with this process's environment and ``sys.path`` (not multiprocessing's, which imports the caller's main script
    again). Fewer than ``RENDER_PROCESSES_FROM`` operators, or any that does not pickle, are left to render here."""
    todo = [op for op in operators if "_mlir_text" not in op.__dict__]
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
    """A render_mlir process: renders each pickled operator it reads from stdin, answering (True, what it cached) or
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
            op.mlir_text()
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
    build (``operators.render_cache``), build them in parallel, then attach the artifacts. ``device`` goes to the
    ArtcOperators."""
    from .operators import render_cache

    ops = list(operators)
    dirs = [render_cache.lookup(op) for op in ops]  # (a hit is built: nothing to render, plan or build)
    todo = [i for i, d in enumerate(dirs) if d is None]
    specs = [ops[i].build_spec() for i in todo]
    if planning_active():
        for spec in specs:
            planned(spec)
        for op in ops:
            op._mark_planned()
        return
    if specs:
        # a rendered design's aie.iron objects are reference cycles that hold the operator (its core and sequence
        # functions are closures over it) until the cycle collector runs; meanwhile a dropped operator keeps its
        # hardware context, and the device has 16 for all processes (CREATE_HWCTX fails with EINVAL)
        gc.collect()
    width = min(jobs(), len(specs))
    built = parallel_map(lambda spec: build(spec, aiecc_jobs=aiecc_jobs(width) if width > 1 else None), specs)
    for i, work_dir in zip(todo, built):
        render_cache.store(ops[i], work_dir)
        dirs[i] = work_dir
    for op, work_dir in zip(ops, dirs):
        op._attach(work_dir, device)


class BuildQueue:
    """Background builds of specs, in submission order, after any foreground work on the pool (each
    spec once). A failed build is only counted: the operator's own ``compile()`` reports it.
    ``close()`` before the process exits."""

    def __init__(self) -> None:
        self._seen: set[BuildSpec] = set()
        self._futs: list[Future] = []
        self._lock = threading.Lock()
        self.failed = 0

    def submit(self, spec: BuildSpec) -> None:
        """(a spec this process does not build as rendered is left to the process that rendered it: ``buildable``)"""
        if not buildable(spec):
            return
        with self._lock:
            if spec in self._seen:
                return
            self._seen.add(spec)
        pool = _get_pool()

        def run() -> None:
            try:  # (no ARTLITE_MEASURE_II report: the operator's own compile prints it)
                build(spec, aiecc_jobs=aiecc_jobs(pool.workers), measure=False)
            except Exception:  # noqa: BLE001 (counted: the operator's own compile reports it)
                with self._lock:
                    self.failed += 1

        fut = pool.submit(run, priority=BACKGROUND)
        with self._lock:
            self._futs.append(fut)

    @property
    def submitted(self) -> int:
        return len(self._seen)

    def wait(self) -> None:
        """Wait until every submitted build has finished."""
        with self._lock:
            futs = list(self._futs)
        for fut in futs:
            fut.exception()

    def close(self) -> None:
        """Cancel the builds that have not started and wait for the running ones (a killed build
        could leave a partial cache entry)."""
        with self._lock:
            futs = list(self._futs)
        for fut in futs:
            fut.cancel()
        for fut in futs:
            if not fut.cancelled():
                fut.exception()


# -- Planning mode ------------------------------------------------------------------------------------------------

class PlanStop(BaseException):
    """Raised in planning mode where the code would need a built design or the NPU (a BaseException:
    ``except Exception`` blocks let it through)."""


class _Planned:
    """The program of an operator compiled in planning mode: any use raises PlanStop."""

    def __getattr__(self, name: str) -> Any:
        raise PlanStop(f"planning: {name} needs a built design")


PLANNED: Any = _Planned()


def _exit_with_parent() -> None:
    """End this planning process once the process that started it has ended (a pytest killed before its
    ``Precompiler.close``, which runs in a process group of its own): an orphan would go on running its tests' code,
    one that never returns included (POSIX: an orphan's parent changes; planning holds no NPU context). The starter
    passes its pid (``ARTLITE_PLAN_PARENT``; this process passes its own to its subprocesses): one that ended while this
    process was still importing has already handed it to another parent, so it ends at once (another parent with the
    starter alive: a wrapper between them, such as a shell)."""
    parent, starter = os.getppid(), settings.PLAN_PARENT.get()
    if os.name == "posix" and starter not in (None, parent) and not _alive(starter):
        os._exit(1)
    os.environ[settings.PLAN_PARENT.name] = str(os.getpid())

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1.0)
        os._exit(1)

    threading.Thread(target=watch, name="artlite-plan-parent", daemon=True).start()


def _alive(pid: int) -> bool:
    """Whether process ``pid`` exists (POSIX: signal 0 checks without sending)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # (another user's)
        pass
    return True


def _sink_from_env() -> Callable[[BuildSpec], None] | None:
    """A process started in planning mode (or a subprocess of one): the specs go to its Precompiler's listener (an
    authenticated connection, opened at the first), else nowhere."""
    if not settings.PLANNING.get():
        return None
    _exit_with_parent()
    key, _, address = settings.PLAN_SINK.get().partition(":")
    if not address:
        return lambda spec: None
    lock = threading.Lock()
    conn: Connection | None = None

    def sink(spec: BuildSpec) -> None:
        nonlocal conn
        with lock, contextlib.suppress(OSError, EOFError, AuthenticationError):  # (the Precompiler stopped listening)
            if conn is None:
                conn = Client(address, authkey=bytes.fromhex(key))
            conn.send(spec)

    return sink


_plan_sink: Callable[[BuildSpec], None] | None = _sink_from_env()


def planning_active() -> bool:
    return _plan_sink is not None


def planned(spec: BuildSpec) -> bool:
    """In planning mode: hand ``spec`` to the sink and return True (``compile()`` then builds nothing)."""
    sink = _plan_sink
    if sink is None:
        return False
    sink(spec)
    return True


def no_device() -> None:
    """Called before opening the NPU: raises PlanStop in planning mode."""
    if _plan_sink is not None:
        raise PlanStop("planning: the NPU is not used")


class Precompiler:
    """Run each of ``cmds`` in planning mode in a subprocess, all at once (they build nothing and never open the
    NPU), and build every design they render in the background (``BuildQueue``: each once), while this process goes
    on. The specs come over a listener (a Unix socket, on Windows a named pipe) that the planning processes connect
    to with the key in their environment. ``close()`` stops the planning processes (safe to kill: they hold no
    NPU context) and the builds that have not started; ``wait()`` lets both finish."""

    def __init__(self, cmds: Sequence[Sequence[str]], *, cwd: str | None = None):
        key = self._key = os.urandom(32)
        self._listener = Listener(authkey=key)
        self._stopping = False
        self._readers: list[threading.Thread] = []
        env = {**os.environ, settings.PLANNING.name: "1", settings.PLAN_PARENT.name: str(os.getpid()),
               settings.PLAN_SINK.name: f"{key.hex()}:{self._listener.address}"}
        self._procs = [subprocess.Popen(list(cmd), cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        **portable.group_options()) for cmd in cmds]
        self.queue = BuildQueue()
        self._accepter = threading.Thread(target=self._accept, name="artlite-plan", daemon=True)
        self._accepter.start()

    def _accept(self) -> None:
        """A reader per planning process that connects, until ``_stop`` (which connects once to end the wait)."""
        while True:
            try:
                conn = self._listener.accept()
            except (OSError, EOFError, AuthenticationError):
                if self._stopping:
                    return
                continue
            if self._stopping:
                conn.close()
                return
            reader = threading.Thread(target=self._read, args=(conn,), name="artlite-plan-read", daemon=True)
            reader.start()
            self._readers.append(reader)

    def _read(self, conn: Connection) -> None:
        with conn:
            while True:
                try:
                    spec = conn.recv()
                except (OSError, EOFError):
                    return
                self.queue.submit(spec)

    def _stop(self) -> None:
        """Stop accepting connections (this method connects once to end the listener's wait), then wait for the readers
        (their processes have ended)."""
        if self._stopping:
            return
        self._stopping = True
        with contextlib.suppress(OSError, EOFError, AuthenticationError):
            Client(self._listener.address, authkey=self._key).close()
        self._accepter.join()
        self._listener.close()
        for reader in self._readers:
            reader.join()

    def wait(self) -> None:
        """Wait for the planning processes to end and every design they rendered to be built."""
        for proc in self._procs:
            proc.wait()
        self._stop()
        self.queue.wait()

    def close(self) -> None:
        """Stop planning (the process group: its subprocesses plan too, none holds an NPU context),
        cancel the builds not started, wait for the running ones."""
        for proc in self._procs:
            portable.kill_group(proc)
        self._stop()
        self.queue.close()


def main() -> None:
    """python -m artlite.parallel_compile CMD [ARGS...]: build every design CMD would compile (CMD runs
    in planning mode: no NPU, nothing else built), ARTLITE_COMPILE_JOBS at a time; then run CMD
    normally, it finds them in the cache. E.g. ``python -m artlite.parallel_compile python app.py``."""
    cmd = sys.argv[1:]
    if not cmd or cmd[0] in ("-h", "--help"):
        print(main.__doc__)
        sys.exit(0 if cmd else 2)
    pre = Precompiler([cmd])
    try:
        pre.wait()
    finally:
        pre.close()
    print(f"artlite.parallel_compile: {pre.queue.submitted} design(s), {pre.queue.failed} failed "
          f"(their compile() reports why), {jobs()} at a time", file=sys.stderr)
    sys.exit(1 if pre.queue.failed else 0)


if __name__ == "__main__":
    main()
