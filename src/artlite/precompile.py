"""Building the designs ahead of the run that needs them.

- ``BuildQueue``: background builds that wait behind the foreground ones on ``parallel_compile``'s pool.
- ``Precompiler(cmds)``: run commands (tests, an app, a script) in planning mode (``planning``) in subprocesses and
  build the designs they render in the background, so that the real run finds them in the cache, without rendering them
  again (their builds go into the render manifest: ``operators.render_cache``). Rendering runs on one thread per process
  (aie.iron), so several commands (a test session's shards) render at once. The test session does
  this for the selected tests (``tests/conftest.py``). From a shell: ``python -m artlite.precompile CMD ...`` builds
  everything CMD would compile, then exits.
"""

import contextlib
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection, Listener

from . import cache_gc, portable, settings
from .build_dir import Build
from .operators import render_cache
from .operators.build import BuildSpec, build, buildable
from .parallel_compile import BACKGROUND, aiecc_jobs, finish_packing, get_pool, jobs, pack_later


class BuildQueue:
    """Background builds of specs, in submission order, after any foreground work on the pool (each spec once; the
    render entries of all operators that share it go into the manifest once it is built). A failed build is only
    counted: the operator's own ``compile()`` reports it. ``close()`` before the process exits."""

    def __init__(self) -> None:
        self._entries: dict[BuildSpec, list[render_cache.Entry]] = {}  # (per spec those that wait for its build)
        self._built: dict[BuildSpec, Build] = {}
        self._futs: list[Future] = []
        self._lock = threading.Lock()
        self.failed = 0

    def submit(self, spec: BuildSpec, entry: render_cache.Entry | None = None) -> None:
        """(a spec this process does not build as rendered is left to the process that rendered it: ``buildable``)"""
        if not buildable(spec):
            return
        cache_gc.note_use()
        with self._lock:
            new, built = spec not in self._entries, self._built.get(spec)
            entries = self._entries.setdefault(spec, [])
            if entry is not None and built is None:
                entries.append(entry)
        if built is not None:
            render_cache.store(entry, built)
        if not new:
            return
        pool = get_pool()

        def run() -> None:
            try:  # (no ARTLITE_MEASURE_II report: the operator's own compile prints it)
                built = build(spec, aiecc_jobs=aiecc_jobs(pool.workers), measure=False)
            except Exception:  # noqa: BLE001 (counted: the operator's own compile reports it)
                with self._lock:
                    self.failed += 1
                return
            with self._lock:
                self._built[spec] = built
            for e in entries:  # (complete: a later one finds the build)
                render_cache.store(e, built)
            pack_later(built)

        fut = pool.submit(run, priority=BACKGROUND)
        with self._lock:
            self._futs.append(fut)

    @property
    def submitted(self) -> int:
        return len(self._entries)

    def wait(self) -> None:
        """Wait until every submitted build has finished."""
        with self._lock:
            futs = list(self._futs)
        for fut in futs:
            fut.exception()
        finish_packing()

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
        render_cache.sources()  # (as the builds start: an edit while the commands render voids their entries)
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
                    spec, entry = conn.recv()
                except (OSError, EOFError):
                    return
                self.queue.submit(spec, entry)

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
        """Stop planning (the process group: its subprocesses plan too), cancel the builds not started, wait for the
        running ones."""
        for proc in self._procs:
            portable.kill_group(proc)
        self._stop()
        self.queue.close()


def main() -> None:
    """python -m artlite.precompile CMD [ARGS...]: build every design CMD would compile (CMD runs
    in planning mode: no NPU, nothing else built), ARTLITE_COMPILE_JOBS at a time; then run CMD
    normally, it finds them in the cache without rendering them. E.g. ``python -m artlite.precompile python app.py``."""
    cmd = sys.argv[1:]
    if not cmd or cmd[0] in ("-h", "--help"):
        print(main.__doc__)
        sys.exit(0 if cmd else 2)
    pre = Precompiler([cmd])
    try:
        pre.wait()
    finally:
        pre.close()
    print(f"artlite.precompile: {pre.queue.submitted} design(s), {pre.queue.failed} failed "
          f"(their compile() reports why), {jobs()} at a time", file=sys.stderr)
    sys.exit(1 if pre.queue.failed else 0)


if __name__ == "__main__":
    main()
