"""The operating system's part of the Python side (Linux, Windows): executable names, file locks, files' data on the
disk, process groups, a thread's CPU, the memory the process holds and the system has left, a pipe's buffer, the time
since the system started, how the NPU wakes.
(A file mapping's page hints are the native module's: ``_native.page_hint``.)"""

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from typing import Any

WINDOWS = sys.platform == "win32"
EXE = ".exe" if WINDOWS else ""
# Dispatches of an overlay's prologue after the NPU may have powered down (``overlay.OverlayDevice._fresh``). Linux's
# driver resumes the device and re-creates the context before the dispatch runs: one. On Windows the dispatch that
# wakes the array does not reliably leave the stores it writes there, the next one does (Krackan Point, Ryzen AI 1.9).
WAKE_DISPATCHES = 2 if WINDOWS else 1
# Whether other programs' hardware contexts may run on the NPU between two dispatches of a process without its turn
# knowing (``overlay.npu_turn``: Artlite's processes alone). Windows' own services hold contexts on all the columns
# (WorkloadsSessionHost.exe, in ``xrt-smi examine -r aie-partitions``) and run between them; a context switch loses an
# overlay's state on the array, so its prologue runs before each of its dispatches there, queued ahead of it
# (``overlay.OverlayDevice._fresh``: ~1 ms a dispatch on Krackan Point).
FOREIGN_CONTEXTS = WINDOWS

if WINDOWS:
    import msvcrt

    def _lock(fd: int, wait: bool = True) -> bool:
        while True:  # (LK_LOCK would retry once a second and give up after 10)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                if not wait:
                    return False
                time.sleep(0.02)

    def _unlock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fd: int, wait: bool = True) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _same_file(fd: int, path: str) -> bool:
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except OSError:
        return False


@contextlib.contextmanager
def file_lock(path: str, *, wait: bool = True) -> Iterator[bool]:
    """An exclusive lock between processes and threads (each holder opens the file itself): flock, on Windows a lock of
    the file's first byte (its position, which stays 0). The lock is taken only while ``path`` still names the locked
    file, so a holder may delete the file (``artlite.cache``'s cleaning): a waiter then opens the new one. Yields
    whether it holds the lock: ``wait=False`` gives up at once when another holder has it (False)."""
    while True:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            if not _lock(fd, wait):
                yield False
                return
            try:
                if _same_file(fd, path):
                    yield True
                    return
            finally:
                _unlock(fd)
        finally:
            os.close(fd)


def flush_files(*paths: str) -> None:
    """The data of the files ``paths`` on the disk (fsync), before a rename or a marker publishes them: after a crash or
    a power loss an unsynced file can be empty under its final name (XFS; ext4 unless it replaced a file). (Opened
    for writing: Windows flushes only a writable handle.)"""
    for path in paths:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def group_options() -> dict[str, Any]:
    """``subprocess.Popen`` options of a child that leads a new process group (``kill_group``)."""
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}


def kill_group(proc: subprocess.Popen) -> None:
    """Kill a child started with ``group_options`` while it runs, and the processes it started (Windows: its process
    tree); then reap it."""
    if proc.poll() is None:
        if WINDOWS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
            if proc.poll() is None:
                proc.kill()
        else:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


# The CPUs the process may run on as Artlite loads, before any ``on_cpu`` (Linux; else empty).
START_CPUS = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()


def start_cpus() -> None:
    """The calling thread back on the CPUs the process started with (Linux; else nothing). A thread inherits its
    creator's affinity, so one that a thread inside ``on_cpu`` starts would share that CPU: a worker thread's
    initializer."""
    if START_CPUS:
        os.sched_setaffinity(0, START_CPUS)


@contextlib.contextmanager
def on_cpu(cpu: int) -> Iterator[None]:
    """The calling thread on CPU ``cpu`` meanwhile (Linux; if its affinity allows that CPU), its affinity restored
    after; else (cpu < 0, Windows) nothing changes."""
    get, put = getattr(os, "sched_getaffinity", None), getattr(os, "sched_setaffinity", None)
    old = get(0) if get is not None and cpu >= 0 else set()
    if cpu not in old:
        yield
        return
    put(0, {cpu})
    try:
        yield
    finally:
        put(0, old)


def uptime() -> float:
    """Seconds since the system started, its sleeps included (Linux: CLOCK_BOOTTIME, as ``time.monotonic`` stands
    still there while the system sleeps)."""
    clock = getattr(time, "CLOCK_BOOTTIME", None)
    return time.monotonic() if clock is None else time.clock_gettime(clock)


def process_memory() -> tuple[int, int] | None:
    """(bytes of RAM this process holds, the most it held so far): Linux's VmRSS and VmHWM, Windows' working set and
    its peak; None when unknown. The NPU's buffers are among them (pinned memory of the process), a mapped model
    file's pages only while the process has them mapped."""
    if WINDOWS:
        import ctypes

        class Counters(ctypes.Structure):  # (PROCESS_MEMORY_COUNTERS)
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + \
                [(name, ctypes.c_size_t) for name in ("peak", "now", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
                                                      "pagefile", "peak_pagefile")]

        pm = Counters()
        pm.cb = ctypes.sizeof(pm)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        return (int(pm.now), int(pm.peak)) if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pm), pm.cb) \
            else None
    try:
        with open("/proc/self/status") as f:
            kb = {k: int(v.split()[0]) for k, _, v in (line.partition(":") for line in f) if k in ("VmRSS", "VmHWM")}
        return kb["VmRSS"] << 10, kb["VmHWM"] << 10
    except (OSError, KeyError, ValueError):
        return None


def available_memory() -> int | None:
    """Bytes of RAM the system can still give processes without swapping (Linux: MemAvailable, at most what the
    process's cgroups leave under their limits, ``_cgroup_room``; Windows: the available physical memory), or None when
    unknown."""
    if WINDOWS:
        import ctypes

        class Status(ctypes.Structure):  # (MEMORYSTATUSEX)
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                [(name, ctypes.c_ulonglong) for name in ("total", "avail", "total_page", "avail_page", "total_virtual",
                                                          "avail_virtual", "avail_extended")]

        st = Status()
        st.length = ctypes.sizeof(st)
        return int(st.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None
    try:
        with open("/proc/meminfo") as f:
            free = next((int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:")), None)
    except OSError:
        return None
    room = _cgroup_room()
    return free if room is None or free is None else min(free, room)


def _cgroup_room() -> int | None:
    """(Linux, cgroup v2) The least room under memory.max and memory.high of the process's cgroup and its ancestors (a
    container's, a ``systemd-run -p MemoryMax=`` scope's: past it the kernel reclaims or kills the process although
    the system has memory), their reclaimable file cache counted as room; None without such a limit."""
    try:
        with open("/proc/self/cgroup") as f:
            path = next((line.split(":", 2)[2].strip() for line in f if line.startswith("0::")), None)
    except OSError:
        return None
    if path is None:
        return None
    room = None
    d = os.path.join("/sys/fs/cgroup", path.lstrip("/"))
    while d.startswith("/sys/fs/cgroup/"):
        try:
            limits = []
            for name in ("memory.max", "memory.high"):
                with open(os.path.join(d, name)) as f:
                    v = f.read().strip()
                if v != "max":
                    limits.append(int(v))
            if limits:
                with open(os.path.join(d, "memory.current")) as f:
                    used = int(f.read())
                with open(os.path.join(d, "memory.stat")) as f:
                    cache = next((int(line.split()[1]) for line in f if line.startswith("file ")), 0)
                r = min(limits) - used + cache
                room = r if room is None else min(room, r)
        except (OSError, ValueError):
            pass
        d = os.path.dirname(d)
    return room


def widen_pipe(fd: int, nbytes: int) -> None:
    """A pipe's buffer raised to hold ``nbytes`` (Linux: up to the system's ``pipe-max-size``, 1 MB by default), so that
    a child writes that much without waiting for the reader; elsewhere (or refused) it stays as it is."""
    setsize = getattr(fcntl, "F_SETPIPE_SZ", None) if not WINDOWS else None
    if setsize is None:
        return
    try:
        with open("/proc/sys/fs/pipe-max-size") as f:
            nbytes = min(nbytes, int(f.read()))
        fcntl.fcntl(fd, setsize, nbytes)
    except (OSError, ValueError):
        pass
