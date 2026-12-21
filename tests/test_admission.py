"""``artlite.admission``'s CPUs shared by every Artlite process (``cpus``), on lock files of a temporary
directory. No NPU."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from artlite import admission, portable, settings


@pytest.fixture
def slots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    paths = [f"{tmp_path}/{k}" for k in range(4)]
    monkeypatch.setattr(admission, "cpu_slots", lambda: paths)
    return paths


def test_cpus_shared(slots: list[str]) -> None:
    """A taker gets the free CPUs up to what it wants, and gives them back."""
    with admission.cpus(3) as a:
        assert a == 3
        with admission.cpus(8) as b:
            assert b == 1
    with admission.cpus(8) as c:
        assert c == 4


def test_cpus_wait(slots: list[str]) -> None:
    """With none free, a taker waits until one is released."""
    got: list[int] = []

    def take() -> None:
        with admission.cpus(2) as n:
            got.append(n)

    with admission.cpus(4):
        t = threading.Thread(target=take)
        t.start()
        time.sleep(0.6)
        assert not got
    t.join(5)
    assert got == [2]


def test_cpus_of_a_process_that_ends(slots: list[str]) -> None:
    """A process that ends (here killed) releases its CPUs."""
    code = ("import sys, time; from artlite import admission; paths = sys.argv[1:]; "
            "admission.cpu_slots = lambda: paths\nwith admission.cpus(4): print('held', flush=True); time.sleep(60)")
    with subprocess.Popen([sys.executable, "-c", code, *slots], stdout=subprocess.PIPE, text=True) as p:
        assert p.stdout is not None and p.stdout.readline().strip() == "held"
        for path in slots:
            with portable.file_lock(path, wait=False) as mine:
                assert not mine
        p.kill()
        p.wait()
    with admission.cpus(4) as n:
        assert n == 4


@pytest.mark.skipif(portable.WINDOWS, reason="POSIX: an orphan's parent changes")
@pytest.mark.parametrize("delay", [0.0, 1.0], ids=["importing", "watching"])
def test_planning_ends_with_its_parent(delay: float) -> None:
    """A planning process (its own process group and the starter's pid, as ``Precompiler`` starts it) whose parent is
    killed before closing it ends too, even inside code that never returns: killed while the planner still imports
    Artlite (before its watch starts, its parent already another) or after."""
    child = ("import os, subprocess, sys, time\n"
             "p = subprocess.Popen([sys.executable, '-c', 'import artlite.parallel_compile\\nwhile True: pass'], "
             f"env={{**os.environ, {settings.PLANNING.name!r}: '1', {settings.PLAN_SINK.name!r}: '', "
             f"{settings.PLAN_PARENT.name!r}: str(os.getpid())}}, start_new_session=True)\n"
             "print(p.pid, flush=True)\ntime.sleep(60)")
    with subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True) as p:
        assert p.stdout is not None
        planner = int(p.stdout.readline())
        time.sleep(delay)  # (1 s: the planner imported Artlite, its watch runs)
        p.kill()
        p.wait()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10 and _alive(planner):
        time.sleep(0.1)
    alive = _alive(planner)
    if alive:
        os.kill(planner, signal.SIGKILL)  # (no orphan left spinning)
    assert not alive


def _alive(pid: int) -> bool:
    """Whether process ``pid`` runs (a zombie has ended)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False
