"""``artlite.planning``: a planning process ends with the process that started it. No NPU."""

import os
import signal
import subprocess
import sys
import time

import pytest

from artlite import portable, settings


@pytest.mark.skipif(portable.WINDOWS, reason="POSIX: an orphan's parent changes")
@pytest.mark.parametrize("delay", [0.0, 1.0], ids=["importing", "watching"])
def test_planning_ends_with_its_parent(delay: float) -> None:
    """A planning process (its own process group and the starter's pid, as ``Precompiler`` starts it) whose parent is
    killed before closing it ends too, even inside code that never returns: killed while the planner still imports
    Artlite (before its watch starts, its parent already another) or after."""
    child = ("import os, subprocess, sys, time\n"
             "p = subprocess.Popen([sys.executable, '-c', 'import artlite.planning\\nwhile True: pass'], "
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
