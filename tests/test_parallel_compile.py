"""``artlite.parallel_compile``'s CPUs shared by every Artlite process (``cpus``), on lock files of a temporary
directory. No NPU."""

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from artlite import parallel_compile as PC
from artlite import portable


@pytest.fixture
def slots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    paths = [f"{tmp_path}/{k}" for k in range(4)]
    monkeypatch.setattr(PC, "cpu_slots", lambda: paths)
    return paths


def test_cpus_shared(slots: list[str]) -> None:
    """A taker gets the free CPUs up to what it wants, and gives them back."""
    with PC.cpus(3) as a:
        assert a == 3
        with PC.cpus(8) as b:
            assert b == 1
    with PC.cpus(8) as c:
        assert c == 4


def test_cpus_wait(slots: list[str]) -> None:
    """With none free, a taker waits until one is released."""
    got: list[int] = []

    def take() -> None:
        with PC.cpus(2) as n:
            got.append(n)

    with PC.cpus(4):
        t = threading.Thread(target=take)
        t.start()
        time.sleep(0.6)
        assert not got
    t.join(5)
    assert got == [2]


def test_cpus_of_a_process_that_ends(slots: list[str]) -> None:
    """A process that ends (here killed) releases its CPUs."""
    code = ("import sys, time; from artlite import parallel_compile as PC; paths = sys.argv[1:]; "
            "PC.cpu_slots = lambda: paths\nwith PC.cpus(4): print('held', flush=True); time.sleep(60)")
    with subprocess.Popen([sys.executable, "-c", code, *slots], stdout=subprocess.PIPE, text=True) as p:
        assert p.stdout is not None and p.stdout.readline().strip() == "held"
        for path in slots:
            with portable.file_lock(path, wait=False) as mine:
                assert not mine
        p.kill()
        p.wait()
    with PC.cpus(4) as n:
        assert n == 4
