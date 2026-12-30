"""The NPU's turn between processes (``csrc/artlite/turn.h``: a lock file), on the host: another process that used the
turn is a peer (``turn_peers``) until it ends; a wait for another's turn is counted (``turn_waited``). On the NPU: the
creation of a hardware context is a turn (``NewContext``)."""

import select
import subprocess
import sys
import threading
import time

import pytest

from artlite import _native, planning

from .operators.elementwise import GeluOperator

# (the background compilation's planning run would take turns beside these)
alone = pytest.mark.skipif(planning.planning_active(), reason="host only")

PEER = """
import sys
from artlite import _native
_native.turn_enter()
_native.turn_leave()
print("ready", flush=True)
sys.stdin.read()
"""


@alone
def test_peers() -> None:
    before = _native.turn_peers()  # (another NPU process of the machine is a peer too)
    p = subprocess.Popen([sys.executable, "-c", PEER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready"
        assert _native.turn_peers()
        assert not _native.turn_contended()  # (it holds no turn, nor waits for one)
    finally:
        p.stdin.close()
        p.wait(30)
    t0 = time.monotonic()
    while not before and _native.turn_peers():  # (its locks go with its descriptor; others' processes may end later)
        assert time.monotonic() - t0 < 5
        time.sleep(0.01)

HOLDER = """
import sys
from artlite import _native
_native.turn_enter()
print("holding", flush=True)
sys.stdin.readline()
print("contended" if _native.turn_contended() else "alone", flush=True)
_native.turn_leave()
sys.stdin.read()
"""


@alone
def test_waited() -> None:
    """A process waiting for another's turn: a waiter (``turn_contended`` in the holder), the wait counted
    (``turn_waited``, which a process subtracts when timing its own work), the turn then a foreign one."""
    p = subprocess.Popen([sys.executable, "-c", HOLDER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "holding"
        w0, f0 = _native.turn_waited(), _native.turn_foreign()

        def release() -> None:
            time.sleep(0.3)
            p.stdin.write("\n")
            p.stdin.flush()

        threading.Thread(target=release).start()
        t0 = time.perf_counter()
        _native.turn_enter()
        t = time.perf_counter() - t0
        _native.turn_leave()
        assert p.stdout.readline().strip() == "contended"
        waited = _native.turn_waited() - w0
        assert 0.25 < waited <= t + 1e-3 and _native.turn_foreign() == f0 + 1, (waited, t)
        w1 = _native.turn_waited()
        _native.turn_enter()  # (no other holder: no wait counted)
        _native.turn_leave()
        assert _native.turn_waited() == w1
    finally:
        p.stdin.close()
        p.wait(30)


CREATOR = """
import sys
import numpy as np
from artlite import _native
from artlite.build_dir import Build
dev, pdi = _native.Device(), np.frombuffer(Build(sys.argv[1]).pdi(), np.uint8)
print("ready", flush=True)
sys.stdin.readline()
f = _native.turn_foreign()
context = dev.create_context(pdi)
print(_native.turn_foreign() - f, flush=True)
sys.stdin.read()
"""


def test_new_context() -> None:
    """A process creates a hardware context: once this process's turn has ended, whose next turn is then a foreign one (an
    overlay with code pages loads them again); the creation counts in the creating process as well."""
    prog = GeluOperator(size=512, num_columns=1, tile_size=512).compile().program
    p = subprocess.Popen([sys.executable, "-c", CREATOR, prog.build.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True)
    try:
        assert p.stdout.readline().strip() == "ready"
        _native.turn_enter()
        try:
            f = _native.turn_foreign()
            p.stdin.write("\n")
            p.stdin.flush()
            assert not select.select([p.stdout], [], [], 0.3)[0], "a context created in another process's turn"
        finally:
            _native.turn_leave()
        assert int(p.stdout.readline()) == 2  # (its turn after this process's, the context)
        _native.turn_enter()
        _native.turn_leave()
        assert _native.turn_foreign() == f + 1
        prog.kernel()
        assert _native.turn_foreign() == f + 2
    finally:
        p.stdin.close()
        p.wait(30)
