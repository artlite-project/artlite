"""What each switch of a build does, on a design that is not cached and on one that is, and what a failed build leaves
(operators/build.py, parallel_compile.py, ``artlite-cache bundle``): real compiles of small designs, no NPU."""

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from artlite.build_dir import Build, State, Temps

HERE = Path(__file__).resolve().parents[2]
COMPILE = """
import sys
from artlite import parallel_compile
from tests.operators.elementwise import SiluOperator
op = SiluOperator(size=int(sys.argv[1]))
exec(sys.argv[2])
parallel_compile.compile_all([op])
parallel_compile.finish_packing()
print("BUILD", op.program.build.path)
"""
CLEAN = {"ARTLITE_SAVE_TEMPS", "ARTLITE_LOG_COMMANDS", "ARTLITE_MEASURE_II", "ARTLITE_GENERATE_ASM", "ARTLITE_IGNORE_CACHE",
         "ARTLITE_PROFILE", "ARTLITE_SKIP_CHECKS", "ARTLITE_CACHE_GC"}


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> str:
    return str(tmp_path_factory.mktemp("cache"))


def _run(root: str, size: int, *, change: str = "", **switches: str) -> subprocess.CompletedProcess[str]:
    """Compile the operator of ``size`` in a process with ``switches``, after the statement ``change``."""
    env = {k: v for k, v in os.environ.items() if k not in CLEAN}
    return subprocess.run([sys.executable, "-c", COMPILE, str(size), change], cwd=HERE, capture_output=True, text=True,
                          env={**env, "ARTLITE_CACHE_DIR": root, "ARTLITE_CACHE_GC": "off", **switches}, check=False)


def _build(r: subprocess.CompletedProcess[str]) -> Build:
    assert r.returncode == 0, r.stderr
    return Build(next(line.split()[1] for line in r.stdout.splitlines() if line.startswith("BUILD ")))


SWITCHES = {name: i for i, name in enumerate(
    ("", "SAVE_TEMPS", "LOG_COMMANDS", "MEASURE_II", "GENERATE_ASM", "IGNORE_CACHE", "PROFILE"))}


@pytest.mark.parametrize("name", SWITCHES)
def test_switch(root: str, name: str) -> None:
    """Each switch alone, first on an empty entry, then on the build it left packed."""
    size = 1024 * (SWITCHES[name] + 1)
    on = {f"ARTLITE_{name}": "1"} if name else {}
    if name == "PROFILE":
        on["ARTLITE_PROFILE_DIR"] = os.path.join(root, "profile")
    keeps = name in ("SAVE_TEMPS", "LOG_COMMANDS")
    made = []
    for cached in (False, True):
        r = _run(root, size, **on)
        b = _build(r)
        assert b.done and os.path.isdir(b.temps) == keeps and b.packed != keeps, (cached, os.listdir(b.path))
        assert (b.temps in r.stderr) == keeps, r.stderr
        asm = os.path.join(b.asm, "kernel.cc.s")
        assert os.path.exists(asm) == (asm in r.stderr) == (name in ("MEASURE_II", "GENERATE_ASM")), r.stderr
        assert ("clang++" in r.stderr) == (name == "LOG_COMMANDS" and not cached), r.stderr
        assert ("II" in r.stdout) == (name == "MEASURE_II"), r.stdout
        if keeps:
            assert set(b.outputs) | {"kernel.cc", "design.json", "build.log"} <= set(os.listdir(b.temps))
        made.append((b.path, b.info()["created"], os.stat(os.path.join(b.path, b.outputs[0] + ".zst")).st_mtime_ns))
        b.pack()
        for f in os.listdir(b.asm) if os.path.isdir(b.asm) else ():
            os.remove(os.path.join(b.asm, f))
    assert (made[0] == made[1]) == (name != "IGNORE_CACHE"), made


@pytest.mark.parametrize(("tool", "change", "error"), [
    ("clang", 'src = op.get_kernel_src; op.get_kernel_src = lambda: src() + "\\n#error boom\\n"', "boom"),
    ("clang", "from artlite.array import link; link.TARGET = 'no-such-target'", "no-such-target")])
def test_failed_build(root: str, tmp_path: Path, tool: str, change: str, error: str) -> None:
    """The error names the directory with the compile's files, whose log has the command and its output, and the command
    that bundles them for a report."""
    r = _run(root, 65536, change=change)
    assert r.returncode == 1 and error in r.stderr
    line = next(x for x in r.stderr.splitlines() if x.startswith("the build's files: "))
    temps = Temps(line.split()[3])
    b = Build(os.path.dirname(temps.path))
    assert b.info()["state"] == State.FAILED and f"artlite-cache bundle {b.name}" in r.stderr
    with open(temps.log) as f:
        log = f.read()
    assert error in log and tool in log and ("[exit code 1]" in log or "(rc=1)" in log) and "llvm_aie" in log
    out = subprocess.run([sys.executable, "-m", "models.cache", "bundle", b.name], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "ARTLITE_CACHE_DIR": root}, check=True).stdout
    assert f"{b.name}.tgz" in out
    with tarfile.open(tmp_path / f"{b.name}.tgz") as tar:
        texts = {m.name: tar.extractfile(m).read().decode() for m in tar}
    assert set(texts) == {f"{b.name}/{n}" for n in ("entry.json", "build.log", "kernel.cc", "design.json")}
    assert not any(os.path.expanduser("~") in t for t in texts.values())
    assert json.loads(texts[f"{b.name}/entry.json"])["state"] == "failed"


def test_killed_build(root: str) -> None:
    """A process killed while it builds leaves its files plain; the next one builds the design again."""
    stop = "from artlite.operators import checks; import os, signal; " \
           "checks.check_stack = lambda **kw: os.kill(os.getpid(), signal.SIGKILL)"
    r = _run(root, 131072, change=stop)
    assert r.returncode == -9, r
    b = next(Build(os.path.join(tc, n)) for tc in [os.path.join(root, d) for d in os.listdir(root) if d.startswith("tc-")]
             for n in os.listdir(tc) if n.startswith("rtc_") and Build(os.path.join(tc, n)).info()["state"] == State.BUILDING)
    assert os.path.exists(os.path.join(b.temps, "kernel.o")) and not b.done
    assert _build(_run(root, 131072)) == b and b.done and b.packed


def test_loading_starts_a_due_cleaning(root: str) -> None:
    """A process that compiles nothing starts the cache's cleaning when it is due: the files an earlier one left plain are
    packed."""
    b = _build(_run(root, 196608, ARTLITE_SAVE_TEMPS="1"))
    old = time.time() - 2 * 3600
    os.utime(b.temps, (old, old))
    r = _run(root, 196608, change="from artlite.operators import build; build._make = None", ARTLITE_CACHE_GC="auto")
    assert _build(r) == b
    deadline = time.monotonic() + 30
    while not os.path.exists(os.path.join(root, "common", "gc.json")) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert b.packed and not os.path.exists(b.temps)
