"""The builds (operators/build.py): one content-only cache key per spec, artifacts published whole (no NPU, the tools
replaced by fakes), a precompiled header that outlives a touch of its files (clang)."""

import dataclasses
import io
import itertools
import os
import shutil
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TextIO

import pytest

from artlite import cache, portable
from artlite.build_dir import Build, BuildKind, State, Temps
from artlite.operators import build, toolchain
from artlite.operators.build import BuildSpec

RTC = BuildSpec(kind=BuildKind.RTC, label="T", source="void f() {}\n", design="{}\n")
FUSED = BuildSpec(kind=BuildKind.FUSED, label="F", source="void f() {}\n", design="{}\n")


def _toolchain_at(monkeypatch: pytest.MonkeyPatch, venv: str, checkout: str, *, flag: str = "-O2") -> None:
    """A toolchain installed in ``venv`` and Artlite checked out at ``checkout`` (no toolchain needed)."""
    monkeypatch.setattr(toolchain, "peano_dir", lambda: f"{venv}/llvm-aie")
    monkeypatch.setattr(toolchain, "INCLUDE_DIR", f"{checkout}/include")
    monkeypatch.setattr(toolchain, "clang_cmd_common", lambda: [
        f"{venv}/llvm-aie/bin/clang++", flag, f"-I{checkout}/include"])


@pytest.fixture
def compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    """A compile command whose paths are the only thing a test changes."""
    monkeypatch.setattr(build, "headers_key", lambda: "headers")
    _toolchain_at(monkeypatch, "/venv", "/checkout")


def test_key_fields(compiler: None) -> None:
    """Every field of a spec that reaches the build is in its key (a field that changed what is built without changing
    the key would serve a stale build)."""
    changes = {
        "source": "void g() {}\n", "design": "{ }\n", "clang_flags": ("-DX=1",), "profile_key": ("counters",),
    }
    for spec in (RTC, FUSED):
        base = spec.cache_key()
        assert spec.cache_key() == base
        for name, value in changes.items():
            assert dataclasses.replace(spec, **{name: value}).cache_key() != base, (spec.kind, name)
    assert RTC.cache_key() != FUSED.cache_key()  # (the kinds' outputs)
    assert dataclasses.replace(RTC, label="U").cache_key() == RTC.cache_key()  # (the label names, not builds)
    assert dataclasses.replace(RTC, indirect_calls=(("a", "b"),)).cache_key() == RTC.cache_key()  # (a check's)


def test_key_is_content_only(compiler: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The key holds no paths the cache covers otherwise and no modification times: another checkout or venv with the
    same headers, a moved cache or a reinstalled toolchain finds the same builds; the headers' contents and the flags
    count, and so does another compiler or include directory (by path: a prototype llvm-aie's builds stay apart)."""
    base = RTC.cache_key()
    _toolchain_at(monkeypatch, "/other-venv", "/elsewhere")
    monkeypatch.setattr(cache, "ROOT", "/moved")
    assert RTC.cache_key() == base
    _toolchain_at(monkeypatch, "/other-venv", "/elsewhere", flag="-O3")
    assert RTC.cache_key() != base
    _toolchain_at(monkeypatch, "/venv", "/checkout")
    assert RTC.cache_key() == base
    monkeypatch.setattr(toolchain, "clang_cmd_common", lambda: ["/proto/bin/clang++", "-O2"])
    other = RTC.cache_key()
    monkeypatch.setattr(toolchain, "clang_cmd_common", lambda: ["/venv/llvm-aie/bin/clang++", "-O2", "-I/exp/inc"])
    assert len({base, other, RTC.cache_key()}) == 3
    _toolchain_at(monkeypatch, "/venv", "/checkout")
    monkeypatch.setattr(build, "headers_key", lambda: "other headers")
    assert RTC.cache_key() != base
    monkeypatch.setattr(build, "headers_key", lambda: "headers")
    assert RTC.cache_key() == base
    monkeypatch.setattr(build, "builder_key", lambda: "another array builder")
    assert RTC.cache_key() != base


def test_files_key(tmp_path: Path) -> None:
    """The headers' and the builder's keys hold every file's relative path and contents."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.h").write_text("1")
    base = build._files_key(str(tmp_path), "**/*")
    (tmp_path / "sub" / "a.h").write_text("2")
    changed = build._files_key(str(tmp_path), "**/*")
    (tmp_path / "sub" / "a.h").rename(tmp_path / "a.h")
    assert len({base, changed, build._files_key(str(tmp_path), "**/*")}) == 3


class _Dist:
    def __init__(self, version: str, record: str) -> None:
        self.version, self._record = version, record

    def read_text(self, name: str) -> str | None:
        return self._record if name == "RECORD" else None


def test_toolchain_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """The toolchain's directory is named by the wheel's version and files: not by the venv (entry scripts, the
    installer's files), so a reinstall or another venv finds it; a wheel with other files gets another."""
    record = ("llvm-aie/bin/clang++,sha256=AAA,221704\n../../../bin/tool,sha256=VENV1,314\n"
              "x.dist-info/INSTALLER,sha256=uv,2\nx.dist-info/RECORD,,\nmod/__pycache__/a.pyc,,\n")
    dists = {"llvm_aie": _Dist("1.4", record)}
    monkeypatch.setattr(cache.metadata, "distribution", lambda name: dists[name])

    def tc_id() -> str:
        cache.toolchain.cache_clear()
        return cache.toolchain_id()

    try:
        base = tc_id()
        dists["llvm_aie"] = _Dist("1.4", record.replace("VENV1", "VENV2").replace("uv", "pip"))
        assert tc_id() == base
        dists["llvm_aie"] = _Dist("1.4", record.replace("AAA", "BBB"))
        assert tc_id() != base
        dists["llvm_aie"] = _Dist("1.5", record)
        assert tc_id() != base
    finally:
        cache.toolchain.cache_clear()
    assert cache.record_files(record) == ["llvm-aie/bin/clang++,sha256=AAA,221704"]


class FakeTools:
    """The build tools: clang writes its ``-o`` file (and its ``.su`` next to it), the array builder its outputs, after
    the kernels; ``kill`` names a step at which the tool dies, ``fail`` one at which it fails, each leaving what it had
    written."""

    def __init__(self) -> None:
        self.kill: str | None = None
        self.fail: str | None = None
        self.array_runs = 0
        self.clang_runs = 0

    def _write(self, path: str, text: str, tool: str) -> None:
        with open(path, "w") as f:
            f.write("partial" if tool in (self.kill, self.fail) else text)
        if self.kill == tool:
            raise KeyboardInterrupt
        if self.fail == tool:
            raise RuntimeError(f"{tool} failed")

    def run(self, cmd: list[str], *, log: TextIO | None = None) -> None:
        if "-o" not in cmd:
            return
        out = cmd[cmd.index("-o") + 1]
        self.clang_runs += 1
        self._write(out, "object", "clang" if out.endswith(".o") else "pch")
        if "-fstack-usage" in cmd:
            open(out[: -len(".o")] + ".su", "w").close()

    def array(self, text: str, *, path: str, clang: str, run: Callable[..., None], kernels: Callable[[], None],
              fused: str | None, threads: int | None = None) -> str:
        self.array_runs += 1
        kernels()
        for name in (f"{fused}.elf",) if fused else ("main.pdi", "insts.bin"):
            self._write(os.path.join(path, name), name, "array")
        return "built"


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeTools:
    fake = FakeTools()
    for name, value in {"clangpp": lambda: "clang++", "peano_dir": lambda: "/peano",
                        "clang_cmd_common": lambda: ["clang++"], "run": fake.run}.items():
        monkeypatch.setattr(toolchain, name, value)
    monkeypatch.setattr(build.array_build, "build", fake.array)
    monkeypatch.setattr(cache, "ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("ARTLITE_SKIP_CHECKS", "1")
    monkeypatch.setenv("ARTLITE_IGNORE_CACHE", "0")
    return fake


def _only_build() -> Build:
    (name,) = [d for d in os.listdir(cache.toolchain_dir()) if d.startswith(("rtc_", "fused_"))]
    return Build(cache.toolchain_dir(name))


def test_build_caches(tools: FakeTools) -> None:
    for spec, outputs in ((RTC, ("main.pdi", "insts.bin")), (FUSED, ("F.elf",))):
        tools.array_runs = 0
        built = build.build(spec)
        assert built.done and built.outputs == outputs and [built.read(n).decode() for n in outputs] == list(outputs)
        with built.files() as temps:
            assert os.path.exists(temps.object) and os.path.exists(temps.frames) and os.path.exists(temps.log)
        assert build.build(spec) == built and tools.array_runs == 1
        assert os.path.dirname(built.path) == cache.toolchain_dir().rstrip(os.sep)


def test_build_entry(tools: FakeTools) -> None:
    """A build says what it holds and how it was compiled, without paths of this machine (``entry.json``), a hit records
    its use."""
    built = build.build(FUSED)
    info = built.info()
    assert (info["kind"], info["label"], info["state"]) == ("fused", "F", "done")
    assert f"--target={toolchain.AIE_TARGET}" in info["clang_flags"]
    assert not [a for a in info["clang_flags"] if os.sep in a]
    entry = os.path.join(built.path, cache.ENTRY_JSON)
    old = time.time() - 2 * cache.TOUCH_S
    os.utime(entry, (old, old))
    build.build(FUSED)
    assert os.path.getmtime(entry) > old + cache.TOUCH_S


def test_rebuild_starts_empty(tools: FakeTools, monkeypatch: pytest.MonkeyPatch) -> None:
    """A design built again keeps nothing of its earlier build: neither the archive of its files nor what others derived
    from them."""
    built = build.build(RTC)
    built.pack()
    os.makedirs(built.pages)
    assert built.packed
    monkeypatch.setenv("ARTLITE_IGNORE_CACHE", "1")
    build.build(RTC)
    assert built.done and not built.packed and not os.path.exists(built.pages) and tools.array_runs == 2


@pytest.mark.parametrize("tool", ["pch", "clang", "array"])
def test_killed_build_is_built_again(tools: FakeTools, tool: str) -> None:
    """What a killed tool wrote is never taken for cached: the build stays ``building`` until one succeeded."""
    tools.kill = tool
    with pytest.raises(KeyboardInterrupt):
        build.build(RTC)
    built = _only_build()
    assert built.info()["state"] == State.BUILDING and not built.done
    tools.kill = None
    assert build.build(RTC) == built and built.done and built.pdi() == b"main.pdi"
    with built.files() as temps, open(temps.object) as f:
        assert f.read() == "object"
    runs = tools.array_runs
    build.build(RTC)
    assert tools.array_runs == runs
    pchs = os.listdir(cache.toolchain_dir("pch"))
    assert len(pchs) == 1 and not pchs[0].endswith(".tmp.pch"), pchs


@pytest.mark.parametrize("tool", ["clang", "array"])
def test_failed_build_keeps_its_files(tools: FakeTools, tool: str) -> None:
    """A build that failed is no cache hit; its files stay plain, the error in its log."""
    tools.fail = tool
    with pytest.raises(RuntimeError, match=f"{tool} failed"):
        build.build(RTC)
    built = _only_build()
    assert built.info()["state"] == State.FAILED and not built.done and not built.packed
    temps = Temps(built.temps)
    with open(temps.log) as f:
        assert f.read().endswith(f"RuntimeError: {tool} failed\n")
    assert os.path.exists(temps.source) and os.path.exists(temps.design)
    tools.fail = None
    assert build.build(RTC).done


def test_published_files_reach_the_disk_first(tools: FakeTools, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """What a rename or the state ``done`` publishes is flushed before (a crash can leave an unsynced file empty under its
    name): the precompiled header under its temporary name, the outputs while the build is ``building``."""
    probe = tmp_path / "probe"
    probe.write_text("x")
    portable.flush_files(str(probe))
    flushed: dict[str, str | None] = {}

    def flush(*paths: str) -> None:
        flushed.update({os.path.basename(p).split(".tmp")[0].removesuffix(f".{os.getpid()}"):
                        Build(os.path.dirname(p)).info().get("state") for p in paths})

    monkeypatch.setattr(portable, "flush_files", flush)
    built = build.build(RTC)
    assert {k: v for k, v in flushed.items() if v} == {"main.pdi.zst": "building", "insts.bin.zst": "building"}, flushed
    assert len(flushed) == 3 and built.done  # (the header)


def test_pch_of_touched_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Headers with new modification times and the same contents (a reinstall, a checkout): clang takes their
    precompiled header, and a kernel that includes them reads none of them again."""
    include = tmp_path / "include"
    include.mkdir()
    (include / "lib.h").write_text("#pragma once\ninline int twice(int x) { return 2 * x; }\n")
    (include / "operators.h").write_text('#pragma once\n#include "lib.h"\n')
    monkeypatch.setattr(cache, "ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(build, "OPERATORS_H", str(include / "operators.h"))
    clang_cmd = [toolchain.clangpp(), "-O2", "-std=c++20", f"-I{include}", f"--target={toolchain.AIE_TARGET}"]
    pch = build.compile_pch(clang_cmd=clang_cmd)
    for i, header in enumerate(include.iterdir()):
        os.utime(header, (time.time() + 100 * i + 100,) * 2)
    assert build.compile_pch(clang_cmd=clang_cmd) == pch
    monkeypatch.setattr(toolchain, "clang_cmd_common", lambda: [arg for arg in clang_cmd if "--target" not in arg])
    spec = dataclasses.replace(RTC, source='#include "operators.h"\n#include "lib.h"\nint f(int x) { return twice(x); }\n')
    written = os.stat(pch).st_mtime_ns
    build.compile_kernel(spec, Temps(str(tmp_path)))  # (clang fails on a header it does not take)
    assert build.compile_pch(clang_cmd=spec.clang_cmd) == pch and os.stat(pch).st_mtime_ns == written
    assert (tmp_path / "kernel.o").exists()


def test_failed_tool_shows_its_errors() -> None:
    """A failed tool's error has its whole output when that is short; else the error lines and the end, what is left out
    counted, and the log has all of it."""
    log = io.StringIO()
    with pytest.raises(RuntimeError, match=r"rc=3.*\none\ntwo$"):
        toolchain.run([sys.executable, "-c", "print('one'); print('two'); raise SystemExit(3)"], log=log)
    assert log.getvalue().endswith("\none\ntwo\n[exit code 3]\n\n")
    lines = [f"warning {i}" for i in range(5000)]
    lines[2000] = "x.cc:1:2: error: boom"
    text = toolchain._excerpt("\n".join(lines))
    assert text.splitlines()[:6] == ["... (2000 lines)", lines[2000], *lines[2001:2004], f"... ({5000 - 40 - 2004} lines)"]
    assert text.endswith("\n".join(lines[-40:])) and len(text.splitlines()) == 46


@pytest.mark.skipif(sys.platform == "win32", reason="vfork is POSIX's")
def test_tools_start_while_the_environment_changes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tools start on several threads while another one sets variables, as pytest does around each test."""
    tool = shutil.which("true")
    assert tool is not None
    with ThreadPoolExecutor(8) as pool:
        runs = [pool.submit(toolchain.run, [tool], cwd=str(tmp_path)) for _ in range(2000)]
        for k in itertools.count():
            monkeypatch.setenv(f"CHANGED_{k % 400}", "v" * (k % 300))
            if k % 3 == 0:
                monkeypatch.delenv(f"CHANGED_{7 * k % 400}", raising=False)
            if k % 50 == 0:
                time.sleep(0.0005)  # (the GIL to the threads)
            if all(r.done() for r in runs[-8:]):
                break
        for r in runs:
            r.result()
