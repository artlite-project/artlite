"""The render manifest (operators/render_cache.py): keys from constructor arguments, a compile that finds its build
without rendering, its own or one a planning process rendered (no NPU)."""

import contextlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from artlite import cache, planning, precompile
from artlite.build_dir import Build, BuildKind, Temps
from artlite.operators import FusedOperator
from artlite.operators import render_cache as rc

from .elementwise import GeluOperator, SiluOperator, StreamOperator
from .test_fused import AddOperator


def test_keys(request: pytest.FixtureRequest) -> None:
    """Equal constructor arguments: one key; other arguments, a shadowed method, a function argument: another or
    none."""
    if request.config.getoption("--dump-designs"):
        pytest.skip("--dump-designs")  # (its ArtcOperator.compile, a function of conftest: no operator has a key)
    a, b = SiluOperator(size=2048), SiluOperator(size=2048)
    assert rc._op_key(a) is not None and rc._op_key(a) == rc._op_key(b)
    assert rc._op_key(SiluOperator(size=4096)) != rc._op_key(a)
    assert rc._op_key(GeluOperator(size=2048)) != rc._op_key(a)
    c = SiluOperator(size=2048)
    c.get_kernel_src = lambda: ""  # (a variant build)
    assert rc._op_key(c) is None
    with pytest.raises(rc._NoKey):
        rc._describe(lambda: 0, set(), set())
    assert rc._describe({"x": np.arange(3)}, set(), set()) != rc._describe({"x": np.arange(1, 4)}, set(), set())

    def fused(ops: list[StreamOperator]) -> FusedOperator:
        return FusedOperator(name="t_rc", runlist=[(ops[0], "x", "y"), (ops[1], "y", "z")], input_args=["x"],
                             output_args=["z"])

    # one operator object twice (one design) vs two equal ones (two designs)
    assert rc._fused_key(fused([a, a])) != rc._fused_key(fused([a, b]))
    assert rc._fused_key(fused([a, b])) == rc._fused_key(fused([b, a]))


def _silu_add() -> FusedOperator:
    """The runlist of ``test_fused.TestFusedOperator.test_silu_add`` (its designs are built there already)."""
    return FusedOperator(name="test_silu_add", runlist=[(SiluOperator(size=1024), "in", "scratch"),
                                                        (AddOperator(size=1024), "in", "scratch", "out")],
                         input_args=["in"], output_args=["out"])


def test_hit() -> None:
    """A second compile of equal operators attaches the first's build without rendering (an ArtcOperator, a
    FusedOperator)."""
    first = SiluOperator(size=1024).compile()
    f1 = _silu_add().compile()
    again = SiluOperator(size=1024)
    f2 = _silu_add()

    def no_render() -> None:
        raise AssertionError("rendered")

    assert rc._op_key(again) is not None  # (memoized: the shadowed build_spec does not void it)
    again.build_spec = f2.build_spec = no_render
    again.compile()
    f2.compile()
    assert again.program.build == first.program.build and f2.build == f1.build
    assert again.program.build.done and f2.build.done


@pytest.mark.skipif(planning.planning_active(), reason="host only")
def test_precompiled() -> None:
    """A design that a planning process rendered and this one built (``precompile``) is in the manifest: its compile
    attaches it without rendering, and so does another operator's whose render gives the same design."""
    ops = [SiluOperator(size=3072), SiluOperator(size=3072, repeat=1)]  # (other arguments, the same design)
    keys = {e.key for op in ops if (e := rc.entry_of(op)) is not None}
    assert len(keys) == 2
    for key in keys:
        if os.path.exists(rc._path(key)):
            os.remove(rc._path(key))
    assert all(rc.lookup(op) is None for op in ops)
    code = ("from tests.operators.elementwise import SiluOperator\n"
            "SiluOperator(size=3072).compile()\nSiluOperator(size=3072, repeat=1).compile()")
    pre = precompile.Precompiler([[sys.executable, "-c", code]], cwd=os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    try:
        pre.wait()
    finally:
        pre.close()
    assert (pre.queue.submitted, pre.queue.failed) == (1, 0)
    assert all(rc.lookup(op) is not None for op in ops)


@pytest.fixture
def entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[SiluOperator, Build]:
    """An operator and a complete build, in a cache of their own."""
    monkeypatch.setattr(cache, "toolchain_dir", lambda *parts: str(tmp_path.joinpath(*parts)))
    build = Build(str(tmp_path / "rtc_x"))
    with _making(build) as temps:
        for name in build.outputs:
            Path(temps.path, name).write_bytes(b"x")
    return SiluOperator(size=3072), build


def _making(build: Build) -> contextlib.AbstractContextManager[Temps]:
    return build.making(kind=BuildKind.RTC, label="SiluOperator", clang_flags=[], aiecc_flags=[])


def test_entry_of_other_sources(entries: tuple[SiluOperator, Build]) -> None:
    """The entry of a planning process of another checkout is not recorded (its spec was built with this one's kernel
    headers); this checkout's is."""
    op, build = entries
    entry = rc.entry_of(op)
    assert entry is not None and rc.lookup(op) is None
    rc.store(entry._replace(sources="another"), build)
    assert rc.lookup(op) is None
    rc.store(entry, build)
    assert rc.lookup(op) == build


def test_entry_of_unfinished_build(entries: tuple[SiluOperator, Build]) -> None:
    """A build directory that is being rebuilt in place, or whose rebuild was killed, is no hit."""
    op, build = entries
    rc.store(rc.entry_of(op), build)
    with _making(build) as temps:
        assert rc.lookup(op) is None
        for name in build.outputs:
            Path(temps.path, name).write_bytes(b"x")
    assert rc.lookup(op) == build


def test_store_fails(entries: tuple[SiluOperator, Build], monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry that cannot be written (a full disk, a file another process reads on Windows) is only missing."""
    op, build = entries

    def full(*_: object) -> None:
        raise OSError("no space")

    monkeypatch.setattr(os, "replace", full)
    rc.store(rc.entry_of(op), build)
    assert rc.lookup(op) is None
