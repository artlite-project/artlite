"""Tests for NPU-side profiling (artlite.profiling).

Each test runs in a subprocess because the profiling configuration is parsed
once per process (from ARTLITE_PROFILE_* env vars).
"""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from artlite import npu_regs
from artlite.array import model as M

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ONE_CORE_SCRIPT = """
import numpy as np
from ml_dtypes import bfloat16
from tests.operators.elementwise import GeluOperator

# 64 kernel calls (512-element tiles) per dispatch on one core
op = GeluOperator(size=64 * 512, num_columns=1, tile_size=512).compile()
x = np.random.default_rng(0).standard_normal(64 * 512, np.float32).astype(bfloat16)
op.run(x)
op.run(x)
"""


def _run_profiled(tmp_path: Path, profile_args: dict[str, str], script: str) -> str:
    env = dict(os.environ)
    env["ARTLITE_PROFILE_DIR"] = str(tmp_path / "artlite_profile")
    env.update(profile_args)
    r = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode and "NotImplementedError" in r.stderr:  # (counters read AIE tiles: not on Linux's own driver)
        pytest.skip(r.stderr.strip().splitlines()[-1])
    assert r.returncode == 0, f"profiled run failed:\n{r.stdout}\n{r.stderr}"
    return env["ARTLITE_PROFILE_DIR"]


@pytest.mark.npu_subprocess
def test_profiling_counters(tmp_path):
    """Counters mode reads back event0/event1 windows per dispatch: core counters (4), a memory-module counter (m:,
    DM bank conflicts) and shim counters (sh:, the shim DMA's tasks), in one run."""
    core = ["INSTR_EVENT_0:INSTR_EVENT_1", "INSTR_EVENT_1:INSTR_EVENT_0", "INSTR_EVENT_0:INSTR_EVENT_0",
            "INSTR_EVENT_1:INSTR_EVENT_1"]
    specs = [*core, "m:CONFLICT_DM_BANK_0:CONFLICT_DM_BANK_0", "sh:DMA_MM2S_0_START_TASK:DMA_MM2S_0_START_TASK",
             "sh:DMA_S2MM_0_FINISHED_TASK:DMA_S2MM_0_FINISHED_TASK"]
    out_dir = _run_profiled(tmp_path, {"ARTLITE_PROFILE": "1", "ARTLITE_PROFILE_COUNTERS": ",".join(specs)},
                            ONE_CORE_SCRIPT)

    files = os.listdir(out_dir)
    shim_files = [f for f in files if f.endswith("_sh_counters.json")]
    assert len(shim_files) == 1, f"expected 1 shim counters json, got {files}"
    files = [f for f in files if f.endswith("_counters.json") and f not in shim_files]
    assert len(files) == 1, f"expected 1 counters json, got {files}"
    with open(os.path.join(out_dir, files[0])) as f:
        events = json.load(f)

    counters = [e for e in events if e.get("ph") == "C" and e["cat"] == "npu_counter"]
    assert counters, "no counter events produced"

    # two dispatches x 4 core counters x 1 tile
    assert len([e for e in counters if e["name"].startswith("INSTR_EVENT")]) == 8
    assert "CONFLICT_DM_BANK_0->CONFLICT_DM_BANK_0 count" in {e["name"] for e in events if e.get("ph") == "C"}

    # host tracks per dispatch: wall time, the driver's device busy time, H clock
    host = {}
    for e in events:
        if e.get("ph") == "C" and e["cat"] == "host":
            host.setdefault(e["name"], []).append(e["args"]["value"])
    assert sorted(host) == ["H clock MHz", "device busy us", "dispatch wall us"]
    assert all(0 < b <= w for b, w in zip(host["device busy us"], host["dispatch wall us"]))
    assert all(0 < mhz <= 2000 for mhz in host["H clock MHz"])

    busy = [e for e in counters if e["name"] == "INSTR_EVENT_0->INSTR_EVENT_1 cycles"]
    counts = [e for e in counters if e["name"] == "INSTR_EVENT_0->INSTR_EVENT_0 count"]

    # 64 kernel calls (tiles) per dispatch; each window is tens of cycles
    assert counts and all(e["args"]["value"] == 64 for e in counts)
    assert all(0 < e["args"]["value"] for e in busy)
    # windows sum: 64 calls x ~0.5K cycles, well below 64 x 10k
    assert busy and all(e["args"]["value"] < 64 * 10_000 for e in busy)

    meta = [e for e in events if e.get("ph") == "M"]
    assert any(
        e.get("args", {}).get("name") == "tile(0,2)" for e in meta
    ), "tile metadata missing"

    with open(os.path.join(out_dir, shim_files[0])) as f:
        shim_events = json.load(f)
    shim = {}
    for e in shim_events:
        if e.get("ph") == "C":
            shim.setdefault(e["name"], []).append(e["args"]["value"])
    assert sorted(shim) == [
        "DMA_MM2S_0_START_TASK->DMA_MM2S_0_START_TASK count",
        "DMA_S2MM_0_FINISHED_TASK->DMA_S2MM_0_FINISHED_TASK count",
    ]
    assert all(v > 0 for vs in shim.values() for v in vs), shim


ARRAY_SCRIPT = """
import numpy as np
from ml_dtypes import bfloat16
from tests.operators.elementwise import GeluOperator

op = GeluOperator(size=16 * 1024, num_columns=8, num_channels=2, tile_size=512).compile()
op.run(np.random.default_rng(0).standard_normal(16 * 1024, np.float32).astype(bfloat16))
"""


def test_counter_limits():
    """Each tile module takes at most its AIE2P counters: core 4, memory module 2, memtile 4, shim 2."""
    from artlite.profiling import parse_counter_specs

    for prefix, n in (("", 4), ("m:", 2), ("mt:", 4), ("sh:", 2)):
        parse_counter_specs(",".join([f"{prefix}1:1"] * n))
        with pytest.raises(ValueError, match="at most"):
            parse_counter_specs(",".join([f"{prefix}1:1"] * (n + 1)))


def test_counter_registers():
    """The register map's counters: addresses and control words, and no address past a module's counters."""
    assert [npu_regs.CORE.address(i) for i in range(4)] == [0x31520, 0x31524, 0x31528, 0x3152C]
    assert [npu_regs.MEM.address(i) for i in range(2)] == [0x11020, 0x11024]
    assert [npu_regs.SHIM.address(i) for i in range(2)] == [0x31020, 0x31024]
    assert [npu_regs.MEMTILE.address(i) for i in range(4)] == [0x91020, 0x91024, 0x91028, 0x9102C]
    for module in npu_regs.MODULES.values():
        for index in (-1, module.max_counters):
            with pytest.raises(ValueError, match="counters"):
                module.address(index)
    assert npu_regs.CORE.ctrl_writes([(33, 34), (26, 26), (1, 1)]) == [
        (0x31500, 33 | 34 << 8 | 26 << 16 | 26 << 24),
        (0x31504, 1 | 1 << 8),
    ]
    assert npu_regs.window_counter_writes() == [
        (0x31500, 33 | 34 << 8 | 26 << 16 | 26 << 24),
        (0x31504, 1 | 1 << 8 | 33 << 16 | 33 << 24),
    ]
    assert npu_regs.window_counter_writes(stall=23, memory_events=[7, 9])[2:] == [(0x11000, 7 | 7 << 8 | 9 << 16 | 9 << 24)]
    with pytest.raises(ValueError, match="counters"):
        npu_regs.MEM.ctrl_writes([(1, 1)] * 3)


def test_profile_config_from_env():
    """The configuration is built from the environment once; a malformed value names its variable."""
    from artlite.profiling import CounterSpec, ProfileConfig

    assert ProfileConfig.from_env({}) is None
    assert ProfileConfig.from_env({"ARTLITE_PROFILE": "off"}) is None
    config = ProfileConfig.from_env({"ARTLITE_PROFILE": "1"})
    assert config.sample_every == 1
    assert [tuple(spec) for spec in config.counter_specs] == [("core", 33, 34), ("core", 34, 33), ("core", 33, 33),
                                                              ("core", 34, 34)]
    config = ProfileConfig.from_env({"ARTLITE_PROFILE": "counters", "ARTLITE_PROFILE_DIR": "d",
                                     "ARTLITE_PROFILE_COUNTERS": "1:2,mt:3:3", "ARTLITE_PROFILE_SAMPLE_EVERY": "0"})
    assert config == ProfileConfig("d", [CounterSpec("core", 1, 2), CounterSpec("mt", 3, 3)], 1)
    for name, value in (("SAMPLE_EVERY", "x"), ("COUNTERS", "1:2:3")):
        with pytest.raises(ValueError, match=f"ARTLITE_PROFILE_{name}|bad counter pair"):
            ProfileConfig.from_env({"ARTLITE_PROFILE": "1", f"ARTLITE_PROFILE_{name}": value})
    with pytest.raises(ValueError, match="ARTLITE_PROFILE=trace"):
        ProfileConfig.from_env({"ARTLITE_PROFILE": "trace"})
    with pytest.raises(ValueError, match="at most"):
        dataclasses.replace(config, counter_specs=[CounterSpec("mem", 1, 1)] * 3)


def test_profile_cache_key():
    """Every field that is not runtime-only is in the cache key: a new field cannot reuse an unprofiled build."""
    from artlite.profiling import CounterSpec, ProfileConfig

    runtime = {"out_dir", "sample_every"}  # (the fields that never change a design: cache_key's docstring)
    base = ProfileConfig.from_env({"ARTLITE_PROFILE": "1"})
    changes = {"counter_specs": [CounterSpec("core", 1, 2)]}
    assert {f.name for f in dataclasses.fields(ProfileConfig)} == runtime | changes.keys(), "add the field to this test"
    for name, value in changes.items():
        assert dataclasses.replace(base, **{name: value}).cache_key() != base.cache_key(), name


def test_injected_counters():
    """The writes that configure the counters come first in the runtime sequence, on every tile of their class."""
    from artlite.profiling import CounterSpec, inject_perf_counters

    first = M.Write32(4, 5, 0, 0)
    design = M.dumps(M.Module([M.Device("main", [(0, 0), (0, 1), (0, 2), (1, 2)],
                                        cores=[M.Core((0, 2), []), M.Core((1, 2), [])],
                                        sequences=[M.Sequence("sequence", [], [first])])]))
    specs = [CounterSpec("core", 33, 34), CounterSpec("mt", 1, 1), CounterSpec("sh", 1, 1)]
    for take, tiles in ((specs, [(0, 0), (0, 1), (0, 2), (1, 2)]), (specs[1:], [(0, 0), (0, 1)])):
        *writes, last = M.loads(inject_perf_counters(design, take)).devices[0].sequences[0].body
        assert last == first and sorted({(w.column, w.row) for w in writes}) == tiles
        assert {w.address for w in writes if w.row == 1} == {a for a, _ in npu_regs.MEMTILE.ctrl_writes([(1, 1)])}


@pytest.mark.npu_subprocess
def test_profiling_counters_multi_column(tmp_path):
    """Counters mode instruments every core of a design on the whole array."""
    out_dir = _run_profiled(tmp_path, {"ARTLITE_PROFILE": "counters"}, ARRAY_SCRIPT)

    files = [f for f in os.listdir(out_dir) if f.endswith("_counters.json")]
    assert len(files) == 1, f"expected 1 counters json, got {files}"
    with open(os.path.join(out_dir, files[0])) as f:
        events = json.load(f)

    counters = [e for e in events if e.get("ph") == "C" and e["cat"] == "npu_counter"]
    tiles = {e["pid"] for e in counters}
    # 8 columns x 2 rows: 16 pids
    assert len(tiles) == 16, f"expected 16 instrumented tiles, got {len(tiles)}"

    busy = [e for e in counters if e["name"] == "INSTR_EVENT_0->INSTR_EVENT_1 cycles"]
    assert busy and all(e["args"]["value"] > 0 for e in busy)
