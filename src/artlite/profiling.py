"""NPU-side profiling for Artlite operators: hardware performance counters (``ARTLITE_PROFILE=1`` or ``counters``).

Each AIE2P core tile has counters (AM029 CORE_MODULE). The build puts the writes that configure them in front of the
operator's runtime sequence (``inject_perf_counters``), and after every dispatch the counter values are read back over the
context-scoped ``AMDXDNA_AIE_TILE_READ`` ioctl (no root required; xdna-driver's module only) and appended as Chromium
JSON counter events. Typical use: count cycles between ``event0()`` / ``event1()`` markers in the kernel. A "host" process
adds per dispatch its wall time, the driver's device busy time (fdinfo) and the H clock.

Env vars:
    ARTLITE_PROFILE_COUNTERS     comma-separated "start:stop" event pairs (names or numbers: ``npu_events``),
                                 max 4 (default "33:34,34:33,33:33,34:34"
                                 = event0->event1 busy cycles, event1->event0
                                 idle cycles, event0 count, event1 count).
                                 Each configured pair costs one firmware
                                 round trip (~20 us) per tile per sample;
                                 fewer pairs = lower overhead.
    ARTLITE_PROFILE_SAMPLE_EVERY sample counters every Nth dispatch
                                 (default 1). With N>1, deltas cover the
                                 previous N dispatches (per-dispatch cost of
                                 the readback is divided by N).
    ARTLITE_PROFILE_DIR          output directory (default ./artlite_profile)
"""

from __future__ import annotations

import atexit
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from . import settings
from .npu_events import EVENTS, event_code
from .npu_regs import MEMTILE_ROW, MODULES, SHIM_ROW

if TYPE_CHECKING:
    from . import _native
    from .array import model as M

_DEFAULT_COUNTER_PAIRS = [(33, 34), (34, 33), (33, 33), (34, 34)]


def _event_name(module: str, code: int) -> str:
    return EVENTS[MODULES[module].events].get(code, f"event{code}")


class CounterSpec(NamedTuple):
    """One performance counter: the tile module it is in and the events that start and stop it."""

    module: str  # "core" | "mem" | "mt" | "sh" (``npu_regs.MODULES``)
    start: int
    stop: int


def validate_counter_specs(specs: Sequence[CounterSpec]) -> None:
    """At most each module's counters (a read past them wedges the hardware context), at least one."""
    if not specs:
        raise ValueError(f"{settings.PROFILE_COUNTERS.name}: empty spec")
    counts: dict[str, int] = {}
    for spec in specs:
        if spec.module not in MODULES:
            raise ValueError(f"{settings.PROFILE_COUNTERS.name}: unknown counter module {spec.module!r}")
        counts[spec.module] = counts.get(spec.module, 0) + 1
    for name, count in counts.items():
        if count > MODULES[name].max_counters:
            raise ValueError(
                f"{settings.PROFILE_COUNTERS.name}: at most {MODULES[name].max_counters} {name}-module pairs "
                f"(got {count})"
            )


@dataclass(frozen=True)
class ProfileConfig:
    """The profiling configuration of a process: built once from the environment (``from_env``)."""

    out_dir: str
    counter_specs: list[CounterSpec]
    sample_every: int

    def __post_init__(self) -> None:
        validate_counter_specs(self.counter_specs)

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> ProfileConfig | None:
        """The configuration the environment selects (module docstring), None when profiling is off. A malformed
        value raises a ValueError naming its variable."""
        raw = settings.PROFILE.get(environ)
        if raw in ("0", "off", "", "false", "no"):
            return None
        if raw not in ("1", "counters", "on", "true", "yes"):
            raise ValueError(f"{settings.PROFILE.name}={raw}: 1 or counters (event timelines: artlite.timeline)")
        counter_specs = [CounterSpec("core", s, e) for s, e in _DEFAULT_COUNTER_PAIRS]
        if spec := settings.PROFILE_COUNTERS.get(environ):
            counter_specs = parse_counter_specs(spec)
        return cls(out_dir=settings.PROFILE_DIR.get(environ), counter_specs=counter_specs,
                   sample_every=max(1, settings.PROFILE_SAMPLE_EVERY.get(environ)))

    def cache_key(self) -> tuple:
        """What the configuration changes in a design (part of the build's cache key): the counters the build puts into
        it. The other fields (``out_dir``, ``sample_every``) never change a design or its build."""
        return "counters", [tuple(spec) for spec in self.counter_specs]

    def counter_readout(self, modules: tuple[str, ...]) -> list[tuple[int, str]]:
        """(register address, label) for each configured counter in `modules`."""
        out: list[tuple[int, str]] = []
        for module in modules:
            specs = [p for p in self.counter_specs if p.module == module]
            for i, (_, s, e) in enumerate(specs):
                lbl = (
                    f"{_event_name(module, s)}->{_event_name(module, e)}"
                    + (" cycles" if s != e else " count")
                )
                out.append((MODULES[module].address(i), lbl))
        return out


def _resolve_event(module: str, tok: str) -> int:
    """An event's code from a number or its name (``npu_events``)."""
    tok = tok.strip()
    return int(tok, 0) if tok[:1].isdigit() else event_code(MODULES[module].events, tok)


_MOD_PREFIXES = {
    "m": "mem",
    "mem": "mem",
    "memmod": "mem",
    "mt": "mt",
    "memtile": "mt",
    "sh": "sh",
    "shim": "sh",
    "pl": "sh",
}


def parse_counter_specs(text: str) -> list[CounterSpec]:
    """Parse "33:34,m:77:77,mt:21:29,sh:14:22" into counter specs; module prefixes select the tile module: none =
    core module, m: = core-tile memory module, mt: = memory tile (row 1), sh: = shim/PL tile (row 0). Event names
    are accepted."""
    specs: list[CounterSpec] = []
    for item in text.split(","):
        parts = [p.strip() for p in item.strip().split(":")]
        module = "core"
        if parts[0] in _MOD_PREFIXES:
            module = _MOD_PREFIXES[parts[0]]
            parts = parts[1:]
        if len(parts) != 2:
            raise ValueError(f"bad counter pair '{item}': expected start:stop")
        specs.append(CounterSpec(module, _resolve_event(module, parts[0]), _resolve_event(module, parts[1])))
    validate_counter_specs(specs)
    return specs


class _Session:
    """The process's profiling state: its configuration (from the environment at the first ``get_config``) and the
    profilers to finish at exit."""

    def __init__(self) -> None:
        self.config: ProfileConfig | None = None
        self.parsed = False
        self.profilers: list[_native.Profiler] = []


_SESSION = _Session()


def get_config() -> ProfileConfig | None:
    """Return the profiling config, or None when profiling is disabled."""
    if _SESSION.parsed:
        return _SESSION.config
    _SESSION.parsed = True
    config = ProfileConfig.from_env(os.environ)
    if config is not None:
        os.makedirs(config.out_dir, exist_ok=True)
        atexit.register(_finalize)
    _SESSION.config = config
    return config


def instrumented_tiles(module: M.Module, counter_specs: Sequence[CounterSpec]) -> dict[str, list[M.Tile]]:
    """The tiles of an operator's design that its counters are on, by class: "core" (core tiles: the core's and the
    memory module's counters), "mt" (row-1 memory tiles), "sh" (row-0 shim tiles); only classes with a counter."""
    device, = module.devices
    tiles = {"core": {c.tile for c in device.cores}, "mt": {t for t in device.tiles if t[1] == MEMTILE_ROW},
             "sh": {t for t in device.tiles if t[1] == SHIM_ROW}}
    classes = {MODULES[spec.module].tiles for spec in counter_specs}
    return {name: sorted(found) for name, found in tiles.items() if name in classes}


def inject_perf_counters(design_text: str, counter_specs: Sequence[CounterSpec]) -> str:
    """An operator's design with the writes that configure the counters in front of its runtime sequence."""
    from .array import model as M  # (``import artlite`` loads this module, and not the builder)

    validate_counter_specs(counter_specs)
    module = M.loads(design_text)
    tiles = instrumented_tiles(module, counter_specs)
    if not any(tiles.values()):
        raise RuntimeError("profiling: design has no tiles to instrument")
    writes = [M.Write32(address, value, column, row)
              for name, of in MODULES.items()
              for address, value in of.ctrl_writes([(s.start, s.stop) for s in counter_specs if s.module == name])
              for column, row in tiles.get(of.tiles, ())]
    sequence, = module.devices[0].sequences
    sequence.body[:0] = writes
    return M.dumps(module)


def register_profiler(profiler: _native.Profiler) -> None:
    _SESSION.profilers.append(profiler)


def _finalize() -> None:
    for p in _SESSION.profilers:
        p.close()
