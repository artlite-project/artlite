"""A build in the cache (``Build``): the directory of one design's compile, ``<kind>_<key>/`` of a toolchain's directory
(``cache``), and the only place that names its files. ``operators.build`` makes it; the programs hold it (``Program``,
``FusedElf``) and read their parts from it.

- ``entry.json``: what it holds (kind, label, the compile flags), its ``State`` and, by its modification time, its last
  use. Only a build that says ``done`` is used: its state is the first thing its making writes and the last;
- the outputs, compressed (``archive``): ``main.pdi`` and ``insts.bin`` of an operator's design, or a fused design's
  full ELF; the ELF's runtime parameters (``params.txt``), and what the runtime reads out of the intermediate files:
  ``neighbour_locks.json``, ``pages/``;
- ``temps/``: every file of the compile (``Temps``), the outputs too. ``pack`` turns it into ``temps.tar.zst`` once the
  build is done, ``unpack`` brings it back. While both are there, the directory is what a killed ``pack`` or ``unpack``
  left, and the archive counts;
- ``asm/``: what ``ARTLITE_MEASURE_II`` and ``ARTLITE_GENERATE_ASM`` write.
"""

import contextlib
import functools
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import numpy as np

from . import archive, cache, portable

TEMPS = "temps"
ARCHIVE = "temps.tar" + archive.SUFFIX
NAME = re.compile(r"(rtc|fused)_[0-9a-f]{16}")

# (what ``Build.files`` is asked for: regular expressions of paths in ``temps/``)
KERNEL = r"kernel\.(cc|o|su)"
DESIGN = r"design\.json"
LOG = r"build\.log"
CORES = r"cores(\.(json|cc|o)|/.+)"  # (which core runs which program, their control code, the programs, linker scripts)
CORE_TABLE = r"cores\.json"


class BuildKind(StrEnum):
    RTC = "rtc"  # an ArtcOperator: main.pdi + insts.bin
    FUSED = "fused"  # a FusedOperator or Library: a full ELF


class State(StrEnum):
    BUILDING = "building"  # (its making runs, or was killed)
    DONE = "done"
    FAILED = "failed"


class Core(NamedTuple):
    """A core of a compiled design: its device (``main``: an operator's design; ``op<entry>_<class>``: a fused design's
    runlist entry) and its tile."""

    device: str
    col: int
    row: int

    def __str__(self) -> str:
        return f"{self.device}_core_{self.col}_{self.row}"

    @property
    def entry(self) -> int:
        """The runlist entry of its device (-1: an operator's design)."""
        m = re.match(r"op(\d+)_", self.device)
        return int(m[1]) if m else -1


class CoreEntry(NamedTuple):
    """What a core runs: its program (a file of ``cores/``), its control code's function in it, the locks that code
    acquires (by the core's ids: 0-15 the south neighbour's, 16-31 the west's, 32-47 the north's, 48-63 its own), and the
    design's buffer behind each buffer symbol of the program."""

    program: str
    function: str
    locks: list[int]
    buffers: dict[str, str]


@dataclass(frozen=True)
class Temps:
    """The files of a build's compile, in the directory ``path``."""

    path: str

    @property
    def source(self) -> str:
        """The kernels' translation unit."""
        return os.path.join(self.path, "kernel.cc")

    @property
    def object(self) -> str:
        """The kernels' object."""
        return os.path.join(self.path, "kernel.o")

    @property
    def frames(self) -> str:
        """The kernels' stack frames (``-fstack-usage``)."""
        return os.path.join(self.path, "kernel.su")

    @property
    def design(self) -> str:
        """The design (``array.model``)."""
        return os.path.join(self.path, "design.json")

    @property
    def log(self) -> str:
        """The compile's commands, their output and what stopped it."""
        return os.path.join(self.path, "build.log")

    @functools.cached_property
    def table(self) -> dict[Core, CoreEntry]:
        """The cores with a program, sorted, and what each runs (``cores.json``: ``array.build``; none without one)."""
        try:
            with open(os.path.join(self.path, "cores.json"), encoding="utf-8") as f:
                devices = json.load(f)
        except FileNotFoundError:
            return {}
        return dict(sorted((Core(device, *map(int, tile.split("_"))), CoreEntry(**entry))
                           for device, tiles in devices.items() for tile, entry in tiles.items()))

    def cores(self) -> list[Core]:
        """The cores with a program, sorted."""
        return list(self.table)

    def elf(self, core: Core) -> str:
        """A core's linked program (cores with equal programs share it)."""
        return self._program(core, ".elf")

    def script(self, core: Core) -> str:
        """The linker script of a core's program."""
        return self._program(core, ".ld")

    def _program(self, core: Core, suffix: str) -> str:
        return os.path.join(self.path, "cores", self.table[core].program + suffix)

    @property
    def core_object(self) -> str:
        """The object of the cores' control code, a function per distinct core."""
        return os.path.join(self.path, "cores.o")


@dataclass(frozen=True)
class Build:
    """The build in the directory ``path``."""

    path: str

    @property
    def name(self) -> str:
        """``<kind>_<key>``."""
        return os.path.basename(self.path)

    @staticmethod
    def at(where: str) -> "Build | None":
        """The build ``where`` says: its name (one of this toolchain's directory), or a path in its directory (None: no
        build)."""
        path = cache.toolchain_dir(where) if NAME.fullmatch(where) else os.path.abspath(where)
        while path != os.path.dirname(path):
            top = os.path.basename(os.path.dirname(path))
            if NAME.fullmatch(os.path.basename(path)) and re.fullmatch(cache.TC_PREFIX + "[0-9a-f]{12}", top) \
                    and os.path.isdir(path) and not os.path.islink(path):
                return Build(path)
            path = os.path.dirname(path)
        return None

    def touch(self) -> None:
        """Record a use of it."""
        cache.touch_entry(self.path)

    def info(self) -> dict:
        """Its ``entry.json`` ({}: none)."""
        try:
            with open(os.path.join(self.path, cache.ENTRY_JSON)) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def lock(self, *, wait: bool = True) -> contextlib.AbstractContextManager[bool]:
        """Its build lock, held meanwhile (``wait=False``: whether it was free). Not reentrant."""
        locks = os.path.join(os.path.dirname(self.path), "locks")
        os.makedirs(locks, exist_ok=True)
        return portable.file_lock(os.path.join(locks, f"{self.name}.lock"), wait=wait)

    @contextlib.contextmanager
    def scratch(self) -> Generator[str]:
        """A temporary directory beside the builds."""
        top = os.path.join(os.path.dirname(self.path), "tmp")
        os.makedirs(top, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{self.name}.", dir=top, ignore_cleanup_errors=True) as path:
            yield path

    # -- the outputs

    @property
    def outputs(self) -> tuple[str, ...]:
        """The names of the files the build makes."""
        return _outputs(self.info())

    @property
    def done(self) -> bool:
        """Whether its build succeeded and its outputs are there."""
        info = self.info()
        return info.get("state") == State.DONE and all(os.path.exists(self._stored(n)) for n in _outputs(info))

    def _stored(self, name: str) -> str:
        return os.path.join(self.path, name + archive.SUFFIX)

    def read(self, name: str) -> bytes:
        """An output's bytes."""
        with open(self._stored(name), "rb") as f:
            return archive.decompress(f.read())

    def store(self, name: str, data: bytes) -> None:
        """Keep ``data`` as the file ``name`` of the build, compressed, whole or not at all."""
        self._write(self._stored(name), archive.compress(data))

    def _write(self, path: str, data: bytes) -> None:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        portable.flush_files(tmp)
        os.replace(tmp, path)

    def pdi(self) -> bytes:
        """The configuration of an operator's design."""
        return self.read("main.pdi")

    def insts(self) -> np.ndarray:
        """The control program (32-bit words) of an operator's design."""
        return np.frombuffer(self.read("insts.bin"), np.uint32)

    def elf(self) -> bytes:
        """A fused design's full ELF."""
        return self.read(self.outputs[0])

    @property
    def params(self) -> str:
        """The path of the runtime parameters' table (missing: the ELF has none)."""
        return os.path.join(self.path, "params.txt")

    @property
    def neighbour_locks(self) -> str:
        """The path of a library's acquires of neighbours' locks (``operators.neighbour_locks``)."""
        return os.path.join(self.path, "neighbour_locks.json")

    @property
    def pages(self) -> str:
        """The directory of its code pages (``operators.paging``: what the design's users link, not its build)."""
        return os.path.join(self.path, "pages")

    @staticmethod
    def page_elf(core: tuple[int, int], name: str) -> str:
        """The linked ELF of code page ``name`` of the cores like ``core`` (the first that loads it: two kinds of cores may
        have pages of one name), as ``read`` and ``store`` name it."""
        return f"pages/page_{core[0]}_{core[1]}_{name}.elf"

    # -- the files of its compile

    @property
    def temps(self) -> str:
        return os.path.join(self.path, TEMPS)

    @property
    def packed_temps(self) -> str:
        return os.path.join(self.path, ARCHIVE)

    @property
    def packed(self) -> bool:
        return os.path.exists(self.packed_temps)

    @property
    def asm(self) -> str:
        """The directory of the kernels' assembly and schedule report (``operators.build.inspect_kernels``)."""
        return os.path.join(self.path, "asm")

    @contextlib.contextmanager
    def files(self, *parts: str) -> Generator[Temps]:
        """The files of its compile, those that match one of ``parts`` at least (``KERNEL``, ``DESIGN``, ``CORES``;
        none: all), to read while its lock is held (not reentrant: never open one build's twice): ``temps/``,
        or a copy out of the archive."""
        with self.lock():
            if not self.packed:
                yield Temps(self.temps)
                return
            wanted = re.compile("|".join(parts) or ".*", re.DOTALL)
            with self.scratch() as path:
                archive.read_tree(self.packed_temps, path, wanted=lambda name: wanted.fullmatch(name) is not None,
                                  top_only=bool(parts) and set(parts) <= {KERNEL, DESIGN, LOG, CORE_TABLE})
                yield Temps(path)

    def pack(self, *, wait: bool = True) -> bool:
        """Pack ``temps/`` (without the outputs: they are kept beside it) and delete it; False: nothing to pack, or, with
        ``wait=False``, another holds the lock. The archive has its name only once it is whole."""
        with self.lock(wait=wait) as held:
            if not held or not os.path.isdir(self.temps):
                return False
            if not self.packed:
                tmp = self.packed_temps + ".tmp"
                archive.write_tree(tmp, self.temps, skip=[n for n in self.outputs if os.path.exists(self._stored(n))])
                portable.flush_files(tmp)
                os.replace(tmp, self.packed_temps)
            shutil.rmtree(self.temps)
        return True

    def unpack(self) -> bool:
        """Bring ``temps/`` back, complete, in place of the archive; False when nothing is packed."""
        if not self.packed:
            return False
        with self.lock():
            if not self.packed:
                return False
            tmp = self.temps + ".tmp"
            for left in (tmp, self.temps):
                shutil.rmtree(left, ignore_errors=True)
            archive.read_tree(self.packed_temps, tmp)
            for name in self.outputs:
                if os.path.exists(self._stored(name)):
                    with open(os.path.join(tmp, name), "wb") as f:
                        f.write(self.read(name))
            os.rename(tmp, self.temps)
            os.remove(self.packed_temps)
        return True

    # -- its making (``operators.build``)

    @contextlib.contextmanager
    def making(self, *, kind: BuildKind, label: str, clang_flags: Sequence[str]) -> Generator[Temps]:
        """Make the build anew, its lock held: the body compiles in the empty ``temps/`` it gets; when it succeeds, the
        outputs it left there are kept and the build is ``done``, when it raises, ``failed`` (``building``: killed)."""
        info = {"kind": kind, "label": label, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "clang_flags": list(clang_flags)}

        def state(s: State) -> None:
            cache.write_json(os.path.join(self.path, cache.ENTRY_JSON), {**info, "state": s})

        os.makedirs(self.path, exist_ok=True)
        state(State.BUILDING)
        for e in list(os.scandir(self.path)):
            if e.name != cache.ENTRY_JSON:
                shutil.rmtree(e.path) if e.is_dir(follow_symlinks=False) else os.remove(e.path)
        os.mkdir(self.temps)
        try:
            yield Temps(self.temps)
            for name in _outputs(info):
                with open(os.path.join(self.temps, name), "rb") as f:
                    self.store(name, f.read())
            with contextlib.suppress(FileNotFoundError), open(os.path.join(self.temps, "params.txt"), "rb") as f:
                self._write(self.params, f.read())
        except Exception:
            state(State.FAILED)
            raise
        state(State.DONE)


def _outputs(info: dict) -> tuple[str, ...]:
    return ("main.pdi", "insts.bin") if info.get("kind") == BuildKind.RTC else (f"{info.get('label')}.elf",)
