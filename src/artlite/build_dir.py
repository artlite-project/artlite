"""A build in the cache (``Build``): the directory of one design's compile, ``<kind>_<key>/`` of a toolchain's directory
(``cache``), and the only place that names its files. ``operators.build`` makes it; the programs hold it (``Program``,
``FusedElf``) and read their parts from it.

- ``entry.json``: what it holds and, by its modification time, its last use (``cache.write_entry``);
- the outputs: ``main.pdi`` and ``insts.bin`` of an operator's design, or a fused design's full ELF, and the ELF's runtime
  parameters (``params.txt``);
- the intermediate files (``Temps``): the kernels' source and object, the design, aiecc's project directory;
- ``IN_PROGRESS`` until its build succeeded.

``pack`` moves the intermediates that the runtime never reads into ``ARCHIVE``; ``unpack`` restores them.
"""

import contextlib
import json
import os
import re
import tarfile
from collections.abc import Generator
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import numpy as np

from . import cache, portable

IN_PROGRESS = ".building"  # (in the directory until its build succeeded)
ARCHIVE = "temps.tar.xz"
PRJ = "design.mlir.prj"  # (aiecc's project directory of ``design.mlir``)
NAME = re.compile(r"(rtc|fused)_[0-9a-f]{16}")

KERNEL = r"kernel\.(cc|o|su)"  # (``Build.files``)
DESIGN = r"design\.mlir"
LOWERED = rf"{re.escape(PRJ)}/input_with_addresses\.mlir"
CORES = rf"{re.escape(PRJ)}/(elfs|objects|ldScripts)_.+"  # (the cores' programs, objects and link scripts)


# The intermediates the runtime never reads: the design's text and aiecc's own. Paging reads the main cores' ELFs
# (elfs_main_*) and link scripts (ldScripts_main_*), the census and the frames objects_*, profiling
# input_with_addresses.mlir: those, and any name not listed here, stay plain.
_COLD = re.compile(r"design\.mlir")
_COLD_PRJ = re.compile(r"(peano-compat|peano-opted)_.+\.ll|canonical_[0-9A-F]+(\.ll)?|probe(Elfs|Scripts)_.+"
                       r"|ldScripts_op\d+_.+|cdo_.+|(op\d+_\w+|empty_\d+)\.pdi|bif_.+\.bif")


class BuildKind(StrEnum):
    RTC = "rtc"  # an ArtcOperator: main.pdi + insts.bin
    FUSED = "fused"  # a FusedOperator or Library: a full ELF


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


@dataclass(frozen=True)
class Temps:
    """A build's intermediate files, plain in the directory ``path``."""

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
        return os.path.join(self.path, "design.mlir")

    @property
    def lowered(self) -> str:
        """The design with its buffers' addresses (aiecc's, of a profiled build)."""
        return self.project("input_with_addresses.mlir")

    def project(self, *parts: str) -> str:
        """A path in aiecc's project directory."""
        return os.path.join(self.path, PRJ, *parts)

    def elf(self, core: Core) -> str:
        """A core's linked program."""
        return self.project(f"elfs_{core}", f"elfs_{core}.elf")

    def script(self, core: Core) -> str:
        """The linker script of a core's program."""
        return self.project(f"ldScripts_{core}.ld.script")

    def core_object(self, core: Core) -> str:
        """The object of a core's own code (aiecc's: its control code)."""
        return self.project(f"objects_{core}", f"objects_{core}.o")

    def cores(self) -> list[Core]:
        """The cores with a program, sorted."""
        return self._cores("elfs")

    def core_objects(self) -> dict[Core, list[str]]:
        """The objects aiecc kept of each core."""
        out = {}
        for core in self._cores("objects"):
            top = self.project(f"objects_{core}")
            out[core] = sorted(os.path.join(top, n) for n in os.listdir(top) if n.endswith(".o"))
        return out

    def _cores(self, prefix: str) -> list[Core]:
        top = self.project()
        names = os.listdir(top) if os.path.isdir(top) else ()
        found = (re.fullmatch(rf"{prefix}_(\w+)_core_(\d+)_(\d+)", n) for n in names)
        return sorted(Core(m[1], int(m[2]), int(m[3])) for m in found if m)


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

    def lock(self) -> contextlib.AbstractContextManager[bool]:
        """Its build lock, held meanwhile."""
        locks = os.path.join(os.path.dirname(self.path), "locks")
        os.makedirs(locks, exist_ok=True)
        return portable.file_lock(os.path.join(locks, f"{self.name}.lock"))

    # -- the outputs

    @property
    def outputs(self) -> tuple[str, ...]:
        """The names of the files the build makes."""
        info = self.info()
        return ("main.pdi", "insts.bin") if info.get("kind") == BuildKind.RTC else (f"{info.get('label')}.elf",)

    @property
    def done(self) -> bool:
        """Whether its build succeeded and its outputs are there."""
        return not os.path.exists(os.path.join(self.path, IN_PROGRESS)) and \
            all(os.path.exists(os.path.join(self.path, n)) for n in self.outputs)

    def read(self, name: str) -> bytes:
        """An output's bytes."""
        with open(os.path.join(self.path, name), "rb") as f:
            return f.read()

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

    # -- the intermediates

    @contextlib.contextmanager
    def files(self, *parts: str) -> Generator[Temps]:
        """Its intermediate files, those that match one of ``parts`` at least (regular expressions of their paths:
        ``KERNEL``, ``DESIGN``, ``LOWERED``, ``CORES``; none: all), under its lock (not reentrant: never open one build's twice)."""
        with self.lock():
            yield Temps(self.path)

    @property
    def pages(self) -> str:
        """The directory of its code pages (``operators.paging``: what the design's users link, not its build)."""
        return os.path.join(self.path, "pages")

    def page_elf(self, core: tuple[int, int], name: str) -> str:
        """The linked ELF of code page ``name`` of the cores like ``core`` (the first that loads it: two kinds of cores may
        have pages of one name)."""
        return os.path.join(self.pages, f"page_{core[0]}_{core[1]}_{name}.elf")

    def cold_files(self) -> list[str]:
        """The intermediates that ``pack`` archives (paths relative to the directory)."""
        def names(top: str, pattern: re.Pattern) -> list[str]:
            if not os.path.isdir(top) or os.path.islink(top):
                return []
            with os.scandir(top) as it:
                return sorted(e.name for e in it if pattern.fullmatch(e.name) and not e.is_symlink())
        return names(self.path, _COLD) + [f"{PRJ}/{n}" for n in names(Temps(self.path).project(), _COLD_PRJ)]

    def cold_size(self) -> int:
        return sum(cache.disk_usage(os.path.join(self.path, n)) for n in self.cold_files())

    @property
    def packed(self) -> bool:
        return os.path.exists(os.path.join(self.path, ARCHIVE))

    def pack(self, errors: list[str]) -> int:
        """Pack the ``cold_files`` into ``ARCHIVE`` (lzma preset 0: the never-read files of a prefill ELF's build 65x at
        ~290 MB/s) and delete them; returns the bytes freed. The caller holds the build lock. The archive is written
        under a temporary name and renamed before anything is deleted, so a killed packing leaves the plain files, or
        both: where the archive exists its files are deleted (``operators.build`` removes the archive of a directory it
        builds again, so the plain files are then the same)."""
        archive = os.path.join(self.path, ARCHIVE)
        for name in os.listdir(self.path):
            if re.fullmatch(re.escape(ARCHIVE) + r"\.\d+\.tmp", name):
                os.remove(os.path.join(self.path, name))
        names = self.cold_files()
        if not names:
            return 0
        before = self.cold_size()
        if not os.path.exists(archive):
            tmp = f"{archive}.{os.getpid()}.tmp"
            try:
                with tarfile.open(tmp, "w:xz", preset=0) as t:
                    for n in names:
                        t.add(os.path.join(self.path, n), arcname=n)
                os.replace(tmp, archive)
            finally:  # (a packing that failed, on a full disk: the part it wrote would stay)
                with contextlib.suppress(FileNotFoundError):
                    os.remove(tmp)
            before -= cache.disk_usage(archive)
        for n in names:
            cache.delete(os.path.join(self.path, n), errors)
        return max(before, 0)

    def unpack(self) -> bool:
        """Restore the packed intermediates in place and remove the archive; False when nothing is packed."""
        if not self.packed:
            return False
        archive = os.path.join(self.path, ARCHIVE)
        with self.lock():
            if not self.packed:
                return False
            with tarfile.open(archive, "r:xz") as t:
                t.extractall(self.path, filter="data")
            os.remove(archive)
        return True

    # -- its making (``operators.build``)

    def forget_archive(self) -> None:
        """Remove the archive (of a build that is made again)."""
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(self.path, ARCHIVE))

    @contextlib.contextmanager
    def making(self) -> Generator[None]:
        """``IN_PROGRESS`` in the directory while the body runs; removed only when it succeeds, its files on the disk."""
        marker = os.path.join(self.path, IN_PROGRESS)
        with open(marker, "w"):
            pass
        yield
        portable.flush_files(*(e.path for e in os.scandir(self.path)
                               if e.is_file(follow_symlinks=False) and e.path != marker))
        os.remove(marker)
