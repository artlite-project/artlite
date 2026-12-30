"""Builds: a rendered design (``BuildSpec``) into its cache directory.

``build`` compiles the kernels (Peano: ``kernel.cc`` -> ``kernel.o``) and the design (``artlite.array``: ``design.json``
-> ``main.pdi`` + ``insts.bin``, or a fused design's full ELF) in ``<kind>_<key>/temps/`` of the toolchain's cache
directory (``artlite.cache``; its files: ``artlite.build_dir``), ``BuildSpec.cache_key`` the only key. The key holds only
contents: the source, the design, the compile flags without paths, the headers' (``compile_key``) and the array builder's
(``builder_key``), so a reinstalled toolchain, another checkout with the same sources or a moved cache finds the same
builds (the toolchain itself is the directory's). Builds of one key serialize on a lock file (the later ones find the cache); distinct keys run in parallel.

A build is used only once it is done, and starts from an empty directory: what a failed or a killed one left is never
taken for cached (``Build.making``). The precompiled header, which many builds share, is written under a temporary name
and renamed whole.

The files of the compile stay plain only where somebody reads them (``keeps_temps``); otherwise
``parallel_compile`` packs them once the build is done.
"""

import functools
import os
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from .. import cache, portable, profiling, settings
from ..admission import admit
from ..array import build as array_build
from ..build_dir import Build, BuildKind, Temps
from . import checks, neighbour_locks, toolchain
from .toolchain import AIE_TARGET, INCLUDE_DIR, OPERATORS_H


def profile_key(cfg: profiling.ProfileConfig | None) -> tuple | None:
    """What a profiling configuration changes in a design (``BuildSpec.profile_key``: part of the cache key)."""
    return None if cfg is None else cfg.cache_key()


@dataclass(frozen=True)
class BuildSpec:
    """A rendered design: everything a build needs, as plain data (picklable, hashable), so that
    rendering (Python: one thread) and building (``build``: any thread or process) can happen apart (``artlite.parallel_compile``).

    kind: the artifacts the build makes (``BuildKind``);
    label: the operator class or the fused ELF's name (checks, messages; a fused ELF's file name);
    source: the kernel translation unit (``kernel_source.translation_unit``), None without kernels;
    design: the design's text (``array.model``), its kernel names resolved (``KernelSource.rename``)."""

    kind: BuildKind
    label: str
    source: str | None
    design: str
    clang_flags: tuple[str, ...] = ()
    profile_key: tuple | None = None  # rtc: the profiling configuration the design was rendered with
    # (not in the key: they change nothing the tools make)
    indirect_calls: tuple[tuple[str, str], ...] = ()  # ``ArtcOperator.INDIRECT_CALLS`` (a check's)
    neighbour_locks: bool = False  # fused: keep the locks the cores take in a neighbour tile (``neighbour_locks``)

    @property
    def clang_cmd(self) -> list[str]:
        return [*toolchain.clang_cmd_common(), f"--target={AIE_TARGET}", *self.clang_flags]

    @property
    def portable_flags(self) -> list[str]:
        """The compile's flags without the paths of the toolchain and the kernels' headers (``_covered``)."""
        return [a for a in self.clang_cmd[1:] if not (a.startswith("-I") and _covered(a))]

    def cache_key(self) -> str:
        """The build's key: everything its artifacts depend on besides the toolchain (its cache directory's)."""
        return toolchain.cache_key(self.kind.value, self.source, self.design, compile_key(self.clang_cmd),
                                   self.profile_key, builder_key())


@functools.cache
def builder_key() -> str:
    """A key of the array builder (``artlite.array``: its modules' names and contents)."""
    return _files_key(os.path.join(toolchain.PACKAGE_DIR, "array"), "*.py")


@functools.cache
def headers_key() -> str:
    """A key of the kernels' headers (everything below ``include/``: names and contents)."""
    return _files_key(INCLUDE_DIR, "**/*")


def _files_key(top: str, pattern: str) -> str:
    parts = []
    for path in sorted(p for p in Path(top).glob(pattern) if p.is_file()):
        parts += [path.relative_to(top).as_posix(), path.read_bytes()]
    return toolchain.cache_key(*parts)


def _covered(arg: str) -> bool:
    """Whether a compile command's ``arg`` is a path whose contents the cache covers otherwise: the toolchain's clang++
    (its cache directory's), the kernels' headers (``headers_key``)."""
    if arg.startswith("-I"):
        return os.path.realpath(arg[2:]) == os.path.realpath(toolchain.INCLUDE_DIR)
    return os.path.realpath(arg).startswith(os.path.join(os.path.realpath(toolchain.peano_dir()), ""))


def compile_key(clang_cmd: Sequence[str]) -> str:
    """What a kernel compile command gives besides its source, without the paths the cache covers otherwise
    (``_covered``): its flags and the headers' contents. Another compiler or include directory (a prototype llvm-aie, an
    experiment's headers) stays in the key by its path, so its builds never mix with the toolchain's."""
    return toolchain.cache_key(*(a for i, a in enumerate(clang_cmd) if not ((i == 0 or a.startswith("-I"))
                                                                            and _covered(a))), headers_key())


def buildable(spec: BuildSpec) -> bool:
    """Whether this process builds ``spec`` as rendered: the build takes the profiled counters from its process, so a spec
    of another configuration (a planning subprocess's) only where they agree."""
    return spec.kind is not BuildKind.RTC or spec.profile_key == profile_key(profiling.get_config())


# a precompiled header without its input files' modification times: with them, clang refuses it once a reinstall or a
# checkout has touched one of the files, or (told to compare the contents) finds the file's ``#pragma once`` no more and
# reads it a second time
PCH_FLAGS = ("-Xclang", "-fno-pch-timestamp")


def compile_pch(*, clang_cmd: list[str], log: TextIO | None = None) -> str:
    """The precompiled header of ``operators.h`` for ``clang_cmd``, built once per command and contents: the kernels'
    headers' in its key, the toolchain's the cache directory's. Its input files' times do not count (``PCH_FLAGS``)."""
    pch_dir = cache.toolchain_dir("pch")
    os.makedirs(pch_dir, exist_ok=True)

    # -mllvm codegen args are rejected by the c++-header action; they don't
    # affect the PCH contents, so drop them (only) from the PCH compile.
    # Note: multiple -aie-* options may follow a single -mllvm, so strip
    # every -aie-* token, not just the one directly after -mllvm.
    pch_cmd: list[str] = []
    for arg in clang_cmd:
        if arg == "-mllvm" or arg.startswith("-aie-"):
            continue
        pch_cmd.append(arg)

    pch_hash = toolchain.cache_key(*clang_cmd, *PCH_FLAGS, headers_key())
    pch_path = os.path.join(pch_dir, f"{pch_hash}.pch")
    # Lock around the exists-check AND the write: a fast-path read of a
    # partially-written .pch from a parallel process crashes clang.
    with cache.lock(f"pch_{pch_hash}"):
        if os.path.exists(pch_path):
            cache.touch(pch_path)
        else:
            tmp = os.path.join(pch_dir, f"{pch_hash}.tmp.pch")
            try:
                toolchain.run([*pch_cmd, *PCH_FLAGS, "-x", "c++-header", OPERATORS_H, "-o", tmp], log=log)
                portable.flush_files(tmp)
                os.replace(tmp, pch_path)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)

    return pch_path


def keeps_temps() -> bool:
    """Whether the files of the compiles stay plain: asked for, or read by the commands printed."""
    return settings.SAVE_TEMPS.get() or settings.LOG_COMMANDS.get()


def inspect_kernels(spec: BuildSpec, built: Build) -> None:
    """What ``ARTLITE_MEASURE_II`` (the schedule report, on the assembly) and ``ARTLITE_GENERATE_ASM`` (the assembly) ask
    of ``spec``'s kernels, built now or cached: in the build's ``asm/``, its path printed."""
    if not spec.source or not (settings.MEASURE_II.get() or settings.GENERATE_ASM.get()):
        return
    os.makedirs(built.asm, exist_ok=True)
    source = os.path.join(built.asm, "kernel.cc")
    assembly = f"{source}.s"
    with open(source, "w") as f:
        f.write(spec.source)
    if settings.MEASURE_II.get():
        from artlite import measure_ii

        measure_ii.measure(source, clang_cmd=spec.clang_cmd, verbose=True)
    else:
        toolchain.run([*spec.clang_cmd, "-S", source, "-o", assembly])
    os.utime(built.asm)  # (its age: ``cache_gc``)
    if os.path.exists(assembly):  # (no: a kernel that does not compile, or that this process has reported before)
        print(f"{spec.label}: the kernels' assembly: {assembly}", file=sys.stderr)


def compile_kernel(spec: BuildSpec, temps: Temps, *, log: TextIO | None = None) -> None:
    """Compile ``spec``'s kernels to ``temps.object``, with their stack frames (``temps.frames``: the stack check,
    ``checks``)."""
    with open(temps.source, "w") as f:
        f.write(spec.source or "")
    pch_path = compile_pch(clang_cmd=spec.clang_cmd, log=log)
    toolchain.run([*spec.clang_cmd, "-fstack-usage", "-include-pch", pch_path, "-c", temps.source, "-o", temps.object],
                  log=log)


def _write_design(spec: BuildSpec, temps: Temps) -> str:
    """The build's design (an rtc one's with the profiled counters' writes), also written into ``temps.design``."""
    cfg = profiling.get_config() if spec.kind is BuildKind.RTC else None
    text = profiling.inject_perf_counters(spec.design, cfg.counter_specs) if cfg is not None else spec.design
    with open(temps.design, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


def build(spec: BuildSpec, *, link_jobs: int | None = None, measure: bool = True) -> Build:
    """Build ``spec`` in the cache (skipped when cached).
    link_jobs: the core programs linked at once (default: the CPU count; fewer where the free memory holds fewer,
    ``admission.admit``);
    measure: ``inspect_kernels``."""
    if not buildable(spec):
        raise RuntimeError(f"{spec.label}: rendered with profiling {spec.profile_key}, this process has "
                           f"{profile_key(profiling.get_config())}")
    built = Build(cache.toolchain_dir(f"{spec.kind.value}_{spec.cache_key()}"))
    with built.lock():  # (concurrent builds of one design; its directory is made under it: a cleaning takes it too)
        if settings.IGNORE_CACHE.get() or not built.done:
            _make(spec, built, link_jobs=link_jobs, measure=measure)
        else:
            built.touch()
            if measure:
                inspect_kernels(spec, built)
    return built


def _make(spec: BuildSpec, built: Build, *, link_jobs: int | None, measure: bool) -> None:
    """Build ``spec`` into ``built`` (its lock held)."""
    def kernels() -> None:
        if spec.source:
            if measure:
                inspect_kernels(spec, built)
            compile_kernel(spec, temps, log=log)
        checks.check_kernels(source=spec.source, design_text=spec.design, label=spec.label, temps=temps)

    with built.making(kind=spec.kind, label=spec.label, clang_flags=spec.portable_flags) as temps, \
            open(temps.log, "w") as log:
        log.write(f"{spec.label} ({built.name})\n{_versions()}\n\n")
        try:
            design = _write_design(spec, temps)
            with admit(os.path.getsize(temps.design), link_jobs) as jobs:  # (once the free memory holds it)
                report = array_build.build(design, path=temps.path, clang=toolchain.clangpp(), kernels=kernels,
                                           run=functools.partial(toolchain.run, log=log),
                                           fused=spec.label if spec.kind is BuildKind.FUSED else None, threads=jobs)
            log.write(f"the array: {report}\n")
            checks.check_stack(design_text=design, label=spec.label, temps=temps, indirect=spec.indirect_calls)
            if spec.neighbour_locks:
                neighbour_locks.keep(built, temps)
        except Exception as e:
            log.write(f"{type(e).__name__}: {e}\n")
            e.add_note(f"the build's files: {built.temps} (kept for a week; packed after an hour: artlite-cache unpack "
                       f"{built.name} restores them)\nto report it: artlite-cache bundle {built.name}, then attach the .tgz it writes")
            raise


def _versions() -> str:
    """The versions a build depends on, in a line each."""
    _, wheels = cache.toolchain()
    named = {"artlite": cache.version("artlite"), **wheels, "python": platform.python_version(), "system": platform.platform()}
    return "\n".join(f"{name} {version}" for name, version in named.items())
