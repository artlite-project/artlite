"""Builds: a rendered design (``BuildSpec``) into its cache directory.

``build`` compiles the kernels (Peano: ``kernel.cc`` -> ``kernel.o``) and the design (``aiecc``: ``design.mlir`` ->
``main.pdi`` + ``insts.bin``, or a fused design's full ELF) in ``<kind>_<key>/temps/`` of the toolchain's cache directory
(``artlite.cache``; its files: ``artlite.build_dir``), ``BuildSpec.cache_key`` the only key. The key holds only contents:
the source, the design, the compile flags without paths and the headers' contents (``compile_key``), so a reinstalled
toolchain, another checkout with the same headers or a moved cache finds the same builds (the toolchain itself is the
directory's). Builds of one key serialize on a lock file (the later ones find the cache); distinct keys run in parallel.

A build is used only once it is done, and starts from an empty directory: what a failed or a killed one left is never
taken for cached (``Build.making``). The precompiled header, which many builds share, is written under a temporary name
and renamed whole.

The files of the compile stay plain only where somebody reads them (``keeps_temps``); otherwise
``parallel_compile`` packs them once the build is done.
"""

import contextlib
import functools
import glob
import os
import platform
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TextIO

from .. import cache, portable, profiling, settings
from ..admission import admit
from ..build_dir import Build, BuildKind, Temps
from . import checks, neighbour_locks, toolchain
from .toolchain import AIE_TARGET, CORE_LLC_FLAGS, INCLUDE_DIR, OPERATORS_H


def profile_key(cfg: profiling.ProfileConfig | None) -> tuple | None:
    """What a profiling configuration changes in a design (``BuildSpec.profile_key``: part of the cache key)."""
    return None if cfg is None else cfg.cache_key()


@dataclass(frozen=True)
class BuildSpec:
    """A rendered design: everything a build needs, as plain data (picklable, hashable), so that
    rendering (Python, aie.iron: one thread) and building (``build``: subprocesses, any thread or
    process) can happen apart (``artlite.parallel_compile``).

    kind: the artifacts the build makes (``BuildKind``);
    label: the operator class or the fused ELF's name (checks, messages; a fused ELF's file name);
    source: the kernel translation unit (``kernel_source.translation_unit``), None without kernels;
    mlir: the design, its kernel names resolved (``KernelSource.rename``)."""

    kind: BuildKind
    label: str
    source: str | None
    mlir: str
    clang_flags: tuple[str, ...] = ()
    profile_key: tuple | None = None  # rtc: the profiling configuration the design was rendered with
    expand_load_pdis: bool = False  # fused
    aiecc_flags: tuple[str, ...] = ()  # ``ArtcOperator.AIECC_FLAGS``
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

    @property
    def aiecc_args(self) -> list[str]:
        """aiecc's flags without paths and thread count."""
        # --unified: every core of a device lowered once (default: a clone of the design per core); the same outputs,
        # aiecc -55% (the Llama prefill library 52 -> 21 s, the SD 1.5 UNet program 22 -> 8 s)
        cmd = ["--unified", *(f"-Xllc={flag}" for flag in CORE_LLC_FLAGS), *self.aiecc_flags]
        if self.kind is BuildKind.FUSED:
            return [*cmd, *(["--expand-load-pdis"] if self.expand_load_pdis else []), "--get-full-elf",
                    "--get-scratchpad-parameters", f"--full-elf-name={self.label}.elf"]
        cmd += ["--get-pdi", "--get-npu-insts", "--pdi-name=main.pdi", "--npu-insts-name=insts.bin"]
        # (input_with_addresses.mlir, which a trace's conversion reads: ``build_dir.LOWERED``)
        return [*cmd, "--dump-intermediates"] if self.profile_key is not None else cmd

    def cache_key(self) -> str:
        """The build's key: everything its artifacts depend on besides the toolchain (its cache directory's)."""
        return toolchain.cache_key(self.kind.value, self.source, self.mlir, compile_key(self.clang_cmd),
                                   self.profile_key, self.expand_load_pdis, CORE_LLC_FLAGS, self.aiecc_flags)


@functools.cache
def headers_key() -> str:
    """A key of the kernels' headers (``include/*.h``: names and contents)."""
    parts = []
    for path in sorted(glob.glob(os.path.join(INCLUDE_DIR, "*.h"))):
        with open(path, "rb") as f:
            parts += [os.path.basename(path), f.read()]
    return toolchain.cache_key(*parts)


def _covered(arg: str) -> bool:
    """Whether a compile command's ``arg`` is a path whose contents the cache covers otherwise: the toolchain's clang++
    and mlir-aie include directories (its cache directory's), the kernels' headers (``headers_key``)."""
    def inside(path: str, top: str) -> bool:
        return os.path.realpath(path).startswith(os.path.join(os.path.realpath(top), ""))
    if arg.startswith("-I"):
        return os.path.realpath(arg[2:]) == os.path.realpath(toolchain.INCLUDE_DIR) or \
            inside(arg[2:], toolchain.mlir_aie_dir())
    return inside(arg, toolchain.peano_dir())


def compile_key(clang_cmd: Sequence[str]) -> str:
    """What a kernel compile command gives besides its source, without the paths the cache covers otherwise
    (``_covered``): its flags and the headers' contents. Another compiler or include directory (a prototype llvm-aie, an
    experiment's headers) stays in the key by its path, so its builds never mix with the toolchain's."""
    return toolchain.cache_key(*(a for i, a in enumerate(clang_cmd) if not ((i == 0 or a.startswith("-I"))
                                                                            and _covered(a))), headers_key())


def buildable(spec: BuildSpec) -> bool:
    """Whether this process builds ``spec`` as rendered: the build takes the profiling configuration (counters, trace
    lowering, intermediates) from its process, so a spec of another one (a planning subprocess's) only where they
    agree."""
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
    """Whether the files of the compiles stay plain: asked for, or read later (the commands printed, a profile's
    conversion)."""
    return settings.SAVE_TEMPS.get() or settings.LOG_COMMANDS.get() or profiling.get_config() is not None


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


def _drop_copies(spec: BuildSpec, temps: Temps) -> None:
    """Remove aiecc's copy of a full ELF from the project directory: ``<name>.elf.unstamped`` is the ELF before its stamp
    (the same bytes but 3, without the 38 KB stamp at its end)."""
    with contextlib.suppress(FileNotFoundError):
        os.remove(temps.project(f"{spec.label}.elf.unstamped"))


def _write_design(spec: BuildSpec, temps: Temps) -> None:
    """The build's design (an rtc one's with the profiling transforms applied)."""
    profiling_cfg = profiling.get_config() if spec.kind is BuildKind.RTC else None
    text = spec.mlir
    if profiling_cfg is not None and profiling_cfg.mode == "counters":
        text, _ = profiling.inject_perf_counters(spec.mlir, profiling_cfg.counter_specs, temps.path)
    with open(temps.design, "w") as f:
        f.write(text)
    if profiling_cfg is not None and profiling_cfg.mode == "trace":
        pre_lowered = profiling.pre_lower_trace(temps.design, profiling_cfg, temps.path)
        if pre_lowered != temps.design:
            shutil.copy(pre_lowered, temps.design)


def build(spec: BuildSpec, *, aiecc_jobs: int | None = None, measure: bool = True) -> Build:
    """Build ``spec`` in the cache (skipped when cached).
    aiecc_jobs: aiecc's compile threads (default: the CPU count; fewer where the free memory holds fewer core
    compiles, ``admission.admit``);
    measure: ``inspect_kernels``."""
    if not buildable(spec):
        raise RuntimeError(f"{spec.label}: rendered with profiling {spec.profile_key}, this process has "
                           f"{profile_key(profiling.get_config())}")
    built = Build(cache.toolchain_dir(f"{spec.kind.value}_{spec.cache_key()}"))
    with built.lock():  # (concurrent builds of one design; its directory is made under it: a cleaning takes it too)
        if settings.IGNORE_CACHE.get() or not built.done:
            _make(spec, built, aiecc_jobs=aiecc_jobs, measure=measure)
        else:
            built.touch()
            if measure:
                inspect_kernels(spec, built)
    return built


def _make(spec: BuildSpec, built: Build, *, aiecc_jobs: int | None, measure: bool) -> None:
    """Build ``spec`` into ``built`` (its lock held)."""
    def kernels() -> None:
        if spec.source:
            if measure:
                inspect_kernels(spec, built)
            compile_kernel(spec, temps, log=log)
        checks.check(source=spec.source, mlir_text=spec.mlir, label=spec.label, temps=temps, indirect=spec.indirect_calls)

    with built.making(kind=spec.kind, label=spec.label, clang_flags=spec.portable_flags,
                      aiecc_flags=spec.aiecc_args) as temps, open(temps.log, "w") as log:
        log.write(f"{spec.label} ({built.name})\n{_versions()}\n\n")
        try:
            _write_design(spec, temps)
            with admit(os.path.getsize(temps.design), aiecc_jobs) as jobs:  # (once the free memory holds it)
                cmd = [toolchain.aiecc(), *([f"-j{jobs}"] if jobs else []), f"--peano={toolchain.peano_dir()}",
                       *spec.aiecc_args, temps.design]
                toolchain.run_aiecc(cmd, cwd=temps.path, link_files=kernels, log=log)
            _drop_copies(spec, temps)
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
