"""Builds: a rendered design (``BuildSpec``) into its cache directory, its artifacts published whole.

``build`` compiles the kernels (Peano: ``kernel.cc`` -> ``kernel.o``) and the design (``aiecc``: ``design.mlir`` ->
``main.pdi`` + ``insts.bin``, or a fused design's full ELF) into ``<kind>_<key>/`` of the toolchain's cache directory
(``artlite.cache``; its files: ``artlite.build_dir``), ``BuildSpec.cache_key`` the only key. The key holds only contents: the source, the design, the
compile flags without paths and the headers' contents (``compile_key``), so a reinstalled toolchain, another checkout
with the same headers or a moved cache finds the same builds (the toolchain itself is the directory's). Builds of one
key serialize on a lock file (the later ones find the cache); distinct keys run in parallel. A build directory's
``entry.json`` says what it holds and, by its modification time, when it was last used.

An artifact a later build takes for cached is never a partial one:

- a single file a tool writes (``kernel.o`` with its ``kernel.su``, the precompiled header) is written under a temporary
  name and renamed whole once the tool succeeded;
- aiecc writes its outputs and its project directory in place: ``Build.making`` marks the directory from before it runs
  until it and its checks succeeded, and a marked directory is built again (a build that failed, or one killed, leaves
  the mark);
- a crash or a power loss can leave a file that was not synced empty under its final name: a renamed file reaches the
  disk before its rename, the build directory's own files (not the project directory's) before the mark's removal
  (``portable.flush_files``).
"""

import contextlib
import functools
import glob
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass

from .. import cache, cache_gc, portable, profiling, settings
from ..admission import admit
from ..build_dir import Build, BuildKind, Temps
from . import checks, toolchain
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
    indirect_calls: tuple[tuple[str, str], ...] = ()  # ``ArtcOperator.INDIRECT_CALLS`` (a check's: not in the key)

    @property
    def clang_cmd(self) -> list[str]:
        return [*toolchain.clang_cmd_common(), f"--target={AIE_TARGET}", *self.clang_flags]

    @property
    def outputs(self) -> tuple[str, ...]:
        """The files of the build directory the build makes."""
        return ("main.pdi", "insts.bin") if self.kind is BuildKind.RTC else (f"{self.label}.elf",)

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


def compile_pch(*, clang_cmd: list[str]) -> str:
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
                toolchain.run([*pch_cmd, *PCH_FLAGS, "-x", "c++-header", OPERATORS_H, "-o", tmp])
                portable.flush_files(tmp)
                os.replace(tmp, pch_path)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)

    return pch_path


def compile_kernel(spec: BuildSpec, temps: Temps, *, pch_path: str, measure: bool = True) -> None:
    """Compile ``spec``'s kernels to ``temps.object``, with their stack frames (``temps.frames``: the stack check,
    ``checks``); ``measure``: the ARTLITE_MEASURE_II report."""
    with open(temps.source, "w") as f:
        f.write(spec.source or "")

    if measure and settings.MEASURE_II.get():
        from artlite import measure_ii

        measure_ii.measure(temps.source, clang_cmd=spec.clang_cmd, verbose=True)

    if not settings.IGNORE_CACHE.get() and os.path.exists(temps.object):
        return

    # kernel.su is named after the object: both under one temporary name, the .su first (kernel.o is what makes the
    # compile cached). The key's lock serializes the builds, so a killed one's leftovers are overwritten by the next.
    stem = os.path.join(temps.path, "kernel.tmp")
    try:
        toolchain.run([*spec.clang_cmd, "-fstack-usage", "-include-pch", pch_path, "-c", temps.source, "-o", stem + ".o"])
        if os.path.exists(stem + ".su"):
            portable.flush_files(stem + ".su")
            os.replace(stem + ".su", temps.frames)
        portable.flush_files(stem + ".o")
        os.replace(stem + ".o", temps.object)
    finally:
        for ext in (".o", ".su"):
            if os.path.exists(stem + ext):
                os.remove(stem + ext)

    if settings.GENERATE_ASM.get():
        toolchain.run([*spec.clang_cmd, "-S", temps.source, "-o", f"{temps.source}.s"])


def _kernel_and_checks(spec: BuildSpec, temps: Temps, *, pch_path: str, measure: bool) -> None:
    """kernel.o of ``spec`` (when it has kernels), then the checks of ``operators/checks.py``."""
    if spec.source:
        compile_kernel(spec, temps, pch_path=pch_path, measure=measure)
    checks.check(source=spec.source, mlir_text=spec.mlir, label=spec.label, temps=temps, indirect=spec.indirect_calls)


def _drop_copies(spec: BuildSpec, temps: Temps) -> None:
    """Remove aiecc's copies of the outputs from the project directory: a full ELF's ``<name>.elf.unstamped`` is the
    ELF before its stamp (the same bytes but 3, without the 38 KB stamp at its end), 16% of a cache of prefill ELFs."""
    for name in spec.outputs:
        with contextlib.suppress(FileNotFoundError):
            os.remove(temps.project(f"{name}.unstamped"))


def _write_design(spec: BuildSpec, temps: Temps) -> None:
    """The build's design (an rtc one's with the profiling transforms applied)."""
    if spec.kind is BuildKind.FUSED:
        with open(temps.design, "w") as f:
            f.write(spec.mlir)
        return
    profiling_cfg = profiling.get_config()
    final_text = spec.mlir
    if profiling_cfg is not None and profiling_cfg.mode == "counters":
        final_text, _ = profiling.inject_perf_counters(spec.mlir, profiling_cfg.counter_specs, temps.path)
    with open(temps.design, "w") as f:
        f.write(final_text)
    if profiling_cfg is not None and profiling_cfg.mode == "trace":
        pre_lowered = profiling.pre_lower_trace(temps.design, profiling_cfg, temps.path)
        if pre_lowered != temps.design:
            shutil.copy(pre_lowered, temps.design)


def _aiecc_cmd(spec: BuildSpec, temps: Temps, *, aiecc_jobs: int | None) -> list[str]:
    # --unified: every core of a device lowered once (default: a clone of the design per core); the same outputs, aiecc
    # -55% (the Llama prefill library 52 -> 21 s, the SD 1.5 UNet program 22 -> 8 s)
    cmd = [toolchain.aiecc(), *([f"-j{aiecc_jobs}"] if aiecc_jobs else []), "--unified",
           f"--peano={toolchain.peano_dir()}", *(f"-Xllc={flag}" for flag in CORE_LLC_FLAGS), *spec.aiecc_flags]
    if spec.kind is BuildKind.FUSED:
        return [*cmd, *(["--expand-load-pdis"] if spec.expand_load_pdis else []), "--get-full-elf",
                "--get-scratchpad-parameters", "--full-elf-name", os.path.join(temps.path, spec.outputs[0]), temps.design]
    cmd += ["--get-pdi", "--get-npu-insts", "--pdi-name=main.pdi", "--npu-insts-name=insts.bin"]
    if profiling.get_config() is not None:
        # Persist design.mlir.prj intermediates (notably input_with_addresses.mlir) for trace parsing.
        cmd.append("--dump-intermediates")
    return [*cmd, temps.design]


def build(spec: BuildSpec, *, aiecc_jobs: int | None = None, measure: bool = True) -> Build:
    """Build ``spec`` in the cache (skipped when cached).
    aiecc_jobs: aiecc's compile threads (default: the CPU count; fewer where the free memory holds fewer core
    compiles, ``admission.admit``);
    measure: print the ARTLITE_MEASURE_II report."""
    pch_path = compile_pch(clang_cmd=spec.clang_cmd)
    if not buildable(spec):
        raise RuntimeError(f"{spec.label}: rendered with profiling {spec.profile_key}, this process has "
                           f"{profile_key(profiling.get_config())}")
    built = Build(cache.toolchain_dir(f"{spec.kind.value}_{spec.cache_key()}"))
    temps = Temps(built.path)
    with built.lock():  # (concurrent builds of one design; its directory is made under it: a cleaning takes it too)
        if settings.IGNORE_CACHE.get() or not built.done:
            _make(spec, built, temps, pch_path=pch_path, aiecc_jobs=aiecc_jobs, measure=measure)
            cache_gc.note_build()
        else:
            built.touch()
            if spec.kind is BuildKind.FUSED or not os.path.exists(temps.design):
                _write_design(spec, temps)
            if spec.source:
                compile_kernel(spec, temps, pch_path=pch_path, measure=measure)
    return built


def _make(spec: BuildSpec, built: Build, temps: Temps, *, pch_path: str, aiecc_jobs: int | None, measure: bool) -> None:
    """Build ``spec`` into ``built`` (its lock held)."""
    os.makedirs(built.path, exist_ok=True)
    built.forget_archive()  # (a packed earlier build's intermediates)
    with built.making():
        _write_design(spec, temps)
        with admit(os.path.getsize(temps.design), aiecc_jobs) as jobs:  # (once the free memory holds it)
            toolchain.run_aiecc(_aiecc_cmd(spec, temps, aiecc_jobs=jobs), cwd=temps.path, link_files=lambda:
                                _kernel_and_checks(spec, temps, pch_path=pch_path, measure=measure))
        _drop_copies(spec, temps)
        cache.write_entry(built.path, spec.kind.value, spec.label)
