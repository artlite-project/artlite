"""The build toolchain: where Peano (llvm-aie) and aiecc (mlir-aie) are, the command lines of clang++ and aiecc, and the
subprocess runners of the builds (``build``).

Nothing here needs the toolchain at import: its locations resolve at the first build that asks for them (cached) and a
missing tool raises ``ToolchainError`` there, so host-only code (the kernel source splitter, the check parsers, the
import sweep of the tests) runs without it.
"""

import functools
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Callable
from importlib.util import find_spec
from typing import TextIO

from .. import backend, portable, settings

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # (the artlite package)
INCLUDE_DIR = os.path.join(PACKAGE_DIR, "include")  # the kernels' headers
OPERATORS_H = os.path.join(INCLUDE_DIR, "operators.h")

# AIE target triple for Peano cross-compiler: aie2p = AIE-ML v2 (NPU2: Strix Point, Strix Halo, Krackan)
AIE_TARGET = "aie2p-none-unknown-elf"

# llc flags for the cores' own code (the worker loops aiecc generates from a design; the kernels are clang++'s): a loop
# without a known minimum trip count (an object fifo's skip loop: acquire, release) as a branch loop, not a
# zero-overhead loop padded with full NOP bundles (~32 instead of ~180 B each: the Gemma decode overlay's attention
# cores' loop 1840 -> 1408 B, the main cores' 2400 -> 2192). aiecc passes them on (-Xllc).
CORE_LLC_FLAGS = ("--enable-aie-zol-without-minitercount=false",)
_SHOWN = 80  # lines of a failed tool's output in its error, about


class ToolchainError(RuntimeError):
    """A tool of the build toolchain is missing."""


def _package_dir(wheel: str) -> str:
    spec = find_spec(wheel)
    if spec is None or not spec.submodule_search_locations:
        raise ToolchainError(f"{wheel} is not installed (the build toolchain: see docs/install.md)")
    return spec.submodule_search_locations[0]


@functools.cache
def peano_dir() -> str:
    """The llvm-aie wheel's directory (Peano)."""
    return _package_dir("llvm-aie")


@functools.cache
def mlir_aie_dir() -> str:
    """The mlir-aie wheel's directory."""
    return _package_dir("mlir_aie")


def peano_tool(name: str) -> str:
    """A Peano binary's path."""
    return os.path.join(peano_dir(), "bin", name + portable.EXE)


def clangpp() -> str:
    """Peano's clang++."""
    return peano_tool("clang++")


@functools.cache
def aiecc() -> str:
    """The aiecc executable: on PATH, then the interpreter's scripts directory (an unactivated venv, an IDE's test
    discovery, runs its python without it)."""
    path = shutil.which("aiecc") or shutil.which("aiecc", path=sysconfig.get_path("scripts"))
    if not path:
        raise ToolchainError("aiecc not found in PATH. Please check your installation.")
    return path


def clang_cmd_common() -> list[str]:
    """The kernels' clang++ command without a target."""
    mlir_aie = mlir_aie_dir()
    return [
        clangpp(),
        "-O2",
        "-std=c++20",
        "-Wno-unknown-attributes",
        "-Wno-macro-redefined",
        "-Wno-empty-body",
        "-Wno-deprecated-declarations",
        "-D__AIE_API_AIE_ADF_HPP__",
        "-DNDEBUG",
        "-I" + INCLUDE_DIR,
        "-I" + os.path.join(mlir_aie, "include"),
        "-I" + os.path.join(mlir_aie, "aie_runtime_lib", "AIE2P"),
    ]


def _tool_env() -> dict[str, str] | None:
    """The environment of the build tools (None: this process's). aiecc packs a full ELF with aiebu-asm, which
    mlir-aie's Windows wheels lack: XRT's joins PATH."""
    if not portable.WINDOWS or shutil.which("aiebu-asm") or not (tool := backend.xrt_tool("aiebu-asm")):
        return None
    return {**os.environ, "PATH": os.path.dirname(tool) + os.pathsep + os.environ.get("PATH", "")}


def _begin(cmd: list[str], log: TextIO | None) -> None:
    text = shlex.join(cmd)
    if settings.LOG_COMMANDS.get():
        print(f"  $ {text}", file=sys.stderr)
    if log is not None:
        log.write(f"$ {text}\n")


def _end(cmd: list[str], returncode: int, output: str, log: TextIO | None) -> None:
    if log is not None:
        log.write(f"{output.rstrip()}\n[exit code {returncode}]\n\n".lstrip("\n"))
    if returncode:
        raise RuntimeError(f"Command failed (rc={returncode}): {shlex.join(cmd)}\n{_excerpt(output)}")


def _excerpt(output: str) -> str:
    """What an error shows of a failed tool's output: its first errors, each with the lines below it, and its end (a
    library's aiecc prints 350,000 lines, 46 MB of warnings: they are in the build's log)."""
    lines = output.rstrip().splitlines()
    if len(lines) <= _SHOWN:
        return "\n".join(lines)
    errors = [i for i, line in enumerate(lines) if "error:" in line]
    shown = {j for i in errors[:_SHOWN // 8] for j in range(i, i + 4)} | set(range(len(lines) - _SHOWN // 2, len(lines)))
    out, last = [], -1
    for i in sorted(j for j in shown if j < len(lines)):
        out += [f"... ({i - last - 1} lines)"] * (i > last + 1) + [lines[i]]
        last = i
    return "\n".join(out)


def run(cmd: list[str], *, log: TextIO | None = None) -> None:
    """Run a build tool, its command and output into ``log`` (a build's: ``Temps.log``); a nonzero exit raises with its
    output."""
    _begin(cmd, log)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=False,
                       env=_tool_env())
    _end(cmd, r.returncode, r.stdout, log)


def run_aiecc(cmd: list[str], *, cwd: str, link_files: Callable[[], None], log: TextIO | None = None) -> None:
    """Run aiecc (``run``) while ``link_files`` builds what its cores link (kernel.o, then its checks): with
    --await-link-files aiecc lowers the design meanwhile and reads no linked file until a line arrives on its stdin (the
    Llama prefill library builds in 26 s, 37 s with kernel.o built first). Its output goes to a file: a pipe nobody reads
    meanwhile would stall it."""
    cmd = [*cmd, "--await-link-files"]
    with tempfile.TemporaryFile("w+", errors="replace") as out:
        proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=out, stderr=out, text=True, env=_tool_env())
        try:
            link_files()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        proc.communicate("\n")
        out.seek(0)
        _begin(cmd, log)
        _end(cmd, proc.returncode, out.read(), log)


def cache_key(*args: object) -> str:
    """A cache key of ``args`` (their repr)."""
    return hashlib.sha256(repr(args).encode()).hexdigest()[:16]
