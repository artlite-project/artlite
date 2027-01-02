"""The build toolchain: where Peano (llvm-aie) is, the kernels' clang++ command line, and the subprocess runner of the
builds (``build``).

Nothing here needs the toolchain at import: its locations resolve at the first build that asks for them (cached) and a
missing tool raises ``ToolchainError`` there, so host-only code (the kernel source splitter, the check parsers, the
import sweep of the tests) runs without it.
"""

import functools
import hashlib
import os
import shlex
import subprocess
import sys
from importlib.util import find_spec
from typing import TextIO

from .. import portable, settings

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # (the artlite package)
INCLUDE_DIR = os.path.join(PACKAGE_DIR, "include")  # the kernels' headers
OPERATORS_H = os.path.join(INCLUDE_DIR, "operators.h")

# AIE target triple for Peano cross-compiler: aie2p = AIE-ML v2 (NPU2: Strix Point, Strix Halo, Krackan)
AIE_TARGET = "aie2p-none-unknown-elf"

_SHOWN = 80  # lines of a failed tool's output in its error, about

# The tools' environment, as at the import. A child started without one, by vfork, reads the C library's ``environ``
# while the other threads go on: one of them that sets a variable just then makes the exec fail (EFAULT).
_ENV = dict(os.environ)


class ToolchainError(RuntimeError):
    """A tool of the build toolchain is missing."""


@functools.cache
def peano_dir() -> str:
    """The llvm-aie wheel's directory (Peano)."""
    spec = find_spec("llvm-aie")
    if spec is None or not spec.submodule_search_locations:
        raise ToolchainError("llvm-aie is not installed (the build toolchain: see docs/install.md)")
    return spec.submodule_search_locations[0]


def peano_tool(name: str) -> str:
    """A Peano binary's path."""
    return os.path.join(peano_dir(), "bin", name + portable.EXE)


def clangpp() -> str:
    """Peano's clang++."""
    return peano_tool("clang++")


def clang_cmd_common() -> list[str]:
    """The kernels' clang++ command without a target."""
    return [
        clangpp(),
        "-O2",
        "-std=c++20",
        "-Wno-unknown-attributes",
        "-Wno-macro-redefined",
        "-Wno-empty-body",
        "-Wno-deprecated-declarations",
        "-DNDEBUG",
        "-I" + INCLUDE_DIR,
    ]


def _excerpt(output: str) -> str:
    """What an error shows of a failed tool's output: its first errors, each with the lines below it, and its end (all of
    it is in the build's log)."""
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


def run(cmd: list[str], *, log: TextIO | None = None, cwd: str | None = None) -> None:
    """Run a build tool (in the directory ``cwd``), its command and output into ``log`` (a build's: ``Temps.log``) once
    it ends, so that threads can share one; a nonzero exit raises with its output."""
    text = shlex.join(cmd) if cwd is None else f"cd {shlex.quote(cwd)} && {shlex.join(cmd)}"
    if settings.LOG_COMMANDS.get():
        print(f"  $ {text}", file=sys.stderr)
    r = subprocess.run(cmd, cwd=cwd, env=_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       errors="replace", check=False)
    if log is not None:
        output = f"{r.stdout.rstrip()}\n".lstrip("\n")
        log.write(f"$ {text}\n{output}[exit code {r.returncode}]\n\n")
    if r.returncode:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {text}\n{_excerpt(r.stdout)}")


def cache_key(*args: object) -> str:
    """A cache key of ``args`` (their repr)."""
    return hashlib.sha256(repr(args).encode()).hexdigest()[:16]
