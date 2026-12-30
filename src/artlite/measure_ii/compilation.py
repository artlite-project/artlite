"""The compile of a kernel with the compiler's remarks, its assembly as a plain compile writes it, and its stderr."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

_REMARK_PASSES = "pipeliner|postpipeliner|aie-hardware-loops|aie-asm-printer|aie-multi-slot-pseudo|prologepilog"


@dataclass
class Compilation:
    command: list[str]
    stderr: str
    returncode: int


# the compiler's branch probabilities, per edge of the CFG, in the assembly: the basic-block address map (its
# .llvm_bb_addr_map section after each function; the driver refuses the flag for AIE, cc1 takes it) with its
# probabilities. Metadata only: the code is the same.
BRANCH_PROBABILITIES = ("-Xclang", "-fbasic-block-address-map", "-mllvm", "-pgo-analysis-map=br-prob")

# source paths in the remarks and the line tables stay absolute: clang writes one relative to the directory it shares with
# the compilation directory (a checkout and a cache below one home), where it names no file
ABSOLUTE_PATHS = "-fdebug-compilation-dir=/"

COMPILE_TIMEOUT = 240  # seconds (the largest translation unit, a Qwen4 prefill library's 585 KB, takes ~52 s alone,
# over 120 s beside other builds on every core)


def _run_compiler(command: list[str]) -> tuple[str, str, int]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=COMPILE_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        def text(b: bytes | str | None) -> str:  # (the exception's output is bytes even with text=True)
            return b.decode(errors="replace") if isinstance(b, bytes) else b or ""

        return text(exc.stdout), text(exc.stderr) + f"compiler timed out after {COMPILE_TIMEOUT} seconds\n", 124
    return result.stdout or "", result.stderr or "", result.returncode


# what the remarks add to the assembly: sections of debug information and of the address map, with their labels
_EXTRA_SECTION = re.compile(r"\.section\s+\.(?:debug|llvm_bb_addr_map)")
_SECTION = re.compile(r"\.(?:section|text|data|bss)\b")
_EXTRA_LINE = re.compile(r"(?:\.(?:file\s+\d|loc\s|cfi_sections)|\.L(?:tmp|BB_END|debug|func_begin)\w*:)")


def plain_assembly(annotated: str) -> str:
    """The assembly of the remarks compile without its line tables, debug information and address map: the text a
    compile without remarks writes."""
    out, section, extra = [], "", False  # (section: of the last line kept)
    for line in annotated.splitlines(keepends=True):
        text = line.lstrip()
        if _SECTION.match(text):
            back = extra and text == section  # (to the code after an extra section)
            extra = _EXTRA_SECTION.match(text) is not None
            if back:
                continue
            section = section if extra else text
        if not extra and not _EXTRA_LINE.match(text):
            out.append(line)
    return "".join(out)


def compile_kernel(source: Path, *, clang_cmd: list[str], yaml_path: Path) -> Compilation:
    """Compile a kernel to its assembly with the optimization record (yaml_path): ``<source>.annotated.s`` with the
    source lines and the branch probabilities, ``<source>.s`` for reading. The remarks change no instruction."""
    plain_path = source.with_suffix(source.suffix + ".s")
    annotated_path = source.with_suffix(source.suffix + ".annotated.s")
    for path in (plain_path, annotated_path, yaml_path):
        path.unlink(missing_ok=True)
    command = [
        *clang_cmd,
        "-S",
        str(source),
        "-fsave-optimization-record=yaml",
        f"-foptimization-record-file={yaml_path}",
        f"-foptimization-record-passes={_REMARK_PASSES}",
        *BRANCH_PROBABILITIES,
        ABSOLUTE_PATHS,
        "-o",
        str(annotated_path),
    ]
    _, stderr, returncode = _run_compiler(command)
    if not returncode:
        plain_path.write_text(plain_assembly(annotated_path.read_text(errors="replace")))
    return Compilation(command, stderr, returncode)


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def diagnostics(stderr: str) -> list[str]:
    """The compiler's warnings and errors, one line each."""
    lines = [line.strip() for line in _ANSI_ESCAPE.sub("", stderr).splitlines()]
    return [line for line in lines if re.search(r"\b(?:warning|error):|timed out after", line)]


def resolve_clang_cmd(clang_cmd: list[str] | None) -> list[str]:
    if clang_cmd is not None:
        return list(clang_cmd)
    from artlite.operators import toolchain

    return [*toolchain.clang_cmd_common(), f"--target={toolchain.AIE_TARGET}"]
