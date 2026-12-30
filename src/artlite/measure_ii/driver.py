"""`measure`: compile a kernel and assemble its report."""

import hashlib
import shlex
from pathlib import Path

import yaml

from .compilation import compile_kernel, diagnostics, resolve_clang_cmd
from .diagnosis import collect_issues
from .match import enrich_from_assembly
from .remarks import read_remarks
from .render import print_report
from .report import KernelReport, loop_name
from .trips import parse_source_trip, template_arguments

_REPORT_CACHE: dict[str, KernelReport] = {}


def measure(
    source: str | Path,
    *,
    clang_cmd: list[str] | None = None,
    verbose: bool = True,
    trip_count: int = 32,
    cache: bool = True,
) -> KernelReport:
    """Compile a kernel and report its final AIE loop schedules.

    Args:
        source: C++ source file.
        clang_cmd: full clang++ argument list (defaults to the Artlite set).
        verbose: print the formatted report.
        trip_count: the iterations the slack ranking takes for a loop whose
            trip count neither the assembly nor its for-header gives.
        cache: keep the report for a textually identical source measured
            again in this process (a caller that measures each source once
            passes False: reports of large sources are large).
    """
    if trip_count < 0:
        raise ValueError("trip_count must be non-negative")
    source = Path(source)
    resolved_clang_cmd = resolve_clang_cmd(clang_cmd)

    # The same generated kernel.cc text is often re-measured for operators
    # that share a kernel but differ in their array designs; run the full report only once.
    source_key = hashlib.sha256(
        source.read_bytes() + repr(resolved_clang_cmd).encode()
    ).hexdigest()
    if cache and source_key in _REPORT_CACHE:
        first = _REPORT_CACHE[source_key]
        if verbose:
            print(
                f"\nmeasure_ii: {source.absolute()} is textually identical to "
                f"{first.source.absolute()} (report above); skipping duplicate"
            )
        return first

    yaml_path = source.with_suffix(source.suffix + ".yaml")
    compilation = compile_kernel(source, clang_cmd=resolved_clang_cmd, yaml_path=yaml_path)
    report = KernelReport(
        source=source,
        cmd=shlex.join(compilation.command),
        returncode=compilation.returncode,
        yaml_path=yaml_path,
        clean_assembly=source.with_suffix(source.suffix + ".s"),
        annotated_assembly=source.with_suffix(source.suffix + ".annotated.s"),
        diagnostics=diagnostics(compilation.stderr),
        trip_count=trip_count,
    )
    if compilation.returncode:
        errors = [line for line in report.diagnostics if "warning:" not in line]
        report.issues.append(
            f"compiler failed with return code {compilation.returncode}"
            + "".join(f"\n      {error}" for error in errors[:5])
        )
    else:
        try:
            read_remarks(report, yaml_path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            report.parse_error = f"could not read the optimization record: {exc}"
            report.issues.append(report.parse_error)
        else:
            enrich_from_assembly(report)
            for loop in report.loops:
                if loop.kernel_line is not None and loop.hw_iters is None:
                    loop.source_trip = parse_source_trip(
                        source, loop.kernel_line, template_arguments(source, loop.kernel_line, loop.function)
                    )
            _mark_shared_blocks(report)
            collect_issues(report)

    if cache and report.returncode == 0:
        _REPORT_CACHE[source_key] = report
    if verbose:
        print_report(report)
    return report


def _mark_shared_blocks(report: KernelReport) -> None:
    """Consecutive loops: the block between them is the first one's epilogue and the second one's prologue (the
    final remarks count it in both); it counts in the first one's cost only."""
    epilogues = {
        (loop.function, loop.epilogue_block): loop for loop in report.loops if loop.epilogue_block
    }
    for loop in report.loops:
        other = epilogues.get((loop.function, loop.prologue_block)) if loop.prologue_block else None
        if other is not None and loop.prologue_bundles:
            loop.prologue_of = loop_name(other)
