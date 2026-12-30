"""The program memory of an app's cores: where the 16 KB of each core go and how much room is left where. The apps
are ``apps.py``'s, built as the schedule ledger builds them (from their model files' skeletons: a warm build takes
seconds), so a design's room is known before a feature for it is written.

    python -m tests.program_memory APP [APP ...]            # each design's core rows: resident code, pages, room
    python -m tests.program_memory APP --row 4 [--fns 25]   # a row's functions by size, its pages' and its stack
    python -m tests.program_memory APP --design Decode      # only the designs whose name contains that
    python -m tests.program_memory --all [--below 512]      # every app's core rows with less room than that

A core row is a design entry's cores of one row (a fused ELF's operator: its entries of one configuration together; the
overlays have one entry), shown by its column whose code ends highest, the fullest rows first. A core without pages has its resident code (aiecc's link: the core's control code and
the kernels it calls) and the rest is room. A paged core (``operators.paging``) loads one page at a time into the slot,
the end of its resident code: each page's room is what is left above it, and the core's room is its fullest page's.
Optional page entries that ``paging.link`` dropped are listed with their page. The stack: the core's ``stack_size``
against its deepest call chain (``checks.stack_chain``; a paged core's page entries called from their resident callers),
its own frame and the startup's (``checks.CORE_FRAME``, ``MAIN_INIT_FRAME``).
"""

import argparse
import contextlib
import functools
import os
import re
import sys
from dataclasses import dataclass, field

import pytest

from artlite.build_dir import CORES, DESIGN, KERNEL, Build, Core, Temps
from artlite.elf_parser import read_object
from artlite.measure_ii.demangle import demangle_short
from artlite.operators import checks, paging
from artlite.operators.fused.elf import FusedElf
from artlite.operators.paging import PM_BYTES

from . import schedule_ledger as sl
from .apps import APPS, AppBuild

_HASH = re.compile(r"(?<=\w)_[0-9a-f]{8}(?![0-9a-f])")


def short(sym: str) -> str:
    """A linked name as the source names it: demangled, without its content hash."""
    return _HASH.sub("", demangle_short(sym) if sym.startswith("_Z") else sym)


@dataclass
class Row:
    """A core row of a design entry: its fullest core's resident code, functions and pages."""

    design: str  # the design's name and build directory
    entry: str  # the entry's operator (a fused ELF's), or ""
    row: int
    core: tuple[int, int]  # the column shown: the highest resident end
    cols: list[int]
    end: int  # the resident code's end (the startup code included: a page overwrites it)
    functions: list[tuple[int, str]]  # resident (bytes, linked name), the largest first
    pager: paging.Pager | None = None
    page_functions: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    build: Build | None = None
    device: str = ""  # the core's device in the build's MLIR (a fused ELF has one per array design)
    detail: str = ""  # the entry's operator's configuration (``kernel_detail``)

    @property
    def base(self) -> int:
        """Where the room starts: the slot of a paged core, else its resident code's end."""
        return self.pager.slot if self.pager else self.end

    def page_room(self, name: str) -> int:
        assert self.pager is not None
        return PM_BYTES - self.pager.slot - self.pager.pages[name].nbytes

    @property
    def room(self) -> int:
        """Bytes of program memory left: the fullest page's room on a paged core."""
        if self.pager:
            return min((self.page_room(n) for n in self.pager.pages), default=PM_BYTES - self.pager.slot)
        return PM_BYTES - self.end


def _functions(elf: object, lo: int, hi: int) -> list[tuple[int, str]]:
    return sorted(((s.size, s.name) for s in elf.symbols
                   if s.is_function and s.section_index and s.name and lo <= s.value < hi and s.size), reverse=True)


def rows(b: AppBuild) -> list[Row]:
    """Every core row of an app's designs."""
    out = []
    for k, design in enumerate(b.designs):
        pagers = {core: pg for pg in b.pagers[k] for core in pg.cores}
        if isinstance(design, FusedElf):
            built, ops, name = design.build, [op for op, *_ in design.runlist], design.name
        else:
            built, ops, name = design.program.build, [design], type(design).__name__
        # (an entry's operator configuration and row -> (end, core): a library's entries of one
        # configuration share their code, as the ledger's core rows do)
        best: dict[tuple[str, str, int], tuple[int, Core]] = {}
        cols: dict[tuple[str, str, int], set[int]] = {}
        ends = sl.core_bytes(built)
        with built.files(CORES) as temps:
            elfs = {core: read_object(temps.elf(core)) for core in temps.cores()}
        for core in elfs:
            entry, c, r = core.entry, core.col, core.row
            op = ops[entry] if entry >= 0 else ops[0]
            key = (op.kernel_label().split(" (")[0] if entry >= 0 else "", op.kernel_detail() if entry >= 0 else "", r)
            end = ends[(entry, c, r)]
            cols.setdefault(key, set()).add(c)
            if key not in best or end > best[key][0]:
                best[key] = (end, core)
        for (label, detail, r), (end, core) in best.items():
            c = core.col
            pg = pagers.get((c, r))
            row = Row(f"{name} ({built.name})", label, r, (c, r), sorted(cols[(label, detail, r)]), end,
                      _functions(elfs[core], 0, PM_BYTES), pg, build=built, device=core.device, detail=detail)
            if pg is not None:
                for n in pg.pages:
                    with contextlib.suppress(FileNotFoundError):  # (a page no user of the design linked)
                        page = read_object(built.read(built.page_elf(pg.cores[0], n)))
                        row.page_functions[n] = _functions(page, pg.slot, PM_BYTES)
            out.append(row)
    return sorted(out, key=lambda x: (x.design, x.room))


@functools.cache
def _cores(built: Build) -> dict[tuple[str, str], checks.Core]:
    """A build's cores by device and tile "col,row" (``checks.design``)."""
    with built.files(DESIGN) as temps, open(temps.design) as f:
        return {(c.device, c.tile): c for c in checks.design(f.read())[1]}


def stack(row: Row) -> tuple[int, int, list[tuple[str, int]]] | None:
    """(the core's stack_size, its deepest need, the deepest chain) of a row's shown core; None without the build's
    stack records."""
    assert row.build is not None
    where = f"{row.core[0]},{row.core[1]}"
    core = _cores(row.build).get((row.device, where))
    if core is None:
        return None
    with row.build.files(KERNEL, CORES) as temps:
        if not (os.path.exists(temps.object) and os.path.exists(temps.frames)):
            return None
        return _stack(row, core, temps)


def _stack(row: Row, core: checks.Core, temps: Temps) -> tuple[int, int, list[tuple[str, int]]]:
    obj, su, where = temps.object, temps.frames, f"{row.core[0]},{row.core[1]}"
    calls = {c: set(es) for c, es in row.pager.calls.items()} if row.pager else None
    usage = checks.stack_usage(obj, su, calls=calls)
    root = max(sorted(core.callees), key=lambda c: usage.get(c, 0), default=None)
    frame = checks.core_frames(temps).get(where, checks.CORE_FRAME) + checks.MAIN_INIT_FRAME
    if root is None:
        return core.stack, frame, []
    return core.stack, usage.get(root, 0) + frame, checks.stack_chain(obj, su, root, calls=calls)


def _fns(fs: list[tuple[int, str]], n: int) -> str:
    more = f", {len(fs) - n} more ({sum(b for b, _ in fs[n:])} B)" if len(fs) > n else ""
    return ", ".join(f"{short(s)} {b}" for b, s in fs[:n]) + more


def _where(row: Row) -> str:
    return f"row {row.row}" + (f" {row.entry}" if row.entry else "")


def _collapsed(got: list[Row]) -> list[tuple[Row, list[Row], int]]:
    """A design's rows for its summary: per operator its fullest configuration (a library's entries) with the rows of
    the same code (its other core rows), and the operator's configurations."""
    out: dict[tuple, list[Row]] = {}
    fullest: dict[tuple[str, str], str] = {}
    configs: dict[tuple[str, str], set[str]] = {}
    for r in got:  # (sorted by room: an operator's first configuration is its fullest)
        fullest.setdefault((r.design, r.entry), r.detail)
        configs.setdefault((r.design, r.entry), set()).add(r.detail)
        if r.detail == fullest[(r.design, r.entry)]:
            key = (r.design, r.entry, r.pager and r.pager.slot, r.end if r.pager is None else r.room)
            out.setdefault(key, []).append(r)
    return [(rs[0], rs, len(configs[(rs[0].design, rs[0].entry)])) for rs in out.values()]


def summary(row: Row, same: list[Row], configs: int = 1) -> str:
    """A row in one line (``same``: the rows of the same code; ``configs``: its operator's configurations, of which
    it is the fullest): its resident code and room, or its slot and its pages' room."""
    where = f"row{'s' * (len(same) > 1)} {', '.join(str(r.row) for r in same)}" + (f" {row.entry}" if row.entry else "")
    where += f" (the fullest of {configs} configurations)" if configs > 1 else ""
    if row.pager is None:
        return f"{where}: {row.end} B resident, {row.room} B free"
    pg = row.pager
    full = sorted(pg.pages, key=row.page_room)
    drops = sum(len(d) for d in pg.dropped.values())
    return (f"{where}: slot {pg.slot} ({PM_BYTES - pg.slot} B for a page), {len(pg.pages)} pages, the fullest "
            + ", ".join(f"{n} {pg.pages[n].nbytes} B ({row.page_room(n)} free)" for n in full[:3])
            + (f"; {drops} optional entries dropped" if drops else ""))


def detail(row: Row, same: list[Row], configs: int = 1, *, fns: int) -> str:
    """A row's resident functions by size, its pages with their entries, room and functions, its stack (``same``,
    ``configs``: ``summary``'s)."""
    rows_ = f" (also rows {', '.join(str(r.row) for r in same[1:])})" if len(same) > 1 else ""
    of = f" (the fullest of {configs} configurations)" if configs > 1 else ""
    out = [f"{_where(row)}{of}{rows_}, core {row.core} (columns {row.cols}): resident code {row.end} B"
           + (f", slot {row.pager.slot:#x} ({PM_BYTES - row.pager.slot} B for a page)" if row.pager else
              f", {row.room} B free"),
           f"  resident functions: {_fns(row.functions, fns)}"]
    if row.pager:
        pg = row.pager
        out.append(f"  {'page':10s} {'id':>3s} {'bytes':>6s} {'free':>6s}  entries")
        for i, (n, p) in enumerate(pg.pages.items(), 1):
            drop = f"; dropped: {', '.join(short(e) for e in pg.dropped[n])}" if n in pg.dropped else ""
            out.append(f"  {n:10s} {i:3d} {p.nbytes:6d} {row.page_room(n):6d}  "
                       f"{', '.join(short(e) for e in p.names if e)}{drop}")
        for n, fs in row.page_functions.items():
            out.append(f"  page {n}: {_fns(fs, fns)}")
    st = stack(row)
    if st is not None:
        size, need, chain = st
        out.append(f"  stack: {size} B, the deepest call {need} B ({size - need} free): the core's frame and the "
                   "startup's, " + " -> ".join(f"{short(f)} {b}" for f, b in chain))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m tests.program_memory", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("apps", nargs="*", help="app names (apps.APPS)")
    ap.add_argument("--all", action="store_true", help="every app")
    ap.add_argument("--row", type=int, action="append", help="a core row in detail (several: repeat)")
    ap.add_argument("--fns", type=int, default=25, help="functions listed per resident code or page")
    ap.add_argument("--below", type=int, help="only rows with less room than this (bytes)")
    ap.add_argument("--design", help="only designs whose name contains this (QwenDecodeOperator, qwen_prefill, ...)")
    ap.add_argument("--model-files", action="store_true", help="build from the model files, not their skeletons")
    args = ap.parse_args(argv)
    apps = list(APPS) if args.all else args.apps
    unknown = [a for a in apps if a not in APPS]
    if unknown or not apps:
        ap.error(f"unknown apps {unknown}; known: {', '.join(APPS)}" if unknown else "name an app or --all")
    for app in apps:
        try:
            got = rows(sl.build_app(app, files=args.model_files))
        except pytest.skip.Exception as e:  # (a builder that skips: a drafter file missing)
            print(f"{app}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        got = [r for r in got if (args.below is None or r.room < args.below) and (not args.row or r.row in args.row)
               and (not args.design or args.design in r.design)]
        if not got:
            continue
        print(app)
        design = None
        for r, same, configs in _collapsed(got):
            if r.design != design:
                design = r.design
                print(f"  {design}")
            text = detail(r, same, configs, fns=args.fns) if args.row else summary(r, same, configs)
            print("\n".join("    " + line for line in text.splitlines()))


if __name__ == "__main__":
    main()
