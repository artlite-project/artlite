"""The loop statements of the source files the remarks name: their location, extent and trip count."""

import functools
from collections.abc import Sequence
from pathlib import Path

from ..cxx_scan import Statement, loop_statements, tokenize
from .report import SourceLoop
from .trips import CACHED_SOURCES, parse_source_trip

Chain = tuple[tuple[str, int], ...]  # a bundle's (file, line) and its call sites, innermost first (asm.inlining_chain)


@functools.lru_cache(maxsize=CACHED_SOURCES)
def _statements(text: str) -> list[Statement]:
    """A source's loop statements (by its text: each function's loops are located in the same files)."""
    return loop_statements(tokenize(text))


class Sources:
    """The files the remarks name, as the compile command spells them, and their loop statements."""

    def __init__(self, source: Path) -> None:
        self.source = source
        self.known: dict[str, list[Statement] | None] = {}

    def statements(self, path: str) -> list[Statement] | None:
        """The loop statements of a file; None when it cannot be read."""
        if path not in self.known:
            try:
                self.known[path] = _statements(self.resolve(path).read_text(errors="replace"))
            except OSError:
                self.known[path] = None
        return self.known[path]

    def resolve(self, path: str) -> Path:
        """A DebugLoc file: the measured source when it names it relatively (as the compile command did). Clang writes a
        file under its working directory relative to it: a header of the precompiled header (shared, built from
        whichever directory came first: ``Artlite/src/artlite/include/kernel_lib.h``) resolves against the directories
        around the source and Artlite's headers."""
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        if candidate.name == self.source.name:
            return self.source
        if not candidate.exists():
            for base in (*self.source.resolve().parents, *_INCLUDE.parents):
                if (base / candidate).is_file():
                    return base / candidate
        return candidate


_INCLUDE = Path(__file__).resolve().parents[1] / "include"


def _loop_statement(statements: list[Statement], line: int, column: int) -> Statement | None:
    """The loop statement of a remark location.

    The location is the statement's keyword, unless the loop's preheader has
    no location: then it is the header's branch, inside the statement."""
    for statement in statements:
        if statement.line == line and (statement.column == column or not column):
            return statement
    around = [
        statement
        for statement in statements
        if (statement.line, statement.column) <= (line, column) and line <= statement.end_line
    ]
    return max(around, key=lambda statement: (statement.line, statement.column), default=None)


def locate(loop: SourceLoop, statement: Statement, *, path: str, sources: Sources) -> None:
    """Give a source loop its statement: keyword, last line, exits and constant trip count."""
    loop.path, loop.line, loop.column, loop.end_line = path, statement.line, statement.column, statement.end_line
    loop.exits, loop.min_count = statement.exits, statement.min_count
    loop.trip = parse_source_trip(sources.resolve(path), statement.line)


def read_statements(loops: list[SourceLoop], *, sources: Sources) -> None:
    """Locate the statement at each source loop's remark location."""
    for loop in loops:
        statements = sources.statements(loop.path)
        statement = _loop_statement(statements, loop.line, loop.column) if statements is not None else None
        if statement is not None:
            locate(loop, statement, path=loop.path, sources=sources)


def _within(statement: Statement, line: int) -> bool:
    return statement.line <= line <= statement.end_line


def enclosing_statement(own: Sequence[Chain], inner: Sequence[tuple[SourceLoop, Sequence[Chain]]], *,
                        sources: Sources) -> tuple[str, Statement] | None:
    """The statement (and its file, as a remark spells it) of a loop whose remark has the location of a loop inside it:
    of the statements around all the inner loops (each its statement and its bundles' chains; an inlined one lies in it
    by a call site), the one most of the loop's own bundles are in, the innermost of equals; None when none is."""
    paths = {Path(path).name: path for path in (*sources.known, str(sources.source))}

    def around(file: str, statement: Statement, loop: SourceLoop, chains: Sequence[Chain]) -> bool:
        if loop.file == file and loop.end_line is not None and _within(statement, loop.line):
            return (statement.line, statement.column) < (loop.line, loop.column)
        sites = [frame for chain in chains for frame in chain if frame != (loop.file, loop.line)]
        return any(name == file and _within(statement, line) for name, line in sites)

    best: tuple[tuple[int, int], str, Statement] | None = None
    for file, path in paths.items():
        for statement in sources.statements(path) or []:
            if not all(around(file, statement, loop, chains) for loop, chains in inner):
                continue
            hits = sum(any(name == file and _within(statement, line) for name, line in chain) for chain in own)
            rank = hits, statement.line - statement.end_line
            if hits and (best is None or rank > best[0]):
                best = rank, path, statement
    return None if best is None else best[1:]
