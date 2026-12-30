"""The layers of ``src/`` (AGENTS.md), read from the sources' import statements: ``models`` over ``artlite``'s
subsystems over the framework (``artlite.operators``, ``artlite.overlay``) over the runtime. Imports inside functions
count, those under ``TYPE_CHECKING`` do not. Host only: nothing of ``src/`` is imported.

An exception is named here, one that no import makes any more fails too."""

import ast
import functools
import graphlib
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

SRC = Path(__file__).resolve().parents[1] / "src"

SUBSYSTEMS = ("decode", "dit", "formats", "gemm", "moe", "prefill", "vision")
FRAMEWORK = ("artlite.array", "artlite.iron", "artlite.operators", "artlite.overlay")
TOOLS = ("server", "diagnose")  # (packages of ``models`` that are commands, not a model)

# a model package that imports another to run that model
MODEL_IMPORTS = {
    ("inkling2", "inkling2v"): "runs its vision encoder",
    ("lfm", "lfm3a"): "runs its audio encoder and speech",
    ("lfm", "lfm3vl"): "runs its vision encoder",
    ("minicpm5", "llama"): "runs its dense models",
    ("moss", "llama"): "runs its language model",
    ("qwen35", "minicpmv"): "runs MiniCPM-V, whose language model it is",
    ("qwen35", "qwen3vl"): "runs its vision encoder",
}

# the order formats, gemm < decode < prefill < moe: a subsystem imports none of a higher rank
RANK = {"formats": 0, "gemm": 0, "decode": 1, "prefill": 2, "moe": 3}


class Import(NamedTuple):
    source: str
    target: str  # (a module of ``src/``)
    local: bool  # (inside a function: not run when ``source`` is imported)


def _statements(node: ast.AST, local: bool = False) -> Iterator[tuple[ast.Import | ast.ImportFrom, bool]]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import | ast.ImportFrom):
            yield child, local
        elif isinstance(child, ast.If) and ast.unparse(child.test).endswith("TYPE_CHECKING"):
            for other in child.orelse:
                yield from _statements(ast.Module([other], []), local)
        else:
            yield from _statements(child, local or isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef))


@functools.cache
def modules() -> dict[str, Path]:
    return {".".join(p.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__"): p for p in SRC.rglob("*.py")}


@functools.cache
def imports() -> tuple[Import, ...]:
    found = []
    for name, path in modules().items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for node, local in _statements(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            else:
                base = node.module or ""
                if node.level:
                    parent = package.split(".")[:len(package.split(".")) - node.level + 1]
                    base = ".".join([*parent, *([base] if base else [])])
                # (a name of a ``from`` import is a submodule or something of the module itself)
                targets = [f"{base}.{a.name}" if f"{base}.{a.name}" in modules() else base for a in node.names]
            found += [Import(name, t, local) for t in targets if t in modules()]
    return tuple(found)


def _within(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def _model(module: str) -> str | None:
    """The model package a module belongs to (None: not of one)."""
    parts = module.split(".")
    if parts[0] != "models" or len(parts) < 2 or parts[1] in TOOLS:
        return None
    return parts[1] if (SRC / "models" / parts[1]).is_dir() else None


def _subsystem(module: str) -> str | None:
    parts = module.split(".")
    return parts[1] if parts[0] == "artlite" and len(parts) > 1 and parts[1] in SUBSYSTEMS else None


def test_artlite_never_imports_models() -> None:
    assert not [i for i in imports() if _within(i.source, "artlite") and _within(i.target, "models")]


def test_model_packages() -> None:
    found = {(a, b) for i in imports() if (a := _model(i.source)) and (b := _model(i.target)) and a != b}
    assert not found - set(MODEL_IMPORTS), "a model package imports another: shared code lives in artlite"
    assert not set(MODEL_IMPORTS) - found, "stale exceptions"


def test_framework_imports_no_subsystem() -> None:
    assert not [i for i in imports() if any(_within(i.source, f) for f in FRAMEWORK) and _subsystem(i.target)]


def test_builder_stands_alone() -> None:
    """The array builder imports nothing else of the packages, its front end the builder alone."""
    allowed = {"artlite.array": ("artlite.array",), "artlite.iron": ("artlite.iron", "artlite.array")}
    assert not [i for i in imports() for package, targets in allowed.items()
                if _within(i.source, package) and not any(_within(i.target, t) for t in targets)]


def test_root_without_framework() -> None:
    """``import artlite`` runs neither the operator framework nor the overlay runtime."""
    seen, todo = set(), ["artlite"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        # (importing a module runs its parent packages too)
        todo += [name.rpartition(".")[0]] if "." in name else []
        todo += [i.target for i in imports() if i.source == name and not i.local]
    assert not sorted(m for m in seen if any(_within(m, f) for f in FRAMEWORK))


def test_subsystem_order() -> None:
    assert not [i for i in imports()
                if (a := _subsystem(i.source)) in RANK and (b := _subsystem(i.target)) in RANK and RANK[b] > RANK[a]]


def test_no_cycle_between_subsystems() -> None:
    graph: dict[str, set[str]] = {s: set() for s in SUBSYSTEMS}
    for i in imports():
        if (a := _subsystem(i.source)) and (b := _subsystem(i.target)) and a != b:
            graph[a].add(b)
    graphlib.TopologicalSorter(graph).prepare()  # (CycleError names a cycle's packages)
