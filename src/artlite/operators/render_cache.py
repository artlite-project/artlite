"""The render manifest: compile an operator whose build is cached without rendering it.

``compile()`` / ``compile_all`` must render an operator (``build_spec``: Python and aie.iron) to find its build's
cache key, and for a FusedOperator of many designs that costs seconds even when everything is built (the 27B qwen35
prefill ELFs: 11.7 s). The manifest (``render/<key>.json`` in the toolchain's cache directory, ``artlite.cache``)
maps a key of what a render depends on to the build directory it produced:

- an ArtcOperator: its class (module, qualified name) and constructor arguments (``ArtcOperator.__new__`` records
  them), its clang flags;
- a fused ELF (``FusedOperator``, ``Library``): its operators' keys, the runlist (which operator object, buffer
  names) and what else its render depends on (``render_args``);
- a hash of the artlite and models packages' sources (and of the files defining the classes involved, for classes
  defined outside them, with the user-code files their modules import from) and the Python version. (The toolchain is
  the directory's.)

A hit attaches the build directory (when its artifacts are there: a fused ELF's ``artifacts``) and records a use of
both. An entry also holds its render's identity, the key without the sources' hash (``identity``): the cache's cleaning
takes a build whose every entry has a more recently used one of the same identity for superseded.
Rendered every time (no key): an argument the key cannot describe (a function, an object without plain data, an
array above 16 MB), a method replaced on the instance or on a class by a function from another module (variant
builds, experiments), profiling, a switch that changes what a build gives (``settings.BUILD_SWITCHES``:
``ARTLITE_IGNORE_CACHE``, ``ARTLITE_MEASURE_II``, ``ARTLITE_GENERATE_ASM``; their reports come from a build). Not
seen: a module global changed at runtime (``fused.layout.SEGMENT_BYTES`` is part of the key): a test that monkeypatches one gives its operators or ELF distinct names, so that their keys differ.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import hashlib
import inspect
import json
import os
import sys
import threading
import types
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .. import cache, profiling, settings
from .base import ArtcOperator

if TYPE_CHECKING:
    from .fused.elf import FusedElf

_TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # (the packages' directory)
_PKGS = tuple(os.path.join(_TOP, p) for p in ("artlite", "models"))  # (the packages whose sources a render reads)
_IN_PKGS = tuple(p + os.sep for p in _PKGS)
_MAX_ARRAY = 16 << 20


class _NoKey(Exception):
    """An operator whose render the key cannot describe."""


@functools.cache
def sources() -> str:
    """Hash of the artlite and models packages' sources (Python, kernel headers), as this process first reads them."""
    h = hashlib.sha256()
    for root, dirs, files in (w for p in _PKGS for w in os.walk(p)):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if not name.endswith((".so", ".pyc")):
                path = os.path.join(root, name)
                h.update(os.path.relpath(path, _TOP).encode())
                with open(path, "rb") as f:
                    h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


@functools.cache
def _file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _user_file(x: Any) -> str | None:
    """The source file of a module, class or function outside the artlite and models packages and the installed
    packages (user code: experiments, scripts), else None."""
    try:
        path = os.path.abspath(inspect.getfile(x))
    except (TypeError, OSError):
        return None
    if path.startswith(_IN_PKGS) or not path.endswith(".py") or any(
            path.startswith(os.path.abspath(p) + os.sep) for p in (sys.prefix, sys.base_prefix)):
        return None
    return path


def _class(cls: type, files: set[str]) -> str:
    """A class's name; the file defining it joins the key when it is outside those packages, with the user-code
    files its module imports from (a design rendered by helpers of a sibling module)."""
    try:
        path = os.path.abspath(inspect.getfile(cls))
    except (TypeError, OSError) as e:
        raise _NoKey(f"{cls.__qualname__}: no source file") from e
    if not path.startswith(_IN_PKGS):
        files.add(path)
        module = sys.modules.get(cls.__module__)
        for v in vars(module).values() if module is not None else ():
            if isinstance(v, (types.ModuleType, type, types.FunctionType)) and (f := _user_file(v)) is not None:
                files.add(f)
    return f"{cls.__module__}.{cls.__qualname__}"


def _patched(cls: type) -> bool:
    """A method of the class or its bases replaced by a function of another module."""
    for c in cls.__mro__[:-1]:
        for v in vars(c).values():
            f = v.__func__ if isinstance(v, (staticmethod, classmethod)) else v
            if isinstance(f, types.FunctionType) and f.__module__ != c.__module__:
                return True
    return False


def _describe(x: Any, files: set[str], active: set[int]) -> str:
    """A deterministic description of a constructor argument (raises _NoKey)."""
    if isinstance(x, ArtcOperator):
        k = _op_key(x)
        if k is None:
            raise _NoKey(type(x).__qualname__)
        return f"op:{k}"
    if isinstance(x, enum.Enum):
        return f"{_class(type(x), files)}.{x.name}"
    if x is None or type(x) in (bool, int, float, str, bytes):
        return repr(x)
    if isinstance(x, np.generic):
        return f"np:{x.dtype}:{x.dtype.str}:{x.item()!r}"
    if isinstance(x, np.dtype):
        return f"dtype:{x}:{x.str}"
    if isinstance(x, type):
        return f"type:{x.__module__}.{x.__qualname__}"
    if isinstance(x, types.GenericAlias):
        return f"alias:{x!r}"
    if isinstance(x, np.ndarray):
        if isinstance(x, np.memmap) or x.nbytes > _MAX_ARRAY or x.dtype.hasobject:
            raise _NoKey("array")
        return f"nd:{x.dtype}:{x.dtype.str}:{x.shape}:{hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()}"
    if hasattr(x, "__array__") or hasattr(x, "__dlpack__"):  # (another library's array: no key covers its data)
        raise _NoKey("array-like")
    if id(x) in active:
        raise _NoKey("a cycle")
    active.add(id(x))
    try:
        if isinstance(x, (tuple, list)):
            name = type(x).__name__ if type(x) in (tuple, list) else _class(type(x), files)
            return f"{name}({','.join(_describe(v, files, active) for v in x)})"
        if isinstance(x, dict) and type(x) is dict:
            return "{" + ",".join(f"{_describe(k, files, active)}:{_describe(v, files, active)}" for k, v in x.items()) + "}"
        if isinstance(x, (set, frozenset)):
            return f"set({','.join(sorted(_describe(v, files, active) for v in x))})"
        if dataclasses.is_dataclass(x):
            fields = ",".join(f"{f.name}={_describe(getattr(x, f.name), files, active)}" for f in dataclasses.fields(x))
            return f"{_class(type(x), files)}({fields})"
        if isinstance(x, (types.FunctionType, types.MethodType, types.ModuleType, functools.partial)) or \
                not hasattr(x, "__dict__") or hasattr(type(x), "__slots__"):
            raise _NoKey(type(x).__qualname__)
        return f"{_class(type(x), files)}{_describe(vars(x), files, active)}"
    finally:
        active.discard(id(x))


def _op_key(op: ArtcOperator) -> str | None:
    """The key of an operator's render (memoized: operators do not change after construction), None: no key."""
    if "_render_key" in op.__dict__:
        return op._render_key
    try:
        if _patched(type(op)) or any(isinstance(v, (types.FunctionType, types.MethodType, functools.partial))
                                     for v in vars(op).values()):
            raise _NoKey("a replaced method")
        args, kwargs = op.__dict__.get("_ctor", ((), {}))
        files: set[str] = set()
        desc = (_class(type(op), files), _describe(args, files, set()), _describe(kwargs, files, set()),
                tuple(op.clang_flags))
        key = hashlib.sha256(repr((desc, sorted((p, _file_hash(p)) for p in files))).encode()).hexdigest()[:32]
    except _NoKey:
        key = None
    op._render_key = key
    return key


def _fused_key(f: FusedElf) -> str | None:
    ops = f.operators
    keys = [_op_key(op) for op in ops]
    if None in keys:
        return None
    index = {id(op): i for i, op in enumerate(ops)}
    try:
        desc = (type(f).__name__, f.name, keys, [(index[id(op)], *bufs) for op, *bufs in f.runlist],
                _describe(f.render_args(), set(), set()))
    except _NoKey:
        return None
    return "fused_" + hashlib.sha256(repr(desc).encode()).hexdigest()[:32]


def identity(op: ArtcOperator | FusedElf) -> str | None:
    """The identity of a render: what it is made of without the code that renders it (the key without the sources'
    hash), None: rendered every time."""
    if profiling.get_config() is not None or any(s.get() for s in settings.BUILD_SWITCHES):
        return None
    return _op_key(op) if isinstance(op, ArtcOperator) else _fused_key(op)


def _key(k: str) -> str:
    """The manifest key of a render of identity ``k``."""
    return hashlib.sha256(repr((k, sources(), sys.version_info[:2])).encode()).hexdigest()[:32]


def _path(key: str) -> str:
    return cache.toolchain_dir("render", f"{key}.json")


def lookup(op: ArtcOperator | FusedElf) -> str | None:
    """The build directory of an operator whose render is in the manifest (complete, its artifacts present), else None."""
    k = identity(op)
    if k is None:
        return None
    path = _path(_key(k))
    try:
        with open(path) as f:
            entry = json.load(f)
        work_dir = cache.toolchain_dir(entry["work_dir"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    artifacts = ("main.pdi", "insts.bin") if isinstance(op, ArtcOperator) else op.artifacts
    if not all(os.path.exists(os.path.join(work_dir, n)) for n in artifacts) or \
            os.path.exists(os.path.join(work_dir, cache.IN_PROGRESS)):  # (a rebuild in place: running, or killed)
        return None
    cache.touch(path)
    cache.touch_entry(work_dir)
    return work_dir


class Entry(NamedTuple):
    """An operator's entry without its build directory: what a process that renders it hands to the one that builds it
    (picklable), with the hash of the ``sources`` it rendered from."""

    key: str
    identity: str
    label: str
    sources: str


def entry_of(op: ArtcOperator | FusedElf) -> Entry | None:
    """The entry of an operator, None: rendered every time."""
    k = identity(op)
    if k is None:
        return None
    return Entry(_key(k), k, type(op).__name__ if isinstance(op, ArtcOperator) else op.name, sources())


def store(of: Entry | None, work_dir: str) -> None:
    """Record the build directory of an operator that was rendered and built by this process (its ``entry_of``; None:
    nothing). An entry of other sources (a planning process of another checkout) stays out: its spec was built with this
    process's kernel headers. What cannot be written costs the next compile its render, no more."""
    if of is None or of.sources != sources():
        return
    entry: dict[str, Any] = {"work_dir": os.path.relpath(work_dir, cache.toolchain_dir()), "identity": of.identity,
                             "label": of.label}
    path = _path(of.key)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with contextlib.suppress(OSError):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(entry, f)
        os.replace(tmp, path)
