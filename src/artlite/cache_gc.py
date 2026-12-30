"""The cleaning of the cache directory (``cache``; ``artlite-cache clean``) and the packing of its builds' intermediate
files.

A cleaning removes entries by the rules of a ``Policy`` (``select``): superseded (an older version of a design whose
identity was built again since, ``_superseded``; a directory of another ``cache.FORMAT``) or unused for a while, builds
that failed a week ago, of other toolchains, the least recently used above a size; always the trash, and what killed
writers and builds left an hour ago. It also packs what a build's compile left plain an hour ago (``Build.pack``) and
drops the assembly a switch wrote a day ago (``Build.asm``). A process that used the cache starts the automatic
cleaning at its exit, at most once an hour per cache (``note_use``: a detached child at the lowest priority,
``ARTLITE_CACHE_GC`` its policy, ``common/gc.json`` its last run): not only one that built something, or the plain files
of the last build before a long pause would stay. What a cleaning may touch is the table ``KINDS``,
and nothing else:

- at the root, only ``tc-<id>`` and ``common`` directories with Artlite's tag;
- below an owned directory, only names that match a kind's components (whole-name regular expressions);
- never a link: a link named like an entry is skipped, a link inside a removed entry is unlinked, not followed; nor an
  entry on another filesystem than its directory;
- an entry with a writer's lock (a build) only when the lock is free, taken without waiting; the entry is renamed into
  its owned directory's ``trash/`` under the lock, then deleted (an interrupted cleaning leaves only trash). A full disk
  has no room for a ``trash/``: files and builds are then deleted where they are, until there is.
"""

import atexit
import contextlib
import errno
import functools
import itertools
import json
import os
import re
import stat
import subprocess
import sys
import time
from collections.abc import Collection, Generator
from dataclasses import dataclass, field

from . import cache, portable, settings
from .build_dir import Build, BuildKind, State
from .cache import (
    COMMON,
    ENTRY_JSON,
    MARKER,
    TC_PREFIX,
    TOOLCHAIN_JSON,
    common,
    delete,
    is_tag,
    toolchain_id,
    write_json,
)

_H = "[0-9a-f]"
DAY = 86400.0
HOUR = 3600.0
TEMP_S = HOUR  # a leftover of a killed writer (or build, a free lock) older than this is removed
ASM_S = DAY  # a build's ``asm/`` older than this is removed
RECENT_S = 3600.0  # the size rule never removes an entry used this recently


@dataclass(frozen=True)
class Kind:
    """A kind of entry. ``where``: ``tc`` (a toolchain's directory) or ``common``; ``parts``: its path's components
    below that directory (regular expressions that match whole names); ``directory``: whether the entry is a directory
    (None: either); ``stamp``: the file in a directory entry whose modification time is its last use (None: the
    entry's own); ``lock``: the lock file its writer holds, a path below the same directory (``{name}``: the entry's
    name, ``{stem}``: its name up to the first dot); ``role``: ``entry`` (the rules decide), ``state`` (only ``all``
    removes it), ``temp`` (a killed writer's leftover or a lock file: removed ``TEMP_S`` after its last change) or
    ``trash`` (removed by every cleaning)."""

    name: str
    where: str
    parts: tuple[str, ...]
    directory: bool | None = False
    stamp: str | None = None
    lock: str | None = None
    role: str = "entry"


KINDS = (
    # a toolchain's directory
    Kind("rtc", "tc", (rf"rtc_{_H}{{16}}",), True, ENTRY_JSON, "locks/{name}.lock"),
    Kind("fused", "tc", (rf"fused_{_H}{{16}}",), True, ENTRY_JSON, "locks/{name}.lock"),
    Kind("pch", "tc", ("pch", rf"{_H}{{16}}\.pch"), lock="locks/pch_{stem}.lock"),
    Kind("render", "tc", ("render", rf"{_H}{{32}}\.json")),
    Kind("vision", "tc", ("vision", r"[a-z0-9_]+", rf"{_H}{{12}}", rf"{_H}{{16}}"), True, ENTRY_JSON),
    Kind("ledger", "tc", ("ledger", rf"(tu|cores_rtc|cores_fused)_{_H}{{16}}\.json")),
    Kind("variant_search", "tc", ("variant_search", rf"{_H}{{12}}"), True),
    Kind("hangs", "tc", ("hangs", r"\d{8}-\d{6}-\d+\.npz")),
    Kind("temp", "tc", ("tmp", rf"(rtc|fused)_{_H}{{16}}\.\w+"), True, role="temp"),
    Kind("temp", "tc", ("pch", rf"{_H}{{16}}\.tmp\.pch"), role="temp"),
    Kind("temp", "tc", ("render", rf"{_H}{{32}}\.json\.\d+\.\d+\.tmp"), role="temp"),
    Kind("temp", "tc", ("vision", r"[a-z0-9_]+", rf"{_H}{{12}}", rf"{_H}{{16}}\.\d+"), True, role="temp"),
    Kind("temp", "tc", ("ledger", r"\w+\.json\.\d+\.tmp"), role="temp"),
    Kind("temp", "tc", ("ledger", "work", rf"{_H}{{16}}\.\w+"), True, role="temp"),
    Kind("temp", "tc", ("hangs", r"\d{8}-\d{6}-\d+\.npz\.tmp"), role="temp"),
    Kind("temp", "tc", (r"(CACHEDIR\.TAG|toolchain\.json)\.\d+\.\d+\.tmp",), role="temp"),
    Kind("lock", "tc", ("locks", r"[\w.-]+\.lock"), lock="locks/{name}", role="temp"),
    Kind("trash", "tc", ("trash", r".+"), None, role="trash"),
    # common
    Kind("kmath", "common", ("kmath", rf"\w+_{_H}{{16}}\.npy")),
    Kind("goldens", "common", ("goldens", rf"\w+_{_H}{{16}}")),
    Kind("ui", "common", ("ui", r"(?!tmp)[\w.-]+"), True, "index.html"),
    Kind("skeletons", "common", ("skeletons", rf"{_H}{{16}}"), True, ENTRY_JSON),
    Kind("pace", "common", ("pace.json",), role="state"),
    Kind("server", "common", ("server", "models.json"), role="state"),
    Kind("temp", "common", ("kmath", rf"\w+_{_H}{{16}}\.npy\.\d+\.npy"), role="temp"),
    Kind("temp", "common", ("goldens", rf"\w+_{_H}{{16}}\.\d+\.tmp"), role="temp"),
    Kind("temp", "common", ("ui", r"tmp\w{8}"), True, role="temp"),
    Kind("temp", "common", ("skeletons", r"tmp\w{8}"), True, role="temp"),
    Kind("temp", "common", ("server", r"\.models\.\w+"), role="temp"),
    Kind("temp", "common", (r"(pace\.json\.\d+|(CACHEDIR\.TAG|gc\.json)\.\d+\.\d+\.tmp)",), role="temp"),
    Kind("trash", "common", ("trash", r".+"), None, role="trash"),
)
_STRUCTURE = {"tc": (MARKER, TOOLCHAIN_JSON), "common": (MARKER, "gc.json", "gc.lock")}
# (directories below an owned one that a cleaning removes once empty, deepest first)
_DIRS = {"tc": ("pch", "render", "vision/*/*", "vision/*", "vision", "ledger/work", "ledger", "variant_search",
                "hangs", "locks", "tmp", "trash"),
         "common": ("kmath", "goldens", "ui", "skeletons", "server", "trash")}


@dataclass
class Owned:
    """An owned directory: ``where`` (``tc``, ``common``), its toolchain's versions and last use (``tc``)."""

    path: str
    where: str
    versions: dict = field(default_factory=dict)
    used: float = 0.0

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


@dataclass
class Entry:
    """An entry of the cache: its kind, path, its owned directory and its last use."""

    kind: Kind
    path: str
    base: str
    used: float
    _size: int | None = None

    @property
    def size(self) -> int:
        if self._size is None:
            self._size = cache.disk_usage(self.path)
        return self._size

    @property
    def lock_path(self) -> str | None:
        if self.kind.lock is None:
            return None
        name = os.path.basename(self.path)
        return os.path.join(self.base, self.kind.lock.format(name=name, stem=name.split(".", 1)[0]))

    @property
    def is_build(self) -> bool:
        return self.kind.name in tuple(BuildKind)

    @functools.cached_property
    def unfinished(self) -> State | None:
        """What a build that is not usable is: ``failed``, or ``building`` (running, killed, or without its outputs)."""
        if not self.is_build or Build(self.path).done:
            return None
        return State.FAILED if Build(self.path).info().get("state") == State.FAILED else State.BUILDING

    def info(self) -> dict:
        """What a directory entry's ``entry.json`` or a manifest says about it ({}: nothing)."""
        path = os.path.join(self.path, ENTRY_JSON) if self.kind.stamp == ENTRY_JSON else \
            self.path if self.kind.name == "render" else None
        if path is None:
            return {}
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}


@dataclass
class Scan:
    """What a cache holds: its owned directories and entries, what was skipped (links, other filesystems, directories
    without Artlite's tag: path and why) and the names in owned directories no kind matches."""

    root: str
    owned: list[Owned] = field(default_factory=list)
    entries: list[Entry] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def _mtime(path: str) -> float | None:
    try:
        return os.lstat(path).st_mtime
    except OSError:
        return None


def _is_link(e: os.DirEntry) -> bool:
    return e.is_symlink() or e.is_junction()


def _walk(base: str, kind: Kind, scan: Scan, *, dev: int, parts: tuple[str, ...] | None = None,
          top: str | None = None) -> None:
    """The entries of ``kind`` below ``base`` (``parts``: the components left, ``top``: the directory scanned)."""
    parts = kind.parts if parts is None else parts
    top = base if top is None else top
    pattern = re.compile(parts[0])
    try:
        it = os.scandir(top)
    except OSError:
        return
    with it:
        for e in it:
            if not pattern.fullmatch(e.name):
                continue
            if _is_link(e):
                scan.skipped.append((e.path, "a link"))
                continue
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            if st.st_dev != dev:
                scan.skipped.append((e.path, "another filesystem"))
                continue
            is_dir = stat.S_ISDIR(st.st_mode)
            if len(parts) > 1:
                if is_dir:
                    _walk(base, kind, scan, dev=dev, parts=parts[1:], top=e.path)
                continue
            if kind.directory is not None and is_dir != kind.directory:
                continue
            used = _mtime(os.path.join(e.path, kind.stamp)) if kind.stamp else None
            scan.entries.append(Entry(kind, e.path, base, used if used is not None else st.st_mtime))


def scan() -> Scan:
    """The owned directories and entries of the cache at ``ROOT``, links never followed."""
    root = cache.ROOT
    out = Scan(root)
    try:
        dev = os.lstat(root).st_dev
        names = list(os.scandir(root))
    except OSError:
        return out
    for e in names:
        where = "tc" if re.fullmatch(rf"{TC_PREFIX}{_H}{{12}}", e.name) else "common" if e.name == COMMON else None
        if where is None:
            continue
        if _is_link(e) or not e.is_dir(follow_symlinks=False):
            out.skipped.append((e.path, "a link" if _is_link(e) else "not a directory"))
        elif e.stat(follow_symlinks=False).st_dev != dev:
            out.skipped.append((e.path, "another filesystem"))
        elif not is_tag(os.path.join(e.path, MARKER)):
            out.skipped.append((e.path, f"no {MARKER} of Artlite's"))
        else:
            owned = Owned(e.path, where)
            if where == "tc":
                with contextlib.suppress(OSError, ValueError), open(os.path.join(e.path, TOOLCHAIN_JSON)) as f:
                    owned.versions = json.load(f)
                owned.used = _mtime(os.path.join(e.path, TOOLCHAIN_JSON)) or 0.0
            out.owned.append(owned)
    for owned in out.owned:
        kinds = [k for k in KINDS if k.where == owned.where]
        for kind in kinds:
            _walk(owned.path, kind, out, dev=dev)
        firsts = [re.compile(k.parts[0]) for k in kinds]
        with contextlib.suppress(OSError):
            out.unknown += sorted(os.path.join(owned.path, n) for n in os.listdir(owned.path)
                                  if n not in _STRUCTURE[owned.where] and not any(p.fullmatch(n) for p in firsts))
    return out


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": DAY, "w": 7 * DAY}
_SIZES = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}


def parse_duration(text: str) -> float | None:
    """Seconds of ``30m``, ``12h``, ``1d``, ``2w`` (a bare number: seconds), None for ``off``."""
    text = text.strip().lower()
    if text in ("off", "never", "none"):
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhdw]?)", text)
    if m is None:
        raise ValueError(f"{text!r}: expected a duration such as 30m, 12h, 1d, 2w, or off")
    return float(m[1]) * _UNITS[m[2] or "s"]


def parse_size(text: str) -> int | None:
    """Bytes of ``500M``, ``30G`` (binary units; a bare number: bytes), None for ``off``."""
    text = text.strip().lower()
    if text in ("off", "none"):
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([kmgt]?)(i?b)?", text)
    if m is None:
        raise ValueError(f"{text!r}: expected a size such as 500M, 30G, or off")
    return int(float(m[1]) * _SIZES[m[2]])


@dataclass(frozen=True)
class Policy:
    """What a cleaning removes besides trash and leftovers: superseded entries, and directories of another format, not
    used for ``superseded`` seconds, builds that ``failed`` that long ago, entries unused for ``unused`` seconds, the other
    toolchains' directories (``other_toolchains``), the least recently used entries while the cache is above ``size``
    bytes, or everything Artlite owns (``all``).
    Files of a compile that are plain for ``pack`` seconds are packed (``pack``). A None rule is off.
    ``interval``: how often a process that used the cache starts the automatic cleaning (None: never)."""

    superseded: float | None = DAY
    unused: float | None = 30 * DAY
    failed: float | None = 7 * DAY
    pack: float | None = HOUR
    size: int | None = None
    interval: float | None = HOUR
    other_toolchains: bool = False
    all: bool = False

    def describe(self) -> str:
        def d(x: float | None) -> str:
            if x is None:
                return "off"
            for unit, n in (("w", 7 * DAY), ("d", DAY), ("h", HOUR), ("m", 60)):
                if x >= n and x % n == 0:
                    return f"{int(x // n)}{unit}"
            return f"{x:g}s"
        parts = [f"{name}={d(getattr(self, name))}" for name in ("superseded", "unused", "failed", "pack")]
        if self.size is not None:
            parts.append(f"size={self.size >> 20}M")
        return ",".join(parts)


_RULES = ("superseded", "unused", "failed", "pack", "interval")


def parse_policy(text: str) -> Policy | None:
    """The automatic cleaning's policy of an ``ARTLITE_CACHE_GC`` value: ``auto`` (``Policy``'s defaults), ``off``
    (None), or rules that replace some defaults (``superseded=4h,size=30G``)."""
    text = text.strip().lower()
    if text == "off":
        return None
    fields: dict = {}
    for part in [] if text in ("", "auto") else text.split(","):
        name, _, value = (x.strip() for x in part.partition("="))
        if name in _RULES:
            fields[name] = parse_duration(value)
        elif name == "size":
            fields[name] = parse_size(value)
        else:
            raise ValueError(f"{settings.CACHE_GC.name}: {part!r} is not <rule>=<value> ({', '.join(_RULES)}, size)")
    return Policy(**fields)


def policy() -> Policy:
    """The policy ``ARTLITE_CACHE_GC`` sets (``off``: the defaults, with no automatic cleaning)."""
    return parse_policy(settings.CACHE_GC.get()) or Policy(interval=None)


def _superseded(found: Scan, after: float, now: float) -> dict[str, str]:
    """The superseded entries (path -> reason) not used for ``after`` seconds. Per identity of a render (the manifest's
    ``identity``: its key without the sources' hash, the toolchain left out), the most recently used manifest wins; a
    build that manifests name, none of them a winner, is superseded, as are the losing manifests themselves, and
    manifests whose build is gone. A precompiled header not used for that long is too: one rebuilds in 2 s."""
    out: dict[str, str] = {}
    manifests: list[tuple[Entry, str, str]] = []
    for m in found.entries:
        if m.kind.name == "render" and m.kind.where == "tc":
            info = m.info()
            identity, work = info.get("identity"), info.get("build")
            if isinstance(identity, str) and isinstance(work, str):
                manifests.append((m, identity, os.path.join(m.base, work)))
    winners: dict[str, Entry] = {}
    for m, identity, _ in manifests:
        if identity not in winners or m.used > winners[identity].used:
            winners[identity] = m
    named, won = set(), set()
    for m, identity, target in manifests:
        named.add(target)
        if winners[identity] is m:
            won.add(target)
            if not os.path.isdir(target) and m.used < now - TEMP_S:
                out[m.path] = "dangling"
        elif m.used < now - after:
            out[m.path] = "superseded"
    for e in found.entries:
        if e.kind.where != "tc" or e.used >= now - after:
            continue
        if (e.is_build and e.path in named and e.path not in won) or e.kind.name == "pch":
            out[e.path] = "superseded"
    return out


def select(found: Scan, policy: Policy, *, now: float | None = None) -> list[tuple[Entry, str]]:
    """The entries a cleaning with ``policy`` removes, each with its reason, in removal order."""
    now = time.time() if now is None else now
    current = TC_PREFIX + toolchain_id()
    superseded = _superseded(found, policy.superseded, now) if policy.superseded is not None else {}
    old = {o.path for o in found.owned if o.where == "tc" and o.versions.get("format") != cache.FORMAT
           and policy.superseded is not None and o.used < now - policy.superseded}
    out: dict[str, tuple[Entry, str]] = {}
    keep: list[Entry] = []
    for e in found.entries:
        role = e.kind.role
        tc = os.path.basename(e.base) if e.kind.where == "tc" else None
        if policy.all:
            out[e.path] = (e, "all")
        elif role == "trash":
            out[e.path] = (e, "trash")
        elif role == "temp" and e.used < now - TEMP_S:
            out[e.path] = (e, "leftover")
        elif e.base in old:
            out[e.path] = (e, "old format")
        elif e.unfinished is State.BUILDING and e.used < now - TEMP_S:
            out[e.path] = (e, "interrupted build")
        elif e.unfinished is State.FAILED and policy.failed is not None and e.used < now - policy.failed:
            out[e.path] = (e, "failed build")
        elif role in ("state", "temp"):
            continue
        elif policy.other_toolchains and tc is not None and tc != current:
            out[e.path] = (e, "other toolchain")
        elif e.path in superseded:
            out[e.path] = (e, superseded[e.path])
        elif policy.unused is not None and e.used < now - policy.unused:
            out[e.path] = (e, "unused")
        else:
            keep.append(e)
    if policy.size is not None:
        total = sum(e.size for e in found.entries if e.path not in out)
        for e in sorted(keep, key=lambda e: e.used):
            if total <= policy.size:
                break
            if e.used < now - RECENT_S:
                out[e.path] = (e, "size")
                total -= e.size
    return sorted(out.values(), key=lambda x: (x[0].kind.role != "trash", x[0].used))


@dataclass
class Report:
    """What a cleaning did: entries and bytes removed per reason, the entries left (path, why), errors."""

    removed: dict[str, list[int]] = field(default_factory=dict)  # reason -> [entries, bytes]
    packed: list[int] = field(default_factory=lambda: [0, 0])  # [entries, bytes freed]
    left: list[tuple[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    when: float = 0.0

    @property
    def entries(self) -> int:
        return sum(n for n, _ in self.removed.values())

    @property
    def bytes(self) -> int:
        return sum(b for _, b in self.removed.values())

    def to_json(self) -> dict:
        return {"when": self.when, "removed": self.removed, "packed": self.packed, "left": len(self.left),
                "errors": self.errors[:20]}


_counter = itertools.count()


def _to_trash(e: Entry) -> str:
    """Rename an entry into its owned directory's trash; its path there."""
    trash = os.path.join(e.base, "trash")
    os.makedirs(trash, exist_ok=True)
    dest = os.path.join(trash, f"{os.path.basename(e.path)}.{os.getpid()}.{next(_counter)}")
    os.rename(e.path, dest)
    return dest


def _remove(e: Entry, report: Report) -> bool:
    """Remove an entry: under its writer's lock (held by a build: left), renamed into its owned directory's trash, then
    deleted; without room for that, a file, or a build under its lock (one that lost outputs is built again), where it
    is."""
    lock = e.lock_path
    if not os.path.lexists(e.path):
        return False
    try:
        if lock is not None:
            os.makedirs(os.path.dirname(lock), exist_ok=True)
        with portable.file_lock(lock, wait=False) if lock else contextlib.nullcontext(True) as held:
            if not held:
                report.left.append((e.path, "in use"))
                return False
            if os.path.islink(e.path) or not os.path.lexists(e.path):
                return False
            dest = e.path
            if e.kind.role != "trash":
                try:
                    dest = _to_trash(e)
                except OSError as exc:
                    if exc.errno != errno.ENOSPC or not (lock or os.path.isfile(e.path)):
                        raise
            if dest == e.path:
                delete(dest, report.errors)
            if lock is not None and lock != e.path:
                with contextlib.suppress(OSError):
                    os.remove(lock)
    except OSError as exc:  # (Windows: a file in it is open; no room for its lock)
        report.left.append((e.path, str(exc)))
        return False
    if dest != e.path:
        delete(dest, report.errors)
    return True


def _tidy(found: Scan, policy: Policy) -> None:
    """Remove the directories a cleaning emptied (never the root, never a link), and owned directories with nothing
    left: another toolchain's once unused for ``TEMP_S``, any with ``all``."""
    current = TC_PREFIX + toolchain_id()
    for o in found.owned:
        for rel in _DIRS[o.where]:
            for path in _matching(o.path, rel):
                with contextlib.suppress(OSError):
                    os.rmdir(path)
    now = time.time()
    for o in found.owned:
        if not (policy.all or (o.where == "tc" and o.name != current and o.used < now - TEMP_S)):
            continue
        try:
            names = set(os.listdir(o.path))
        except OSError:
            continue
        if names <= set(_STRUCTURE[o.where]):
            for n in sorted(names, key=lambda n: n == MARKER):  # (the tag last)
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(o.path, n))
            with contextlib.suppress(OSError):
                os.rmdir(o.path)


def _matching(base: str, rel: str) -> list[str]:
    """The real directories below ``base`` whose path matches ``rel`` (``*``: any name)."""
    out = [base]
    for part in rel.split("/"):
        nxt = []
        for top in out:
            with contextlib.suppress(OSError), os.scandir(top) as it:
                nxt += [e.path for e in it if part in ("*", e.name) and not _is_link(e)
                        and e.is_dir(follow_symlinks=False)]
        out = nxt
    return out


@contextlib.contextmanager
def _clean_lock(wait: bool) -> Generator[bool]:
    with portable.file_lock(common("gc.lock"), wait=wait) as held:
        yield held


def _clean(policy: Policy, *, dry_run: bool) -> Report:
    report = Report(when=time.time())
    found = scan()
    report.skipped = found.skipped
    gone = set()
    for e, reason in select(found, policy, now=report.when):
        size = e.size
        if dry_run or _remove(e, report):
            gone.add(e.path)
            n = report.removed.setdefault(reason, [0, 0])
            n[0] += 1
            n[1] += size
    _drop_assembly(found, report, dry_run=dry_run, skip=gone)
    if policy.pack is not None:
        _pack(found, policy.pack, report, dry_run=dry_run, skip=gone)
    if not dry_run:
        _tidy(found, policy)
    return report


def _drop_assembly(found: Scan, report: Report, *, dry_run: bool, skip: Collection[str]) -> None:
    """Remove the builds' ``asm/`` of a day ago: a report somebody has read, which the switch writes again."""
    for e in found.entries:
        build = Build(e.path)
        written = _mtime(build.asm) if e.is_build and e.path not in skip else None
        if written is None or written >= report.when - ASM_S:
            continue
        n = report.removed.setdefault("assembly", [0, 0])
        n[0] += 1
        n[1] += cache.disk_usage(build.asm)
        if not dry_run:
            delete(build.asm, report.errors)


def _pack(found: Scan, after: float, report: Report, *, dry_run: bool, skip: Collection[str] = ()) -> None:
    """Pack the files that a compile, or an ``unpack``, left plain ``after`` seconds ago (not those of ``skip``, nor of a
    build whose lock is held)."""
    for e in found.entries:
        build = Build(e.path)
        plain = _mtime(build.temps) if e.is_build and e.path not in skip else None
        if plain is None or plain > report.when - after:
            continue
        size = cache.disk_usage(build.temps)
        try:
            packed = dry_run or build.pack(wait=False)
        except OSError as exc:
            report.errors.append(f"{e.path}: {exc}")
            continue
        if packed:
            report.packed[0] += 1
            report.packed[1] += size if dry_run else size - cache.disk_usage(build.packed_temps)


def pack_all(after: float, *, dry_run: bool = False) -> Report:
    """Pack the files of compiles that are plain for ``after`` seconds (``dry_run``: only count them)."""
    report = Report(when=time.time())
    _pack(scan(), after, report, dry_run=dry_run)
    return report


def clean(policy: Policy, *, dry_run: bool = False, wait: bool = True) -> Report | None:
    """Clean the cache with ``policy`` (``dry_run``: only report what would go, changing nothing). One cleaning at a
    time: None when another one runs and ``wait`` is false."""
    if dry_run:
        return _clean(policy, dry_run=True)
    with _clean_lock(wait) as held:
        return _clean(policy, dry_run=False) if held else None


# ---------------------------------------------------------------------------
# The automatic cleaning
# ---------------------------------------------------------------------------

_noted = False


def last_auto() -> dict:
    """The automatic cleaning's last run (``common/gc.json``: when, what it removed, errors; {}: none)."""
    try:
        with open(os.path.join(cache.ROOT, COMMON, "gc.json")) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _due(p: Policy, now: float) -> bool:
    when = last_auto().get("when", 0.0)
    return p.interval is not None and (not isinstance(when, (int, float)) or now - when >= p.interval)


def note_use() -> None:
    """This process used the cache: at its exit it starts the automatic cleaning when it is due."""
    global _noted
    if not _noted:
        _noted = True
        atexit.register(_start_auto)


def _start_auto() -> None:
    """Start the automatic cleaning in a detached child at the lowest priority, when it is due: the exiting process
    (which may hold an NPU context) does not wait, and no cleaning runs inside an NPU job's process."""
    with contextlib.suppress(OSError, ValueError):  # (a bad ARTLITE_CACHE_GC, a failed start: no cleaning, no failure)
        if not _due(policy(), time.time()):
            return
        options: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if portable.WINDOWS:
            options["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                                        | subprocess.IDLE_PRIORITY_CLASS)
        else:
            options["start_new_session"] = True
        subprocess.Popen([sys.executable, "-c", "from artlite import cache_gc; cache_gc.run_auto()"],
                         env={**os.environ, settings.CACHE_DIR.name: cache.ROOT}, **options)


def auto() -> Report | None:
    """The automatic cleaning: once per ``interval`` and cache, with the policy of ``ARTLITE_CACHE_GC``; its result
    in ``common/gc.json``. None: not due, or another cleaning runs."""
    p = policy()
    with _clean_lock(wait=False) as held:
        if not held or not _due(p, time.time()):
            return None
        report = _clean(p, dry_run=False)
        write_json(common("gc.json"), report.to_json())
    return report


def run_auto() -> None:
    """The automatic cleaning's child process (``_start_auto``), at the lowest priority."""
    if hasattr(os, "nice"):
        os.nice(19)
    auto()
