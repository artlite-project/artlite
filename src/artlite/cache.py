"""The cache directory (``ARTLITE_CACHE_DIR``, default ``~/.cache/artlite``): its layout and the last use of its entries.
What a build's directory holds: ``build_dir``; the cleaning: ``cache_gc``.

The root may be shared with other files, because a user may point the variable at any directory. So Artlite writes only
two kinds of directories there, and marks each with a ``CACHEDIR.TAG`` that carries Artlite's line (``owned``):

- ``tc-<id>/`` holds what one toolchain built: builds (``rtc_<key>/``, ``fused_<key>/``), precompiled headers
  (``pch/``), the render manifest (``render/``), the vision networks' states (``vision/``), the build locks (``locks/``),
  the tools' caches (``ledger/``, ``variant_search/``), the array states of the last hangs (``hangs/``:
  ``coredump.save``, read with the builds they name) and temporary directories (``tmp/``: ``Build.scratch``). ``<id>``
  is a hash of the llvm-aie and mlir-aie wheels' contents (their ``RECORD`` files, ``toolchain_id``) and of the
  builds' ``FORMAT``: a reinstall of the same wheels, or another venv with them, finds the same directory, and a
  locally built wheel with the same version string gets another one. The keys inside are
  content-only (no tool modification times, no absolute paths: ``operators.build``), so a moved cache keeps them.
- ``common/`` holds what no toolchain builds: math fits (``kmath/``), the goldens' tools, the server's model index and
  web UI, the pace calibration, the tests' model skeletons as model files (``skeletons/``), the locks of the machine's
  CPUs (``cpus/``: ``admission.cpus``).

The tag never goes at the root: tar ``--exclude-caches``, borg and restic skip a directory that has one, which must
not happen to a user's directory that holds the cache too.

The last use of an entry is its modification time (``touch``), because the filesystem may keep no access times
(``noatime``). A directory entry (a build, a vision state) is stamped through its ``entry.json`` (``write_entry``):
the directory's own time changes whenever files are created or deleted in it.
"""

import contextlib
import functools
import hashlib
import json
import os
import shutil
import stat
import threading
import time
from collections.abc import Generator
from importlib import metadata

from . import portable, settings

ROOT = settings.CACHE_DIR.get()

MARKER = "CACHEDIR.TAG"
_SIGNATURE = "Signature: 8a477f597d28d172789f06886806bc55"  # (https://bford.info/cachedir/)
_LINE = "# Artlite cache: artlite-cache manages this directory."
TAG = f"{_SIGNATURE}\n{_LINE}\n# For information about cache directory tags, see https://bford.info/cachedir/\n"
TOOLCHAIN_JSON = "toolchain.json"
ENTRY_JSON = "entry.json"
COMMON = "common"
TC_PREFIX = "tc-"
WHEELS = ("llvm_aie", "mlir_aie")  # (the toolchain: Peano and aiecc)
FORMAT = 2  # of what a toolchain's directory holds (``build_dir``): another one's builds are not read, but cleaned away
TOUCH_S = 600  # a last use is recorded at most this often per entry


def record_files(record: str) -> list[str]:
    """The lines of a wheel's ``RECORD`` that name its package's own files with their hashes: not the entry scripts
    in ``../bin`` (their shebang names the venv), nor the dist-info (its INSTALLER, REQUESTED and direct_url.json
    describe the install), nor files an installer added without a hash (bytecode)."""
    return sorted(line for line in record.splitlines()
                  if ",sha256=" in line and not line.startswith("..") and ".dist-info/" not in line.split(",", 1)[0])


def version(name: str) -> str | None:
    """The version of an installed distribution (None: not installed)."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


@functools.cache
def toolchain() -> tuple[str, dict[str, str | None]]:
    """The id of the toolchain's directory (the wheels, and the builds' ``FORMAT``) and the wheels' versions."""
    h = hashlib.sha256(f"format {FORMAT}\n".encode())
    versions: dict[str, str | None] = {}
    for name in WHEELS:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
            h.update(f"{name} -\n".encode())
            continue
        versions[name] = dist.version
        h.update(f"{name} {dist.version}\n".encode())
        lines = record_files(dist.read_text("RECORD") or "")
        if lines:
            h.update("\n".join(lines).encode())
        else:  # (no wheel metadata: the tools' modification times, as a reinstall changes them)
            from .operators import toolchain
            h.update(repr((os.path.getmtime(toolchain.clangpp()), os.path.getmtime(toolchain.aiecc()))).encode())
    return h.hexdigest()[:12], versions


def toolchain_id() -> str:
    """The id of this process's toolchain: a hash of the llvm-aie and mlir-aie wheels' versions and files."""
    return toolchain()[0]


def is_tag(path: str) -> bool:
    """Whether ``path`` is a regular file (not a link) with Artlite's cache directory tag."""
    try:
        if not os.path.isfile(path) or os.path.islink(path):
            return False
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(1024)
    except OSError:
        return False
    return head.startswith(_SIGNATURE) and _LINE in head


def _own(path: str, info: dict | None = None) -> None:
    """Create the owned directory ``path`` with its tag (and ``info`` as its ``toolchain.json``) unless it has one."""
    tag = os.path.join(path, MARKER)
    if os.path.isfile(tag):
        return
    os.makedirs(path, exist_ok=True)
    if info is not None and not os.path.exists(os.path.join(path, TOOLCHAIN_JSON)):
        write_json(os.path.join(path, TOOLCHAIN_JSON), info)
    write_text(tag, TAG)


def toolchain_dir(*parts: str) -> str:
    """The path ``parts`` in this toolchain's directory (created, with its tag, on first use)."""
    tc_id, versions = toolchain()
    path = os.path.join(ROOT, TC_PREFIX + tc_id)
    _own(path, {**versions, "format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    touch(os.path.join(path, TOOLCHAIN_JSON))
    return os.path.join(path, *parts)


def common(*parts: str) -> str:
    """The path ``parts`` in the directory of what no toolchain builds (created, with its tag, on first use)."""
    path = os.path.join(ROOT, COMMON)
    _own(path)
    return os.path.join(path, *parts)


def touch(path: str) -> None:
    """Record a use of the entry ``path`` (a file: an entry, or a directory entry's ``entry.json``): its modification
    time, at most every ``TOUCH_S`` seconds. A missing or read-only file is left as it is."""
    now = time.time()
    with contextlib.suppress(OSError):
        if os.stat(path).st_mtime < now - TOUCH_S:
            os.utime(path, (now, now))


def write_entry(directory: str, kind: str, label: str) -> None:
    """The ``entry.json`` of a directory entry that is no build: what it is (kind, label) and, by its modification time,
    its last use."""
    write_json(os.path.join(directory, ENTRY_JSON),
                {"kind": kind, "label": label, "created": time.strftime("%Y-%m-%dT%H:%M:%S")})


def touch_entry(directory: str) -> None:
    """Record a use of a directory entry (``write_entry``)."""
    touch(os.path.join(directory, ENTRY_JSON))


@contextlib.contextmanager
def lock(name: str) -> Generator[None]:
    """The build lock ``name`` of this toolchain's directory (``locks/<name>.lock``), held meanwhile."""
    path = toolchain_dir("locks", f"{name}.lock")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with portable.file_lock(path):
        yield


def write_text(path: str, text: str) -> None:
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"  # (the build pool's threads may write one tag at once)
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def write_json(path: str, data: dict) -> None:
    write_text(path, json.dumps(data))


def _usage(st: os.stat_result) -> int:
    return st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size


def disk_usage(path: str) -> int:
    """The bytes ``path`` takes on disk, links not followed."""
    try:
        st = os.lstat(path)
    except OSError:
        return 0
    total = _usage(st)
    if stat.S_ISDIR(st.st_mode):
        for top, dirs, files in os.walk(path):
            for name in dirs + files:
                with contextlib.suppress(OSError):
                    total += _usage(os.lstat(os.path.join(top, name)))
    return total


def delete(path: str, errors: list[str]) -> None:
    """Delete an entry, or a file or directory of one (links inside unlinked, never followed); what fails goes into
    ``errors``."""
    def failed(fn: object, p: str, exc: BaseException) -> None:
        errors.append(f"{p}: {exc}")
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, onexc=failed)
        else:
            os.remove(path)
    except OSError as exc:
        errors.append(f"{path}: {exc}")


def discard(path: str) -> None:
    """Remove a cache entry its owner replaces (a vision state's older entries, a failed UI download): never a link,
    nothing outside the cache's root."""
    real_root = os.path.join(os.path.realpath(ROOT), "")
    if os.path.islink(path) or not os.path.realpath(path).startswith(real_root):
        return
    errors: list[str] = []
    if os.path.lexists(path):
        delete(path, errors)
