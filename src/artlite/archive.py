"""The cache's compressed files: one file as a zstd frame, a directory of many small ones as a tar in one frame.

Level 3 with long-distance matching over 128 MB: the cores of a design are near copies of each other, megabytes apart. A
40 MB full ELF takes 2.0 MB (5.4 without the matching; level 19: 2.1, in 7.9 s instead of 0.2), the 27,900
intermediate files of its build, 570 MB, take 3.1 MB. A frame ends with a checksum: damaged data does not decompress.
"""

import io
import os
import sys
import tarfile
from collections.abc import Callable, Collection, Mapping

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

SUFFIX = ".zst"
_C = zstd.CompressionParameter
_OPTIONS: Mapping[int, int] = {_C.compression_level: 3, _C.enable_long_distance_matching: 1, _C.window_log: 27,
                               _C.checksum_flag: 1}
_CHUNK = 4 << 20  # bytes that reach zstd at once


def compress(data: bytes) -> bytes:
    return zstd.compress(data, options=_OPTIONS)


def decompress(data: bytes) -> bytes:
    return zstd.decompress(data)


def write_tree(path: str, top: str, *, skip: Collection[str] = ()) -> None:
    """The files below the directory ``top`` (names and contents; not ``skip``, names in ``top`` itself) into the
    archive ``path``: ``top``'s own files first, then its directories', in order."""
    with zstd.open(path, "wb", options=_OPTIONS) as z, io.BufferedWriter(z, _CHUNK) as out, \
            tarfile.open(fileobj=out, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for where, dirs, files in os.walk(top):
            dirs.sort()
            for name in sorted(files):
                if where == top and name in skip:
                    continue
                file = os.path.join(where, name)
                with open(file, "rb") as f:
                    data = f.read()
                member = tarfile.TarInfo(os.path.relpath(file, top).replace(os.sep, "/"))
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))


def read_tree(path: str, dest: str, *, wanted: Callable[[str], bool] = lambda name: True, top_only: bool = False) -> None:
    """The files of the archive ``path`` whose name (``/`` between its parts) is ``wanted``, into the directory
    ``dest``; ``top_only``: only those of the packed directory itself (the first ones: the rest is not read)."""
    with zstd.open(path, "rb") as z, io.BufferedReader(z, _CHUNK) as data, tarfile.open(fileobj=data, mode="r:") as tar:
        for member in tar:
            if top_only and "/" in member.name:
                break
            if wanted(member.name):
                tar.extract(member, dest, filter="data")
