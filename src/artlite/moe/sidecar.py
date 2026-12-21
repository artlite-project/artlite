"""The MoE expert sidecar's format and its runtime read path. The offline builder is ``models.moe_sidecar``: it
imports the format's definitions (``MAGIC``, ``VERSION``, ``ALIGN``, ``SlotLayout``, ``layout_of_image``,
``manifest_digest``, ``load_manifest``, ``check_model_files``) from here, so the format lives in one place while
``artlite`` never imports ``models``.

A manifest is refused at load unless it is the layout of the image at hand: the same MoE layers, per layer the same
slots, ``run_bytes`` and slab regions (name, offset, stride, bytes), the same expert count; and (with the GGUF) the
same model files as the manifest records (names in order, sizes, mtimes in ns, inodes), as many as the GGUF's shards.
Every entry must lie inside the sidecar file and have its layer's ``run_bytes``. A missing file or a bad manifest
raises at load (no partial fallback: rebuild the sidecar or drop ``--moe-sidecar``). A short read, an I/O error or a
CRC32 mismatch at a read raises ``SidecarError`` (and the slot is left alone).

The read path (``SidecarReader``): the sidecar's entries are slot runs (packed by the same ``_pack_tiles`` as the
image's slots), 4096-byte aligned, each with its CRC32. Buffered ``pread`` reads an entry straight into the slot run;
with ``--moe-direct`` an ``O_DIRECT`` descriptor reads it through a 4096-byte aligned staging buffer (``preadv``) and
the slot gets a copy (the slot buffer's address is not assumed aligned). O_DIRECT is probed at the first open / first
aligned read: a filesystem that refuses it (``EINVAL`` / ``EOPNOTSUPP`` / ``EPERM``) latches the buffered path and
counts the fallback; a CRC32 is checked once per entry (the first read), a mismatch raises. The reader counts its
entries, bytes, seconds, direct and buffered reads, CRCs and fallbacks for the pool's ``stats``."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _native, settings

MAGIC = "ALMOESIDECAR"
VERSION = 1
ALIGN = 4096  # (every entry's offset in the sidecar, and the staging buffer's alignment)
O_DIRECT = getattr(os, "O_DIRECT", 0)


class SidecarError(ValueError):
    """A sidecar entry that cannot be read or fails its CRC32 (the slot is not written)."""


def _align_up(n: int, a: int = ALIGN) -> int:
    return -(-n // a) * a


def _load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _parse_int_map(obj: Any, what: str) -> dict[int, int]:
    if not isinstance(obj, dict):
        raise TypeError(f"{what}: a JSON object is expected")
    out: dict[int, int] = {}
    for k, v in obj.items():
        try:
            out[int(k)] = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"{what}: {k!r}: {v!r} is not an integer map entry") from None
    return out


def _parse_expert_lists(obj: Any, what: str) -> dict[int, list[int]]:
    if not isinstance(obj, dict):
        raise TypeError(f"{what}: a JSON object {{layer: [expert ids]}} is expected")
    out: dict[int, list[int]] = {}
    for k, v in obj.items():
        if not isinstance(v, list):
            raise TypeError(f"{what}: layer {k!r}: a list of expert ids is expected")
        out[int(k)] = [int(e) for e in v]
    return out


@dataclass(frozen=True)
class SlotLayout:
    """The slot layout of a pooled image (per layer): slots, the slot run's bytes, slab offsets and strides."""

    layers: list[int]
    slots: dict[int, int]
    run_bytes: dict[int, int]
    slab_offsets: dict[int, list[int]]
    slab_names: dict[int, list[str]]
    slab_strides: dict[int, list[int]]
    slab_bytes: dict[int, list[int]]

    def layer_dict(self, L: int) -> dict[str, Any]:
        return {"slots": self.slots[L], "run_bytes": self.run_bytes[L], "slabs": [
            {"name": n, "offset": o, "stride": s, "bytes": b}
            for n, o, s, b in zip(self.slab_names[L], self.slab_offsets[L], self.slab_strides[L],
                                  self.slab_bytes[L], strict=True)]}


def layout_of_image(image: Any) -> SlotLayout:
    """The per-layer slot layout of a ``TileImage``/``QwenImage``-like object (``slabs`` with ``layer``, ``cols``,
    ``offset``, ``col_stride``, ``col_bytes``, ``name``; ``pool_of(L)`` or ``pool``)."""
    layers: list[int] = []
    for r in image.slabs:
        if r.layer not in layers:
            layers.append(r.layer)
    names: dict[int, list[str]] = {}
    offsets: dict[int, list[int]] = {}
    strides: dict[int, list[int]] = {}
    nbytes: dict[int, list[int]] = {}
    slots: dict[int, int] = {}
    run_bytes: dict[int, int] = {}
    for L in layers:
        rs = [r for r in image.slabs if r.layer == L]
        names[L] = [getattr(r, "name", f"slab{i}") for i, r in enumerate(rs)]
        offsets[L] = [int(r.offset) for r in rs]
        strides[L] = [int(r.col_stride) for r in rs]
        nbytes[L] = [int(r.col_bytes) for r in rs]
        slots[L] = int(image.pool_of(L) if hasattr(image, "pool_of") else image.pool)
        assert all(r.cols == rs[0].cols for r in rs), f"layer {L}: slab regions disagree on cols"
        half = sum(int(r.col_bytes) for r in rs)
        assert all(int(r.col_stride) == half for r in rs), (L, [int(r.col_stride) for r in rs], half)
        run_bytes[L] = 2 * half
    return SlotLayout(layers=layers, slots=slots, run_bytes=run_bytes, slab_offsets=offsets, slab_names=names,
                      slab_strides=strides, slab_bytes=nbytes)


def model_files(gguf: Any, extra: list[str] | None = None) -> list[dict[str, Any]]:
    """The model's files as the manifest records them: path, name, size, inode, mtime (ns); the GGUF's shards
    (``GGUFFile.shards``) in order, any ``extra`` paths appended (unchecked beyond their stat)."""
    paths = [p if isinstance(p, str) else p[0] for p in gguf.shards] + list(extra or [])
    out: list[dict[str, Any]] = []
    for p in paths:
        st = os.stat(p)
        out.append({"path": p, "name": os.path.basename(p), "size": int(st.st_size), "inode": int(st.st_ino),
                    "mtime_ns": int(st.st_mtime_ns)})
    return out


def check_model_files(gguf: Any, files: list[dict[str, Any]], *, warnings: list[str] | None = None) -> None:
    """Raise ``ValueError`` unless the GGUF's shards match the manifest's hard records: the same names (in order) and
    sizes; mtime (ns) and inode mismatches (a moved/copied model file) are recorded in ``warnings`` when given, else
    raise (strict mode)."""
    shard_paths = [p if isinstance(p, str) else p[0] for p in gguf.shards]
    shards = [os.path.basename(p) for p in shard_paths]
    names = [f["name"] for f in files[:len(shards)]]
    if shards != names:
        raise ValueError(f"model files {shards} do not match the manifest's {names}")
    meta = getattr(gguf, "meta", None) or {}
    if "split.count" in meta and int(meta["split.count"]) != len(shards):
        raise ValueError(f"model split.count {meta['split.count']} != the GGUF's {len(shards)} shards")
    for p, f in zip(shard_paths, files[:len(shards)], strict=True):
        st = os.stat(p)
        if int(st.st_size) != f["size"]:
            raise ValueError(f"{p}: size {st.st_size} != manifest {f['size']}")
        for key, got, err in (("mtime_ns", int(st.st_mtime_ns), "model file changed?"),
                              ("inode", int(st.st_ino), "model file replaced?")):
            if key in f and got != f[key]:
                msg = f"{p}: {key} {got} != manifest {f[key]} ({err})"
                if warnings is None:
                    raise ValueError(msg)
                warnings.append(msg)


def _entries_payload(entries: list[dict[str, Any]]) -> bytes:
    return json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()


def manifest_digest(manifest: dict[str, Any]) -> str:
    """A digest of the manifest's entries (the list as written), for a quick consistency check."""
    return f"{zlib.crc32(_entries_payload(manifest['entries'])) & 0xffffffff:08x}"


def load_manifest(path: str, *, sidecar: str | None = None) -> dict[str, Any]:
    """Read and validate a manifest's structure (not its sidecar's bytes): magic, version, alignment, entries'
    alignment, (layer, expert) uniqueness, each entry's nbytes = its layer's run_bytes, the digest, count, and the
    per-layer slot caps. ``sidecar``: a path that overrides the manifest's ``sidecar`` field (checked to exist)."""
    m = _load_json(path)
    if not isinstance(m, dict):
        raise TypeError(f"{path}: not a JSON object")
    if m.get("magic") != MAGIC:
        raise ValueError(f"{path}: magic {m.get('magic')!r} != {MAGIC!r}")
    if int(m.get("version", -1)) != VERSION:
        raise ValueError(f"{path}: version {m.get('version')!r} != {VERSION}")
    if int(m.get("align", 0)) != ALIGN:
        raise ValueError(f"{path}: align {m.get('align')!r} != {ALIGN}")
    if not isinstance(m.get("model"), dict) or not isinstance(m["model"].get("files"), list) \
            or not isinstance(m.get("layout"), dict):
        raise TypeError(f"{path}: model files or layout missing")
    for f in m["model"]["files"]:
        if not isinstance(f, dict) or not {"name", "size"} <= set(f):
            raise TypeError(f"{path}: model file record {f!r} incomplete")
    run_bytes = m["layout"].get("run_bytes")
    if not isinstance(run_bytes, dict):
        raise TypeError(f"{path}: layout.run_bytes missing")
    entries = m.get("entries")
    if not isinstance(entries, list):
        raise TypeError(f"{path}: no entries list")
    seen: set[tuple[int, int]] = set()
    seen_layers: dict[int, int] = {}
    for i, en in enumerate(entries):
        try:
            L, e, off, n, crc = int(en["layer"]), int(en["expert"]), int(en["offset"]), int(en["nbytes"]), int(
                en["crc32"])
        except (KeyError, TypeError, ValueError) as ex:
            raise ValueError(f"{path}: entry {i}: {ex}") from None
        if off % ALIGN:
            raise ValueError(f"{path}: entry {i} ({L}:{e}): offset {off} not {ALIGN}-aligned")
        if off < 0:
            raise ValueError(f"{path}: entry {i} ({L}:{e}): offset {off} negative")
        if not 0 < n <= (1 << 30):
            raise ValueError(f"{path}: entry {i} ({L}:{e}): nbytes {n} out of range")
        if not 0 <= crc <= 0xffffffff:
            raise ValueError(f"{path}: entry {i} ({L}:{e}): crc32 {crc} out of range")
        if str(L) not in run_bytes or int(run_bytes[str(L)]) != n:
            raise ValueError(f"{path}: entry {i} ({L}:{e}): nbytes {n} != the layer's run_bytes")
        if not 0 <= e < (1 << 31):
            raise ValueError(f"{path}: entry {i} ({L}:{e}): expert id out of range")
        key = (L, e)
        if key in seen:
            raise ValueError(f"{path}: duplicate entry {L}:{e}")
        seen.add(key)
        seen_layers[L] = seen_layers.get(L, 0) + 1
    if m.get("layers") is not None and any(L not in [int(x) for x in m["layers"]] for L in seen_layers):
        raise ValueError(f"{path}: entries in layers {sorted(seen_layers)} not in the image's {m['layers']}")
    coverage = m.get("coverage", "slots")  # ("slots": at most slots[L] entries a layer; "all": every expert, any slots)
    if coverage not in ("slots", "all"):
        raise ValueError(f"{path}: coverage {coverage!r} is not 'slots' or 'all'")
    if coverage == "all":
        cap = int(m.get("n_experts") or 0)
        if cap and any(n > cap for n in seen_layers.values()):
            raise ValueError(f"{path}: more entries in a layer than the model's {cap} experts")
    else:
        if m["layout"].get("slot_plan") is not None:
            for L, c in m["layout"]["slot_plan"].items():
                if L in {str(x) for x in seen_layers} and seen_layers[int(L)] > int(c):
                    raise ValueError(f"{path}: layer {L}: more entries than slots {c}")
        if m["layout"].get("slots") and any(n > int(m["layout"]["slots"]) for n in seen_layers.values()):
            raise ValueError(f"{path}: more entries in a layer than slots {m['layout']['slots']}")
    if int(m.get("count", len(entries))) != len(entries):
        raise ValueError(f"{path}: count {m.get('count')} != {len(entries)} entries")
    if "digest" in m and m["digest"] != manifest_digest(m):
        raise ValueError(f"{path}: digest mismatch (entries edited?)")
    if sidecar is not None:
        if not os.path.exists(sidecar):
            raise FileNotFoundError(f"{path}: sidecar file {sidecar} does not exist")
    else:
        sc = m.get("sidecar")
        if sc is not None and not os.path.isabs(sc):
            cand = os.path.join(os.path.dirname(os.path.abspath(path)), sc)
            if os.path.exists(cand):
                m["sidecar"] = os.path.abspath(cand)
    return m


def check_layout(m: dict[str, Any], image: Any) -> None:
    """Raise ``ValueError`` (``TypeError`` for a JSON value of the wrong type) unless the manifest's ``layout`` is the
    pooled image's: the same MoE layers, per layer the same slots, ``run_bytes`` and slab regions (name, offset,
    stride, bytes), and the same expert count."""
    lay = m.get("layout")
    if not isinstance(lay, dict) or lay.get("kind") != "pool-slots":
        raise ValueError(f"sidecar manifest: layout kind {None if not isinstance(lay, dict) else lay.get('kind')!r} "
                         f"is not 'pool-slots'")
    want = layout_of_image(image)
    coverage = m.get("coverage", "slots")
    mlayers = lay.get("layers")
    if not isinstance(mlayers, dict):
        raise TypeError("sidecar manifest: layout.layers is missing or not a JSON object")
    got_layers = sorted(int(x) for x in mlayers)
    if got_layers != sorted(want.layers):
        raise ValueError(f"sidecar manifest: layers {got_layers} != the image's {sorted(want.layers)}")
    if m.get("layers") is not None and sorted(int(x) for x in m["layers"]) != sorted(want.layers):
        raise ValueError(f"sidecar manifest: layers {m['layers']} != the image's {sorted(want.layers)}")
    E = int(image.slabs[0].cols) // 2 if image.slabs else 0
    if m.get("n_experts") not in (None, 0) and E and int(m["n_experts"]) != E:
        raise ValueError(f"sidecar manifest: n_experts {m['n_experts']} != the image's {E}")
    for L in want.layers:
        ml = mlayers.get(str(L))
        if not isinstance(ml, dict):
            raise TypeError(f"sidecar manifest: layer {L} is missing from layout.layers")
        if coverage != "all" and int(ml.get("slots", -1)) != want.slots[L]:
            raise ValueError(f"sidecar manifest: layer {L}: {ml.get('slots')} slots != the image's {want.slots[L]} "
                             f"(built for another slot plan? the image's slots = --moe-slots + --moe-prefetch; "
                             f"rebuild the sidecar with --slots {want.slots[L]} or --slot-plan)")
        if int(ml.get("run_bytes", -1)) != want.run_bytes[L]:
            raise ValueError(f"sidecar manifest: layer {L}: run_bytes {ml.get('run_bytes')} != the image's "
                             f"{want.run_bytes[L]} (built for another slot layout?)")
        wl = want.layer_dict(L)
        ms = ml.get("slabs")
        if not isinstance(ms, list) or len(ms) != len(wl["slabs"]):
            raise ValueError(f"sidecar manifest: layer {L}: slab regions {ms!r} != the image's {wl['slabs']!r}")
        for i, (a, b) in enumerate(zip(ms, wl["slabs"], strict=True)):
            if not isinstance(a, dict):
                raise TypeError(f"sidecar manifest: layer {L}: slab {i} is not a JSON object ({a!r})")
            keys = ("name", "stride", "bytes") if coverage == "all" else ("name", "offset", "stride", "bytes")
            for k in keys:
                if a.get(k) != b[k]:
                    raise ValueError(f"sidecar manifest: layer {L} slab {i}: {k} {a.get(k)!r} != the image's {b[k]!r}")
    rb = lay.get("run_bytes")
    if not isinstance(rb, dict):
        raise TypeError("sidecar manifest: layout.run_bytes is missing or not a JSON object")
    for L in want.layers:
        if int(rb.get(str(L), -1)) != want.run_bytes[L]:
            raise ValueError(f"sidecar manifest: layer {L}: run_bytes {rb.get(str(L))} != the image's "
                             f"{want.run_bytes[L]}")
    # (the per-layer slot caps again, against the image; the manifest's own cap is checked by load_manifest)
    per_layer: dict[int, int] = {}
    for en in m["entries"]:
        L, e = int(en["layer"]), int(en["expert"])
        if L not in want.slots:
            raise ValueError(f"sidecar manifest: entry in layer {L}, not a pooled layer of the image {want.layers}")
        if E and not 0 <= e < E:
            raise ValueError(f"sidecar manifest: entry {L}:{e}: expert id out of the image's 0 .. {E - 1}")
        per_layer[L] = per_layer.get(L, 0) + 1
    if m.get("coverage", "slots") != "all":
        for L, k in per_layer.items():
            if k > want.slots[L]:
                raise ValueError(f"sidecar manifest: layer {L}: more entries ({k}) than the image's slots {want.slots[L]}")


def _sidecar_path(m: dict[str, Any], manifest_path: str, sidecar: str | None = None) -> str:
    sc = sidecar if sidecar is not None else m.get("sidecar")
    if sc is None:
        raise ValueError(f"{manifest_path}: no 'sidecar' field; give --sidecar")
    if not os.path.isabs(sc):
        cand = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), sc)
        if os.path.exists(cand):
            sc = cand
    return os.path.abspath(sc)


def pack_digest(image: Any) -> str:
    """The packing fingerprint of `image`: its tile bytes, slab layout and the tile formats' Python sources. A
    sidecar built with another packer / tile layout is refused at load (the entry CRCs only prove the file matches
    what was built, not that the runtime packs the same way)."""
    h = hashlib.sha256()
    h.update(f"tile_bytes={int(getattr(image, 'tile_bytes', 0))};nsb={int(getattr(image, 'nsb', 0))};".encode())
    rows = getattr(image, "R", None)
    if isinstance(rows, dict):
        h.update(json.dumps({str(k): int(v) for k, v in sorted(rows.items())}, sort_keys=True).encode())
    import glob as _glob
    import os as _os

    import artlite.formats as _formats

    from .. import decode as _decode
    fmt_file = getattr(_formats, "__file__", None)
    fmt_dir = _os.path.dirname(fmt_file) if fmt_file else ""
    files = [getattr(_decode.image, "__file__", "")]
    if fmt_dir and _os.path.isdir(fmt_dir):
        for pat in ("*.py", "*.jinja"):
            files += sorted(_glob.glob(_os.path.join(fmt_dir, pat)))
    csrc = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__))))), "csrc", "artlite", "tile_pack.cpp")
    if _os.path.exists(csrc):
        files.append(csrc)
    for src in files:
        if src and _os.path.exists(src):
            with open(src, "rb") as f:
                h.update(_os.path.basename(src).encode())
                h.update(f.read())
    lay = layout_of_image(image)
    h.update(json.dumps({"layers": [int(L) for L in lay.layers],
                         "run_bytes": {str(L): int(n) for L, n in lay.run_bytes.items()},
                         "slabs": {str(L): [{k: sl[k] for k in ("name", "stride", "bytes")}
                                            for sl in lay.layer_dict(L)["slabs"]] for L in lay.layers}},
                        sort_keys=True).encode())
    return h.hexdigest()


@dataclass(frozen=True)
class Entry:
    """One (layer, expert) entry of the sidecar: its byte offset and length in the file, its CRC32."""

    layer: int
    expert: int
    offset: int
    nbytes: int
    crc32: int


class Sidecar:
    """A validated sidecar manifest, its entries by (layer, expert), and its file's size. Open a read descriptor
    through ``reader()`` (``SidecarReader``: the buffered / O_DIRECT read path and its counters)."""

    def __init__(self, manifest: dict[str, Any], path: str, sidecar: str, size: int):
        self.manifest = manifest
        self.path = os.path.abspath(path)
        self.sidecar = sidecar
        self.size = size
        self.entries: dict[tuple[int, int], Entry] = {}
        for en in manifest["entries"]:
            L, e = int(en["layer"]), int(en["expert"])
            self.entries[(L, e)] = Entry(L, e, int(en["offset"]), int(en["nbytes"]), int(en["crc32"]))
        self.layers = tuple(int(L) for L in (manifest.get("layers") or sorted({L for L, _ in self.entries})))
        self.run_bytes = {int(L): int(n) for L, n in manifest["layout"]["run_bytes"].items()}
        self.n_experts = int(manifest.get("n_experts") or 0)
        self.coverage = manifest.get("coverage", "slots")
        self.warnings: list[str] = list(manifest.get("_warnings") or [])

    def check_image(self, image: Any) -> None:
        """Raise ``ValueError`` unless this sidecar's manifest is the slot layout of ``image`` (``check_layout``)."""
        check_layout(self.manifest, image)

    def __len__(self) -> int:
        return len(self.entries)

    def entry(self, L: int, e: int) -> Entry | None:
        return self.entries.get((L, e))

    def __contains__(self, key: tuple[int, int]) -> bool:
        return key in self.entries

    def reader(self, *, direct: bool = False, drop: bool = False, verify: bool = True) -> SidecarReader:
        return SidecarReader(self, direct=direct, drop=drop, verify=verify)


def load_sidecar(manifest_path: str, *, image: Any | None = None, gguf: Any | None = None,
                 sidecar: str | None = None, strict: bool = False) -> Sidecar:
    """Load and check a sidecar's manifest against the image and the GGUF (when given): the layout (layers, slots,
    run_bytes, slab regions, expert count), the model files (names, sizes, mtimes, inodes), every entry inside the
    sidecar file. Raises ``FileNotFoundError`` for a missing sidecar, ``ValueError`` for any mismatch."""
    m = load_manifest(manifest_path, sidecar=sidecar)
    sc = _sidecar_path(m, manifest_path, sidecar)
    try:
        st = os.stat(sc)
    except FileNotFoundError:
        raise FileNotFoundError(f"{manifest_path}: sidecar file {sc} does not exist (rebuild it)") from None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{sc}: not a regular file")
    size = int(st.st_size)
    for en in m["entries"]:
        off, n = int(en["offset"]), int(en["nbytes"])
        if off + n > size:
            raise ValueError(f"{manifest_path}: entry {en['layer']}:{en['expert']} runs past the sidecar file "
                             f"({off}+{n} > {size})")
    if image is not None:
        check_layout(m, image)
        want_pd = pack_digest(image)
        got_pd = m.get("pack_digest")
        if got_pd is not None and got_pd != want_pd:
            raise ValueError(f"{manifest_path}: pack_digest {got_pd[:12]}... != the current packer's {want_pd[:12]}... "
                             f"(built with another packer or tile layout? rebuild the sidecar)")
    if gguf is not None:
        warns: list[str] = []
        check_model_files(gguf, m["model"]["files"], warnings=None if strict else warns)
        m["_warnings"] = warns
        meta = getattr(gguf, "meta", None) or {}
        arch = meta.get("general.architecture", "")
        ne = meta.get(f"{arch}.expert_count") if arch else None
        if m.get("n_experts") and ne is not None and int(ne) != int(m["n_experts"]):
            raise ValueError(f"{manifest_path}: n_experts {m['n_experts']} != the model's {ne}")
    return Sidecar(m, manifest_path, sc, size)


class SidecarReader:
    """Reads a sidecar's entries into slot runs through a 4096-byte aligned staging buffer: buffered ``pread``, or
    with ``direct`` an ``O_DIRECT`` descriptor (``preadv``), then the CRC32 (once per entry), then the copy to the slot.
    O_DIRECT is probed at the first open and first read; a failure latches the buffered path (``direct`` False,
    ``dio_fallbacks`` 1, ``direct_reason``) and the entries read buffered from then on. Each entry's CRC32 is checked
    the first time it is read. Counters: ``hits``, ``bytes``, ``s`` (entries, bytes, seconds), ``dio_reads``,
    ``dio_bytes``, ``buffered_reads``, ``buffered_bytes``, ``crc_checked``, ``dio_fallbacks``."""

    def __init__(self, sidecar: Sidecar, *, direct: bool = False, drop: bool = False, verify: bool = True):
        self.sidecar = sidecar
        self.path = sidecar.sidecar
        self.verify = bool(verify)  # (False: trust a sidecar verified offline; skip the per-entry CRC32)
        self.drop = bool(drop)  # (parent buffered reads: POSIX_FADV_DONTNEED so the sidecar does not fill page cache)
        self.dropped = 0
        self.merged_runs = 0
        self.direct_to_slot = 0  # (O_DIRECT reads written straight into the slot BO; probe succeeded)
        self._direct_slot_ok: bool | None = None
        self.want_direct = bool(direct)
        self.direct = bool(direct) and O_DIRECT != 0
        self.direct_reason: str | None = None if self.direct or not direct else "O_DIRECT not available on this platform"
        self._fd = -1  # (the buffered descriptor: shared, ``pread`` is thread safe)
        self._dfd = -1  # (the O_DIRECT descriptor)
        self._native: Any = None  # (the native direct batcher over this sidecar file; built on first use)
        self._native_unavailable = False
        self.native_batches = 0
        self.native_bytes = 0
        self.native_sync_batches = 0
        self._buf: np.ndarray | None = None  # (the aligned staging buffer, reused under ``_lock``)
        self._lock = threading.Lock()
        self._crc_ok: set[tuple[int, int]] = set()
        self.hits = 0
        self.bytes = 0
        self.s = 0.0
        self.crc_checked = 0
        self.dio_fallbacks = 0
        self.dio_reads = self.dio_bytes = 0
        self.buffered_reads = self.buffered_bytes = 0
        self.dio_fallback_s = 0.0
        self._open()

    def _open(self) -> None:
        if self._fd < 0:
            self._fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        if self.direct and self._dfd < 0:
            t0 = time.perf_counter()
            try:
                self._dfd = os.open(self.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | O_DIRECT)
            except OSError as e:
                self._latch(f"open O_DIRECT: {e.strerror or e}")
                self.dio_fallback_s += time.perf_counter() - t0

    def _latch(self, reason: str) -> None:
        if self.direct:
            self.direct = False
            self.direct_reason = reason
            self.dio_fallbacks += 1
        if self._dfd >= 0:
            try:
                os.close(self._dfd)
            except OSError:
                pass
            self._dfd = -1

    def close(self) -> None:
        with self._lock:
            for fd in (self._fd, self._dfd):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self._fd = self._dfd = -1
            self._buf = None
            self._native = None  # (its own descriptors: closed with the batcher)

    def _staging(self, n: int) -> np.ndarray:
        """A 4096-aligned staging buffer of at least n bytes (the O_DIRECT read length: n rounded up)."""
        need = _align_up(n)
        if self._buf is None or self._buf.size < need:
            pad = np.empty(need + ALIGN, np.uint8)
            a0 = (-pad.ctypes.data) % ALIGN
            self._buf = pad[a0:a0 + need]
        return self._buf[:need]

    def _pread_all(self, fd: int, mv: memoryview, offset: int) -> None:
        got = 0
        n = len(mv)
        while got < n:
            r = os.preadv(fd, [mv[got:]], offset + got)
            if r <= 0:
                raise SidecarError(f"{self.path}: short read at {offset + got} ({got} of {n} bytes)")
            got += r

    def _check(self, en: Entry, buf: np.ndarray) -> None:
        if not self.verify:
            return
        key = (en.layer, en.expert)
        if key in self._crc_ok:
            return
        got = zlib.crc32(buf[:en.nbytes]) & 0xFFFFFFFF
        if got != en.crc32:
            raise SidecarError(f"{self.path}: entry {en.layer}:{en.expert} (offset {en.offset}, {en.nbytes} bytes): "
                               f"CRC32 {got:08x} != manifest {en.crc32:08x} (sidecar corrupt? rebuild it)")
        self._crc_ok.add(key)
        self.crc_checked += 1

    def _check_parallel(self, en: Entry, buf: np.ndarray) -> None:
        """CRC check from a parallel reader: zlib outside the lock, counters inside it (a mismatch raises)."""
        if not self.verify:
            return
        key = (en.layer, en.expert)
        if key in self._crc_ok:
            return
        got = zlib.crc32(buf[:en.nbytes]) & 0xFFFFFFFF
        if got != en.crc32:
            raise SidecarError(f"{self.path}: entry {en.layer}:{en.expert} (offset {en.offset}, {en.nbytes} bytes): "
                               f"CRC32 {got:08x} != manifest {en.crc32:08x} (sidecar corrupt? rebuild it)")
        with self._lock:
            if key not in self._crc_ok:
                self._crc_ok.add(key)
                self.crc_checked += 1

    def read_into(self, en: Entry, dst: np.ndarray) -> None:
        """Read entry ``en`` into ``dst`` (a uint8 slot run view, at least ``en.nbytes`` bytes)."""
        t0 = time.perf_counter()
        if dst.shape[0] < en.nbytes:
            raise SidecarError(f"slot run of {dst.shape[0]} bytes < entry {en.layer}:{en.expert}'s {en.nbytes}")
        out = dst[:en.nbytes]
        with self._lock:
            if self.direct and self._dfd >= 0:
                n = _align_up(en.nbytes)
                if en.offset + n <= self.sidecar.size:
                    buf = self._staging(n)
                    try:
                        if (self._direct_slot_ok is not False and int(out.ctypes.data) % ALIGN == 0
                                and n % ALIGN == 0 and dst.shape[0] >= n):
                            # (direct-to-slot: the BO mapping accepted O_DIRECT writes -- no staging bounce copy)
                            try:
                                self._pread_all(self._dfd, memoryview(out[:n]).cast("B"), en.offset)
                            except OSError:
                                self._direct_slot_ok = False  # (latch: use staging bounce from now on)
                            else:
                                self._direct_slot_ok = True
                                self.direct_to_slot += 1
                                self.dio_reads += 1
                                self.dio_bytes += en.nbytes
                                self._check(en, out)  # (the CRC first: a mismatch raises; slot is now partial? re-read)
                                _native.sfence()  # (the NPU reads this slot next)
                                self._done(en, t0)
                                return
                        self._pread_all(self._dfd, memoryview(buf).cast("B"), en.offset)
                    except OSError as e:
                        # (the filesystem took the open but not the aligned read: latch buffered; a short read of a
                        # truncated file is a SidecarError and does not latch)
                        self._latch(f"pread O_DIRECT: {e.strerror or e}")
                    else:
                        self.dio_reads += 1
                        self.dio_bytes += en.nbytes
                        self._check(en, buf)  # (the CRC first: a mismatch leaves the slot alone)
                        _native.stream_copy(out, [(0, buf[:en.nbytes])])  # (sfence: the NPU reads the slot)
                        self._done(en, t0)
                        return
                # (an entry whose padded read would pass the file end: buffered for it)
            buf = self._staging(en.nbytes)
            self._pread_all(self._fd, memoryview(buf[:en.nbytes]).cast("B"), en.offset)
            self.buffered_reads += 1
            self.buffered_bytes += en.nbytes
            self._check(en, buf)  # (the CRC first: a mismatch leaves the slot alone)
            _native.stream_copy(out, [(0, buf[:en.nbytes])])  # (sfence: the NPU reads the slot)
            if self.drop:
                try:
                    os.posix_fadvise(self._fd, en.offset, en.nbytes, os.POSIX_FADV_DONTNEED)
                    self.dropped += 1
                except (AttributeError, OSError):
                    self.drop = False
            self._done(en, t0)

    def read_many(self, items: list[tuple[Entry, np.ndarray]], *, merge: int = 4) -> None:
        """Read a batch of entries into their slot runs; consecutive entries (in file order, max ``merge`` entries /
        a contiguous -- their offsets adjacent) are one ``preadv`` (MobiInfer's read-merging, its ``MERGE_MAX_EXPERTS``
        default 4); any failure falls back to each entry's own read (never mixes up a slot)."""
        if (len(items) <= 1 or merge <= 1 or any(en.nbytes % ALIGN for en, _ in items)
                or (self.direct and self._direct_slot_ok)):
            # (direct-to-slot: each read goes straight into its aligned slot run, no merge/staging)
            for en, dst in items:
                self.read_into(en, dst)
            return
        # (in file order by offset; keep the original destination views for each entry)
        order = sorted(range(len(items)), key=lambda i: items[i][0].offset)
        i = 0
        while i < len(order):
            jets = [order[i]]
            while len(jets) < merge:
                a = items[jets[-1]][0]
                b = items[order[i + len(jets)]][0] if i + len(jets) < len(order) else None
                if b is None or b.offset != a.offset + _align_up(a.nbytes) or b.nbytes != a.nbytes:
                    break
                jets.append(order[i + len(jets)])
            if len(jets) == 1:
                en, dst = items[jets[0]]
                self.read_into(en, dst)
                i += 1
                continue
            en0 = items[jets[0]][0]
            n = en0.nbytes
            if self.direct and self._dfd >= 0 and (en0.offset % ALIGN == 0) and (n % ALIGN == 0):
                fd = self._dfd
                direct = True
            elif en0.offset % ALIGN == 0 and en0.offset + len(jets) * n <= self.sidecar.size:
                fd = self._fd
                direct = False
            else:
                for j in jets:
                    en, dst = items[j]
                    self.read_into(en, dst)
                i += len(jets)
                continue
            stride = _align_up(n)
            total = len(jets) * stride
            try:
                buf = self._staging(total)
                self._pread_all(fd, memoryview(buf[:total]).cast("B"), en0.offset)
            except (OSError, SidecarError):
                if direct:  # (a refused O_DIRECT read: latch and retry each buffered)
                    self._latch("preadv O_DIRECT: batch refused")
                    for j in jets:
                        en, dst = items[j]
                        self.read_into(en, dst)
                    i += len(jets)
                    continue
                for j in jets:
                    en, dst = items[j]
                    self.read_into(en, dst)
                i += len(jets)
                continue
            for k, j in enumerate(jets):
                en, dst = items[j]
                part = buf[k * stride:k * stride + n]
                key = (en.layer, en.expert)
                if key not in self._crc_ok:
                    got = zlib.crc32(part) & 0xFFFFFFFF
                    if got != en.crc32:
                        # (one bad entry: re-read it alone so its error is exact; the others already written stay valid)
                        self.read_into(en, dst)
                        continue
                    self._crc_ok.add(key)
                    self.crc_checked += 1
                _native.stream_copy(dst[:n], [(0, part)])
            self.hits += len(jets)
            self.bytes += n * len(jets)
            self.buffered_reads += 0 if direct else 1
            self.buffered_bytes += 0 if direct else n * len(jets)
            self.dio_reads += 1 if direct else 0
            self.dio_bytes += n * len(jets) if direct else 0
            self.merged_runs += 1
            i += len(jets)

    def read_into_direct(self, en: Entry, dst: np.ndarray) -> None:
        """A direct-to-slot read that may run in parallel with other slots' reads (no shared staging buffer): O_DIRECT
        preadv straight into the aligned slot BO; falls back to the locked ``read_into`` (staging + copy) when the
        probe refuses or the slot is not aligned."""
        if not (self.direct and self._dfd >= 0 and self._direct_slot_ok is not False):
            self.read_into(en, dst)
            return
        if dst.shape[0] < en.nbytes:
            raise SidecarError(f"slot run of {dst.shape[0]} bytes < entry {en.layer}:{en.expert}'s {en.nbytes}")
        out = dst[:en.nbytes]
        n = _align_up(en.nbytes)
        if int(out.ctypes.data) % ALIGN or n % ALIGN or en.offset + n > self.sidecar.size:
            self.read_into(en, dst)
            return
        t0 = time.perf_counter()
        try:
            self._pread_all(self._dfd, memoryview(out[:n]).cast("B"), en.offset)
        except OSError:
            with self._lock:
                self._direct_slot_ok = False
            self.read_into(en, dst)
            return
        self._check_parallel(en, out)
        with self._lock:
            self._direct_slot_ok = True
            self.direct_to_slot += 1
            self.dio_reads += 1
            self.dio_bytes += en.nbytes
            self._done(en, t0)
        _native.sfence()  # (the NPU reads this slot next)

    def _native_batcher(self) -> Any:
        """The ``_native.FileReads`` over this sidecar (O_DIRECT, past the page cache), built on first use; None when it
        cannot be built (no ``O_DIRECT`` at the open: the batcher would read buffered)."""
        if self._native is not None:
            return self._native
        if self._native_unavailable or not self.want_direct:
            return None
        try:
            fr = _native.FileReads([self.path], True, 8)
        except Exception:  # noqa: BLE001 (no native FileReads, a path it cannot open: the Python path stays in charge)
            self._native_unavailable = True
            return None
        if not fr.direct:
            self._native_unavailable = True
            return None
        self._native = fr
        return fr

    def read_batch(self, items: list[tuple[Entry, np.ndarray]], out: np.ndarray) -> bool:
        """One native batch of direct-to-slot reads: every entry of ``items`` read O_DIRECT by ``_native.FileReads``
        straight into its aligned slot run in ``out`` (several threads, no staging bounce, no Python pool / syscall
        per entry), then the CRC32 of each entry once (first read), then one ``sfence``. Returns False (nothing read:
        the caller uses the per-entry path, e.g. Python ``read_into_direct``) when ``out`` is not contiguous, a slot
        run is not 4096-aligned or too short, an entry's padded read would pass the file end, the native batcher
        cannot be built, or its read fails (a short read is a ``SidecarError``, never latched). The entries read are
        exactly the ones the per-entry direct path would read."""
        if not items or not self.direct or self._dfd < 0 or self._direct_slot_ok is False:
            return False
        if not out.flags.c_contiguous:
            return False
        A = _native.FileReads.ALIGN
        base = int(out.ctypes.data)
        n = len(items)
        reads = np.zeros((n, 4), np.int64)
        for i, (en, dst) in enumerate(items):
            need = _align_up(en.nbytes)
            if (dst.shape[0] < need or en.nbytes % A or need % A or en.offset % A
                    or en.offset + need > self.sidecar.size):
                return False
            p = int(dst.ctypes.data)
            if p % A or p < base or p + need > base + out.shape[0]:
                return False
            reads[i] = (0, en.offset, need, p - base)
        fr = self._native_batcher()
        if fr is None:
            return False
        t0 = time.perf_counter()
        nbytes = sum(en.nbytes for en, _ in items)
        sync = n <= 16 and nbytes <= settings.MOE_NATIVE_SYNC_MB.get() * (1 << 20)
        try:
            if sync:  # (a decode step's few experts: the caller's own thread, no worker wake-up)
                fr.read_sync(out, reads)
            else:
                fr.read(out, reads)
        except Exception:  # noqa: BLE001 (a read error: nothing latched, the per-entry path retries and decides)
            return False
        for en, dst in items:
            self._check(en, dst[:en.nbytes])  # (the CRC once; a mismatch raises, like the per-entry path)
        _native.sfence()  # (the NPU reads these slots next)
        t1 = time.perf_counter()
        with self._lock:
            self._direct_slot_ok = True
            self.direct_to_slot += n
            self.dio_reads += n
            self.dio_bytes += nbytes
            self.native_batches += 1
            self.native_bytes += nbytes
            if sync:
                self.native_sync_batches += 1
            self.hits += n
            self.bytes += nbytes
            self.s += t1 - t0
        return True

    def _done(self, en: Entry, t0: float) -> None:
        self.hits += 1
        self.bytes += en.nbytes
        self.s += time.perf_counter() - t0

    def stats(self) -> str:
        """A one-line report of the reads: entries, bytes, seconds, MB/s, CRCs; the direct/buffered split and the
        O_DIRECT fallback (if any)."""
        mb = self.bytes / 1e6
        out = (f"sidecar {self.hits} entries {mb:.1f} MB in {self.s:.2f} s ({mb / max(self.s, 1e-9):.0f} MB/s), "
               f"{self.crc_checked} CRC checked" + ("" if self.verify else " (CRC off)"))
        if self.merged_runs:
            out += f", {self.merged_runs} merged reads"
        if self.want_direct:
            if self.direct:
                out += (f"; O_DIRECT {self.dio_reads} reads ({self.dio_bytes / 1e6:.1f} MB), buffered "
                        f"{self.buffered_reads} ({self.buffered_bytes / 1e6:.1f} MB)")
                if self.direct_to_slot:
                    out += f", direct-to-slot {self.direct_to_slot}"
                if self.native_batches:
                    out += (f" (native batches {self.native_batches}, {self.native_bytes / 1e6:.1f} MB, "
                            f"{self.native_sync_batches} sync)")
            else:
                out += f"; O_DIRECT failed, buffered fallback ({self.direct_reason})"
        else:
            out += "; buffered pread" + (f" ({self.direct_reason})" if self.direct_reason else "")
        return out
