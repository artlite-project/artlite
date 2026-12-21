"""The sidecar's runtime read path (``artlite.moe.sidecar`` and ``ExpertPool.pack`` with a sidecar): a small 4096-aligned
sidecar written with the builder over a fake slot layout, the manifest checked against the image and the model's
files, entries served from the sidecar (their bytes equal the original ``place`` + ``_pack_tiles`` path's), the
experts it does not hold fall back to the packer, CRC32 / short reads / missing files raise, and an O_DIRECT failure
(open or the first aligned read) latches the buffered path (the tests never require O_DIRECT to succeed: tmpfs may
refuse it)."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from artlite.moe import pool as P
from artlite.moe import sidecar as RS
from artlite.moe.sidecar import SidecarReader
from models import moe_sidecar as S
from tests.moe.test_sidecar import fake_pack_tiles

SLAB = 16  # (a half's bytes per expert: a layer's run is 2 * 2 * SLAB = 64 bytes)
RUN = 4 * SLAB


class FakeImage:
    """A tiny ``TileImage``-like slot layout: three layers (0: 4 slots, 1 and 2: 2), each a slab region of two halves
    (exp_gu, exp_down) of ``SLAB`` bytes, a half's stride 2 * SLAB, an expert's run 2 * 2 * SLAB = 64 bytes;
    ``expert_blocks(L)`` one block a slab region; ``place`` gives ``(relative offset, col_bytes, col_stride, e, at,
    layer)`` tuples for the fake packer (``fake_pack_tiles``: each expert's halves filled with its pattern)."""

    def __init__(self, E: int = 8, slots: dict[int, int] | None = None):
        self.E = E
        self.slots = slots or {0: 4, 1: 2, 2: 2}
        self.slabs = []
        off = 4096
        for L, c in self.slots.items():
            base = off
            for i, name in enumerate(("exp_gu", "exp_down")):
                self.slabs.append(SimpleNamespace(layer=L, name=name, cols=2 * E, col_bytes=SLAB,
                                                  col_stride=2 * SLAB, offset=base + i * SLAB,
                                                  blocks=[SimpleNamespace(tensors=(f"blk.{L}.slab{i}",))]))
            off += 2 * c * 2 * SLAB
        self.pool = self.slots[0]
        self.nbytes = off

    def pool_of(self, L: int) -> int:
        return self.slots[L]

    def expert_blocks(self, L: int) -> list[tuple]:
        return [(r, L) for r in self.slabs if r.layer == L]

    def place(self, blocks: list[tuple], experts: list[tuple[int, int]]) -> list[tuple]:
        base = blocks[0][0].offset
        return [(int(r.offset - base), int(r.col_bytes), int(r.col_stride), e, at, L)
                for r, L in blocks for e, at in experts]


def _pattern(L: int, e: int) -> int:
    return (L * 31 + e * 7 + 13) & 0xFF


def _want(L: int, e: int) -> np.ndarray:
    return np.full(RUN, _pattern(L, e), np.uint8)


class FakeGGUF(SimpleNamespace):
    """The GGUF bits the sidecar checks: shards and the expert count."""

    def __init__(self, paths: list[str], E: int = 8):
        super().__init__(shards=[(p, None) for p in paths],
                         meta={"general.architecture": "fake", "fake.expert_count": E})
        self.released: list[str] = []

    def release(self, name: str | None = None) -> None:
        self.released.append(name if name is not None else "*")


def _model(tmp_path: object, name: str = "m.gguf") -> FakeGGUF:
    p = os.path.join(str(tmp_path), name)
    if not os.path.exists(p):
        with open(p, "wb") as f:
            f.write(b"GGUF-x" * 8)
    return FakeGGUF([p])


def _write(tmp_path: object, plans: dict[int, list[int]], gguf: FakeGGUF | None = None,
           name: str = "s") -> tuple:
    g = gguf or _model(tmp_path)
    lay = S.layout_of_image(FakeImage())
    out = os.path.join(str(tmp_path), name + ".bin")
    man = os.path.join(str(tmp_path), name + ".json")
    m = S._write_sidecar(FakeImage(), lay, plans, out=out, manifest=man, files=S.model_files(g), n_experts=8,
                         slots=4, slot_plan=None)
    return out, man, m, g


class Pool(P.ExpertPool):
    """A pool over the fake image with the real ``pack`` on a buffer whose slot runs are NOT 4096-aligned (the bytes
    before the run are 0xAB, so a stray write is visible)."""

    def __init__(self, image: FakeImage, gguf: FakeGGUF, **kw: object):
        kw.setdefault("direct", False)  # (the fake GGUF has no tensor sizes for ``direct_reads``' auto mode)
        super().__init__(image, gguf, np.full(image.nbytes, 0xAB, np.uint8), 0, **kw)


@pytest.fixture(autouse=True)
def _fake_packer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(S, "_pack_tiles", fake_pack_tiles)
    monkeypatch.setattr(P, "_pack_tiles", fake_pack_tiles)


def test_layout_check() -> None:
    """``check_layout``: the manifest's layout must equal the image's (layers, slots, run_bytes, slab regions, expert
    count); another slot plan, run_bytes, slab offset, layer set or expert count is refused."""
    lay = S.layout_of_image(FakeImage())
    m = {"layout": {"kind": "pool-slots", "slots": 4, "slot_plan": None,
                    "run_bytes": {str(L): n for L, n in lay.run_bytes.items()},
                    "layers": {str(L): lay.layer_dict(L) for L in lay.layers}},
         "layers": lay.layers, "n_experts": 8, "entries": [{"layer": 0, "expert": 1}]}
    RS.check_layout(m, FakeImage())
    for edit, err in ((lambda d: d["layout"]["layers"]["0"].update(slots=3), "slots"),
                      (lambda d: d["layout"]["layers"]["0"]["slabs"][0].update(offset=12345), "offset"),
                      (lambda d: d["layout"]["run_bytes"].update({"1": 128}), "run_bytes"),
                      (lambda d: d.update(n_experts=16), "n_experts"),
                      (lambda d: d["layout"]["layers"].pop("2"), "layers")):
        bad = json.loads(json.dumps(m))
        edit(bad)
        with pytest.raises(ValueError, match=err):
            RS.check_layout(bad, FakeImage())


def test_load_sidecar_checks_model_and_file(tmp_path: object) -> None:
    """``load_sidecar``: the manifest against the image and the GGUF (file name, size, mtime; shard list); a sidecar
    missing or truncated is refused at load."""
    out, man, m, g = _write(tmp_path, {0: [3, 1], 2: [5]})
    sc = RS.load_sidecar(man, image=FakeImage(), gguf=g)
    assert len(sc) == 3 and sc.entries[(0, 3)] == RS.Entry(0, 3, 0, RUN, m["entries"][0]["crc32"])
    assert sc.run_bytes == {0: RUN, 1: RUN, 2: RUN}
    other_layout = FakeImage(slots={0: 3, 1: 2, 2: 2})
    with pytest.raises(ValueError, match="slots"):
        RS.load_sidecar(man, image=other_layout)
    other = FakeGGUF([os.path.join(str(tmp_path), "n.gguf")])
    with pytest.raises(ValueError, match="model files"):
        RS.load_sidecar(man, image=FakeImage(), gguf=other)
    with open(g.shards[0][0], "ab") as f:
        f.write(b"z")
    with pytest.raises(ValueError, match="size"):
        RS.load_sidecar(man, image=FakeImage(), gguf=g)
    with open(out, "r+b") as f:
        f.truncate(4096 + 10)  # (the last entry, at 4096, no longer fits)
    with pytest.raises(ValueError, match="runs past"):
        RS.load_sidecar(man, image=FakeImage(), gguf=FakeGGUF(g.shards[0][0:1]) if False else None)
    os.unlink(out)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        RS.load_sidecar(man, image=FakeImage())


@pytest.mark.parametrize("direct", [False, True])
def test_pack_from_sidecar_and_fallback(tmp_path: object, monkeypatch: pytest.MonkeyPatch, direct: bool) -> None:
    """A pack of sidecar entries and a non-sidecar expert of layer 0: the sidecar's slots equal the original ``place``
    + ``_pack_tiles`` bytes (and touch nothing around), the non-sidecar expert goes through the packer and releases
    the GGUF's pages; the counters split hits and fallbacks; layer 1 (no entries) falls back entirely; layer 2's entry
    comes from the sidecar. With ``direct`` the reader either reads O_DIRECT into its aligned staging buffer or
    latches the buffered path once (tmpfs may refuse: no test requires O_DIRECT)."""
    _out, man, _, g = _write(tmp_path, {0: [3, 1], 2: [5]})
    image = FakeImage()
    pool = Pool(image, g, sidecar=man, sidecar_direct=direct)
    calls: list[tuple[int, ...]] = []
    orig = P._pack_tiles

    def rec(o: np.ndarray, blocks: list[tuple], **kw: object) -> None:
        calls.extend(b[3] for b in blocks)
        orig(o, blocks, **kw)

    monkeypatch.setattr(P, "_pack_tiles", rec)
    places = [(3, 0), (2, 64), (1, 128)]
    pool.pack(0, places, release=True)
    for e, at in places:
        assert np.array_equal(pool.out[at:at + RUN], _want(0, e)), (e, at)
        assert pool.out[at:at + RUN].any()
    assert (pool.out[192:256] == 0xAB).all()  # (past the three runs: untouched)
    assert set(calls) == {2}  # (only the non-sidecar expert went through the packer)
    assert (pool.sidecar_hits, pool.sidecar_fallback) == (2, 1)
    assert set(g.released) == {"blk.0.slab0", "blk.0.slab1"}  # (the fallback's release; nothing from the sidecar)
    r = pool.sidecar_reader
    assert r.hits == 2 and r.bytes == 2 * RUN and r.crc_checked == 2 and pool.sidecar_s > 0
    if direct and r.direct and r.dio_fallbacks == 0:
        assert r.dio_reads == 2 and r.dio_bytes == 2 * RUN and r.buffered_reads == 0
    else:
        assert r.dio_fallbacks <= 1 and r.buffered_reads >= 1
        if direct:
            assert r.dio_fallbacks == 1 and r.direct_reason
    # (a layer with no sidecar entries: the original path entirely, release still happens)
    g.released.clear()
    calls.clear()
    pool.pack(1, [(4, 0), (6, 64)], release=True)
    assert set(calls) == {4, 6} and set(g.released) == {"blk.1.slab0", "blk.1.slab1"}
    assert (pool.sidecar_hits, pool.sidecar_fallback) == (2, 3)
    assert np.array_equal(pool.out[0:RUN], _want(1, 4))
    # (another layer's sidecar entry: from the sidecar; nothing to release)
    g.released.clear()
    calls.clear()
    pool.pack(2, [(5, 128)], release=False)
    assert np.array_equal(pool.out[128:128 + RUN], _want(2, 5))
    assert g.released == [] and calls == [] and pool.sidecar_reader.hits == 3
    s = pool.stats()
    assert "sidecar 3 of 6 packs" in s and "CRC checked" in s and "fallback 3 packs" in s
    if direct:
        assert ("O_DIRECT" in s) and ("fallback to buffered" in s or "O_DIRECT 3 reads" in s)


def test_crc_and_short_read_raise(tmp_path: object) -> None:
    """A corrupt entry (a flipped byte) fails its CRC32 the first time it is read and the slot is not written (it keeps
    its old bytes); another entry still reads; a CRC once checked is not recomputed; a sidecar that shrinks after
    loading is a short read (SidecarError) and the slot keeps its old bytes."""
    out, man, _, g = _write(tmp_path, {0: [3, 1]})
    pool = Pool(FakeImage(), g, sidecar=man)
    r = pool.sidecar_reader
    with open(out, "r+b") as f:
        f.seek(4096 + 7)
        b = f.read(1)
        f.seek(4096 + 7)
        f.write(bytes([b[0] ^ 0xFF]))
    pool.out[:RUN] = 0x5A
    with pytest.raises(RS.SidecarError, match="CRC32"):
        pool.pack(0, [(1, 0)])  # (expert 1: the second entry, at offset 4096)
    assert (pool.out[:RUN] == 0x5A).all()  # (nothing written on a CRC failure)
    pool.pack(0, [(3, 0)])  # (expert 3: the intact entry)
    assert np.array_equal(pool.out[0:RUN], _want(0, 3))
    pool.pack(0, [(3, 64)])
    assert r.crc_checked == 1 and r.hits == 2  # (the CRC of an entry is checked once)
    os.truncate(out, 4096 + 10)
    pool.out[128:128 + RUN] = 0x33
    with pytest.raises(RS.SidecarError, match="short read"):
        pool.pack(0, [(1, 128)])  # (expert 1: a fresh entry, not the checked expert 3)
    assert (pool.out[128:128 + RUN] == 0x33).all()


def test_dio_open_failure_latches(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """An O_DIRECT open refused by the filesystem (EINVAL, as tmpfs does) latches the buffered path: the entries are
    read buffered, the fallback is counted once, and later reads stay buffered (no more O_DIRECT opens)."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    _out, man, _, g = _write(tmp_path, {0: [3, 1]})
    real = os.open
    tries: list[int] = []

    def no_direct(path: object, flags: int, *a: object, **kw: object) -> int:
        if flags & os.O_DIRECT:
            tries.append(flags)
            raise OSError(22, os.strerror(22))
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", no_direct)
    pool = Pool(FakeImage(), g, sidecar=man, sidecar_direct=True)
    pool.pack(0, [(3, 0), (1, 64)])
    r = pool.sidecar_reader
    assert r.want_direct and not r.direct and r.dio_fallbacks == 1 and "open O_DIRECT" in (r.direct_reason or "")
    assert r.dio_reads == 0 and r.buffered_reads == 2 and r.bytes == 2 * RUN and r.crc_checked == 2
    assert np.array_equal(pool.out[0:RUN], _want(0, 3)) and np.array_equal(pool.out[64:64 + RUN], _want(0, 1))
    pool.pack(0, [(3, 128)])
    assert len(tries) == 1  # (latched: no second O_DIRECT open)
    assert r.dio_fallbacks == 1 and r.buffered_reads == 3
    assert "O_DIRECT fallback to buffered" in pool.stats()


def test_dio_read_failure_latches(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """An O_DIRECT descriptor opened but the first aligned read refused (EINVAL: a filesystem that takes O_DIRECT at
    open only) latches the buffered path and reads the entry buffered; the direct read is tried once."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    _out, man, _, g = _write(tmp_path, {0: [3, 1]})
    real_preadv = os.preadv
    dfd: list[int] = []
    real_open = os.open

    def track(path: object, flags: int, *a: object, **kw: object) -> int:
        fd = real_open(path, flags, *a, **kw)
        if isinstance(path, str) and path.endswith(".bin") and flags & os.O_DIRECT:
            dfd.append(fd)
        return fd

    def bad_preadv(fd: int, bufs: list, off: int) -> int:
        if fd in dfd:
            raise OSError(22, os.strerror(22))
        return real_preadv(fd, bufs, off)

    monkeypatch.setattr(os, "open", track)
    pool = Pool(FakeImage(), g, sidecar=man, sidecar_direct=True)
    if not pool.sidecar_reader.direct:
        pytest.skip("O_DIRECT refused at open here")
    monkeypatch.setattr(os, "preadv", bad_preadv)
    pool.pack(0, [(3, 0), (1, 64)])
    r = pool.sidecar_reader
    assert not r.direct and r.dio_fallbacks == 1 and "pread O_DIRECT" in (r.direct_reason or "")
    assert r.dio_reads == 0 and r.buffered_reads == 2 and r.bytes == 2 * RUN and r.crc_checked == 2
    assert np.array_equal(pool.out[0:RUN], _want(0, 3)) and np.array_equal(pool.out[64:64 + RUN], _want(0, 1))
    pool.pack(0, [(3, 128)])
    assert r.dio_fallbacks == 1 and r.buffered_reads == 3
    assert "O_DIRECT fallback to buffered" in pool.stats()


def test_direct_ok_staging_alignment(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the filesystem takes O_DIRECT (otherwise skip): the staging buffer is 4096-aligned and at least
    ``align_up(nbytes)`` bytes, the entry is read through the O_DIRECT descriptor, and the slot run (whose address is
    not aligned: see ``Pool``) gets the entry's bytes."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    out, man, _m, g = _write(tmp_path, {0: [3]})
    try:
        fd = os.open(out, os.O_RDONLY | os.O_DIRECT)
        os.close(fd)
    except OSError:
        pytest.skip("O_DIRECT not supported here")
    pool = Pool(FakeImage(), g, sidecar=man, sidecar_direct=True)
    r = pool.sidecar_reader
    pool.pack(0, [(3, 17)])  # (at 17: an unaligned slot run)
    if not r.direct:
        pytest.skip(f"O_DIRECT latched: {r.direct_reason}")
    assert r.dio_reads == 1 and r.dio_bytes == RUN and r.buffered_reads == 0
    buf = r._buf
    assert buf is not None and buf.ctypes.data % RS.ALIGN == 0 and buf.size >= RUN
    assert pool.out.ctypes.data % RS.ALIGN != 0
    assert np.array_equal(pool.out[17:17 + RUN], _want(0, 3))
    assert (pool.out[17 + RUN:17 + 2 * RUN] == 0xAB).all()


def test_pool_sidecar_argument_errors(tmp_path: object) -> None:
    """``ExpertPool(sidecar=...)`` takes a manifest path or a loaded ``Sidecar``; ``sidecar_direct`` without a sidecar is
    inert; a missing manifest is FileNotFoundError, a manifest whose entries were edited by hand is a ValueError; a
    ``Sidecar`` loaded for another image is refused."""
    _out, man, _, g = _write(tmp_path, {0: [3]})
    pool = Pool(FakeImage(), g)
    assert pool.sidecar_reader is None and pool.sidecar_direct is False
    with pytest.raises(FileNotFoundError):
        Pool(FakeImage(), g, sidecar=os.path.join(str(tmp_path), "nope.json"))
    bad = os.path.join(str(tmp_path), "bad.json")
    with open(man, encoding="utf-8") as f:
        doc = json.load(f)
    doc["entries"][0]["expert"] = 4
    with open(bad, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    with pytest.raises(ValueError, match="digest"):
        Pool(FakeImage(), g, sidecar=bad)
    pool = Pool(FakeImage(), g, sidecar=RS.load_sidecar(man, image=FakeImage(), gguf=g))
    pool.pack(0, [(3, 0)])
    assert np.array_equal(pool.out[0:RUN], _want(0, 3))
    with pytest.raises(ValueError, match="slots"):
        RS.load_sidecar(man, image=FakeImage(slots={0: 8, 1: 2, 2: 2}))
    sc = RS.load_sidecar(man, image=FakeImage())
    with pytest.raises(ValueError, match="slots"):
        Pool(FakeImage(slots={0: 8, 1: 2, 2: 2}), g, sidecar=sc)  # (a loaded Sidecar is checked against the pool's image)


def test_format_single_definition() -> None:
    """The format is defined once in ``artlite.moe.sidecar``; ``models.moe_sidecar`` re-exports it (the builder and
    the runtime agree on MAGIC, VERSION, ALIGN and the layout)."""
    assert (S.MAGIC, S.VERSION, S.ALIGN) == (RS.MAGIC, RS.VERSION, RS.ALIGN)
    assert S.SlotLayout is RS.SlotLayout and S.layout_of_image is RS.layout_of_image
    assert S.load_manifest is RS.load_manifest and S.check_model_files is RS.check_model_files
    assert S.manifest_digest is RS.manifest_digest and S.model_files is RS.model_files
    assert S._pack_expert is not None and S.build is not None


def test_cli_args() -> None:
    """The parsers accept --moe-sidecar MANIFEST and --moe-direct (a flag, default off) in cli, bench and server."""
    from models import bench, cli
    from models.server import cli_options

    a = cli.arg_parser().parse_args(["-m", "x.gguf"])
    assert a.moe_sidecar is None and a.moe_direct is False
    a = cli.arg_parser().parse_args(["-m", "x.gguf", "--moe-sidecar", "m.json", "--moe-direct"])
    assert a.moe_sidecar == "m.json" and a.moe_direct is True
    a = bench.arg_parser().parse_args(["-m", "x.gguf", "--moe-sidecar", "m.json", "--moe-direct"])
    assert a.moe_sidecar == "m.json" and a.moe_direct is True
    a = cli_options.arg_parser(env=False).parse_args(["--moe-sidecar", "m.json", "--moe-direct"])
    assert a.moe_sidecar == "m.json" and a.moe_direct is True


def test_pack_digest_refuses_other_packer(tmp_path: object) -> None:
    """The manifest's pack_digest is checked against the image's current packing fingerprint; a sidecar built with
    another packer/tile layout is refused, and the builder/runtime fingerprints agree."""
    from artlite.moe.sidecar import pack_digest
    from models.moe_sidecar import pack_digest as builder_digest
    _out, _man, m, g = _write(tmp_path, {0: [1]})
    img = FakeImage()
    assert builder_digest(img) == pack_digest(img) and m["pack_digest"] == pack_digest(img)
    m2 = json.loads(json.dumps(m))
    m2["pack_digest"] = "0" * 64
    m2["digest"] = S.manifest_digest(m2)
    man2 = str(tmp_path) + "/bad.json"
    with open(man2, "w") as f:
        json.dump(m2, f)
    with pytest.raises(ValueError, match="pack_digest"):
        RS.load_sidecar(man2, image=img, gguf=g)


def test_model_file_mtime_is_soft(tmp_path: object) -> None:
    """A model file moved/copied (mtime or inode changed, same name and size) loads with a warning by default; strict
    mode refuses it. A size change is always refused."""
    import os
    _out, man, _m, g = _write(tmp_path, {0: [1]})
    p = g.shards[0][0]
    os.utime(p, (1, 1))
    sc = RS.load_sidecar(man, image=FakeImage(), gguf=g)
    assert sc.warnings and "mtime_ns" in sc.warnings[0]
    with pytest.raises(ValueError, match="mtime_ns"):
        RS.load_sidecar(man, image=FakeImage(), gguf=g, strict=True)
    with open(p, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="size"):
        RS.load_sidecar(man, image=FakeImage(), gguf=g)


def test_sidecar_drop_reads_and_counts(tmp_path: object) -> None:
    """A reader with ``drop=True`` issues POSIX_FADV_DONTNEED for each buffered entry after reading it (counted in
    ``dropped``) and still returns the correct bytes; the default reader does not drop."""
    import os as _os
    _out, man, _m, g = _write(tmp_path, {0: [3]})
    im = FakeImage()
    pool = Pool(im, g, sidecar=man, sidecar_direct=False, sidecar_drop=True)
    pool.pack(0, [(3, 0)])
    assert np.array_equal(pool.out[:RUN], _want(0, 3))
    r = pool.sidecar_reader
    assert r.drop == (_os.posix_fadvise is not None if hasattr(_os, "posix_fadvise") else False)
    assert r.dropped == (1 if hasattr(_os, "posix_fadvise") else 0)
    assert "page cache dropped" in pool.stats() or not hasattr(_os, "posix_fadvise")


def test_read_many_merges_adjacent_entries(tmp_path: object) -> None:
    """Consecutive sidecar entries (4096-aligned runs, offset adjacent) read as one run (max ``merge``); non-aligned
    fake runs fall back to single reads."""
    _out, man, _m, g = _write(tmp_path, {0: [1, 2, 3, 4]})
    im = FakeImage()
    pool = Pool(im, g, sidecar=man, sidecar_merge=4)
    pool.pack(0, [(1, 0), (2, 64), (3, 128), (4, 192)], release=False)
    for e, at in ((1, 0), (2, 64), (3, 128), (4, 192)):
        assert np.array_equal(pool.out[at:at + RUN], _want(0, e))
    r = pool.sidecar_reader
    assert r.hits == 4 and r.crc_checked == 4 and r.merged_runs == 0  # (64-byte fake runs: not 4096-aligned)

    # (aligned 4096-byte runs: build a real sidecar with 4096-byte entries and merge 4 adjacent entries)
    import zlib

    from artlite.moe.sidecar import Entry, SidecarReader
    out = str(tmp_path) + "/m.bin"
    payload = b"".join(bytes([(i * 17 + 1) & 0xFF]) * 4096 for i in range(4))
    with open(out, "wb") as f:
        f.write(payload)
    ents = [Entry(0, e, i * 4096, 4096, zlib.crc32(payload[i * 4096:(i + 1) * 4096]) & 0xFFFFFFFF)
            for i, e in enumerate((1, 2, 3, 4))]
    sc_obj = SimpleNamespace(sidecar=out, size=len(payload),
                             entries={(e.layer, e.expert): e for e in ents})
    rd2 = SidecarReader(sc_obj, direct=False)
    dsts = [np.zeros(4096, np.uint8) for _ in ents]
    rd2.read_many(list(zip(ents, dsts, strict=True)), merge=4)
    assert rd2.merged_runs == 1 and rd2.hits == 4 and rd2.crc_checked == 4
    for i, d in enumerate(dsts):
        assert (d == ((i * 17 + 1) & 0xFF)).all()


def test_full_coverage_sidecar_with_extra_prefetch_slots(tmp_path: object) -> None:
    """A coverage=all sidecar (built for the base slots) loads on an image with extra prefetch slots: slots and slab
    offsets differ, but run_bytes/slab stride/bytes/entries fit (expert -> slot-run bytes are the same)."""
    _out, _man, m, g = _write(tmp_path, {0: [3, 1], 2: [5]})
    m2 = json.loads(json.dumps(m))
    m2["coverage"] = "all"
    m2["digest"] = S.manifest_digest(m2)
    man2 = str(tmp_path) + "/full.json"
    with open(man2, "w") as f:
        json.dump(m2, f)
    img = FakeImage(slots={0: 6, 1: 4, 2: 4})  # (base slots 4/2/2 + 2 prefetch)
    sc = RS.load_sidecar(man2, image=img, gguf=g)
    assert len(sc) == 3
    pool = Pool(img, g, sidecar=man2)
    pool.pack(0, [(3, 0)])
    assert np.array_equal(pool.out[:RUN], _want(0, 3))


def test_sidecar_nocrc_skips_verification(tmp_path: object) -> None:
    """verify=False trusts an offline-verified sidecar: a corrupted entry is read without the CRC32 error and
    crc_checked stays 0 (the default still raises)."""
    _out, man, _m, g = _write(tmp_path, {0: [3]})
    pool = Pool(FakeImage(), g, sidecar=man, sidecar_direct=False, sidecar_verify=False)
    pool.pack(0, [(3, 0)])
    assert np.array_equal(pool.out[:RUN], _want(0, 3))
    assert pool.sidecar_reader.crc_checked == 0 and not pool.sidecar_reader.verify
    assert "CRC off" in pool.stats()


def _aligned_sidecar(tmp_path: object, n: int = 4, size: int = 4096) -> tuple:
    """A sidecar file of ``n`` 4096-byte entries (file offset i * 4096, entry expert i + 1) with their Entry tuples."""
    import zlib

    from artlite.moe.sidecar import Entry

    path = str(tmp_path) + "/native.bin"
    payload = b"".join(bytes([(i * 17 + 1) & 0xFF]) * size for i in range(n))
    with open(path, "wb") as f:
        f.write(payload)
    ents = [Entry(0, i + 1, i * size, size, zlib.crc32(payload[i * size:(i + 1) * size]) & 0xFFFFFFFF)
            for i in range(n)]
    return path, ents, payload


def _aligned_out(n: int, size: int = 4096) -> np.ndarray:
    """A 4096-aligned uint8 buffer of n * size bytes (the direct-to-slot BO's alignment)."""
    pad = np.zeros(n * size + RS.ALIGN, np.uint8)
    a0 = (-pad.ctypes.data) % RS.ALIGN
    return pad[a0:a0 + n * size]


def test_read_batch_native_direct_to_slot(tmp_path: object) -> None:
    """``SidecarReader.read_batch``: one native ``_native.FileReads`` batch reads the entries O_DIRECT straight into
    aligned slot runs (no staging copy, no Python pool), counts them, checks their CRC once; bytes equal the file,
    the bytes around the runs stay as they were; a second batch of the same entries checks no CRC again."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    path, ents, payload = _aligned_sidecar(tmp_path, 4)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        os.close(fd)
    except OSError:
        pytest.skip("O_DIRECT not supported here")
    sc_obj = SimpleNamespace(sidecar=path, size=len(payload), entries={(0, e.expert): e for e in ents})
    rd = SidecarReader(sc_obj, direct=True)
    if not rd.direct:
        pytest.skip(f"O_DIRECT latched: {rd.direct_reason}")
    pad = np.full(4 * 4096 + 2 * RS.ALIGN, 0x5A, np.uint8)
    a0 = (-pad.ctypes.data) % RS.ALIGN
    out = pad[a0:a0 + 4 * 4096]
    items = [(e, out[i * 4096:(i + 1) * 4096]) for i, e in enumerate(ents)]
    assert rd.read_batch(items, out)
    for i in range(4):
        assert np.array_equal(out[i * 4096:(i + 1) * 4096], np.frombuffer(payload[i * 4096:(i + 1) * 4096], np.uint8))
    assert (pad[:a0] == 0x5A).all() and (pad[a0 + 4 * 4096:] == 0x5A).all()
    assert rd.native_batches == 1 and rd.native_bytes == 4 * 4096 and rd.crc_checked == 4
    assert rd.direct_to_slot == 4 and rd.dio_reads == 4 and rd.dio_bytes == 4 * 4096 and rd.hits == 4
    assert rd.bytes == 4 * 4096 and rd._direct_slot_ok is True
    assert "native batches 1" in rd.stats()
    rd.read_batch(items, out)  # (again: the CRC is checked once per entry)
    assert rd.crc_checked == 4 and rd.native_batches == 2
    rd.close()


def test_read_batch_refuses_unaligned_and_bad_crc(tmp_path: object) -> None:
    """``read_batch`` returns False (nothing read, the caller's per-entry path) for an unaligned run, a short run or
    an entry whose padded read would pass the file end; a CRC32 mismatch raises ``SidecarError`` like the per-entry
    path (the slot is not handed back as read)."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    path, ents, payload = _aligned_sidecar(tmp_path, 2)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        os.close(fd)
    except OSError:
        pytest.skip("O_DIRECT not supported here")
    sc_obj = SimpleNamespace(sidecar=path, size=len(payload), entries={(0, e.expert): e for e in ents})
    rd = SidecarReader(sc_obj, direct=True)
    if not rd.direct:
        pytest.skip(f"O_DIRECT latched: {rd.direct_reason}")
    out = _aligned_out(2)
    assert not rd.read_batch([(ents[0], out[16:4096 + 16])], out)  # (unaligned run: refused, nothing counted)
    assert not rd.read_batch([(ents[0], out[:100])], out)  # (too short for the padded read)
    assert rd.native_batches == 0 and rd.hits == 0 and rd.crc_checked == 0
    # (a CRC mismatch: the entry's manifest CRC is wrong)
    from artlite.moe.sidecar import Entry
    bad = Entry(0, 1, ents[0].offset, ents[0].nbytes, ents[0].crc32 ^ 1)
    sc_obj.entries[(0, 1)] = bad
    with pytest.raises(RS.SidecarError):
        rd.read_batch([(bad, out[:4096])], out)
    rd.close()


class BigImage(FakeImage):
    """FakeImage with 8192-byte expert runs (two 2048-byte halves, a 4096-byte stride): 4096-aligned slot runs, so the
    native direct batch can take the slots."""

    def __init__(self, E: int = 8, slots: dict[int, int] | None = None) -> None:
        self.E = E
        self.slots = slots or {0: 4}
        self.slabs = []
        off = 4096
        for L, c in self.slots.items():
            base = off
            for i, name in enumerate(("exp_gu", "exp_down")):
                self.slabs.append(SimpleNamespace(layer=L, name=name, cols=2 * E, col_bytes=2048,
                                                  col_stride=4096, offset=base + i * 2048,
                                                  blocks=[SimpleNamespace(tensors=(f"blk.{L}.slab{i}",))]))
            off += 2 * c * 8192
        self.pool = self.slots[0]
        self.nbytes = off


def test_pack_uses_native_batch_when_direct_aligned(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """``ExpertPool.pack`` with 4096-aligned slot runs and a direct sidecar takes the native batch (one call per
    pack, the entries' bytes right, the counters counted once); the bytes around the slots stay untouched."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    img = BigImage()
    try:
        g = _model(tmp_path)
        lay = S.layout_of_image(img)
        out = os.path.join(str(tmp_path), "big.bin")
        man = os.path.join(str(tmp_path), "big.json")
        S._write_sidecar(img, lay, {0: [1, 2, 3]}, out=out, manifest=man, files=S.model_files(g),
                         n_experts=8, slots=4, slot_plan=None)
    except Exception as e:  # noqa: BLE001 (builder details outside this path's scope: the sidecar tests above cover it)
        pytest.skip(f"sidecar builder could not lay out the aligned image: {e}")
    try:
        fd = os.open(out, os.O_RDONLY | os.O_DIRECT)
        os.close(fd)
    except OSError:
        pytest.skip("O_DIRECT not supported here")

    class APool(P.ExpertPool):
        def __init__(self, image: FakeImage, gguf: FakeGGUF, **kw: object) -> None:
            pad = np.full(image.nbytes + RS.ALIGN, 0x5A, np.uint8)
            a0 = (-pad.ctypes.data) % RS.ALIGN
            self._pad = pad
            kw.setdefault("direct", False)  # (the fake GGUF has no tensor sizes for ``direct_reads``' auto mode)
            super().__init__(image, gguf, pad[a0:a0 + image.nbytes], 0, **kw)

    pool = APool(img, g, sidecar=man, sidecar_direct=True)
    r = pool.sidecar_reader
    if not r.direct:
        pytest.skip(f"O_DIRECT latched: {r.direct_reason}")
    assert pool.out.ctypes.data % RS.ALIGN == 0
    calls: list[int] = []
    orig = r.read_batch

    def rec(items: list, buf: np.ndarray) -> bool:
        calls.append(len(items))
        return orig(items, buf)

    r.read_batch = rec  # type: ignore[method-assign]
    pool.pack(0, [(1, 0), (2, 8192), (3, 16384)], release=False)
    assert calls == [3]
    with open(out, "rb") as f:
        raw = np.frombuffer(f.read(), np.uint8)
    for e, at in ((1, 0), (2, 8192), (3, 16384)):
        entry = r.sidecar.entries[(0, e)]
        assert np.array_equal(pool.out[at:at + 8192], raw[entry.offset:entry.offset + 8192])
    assert r.native_batches == 1 and r.hits == 3 and r.crc_checked == 3 and pool.sidecar_hits == 3
    assert (pool.out[24576:32768] == 0x5A).all()  # (the fourth, unused run untouched)
    pool.close()


def test_file_reads_read_sync_matches_read(tmp_path: object) -> None:
    """``_native.FileReads.read_sync`` reads the same ranges as ``read`` (on the calling thread) and enforces the same
    alignment / bounds rules."""
    from artlite import _native

    path = str(tmp_path) + "/fr.bin"
    data = np.arange(3 * 8192, dtype=np.uint8)  # 3 chunks of 8192 bytes
    with open(path, "wb") as f:
        f.write(data.tobytes())
    A = _native.FileReads.ALIGN
    fr = _native.FileReads([path], True, 4)
    if not fr.direct:
        pytest.skip("O_DIRECT not accepted here")
    out_sync = _aligned_out(3, 8192)
    out_async = _aligned_out(3, 8192)
    reads = np.array([[0, 0, 8192, 0], [0, 8192, 8192, 8192], [0, 16384, 8192, 16384]], np.int64)
    fr.read_sync(out_sync, reads)
    fr.read(out_async, reads)
    assert np.array_equal(out_sync, out_async) and np.array_equal(out_sync, data)
    with pytest.raises(_native.Error):  # (an unaligned offset: the same rule as read)
        fr.read_sync(out_sync, np.array([[0, 1, 4096, 0]], np.int64))
    with pytest.raises(_native.Error):  # (past the end of the file)
        fr.read_sync(out_sync, np.array([[0, A * 6, A, 0]], np.int64))


def test_read_batch_sync_path_and_threshold(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """A small batch (<= 16 entries and <= ARTLITE_MOE_NATIVE_SYNC_MB) goes through ``read_sync`` on the calling
    thread; a larger one through ``read``; both read the entries' bytes, count in ``native_sync_batches`` and
    ``native_batches``; ``MOE_NATIVE_SYNC_MB=0`` sends the small batch over the threads too."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    path, ents, payload = _aligned_sidecar(tmp_path, 4)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        os.close(fd)
    except OSError:
        pytest.skip("O_DIRECT not supported here")
    sc_obj = SimpleNamespace(sidecar=path, size=len(payload), entries={(0, e.expert): e for e in ents})
    rd = SidecarReader(sc_obj, direct=True)
    if not rd.direct:
        pytest.skip(f"O_DIRECT latched: {rd.direct_reason}")
    monkeypatch.setenv("ARTLITE_MOE_NATIVE_SYNC_MB", "24")
    out = _aligned_out(4)
    items = [(e, out[i * 4096:(i + 1) * 4096]) for i, e in enumerate(ents)]
    rd.read_batch(items, out)
    assert np.array_equal(out, np.frombuffer(payload, np.uint8))
    assert rd.native_batches == 1 and rd.native_sync_batches == 1 and rd.native_bytes == 4 * 4096
    assert "sync)" in rd.stats()
    # (an over-threshold batch: 4 * 4096 = 16 KB > 0 MB: the worker threads)
    monkeypatch.setenv("ARTLITE_MOE_NATIVE_SYNC_MB", "0")
    out2 = _aligned_out(4)
    items2 = [(e, out2[i * 4096:(i + 1) * 4096]) for i, e in enumerate(ents)]
    rd.read_batch(items2, out2)
    assert np.array_equal(out2, np.frombuffer(payload, np.uint8))
    assert rd.native_batches == 2 and rd.native_sync_batches == 1
    rd.close()


def test_pack_small_batch_uses_sync(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """``ExpertPool.pack`` with aligned slots and a small batch takes the sync native read (no Python pool)."""
    if not getattr(os, "O_DIRECT", 0):
        pytest.skip("no O_DIRECT on this platform")
    img = BigImage()
    g = _model(tmp_path)
    lay = S.layout_of_image(img)
    out = os.path.join(str(tmp_path), "big2.bin")
    man = os.path.join(str(tmp_path), "big2.json")
    S._write_sidecar(img, lay, {0: [1, 2]}, out=out, manifest=man, files=S.model_files(g),
                     n_experts=8, slots=4, slot_plan=None)
    try:
        fd = os.open(out, os.O_RDONLY | os.O_DIRECT)
        os.close(fd)
    except OSError:
        pytest.skip("O_DIRECT not supported here")

    class APool(P.ExpertPool):
        def __init__(self, image: FakeImage, gguf: FakeGGUF, **kw: object) -> None:
            pad = np.full(image.nbytes + RS.ALIGN, 0x5A, np.uint8)
            a0 = (-pad.ctypes.data) % RS.ALIGN
            self._pad = pad
            kw.setdefault("direct", False)  # (the fake GGUF has no tensor sizes for ``direct_reads``' auto mode)
            super().__init__(image, gguf, pad[a0:a0 + image.nbytes], 0, **kw)

    monkeypatch.setenv("ARTLITE_MOE_NATIVE_SYNC_MB", "24")
    pool = APool(img, g, sidecar=man, sidecar_direct=True)
    r = pool.sidecar_reader
    if not r.direct:
        pytest.skip(f"O_DIRECT latched: {r.direct_reason}")
    pool.pack(0, [(1, 0), (2, 8192)], release=False)
    assert r.native_batches == 1 and r.native_sync_batches == 1
    assert pool.sidecar_hits == 2 and pool.sidecar_fallback == 0
    pool.close()
