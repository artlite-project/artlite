"""The offline packed expert sidecar (``models.moe_sidecar``): manifest round trip, validation, 4096-byte entry
alignment, CRC32 verification (spot and full), a fake slot layout (no weights) and, with Qwen4's file when present,
one expert's sidecar entry equal to the pooled image's slot bytes for the same expert (``ExpertPool.pack``'s
``place`` + ``_pack_tiles``)."""

from __future__ import annotations

import json
import os
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.moe import sidecar as RS
from models import moe_sidecar as S
from models.qwen35.image import QwenImage

from ..model_files import require


class FakeImage:
    """A tiny ``TileImage``-like slot layout: three layers of E experts, layer 0 with 4 slots, layers 1 and 2 with
    2; each layer has two slab regions of ``SLAB`` bytes, a half's stride ``2 * SLAB`` bytes, an expert's run
    ``4 * SLAB`` bytes (two halves of [gu | down]). ``expert_blocks(L)`` is one block per slab region; ``place`` and
    the native packer are faked by the tests that need bytes."""

    SLAB = 16

    def __init__(self, E: int = 8, slots: dict[int, int] | None = None):
        self.E = E
        self.slots = slots or {0: 4, 1: 2, 2: 2}
        self.slabs = []
        off = 4096
        for L, c in self.slots.items():
            base = off
            for i, name in enumerate(("exp_gu", "exp_down")):
                self.slabs.append(SimpleNamespace(layer=L, name=name, cols=2 * E, col_bytes=self.SLAB,
                                                  col_stride=2 * self.SLAB, offset=base + i * self.SLAB))
            off += 2 * c * 2 * self.SLAB

    def pool_of(self, L: int) -> int:
        return self.slots[L]

    def expert_blocks(self, L: int) -> list[tuple[object, int]]:
        return [(r, L) for r in self.slabs if r.layer == L]

    def place(self, blocks: list[tuple[object, int]], experts: list[tuple[int, int]]) -> list[tuple]:
        """(relative offset, slab bytes, slab stride, expert, at, layer): the real ``place`` keeps the native block
        tuples; this fake carries what the fake packer needs."""
        base = blocks[0][0].offset
        return [(int(r.offset - base), int(r.col_bytes), int(r.col_stride), e, at, L)
                for r, L in blocks for e, at in experts]


def _pattern(L: int, e: int) -> int:
    return (L * 31 + e * 7 + 13) & 0xFF


def fake_pack_tiles(out: np.ndarray, blocks: list[tuple], **kw: object) -> None:
    """Fill each block's two halves (``col_bytes`` at its relative offset and at that plus ``col_stride``)."""
    assert blocks and len({b[5] for b in blocks}) == 1
    for rel, cb, stride, e, at, L in blocks:
        data = np.frombuffer(bytes([_pattern(L, e)]) * cb, np.uint8)
        out[at + rel:at + rel + cb] = data
        out[at + rel + stride:at + rel + stride + cb] = data


def _layout() -> S.SlotLayout:
    return S.layout_of_image(FakeImage())


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: object) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _write(tmp_path: object, plans: dict[int, list[int]], name: str = "s") -> tuple[str, str, dict]:
    lay = _layout()
    out = os.path.join(str(tmp_path), name + ".bin")
    man = os.path.join(str(tmp_path), name + ".json")
    m = S._write_sidecar(FakeImage(), lay, plans, out=out, manifest=man, files=[{"name": "m.gguf", "size": 1}],
                         n_experts=8, slots=4, slot_plan=None)
    return out, man, m


def test_layout_of_fake_image() -> None:
    lay = _layout()
    assert lay.layers == [0, 1, 2]
    assert lay.slots == {0: 4, 1: 2, 2: 2}
    assert lay.run_bytes == {0: 64, 1: 64, 2: 64}
    assert lay.slab_offsets[0] == [4096, 4096 + 16]
    assert lay.slab_strides[0] == [32, 32]
    assert lay.slab_names[0] == ["exp_gu", "exp_down"]


def test_write_manifest_alignment_and_crc(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """Entries are 4096-aligned (the sidecar's size is the padded sum), the manifest round-trips, and verify's full
    and spot checks pass over the faked bytes; a layer missing from the plan has no entries but stays in the layout."""
    monkeypatch.setattr(S, "_pack_tiles", fake_pack_tiles)
    out, man, m = _write(tmp_path, {0: [3, 1], 2: [5]})
    lag = _layout()
    assert m["magic"] == S.MAGIC and m["version"] == S.VERSION and m["align"] == 4096
    assert m["count"] == 3 and os.path.getsize(out) == 3 * 4096
    assert [e["offset"] for e in m["entries"]] == [0, 4096, 8192]
    assert all(e["nbytes"] == lag.run_bytes[e["layer"]] for e in m["entries"])
    assert [e["expert"] for e in m["entries"]] == [3, 1, 5]
    assert all(e["crc32"] == zlib.crc32(bytes([_pattern(e["layer"], e["expert"])]) * 64) for e in m["entries"])
    # (the padding past run_bytes is not part of the CRC; entries are separated by zero padding)
    with open(out, "rb") as f:
        raw = f.read()
    assert set(raw[64:4096]) == {0} and set(raw[4096 + 64:8192]) == {0}
    loaded = S.load_manifest(man)
    assert loaded["entries"] == m["entries"] and loaded["digest"] == m["digest"]
    assert S.inspect(man)["count"] == 3
    r = S.verify(man, full=True)
    assert r["ok"] and r["checked"] == 3 and r["total"] == 3
    assert S.verify(man, spot=2)["checked"] == 2
    assert S.verify(man, experts=[(2, 5)])["checked"] == 1 and S.verify(man, experts=[(2, 5)])["bytes"] == 64
    assert S.verify(man)["checked"] == 2  # (the first entry of each layer with entries: 0 and 2)


def test_refuses_overwrite(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(S, "_pack_tiles", fake_pack_tiles)
    out, man, _ = _write(tmp_path, {0: [1]})
    with pytest.raises(FileExistsError):
        _write(tmp_path, {0: [2]})
    man2 = _write(tmp_path, {0: [2]}, name="t")[2]
    assert man2["entries"][0]["expert"] == 2
    S._write_sidecar(FakeImage(), _layout(), {0: [2]}, out=out, manifest=man, files=[{"name": "m.gguf", "size": 1}],
                     n_experts=8, slots=4, slot_plan=None, force=True)
    assert S.verify(man, full=True)["checked"] == 1


def test_per_layer_slots(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """A per-layer slot plan: the layout's slots per layer are the plan's, the entries are capped by the layer's
    slots, and an experts file with more experts than a layer's slots is refused."""
    monkeypatch.setattr(S, "_pack_tiles", fake_pack_tiles)
    lay = _layout()
    assert lay.slots == {0: 4, 1: 2, 2: 2}
    out, man = str(tmp_path) + "/p.bin", str(tmp_path) + "/p.json"
    m = S._write_sidecar(FakeImage(), lay, {0: [1, 2], 1: [3, 4], 2: [5]}, out=out, manifest=man,
                         files=[{"name": "m.gguf", "size": 1}], n_experts=8, slots=0,
                         slot_plan={0: 4, 1: 2, 2: 2})
    assert m["layout"]["slots"] is None and m["layout"]["slot_plan"] == {"0": 4, "1": 2, "2": 2}
    assert m["layout"]["layers"]["1"]["slots"] == 2
    assert S.verify(man, full=True)["ok"]
    d = _read_json(man)
    d["layout"]["slot_plan"]["1"] = 1  # (more entries than slots: refused)
    d["digest"] = S.manifest_digest(d)
    _write_json(man + ".bad", d)
    with pytest.raises(ValueError, match="more entries than slots"):
        S.load_manifest(man + ".bad")


def test_verify_detects_corruption_and_manifest_edits(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(S, "_pack_tiles", fake_pack_tiles)
    out, man, _ = _write(tmp_path, {0: [1, 2]})
    with open(out, "r+b") as f:
        f.seek(4096 + 5)
        b = f.read(1)
        f.seek(4095 + 5)
        f.write(bytes([b[0] ^ 0xFF]))
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        S.verify(man, full=True)
    assert S.verify(man, experts=[(0, 1)])["ok"]  # (the other entry is intact)
    # (an edited entry offset or an edited digest in the manifest is refused by load_manifest)
    doc = _read_json(man)
    doc["entries"][0]["offset"] = 1
    bad = str(tmp_path) + "/bad.json"
    _write_json(bad, doc)
    with pytest.raises(ValueError, match="aligned"):
        S.load_manifest(bad)
    doc = _read_json(man)
    doc["magic"] = "NOPE"
    _write_json(bad, doc)
    with pytest.raises(ValueError, match="magic"):
        S.load_manifest(bad)
    doc = _read_json(man)
    doc["entries"][0]["expert"] = 7
    _write_json(bad, doc)
    with pytest.raises(ValueError, match="digest"):
        S.load_manifest(bad)
    doc = _read_json(man)
    doc["entries"].append(dict(doc["entries"][0]))
    doc.pop("digest", None)
    _write_json(bad, doc)
    with pytest.raises(ValueError, match="duplicate"):
        S.load_manifest(bad)


def test_model_files_check(tmp_path: object) -> None:
    """check_model_files: the manifest's file records (name, size, inode, mtime) must match the GGUF shards; a
    changed size or mtime raises."""
    p = str(tmp_path) + "/m.gguf"
    with open(p, "wb") as f:
        f.write(b"x" * 10)
    fake = SimpleNamespace(shards=[(p, None)], meta={})
    st = os.stat(p)
    files = [{"path": p, "name": "m.gguf", "size": 10, "inode": st.st_ino, "mtime_ns": st.st_mtime_ns}]
    S.check_model_files(fake, files)
    with open(p, "ab") as f:
        f.write(b"y")
    with pytest.raises(ValueError, match="size"):
        S.check_model_files(fake, files)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
    files[0]["size"] = 11
    with pytest.raises(ValueError, match="mtime"):
        S.check_model_files(fake, files)


def test_cli_build_inspect_verify(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """main()'s build/inspect/verify over the fake layout (QwenImage is replaced by a tiny fake); verify detects a
    missing entry and a truncated sidecar."""
    monkeypatch.setattr(S, "_pack_tiles", fake_pack_tiles)

    class _FakeGGUF(SimpleNamespace):
        def release(self, name: str | None = None) -> None:
            pass

    with open(str(tmp_path) + "/x.gguf", "wb") as f:
        f.write(b"GGUF")
    g = _FakeGGUF(shards=[(str(tmp_path) + "/x.gguf", None)], meta={"general.name": "fake", "split.count": 1})

    def fake_qwen(gguf: object, cfg: object, mtp: bool = False, pool: object = 0) -> FakeImage:
        return FakeImage(slots={int(L): int(c) for L, c in pool.items()} if isinstance(pool, dict)
                         else {0: int(pool), 1: int(pool), 2: int(pool)})

    monkeypatch.setattr(S, "GGUFFile", lambda path: g)
    import artlite.model_config as MC
    import models.qwen35.image as QI
    monkeypatch.setattr(MC, "QwenConfig",
                        SimpleNamespace(from_gguf=lambda gg: SimpleNamespace(moe=True, n_experts=8)))
    monkeypatch.setattr(QI, "QwenImage", fake_qwen)  # (build imports QwenImage from models.qwen35.image)
    out, man = str(tmp_path) + "/c.bin", str(tmp_path) + "/c.json"
    exp = str(tmp_path) + "/e.json"
    _write_json(exp, {"0": [2, 1]})
    assert S.main(["build", "-m", str(tmp_path) + "/x.gguf", "--slots", "4", "--out", out, "--manifest", man,
                   "--experts-file", exp, "--n-experts", "8", "--threads", "2"]) == 0
    assert S.main(["inspect", "--manifest", man]) == 0
    assert S.main(["verify", "--manifest", man, "--full"]) == 0
    assert S.main(["verify", "--manifest", man, "--experts", "0:9"]) == 1
    with open(out, "r+b") as f:
        f.truncate(100)
    with pytest.raises(ValueError, match="runs past"):
        S.verify(man, full=True)
    with pytest.raises(FileExistsError):
        S.main(["build", "-m", str(tmp_path) + "/x.gguf", "--slots", "4", "--out", out, "--manifest", man,
                "--experts-file", exp])


def test_sidecar_matches_pool_slot(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """With Qwen4's GGUF (when present): one expert of layer 0 by the build path equals the pooled image's slot
    bytes that ``ExpertPool.pack`` writes for it (``place(blocks, [(e, slot_at(L, s))])`` + ``_pack_tiles``), byte
    for byte, and is a run of ``run_bytes`` (1,781,760 bytes) with its CRC32."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    image = QwenImage(g, cfg, mtp=False, pool=128)
    lay = S.layout_of_image(image)
    assert lay.run_bytes[0] == 1781760 and lay.slots[0] == 128 and lay.layers == list(range(40))
    e = 17
    n = lay.run_bytes[0]
    want = np.zeros(n, np.uint8)
    S._pack_tiles(want, image.place(image.expert_blocks(0), [(e, 0)]), threads=4, item_rows=64)
    r = next(x for x in image.slabs if x.layer == 0)
    at = r.offset + 2 * 3 * r.col_stride
    slotout = np.zeros(at + n, np.uint8)
    S._pack_tiles(slotout, image.place(image.expert_blocks(0), [(e, at)]), threads=4, item_rows=64)
    assert np.array_equal(slotout[at:at + n], want)
    plans = {L: ([e] if L == 0 else []) for L in lay.layers}
    m = S._write_sidecar(image, lay, plans, out=str(tmp_path) + "/q.bin", manifest=str(tmp_path) + "/q.json",
                         files=S.model_files(g), n_experts=cfg.n_experts, slots=128, slot_plan=None, threads=4,
                         release=lambda L, blocks: None)
    ent = m["entries"][0]
    assert m["layout"]["run_bytes"]["0"] == n and m["entries"][0]["nbytes"] == n
    with open(str(tmp_path) + "/q.bin", "rb") as f:
        f.seek(ent["offset"])
        got = f.read(ent["nbytes"])
    assert ent["offset"] == 0 and len(got) == n and ent["nbytes"] == n
    assert np.array_equal(np.frombuffer(got, np.uint8), want)
    assert ent["crc32"] == zlib.crc32(want) & 0xFFFFFFFF
    assert S.verify(str(tmp_path) + "/q.json", full=True)["ok"]


def test_full_coverage_allows_more_entries_than_slots(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """``coverage='all'`` bakes every expert of every layer even when the pool has fewer slots (cold experts are the
    misses the sidecar is for); the manifest and runtime accept entries > slots, while coverage='slots' keeps the cap."""
    monkeypatch.setattr(S, "_pack_tiles", fake_pack_tiles)
    lay = _layout()
    out, man = str(tmp_path) + "/a.bin", str(tmp_path) + "/a.json"
    m = S._write_sidecar(FakeImage(), lay, {L: list(range(8)) for L in lay.layers}, out=out, manifest=man,
                         files=[{"name": "m.gguf", "size": 1}], n_experts=8, slots=4, slot_plan=None,
                         coverage="all")
    assert m["coverage"] == "all" and m["count"] == 24
    assert S.load_manifest(man)["coverage"] == "all"
    RS.check_layout(m, FakeImage())
    assert S.verify(man, full=True)["checked"] == 24
    # (the same entries with coverage slots are refused by the manifest cap)
    m2 = json.loads(json.dumps(m))
    m2["coverage"] = "slots"
    m2["digest"] = S.manifest_digest(m2)
    bad = man + ".bad"
    with open(bad, "w") as f:
        json.dump(m2, f)
    with pytest.raises(ValueError, match="more entries"):
        S.load_manifest(bad)
