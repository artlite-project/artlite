"""Offline packed MoE expert sidecar: a binary file of packed experts (one contiguous, 4096-aligned entry per
(layer, expert) the pool's slot layout would hold) plus a JSON manifest, for the O_DIRECT expert read path.

For each (layer L, expert e) in the chosen hot set the entry is *exactly* what ``ExpertPool.pack`` writes into a slot
of layer L's pooled image: ``TileImage.place(img.expert_blocks(L), [(e, 0)])`` packed by ``_pack_tiles`` into a
buffer of ``img.run_bytes`` bytes (the image's slot stride, two halves: exp_gu then exp_down). The entry's internal
layout is therefore the slot layout byte for byte (the same 890880-byte halves, the same padding past the last tile),
so a runtime can read one entry into a 4096-aligned staging buffer and copy ``run_bytes`` to its slot.

Only the hot experts are baked (``--experts-file``: the ``--moe-prewarm`` JSON ``{layer: [expert ids]}``, the same
ranking the pool's prewarm takes; a layer not listed bakes none, at most slots[L] experts, ids ranked, deduped and
checked). Other experts stay on the original pack-from-GGUF path. The manifest ties the sidecar to its model files
(names, sizes, inode, mtime in ns, split count) and to the slot layout (slots or the per-layer slot plan, per-layer
``run_bytes``, slab names/offsets/strides/bytes); entries are 4096-aligned, each with a CRC32 (zlib.crc32 over its
``run_bytes`` bytes; the gaps between entries are zero padding, not covered). A per-layer entry_bytes override is
for tests only (the default is the layer's ``run_bytes``, a whole slot run).

The runtime reads it: ``artlite.moe.sidecar`` (the format's single definition, which this module imports: ``MAGIC``,
``VERSION``, ``ALIGN``, the layout, ``load_manifest``, ``check_model_files``, ``manifest_digest``) validates a manifest
against the pooled image and the model's shards, and ``ExpertPool`` (``--moe-sidecar`` [``--moe-direct``]) fills its
slots from it. This module builds, inspects and verifies it offline::

    python -m models.moe_sidecar build -m Qwen4-...-00001-of-00002.gguf --slots 128 --out sidecar.bin \
        --manifest sidecar.json [--experts-file prewarm.json] [--n-experts 256] [--threads 8] [--force]
    python -m models.moe_sidecar inspect --manifest sidecar.json
    python -m models.moe_sidecar verify --manifest sidecar.json [--full] [--experts L:e,...] [--threads 8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from artlite.decode.image import _pack_tiles
from artlite.gguf_model import GGUFFile
from artlite.moe.pool import PACK_ROWS

# (the format's single definition: ``artlite.moe.sidecar``, which also holds the runtime's validation and read path)
from artlite.moe.sidecar import (
    ALIGN,
    MAGIC,
    VERSION,
    SlotLayout,
    _align_up,
    _load_json,
    _parse_expert_lists,
    _parse_int_map,
    check_model_files,
    layout_of_image,
    load_manifest,
    manifest_digest,
    model_files,
    pack_digest,
)


def _pack_expert(image: Any, blocks: list[Any], L: int, e: int, nbytes: int, threads: int = 0) -> np.ndarray:
    """One expert's slot bytes: a zeroed ``nbytes`` buffer packed with ``place(blocks, [(e, 0)])``."""
    buf = np.zeros(int(nbytes), np.uint8)
    _pack_tiles(buf, image.place(blocks, [(e, 0)]), threads=threads, item_rows=PACK_ROWS)
    return buf


def _write_sidecar(
    image: Any,
    lay: SlotLayout,
    plans: dict[int, list[int]],
    *,
    out: str,
    manifest: str,
    files: list[dict[str, Any]],
    n_experts: int,
    slots: int,
    slot_plan: dict[int, int] | None,
    threads: int = 0,
    force: bool = False,
    progress: Any = None,
    release: Any = None,
    model_path: str = "",
    general_name: str = "",
    split_count: int = 1,
    entry_bytes: dict[int, int] | None = None,
    coverage: str = "slots",
) -> dict[str, Any]:
    """Write the sidecar binary and manifest for ``plans`` (validated ``{layer: [expert ids]}``) of a slot layout.
    ``entry_bytes``: per layer the entry's bytes (default: the layout's ``run_bytes``: the slot-shaped run)."""
    if os.path.exists(out) and not force:
        raise FileExistsError(f"{out}: exists (use --force to overwrite)")
    if os.path.exists(manifest) and not force:
        raise FileExistsError(f"{manifest}: exists (use --force to overwrite)")
    layers = lay.layers
    entries: list[dict[str, Any]] = []
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    tmp = out + f".tmp.{os.getpid()}"
    blocks_of = {L: image.expert_blocks(L) for L in layers if plans.get(L)}
    try:
        with open(tmp, "wb") as fh:
            for L in layers:
                n = int((entry_bytes or lay.run_bytes)[L])
                for e in plans.get(L, []):
                    buf = _pack_expert(image, blocks_of[L], L, e, n, threads)
                    off = fh.tell()
                    if off % ALIGN:
                        raise AssertionError(f"{out}: entry offset {off} is not {ALIGN}-aligned")
                    fh.write(memoryview(buf).cast("B"))
                    if pad := _align_up(n) - n:
                        fh.write(b"\0" * pad)
                    entries.append({"layer": int(L), "expert": int(e), "offset": int(off), "nbytes": int(n),
                                    "crc32": zlib.crc32(buf) & 0xffffffff})
                    if progress is not None:
                        progress(L, e, n, off)
                if release is not None and plans.get(L):
                    release(L, blocks_of[L])
        os.replace(tmp, out)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    man: dict[str, Any] = {
        "magic": MAGIC, "version": VERSION, "align": ALIGN,
        "sidecar": os.path.abspath(out),
        "model": {"files": files, "split_count": int(split_count), "path": model_path,
                  "general.name": general_name},
        "layout": {"kind": "pool-slots",
                   "slots": (int(slots) if slots else None),
                   "slot_plan": ({str(L): int(c) for L, c in slot_plan.items()} if slot_plan else None),
                   "run_bytes": {str(L): int(n) for L, n in lay.run_bytes.items()},
                   "layers": {str(L): lay.layer_dict(L) for L in layers}},
        "n_experts": int(n_experts), "layers": [int(L) for L in layers],
        "coverage": coverage,
        "count": len(entries), "entries_bytes": int(os.path.getsize(out)),
        "entries": entries,
        "pack_digest": pack_digest(image),
        "pack_rows": int(PACK_ROWS),
    }
    man["digest"] = manifest_digest(man)
    mtmp = manifest + f".tmp.{os.getpid()}"
    try:
        with open(mtmp, "w", encoding="utf-8") as fh:
            json.dump(man, fh, indent=1)
            fh.write("\n")
        os.replace(mtmp, manifest)
    except BaseException:
        try:
            os.unlink(mtmp)
        except OSError:
            pass
        raise
    return man


def build(
    model: str,
    *,
    out: str,
    manifest: str,
    slots: int = 0,
    slot_plan: dict[int, int] | None = None,
    experts: dict[int, list[int]] | None = None,
    n_experts: int | None = None,
    threads: int = 0,
    extra_d: list[str] | None = None,
    force: bool = False,
    progress: Any = None,
    coverage: str = "slots",
) -> dict[str, Any]:
    """Bake the sidecar: the hot experts of every MoE layer (``experts``: ``{layer: [expert ids]}``, ranked, deduped
    and valid ids only, at most the layer's slots; ``None``: the first ``slots`` experts of every layer) into ``out``
    (a binary file, entries 4096-aligned, each followed by zero padding) and write its JSON manifest. Refuses to
    overwrite an existing sidecar (or manifest) unless ``force``. Returns the manifest (a dict)."""
    if os.path.exists(out) and not force:
        raise FileExistsError(f"{out}: exists (use --force to overwrite)")
    if os.path.exists(manifest) and not force:
        raise FileExistsError(f"{manifest}: exists (use --force to overwrite)")
    if bool(slots) == bool(slot_plan):
        raise ValueError("one of --slots or a per-layer slot plan is required")
    from artlite.model_config import QwenConfig
    from models.qwen35.image import QwenImage
    gguf = GGUFFile(model)

    cfg = QwenConfig.from_gguf(gguf)
    if not cfg.moe:
        raise ValueError(f"{model}: not an MoE model (no experts)")
    E = int(cfg.n_experts)
    if n_experts is not None and n_experts != E:
        raise ValueError(f"--n-experts {n_experts} != the model's {E}")
    pool_opt: int | dict[int, int] = int(slots) if slots else {int(L): int(c) for L, c in (slot_plan or {}).items()}
    image = QwenImage(gguf, cfg, mtp=False, pool=pool_opt)
    lay = layout_of_image(image)
    # (the layers the pool covers: those with slab regions)
    layers = lay.layers
    if slot_plan and set(slot_plan) != set(layers):
        raise ValueError(f"--slot-plan must list every MoE layer {layers}, got {sorted(slot_plan)}")
    for L in layers:
        c = lay.slots[L]
        if not 0 < c < E:
            raise ValueError(f"layer {L}: slots {c} must be in 1 .. {E - 1} (an expert pool)")
    if coverage not in ("slots", "all"):
        raise ValueError(f"--coverage {coverage!r} is not 'slots' or 'all'")
    # (the hot set per layer: ranked, deduped, valid ids, at most slots[L] (coverage slots) or every expert (all))
    plans: dict[int, list[int]] = {}
    if coverage == "all":
        for L in layers:
            ids = list(experts.get(L, [])) if experts is not None else []
            seen: list[int] = []
            for e in ids:
                if 0 <= e < E and e not in seen:
                    seen.append(e)
            for e in range(E):  # (the file's order first, then the remaining experts by id)
                if e not in seen:
                    seen.append(e)
            plans[L] = seen
    elif experts is None:
        for L in layers:
            plans[L] = list(range(min(E, lay.slots[L])))
    else:
        for L, ids in experts.items():
            if L not in lay.slots:
                raise ValueError(f"--experts-file: layer {L} is not an MoE layer ({layers[0]}..{layers[-1]})")
            seen: list[int] = []
            for e in ids:
                if 0 <= e < E and e not in seen:
                    seen.append(e)
            if len(seen) > lay.slots[L]:
                raise ValueError(f"--experts-file: layer {L}: {len(seen)} experts > {lay.slots[L]} slots "
                                 f"(drop experts or raise the slots; or --coverage all)")
            plans[L] = seen
        for L in layers:  # (layers the file does not mention: no hot experts, nothing baked)
            plans.setdefault(L, [])
    # (bake: each expert is packed into a fresh slot-shaped buffer by the C++ packer (``threads``), then written;
    # the layer's pages are given back after its experts)
    files_ = model_files(gguf, extra_d)

    def release(L: int, blocks: list[Any]) -> None:
        gguf.release()

    return _write_sidecar(image, lay, plans, out=out, manifest=manifest, files=files_, n_experts=E, slots=int(slots),
                          slot_plan={int(L): int(c) for L, c in slot_plan.items()} if slot_plan else None,
                          threads=threads, force=force, progress=progress, release=release, model_path=model,
                          general_name=str(gguf.meta.get("general.name", "")),
                          split_count=int(gguf.meta.get("split.count", 1)), coverage=coverage)


def _spot_pairs(m: dict[str, Any], n: int, seed: int = 0) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    entries = m["entries"]
    if not entries:
        return []
    k = min(n, len(entries))
    if k == len(entries):
        return [(int(e["layer"]), int(e["expert"])) for e in entries]
    # (one per layer first, then random: a spot check covers every layer)
    first: list[tuple[int, int]] = []
    seen: set[int] = set()
    for e in entries:
        if int(e["layer"]) not in seen:
            seen.add(int(e["layer"]))
            first.append((int(e["layer"]), int(e["expert"])))
    if len(first) >= k:
        return first[:k]
    rest = [e for e in entries if (int(e["layer"]), int(e["expert"])) not in set(first)]
    pick = rng.choice(len(rest), size=k - len(first), replace=False)
    return first + [(int(rest[int(i)]["layer"]), int(rest[int(i)]["expert"])) for i in pick]


def verify(
    manifest_path: str,
    *,
    full: bool = False,
    spot: int = 0,
    experts: list[tuple[int, int]] | None = None,
    threads: int = 0,
    sidecar: str | None = None,
    check_model: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """Verify a manifest's sidecar: every entry's offset alignment, in-bounds, and CRC32 over its ``nbytes`` bytes
    (``full``: every entry; else ``spot`` random entries, or the given (layer, expert) pairs; default: the first
    entry of each layer). With ``check_model`` (and the model path, or the manifest's ``model.path`` when it exists)
    also check the model files' names/sizes/inodes/mtimes against the manifest. Returns a report dict; raises
    ``ValueError`` on a mismatch. Without ``full``/``spot``/``experts``: the first entry of every layer."""
    m = load_manifest(manifest_path, sidecar=sidecar)
    path = sidecar or m["sidecar"]
    if not os.path.isabs(path):
        cand = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), path)
        if os.path.exists(cand):
            path = cand
    if check_model:
        mp = model or m["model"]["path"]
        gguf = GGUFFile(mp)
        check_model_files(gguf, m["model"]["files"])
    entries = m["entries"]
    by_key = {(int(en["layer"]), int(en["expert"])): en for en in entries}
    size = os.path.getsize(path)
    for en in entries:
        if int(en["offset"]) + int(en["nbytes"]) > size:
            raise ValueError(f"{path}: entry {en['layer']}:{en['expert']} runs past the file "
                             f"({en['offset']}+{en['nbytes']} > {size})")
    if full:
        todo = entries
    elif experts:
        todo = []
        for key in experts:
            if key not in by_key:
                raise ValueError(f"{manifest_path}: no entry for layer {key[0]} expert {key[1]}")
            todo.append(by_key[key])
    elif spot:
        todo = [by_key[k] for k in _spot_pairs(m, spot)]
    else:
        todo = [next(en for en in entries if int(en["layer"]) == L) for L in m.get("layers", []) if any(
            int(en["layer"]) == L for en in entries)]
    # (read in threads: pread per entry into a scratch buffer, CRC in the same thread; no O_DIRECT here: verify is
    # an offline check, the runtime's O_DIRECT path is separate)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    bad: list[tuple[int, int, int, int]] = []

    def check(en: dict[str, Any]) -> tuple[int, int, int, int]:
        n = int(en["nbytes"])
        buf = np.empty(n, np.uint8)
        mv = memoryview(buf).cast("B")
        got = 0
        while got < n:
            r = os.preadv(fd, [mv[got:]], int(en["offset"]) + got)
            if r <= 0:
                raise ValueError(f"{path}: short read at {en['offset'] + got}")
            got += r
        crc = zlib.crc32(buf) & 0xffffffff
        return int(en["layer"]), int(en["expert"]), int(en["crc32"]), crc

    try:
        if threads and len(todo) > 1:
            with ThreadPoolExecutor(int(threads)) as ex:
                results = list(ex.map(check, todo))
        else:
            results = [check(en) for en in todo]
    finally:
        os.close(fd)
    for L, e, want, got in results:
        if want != got:
            bad.append((L, e, want, got))
    if bad:
        raise ValueError(f"{path}: CRC32 mismatch in {len(bad)} entries, first {bad[0]}")
    return {"manifest": manifest_path, "sidecar": path, "checked": len(todo), "total": len(entries),
            "full": full, "ok": True, "size": size, "bytes": int(sum(int(en["nbytes"]) for en in todo))}


def inspect(manifest_path: str) -> dict[str, Any]:
    """A manifest's summary (structure validated)."""
    m = load_manifest(manifest_path)
    entries = m["entries"]
    per_layer: dict[str, int] = {}
    for en in entries:
        per_layer[str(en["layer"])] = per_layer.get(str(en["layer"]), 0) + 1
    return {"manifest": manifest_path, "magic": m["magic"], "version": m["version"], "align": m["align"],
            "model": m["model"]["files"][0]["name"] if m["model"].get("files") else None,
            "split_count": m["model"].get("split_count"), "n_experts": m.get("n_experts"),
            "slots": m["layout"].get("slots"), "slot_plan": m["layout"].get("slot_plan"),
            "run_bytes": m["layout"].get("run_bytes"), "layers": m.get("layers"),
            "count": len(entries), "entries_bytes": m.get("entries_bytes"),
            "per_layer": per_layer,
            "expert_bytes": {L: int(m["layout"]["run_bytes"][str(L)]) for L in m.get("layers", [])},
            "sample_entries": entries[:3]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="artlite-moe-sidecar", description="Offline packed MoE expert sidecar")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="bake the sidecar and its manifest")
    b.add_argument("-m", "--model", required=True, help="the model's first GGUF file (of a split one)")
    b.add_argument("-d", "--extra", action="append", default=[], help="more model files (appended to the manifest)")
    b.add_argument("--slots", type=int, default=0, help="experts per layer in the pool's slots")
    b.add_argument("--slot-plan", help="JSON {layer: slots} (like --moe-slot-plan)")
    b.add_argument("--out", required=True, help="the sidecar binary")
    b.add_argument("--manifest", required=True, help="the sidecar's JSON manifest")
    b.add_argument("--experts-file", help="JSON {layer: [expert ids]} (hot experts, --moe-prewarm's shape)")
    b.add_argument("--coverage", choices=("slots", "all"), default="slots",
                   help="slots: at most the pool's slots a layer (hot head); all: every expert of every layer "
                   "(full sidecar; with --experts-file it ranks those first)")
    b.add_argument("--n-experts", type=int, help="the model's experts (checked against the GGUF)")
    b.add_argument("--threads", type=int, default=0, help="pack threads (0: the packer's default)")
    b.add_argument("--force", action="store_true", help="overwrite an existing sidecar/manifest")
    i = sub.add_parser("inspect", help="print a manifest's summary")
    i.add_argument("--manifest", required=True)
    v = sub.add_parser("verify", help="check the sidecar's entries against the manifest (CRC32)")
    v.add_argument("--manifest", required=True)
    v.add_argument("--sidecar", help="the binary (default: the manifest's sidecar, or the manifest with .bin)")
    v.add_argument("--full", action="store_true", help="check every entry")
    v.add_argument("--spot", type=int, default=0, help="check N random entries")
    v.add_argument("--experts", help="comma-separated L:e pairs to check")
    v.add_argument("--threads", type=int, default=0)
    v.add_argument("--check-model", action="store_true", help="also check the model files against the manifest")
    v.add_argument("-m", "--model", help="the model's first file for --check-model")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        try:
            experts = _parse_expert_lists(_load_json(a.experts_file), "--experts-file") if a.experts_file else None
            plan = _parse_int_map(_load_json(a.slot_plan), "--slot-plan") if a.slot_plan else None
        except (OSError, ValueError, TypeError) as e:
            print(f"build: {e}", file=sys.stderr)
            return 1

        def done(L: int, e: int, n: int, off: int) -> None:
            print(f"  layer {L} expert {e}: {n} B at {off}", file=sys.stderr)

        m = build(a.model, out=a.out, manifest=a.manifest, slots=a.slots, slot_plan=plan, experts=experts,
                  n_experts=a.n_experts, threads=a.threads, extra_d=a.extra, force=a.force,
                  progress=done if sys.stderr.isatty() else None, coverage=a.coverage)
        print(f"built {a.manifest}: {m['count']} entries, {m['entries_bytes']} bytes", file=sys.stderr)
        return 0
    if a.cmd == "inspect":
        print(json.dumps(inspect(a.manifest), indent=1))
        return 0
    pairs = None
    if a.experts:
        pairs = []
        for part in a.experts.split(","):
            L, _, e = part.partition(":")
            if not _ or not L.strip().isdigit() or not e.strip().isdigit():
                ap.error(f"--experts: {part!r}: expected L:e")
            pairs.append((int(L), int(e)))
    try:
        r = verify(a.manifest, full=a.full, spot=a.spot, experts=pairs, threads=a.threads, sidecar=a.sidecar,
                   check_model=a.check_model, model=a.model)
    except (ValueError, OSError) as e:
        print(f"verify: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
