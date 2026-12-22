"""LoRA files (artlite.lora): the keys and scales of the formats in use, each kind of change against its formula, what is
refused, and the merge into bf16 weights (_native.lora_merge) against its definition: the weights' own bfp16 values plus
the change, rounded at random to the blocks' grid, exact in the packers' blocks."""

import json
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from artlite import lora
from artlite.operators import bfp16

from .model_files import write_safetensors

MODULES = ["layers.0.proj.q", "layers.0.proj.ffn_down", "layers.1.proj.q"]


def floats(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)


def words(x: np.ndarray) -> np.ndarray:
    """fp32 values cut to bf16 words."""
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_parse() -> None:
    def parse(text: str) -> list[tuple[str, float]]:
        return lora.parse(text, lambda p: f"/m/{p}")

    assert parse("a.safetensors") == [("/m/a.safetensors", 1.0)]
    assert parse("a.st:0.5, b/c.st:-1,") == [("/m/a.st", 0.5), ("/m/b/c.st", -1.0)]
    assert parse(r"C:\x\a.st") == [(r"/m/C:\x\a.st", 1.0)] and parse(r"C:\x\a.st:2") == [(r"/m/C:\x\a.st", 2.0)]
    assert parse("") == []
    assert lora.spell(parse("a.st:0.5,b.st")) == "/m/a.st:0.5,/m/b.st"
    for bad in (":1", "a.st:nan"):
        with pytest.raises(ValueError, match="FILE or FILE:STRENGTH"):
            parse(bad)


@pytest.mark.parametrize("key", [
    "diffusion_model.layers.0.proj.q.lora_{}.weight", "lora_unet_layers_0_proj_q.lora_{}.weight",
    "transformer.layers.0.proj.q.lora_{}.weight", "base_model.model.layers.0.proj.q.lora_{}.default.weight",
    "model.diffusion_model.layers.0.proj.q.lora_{}.weight", "layers.0.proj.q.lora.{}.weight", "layers.0.proj.q.lora_{}"])
def test_keys(tmp_path: Path, key: str) -> None:
    """Every format's names give the model's module; alpha / rank scales, 1 without an alpha."""
    names = ("down", "up") if "unet" in key or "diffusion" in key or ".lora." in key else ("A", "B")
    down, up = np.ones((4, 16), np.float32), np.ones((8, 4), np.float32)
    f = write_safetensors(tmp_path / "a.safetensors", {key.format(n): a for n, a in zip(names, (down, up), strict=True)})
    (tensor, (p,)), = lora.read(f, 0.5, MODULES).items()
    assert tensor == "layers.0.proj.q.weight" and isinstance(p, lora.Pair)
    assert p.up.shape == (8, 4) and p.down.shape == (4, 16) and p.scale == 0.5


def test_scales(tmp_path: Path) -> None:
    """A kohya file's alpha, the PEFT configuration in a header and in its directory (patterns, rank-stabilized)."""
    down, up = np.ones((4, 16), np.float32), np.ones((8, 4), np.float32)
    k = "layers.{}.proj.q"
    f = write_safetensors(tmp_path / "kohya.safetensors", {f"diffusion_model.{k.format(0)}.lora_down.weight": down,
                                               f"diffusion_model.{k.format(0)}.lora_up.weight": up,
                                               f"diffusion_model.{k.format(0)}.alpha": np.array(2, np.float32)})
    assert lora.read(f, 3.0, MODULES)[f"{k.format(0)}.weight"][0].scale == 1.5
    peft = {f"{k.format(i)}.lora_{x}.weight": a for i in (0, 1) for x, a in (("A", down), ("B", up))}
    config = {"r": 4, "lora_alpha": 8, "alpha_pattern": {"layers.1.proj.q": 1}}
    f = write_safetensors(tmp_path / "header.safetensors", {f"transformer.{n}": a for n, a in peft.items()},
              {"lora_adapter_metadata": json.dumps({f"transformer.{n}": v for n, v in config.items()})})
    assert [p.scale for p, in lora.read(f, 1.0, MODULES).values()] == [2.0, 0.25]
    f = write_safetensors(tmp_path / "adapter_model.safetensors", {f"base_model.model.{n}": a for n, a in peft.items()})
    (tmp_path / "adapter_config.json").write_text(json.dumps(config | {"use_rslora": True}))
    assert [p.scale for p, in lora.read(f, 1.0, MODULES).values()] == [4.0, 0.5]


def normal(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.standard_normal(shape).astype(np.float32)


def kinds(rng: np.random.Generator, w: np.ndarray) -> dict[str, tuple[dict[str, np.ndarray], np.ndarray]]:
    """A module's tensors of each kind of change of w (24, 32), and the change at strength 0.5 by its formula."""
    up, down, a1, b1, a2, b2 = (normal(rng, *s) for s in ((24, 4), (4, 32), (24, 3), (3, 32), (24, 3), (3, 32)))
    w1, w2, wa, wb = normal(rng, 6, 4), normal(rng, 4, 8), normal(rng, 4, 2), normal(rng, 2, 8)
    m, alpha = 1 + 0.1 * normal(rng, 24, 1), np.array(2, np.float32)

    def dora(change: np.ndarray) -> np.ndarray:
        return 0.5 * (m / np.linalg.norm(w, axis=1, keepdims=True) * (w + change) - w)

    pair = {"lora_up.weight": up, "lora_down.weight": down, "alpha": alpha}
    whole = {"lokr_w1": w1, "lokr_w2": w2, "alpha": np.array(1e10, np.float32)}  # (a placeholder: no rank)
    return {
        "lora": (pair, 0.5 * 2 / 4 * up @ down),
        "lokr": (whole, 0.5 * np.kron(w1, w2)),
        "lokr_product": ({"lokr_w1": w1, "lokr_w2_a": wa, "lokr_w2_b": wb, "alpha": alpha}, 0.5 * np.kron(w1, wa @ wb)),
        "loha": ({"hada_w1_a": a1, "hada_w1_b": b1, "hada_w2_a": a2, "hada_w2_b": b2, "alpha": alpha},
                 0.5 * 2 / 3 * (a1 @ b1) * (a2 @ b2)),
        "dora": (pair | {"dora_scale": m}, dora(0.5 * up @ down)),
        "dora_lokr": (whole | {"dora_scale": m}, dora(np.kron(w1, w2))),
        "diff": ({"diff": 0.01 * w}, 0.005 * w)}


@pytest.mark.parametrize("kind", ["lora", "lokr", "lokr_product", "loha", "dora", "dora_lokr", "diff"])
def test_kinds(tmp_path: Path, kind: str) -> None:
    """Each kind's change and its rows', a fused matrix' split into its modules', against the formula."""
    rng = np.random.default_rng(3)
    w = normal(rng, 24, 32)
    tensors, want = kinds(rng, w)[kind]
    f = write_safetensors(tmp_path / "a.safetensors",
                          {f"diffusion_model.layers.0.proj.q.{n}": a for n, a in tensors.items()})
    (tensor, (c,)), = lora.read(f, 0.5, MODULES).items()
    assert tensor == "layers.0.proj.q.weight" and c.shape == want.shape
    np.testing.assert_allclose(lora.apply(w, [c]) - w, want, atol=2e-6)
    for a, b in ((0, 24), (5, 6), (3, 17), (22, 24)):
        rows = c.rows(a, b)
        assert rows.shape == (b - a, 32)
        np.testing.assert_allclose(lora.apply(w[a:b], [rows]) - w[a:b], want[a:b], atol=2e-6)
        half = rows.rows(1, b - a) if b - a > 1 else rows
        np.testing.assert_allclose(lora.apply(w[b - half.shape[0]:b], [half]) - w[b - half.shape[0]:b],
                                   want[b - half.shape[0]:b], atol=2e-6)
    own = [f"layers.0.proj.{x}" for x in "qkv"]
    f = write_safetensors(tmp_path / "f.safetensors", {f"lora_unet_layers_0_proj_qkv.{n}": a for n, a in tensors.items()})
    parts = lora.read(f, 0.5, own, fused={"layers.0.proj.qkv": own})
    assert list(parts) == [f"{o}.weight" for o in own]
    for i, (c,) in enumerate(parts.values()):
        at = slice(8 * i, 8 * i + 8)
        np.testing.assert_allclose(lora.apply(w[at], [c]) - w[at], want[at], atol=2e-6)


def test_fused(tmp_path: Path) -> None:
    """A fused matrix' magnitudes over its modules' own LoRAs; LoRAs of both add up; a placeholder alpha of each
    module next to the fused matrix' change."""
    rng = np.random.default_rng(4)
    own = [f"layers.0.proj.{x}" for x in "qkv"]
    fused = {"layers.0.proj.qkv": own}
    w, m = normal(rng, 24, 32), 1 + 0.1 * normal(rng, 24, 1)
    up, down = normal(rng, 24, 4), normal(rng, 3, 4, 32)
    split = {f"diffusion_model.{o}.lora_{x}.weight": a for i, o in enumerate(own)
             for x, a in (("up", up[8 * i:8 * i + 8]), ("down", down[i]))}
    change = np.concatenate([up[8 * i:8 * i + 8] @ down[i] for i in range(3)])

    def total(tensors: dict[str, np.ndarray]) -> np.ndarray:
        parts = lora.read(write_safetensors(tmp_path / "a.safetensors", tensors), 1.0, own, fused=fused)
        return np.concatenate([lora.apply(w[8 * i:8 * i + 8], parts[f"{o}.weight"]) for i, o in enumerate(own)])

    want = m / np.linalg.norm(w, axis=1, keepdims=True) * (w + change)
    np.testing.assert_allclose(total(split | {"diffusion_model.layers.0.proj.qkv.dora_scale": m}), want, atol=2e-6)
    k = "lora_unet_layers_0_proj_qkv"
    both = split | {f"{k}.lora_up.weight": up, f"{k}.lora_down.weight": down[0]}
    np.testing.assert_allclose(total(both), w + change + up @ down[0], atol=2e-6)
    w1, w2 = normal(rng, 6, 4), normal(rng, 4, 8)
    lokr = {f"{k}.lokr_w1": w1, f"{k}.lokr_w2": w2} | {f"diffusion_model.{o}.alpha": np.array(1, np.float32) for o in own}
    np.testing.assert_allclose(total(lokr), w + np.kron(w1, w2), atol=2e-6)
    with pytest.raises(ValueError, match="a dora_scale without its LoRAs"):
        total({"diffusion_model.layers.0.proj.qkv.dora_scale": m})
    with pytest.raises(ValueError, match=r"a change of \(8, 32\) of 3 matrices"):
        total({f"{k}.lora_up.weight": up[:8], f"{k}.lora_down.weight": down[0]})


def test_tensors(tmp_path: Path) -> None:
    """A norm's and a bias's differences, the dtypes of the published files, a trainer's own module."""
    v = np.arange(-4, 4, dtype=np.float32) / 8
    kinds = [v, v.astype(np.float64), v.astype(np.float16), words(v), v.astype(ml_dtypes.float8_e4m3fn)]
    for a in kinds:
        f = write_safetensors(tmp_path / "a.safetensors",
                              {"diffusion_model.layers.0.proj.q.diff_b": a, "layers.1.proj.q.w_norm": a,
                               "crepa_projector.0.weight": a})
        got = lora.read(f, 2.0, MODULES, training=("crepa_projector",))
        assert list(got) == ["layers.0.proj.q.bias", "layers.1.proj.q.weight"]
        for c, in got.values():
            np.testing.assert_array_equal(lora.apply(np.ones(8, np.float32), [c]), 1 + 2 * v)
    f = write_safetensors(tmp_path / "a.safetensors", {"layers.0.proj.q.lora_A.weight": np.ones((4, 16), np.float32),
                                           "layers.0.proj.q.lora_B.weight": np.ones((8, 4), np.float32),
                                           "layers.0.proj.q.alpha": np.array(2, np.int64)})
    assert lora.read(f, 1.0, MODULES)["layers.0.proj.q.weight"][0].scale == 0.5


def test_refused(tmp_path: Path) -> None:
    down, up = np.ones((4, 16), np.float32), np.ones((8, 4), np.float32)
    k = "diffusion_model.layers.0.proj.q"
    pair = {f"{k}.lora_down.weight": down, f"{k}.lora_up.weight": up}

    def read(tensors: dict[str, np.ndarray]) -> dict[str, list[lora.Change]]:
        return lora.read(write_safetensors(tmp_path / "a.safetensors", tensors), 1.0, MODULES)

    for extra in ("lora_up.bias", "set_weight", "lokr_t2", "magnitude"):
        with pytest.raises(NotImplementedError, match="neither a LoRA's tensor"):
            read(pair | {f"{k}.{extra}": up})
    with pytest.raises(NotImplementedError, match=r"a dora_scale of \(1, 16\)"):
        read(pair | {f"{k}.dora_scale": down[:1]})
    with pytest.raises(ValueError, match="both lora and diff tensors"):
        read(pair | {f"{k}.diff": up})
    with pytest.raises(ValueError, match="no up matrix"):
        read({f"{k}.lora_down.weight": down})
    with pytest.raises(ValueError, match="no lokr_w2_a matrix"):
        read({f"{k}.lokr_w1": down})
    with pytest.raises(ValueError, match="down under two names"):
        read(pair | {"transformer.layers.0.proj.q.lora_A.weight": down})
    with pytest.raises(ValueError, match="1 of its 2 modules are not this model's"):
        read(pair | {"lora_te_text_model_q.lora_down.weight": down, "lora_te_text_model_q.lora_up.weight": up})
    with pytest.raises(ValueError, match=r"up \(8, 4\) and down \(3, 16\)"):
        read({f"{k}.lora_down.weight": down[:3], f"{k}.lora_up.weight": up})
    with pytest.raises(NotImplementedError, match="I32"):
        read({f"{k}.lora_down.weight": down.astype(np.int32), f"{k}.lora_up.weight": up})
    with pytest.raises(ValueError, match="no LoRA tensors"):
        read({})
    (tmp_path / "x").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="not a safetensors file"):
        lora.read(str(tmp_path / "x"), 1.0, MODULES)


def grid(x: np.ndarray) -> np.ndarray:
    """The grid step of each bfp16 block of 8 of the values' own blocks (per element)."""
    top = np.abs(x.reshape(-1, 8)).max(1, keepdims=True)
    return np.broadcast_to(np.exp2(np.floor(np.log2(np.maximum(top, 2.0 ** -120))) - 6), (top.size, 8)).reshape(x.shape)


@pytest.mark.parametrize("rows,cols,ranks", [(1, 16, (1,)), (97, 80, (3,)), (203, 1040, (16, 5))])
def test_merge(rows: int, cols: int, ranks: tuple[int, ...]) -> None:
    rng = np.random.default_rng(rows)
    w = floats(words(0.03 * rng.standard_normal((rows, cols)).astype(np.float32)))
    pairs = [lora.Pair((2e-4 * rng.standard_normal((rows, r))).astype(np.float32),
                       rng.standard_normal((r, cols)).astype(np.float32), s)
             for r, s in zip(ranks, (0.7, -1.3), strict=False)]
    change = sum(p.scale * p.up.astype(np.float64) @ p.down for p in pairs)
    out = floats(lora.merge(words(w), pairs, "w"))
    np.testing.assert_array_equal(bfp16.values(out), out)  # (exact in the packers' blocks)
    base, step = bfp16.values(w), grid(bfp16.values(w))
    err = (out - base - change) / step
    # (a step, rounded up or down; more where a mantissa at the end of its range is clamped)
    assert np.mean(np.abs(err) > 1.001) < 0.01 and np.abs(err).max() < 3.5, (np.mean(np.abs(err) > 1.001),
                                                                              np.abs(err).max())
    if rows > 1:
        assert abs(err.mean()) < 0.01 and np.corrcoef(err.ravel(), change.ravel())[0, 1] < 0.02  # (unbiased)
    np.testing.assert_array_equal(out, floats(lora.merge(words(w), pairs, "w")))
    # no change: the base's own values, but a mantissa of -128, which another packing would not keep: -127
    same = floats(lora.merge(words(w), [replace(p, scale=0.0) for p in pairs], "w"))
    clamped = same != base
    np.testing.assert_array_equal(same[clamped], base[clamped] * np.float32(127 / 128))
    assert clamped.mean() < 0.002 and (base[clamped] < 0).all()


def test_merge_large() -> None:
    """Changes past the blocks' range: the next exponents, still unbiased; a block of zeros takes the change."""
    rng = np.random.default_rng(0)
    w = floats(words(0.03 * rng.standard_normal((64, 256)).astype(np.float32)))
    w[:, :64] = 0
    p = lora.Pair(rng.standard_normal((64, 8)).astype(np.float32), (0.1 * rng.standard_normal((8, 256))).astype(np.float32),
                  1.0)
    want = bfp16.values(w) + p.up.astype(np.float64) @ p.down
    out = floats(lora.merge(words(w), [p], "w"))
    np.testing.assert_array_equal(bfp16.values(out), out)
    tiny = np.full((1, 16), words(np.float32([1e-40]))[0], np.uint16)  # (far below its change: the change)
    np.testing.assert_allclose(floats(lora.merge(tiny, [lora.Diff(np.full((1, 16), 0.01, np.float32), 1.0)], "w")), 0.01,
                               rtol=0.01)
    err = (out - want) / grid(want.astype(np.float32))
    assert np.abs(err).max() < 2.5 and abs(err.mean()) < 0.02, (np.abs(err).max(), err.mean())


def test_merge_wide() -> None:
    """Blocks whose change reaches two grid steps: w + change (not w's own bfp16 value) rounded to the nearest; the
    others keep the random rounding."""
    rng = np.random.default_rng(6)
    w = floats(words(0.03 * normal(rng, 64, 256)))
    step = grid(bfp16.values(w))
    d = 8 * step * np.clip(normal(rng, 64, 256), -3, 3)
    d[:, 128:] *= 0.05
    d[:, 128:] = np.clip(d[:, 128:], -1.9 * step[:, 128:], 1.9 * step[:, 128:])
    out = floats(lora.merge(words(w), [lora.Diff(d, 1.0)], "w"))
    np.testing.assert_array_equal(bfp16.values(out), out)
    err = np.abs(out - (w + d)) / np.maximum(step, grid(out))
    assert np.mean(err[:, :128] > 0.501) < 0.01 and np.mean(err[:, 128:] > 0.501) > 0.2, (
        np.mean(err[:, :128] > 0.501), np.mean(err[:, 128:] > 0.501))


def test_merge_kinds() -> None:
    """Pairs of fp16 and bf16 matrices, a file's misaligned ones; a mismatch is refused."""
    rng = np.random.default_rng(1)
    w = words(rng.standard_normal((16, 32)).astype(np.float32))
    up, down = floats(words(rng.standard_normal((16, 2)))), floats(words(rng.standard_normal((2, 32))))
    want = lora.merge(w, [lora.Pair(up, down, 0.01)], "w")
    np.testing.assert_array_equal(lora.merge(w, [lora.Pair(words(up), words(down), 0.01)], "w"), want)
    half = lora.Pair(up.astype(np.float16), down.astype(np.float16), 0.01)
    np.testing.assert_array_equal(lora.merge(w, [half], "w"),
                                  lora.merge(w, [replace(half, up=half.up.astype(np.float32),
                                                         down=half.down.astype(np.float32))], "w"))
    raw = np.frombuffer(b"\0\0" + up.tobytes(), np.uint8)[2:].view(np.float32).reshape(up.shape)
    np.testing.assert_array_equal(lora.merge(w, [lora.Pair(raw, down, 0.01)], "w"), want)
    with pytest.raises(Exception, match="lora_merge"):
        lora.merge(w, [lora.Pair(up[:8], down, 1.0)], "w")


def test_merge_dense() -> None:
    """Changes that are not products of matrices: the same rounding of the same sum (values that fp32 adds exactly), and
    a DoRA's from the weights before it."""
    rng = np.random.default_rng(2)
    w = words(0.03 * normal(rng, 48, 64))
    up, down = np.round(4 * normal(rng, 48, 2)) / 1024, np.round(4 * normal(rng, 2, 64)) / 1024
    pair, diff = lora.Pair(up, down, 1.0), lora.Diff(np.round(8 * normal(rng, 48, 64)) / 4096, 1.0)
    want = lora.merge(w, [lora.Diff(up @ down + diff.a, 1.0)], "w")
    np.testing.assert_array_equal(lora.merge(w, [pair, diff], "w"), want)
    np.testing.assert_array_equal(lora.merge(w, [diff, pair], "w"), want)
    base = floats(w)
    dora = lora.Dora(pair, np.linalg.norm(base, axis=1, keepdims=True).astype(np.float32) * 1.01, 1.0)
    change = lora.apply(base, [diff, dora]) - base
    np.testing.assert_array_equal(lora.merge(w, [diff, dora], "w"), lora.merge(w, [lora.Diff(change, 1.0)], "w"))
    with pytest.raises(Exception, match="a dense change of 47 x 64"):
        lora.merge(w, [diff.rows(0, 47)], "w")
