"""Qwen3-VL's vision encoder on the vision overlay (models.qwen3vl.encoder) against the float64 encoder (ref.Encoder)
and the CPU at the NPU's rounding points (ref.NpuEncoder): the level's layout (no NPU), one layer as far from the
float64 layer as the CPU at the NPU's rounding points, a program in pieces bit for bit the same as in one dispatch,
whole images of 1 .. 9 bands (per-token statistics; slow: as close as the CPU at the NPU's rounding points); the
smaller towers (d3-lite's 768 wide, 12 heads; d3-nano's 1024) as close as the CPU at the NPU's rounding points."""

from collections import OrderedDict

import numpy as np
import pytest
import torch

from artlite.gguf_model import GGUFFile
from artlite.model_config import ClipConfig, decision_mmproj
from artlite.operators.design import COLS
from artlite.vision import layout as L
from artlite.vision import windows as W
from artlite.vision.builder import Builder
from artlite.vision.device import VisionDevice
from artlite.vision.layers import alloc
from artlite.vision.vit import VIT, Bands, C, H, Keys, kv_bytes, ln_records, vit_level
from models.qwen3vl import encoder as E
from models.qwen3vl import host as Q
from models.sequence import load_image

from ..common import ASTRONAUT, normalized
from ..model_files import require
from ..numerics import rel, rel_rows
from . import ref as V
from .files import MMPROJ


@pytest.mark.parametrize("gh, gw", [(11, 11), (16, 16), (18, 20), (64, 64), (1, 8), (3, 5), (24, 48)])
def test_layout(gh: int, gw: int) -> None:
    """Every patch in one real slot; the joint key sequence's valid keys whole groups of 64 but the last live one;
    ``Layout.merged`` the inverse of the windows' tile slots; the layer pieces' renames."""
    lay = E.Layout(gh, gw)
    _, _, real = lay.slot_windows()
    sp = lay.slot_patches()
    assert np.array_equal(np.sort(sp[real]), np.arange(4 * lay.windows))
    groups = lay.keys().reshape(-1, 64)
    live = groups.any(1)
    n = int(np.flatnonzero(live)[-1]) + 1
    assert groups[:n - 1].all() and not live[n:].any() and groups.sum() == 4 * lay.windows
    # (a key's slot: band, column, token panel 2 s + p, lane; valid where the slot is real)
    nb = lay.nb
    p, b, c, k, lane = np.meshgrid(*(np.arange(x) for x in (2, nb, COLS, 4, 8)), indexing="ij")
    assert np.array_equal(real[b, c, (2 * k + p) * 8 + lane].reshape(-1), lay.keys())
    # (the MLP's tiles: quad q's token panel 2 (band % 4) + p of the windows; each window's embedding its index)
    nq = -(-nb // 4)
    q, cc, t = np.meshgrid(np.arange(nq), np.arange(COLS), np.arange(64), indexing="ij")
    j, ln_ = np.divmod(t, 8)
    win = (((j % 2) * nb + 4 * q + j // 2) * COLS + cc) * 8 + ln_
    assert np.array_equal(lay.merged(win[..., None].astype(np.float32))[:, 0], np.arange(lay.windows))
    nm = E.Names("q")
    assert nm.rename(3)("q.l2.k") == "q.l5.k" and nm.rename(3)("q.xa.4") == "q.xb.4"
    assert nm.rename(2)("q.xa.rec.1") == "q.xa.rec.1" and nm.rename(1)("q.park") == "q.park"
    assert E.layers_per_piece(1) == 27 and E.layers_per_piece(32) == 1


@pytest.fixture(scope="module")
def mm() -> tuple:
    require(MMPROJ)
    g = GGUFFile(MMPROJ)

    def get(n: str) -> torch.Tensor:
        t = g.tensor(n)
        return torch.from_numpy(t.dequantize().reshape(t.rows, t.cols))
    return get, ClipConfig.from_gguf(g)


def _pixels(w: int, h: int) -> np.ndarray:
    return Q.image_pixels(load_image(ASTRONAUT).resize((w, h)))


@pytest.mark.parametrize("size, il", [((352, 352), 10), ((640, 576), 20)], ids=["nb1-l10", "nb3-l20"])
def test_layer(npu: VisionDevice, mm: tuple, size: tuple[int, int], il: int) -> None:
    """One layer (its input the float64 encoder's, bf16) on the level of an image (1 / 3 bands: their keys one dense
    sequence): as far from the float64 layer as the CPU at the NPU's rounding points (~4e-3 / ~8e-3; ~3e-3 apart: their
    orders of summation, exp2, GELU's table, the softmax's reference max), the pad channels zero."""
    get, clip = mm
    px = _pixels(*size)
    lay = E.Layout(px.shape[0] // 32, px.shape[1] // 32)
    enc = V.Encoder(MMPROJ)
    enc.layers = il
    tr: dict[str, torch.Tensor] = {}
    enc.forward(normalized(px, clip.mean, clip.std), tr)
    xin = tr[f"layer_out-{il - 1}"].to(torch.bfloat16).double()
    ph, pw = 2 * lay.gh, 2 * lay.gw
    ang = torch.from_numpy(V.rope_angles(ph, pw))
    exact = enc._layer(xin, il, ang).numpy()
    nb, lv, nm = lay.nb, vit_level(lay.nb), E.Names(f"t{il}")
    sp = lay.slot_patches().reshape(nb, COLS, 64)
    _, _, real = lay.slot_windows()
    bd = Builder(npu)
    kv = bd.ddr(f"{nm.p}.kv", kv_bytes(lv, Keys("", joint=True, dense=True)))
    xr = np.zeros((ph * pw, C), np.float32)
    xr[:, :H] = xin.numpy()
    x0 = Bands(lv, nm.x(il))
    for b in range(nb):  # (the input's bands and their LayerNorm records)
        bd.image(f"{nm.p}.in.{b}", np.concatenate([L.ctiles(torch.from_numpy(xr[sp[b, c]]), 64) for c in range(COLS)]))
        t = alloc(bd, lv, C)
        bd.op(bd.load(f"{nm.p}.in.{b}", t.addr, t.nbytes), {})
        x0.store(bd, b, t, ln_records(bd, t, name=f"{nm.p}.in.rec"))
    bd.op({}, {})
    W.vit_layers(bd, {il: E.layer_weights(get, il)}, nm, nb, range(il, il + 1), kv, VIT)
    bd.op({}, {})
    host = E.Encoder.__new__(E.Encoder)  # (the image's RoPE tables and key masks: ``Encoder.inputs``)
    host.nm, host.pos, host._inputs, host.vt = nm, get("v.position_embd.weight").numpy(), OrderedDict(), VIT
    for n, d in E.Encoder.inputs(host, lay, px).items():
        if n.startswith((f"{nm.p}.rope", f"{nm.p}.attn")):
            npu.alloc(n, d.size)
            npu.write(n, d)
    npu.run(bd.transaction())
    rows = np.zeros((ph * pw, C), np.float32)
    for b in range(nb):
        raw = npu.read(f"{nm.x(il + 1)}.{b}", COLS * lv.ct(C)).reshape(COLS, -1)
        for c in range(COLS):
            v = L.from_ctiles(raw[c], 64, C, 64)
            rows[sp[b, c][real[b, c]]] = v[real[b, c]]
    sim = V.NpuEncoder(MMPROJ).layer(xin, il, ang, np.where(real, sp, -1).reshape(-1, 8)).numpy()
    got = rows[:, :H]
    print(f"NPU vs float64 {rel(got, exact):.2e} (the CPU at its rounding points {rel(sim, exact):.2e}); NPU vs CPU "
          f"{rel(got, sim):.2e}")
    assert float(np.abs(rows[:, H:]).max()) == 0
    assert rel(got, exact) < 1.1 * rel(sim, exact)


@pytest.fixture(scope="module")
def encoder(npu: VisionDevice, mm: tuple) -> E.Encoder:
    get, clip = mm
    return E.Encoder(npu, E.weights(get, clip.layers, clip.projection_dim), get("v.position_embd.weight").numpy(),
                     max_bands=9)


def test_pieces(npu: VisionDevice, mm: tuple, encoder: E.Encoder, monkeypatch: pytest.MonkeyPatch) -> None:
    """An image of 3 bands in pieces of 5 layers (at odd layers too: the residual's images swapped; the rest in a piece
    of 2) gives bit for bit the embeddings of its program in one dispatch of all 27 layers."""
    get, clip = mm
    px = _pixels(640, 576)
    assert E.layers_per_piece(3) == 5 and E.Layout(18, 20).nb == 3
    got = encoder(px)
    monkeypatch.setattr(E, "layers_per_piece", lambda nb, layers=27: layers)
    one = E.Encoder(npu, E.weights(get, clip.layers, clip.projection_dim), get("v.position_embd.weight").numpy(),
                    max_bands=3, name="q1")
    assert len(one.schedule(3)) == 3 and len(encoder.schedule(3)) == 8
    assert np.array_equal(one(px), got)


@pytest.mark.parametrize("size", [(352, 352), pytest.param((1536, 768), marks=pytest.mark.slow)], ids=["nb1", "nb9"])
def test_encoder(mm: tuple, encoder: E.Encoder, size: tuple[int, int]) -> None:
    """An image of 1 and 9 bands (4608 patches: 72 key groups) against the float64 encoder per merged token: the
    median within 5.5%, p90 within 17% (with the patch weights' last bits perturbed: 0.037-0.044 / 0.095-0.137,
    0.038-0.040 / 0.107-0.135, 0.046-0.048 / 0.140-0.146), the same at a second run. Not the sum: a few tokens, where
    the last layer's massive activation is partly on (``artlite.vision.vit``), take 0.3-2.8x their norm, which ones
    the last bits pick (the sum at 512 x 512: 0.07-0.10)."""
    _, clip = mm
    px = _pixels(*size)
    got = encoder(px)
    want = V.Encoder(MMPROJ).forward(normalized(px, clip.mean, clip.std)).numpy()
    e = rel_rows(np.asarray(got, np.float64), want)
    print(f"{size}: {got.shape[0]} tokens, per token median {np.median(e):.4f}, p90 {np.percentile(e, 90):.4f}, max "
          f"{e.max():.3f}; sum {rel(got, want):.3f}")
    assert got.shape == want.shape and np.median(e) < 0.055 and np.percentile(e, 90) < 0.17
    assert np.array_equal(encoder(px), got)


@pytest.mark.slow  # (the whole encoder on the CPU twice, in float64 and at the NPU's rounding points)
def test_encoder_model(mm: tuple, encoder: E.Encoder) -> None:
    """512 x 512 per merged token as close to the float64 encoder as the CPU at the overlay's rounding points over all
    of it (``ref.NpuEncoder.forward``, the NPU's key blocks): the median within 1.15x and p90 within 1.3x of the CPU's
    (with the patch weights' last bits perturbed: the NPU 0.038-0.040 / 0.107-0.135, the CPU 0.038-0.041 /
    0.122-0.135)."""
    _, clip = mm
    px = _pixels(512, 512)
    lay = E.Layout(16, 16)
    _, _, real = lay.slot_windows()
    pix = normalized(px, clip.mean, clip.std)
    want = V.Encoder(MMPROJ).forward(pix).numpy()
    sim = V.NpuEncoder(MMPROJ).forward(pix, np.where(real, lay.slot_patches(), -1).reshape(-1, 8)).numpy()
    e, es = rel_rows(np.asarray(encoder(px), np.float64), want), rel_rows(np.asarray(sim, np.float64), want)
    med, p90 = (np.median(e), np.median(es)), (np.percentile(e, 90), np.percentile(es, 90))
    print(f"per token median {med[0]:.4f} (the CPU's {med[1]:.4f}), p90 {p90[0]:.4f} ({p90[1]:.4f}), max {e.max():.3f} "
          f"({es.max():.3f})")
    assert med[0] < 1.15 * med[1] and p90[0] < 1.3 * p90[1]


@pytest.mark.parametrize("name", ["d3-lite", "d3-nano"])
def test_tower(npu: VisionDevice, name: str) -> None:
    """A smaller tower (``E.tower``: d3-lite's 12 layers of 768, 12 heads of 64 in C 960; d3-nano's 24 of 1024, 16 heads
    of 64) at 2 bands (512 x 512: the joint key sequence) per merged token as close to the float64 encoder as the CPU
    at the overlay's rounding points (d3-nano's error is large for both: its residual's drift through 24 layers,
    post_ln's amplification), the same at a second run."""
    mmproj = decision_mmproj(name)
    require(mmproj)
    g = GGUFFile(mmproj)
    clip = ClipConfig.from_gguf(g)

    def get(n: str) -> torch.Tensor:
        t = g.tensor(n)
        return torch.from_numpy(t.dequantize().reshape(t.rows, t.cols))
    vt = E.tower(clip.hidden, clip.heads, clip.ffn, clip.eps)
    assert (vt.C, vt.HD, vt.FFN) == ((960, 64, 3200) if name == "d3-lite" else (1280, 64, 4160))
    enc = E.Encoder(npu, E.weights(get, clip.layers, clip.projection_dim, vt), get("v.position_embd.weight").numpy(),
                    max_bands=2, name=f"t{clip.hidden}")
    px = _pixels(512, 512)
    lay = E.Layout(px.shape[0] // 32, px.shape[1] // 32)
    _, _, real = lay.slot_windows()
    pix = normalized(px, clip.mean, clip.std)
    got = enc(px)
    assert np.array_equal(enc(px), got)
    want = V.Encoder(mmproj).forward(pix).numpy()
    sim = V.NpuEncoder(mmproj).forward(pix, np.where(real, lay.slot_patches(), -1).reshape(-1, 8)).numpy()
    e, es = rel_rows(np.asarray(got, np.float64), want), rel_rows(np.asarray(sim, np.float64), want)
    med, p90 = (np.median(e), np.median(es)), (np.percentile(e, 90), np.percentile(es, 90))
    print(f"{name} 512 x 512: per token median {med[0]:.4f} (the CPU's {med[1]:.4f}), p90 {p90[0]:.4f} ({p90[1]:.4f})")
    assert med[0] < 1.25 * med[1] and p90[0] < 1.3 * p90[1]


def test_checkpoint_tower() -> None:
    """A checkpoint directory's vision tower as its mmproj (``hf_model.open_mmproj``: z-lab's Qwen3.6-35B-A3B-PARO,
    the tower F16 there): the metadata and tensors of the base model's BF16 mmproj (the same values but F16's
    subnormals: within 2^-24; their float64 encoders agree to 1e-6), and the astronaut's embeddings on the NPU as close
    to the float64 encoder as the mmproj's (per merged token: the median within 1.15x, p90 within 1.3x; the two NPU
    runs differ by ~3% per token: the overlay's bf16 rounding points amplify the weights' last bits, as
    ``test_encoder_model``'s perturbed patch weights)."""
    from artlite.hf_model import open_mmproj
    from artlite.model_config import checkpoint
    from models.qwen3vl.npu import NpuVision, image_pixels

    path = checkpoint("qwen3.6-35B-A3B-paro")
    require(path, MMPROJ)
    v, g = open_mmproj(path), GGUFFile(MMPROJ)
    assert set(v.tensor_info) == set(g.tensor_info)
    assert all(np.array_equal(np.asarray(v.meta.get(k)), np.asarray(x)) for k, x in g.meta.items() if k.startswith("clip."))
    for n in g.tensor_info:
        a, b = v.tensor(n).dequantize().reshape(-1), g.tensor(n).dequantize().reshape(-1)
        assert np.abs(a - b).max() <= 2.0 ** -24, n
    im = load_image(ASTRONAUT)
    errs = {}
    for name, p in (("mmproj", MMPROJ), ("checkpoint", path)):
        nv = NpuVision(p, max_tokens=256)
        px = image_pixels(im, min_tokens=nv.min_tokens, max_tokens=nv.max_tokens)
        if name == "mmproj":
            want = V.Encoder(MMPROJ).forward(normalized(px, nv.clip.mean, nv.clip.std)).numpy()
        e = rel_rows(np.asarray(nv.encoder(px), np.float64), want)
        errs[name] = (float(np.median(e)), float(np.percentile(e, 90)))
    print({k: tuple(round(x, 4) for x in v) for k, v in errs.items()})
    (m0, p0), (m1, p1) = errs["mmproj"], errs["checkpoint"]
    assert m1 < 1.15 * m0 and p1 < 1.3 * p0, errs
