"""MOSS-Image's VAE decoder on the NPU (models.moss_image.vae.NpuVae) against the official fp32 decoder (ref.Vae:
diffusers' computation in torch): the PSNR of the [-1, 1] images (peak to peak 2) at sizes whose levels fill their
groups wholly and partly, a batch, sizes alternating (a larger size moves the role images: the smaller one's
transactions are built again), and (slow) the presets of each pixel count at its tallest, square and widest ratio
(the references cached: a 4M one takes minutes). Latents of a latent image's statistics: smooth fields plus noise, unit
variance as the BatchNorm leaves them. Without the NPU: every preset's and edge shape's program builds and each of its
dispatches balances (``seq.DitSeq.check``)."""

import hashlib
import os

import numpy as np
import pytest
import torch

from artlite.model_config import moss_image_dir
from models.moss_image import sizes

from ..common import cached_ref
from ..model_files import require
from . import ref

PSNR = 40.0  # (dB at least)


def latents(seed: int, height: int, width: int, batch: int = 1) -> np.ndarray:
    """(batch, 128, height / 16, width / 16): fields constant over 4 x 4 latent pixels plus noise."""
    rng = np.random.default_rng(seed)
    h, w = height // 16, width // 16
    smooth = rng.standard_normal((batch, 128, h // 4 + 1, w // 4 + 1)).repeat(4, 2).repeat(4, 3)[:, :, :h, :w]
    return (0.8 * smooth + 0.6 * rng.standard_normal((batch, 128, h, w))).astype(np.float32)


# (W, H: one group a row at every level, a single row of latents, odd multiples of 16, groups just past a multiple of
# 16, the widest rows, a tall image's attention in parts)
EDGES = [(16, 16), (16, 2048), (2048, 16), (16, 4096), (16, 8192), (4096, 16), (48, 48), (80, 1040), (1040, 80),
         (208, 3344), (3344, 208), (1008, 1008), (1040, 1040), (2064, 2064), (2080, 1040), (5808, 720), (5776, 736)]
PRESETS = [sizes.fit_size(p, r) for p in sizes.PIXELS for r in sizes.RATIOS]
ALL = sorted(set(PRESETS + EDGES), key=lambda s: -s[0] * s[1])  # (largest first: the role images allocated once)
SUBSET = [sizes.fit_size(p, r) for p in sizes.PIXELS for r in ("1:8", "1:1", "8:1")]


def wxh(s: tuple[int, int]) -> str:
    return f"{s[0]}x{s[1]}"


@pytest.fixture(scope="module")
def npu_vae() -> object:
    from artlite.dit.device import DitDevice
    from models.moss_image.vae import NpuVae

    path = moss_image_dir()
    require(f"{path}/vae/diffusion_pytorch_model.safetensors")
    return NpuVae(path, npu=DitDevice())


@pytest.fixture(scope="module")
def decoders(npu_vae: object) -> tuple:
    """The NPU decoder and the official one."""
    return npu_vae, ref.Vae(os.path.join(moss_image_dir(), "vae"))


def psnr(got: np.ndarray, want: np.ndarray) -> float:
    return float(10 * np.log10(4 / np.mean((got.astype(np.float64) - want) ** 2)))


def check(decoders: tuple, z: np.ndarray) -> np.ndarray:
    npu, official = decoders
    got = npu(z)
    want = official(torch.from_numpy(z)).numpy()
    assert got.shape == want.shape and got.dtype == np.float32
    e = [psnr(g, w) for g, w in zip(got, want, strict=True)]
    print(f"{z.shape}: PSNR {' '.join(f'{v:.2f}' for v in e)} dB")
    assert min(e) >= PSNR, e
    return got


@pytest.mark.parametrize("size", [(256, 384), (208, 272)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_decode(decoders: tuple, size: tuple[int, int]) -> None:
    check(decoders, latents(1, *size))


def test_batch(decoders: tuple) -> None:
    check(decoders, latents(2, 192, 160, batch=2))


def test_sizes_alternate(decoders: tuple) -> None:
    """A size decoded again after a larger one (its role images moved) gives the same images."""
    npu = decoders[0]
    z, big = latents(3, 160, 224), latents(4, 400, 336)
    first = npu(z)
    check(decoders, big)
    assert np.array_equal(npu(z), first)


def test_shared_buffer(npu_vae: object) -> None:
    """A decode after another owner of the device's shared buffer (the DiT's activations: ``ImageStore.shared``) wrote
    all of it with random bytes: the same image, bit for bit."""
    z = latents(8, 160, 224)
    first = npu_vae(z)
    npu = npu_vae.npu
    buf = npu.span("vae.x")[0]
    npu.claim("dit")
    v = npu.dev.view(buf)
    v[:] = np.random.default_rng(4).integers(0, 256, v.size, dtype=np.uint8)
    npu.dev.flush(buf)
    assert np.array_equal(npu_vae(z), first)


@pytest.mark.slow
@pytest.mark.parametrize("size", [(1024, 1024), (832, 1248)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_decode_large(decoders: tuple, size: tuple[int, int]) -> None:
    check(decoders, latents(5, *size))


@pytest.mark.parametrize("size", ALL, ids=wxh)
def test_program(npu_vae: object, size: tuple[int, int]) -> None:
    """The size's dispatches build, each balanced and its walks inside their memories (``DitSeq.finish``), no NPU run."""
    w, h = size
    prog = npu_vae.program(h, w)
    assert len(prog.txns) == len(prog.dispatches) >= 5


@pytest.mark.slow
@pytest.mark.parametrize("size", SUBSET, ids=wxh)
def test_preset(decoders: tuple, size: tuple[int, int]) -> None:
    w, h = size
    z = latents(6, h, w)
    path = moss_image_dir()
    key = (w, h, hashlib.sha256(z.tobytes()).hexdigest()[:16])
    want = cached_ref(path, "vae_preset", key, lambda: decoders[1](torch.from_numpy(z)), sources=[ref.__file__])
    got = decoders[0](z)
    e = psnr(got[0], want[0].numpy())
    print(f"{wxh(size)}: PSNR {e:.2f} dB")
    assert e >= PSNR
