"""MOSS-Image's VAE decoder on the NPU (models.moss_image.vae.NpuVae) against the official fp32 decoder (ref.Vae:
diffusers' computation in torch): the PSNR of the [-1, 1] images (peak to peak 2) at sizes whose levels fill their
groups wholly and partly, a batch, sizes alternating (a larger size moves the role images: the smaller one's
transactions are built again). Latents of a latent image's statistics: smooth fields plus noise, unit variance as the
BatchNorm leaves them."""

import os

import numpy as np
import pytest
import torch

from artlite.model_config import moss_image_dir

from ..model_files import require
from . import ref

PSNR = 40.0  # (dB at least)


def latents(seed: int, height: int, width: int, batch: int = 1) -> np.ndarray:
    """(batch, 128, height / 16, width / 16): fields constant over 4 x 4 latent pixels plus noise."""
    rng = np.random.default_rng(seed)
    h, w = height // 16, width // 16
    smooth = rng.standard_normal((batch, 128, h // 4 + 1, w // 4 + 1)).repeat(4, 2).repeat(4, 3)[:, :, :h, :w]
    return (0.8 * smooth + 0.6 * rng.standard_normal((batch, 128, h, w))).astype(np.float32)


@pytest.fixture(scope="module")
def decoders() -> tuple:
    """The NPU decoder and the official one."""
    from models.moss_image.vae import NpuVae

    path = moss_image_dir()
    require(f"{path}/vae/diffusion_pytorch_model.safetensors")
    return NpuVae(path), ref.Vae(os.path.join(path, "vae"))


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


@pytest.mark.slow
@pytest.mark.parametrize("size", [(1024, 1024), (832, 1248)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_decode_large(decoders: tuple, size: tuple[int, int]) -> None:
    check(decoders, latents(5, *size))
