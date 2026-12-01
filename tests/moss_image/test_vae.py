"""MOSS-Image's VAE decoder (``models.moss_image.vae``) on the NPU: the stored layouts (host side), the whole decode
against the official CPU decoder, and the timings — at 512 x 512 and at 1024 x 1024.

The reference is the official one: ``tests/moss_image/moss_vae.py`` -- diffusers' ``AutoencoderKLFlux2`` in an
environment that has torch and diffusers (``MOSS_IMAGE_VAE``: the python of that environment; see that file's
docstring). It is the same reference the pipeline's images are gated with, so the NPU's image is compared with
diffusers' fp32 decode of the same latents, not with a second implementation of the decoder.

The device tests build a dispatch (~2 GiB of DDR images at 512, 7.8 GiB at 1024): ``--run-slow``; run one size a
process (each decoder holds the device's images for its size).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.operators.design import COLS
from artlite.vision import layout as L
from artlite.vision.device import VisionDevice
from artlite.vision.layers import DTensor
from models.moss_image import vae

from .files import env, vae_dir

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS_512 = ((384, 64), (384, 128), (384, 256), (192, 256), (192, 512), (96, 512), (3, 512))
LEVELS_1024 = ((96, 1024), (3, 1024))


def _dir() -> str:
    return vae_dir()


def _levels(height: int) -> tuple[tuple[int, int], ...]:
    return LEVELS_512 if height == 512 else LEVELS_1024


def _layouts(height: int) -> None:
    """The C tiles' packers: every level's stored layout carries the decoder's channels (the 96-channel level's zeros
    dropped) through ``dtensor_bytes`` / ``read_model``'s inverse within bf16's rounding."""
    for C, H in _levels(height):
        lv, ch = vae.LEVELS[H], vae.chans(C)
        t, P, ct = DTensor(lv, ch.P, "x"), ch.P, L.ct_bytes(64)
        x = np.random.default_rng(1).standard_normal((1, C, H, H)).astype(np.float32)
        raw = vae.dtensor_bytes(t, x, ch).reshape(lv.nb, COLS, P // 80, lv.ntile, ct)
        v = np.ascontiguousarray(raw[..., :64 * 160]).view(bfloat16)
        y = v.reshape(lv.nb, COLS, P // 80, lv.ntile, 8, 10, 8, 8).transpose(1, 0, 3, 4, 6, 2, 5, 7)
        vals = y.astype(np.float32).reshape(COLS, -1, P)
        want = ch.pad(np.asarray(vae.tokens(x, lv), np.float32).transpose(2, 0, 1)).transpose(1, 2, 0).reshape(
            COLS, -1, P)
        err = np.linalg.norm(vals.astype(np.float32) - want) / np.linalg.norm(want)
        assert err < 4e-3, (C, H, err)  # (bf16's rounding of the C tiles)
        r = np.flatnonzero(ch.model >= 0)
        got = vae.from_tokens(vals[..., ch.phys()[r]], lv)
        ref = vae.from_tokens(np.asarray(vae.tokens(x, lv), np.float32), lv)
        err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert err < 4e-3, (C, H, err)


def test_layouts_512() -> None:
    """The 512 x 512 decoder's levels (384 / 192 / 96 / 3 channels)."""
    _layouts(512)


def test_layouts_1024() -> None:
    """The 1024 x 1024 decoder's last levels (96 / 3 channels of 1024 rows)."""
    _layouts(1024)


@pytest.fixture(scope="module")
def npu() -> VisionDevice:
    dev = VisionDevice()
    dev.warm()
    return dev


@pytest.fixture(scope="module")
def decoder_512(npu: VisionDevice) -> vae.NpuVae:
    return vae.NpuVae(_dir(), npu)


@pytest.fixture(scope="module")
def decoder_1024(npu: VisionDevice) -> vae.NpuVae:
    return vae.NpuVae(_dir(), npu, height=1024)


def _cpu_decode(lat: np.ndarray, height: int, work: str) -> np.ndarray | None:
    """The official CPU decoder's image of ``lat`` (``MOSS_IMAGE_VAE``'s python: None when it is absent)."""
    python = env("MOSS_IMAGE_VAE")
    if not (python and os.path.isfile(python)):
        return None
    np.save(os.path.join(work, "lat.npy"), lat)
    subprocess.run([python, os.path.join(HERE, "moss_vae.py"), os.path.join(work, "lat.npy"),
                    os.path.join(work, "ref.png"), "--height", str(height), "--width", str(height),
                    "--npz", os.path.join(work, "ref.npy")], check=True)
    return np.load(os.path.join(work, "ref.npy")).astype(np.float64)


def _decode_gate(decoder: vae.NpuVae, height: int) -> None:
    """One decode against the official CPU decoder (rel-L2 < 2e-2 / PSNR >= 35 dB), the same again (no state leaks),
    the program's size, the milliseconds."""
    side = height // 16
    lat = np.random.default_rng(0).standard_normal((1, 128, side, side)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        ref = _cpu_decode(lat, height, tmp)
    if ref is None:
        pytest.skip("MOSS_IMAGE_VAE: a python with torch and diffusers (tests/moss_image/moss_vae.py's docstring)")
    t0 = time.perf_counter()
    out = decoder(lat)
    t = time.perf_counter() - t0
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    psnr = float(10 * np.log10(1.0 / np.mean((out - ref) ** 2)))
    np.testing.assert_array_equal(decoder(lat), out)  # (the same again: no state leaks)
    print(f"\n{height} x {height}: rel-L2 {err:.3e}  PSNR {psnr:.1f} dB  first decode {t * 1e3:.0f} ms")
    if decoder.dec is not None:
        ddr = sum(n for _, n in decoder.npu.layout()["buffers"])
        print(f"program {decoder.dec.program.words.nbytes / 1e6:.1f} MB words, {len(decoder.npu.names())} DDR "
              f"images, {ddr / 2**30:.2f} GiB")
    assert err < 2e-2 or psnr >= 35, (err, psnr)


@pytest.mark.slow
def test_decode_512(decoder_512: vae.NpuVae, npu: VisionDevice) -> None:
    """The 512 x 512 decoder's one decode against the official CPU decoder's, and the same again."""
    _decode_gate(decoder_512, 512)


@pytest.mark.slow
def test_decode_1024(decoder_1024: vae.NpuVae, npu: VisionDevice) -> None:
    """The 1024 x 1024 decoder's one decode against the official CPU decoder's, and the same again."""
    _decode_gate(decoder_1024, 1024)


def _timing(decoder: vae.NpuVae, height: int, passes: int) -> None:
    side = height // 16
    lat = np.random.default_rng(2).standard_normal((1, 128, side, side)).astype(np.float32)
    decoder(lat)
    times = []
    for _ in range(passes):
        t0 = time.perf_counter()
        decoder(lat)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times)) * 1e3
    print(f"\n{med:.1f} ms / image ({height} x {height}): {', '.join(f'{t * 1e3:.1f}' for t in times)}")
    assert med < (2000 if height == 512 else 5000)


@pytest.mark.slow
def test_timing_512(decoder_512: vae.NpuVae) -> None:
    """One dispatch's milliseconds (512 x 512), median of 7."""
    _timing(decoder_512, 512, 7)


@pytest.mark.slow
def test_timing_1024(decoder_1024: vae.NpuVae) -> None:
    """One dispatch's milliseconds (1024 x 1024), median of 5."""
    _timing(decoder_1024, 1024, 5)
