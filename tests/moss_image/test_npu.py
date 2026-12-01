"""MOSS-Image's real end to end: the 9B text encoder, the 42-block DiT and the VAE decoder on the NPU, one image a
process, at 512 x 512 and 1024 x 1024.

The 512 x 512 gate is the reference image's bytes: the same prompt (a red apple on a wooden table), seed 42, 8 steps
and guidance 3.0 as the card's, the text rows the Qwen3.5-9B NPU encoder's (not a pre-made ``text_pos.npy``), and the
PNG's sha256 ``0804fc11...`` (``models/moss_image/pipeline.py``: the reference's bytes, drawn by ``artlite-cli``). The
1024 x 1024 gate is the output's finiteness and its PSNR against a saved reference PNG of the same run (>= 35 dB;
``tests/refs/moss_image/apple_1024.png``), with the latents' cosine against a saved ``.npy`` when one is given.

The tests skip where the checkpoint, the text encoder's GGUF file or the VAE's directory are absent (``files.py``);
they are slow: the 9B's load, the DiT's build, the steps and the decode. Set ``MOSS_IMAGE_OUT`` to keep the image and
the report. The device is exclusive: take the NPU lock outside the test (no other session's context).
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pytest
from PIL import Image

from models.moss_image.pipeline import MossImage

from . import files

pytestmark = pytest.mark.slow


def _report(name: str, image: object, t_all: float) -> None:
    """The image's seconds and its PNG, printed and (with ``MOSS_IMAGE_OUT``) written down."""
    print(f"  text encoder {image.t_text:.2f} s; 8 steps: {image.t_steps:.2f} s ({image.t_steps / files.STEPS:.2f} s "
          f"a step); VAE: {image.t_vae:.2f} s; one image {t_all:.2f} s")
    out = files.env("MOSS_IMAGE_OUT")
    if out:
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, name)
        with open(path, "wb") as f:
            f.write(image.png)
        with open(os.path.join(out, os.path.splitext(name)[0] + ".json"), "w") as f:
            json.dump({"text_s": image.t_text, "steps_s": image.t_steps, "vae_s": image.t_vae,
                       "total_s": t_all, "prompt": files.PROMPT, "seed": 42, "steps": files.STEPS,
                       "guidance": files.GUIDANCE, "sha256": hashlib.sha256(image.png).hexdigest(),
                       "png": path}, f, indent=1)
        print(f"  wrote {path}")


def test_the_512_image() -> None:
    """The whole pipeline at 512 x 512: the NPU's text rows, 8 CFG Euler steps, the VAE, and the PNG's sha256."""
    path = files.pipeline_dir()
    files.text_model()  # (skips when the 9B GGUF is absent)
    files.vae_dir()
    width = height = files.SIZE_512
    t0 = time.perf_counter()
    image = MossImage(path).txt2img(files.PROMPT, negative_prompt=files.NEGATIVE, steps=files.STEPS,
                                    cfg_scale=files.GUIDANCE, sampler="euler", seed=42, width=width,
                                    height=height)
    t_all = time.perf_counter() - t0
    print(f"\n512 x 512: {files.STEPS} steps, CFG {files.GUIDANCE}, seed 42, text encoder the NPU's 9B; "
          f"joint {image.latents.shape[-2] * image.latents.shape[-1]} video rows + 64 text")
    assert image.pixels.shape == (height, width, 3) and image.pixels.dtype == np.uint8
    assert np.isfinite(image.latents).all()
    sha = hashlib.sha256(image.png).hexdigest()
    _report("apple_512.png", image, t_all)
    print(f"  PNG sha256 {sha}")
    assert sha == files.IMAGE_512_SHA256, sha


def test_the_1024_image() -> None:
    """The whole pipeline at 1024 x 1024 (the attention's parts 2048 + 2048 + 64), its finite latents, and its PSNR
    against the saved reference image."""
    path = files.pipeline_dir()
    files.text_model()
    files.vae_dir()
    width = height = files.SIZE_1024
    t0 = time.perf_counter()
    image = MossImage(path).txt2img(files.PROMPT, negative_prompt=files.NEGATIVE, steps=files.STEPS,
                                    cfg_scale=files.GUIDANCE, sampler="euler", seed=42, width=width,
                                    height=height)
    t_all = time.perf_counter() - t0
    print(f"\n1024 x 1024: {files.STEPS} steps, CFG {files.GUIDANCE}, seed 42; latents {image.latents.shape}, "
          f"finite {bool(np.isfinite(image.latents).all())}")
    assert image.pixels.shape == (height, width, 3)
    assert np.isfinite(image.latents).all(), "the 1024 latents' finiteness"
    _report("apple_1024.png", image, t_all)
    ref_file = os.path.expanduser(files.env("MOSS_IMAGE_REF") or files.REF_1024)
    if os.path.isfile(ref_file):
        ref = np.asarray(Image.open(ref_file).convert("RGB"), np.float32) / 255.0
        assert ref.shape == image.pixels.shape, (ref.shape, image.pixels.shape)
        psnr = files.psnr(image.pixels / 255.0, ref)
        print(f"  PSNR against {ref_file}: {psnr:.2f} dB")
        assert psnr >= 35.0, psnr
    else:
        print(f"  no reference at {ref_file}: the finite gate only (MOSS_IMAGE_REF names another)")
    latents_ref = files.env("MOSS_IMAGE_LATENTS")
    if latents_ref:
        base = np.load(latents_ref).astype(np.float32)
        assert base.shape == image.latents.shape, (base.shape, image.latents.shape)
        cos = files.cos(base, image.latents)
        print(f"  latents cos against {latents_ref}: {cos:.7f}")
        assert cos >= 0.9999, cos
