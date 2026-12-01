"""MOSS-Image (OpenMOSS-Team's MOSS-Image-SFT) on the NPU: ``MossImage.txt2img`` draws a prompt's image with the
checkpoint's 42-block DiT, its Qwen3.5-9B text encoder and its VAE decoder.

The checkpoint is a diffusers directory whose ``model_index.json`` says ``MOSSImagePipeline``: ``transformer/`` (dim 3072,
FFN 8192, 128 latent channels, 4096-wide text, 24 heads, 42 layers), the scheduler's shift-5 Euler
(``scheduler/scheduler_config.json``), FLUX.2's VAE (``AutoencoderKLFlux2``, ``vae/``: the decoder at 512 or 1024 px), and
a text encoder of ``Qwen3_5Model``'s class that the checkpoint ships no weights for: this pipeline encodes the prompt
with the Qwen3.5-9B GGUF file (``models.qwen35``: ``Qwen.outputs``'s output-normed rows), the text rows the official
pipeline's 9B gives.

The arithmetic is `models.moss_image.moss_pipeline`'s: the frame's patch rows and the prompt's text rows are one joint
sequence the attention runs (the text padded to 64 rows, its real rows only visible to it), the 42 blocks with the
classifier-free guidance's two branches merged into one forward a step (``block="cfg"``: the positive branch's rows
first, each branch its own key window, the negative branch's block 22 skipped), the official Euler update fp32, and
the VAE's decode on the NPU (``vae="npu"``). The negative prompt is the empty string (the card's example: 10 rows).
512 x 512 is a joint sequence of 1 088 rows (1 024 video + 64 text) and 1024 x 1024 one of 4 160 (the attention's
three parts, 2 048 + 2 048 + 64); those are the two frames the DiT's and the VAE's designs hold (``SIZES``), and a square
one. The guidance is ``ImagePipeline``'s ``guidance`` (the official 3.0, ``--cfg-scale`` over it); the scheduler
has one sampler, the shift-5 Euler: ``sampler`` is accepted and ignored (a note when it is not ``"euler"``), the
official pipeline has no choice either.

Memory: the 9B text encoder's 5.3 GB and the DiT's 4.98 GiB of weights do not both fit one process (``artlite-cli``
runs one under a 16 GB cap), so they load one after the other. The constructor loads the text encoder (the CLI's
load time: 27.3-28.4 s with the 5.3 GB file's pages read from disk, 6.9 s where the page cache kept them, 87 s
with the prefill's ELF still to build); ``txt2img`` encodes both branches (0.4-0.5 s; the CLI's text encoder time),
releases the encoder, builds the DiT (its weights packed at every load: 4.5-15 s for the pack, a pipeline ready in
15.0 s at 512 x 512), measures the steps (1.54 s a step at 512, 7.22 s at 1024, the CFG branches merged: the CLI's
step time), releases the DiT (before the VAE's 7.8 GiB of images at 1024 px) and decodes (5.7 s at 512, 25.0 s at
1024; the CLI's VAE time). One image a process: ``MossBackend.encode`` releases the 9B encoder and does not load it
again (a 27-28 s read of the 5.3 GB, and the VAE's own memory), so a second ``txt2img`` raises ValueError before a
network runs; draw another image in another process.

The image's PNG is the decoder's own bytes, as the reference image was written (``PIL.Image.save``: adaptive filters,
64 KB IDAT chunks; ``Txt2Img.png``), so the CLI's file is the reference's byte for byte — the 512 x 512 apple's
sha256 ``0804fc11f82b75bf0f8ed30d0498bb77a3e89022aefa9a7e1d7bcfbb057dd8ab``. ``models.sd15.png``'s writer leaves the
rows unfiltered in one IDAT: the same pixels in other bytes.
"""

from __future__ import annotations

import gc
import io
import json
import math
import os
import sys
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from artlite import settings
from artlite.model_config import model_path

from ..sd15.pipeline import Txt2Img

SIZES = (512, 1024)  # image widths and heights the DiT's and the VAE's designs run (a square frame)
TEXT_PAD = 64  # the text rows the joint sequence carries (a 64-row multiple; a longer prompt's own rounded up)
STEPS = 8  # the card's few-step run (the official pipeline's default is 50)
GUIDANCE = 3.0  # the official pipeline's guidance scale (``ImagePipeline.GUIDANCE``)
LATENT_CHANNELS = 128  # the DiT's and the VAE's latent channels


class TextEncoder(Protocol):
    """The prompt's two branches: (S, 4096) fp32 rows each."""

    def __call__(self, prompt: str, negative_prompt: str) -> tuple[np.ndarray, np.ndarray]: ...


class Backend(Protocol):
    """What runs each network (a test passes its own). ``sample`` returns the latents and the sampling loop's seconds
    (the DiT's build is not in them); ``decode`` the image (1, 3, H, W) fp32 in [0, 1]."""

    def encode(self, prompt: str, negative_prompt: str) -> tuple[np.ndarray, np.ndarray]: ...

    def sample(self, positive: np.ndarray, negative: np.ndarray, *, steps: int, guidance: float, seed: int,
               width: int, height: int, progress: Callable[[int, int], None] | None = None) -> tuple[np.ndarray, float]: ...

    def decode(self, latents: np.ndarray, *, width: int, height: int) -> np.ndarray: ...


def check_pipeline(path: str) -> None:
    """NotImplementedError unless ``path`` is a diffusers directory of MOSS-Image's pipeline (its class, the DiT's
    shapes, the shift-5 Euler's config)."""
    with open(os.path.join(path, "model_index.json")) as f:
        cls = json.load(f).get("_class_name")
    with open(os.path.join(path, "transformer", "config.json")) as f:
        dit = json.load(f)
    with open(os.path.join(path, "scheduler", "scheduler_config.json")) as f:
        scheduler = json.load(f)
    if cls != "MOSSImagePipeline" or dit.get("dim") != 3072 or dit.get("num_layers") != 42 or \
            dit.get("text_dim") != 4096 or dit.get("latent_channels") != LATENT_CHANNELS or \
            scheduler.get("shift") != 5.0:
        raise NotImplementedError(
            f"{path}: not a MOSS-Image pipeline ({cls}, dim {dit.get('dim')}, {dit.get('num_layers')} layers, "
            f"text {dit.get('text_dim')}, shift {scheduler.get('shift')}); only the 9B DiT at shift 5 is supported")


def check_request(*, width: int, height: int, steps: int) -> None:
    """ValueError for a request the pipeline does not run: a 512 or 1024 square frame, at least one step."""
    if width != height or width not in SIZES:
        raise ValueError(f"{width}x{height}: only square {' and '.join(f'{s}x{s}' for s in SIZES)} images for now")
    if steps < 1:
        raise ValueError(f"{steps} steps: at least one")


def png(pixels: np.ndarray) -> bytes:
    """The PNG file of an image (H, W, 3) uint8 with PIL's encoder (the reference image's: adaptive filters)."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


class TextEncoder9B:
    """The prompt's text encoder: Qwen3.5-9B (Q4_K_M) on the NPU, its output-normed rows the joint sequence's text
    (the checkpoint's ``Qwen3_5Model``, the row layout the official pipeline's text projection folds)."""

    def __init__(self, path: str):
        from ..qwen35.qwen import Qwen

        t0 = time.perf_counter()
        self.model = Qwen(path)
        self.npu = self.model.load(capacity=4096, prefill=True)  # (the prompt fits: 4096 positions)
        self.t_load = time.perf_counter() - t0

    def __call__(self, prompt: str, negative_prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """The two branches' rows (S, 4096) fp32: the prompt's then the empty string's, each from an empty cache."""
        rows = []
        for text in (prompt, negative_prompt):
            ids = self.model.chat([{"role": "user", "content": text}], think=True)
            rows.append(np.asarray(self.npu.outputs(ids, None, norm=True), np.float32))
            self.npu.reset()
        return rows[0], rows[1]

    def release(self) -> None:
        """The 5.3 GB of weights back before the DiT's (they do not both fit a process)."""
        self.model = self.npu = None
        gc.collect()


class MossBackend:
    """The checkpoint's three networks on the NPU, loaded one after the other (``path``: the diffusers directory,
    ``text_model``: the 9B GGUF file). One image a process: the 9B encoder is released after the first request (the
    DiT's 4.98 GiB needs its 5.3 GB), and ``encode`` refuses a second one (``MossImage.txt2img``'s ValueError)."""

    def __init__(self, path: str, *, text_model: str):
        self.dit = os.path.join(path, "transformer")
        self.vae = os.path.join(path, "vae")
        self.text_encoder: TextEncoder9B | None = TextEncoder9B(text_model)  # (the pipeline's load time)
        self.pipe = None  # (``models.moss_image.moss_pipeline.ImagePipeline`` while a request runs)
        self.t_build = 0.0  # (its seconds, the last request's)

    def encode(self, prompt: str, negative_prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """The prompt's rows, then the encoder's weights back (the DiT's build takes the memory). ValueError on a
        second request: the encoder was released, and one process draws one image."""
        encoder = self.text_encoder
        if encoder is None:
            raise ValueError("MOSS-Image: one image a process: the 9B text encoder was released after the first "
                             "image (its 5.3 GB and the DiT's 4.98 GiB do not both fit one process); run another "
                             "process for a second one")
        positive, negative = encoder(prompt, negative_prompt)
        encoder.release()
        self.text_encoder = None
        return positive, negative

    def sample(self, positive: np.ndarray, negative: np.ndarray, *, steps: int, guidance: float, seed: int,
               width: int, height: int, progress: Callable[[int, int], None] | None = None) -> tuple[np.ndarray, float]:
        """The DiT's build (reported on stderr: its seconds are no sampling step's), the ``steps`` of the CFG Euler,
        then the latents (1, 128, H / 16, W / 16) fp32. The DiT is released at the end: the VAE's images have the memory
        to themselves."""
        from . import moss_pipeline as MP

        pad = max(TEXT_PAD, TEXT_PAD * math.ceil(max(len(positive), len(negative)) / TEXT_PAD))
        t0 = time.perf_counter()
        pipe = MP.ImagePipeline(self.dit, height=height, width=width, steps=steps, guidance=guidance, text_pad=pad,
                                vae="npu", vae_dir=self.vae, block="cfg")
        self.t_build = time.perf_counter() - t0
        self.pipe = pipe
        sys.stderr.write(f"MOSS-Image: the DiT built in {self.t_build:.1f} s: {pipe.tokens} joint rows ({pipe.video} "
                         f"video + {pad} text, {pipe.parts} the attention's parts), {pipe.preload_bytes() / 2**30:.2f} "
                         f"GiB preloaded\n")
        latents, timings = pipe.sample(
            positive, negative, seed=seed,
            progress=None if progress is None else lambda i, timing: progress(i + 1, steps))
        pipe.release_dit()
        return latents, timings["sampling"]

    def decode(self, latents: np.ndarray, *, width: int, height: int) -> np.ndarray:
        """The VAE decoder (built here: its levels by the image's size), one dispatch: the image (1, 3, H, W) fp32 in
        [0, 1]."""
        assert self.pipe is not None, "decode before sample"
        self.pipe.load_vae()
        image = self.pipe.decode(latents)
        self.pipe = None
        return image


class MossImage:
    """A diffusers directory of MOSS-Image (``backend``: what runs the networks, default ``MossBackend``'s; ``text_model``:
    the 9B text encoder's GGUF file, default ``artlite.settings.MOSS_TEXT``'s)."""

    name = "MOSS-Image"
    sizes = SIZES
    default_steps = STEPS  # (the request the CLI leaves unset: ``txt2img``'s own default)
    default_cfg_scale = GUIDANCE
    default_sampler = "euler"
    check_request = staticmethod(check_request)

    def __init__(self, path: str, *, backend: Backend | None = None, text_model: str | None = None):
        check_pipeline(path)
        self.path = path
        self.text_model = text_model
        if backend is None:
            text = model_path(text_model or settings.MOSS_TEXT.get())
            if not os.path.isfile(text):
                raise ValueError(f"{text}: the text encoder's GGUF file is absent (ARTLITE_MOSS_TEXT, "
                                 f"artlite.settings.MOSS_TEXT)")
            self.text_model = text
            self.backend = MossBackend(path, text_model=text)
        else:
            self.backend = backend

    def txt2img(self, prompt: str, *, negative_prompt: str = "", steps: int = STEPS, cfg_scale: float = GUIDANCE,
                sampler: str = "euler", seed: int = 42, width: int = 512, height: int = 512,
                progress: Callable[[int, int], None] | None = None) -> Txt2Img:
        """An image of ``prompt``: its two branches' rows, ``steps`` Euler steps of the DiT with guidance ``cfg_scale``
        away from ``negative_prompt``, the VAE's decode; ``progress(step, steps)`` after each step. ``sampler``: accepted
        and ignored (the scheduler has the official shift-5 Euler alone). One image a process: ``MossBackend``
        releases its text encoder here, so a second call raises ValueError."""
        check_request(width=width, height=height, steps=steps)
        if sampler != "euler":
            sys.stderr.write(f"{self.name}: sampler {sampler!r} ignored: its scheduler is the official shift-5 Euler\n")
        b = self.backend
        t0 = time.perf_counter()
        positive, negative = b.encode(prompt, negative_prompt)
        t1 = time.perf_counter()
        latents, t_steps = b.sample(positive, negative, steps=steps, guidance=cfg_scale, seed=seed, width=width,
                                    height=height, progress=progress)
        t2 = time.perf_counter()
        image = b.decode(latents, width=width, height=height)
        t3 = time.perf_counter()
        pixels = np.round(image[0].transpose(1, 2, 0) * 255.0).astype(np.uint8)
        return Txt2Img(pixels=pixels, png=png(pixels), latents=latents, t_text=t1 - t0, t_steps=t_steps, t_vae=t3 - t2)
