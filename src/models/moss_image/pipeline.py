"""Text to image with MOSS-Image (``MossImage.txt2img``): the official pipeline (``pipeline_moss_image.py``'s
``MOSSImagePipeline.__call__`` and its app's options) on a ``Backend`` that runs the three networks.

The run, as the official's: the prompts (or their given rows) through the text encoder, each alone; per step the DiT's
velocity of the positive branch, with classifier-free guidance (``cfg_scale`` != 1) the negative branch's, which skips
``uncond_skip_layers`` (default block 22) inside the window ``slg_start <= i / steps < slg_stop``, and with skip-layer
guidance (``slg_layers``, ``slg_scale`` > 0) inside that window a third, the positive branch skipping ``slg_layers``;
their fp32 combination and the Euler update on the scheduler's snapped grid (``sampling``); the final latents through
the VAE decoder, clamped to [-1, 1], as 8-bit pixels the way diffusers' ``VaeImageProcessor`` makes them. Several
prompts and ``images`` images per prompt are one batch: sample k is prompt k // images, its initial noise the k-th of
one draw of the whole batch's shape (the official's, with one CPU generator).

A ``Backend`` runs the networks (``load_backend``: the text encoder, the DiT and the VAE's decoder on the NPU; the tests'
backends run the official classes in torch, tests/moss_image/ref.py):
- ``text_encoder(prompts, max_length)``: each prompt's rows (L, text_dim) fp32: Qwen3.5-9B's output-normed hidden
  states of the prompt alone in its chat template with thinking enabled, at most ``max_length`` tokens
  (``text_encoder.TextEncoder``: a run's prompts in one call, positive and negative ones together);
- ``transformer(latents, timestep, branches)``: the DiT's velocity (B, 128, H / 16, W / 16) fp32 per ``Branch`` (its
  samples' text rows and the blocks it skips), all from the same latents (B, 128, H / 16, W / 16) fp32; one with a
  ``begin(timesteps)`` method gets each run's timesteps before its first step (the NPU's ``dit.NpuDit``: its state
  across steps reset, the steps' modulation prepared);
- ``decoder(latents)``: images (B, 3, H, W) fp32 in about [-1, 1] (the VAE's BatchNorm statistics undone, the 2 x 2
  patches unpacked, FLUX.2's decoder: ``vae.NpuVae``).
"""

import json
import math
import os
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .sampling import Scheduler, euler, guided, noise, skip_active
from .sizes import LATENT, check_size

STEPS = 50  # (the official defaults)
GUIDANCE = 3.0
UNCOND_SKIP_LAYERS = (22,)
MAX_SEQUENCE_LENGTH = 4096
SIZE = 1024


@dataclass(frozen=True)
class Branch:
    """One forward of a step: the text rows of each sample of the batch, (L_k, text_dim) fp32 each, and the blocks
    the DiT skips."""

    contexts: tuple[np.ndarray, ...]
    skip: frozenset[int] = frozenset()


class TextEncoder(Protocol):
    def __call__(self, prompts: Sequence[str], max_length: int) -> list[np.ndarray]: ...


class Transformer(Protocol):
    def __call__(self, latents: np.ndarray, timestep: np.float32, branches: Sequence[Branch]) -> list[np.ndarray]: ...


class Decoder(Protocol):
    def __call__(self, latents: np.ndarray) -> np.ndarray: ...


@dataclass
class Backend:
    """What runs each network."""

    text_encoder: TextEncoder
    transformer: Transformer
    decoder: Decoder


@dataclass
class Txt2Img:
    """A run's images and where the time went."""

    images: list[np.ndarray]  # (H, W, 3) uint8 per sample (none for ``output="latents"``)
    latents: np.ndarray  # (B, 128, H / 16, W / 16) fp32: the sampler's result
    seed: int  # (the noise's: a drawn one for seed -1)
    steps: int  # (the snapped grid's: maybe fewer than asked)
    t_text: float  # seconds: text encoder
    t_steps: float  # the sampler's steps
    t_vae: float  # VAE decoder


def load_backend(path: str, *, decoder: Decoder | None = None) -> Backend:
    """The networks of a MOSS-Image directory on the NPU (the text encoder: ``text_encoder.TextEncoder``, the DiT:
    ``dit.NpuDit``, the VAE's decoder on the DiT's overlay: ``vae.NpuVae``; ``decoder``: another one instead)."""
    from .dit import NpuDit  # (dit imports this module)
    from .text_encoder import TextEncoder

    dit = NpuDit(path)
    if decoder is None:
        from .vae import NpuVae

        decoder = NpuVae(path, npu=dit.npu)
    return Backend(text_encoder=TextEncoder(path), transformer=dit, decoder=decoder)


def check_pipeline(path: str) -> None:
    """NotImplementedError unless ``path`` is a diffusers directory of MOSS-Image's pipeline (its classes, latents of
    128 channels: FLUX.2's 32 in 2 x 2 patches)."""
    with open(os.path.join(path, "model_index.json")) as f:
        index = json.load(f)
    with open(os.path.join(path, "transformer", "config.json")) as f:
        dit = json.load(f)
    classes = (index.get("_class_name"), (index.get("transformer") or [None, None])[1],
               (index.get("scheduler") or [None, None])[1], (index.get("vae") or [None, None])[1])
    if classes != ("MOSSImagePipeline", "MOSSImageTransformer", "MOSSImageScheduler", "AutoencoderKLFlux2") or \
            dit.get("latent_channels", 128) != 128:
        raise NotImplementedError(f"{path}: not a MOSS-Image pipeline ({', '.join(map(str, classes))}, "
                                  f"{dit.get('latent_channels')} latent channels)")


def skip_set(layers: Sequence[int] | None, depth: int, name: str) -> frozenset[int]:
    """Block indices as the official validates them (``_validate_skip_layers``): integers in [0, depth)."""
    layers = () if layers is None else tuple(layers)
    if any(type(i) is not int or not 0 <= i < depth for i in layers):
        raise ValueError(f"{name} must contain integer block indices in [0, {depth})")
    return frozenset(layers)


def pixels(images: np.ndarray) -> list[np.ndarray]:
    """Decoded images (B, 3, H, W) in [-1, 1] -> (H, W, 3) uint8 each: VaeImageProcessor's ``(x / 2 + 0.5)`` clamped to
    [0, 1], times 255, rounded half to even (fp32)."""
    x = np.clip(np.asarray(images, np.float32) * np.float32(0.5) + np.float32(0.5), 0, 1)
    u8 = np.round(x.transpose(0, 2, 3, 1) * np.float32(255)).astype(np.uint8)
    return list(u8)


class MossImage:
    """A diffusers directory of MOSS-Image, SFT or Base (``backend``: what runs the networks, default
    ``load_backend``'s)."""

    name = "MOSS-Image"

    def __init__(self, path: str, *, backend: Backend | None = None):
        check_pipeline(path)
        self.path = path
        with open(os.path.join(path, "transformer", "config.json")) as f:
            self.config = json.load(f)
        self.depth = int(self.config.get("num_layers", 42))
        self.scheduler = Scheduler.from_config(os.path.join(path, "scheduler", "scheduler_config.json"))
        self.backend = backend or load_backend(path)

    def txt2img(self, prompt: str | Sequence[str] | None = None, *, negative_prompt: str | Sequence[str] = "",
                width: int = SIZE, height: int = SIZE, steps: int = STEPS, cfg_scale: float = GUIDANCE,
                shift: float | None = None, seed: int = 42, images: int = 1,
                uncond_skip_layers: Sequence[int] | None = UNCOND_SKIP_LAYERS, slg_layers: Sequence[int] | None = None,
                slg_scale: float = 0.0, slg_start: float = 0.0, slg_stop: float = 1.0,
                max_sequence_length: int = MAX_SEQUENCE_LENGTH, output: str = "pixels",
                latents: np.ndarray | None = None, prompt_rows: Sequence[np.ndarray] | None = None,
                negative_rows: Sequence[np.ndarray] | None = None,
                progress: Callable[[int, int], None] | None = None) -> Txt2Img:
        """The images of ``prompt`` (one, or a batch), ``images`` per prompt: ``steps`` Euler steps (the snapped grid
        may run fewer) of the scheduler at ``shift`` (None: its config's), guidance ``cfg_scale`` away from
        ``negative_prompt`` (one, or one per prompt), the noise of ``seed`` (-1: a random one), the official's skip
        and SLG options (module docstring); ``output`` "pixels" or "latents" (no decoding). ``latents``: the
        initial latents in place of the noise; ``prompt_rows`` / ``negative_rows``: each prompt's encoded rows in place
        of the text encoder's; ``progress(step, steps)`` after each step."""
        uncond = skip_set(uncond_skip_layers, self.depth, "uncond_skip_layers")
        slg = skip_set(slg_layers, self.depth, "slg_layers")
        if not math.isfinite(slg_scale) or slg_scale < 0:
            raise ValueError("slg_scale must be finite and nonnegative")
        if not 0 <= slg_start <= slg_stop <= 1:
            raise ValueError("require 0 <= slg_start <= slg_stop <= 1")
        check_size(width, height)
        if output not in ("pixels", "latents"):
            raise ValueError(f"output {output!r}: pixels or latents")
        if images < 1 or not math.isfinite(cfg_scale) or cfg_scale < 0:
            raise ValueError("invalid image count or guidance scale")
        if not 1 <= max_sequence_length <= MAX_SEQUENCE_LENGTH:
            raise ValueError(f"max_sequence_length must be between 1 and {MAX_SEQUENCE_LENGTH}")
        if (prompt is None) == (prompt_rows is None):
            raise ValueError("provide exactly one of prompt and prompt_rows")
        if seed == -1:
            seed = secrets.randbelow(2**32)  # (the official app's random seed)
        scheduler = self.scheduler if shift is None else Scheduler(shift, self.scheduler.training_shift,
                                                                   self.scheduler.train_steps)
        sigmas = scheduler.sigmas(steps)
        timesteps = scheduler.timesteps(sigmas)
        b = self.backend
        t0 = time.perf_counter()
        guidance = cfg_scale != 1.0
        prompts = [] if prompt is None else [prompt] if isinstance(prompt, str) else list(prompt)
        batch = len(prompts) if prompt_rows is None else len(prompt_rows)
        if not batch:
            raise ValueError("no prompt")
        negatives = [] if not guidance or negative_rows is not None else \
            [negative_prompt] * batch if isinstance(negative_prompt, str) else list(negative_prompt)
        if len(negatives) not in (0, batch):
            raise ValueError("negative_prompt must match the prompts' count")
        texts = list(dict.fromkeys(prompts + negatives))  # (each prompt once, all in one call)
        rows = dict(zip(texts, b.text_encoder(texts, max_sequence_length), strict=True)) if texts else {}
        positive = list(prompt_rows) if prompt_rows is not None else [rows[t] for t in prompts]
        negative = [] if not guidance else list(negative_rows) if negative_rows is not None else \
            [rows[t] for t in negatives]
        if guidance and len(negative) != batch:
            raise ValueError("negative_rows must match the prompts' count")
        pos = tuple(r for r in positive for _ in range(images))  # (each prompt's images in turn)
        neg = tuple(r for r in negative for _ in range(images))
        t1 = time.perf_counter()
        shape = (batch * images, int(self.config.get("latent_channels", 128)), height // LATENT, width // LATENT)
        if latents is None:
            x = noise(seed, shape)
        elif tuple(latents.shape) != shape:
            raise ValueError(f"latents must have shape {shape}")
        else:
            x = np.asarray(latents, np.float32)
        n = len(timesteps)
        if (begin := getattr(b.transformer, "begin", None)) is not None:
            begin(timesteps)
        for i, t in enumerate(timesteps):
            active = skip_active(i, n, slg_start, slg_stop)
            branches = [Branch(pos)]
            if guidance:
                branches.append(Branch(neg, uncond if uncond and active else frozenset()))
            slg_on = bool(slg) and slg_scale > 0 and active
            if slg_on:
                branches.append(Branch(pos, slg))
            v = b.transformer(x, t, branches)
            x = euler(x, guided(v[0], v[1] if guidance else None, v[-1] if slg_on else None, cfg_scale=cfg_scale,
                                slg_scale=slg_scale), sigmas[i], sigmas[i + 1])
            if progress is not None:
                progress(i + 1, n)
        t2 = time.perf_counter()
        out = [] if output == "latents" else pixels(np.clip(b.decoder(x), -1, 1))
        t3 = time.perf_counter()
        return Txt2Img(images=out, latents=x, seed=seed, steps=n, t_text=t1 - t0, t_steps=t2 - t1, t_vae=t3 - t2)
