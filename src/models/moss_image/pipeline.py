"""Text to image with MOSS-Image (``MossImage.txt2img``): the official pipeline (``pipeline_moss_image.py``'s
``MOSSImagePipeline.__call__`` and its app's options) on a ``Backend`` that runs the three networks.

The run, as the official's: the prompt and the negative prompt through the text encoder, each alone; per step the DiT's
velocity of the positive branch, with classifier-free guidance (``cfg_scale`` != 1) the negative branch's, which skips
``uncond_skip_layers`` (default block 22) inside the window ``slg_start <= i / steps < slg_stop``, and with skip-layer
guidance (``slg_layers``, ``slg_scale`` > 0) inside that window a third, the positive branch skipping ``slg_layers``;
their fp32 combination and the Euler update on the scheduler's snapped grid (``sampling``); the final latents through
the VAE decoder, clamped to [-1, 1], as 8-bit pixels the way diffusers' ``VaeImageProcessor`` makes them. The
``images`` images are one batch: sample k's initial noise the k-th of one draw of the batch's shape (the official's,
with one CPU generator). Not the official's: with ``cfg_reuse`` N the negative branch runs in every N-th step, and the
steps between take the guidance's direction (positive less negative velocity) of the last such step.

A ``Backend`` runs the networks (``load_backend``: the text encoder, the DiT and the VAE's decoder on the NPU, loaded by
``MossImage.load`` or the first ``txt2img``; the tests set ``MossImage.backend`` to backends that run the official
classes in torch, tests/moss_image/ref.py):
- ``text_encoder(prompts, max_length)``: each prompt's rows (L, text_dim) fp32: Qwen3.5-9B's output-normed hidden
  states of the prompt alone in its chat template with thinking enabled, at most ``max_length`` tokens
  (``text_encoder.TextEncoder``: a run's prompts in one call, positive and negative ones together);
- ``transformer(latents, timestep, branches)``: the DiT's velocity (B, 128, H / 16, W / 16) fp32 per ``Branch`` (its
  samples' text rows and the blocks it skips), all from the same latents (B, 128, H / 16, W / 16) fp32;
- ``decoder(latents)``: images (B, 3, H, W) fp32 in about [-1, 1] (the VAE's BatchNorm statistics undone, the 2 x 2
  patches unpacked, FLUX.2's decoder: ``vae.NpuVae``).

Its optional hooks (the NPU's parts give them):
- ``length(prompt)``: a prompt's tokens before the cut (``Txt2Img.tokens``);
- ``prepare(height, width)``: the image size before the first step (the NPU's decoder: the size's program built, its
  tensors' share of the device's shared buffer asked before the DiT's, whose programs a move of that buffer builds
  again);
- ``begin(timesteps)``: each run's timesteps before its first step (the NPU's ``dit.NpuDit``: its state across steps
  reset, the steps' modulation prepared);
- ``check(width, height, lengths, skips, depth)``: ValueError for a forward the networks do not run (the NPU's:
  ``dit.check_forward``).

``MossImage.check_request`` refuses a request before it runs: the official pipeline's checks, and where the NPU runs
it (``load_backend``'s backend, or none loaded yet) the NPU's limits (``dit.check_forward``: the largest preset's
pixels, a forward's tokens).
"""

import json
import math
import os
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from artlite.lora import parse

from .. import Txt2Img
from .branch import Branch
from .sampling import Scheduler, euler, guided, noise, skip_active
from .sizes import LATENT, check_size

STEPS = 50  # (the official defaults)
GUIDANCE = 3.0
UNCOND_SKIP_LAYERS = (22,)
MAX_SEQUENCE_LENGTH = 4096
SIZE = 1024
SEED = 42  # (the official app's)
SAMPLER = "euler"  # (the official's only one: Euler on the snapped grid)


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
    load_times: dict[str, float] = field(default_factory=dict)  # (seconds per part: ``load_backend``'s)
    length: Callable[[str], int] | None = None  # (the hooks: module docstring)
    prepare: Callable[[int, int], None] = lambda height, width: None
    begin: Callable[[np.ndarray], None] = lambda timesteps: None
    check: Callable[[int, int, list, list, int], None] | None = None


def load_backend(path: str, *, text_encoder: str | None = None, loras: Sequence[tuple[str, float]] = ()) -> Backend:
    """The networks of a MOSS-Image directory on the NPU (the text encoder: ``text_encoder.TextEncoder``, its weights
    from ``text_encoder``, a Qwen3.5-9B GGUF file, if given; the DiT: ``dit.NpuDit``, with ``loras``' files (path,
    strength) merged; the VAE's decoder on the DiT's overlay: ``vae.NpuVae``), each part's load time in
    ``Backend.load_times``."""
    from .dit import NpuDit, check_forward
    from .text_encoder import TextEncoder
    from .vae import NpuVae

    times = {}
    t0 = time.perf_counter()
    dit = NpuDit(path, loras=loras)
    times["DiT"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    decoder = NpuVae(path, npu=dit.npu)
    times["VAE decoder"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    text = TextEncoder(path, weights=text_encoder)
    times["text encoder"] = time.perf_counter() - t0
    return Backend(text_encoder=text, transformer=dit, decoder=decoder, load_times=times, length=text.length,
                   prepare=decoder.prepare, begin=dit.begin, check=check_forward)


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
    """A diffusers directory of MOSS-Image, SFT or Base: its configurations read at once, its networks at ``load``
    (``load_backend``'s on the NPU; ``text_encoder``: a Qwen3.5-9B GGUF file whose weights the NPU's text encoder
    takes, ``lora``: LoRA files for the DiT with their strengths (``artlite.lora.parse``'s text), both checked at
    once)."""

    name = "MOSS-Image"
    samplers = (SAMPLER,)
    backend: Backend | None = None  # (what runs the networks: ``load``'s)

    def __init__(self, path: str, *, text_encoder: str | None = None, lora: str | None = None):
        check_pipeline(path)
        self.path = path
        with open(os.path.join(path, "transformer", "config.json")) as f:
            self.config = json.load(f)
        self.depth = int(self.config.get("num_layers", 42))
        self.scheduler = Scheduler.from_config(os.path.join(path, "scheduler", "scheduler_config.json"))
        if text_encoder is not None:
            from .text_encoder import check_weights

            check_weights(path, text_encoder)
        self.text_encoder = text_encoder
        self.loras = parse(lora or "")
        if self.loras:
            from artlite.hf_model import HfModel

            from .lora import changes

            changes(HfModel(os.path.join(path, "transformer")), self.loras)

    def load(self) -> Backend:
        """The backend, loaded at the first call (``load_backend``)."""
        if self.backend is None:
            self.backend = load_backend(self.path, text_encoder=self.text_encoder, loras=self.loras)
        return self.backend

    def check_request(self, *, width: int = SIZE, height: int = SIZE, steps: int = STEPS, cfg_scale: float = GUIDANCE,
                      shift: float | None = None, seed: int = SEED, images: int = 1, sampler: str = SAMPLER,
                      uncond_skip_layers: Sequence[int] | None = UNCOND_SKIP_LAYERS,
                      slg_layers: Sequence[int] | None = None, slg_scale: float = 0.0, slg_start: float = 0.0,
                      slg_stop: float = 1.0, cfg_reuse: int = 1) -> None:
        """ValueError for what ``txt2img`` refuses with these options, before anything runs: the official pipeline's
        checks (its ``_validate_skip_layers``, the scheduler's), the sampler, the seed's range, and where the NPU runs
        it (``Backend.check``; not loaded yet: ``load_backend``'s) the NPU's limits (the prompt's tokens unknown here:
        the forward's image tokens alone)."""
        uncond = skip_set(uncond_skip_layers, self.depth, "uncond_skip_layers")
        slg = skip_set(slg_layers, self.depth, "slg_layers")
        if not math.isfinite(slg_scale) or slg_scale < 0:
            raise ValueError("slg_scale must be finite and nonnegative")
        if not 0 <= slg_start <= slg_stop <= 1:
            raise ValueError("require 0 <= slg_start <= slg_stop <= 1")
        check_size(width, height)
        if images < 1 or not math.isfinite(cfg_scale) or cfg_scale < 0:
            raise ValueError("invalid image count or guidance scale")
        if cfg_reuse < 1:
            raise ValueError(f"cfg_reuse {cfg_reuse}: the steps from one negative branch to the next, 1 or more")
        if sampler.lower() != SAMPLER:
            raise ValueError(f"sampler {sampler!r}: {self.name} runs the official Euler sampler only")
        if not -1 <= seed < 2**64:
            raise ValueError(f"seed {seed}: 0 .. 2^64 - 1, or -1 for a random one")
        n = len(self._scheduler(shift).sigmas(steps)) - 1
        if self.backend is None:
            from .dit import check_forward as check
        else:
            check = self.backend.check
        if check is not None:
            skips = [frozenset()] + ([uncond] if cfg_scale != 1.0 else [])
            if slg and slg_scale > 0 and any(skip_active(i, n, slg_start, slg_stop) for i in range(n)):
                skips.append(slg)
            check(width, height, [[0] * images] * len(skips), skips, self.depth)

    def _scheduler(self, shift: float | None) -> Scheduler:
        return self.scheduler if shift is None else Scheduler(shift, self.scheduler.training_shift,
                                                              self.scheduler.train_steps)

    def txt2img(self, prompt: str, *, negative_prompt: str = "", width: int = SIZE, height: int = SIZE,
                steps: int = STEPS, cfg_scale: float = GUIDANCE, shift: float | None = None, seed: int = SEED,
                images: int = 1, sampler: str = SAMPLER, uncond_skip_layers: Sequence[int] | None = UNCOND_SKIP_LAYERS,
                slg_layers: Sequence[int] | None = None, slg_scale: float = 0.0, slg_start: float = 0.0,
                slg_stop: float = 1.0, cfg_reuse: int = 1,
                progress: Callable[[int, int], None] | None = None) -> Txt2Img:
        """``images`` images of ``prompt``: ``steps`` Euler steps (the snapped grid may run fewer; ``sampler``:
        "euler", the only one) of the scheduler at ``shift`` (None: its config's), guidance ``cfg_scale`` away from
        ``negative_prompt``, the noise of ``seed`` (-1: a random one), the official's skip and SLG options and
        ``cfg_reuse`` (module docstring); ``progress(step, steps)`` after each step."""
        self.check_request(width=width, height=height, steps=steps, cfg_scale=cfg_scale, shift=shift, seed=seed,
                           images=images, sampler=sampler, uncond_skip_layers=uncond_skip_layers,
                           slg_layers=slg_layers, slg_scale=slg_scale, slg_start=slg_start, slg_stop=slg_stop,
                           cfg_reuse=cfg_reuse)
        uncond = skip_set(uncond_skip_layers, self.depth, "uncond_skip_layers")
        slg = skip_set(slg_layers, self.depth, "slg_layers")
        if seed == -1:
            seed = secrets.randbelow(2**32)  # (the official app's random seed)
        scheduler = self._scheduler(shift)
        sigmas = scheduler.sigmas(steps)
        timesteps = scheduler.timesteps(sigmas)
        b = self.load()
        t0 = time.perf_counter()
        guidance = cfg_scale != 1.0
        texts = list(dict.fromkeys([prompt, negative_prompt] if guidance else [prompt]))  # (each once, in one call)
        rows = dict(zip(texts, b.text_encoder(texts, MAX_SEQUENCE_LENGTH), strict=True))
        tokens = [(len(rows[prompt]), len(rows[prompt]) if b.length is None else b.length(prompt))]
        pos = (rows[prompt],) * images
        neg = (rows[negative_prompt],) * images if guidance else ()
        t1 = time.perf_counter()
        x = noise(seed, (images, int(self.config.get("latent_channels", 128)), height // LATENT, width // LATENT))
        n = len(timesteps)
        b.prepare(height, width)
        b.begin(timesteps)
        t_first = 0.0
        for i, t in enumerate(timesteps):
            active = skip_active(i, n, slg_start, slg_stop)
            branches = [Branch(pos)]
            fresh = guidance and i % cfg_reuse == 0
            if fresh:
                branches.append(Branch(neg, uncond if uncond and active else frozenset()))
            slg_on = bool(slg) and slg_scale > 0 and active
            if slg_on:
                branches.append(Branch(pos, slg))
            v = b.transformer(x, t, branches)
            if fresh:
                away = v[0] - v[1] if cfg_reuse > 1 else None
            neg_v = v[1] if fresh else v[0] - away if guidance else None
            x = euler(x, guided(v[0], neg_v, v[-1] if slg_on else None, cfg_scale=cfg_scale,
                                slg_scale=slg_scale), sigmas[i], sigmas[i + 1])
            if not i:
                t_first = time.perf_counter() - t1
            if progress is not None:
                progress(i + 1, n)
        t2 = time.perf_counter()
        out = pixels(np.clip(b.decoder(x), -1, 1))
        t3 = time.perf_counter()
        params = {"width": width, "height": height, "steps": steps, "sampler": SAMPLER, "cfg_scale": cfg_scale,
                  "shift": scheduler.shift, "seed": seed, "images": images, "negative_prompt": negative_prompt,
                  "uncond_skip_layers": sorted(uncond), "slg_layers": sorted(slg), "slg_scale": slg_scale,
                  "slg_start": slg_start, "slg_stop": slg_stop, "cfg_reuse": cfg_reuse}
        return Txt2Img(images=out, latents=x, seed=seed, steps=n, tokens=tokens, params=params, t_text=t1 - t0,
                       t_first=t_first, t_steps=t2 - t1, t_vae=t3 - t2)
