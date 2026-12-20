# Derived from MOSS-Image's pipeline_moss_image.py (OpenMOSS-Team, shipped with the MOSS-Image checkpoints) and from
# diffusers (FlowMatchEulerDiscreteScheduler, randn_tensor, VaeImageProcessor's postprocessing; Copyright The
# HuggingFace Team, Stability AI and Katherine Crowson). Apache License 2.0. Modified for Artlite: see LICENSE in this
# directory.
"""MOSS-Image's official computation in torch (tests only): the reference of ``models.moss_image``.

- The DiT: the official classes of ``pipeline_moss_image.py`` (``MOSSImageTransformer`` and its blocks), diffusers'
  mixins dropped; ``load_transformer`` assigns the checkpoint's bf16 tensors in place (the memory-mapped shards: no
  copy), the fp32 RoPE bands made again as the official load does. ``tiny_transformer``: the same class at a few
  channels with random bf16 weights (the pipeline's fast tests).
- ``Scheduler``: ``MOSSImageScheduler.set_timesteps`` (the snapped grid, in torch) over diffusers'
  ``FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=)`` and ``step``.
- ``pipeline``: ``MOSSImagePipeline.__call__`` from given prompt rows (``prompt_embeds``) to the final latents (the
  noise of a CPU generator, CFG with the negative branch's skipped blocks, SLG, the fp32 Euler update);
  ``decode``: its VAE part (the BatchNorm statistics undone, the 2 x 2 patches unpacked, FLUX.2's decoder:
  ``diffusers_ref.VaeDecoder``, clamped); ``postprocess``: diffusers' ``VaeImageProcessor`` to 8-bit pixels.
- ``backend``: these as the host pipeline's ``Backend`` (``Memo``: a DiT's forwards cached by their inputs, so a run
  that repeats the official's costs no DiT time).

Checked once against the official pipeline with diffusers (not a dependency of the tests): the scheduler's grids at
every step count and six shifts, the loop's latents at 256² (CFG, block 22 skipped, SLG), the decoder's pixels, all
bit for bit.
"""

import hashlib
import os
import warnings
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Self

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from artlite.hf_model import HfModel
from models.moss_image.pipeline import Backend, Branch

from ..diffusers_ref import VaeDecoder, load_safetensors

# ---- the official model classes (pipeline_moss_image.py, diffusers' mixins dropped)----------------------------------

class _RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rope: torch.Tensor, heads: int) -> torch.Tensor:
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = _rotate(q.reshape(shape), rope).transpose(1, 2)
    k = _rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).flatten(2)


class _TextBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(_attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _TextProjection(nn.Module):
    def __init__(self, text_dim: int, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([_TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x = self.proj(x.to(self.proj.weight.dtype))
        for block in self.blocks:
            x = block(x, rope)
        return x


class _Block(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            name: nn.Linear(dim, dim, bias=False) for name in ("q", "k", "v", "o")
        })
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, modulation: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        dtype = self.proj["q"].weight.dtype
        y = y.to(dtype)
        q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj["o"](_attention(q, k, self.proj["v"](y), rope, self.heads)) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
        return x + self.proj["ffn_down"](_situ(hidden, gate)) * gate_f[:, None]


class _RoPE(nn.Module):
    def __init__(self, head_dim: int, base: float) -> None:
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = base
        self.register_buffer("bands", self._default_bands(torch.device("cpu")))

    def _default_bands(self, device: torch.device) -> torch.Tensor:
        # (the training's CPU fp32 construction: 1 / base^(i / bands), never rounded through bf16)
        exponent = torch.arange(self.num_bands, device="cpu", dtype=torch.float32) / self.num_bands
        return (1 / (self.base ** exponent)).to(device)

    def _apply(self, fn: object, recurse: bool = True) -> Self:
        super()._apply(fn, recurse=recurse)  # type: ignore[arg-type]
        self.bands = self._default_bands(self.bands.device)  # (fp32 cannot be recovered once rounded to bf16)
        return self

    def _load_from_state_dict(self, *args: object, **kwargs: object) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self.bands = self._default_bands(self.bands.device)  # (derived constants; the key is for compatibility)

    def forward(self, height: int, width: int, text_length: int, device: torch.device) -> torch.Tensor:
        if self.bands.dtype != torch.float32:
            self.bands = self._default_bands(device)
        h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
        image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1).flatten(0, 1).float()
        image[:, 2] -= (height - 1) / 2
        image[:, 3] -= (width - 1) / 2
        text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
        text[:, 1] = torch.arange(text_length, device=device)
        phase = torch.cat((image, text), 0).unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


class MOSSImageTransformer(nn.Module):
    """The DiT (the official class's forward, diffusers' ModelMixin/ConfigMixin removed)."""

    def __init__(self, dim: int = 3072, ffn_dim: int = 8192, num_heads: int = 24, num_layers: int = 42,
                 text_dim: int = 4096, freq_dim: int = 256, latent_channels: int = 128,
                 rope_base: float = 10000.0) -> None:
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError("Require dim divisible by heads, head_dim divisible by 8, and even freq_dim.")
        self.config = SimpleNamespace(dim=dim, ffn_dim=ffn_dim, num_heads=num_heads, num_layers=num_layers,
                                      text_dim=text_dim, freq_dim=freq_dim, latent_channels=latent_channels,
                                      rope_base=rope_base)
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = _TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                encoder_attention_mask: torch.Tensor | None = None, return_dict: bool = True,
                skip_layers: Sequence[int] | None = None) -> SimpleNamespace:
        skip = _validate_skip_layers(skip_layers, len(self.layers))
        if hidden_states.ndim != 4 or hidden_states.shape[1] != self.config.latent_channels:
            raise ValueError("hidden_states must be [B, latent_channels, H, W].")
        batch, _, height, width = hidden_states.shape
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError("encoder_hidden_states must be [B, S, text_dim].")
        mask = encoder_attention_mask
        if mask is None:
            mask = torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
        if mask.shape != encoder_hidden_states.shape[:2] or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("encoder_attention_mask must be a binary [B, S] mask.")
        times = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).reshape(-1)
        times = times.expand(batch)
        half = self.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
        time = self.time_embedding(embedding.to(self.time_embedding[0].weight.dtype)).float()
        mod = self.shared_block_modulation(time.to(self.shared_block_modulation.weight.dtype)).view(batch, 6, -1)
        head = self.video_head_modulation(time.to(self.video_head_modulation.weight.dtype)).view(batch, 2, -1)
        outputs = []
        for index in range(batch):
            context = encoder_hidden_states[index:index + 1, mask[index].bool()]
            if context.shape[1] == 0:
                raise ValueError("Each sample needs at least one valid text token.")
            video = hidden_states[index:index + 1].flatten(2).transpose(1, 2)
            video = self.video_embedder(video.to(self.video_embedder.weight.dtype).contiguous())
            rope = self.rope(height, width, context.shape[1], hidden_states.device).to(video.dtype)
            text = self.text_embedder(context, rope[:, height * width:])
            x = torch.cat((video, text), 1)
            for layer_index, layer in enumerate(self.layers):
                if layer_index not in skip:
                    x = layer(x, rope, mod[index:index + 1])
            x = self.final_norm_video(x[:, :height * width].to(self.final_norm_video.weight.dtype))
            x = x * (1 + head[index:index + 1, 1, None]) + head[index:index + 1, 0, None]
            x = self.final_linear_video(x.to(self.final_linear_video.weight.dtype))
            outputs.append(x.transpose(1, 2).reshape(1, -1, height, width))
        sample = torch.cat(outputs)
        return SimpleNamespace(sample=sample) if return_dict else (sample,)  # type: ignore[return-value]


def _validate_skip_layers(layers: Sequence[int] | None, depth: int, name: str = "skip_layers") -> frozenset[int]:
    layers = () if layers is None else tuple(layers)
    if any(type(index) is not int or not 0 <= index < depth for index in layers):
        raise ValueError(f"{name} must contain integer block indices in [0, {depth}).")
    return frozenset(layers)


# ---- the checkpoint--------------------------------------------------------------------------------------------------

def load_transformer(path: str) -> MOSSImageTransformer:
    """The DiT of a ``transformer/`` directory, its tensors the shards' memory-mapped bytes (BF16 as bfloat16: never
    written, so the read-only mapping is safe)."""
    hf = HfModel(path)
    cfg = {k: hf.config[k] for k in ("dim", "ffn_dim", "num_heads", "num_layers", "text_dim", "freq_dim",
                                     "latent_channels", "rope_base") if k in hf.config}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # (torch.from_numpy of a read-only mapping)
        state = {n: _tensor(hf.hf_array(n)) for n in hf.hf_names()}
    with torch.device("meta"):
        model = MOSSImageTransformer(**cfg)
    model.load_state_dict(state, strict=True, assign=True)
    model.rope.bands = model.rope._default_bands(torch.device("cpu"))  # (the official load's reset)
    return model.eval()


def _tensor(a: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(a)
    return t.view(torch.bfloat16) if a.dtype == np.uint16 else t


def tiny_transformer(seed: int = 0, *, layers: int = 24, dim: int = 32, heads: int = 2, text_dim: int = 16
                     ) -> MOSSImageTransformer:
    """The DiT's class at a few channels (head_dim 16), its weights random and bf16 (the norms' too)."""
    torch.manual_seed(seed)
    model = MOSSImageTransformer(dim=dim, ffn_dim=2 * dim, num_heads=heads, num_layers=layers, text_dim=text_dim)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(("norm.weight", "norm1.weight", "norm2.weight", "norm_video.weight")):
                p.uniform_(0.5, 1.5)
            elif n.endswith(".bias"):
                p.uniform_(-0.1, 0.1)
    return model.to(torch.bfloat16).eval()


# ---- the scheduler---------------------------------------------------------------------------------------------------

class Scheduler:
    """``MOSSImageScheduler`` (``set_timesteps``, ``step``) with diffusers' base class's parts it runs."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, training_shift: float = 1.0) -> None:
        self.num_train_timesteps, self.shift, self.training_shift = num_train_timesteps, shift, training_shift
        self._shift = 1.0
        self.timesteps = self.sigmas = torch.zeros(0)
        self._step_index: int | None = None

    def set_timesteps(self, num_inference_steps: int = 50) -> None:
        if num_inference_steps < 1 or self.shift <= 0 or self.training_shift <= 0:
            raise ValueError("Steps and shifts must be positive.")
        total = self.num_train_timesteps

        def grid(count: int, shift: float) -> torch.Tensor:
            lower = shift / (total + shift - 1)
            values = torch.linspace(1, lower, count)
            return shift * values / (1 + (shift - 1) * values)

        sigmas = grid(num_inference_steps, self.shift)
        training = grid(total, self.training_shift).flip(0)
        upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
        lower = (upper - 1).clamp(min=0)
        nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
        sigmas = torch.unique_consecutive(training[nearest])
        # (FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=sigmas.tolist()) at its shift 1.0)
        s = np.array(sigmas.tolist()).astype(np.float32)
        s = self._shift * s / (1 + (self._shift - 1) * s)
        s = torch.from_numpy(s).to(dtype=torch.float32)
        self.timesteps = s * self.num_train_timesteps
        self.sigmas = torch.cat([s, torch.zeros(1)])
        self._step_index = None

    def step(self, model_output: torch.Tensor, timestep: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        if self._step_index is None:
            indices = (self.timesteps == timestep).nonzero()
            self._step_index = int(indices[1 if len(indices) > 1 else 0].item())
        sample = sample.to(torch.float32)
        dt = self.sigmas[self._step_index + 1] - self.sigmas[self._step_index]
        prev_sample = sample + dt * model_output
        self._step_index += 1
        return prev_sample.to(model_output.dtype)


# ---- the pipeline----------------------------------------------------------------------------------------------------

def padded(rows: Sequence[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Prompts' rows (L_k, C) fp32 (bf16 values) as ``encode_prompt`` returns them: zero-padded to the longest
    (B, S, C) bf16 and the mask (B, S)."""
    length = max(len(r) for r in rows)
    embeds = torch.zeros(len(rows), length, rows[0].shape[-1], dtype=torch.bfloat16)
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for index, row in enumerate(rows):
        embeds[index, :len(row)] = torch.from_numpy(np.ascontiguousarray(row, np.float32)).to(torch.bfloat16)
        mask[index, :len(row)] = True
    return embeds, mask


@torch.no_grad()
def pipeline(transformer: nn.Module, scheduler: Scheduler, *, prompt_rows: Sequence[np.ndarray],
             negative_rows: Sequence[np.ndarray] | None = None, height: int = 1024, width: int = 1024,
             num_inference_steps: int = 50, guidance_scale: float = 3.0, num_images_per_prompt: int = 1,
             generator: torch.Generator | None = None, latents: torch.Tensor | None = None,
             uncond_skip_layers: Sequence[int] | None = (22,), slg_layers: Sequence[int] | None = None,
             slg_scale: float = 0.0, slg_start: float = 0.0, slg_stop: float = 1.0) -> torch.Tensor:
    """``MOSSImagePipeline.__call__`` with ``prompt_embeds`` / ``negative_prompt_embeds`` (each prompt's rows) and
    ``output_type="latent"``: the final latents."""
    depth = len(transformer.layers)
    uncond_skip_layers = _validate_skip_layers(uncond_skip_layers, depth, "uncond_skip_layers")
    slg_layers = _validate_skip_layers(slg_layers, depth, "slg_layers")
    prompt_embeds, prompt_attention_mask = padded(prompt_rows)
    batch = prompt_embeds.shape[0]

    def prepare(embeds: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return embeds.repeat_interleave(num_images_per_prompt, 0), mask.repeat_interleave(num_images_per_prompt, 0)

    positive, positive_mask = prepare(prompt_embeds, prompt_attention_mask)
    do_cfg = guidance_scale != 1.0
    if do_cfg:
        negative, negative_mask = prepare(*padded(negative_rows))
    shape = (batch * num_images_per_prompt, transformer.config.latent_channels, height // 16, width // 16)
    if latents is None:
        latents = torch.randn(shape, generator=generator, dtype=torch.float32)  # (randn_tensor on a CPU generator)
    else:
        latents = latents.to(dtype=torch.float32)
    scheduler.set_timesteps(num_inference_steps)
    num_steps = len(scheduler.timesteps)
    for step_index, timestep in enumerate(scheduler.timesteps):
        skip_active = slg_start <= step_index / num_steps < slg_stop
        prediction = transformer(latents, timestep, positive, positive_mask).sample.float()
        conditional = prediction
        if do_cfg:
            skip_kwargs = {"skip_layers": uncond_skip_layers} if uncond_skip_layers and skip_active else {}
            uncond = transformer(latents, timestep, negative, negative_mask, **skip_kwargs).sample.float()
            prediction = uncond + guidance_scale * (prediction - uncond)
        if slg_layers and slg_scale > 0 and skip_active:
            skipped = transformer(latents, timestep, positive, positive_mask, skip_layers=slg_layers).sample.float()
            if not do_cfg:
                prediction = skipped
            prediction = prediction + slg_scale * (conditional - skipped)
        latents = scheduler.step(prediction, timestep, latents)
    return latents


class Vae:
    """The pipeline's VAE part (``vae/``): ``self(latents)``, the final latents (B, 128, h, w) -> images (B, 3, 16 h,
    16 w) clamped to [-1, 1] (fp32)."""

    def __init__(self, directory: str) -> None:
        self.decoder = VaeDecoder(directory)
        bn = load_safetensors(os.path.join(directory, "diffusion_pytorch_model.safetensors"), ("bn.",))
        self.mean, self.var = bn["bn.running_mean"], bn["bn.running_var"]
        self.eps = self.decoder.cfg.get("batch_norm_eps", 1e-4)

    @torch.no_grad()
    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        z = latents.to(dtype=torch.float32)
        z = z * (self.var + self.eps).sqrt().to(z).view(1, -1, 1, 1) + self.mean.to(z).view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        return self.decoder(z).clamp(-1, 1)


def postprocess(images: torch.Tensor) -> np.ndarray:
    """VaeImageProcessor.postprocess(images, "pil")'s pixels: (B, H, W, 3) uint8."""
    images = (images * 0.5 + 0.5).clamp(0, 1)
    images = images.cpu().permute(0, 2, 3, 1).float().numpy()
    return (images * 255).round().astype("uint8")


# ---- the host pipeline's backend-------------------------------------------------------------------------------------

class Memo:
    """A DiT whose forwards are cached by their inputs' bytes (a second run of the same forwards costs nothing)."""

    def __init__(self, transformer: nn.Module) -> None:
        self.transformer, self.cache, self.calls = transformer, {}, 0
        self.layers, self.config = transformer.layers, transformer.config

    def __call__(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                 encoder_attention_mask: torch.Tensor | None = None,
                 skip_layers: Sequence[int] | None = None) -> SimpleNamespace:
        h = hashlib.sha256()
        for t in (hidden_states, encoder_hidden_states.view(torch.int16), encoder_attention_mask):
            h.update(b"-" if t is None else t.contiguous().numpy().tobytes())
        h.update(repr((float(timestep), sorted(skip_layers or ()))).encode())
        key = h.hexdigest()
        if key not in self.cache:
            self.calls += 1
            with torch.no_grad():
                self.cache[key] = self.transformer(hidden_states, timestep, encoder_hidden_states,
                                                   encoder_attention_mask, skip_layers=skip_layers).sample
        return SimpleNamespace(sample=self.cache[key])


def backend(transformer: nn.Module | Memo, vae: Vae | None = None, texts: Mapping[str, np.ndarray] | None = None
            ) -> Backend:
    """The host pipeline's ``Backend`` on the reference DiT (and VAE; without: a stand-in decoder, each latent pixel's
    first 3 channels x 0.7 over 16 x 16 pixels), its text encoder the rows of ``texts`` (prompt -> rows)."""

    def dit(latents: np.ndarray, timestep: np.float32, branches: Sequence[Branch]) -> list[np.ndarray]:
        x, t = torch.from_numpy(latents), torch.tensor(timestep, dtype=torch.float32)
        out = []
        for b in branches:
            emb, mask = padded(b.contexts)
            with torch.no_grad():
                v = transformer(x, t, emb, mask, skip_layers=tuple(sorted(b.skip)) or None).sample.float()
            out.append(v.numpy())
        return out

    def text(prompts: Sequence[str], max_length: int) -> list[np.ndarray]:
        return [(texts or {})[p] for p in prompts]

    def decoder(z: np.ndarray) -> np.ndarray:
        if vae is None:
            return np.repeat(np.repeat(z[:, :3], 16, 2), 16, 3) * np.float32(0.7)
        return vae(torch.from_numpy(z)).numpy()

    return Backend(text_encoder=text, transformer=dit, decoder=decoder)


def bf16_rows(rng: np.random.Generator, lengths: Sequence[int], width: int) -> list[np.ndarray]:
    """Random prompt rows (L, width) of bf16 values (fp32), one per length."""
    return [torch.from_numpy(rng.standard_normal((n, width), np.float32)).bfloat16().float().numpy() for n in lengths]
