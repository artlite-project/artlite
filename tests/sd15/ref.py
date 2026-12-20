"""Stable Diffusion 1.5's networks in fp32 torch, from a diffusers directory's safetensors: the CLIP text encoder
(transformers' ``CLIPTextModel``), the UNet (diffusers' ``UNet2DConditionModel``) and the VAE decoder (the decoding
half of ``AutoencoderKL``), with SD 1.x's configuration: the reference of the NPU's parts and of the host's text
encoder (``backend``: the pipeline on them, ~30 s for 20 steps).

- Text encoder: 12 pre-norm transformer layers (768 wide, 12 heads, causal, quick-GELU MLP of 3072) over token and
  position embeddings, then the final layer norm.
- UNet on 64 x 64 latents: conv_in (4 -> 320); down blocks of 320 / 640 / 1280 / 1280 channels, each 2 resnets
  (the first three with a spatial transformer after each resnet) and a stride-2 conv (not the last); the middle
  block (resnet, transformer, resnet); up blocks mirroring them with 3 resnets each, the input concatenated with the
  matching down activation, and a 2x nearest upsampling + conv (not the last); GroupNorm(32) + SiLU, conv_out
  (320 -> 4). A resnet: GroupNorm + SiLU, 3x3 conv, + its time bias (``host``), GroupNorm + SiLU, 3x3 conv, plus
  the input (through a 1x1 conv where the channels change). A spatial transformer: GroupNorm, 1x1 conv, then on
  the pixels as tokens: self-attention, cross-attention on the text (K, V from the 77 x 768 context), GEGLU
  feed-forward (each pre-LayerNorm with a residual, 8 heads), 1x1 conv, plus the input.
- VAE decoder: latents / 0.18215, post_quant_conv (1x1), conv_in (4 -> 512), the middle block (resnet,
  single-head self-attention on the 64 x 64 pixels, resnet), up blocks of 512 / 512 / 256 / 128 channels with 3
  resnets each and a 2x upsampling + conv (not the last), GroupNorm + SiLU, conv_out (128 -> 3): 512 x 512 pixels.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from models.sd15 import host
from models.sd15.pipeline import Backend

from .. import diffusers_ref
from ..diffusers_ref import (
    Weights,
    attention,
    conv,
    group_norm,
    layer_norm,
    linear,
    load_safetensors,
    read_config,
    resnet,
    to_pixels,
    to_tokens,
)


def resnet_time_biases(w: Weights, t: float) -> Weights:
    """``host.resnet_time_biases`` of the weights' tensors."""
    with ThreadPoolExecutor(1) as pool:
        biases = host.resnet_time_biases({k: v.numpy() for k, v in w.items() if "time_emb" in k}, t, pool=pool)
    return {k: torch.from_numpy(v) for k, v in biases.items()}


class ClipText:
    """The CLIP text encoder: ``self(ids)``, ids (B, 77) int64 -> last hidden states (B, 77, 768)."""

    def __init__(self, directory: str):
        self.cfg = read_config(os.path.join(directory, "config.json"))
        self.w = load_safetensors(os.path.join(directory, "model.safetensors"))

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        w, heads, pre = self.w, self.cfg["num_attention_heads"], "text_model."
        h = w[pre + "embeddings.token_embedding.weight"][ids] + w[pre + "embeddings.position_embedding.weight"][None]
        for i in range(self.cfg["num_hidden_layers"]):
            p = f"{pre}encoder.layers.{i}."
            x = layer_norm(w, p + "layer_norm1.", h)
            a = p + "self_attn."
            o = attention(linear(w, a + "q_proj.", x), linear(w, a + "k_proj.", x), linear(w, a + "v_proj.", x), heads,
                          causal=True)
            h = h + linear(w, a + "out_proj.", o)
            x = linear(w, p + "mlp.fc1.", layer_norm(w, p + "layer_norm2.", h))
            h = h + linear(w, p + "mlp.fc2.", x * torch.sigmoid(1.702 * x))
        return layer_norm(w, pre + "final_layer_norm.", h)


class UNet:
    """The UNet: ``self(x, t, context)``, latents x (B, 4, 64, 64) (scaled to unit variance), a fractional timestep,
    the text context (B, 77, 768) -> the predicted noise (B, 4, 64, 64)."""

    def __init__(self, directory: str):
        self.cfg = read_config(os.path.join(directory, "config.json"))
        self.w = load_safetensors(os.path.join(directory, "diffusion_pytorch_model.safetensors"))

    def transformer(self, p: str, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        w, heads, q = self.w, self.cfg["attention_head_dim"], p + "transformer_blocks.0."  # (SD 1.x: the heads)
        h = to_tokens(conv(w, p + "proj_in.", group_norm(w, p + "norm.", x, 1e-6)))
        n = layer_norm(w, q + "norm1.", h)
        a = q + "attn1."
        o = attention(linear(w, a + "to_q.", n), linear(w, a + "to_k.", n), linear(w, a + "to_v.", n), heads)
        h = h + linear(w, a + "to_out.0.", o)
        n = layer_norm(w, q + "norm2.", h)
        a = q + "attn2."
        o = attention(linear(w, a + "to_q.", n), linear(w, a + "to_k.", context), linear(w, a + "to_v.", context),
                      heads)
        h = h + linear(w, a + "to_out.0.", o)
        hidden, gate = linear(w, q + "ff.net.0.proj.", layer_norm(w, q + "norm3.", h)).chunk(2, dim=-1)
        h = h + linear(w, q + "ff.net.2.", hidden * F.gelu(gate))
        return conv(w, p + "proj_out.", to_pixels(h, x)) + x

    def __call__(self, x: torch.Tensor, t: float, context: torch.Tensor) -> torch.Tensor:
        w, cfg, eps = self.w, self.cfg, self.cfg["norm_eps"]
        biases = resnet_time_biases(w, t)

        def res(p: str, h: torch.Tensor) -> torch.Tensor:
            return resnet(w, p, h, eps=eps, time_bias=biases[p])

        h = conv(w, "conv_in.", x)
        skips = [h]
        last = len(cfg["down_block_types"]) - 1
        for i, kind in enumerate(cfg["down_block_types"]):
            for j in range(cfg["layers_per_block"]):
                h = res(f"down_blocks.{i}.resnets.{j}.", h)
                if kind.startswith("CrossAttn"):
                    h = self.transformer(f"down_blocks.{i}.attentions.{j}.", h, context)
                skips.append(h)
            if i < last:
                h = conv(w, f"down_blocks.{i}.downsamplers.0.conv.", h, stride=2)
                skips.append(h)
        h = res("mid_block.resnets.0.", h)
        h = self.transformer("mid_block.attentions.0.", h, context)
        h = res("mid_block.resnets.1.", h)
        for i, kind in enumerate(cfg["up_block_types"]):
            for j in range(cfg["layers_per_block"] + 1):
                h = res(f"up_blocks.{i}.resnets.{j}.", torch.cat([h, skips.pop()], dim=1))
                if kind.startswith("CrossAttn"):
                    h = self.transformer(f"up_blocks.{i}.attentions.{j}.", h, context)
            if i < last:
                h = conv(w, f"up_blocks.{i}.upsamplers.0.conv.", F.interpolate(h, scale_factor=2.0, mode="nearest"))
        return conv(w, "conv_out.", group_norm(w, "conv_norm_out.", h, eps, silu=True))


class VaeDecoder(diffusers_ref.VaeDecoder):
    """The VAE decoder: ``self(latents)``, the sampler's latents (B, 4, 64, 64) -> images (B, 3, 512, 512) in about
    [-1, 1] (not clamped)."""

    def __init__(self, directory: str):
        cfg = diffusers_ref.read_config(os.path.join(directory, "config.json"))
        super().__init__(directory, scale=cfg.get("scaling_factor", 0.18215))


def backend(path: str) -> Backend:
    """The three networks of a diffusers directory in fp32 torch, as the pipeline's backend (numpy in and out)."""
    text, unet, vae = (ClipText(os.path.join(path, "text_encoder")), UNet(os.path.join(path, "unet")),
                       VaeDecoder(os.path.join(path, "vae")))
    return Backend(text_encoder=lambda ids: text(torch.from_numpy(ids)).numpy(),
                   unet=lambda x, t, ctx: unet(torch.from_numpy(x), t, torch.from_numpy(ctx)).numpy(),
                   vae=lambda lat: vae(torch.from_numpy(lat)).numpy())
