"""diffusers' building blocks in fp32 torch over a model's safetensors (``Weights``: name -> tensor), as its modules
compute them (convs with their padding, GroupNorm(32), LayerNorm, linears, multi-head attention through SDPA, the
VAE's and UNet's resnet), and the VAE decoder of ``AutoencoderKL`` / ``AutoencoderKLFlux2`` (``VaeDecoder``): the
references of Stable Diffusion 1.5's and MOSS-Image's networks (``tests/sd15/ref.py``, ``tests/moss_image/ref.py``)."""

import json
import os

import torch
import torch.nn.functional as F

from models.sd15.weights import load_safetensors as load_arrays

Weights = dict[str, torch.Tensor]


def load_safetensors(path: str, *args: object, **kwargs: object) -> Weights:
    """``models.sd15.weights.load_safetensors``' arrays as tensors."""
    return {k: torch.from_numpy(v) for k, v in load_arrays(path, *args, **kwargs).items()}


def read_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def conv(w: Weights, p: str, x: torch.Tensor, *, stride: int = 1) -> torch.Tensor:
    """The convolution ``p`` (weight, bias): k x k, padding k // 2."""
    k = w[p + "weight"]
    return F.conv2d(x, k, w[p + "bias"], stride=stride, padding=k.shape[-1] // 2)


def linear(w: Weights, p: str, x: torch.Tensor) -> torch.Tensor:
    """The linear layer ``p`` (weight as 2-D or 1x1 conv, optional bias)."""
    return F.linear(x, w[p + "weight"].flatten(1), w.get(p + "bias"))


def group_norm(w: Weights, p: str, x: torch.Tensor, eps: float, *, silu: bool = False) -> torch.Tensor:
    y = F.group_norm(x, 32, w[p + "weight"], w[p + "bias"], eps)
    return F.silu(y) if silu else y


def layer_norm(w: Weights, p: str, x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), w[p + "weight"], w[p + "bias"], eps)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, *, causal: bool = False) -> torch.Tensor:
    """Multi-head attention of q (B, N, C) on k, v (B, M, C), scaled by head_dim^-1/2."""
    b, n, c = q.shape
    q, k, v = (t.view(b, -1, heads, c // heads).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal).transpose(1, 2).reshape(b, n, c)


def resnet(w: Weights, p: str, x: torch.Tensor, *, eps: float, time_bias: torch.Tensor | None = None) -> torch.Tensor:
    h = conv(w, p + "conv1.", group_norm(w, p + "norm1.", x, eps, silu=True))
    if time_bias is not None:
        h = h + time_bias[:, None, None]
    h = conv(w, p + "conv2.", group_norm(w, p + "norm2.", h, eps, silu=True))
    if p + "conv_shortcut.weight" in w:
        x = conv(w, p + "conv_shortcut.", x)
    return x + h


def to_tokens(x: torch.Tensor) -> torch.Tensor:
    b, c, hh, ww = x.shape
    return x.permute(0, 2, 3, 1).reshape(b, hh * ww, c)


def to_pixels(h: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    b, c, hh, ww = like.shape
    return h.reshape(b, hh, ww, c).permute(0, 3, 1, 2)


class VaeDecoder:
    """The VAE's decoder (diffusers' ``Decoder`` behind ``post_quant_conv``): ``self(latents)``, latents (B, C, h, w)
    -> images (B, 3, 8 h, 8 w) in about [-1, 1] (not clamped); ``scale``: the latents are divided by it first (Stable
    Diffusion's ``scaling_factor``)."""

    EPS = 1e-6

    def __init__(self, directory: str, *, scale: float = 1.0):
        self.cfg = read_config(os.path.join(directory, "config.json"))
        self.scale = scale
        self.w = load_safetensors(os.path.join(directory, "diffusion_pytorch_model.safetensors"),
                                  ("decoder.", "post_quant_conv."))

    def attention(self, p: str, x: torch.Tensor) -> torch.Tensor:
        """The single-head attention over the pixels, in AttnProcessor2_0's views (its output's strides, which torch
        does not take for channels-last, keep the later convs and norms on diffusers' kernels: their roundings)."""
        w = self.w
        q, k, v, out = ("query.", "key.", "value.", "proj_attn.") if p + "query.weight" in w else \
            ("to_q.", "to_k.", "to_v.", "to_out.0.")  # (the names of older / newer diffusers files)
        b, c, hh, ww = x.shape
        h = x.view(b, c, hh * ww).transpose(1, 2)
        h = group_norm(w, p + "group_norm.", h.transpose(1, 2), self.EPS).transpose(1, 2)
        o = attention(linear(w, p + q, h), linear(w, p + k, h), linear(w, p + v, h), 1)
        o = linear(w, p + out, o).transpose(-1, -2).reshape(b, c, hh, ww)
        return (o + x) / 1.0

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        w, eps = self.w, self.EPS
        h = conv(w, "decoder.conv_in.", conv(w, "post_quant_conv.", latents / self.scale))
        h = resnet(w, "decoder.mid_block.resnets.0.", h, eps=eps)
        h = self.attention("decoder.mid_block.attentions.0.", h)
        h = resnet(w, "decoder.mid_block.resnets.1.", h, eps=eps)
        blocks = len(self.cfg["up_block_types"])
        for i in range(blocks):
            for j in range(self.cfg["layers_per_block"] + 1):
                h = resnet(w, f"decoder.up_blocks.{i}.resnets.{j}.", h, eps=eps)
            if i < blocks - 1:
                h = conv(w, f"decoder.up_blocks.{i}.upsamplers.0.conv.",
                         F.interpolate(h, scale_factor=2.0, mode="nearest"))
        return conv(w, "decoder.conv_out.", group_norm(w, "decoder.conv_norm_out.", h, eps, silu=True))
