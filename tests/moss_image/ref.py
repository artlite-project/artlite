# Moved from tests/vision/moss_ref.py; vendored from OpenMOSS-Team's pipeline_moss_image.py, the inference code shipped with the MOSS-Image-SFT
# checkpoint (Apache-2.0). Modified for Artlite: the pipeline's plumbing and training code are gone, an
# independent checkpoint reader and BFP16 packer are added, and only the model classes' arithmetic is kept.
"""MOSS-Image's DiT as a self-contained torch reference (tests only): the official ``pipeline_moss_image.py``'s model
classes with diffusers / transformers / VAE / scheduler removed, so only torch and the checkpoint remain.

The vendored arithmetic is the pipeline's, verbatim in the parts that matter: the fp32 RoPE bands and phases (made
again on every load, as the official ``_RoPE._load_from_state_dict`` does), the float64 sinusoid fed to the fp32
time MLP, the per-head RMSNorm (eps 1e-6), the rotate-half attention over SDPA, the SiTU epilogue, and the
per-8-row-block ``[up | gate]`` interleaving of the block image (`moss_image`'s convention).

The checkpoint reader and the byte packer are deliberately *independent* of the production loader
(`models.moss_image.moss_image.from_file`): the reader parses safetensors shards itself (a BF16 tensor's uint16 bits
viewed as torch.bfloat16), and `image_bytes` walks the documented image layout with its own BFP16 encoder instead of
`artlite.operators.bfp16`. A test comparing the two outputs byte for byte therefore checks the mapping, the row
orders, the tile walk and the rounding, not one implementation against itself.
"""
from __future__ import annotations

import json
import os
import struct
from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.moss_image import moss_plan as P

_KINDS = {"F32": (np.float32, torch.float32), "F16": (np.float16, torch.float16), "BF16": (np.uint16, torch.bfloat16)}


# ---- the official model classes (pipeline_moss_image.py, diffusers' mixins dropped) -----------------------------------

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

    def _apply(self, fn: object, recurse: bool = True) -> _RoPE:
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
                skip_layers: tuple[int, ...] | None = None) -> SimpleNamespace:
        skip = frozenset(() if skip_layers is None else skip_layers)
        batch, _, height, width = hidden_states.shape
        mask = encoder_attention_mask
        if mask is None:
            mask = torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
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


# ---- the checkpoint: its own safetensors reader (independent of the production loader) --------------------------------

def read_safetensors(path: str, names: tuple[str, ...] | None = None) -> dict[str, torch.Tensor]:
    """A safetensors file's tensors as torch (BF16 as its uint16 bits viewed as bfloat16: exact): names filters."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    out: dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        for name, e in header.items():
            if name == "__metadata__" or (names is not None and name not in names):
                continue
            np_dtype, torch_dtype = _KINDS[e["dtype"]]
            begin, end = e["data_offsets"]
            f.seek(8 + n + begin)
            raw = np.frombuffer(f.read(end - begin), dtype=np_dtype).copy()
            t = torch.from_numpy(raw)
            if torch_dtype is torch.bfloat16:
                t = t.view(torch.bfloat16)
            out[name] = t.reshape(tuple(e["shape"]))
    return out


def read_checkpoint(path: str, names: tuple[str, ...] | None = None) -> dict[str, torch.Tensor]:
    """A DiT checkpoint (the exported transformer directory with its index, or one .safetensors file): the named
    tensors (all if None). Only the shards that hold them are opened."""
    root = os.path.expanduser(path)
    if os.path.isdir(root):
        with open(os.path.join(root, "diffusion_pytorch_model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        names = tuple(weight_map) if names is None else names
        groups: dict[str, list[str]] = {}
        for name in names:
            groups.setdefault(weight_map[name], []).append(name)
        out: dict[str, torch.Tensor] = {}
        for shard, group in groups.items():
            out.update(read_safetensors(os.path.join(root, shard), tuple(group)))
        return out
    return read_safetensors(root, names)


def load_transformer(path: str) -> MOSSImageTransformer:
    """The full 42-block DiT with the checkpoint's bf16 tensors assigned in place (one copy: with the tensors' meta
    construction + ``assign=True``, the state dict's storage is the model's)."""
    state = read_checkpoint(path)
    with torch.device("meta"):
        model = MOSSImageTransformer()
    model.load_state_dict(state, strict=True, assign=True)
    model.rope.bands = model.rope._default_bands(torch.device("cpu"))  # (the official load hook's reset)
    del state
    return model.eval()


# ---- the block image: the documented mapping + an independent BFP16 packer -------------------------------------------

def block_matrices(state: Mapping[str, torch.Tensor], layer: int, *, dim: int = 3072,
                   ffn: int = 8192) -> dict[str, torch.Tensor]:
    """A layer's five projections at the image's (N, K) rows (the mapping `moss_image.CHECKPOINT_TABLE` records):
    ``patch_embed`` the video embedder, ``qkv`` = q | k | v, ``o``, ``gate_up`` the official fused Linear's first half
    (hidden, the SiTU's value branch) and second half (gate, its sigmoid branch), interleaved in 8-row blocks with
    the gate half even (the GEMM's situ epilogue reads the first block as g), and ``down``."""
    p = f"layers.{layer}.proj."
    qkv = torch.cat([state[p + n + ".weight"] for n in ("q", "k", "v")], 0)
    fused = state[p + "ffn_up_gate.weight"]
    hidden, gate = fused[:ffn], fused[ffn:]
    gate_up = torch.empty_like(fused)
    blocks = ffn // P.ROWT
    gate_up.view(blocks, 2, P.ROWT, dim)[:, 0] = gate.view(blocks, P.ROWT, dim)
    gate_up.view(blocks, 2, P.ROWT, dim)[:, 1] = hidden.view(blocks, P.ROWT, dim)
    return {"patch_embed": state["video_embedder.weight"], "qkv": qkv, "o": state[p + "o.weight"],
            "gate_up": gate_up, "down": state[p + "ffn_down.weight"]}


def _tile_bytes(tile: np.ndarray) -> bytes:
    """(8 rows, KC columns) float32 -> a tile's panel bytes: [KC / 8 panels][8 rows][E, m0 .. m7] (bfp16ebs8, round to
    nearest even; an 8-value block's shared exponent is ``floor(log2(amax))``, its mantissa ``round(x / 2^(e - 6))``,
    a rounded-up 128 raising the exponent)."""
    rows, cols = tile.shape
    v = np.ascontiguousarray(tile, np.float32).reshape(rows, cols // 8, 8)
    amax = np.abs(v).max(-1)
    e = np.frexp(np.maximum(amax, np.float32(2.0 ** -120)))[1].astype(np.int32) - 1
    s = np.exp2((6 - e).astype(np.float32))
    m = np.round(v * s[..., None])
    over = m.max(-1) > 127
    m = np.where(over[..., None], np.round(v * (s[..., None] * np.float32(0.5))), m)
    e = np.where(amax == 0, -127, e + over.astype(np.int32))
    b = np.empty((rows, cols // 8, 9), np.uint8)
    b[..., 0] = np.clip(e + 127, 0, 255).astype(np.uint8)
    b[..., 1:] = m.astype(np.int8).view(np.uint8)
    return b.transpose(1, 0, 2).tobytes()  # (panels, rows, 9): the panel walk's order


def image_bytes(mats: Mapping[str, np.ndarray], projections: tuple[P.Projection, ...] = P.PROJECTIONS,
                *, align: int = 4096) -> bytes:
    """The image's bytes from the (N, K) matrices: the documented walk (per projection, per column, per 8-row tile,
    per K chunk), the padding zero, each region aligned."""
    out = bytearray()
    for p in projections:
        w = np.asarray(mats[p.name], np.float32)
        if w.shape != (p.N, p.K):
            raise ValueError(f"{p.name}: {w.shape}, the image's {(p.N, p.K)}")
        padded = np.zeros((p.n_padded, p.k_padded), np.float32)
        padded[:p.N, :p.K] = w
        for c in range(P.COLS):
            for rt in range(p.row_tiles):
                for kc in range(p.k_chunks):
                    tile = padded[c * p.n_per_col + P.ROWT * rt:c * p.n_per_col + P.ROWT * (rt + 1),
                                  kc * P.KC:(kc + 1) * P.KC]
                    out += _tile_bytes(tile)
        out += b"\x00" * (-len(out) % align)
    return bytes(out)
