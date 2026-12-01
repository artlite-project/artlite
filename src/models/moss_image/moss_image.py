"""The DiT's weight image: the block's projections packed as the prefill GEMMs' BFP16 tiles.

A projection's region holds, per column (8) and row tile (8 rows of the model's N per column), its K chunk tiles
(1024 columns a tile, the image's ``kc``), in ``gemm_q``'s convention (a row tile's chunks consecutive: ``kc_group``
all of them here). A tile is 8 rows x 1024 columns of BFP16 blocks (9 B per 8 values: 9 216 B). A projection whose K is
short of a chunk (the patch embed's 128) pads to one chunk with zero columns; a projection whose N is short of whole
passes pads with zero rows — both never read by the GEMMs that matter, but they keep the tile walk simple.

This is the layout, not the weights: a synthetic bf16 tensor of the right shape packs the same bytes the model's would
(the packer takes the model's (N, K) matrix, pads it, and rounds to the image's BFP16 blocks), so the offsets, the tile
walk and the byte totals can be asserted without the checkpoint's tensors. `from_file` is the other end: the MOSS-Image
checkpoint's bf16 shards -> the same (N, K) matrices -> the same bytes.

The checkpoint's 463 tensors and where the block's image takes them (the rest of the model's tensors are the head's,
the text projection's and the per-step modulation's: `CHECKPOINT_TABLE` below):

- ``video_embedder.weight`` (3072, 128) -> ``patch_embed`` (K = the latents' 128);
- ``layers.L.proj.q/k/v.weight`` (3072, 3072) -> ``L.qkv``: the rows q | k | v, in that order (the chain's three
  ``D_MODEL`` slices of its Q3);
- ``layers.L.proj.o.weight`` (3072, 3072) -> ``L.o``;
- ``layers.L.proj.ffn_up_gate.weight`` (16384, 3072) -> ``L.gate_up``: the official Linear(chunk(2)) row order, the
  first 8 192 rows the SiTU's ``hidden`` (the value branch) and the last 8 192 its ``gate`` (the sigmoid branch),
  interleaved in 8-row blocks ``[8 gate | 8 hidden]``: the GEMM's situ epilogue reads the pair's **first** block as
  ``g`` (``gemm_q.cc.jinja``'s ``[gate 64 | up 64]`` acc and ``kmath.situ(g, u)``), so the official gate half is the
  even block and its hidden half the odd one (`moss_chain.deinterleave` + its host ``situ(gate, up)`` composition
  recover the official ``_situ(hidden, gate)`` from that order);
- ``layers.L.proj.ffn_down.weight`` (3072, 8192) -> ``L.down`` (the image's N 3072, K 8 192).
"""

import os
from collections.abc import Iterable

import numpy as np

from artlite.operators import bfp16
from artlite.vision.weights.algebra import Wt
from artlite.vision.weights.files import safetensors as read_safetensors

from . import moss_plan as P

GGUF_ARCH = "moss_image"  # (the checkpoint's virtual GGUF architecture: ``hf_model.open_weights``)
GGUF_RENAME = ("layers.", "blk.")  # (the checkpoint's block tensors' GGUF names: ``layers.L.x`` -> ``blk.L.x``)


def gguf_name(name: str) -> str:
    """A checkpoint tensor's GGUF name in the DiT's virtual GGUF file (``GGUF_RENAME``: the block tensors' prefix;
    every other tensor keeps its name)."""
    return name.replace(*GGUF_RENAME, 1)


# (every checkpoint tensor -> where it goes: the block image takes the six weight tensors per layer and the patch
# embed; the rest are the head's, the text projection's, the modulation's, and the per-head / per-norm gammas, whose
# consumers are the runtime side buffer (`moss_chain.side_buffer`), the attention's gamma and the head's segments)
CHECKPOINT_TABLE = {
    "video_embedder.weight": ("patch_embed", "rows (3072, 128): N = D_MODEL, K = latent 128"),
    "video_embedder.bias": ("patch_embed (bias)", "not read: the block's GEMMs have no bias (the patch embed's dropped)"),
    "layers.*.proj.q.weight": ("qkv", "rows [0 : D_MODEL) = q"),
    "layers.*.proj.k.weight": ("qkv", "rows [D_MODEL : 2 D_MODEL) = k"),
    "layers.*.proj.v.weight": ("qkv", "rows [2 D_MODEL : 3 D_MODEL) = v"),
    "layers.*.proj.o.weight": ("o", "whole (N, K)"),
    "layers.*.proj.ffn_up_gate.weight": ("gate_up", "rows [0 : F): hidden (value); [F : 2 F): gate; even 8-row block = gate"),
    "layers.*.proj.ffn_down.weight": ("down", "whole (N = D_MODEL, K = F)"),
    "layers.*.norm1.weight": ("block norm 1", "folded into gamma/shift by the AdaLN side buffer"),
    "layers.*.norm2.weight": ("block norm 2", "folded into gamma/shift by the AdaLN side buffer"),
    "layers.*.q_norm.weight / k_norm.weight": ("attention", "the per-head RMSNorm's gamma (128)"),
    "text_embedder.proj.weight/bias": ("text projection", "4096 -> 3072, not in the block's image"),
    "text_embedder.blocks.0/1.*": ("text projection", "2 RMSNorm+attention+SiTU blocks (dim 3072, ffn 8192)"),
    "time_embedding.0/2.weight/bias": ("time embedding", "256 -> 3072 -> 3072 (SiLU between), the step's mod"),
    "shared_block_modulation.weight/bias": ("step modulation", "3072 -> 6 * 3072, the six AdaLN slots"),
    "video_head_modulation.weight/bias": ("head modulation", "3072 -> 2 * 3072: the final norm's scale/shift"),
    "final_norm_video.weight": ("head", "the final RMSNorm's gamma (3072)"),
    "final_linear_video.weight": ("head", "3072 -> 128 (the latents' channels)"),
    "rope.bands": ("RoPE", "16 fp32 bands, derived (1 / base^(i / 16)); the key is for checkpoint compatibility"),
}

TILE_BYTES = 8 * P.KC * 9 // 16 * 2  # (a BFP16 tile: 8 rows of a K chunk, packed: 4 608 bf16 = 9 216 B)
ALIGN = 4096  # (a region's start: a page's granularity, the MEMTILE / DMA's comfort)


def _align(v: int) -> int:
    return -(-v // ALIGN) * ALIGN


class MossImage:
    """The block's five projections as one image: the regions' offsets and sizes, and the packer of their tiles."""

    def __init__(self, projections: tuple[P.Projection, ...] = P.PROJECTIONS) -> None:
        self.projections = tuple(projections)
        self.regions = {}
        off = 0
        for p in self.projections:
            size = p.weight_bytes * 9 // 16  # (the image packs a tile's values at 9/16: 4 608 bf16 elements = 9 216 B)
            self.regions[p.name] = (off, size)
            off = _align(off + size)
        self.size = off

    @property
    def nbytes(self) -> int:
        """The image's bytes (``size``: the packer's buffer and ``overlay.WeightBuffer``'s size)."""
        return self.size

    def at(self, name: str) -> tuple[int, int]:
        return self.regions[name]

    def pack(self, weights: dict[str, np.ndarray]) -> bytes:
        """The image's bytes: per projection, a column of its rows as 16-row tiles over its K chunks (the model's
        (N, K) matrix padded on both sides, the padding zero), in the columns' walk."""
        out = bytearray()
        for p in self.projections:
            w = np.asarray(weights[p.name], np.float32)
            assert w.shape == (p.N, p.K), (p.name, w.shape)
            img = np.zeros((p.n_padded, p.k_padded), np.float32)
            img[:p.N, :p.K] = w
            for c in range(P.COLS):
                for rt in range(p.row_tiles):
                    for kc in range(p.k_chunks):
                        # (the tile's values as bfp16 panels: 4 608 elements = 9 216 B, the image's object)
                        tile = img[c * p.n_per_col + 8 * rt:c * p.n_per_col + 8 * rt + 8,
                                   kc * P.KC:(kc + 1) * P.KC]
                        out += np.asarray(bfp16.to_panels(tile)).tobytes()
            out += b"\x00" * (_align(len(out)) - len(out))
        return bytes(out)

    def verify(self) -> None:
        """The image's regions and the GEMMs' limits (`moss_plan`)."""
        for p in self.projections:
            assert p.fits_one_gemm, p.name
            off, size = self.regions[p.name]
            assert off % ALIGN == 0 and size == p.weight_bytes * 9 // 16, p.name


def model_regions() -> dict[str, tuple[int, int]]:
    """The whole model's regions: a block's four weight-bearing projections per layer (qkv, o, gate_up, down — the
    patch embed is shared, one region) then the shared patch embed at the end. The layer-0 region is the block's
    layout; every layer repeats it region by region (a run of one layer's four regions is a layer's weight stream)."""
    block = MossImage()
    out: dict[str, tuple[int, int]] = {}
    off = 0
    for layer in range(P.LAYERS):
        for name in ("qkv", "o", "gate_up", "down"):
            size = dict(block.regions)[name][1]
            out[f"L{layer}.{name}"] = (off, size)
            off = _align(off + size)
    out["patch_embed"] = (off, dict(block.regions)["patch_embed"][1])
    return out


def model_bytes() -> int:
    """The whole image's bytes (the last region's end, unpadded)."""
    regions = model_regions()
    off, size = regions["patch_embed"]
    return off + size


# ---- the checkpoint (the model's bf16 shards) ------------------------------------------------------------------------

_CHECKPOINTS: dict[str, object] = {}


def open_checkpoint(path: str) -> object:
    """The DiT's checkpoint directory as its virtual GGUF file (``hf_model.open_weights``: architecture
    ``moss_image``), opened once per process and directory: the images' packer reads the tensors, and the runtime-side
    reads (``checkpoint_tensors``) take theirs, from the same memory maps."""
    from artlite.hf_model import (
        open_weights,  # (the checkpoint's adapter: imported where a DiT is opened, not by `artlite`)
    )

    root = os.path.expanduser(path)
    if not os.path.isdir(root):
        raise FileNotFoundError(root)
    gguf = _CHECKPOINTS.get(root)
    if gguf is None:
        gguf = _CHECKPOINTS[root] = open_weights(root)
        if gguf.arch != GGUF_ARCH:
            raise ValueError(f"{root}: architecture {gguf.arch!r}, not {GGUF_ARCH!r} (an exported MOSS-Image transformer?)")
    return gguf


def checkpoint_tensors(path: str, names: Iterable[str]) -> dict[str, np.ndarray]:
    """The named tensors of a MOSS-Image DiT checkpoint as float32 arrays (a bf16 tensor's bit pattern to fp32: exact,
    no rounding). ``path``: the exported transformer directory (its ``diffusion_pytorch_model.safetensors.index.json``
    names the shards; the tensors come from ``open_checkpoint``'s memory maps), or one ``.safetensors`` file. Only the
    shards holding the named tensors are opened, and each tensor is read in place."""
    names = tuple(dict.fromkeys(names))
    root = os.path.expanduser(path)
    if os.path.isdir(root):
        gguf = open_checkpoint(root)
        missing = [n for n in names if gguf_name(n) not in gguf.tensor_info]
        if missing:
            raise KeyError(f"{root}: no tensor {missing[0]!r} in the checkpoint")
        return {name: np.asarray(gguf.hf_f32(name), np.float32) for name in names}
    if not os.path.isfile(root):
        raise FileNotFoundError(root)
    tensors = read_safetensors(root, names)  # (one file: every name lives in it)
    out: dict[str, np.ndarray] = {}
    for name in names:
        if name not in tensors:
            raise KeyError(f"{root}: no tensor {name!r} in the file")
        value = tensors[name]
        out[name] = np.asarray(value.numpy() if isinstance(value, Wt) else value, np.float32)
    return out


def block_weights(path: str, layer: int = 0) -> dict[str, np.ndarray]:
    """A layer's five projections from the checkpoint, at the image's (N, K) shapes and row orders (`CHECKPOINT_TABLE`):
    ``patch_embed`` the video embedder (K = the latents' 128), ``qkv`` = q | k | v, ``o``, ``gate_up`` the 8-row
    ``[up | gate]`` interleave of the official fused ``ffn_up_gate`` Linear (first half up, last half gate),
    ``down``. The four fused projections' official Linears are bias-free; ``video_embedder.bias`` is not part of the
    image (the GEMMs have no bias)."""
    if not 0 <= layer < P.LAYERS:
        raise ValueError(f"layer {layer} out of [0, {P.LAYERS})")
    prefix = f"layers.{layer}.proj."
    names = ("video_embedder.weight", prefix + "q.weight", prefix + "k.weight", prefix + "v.weight",
             prefix + "o.weight", prefix + "ffn_up_gate.weight", prefix + "ffn_down.weight")
    got = checkpoint_tensors(path, names)

    def one(name: str, shape: tuple[int, int]) -> np.ndarray:
        w = got[name]
        if w.shape != shape:
            raise ValueError(f"{name}: shape {w.shape}, the model's {shape}")
        return w

    d, f = P.D_MODEL, P.F_MODEL
    qkv = np.concatenate([one(prefix + n + ".weight", (d, d)) for n in ("q", "k", "v")], 0)
    fused = one(prefix + "ffn_up_gate.weight", (2 * f, d))
    hidden, gate = fused[:f], fused[f:]  # (the official chunk(2): hidden first, the sigmoid's gate last)
    gate_up = np.empty((2 * f, d), np.float32)  # ([8 gate | 8 hidden] a pair: the situ epilogue's g then u)
    for i in range(f // P.ROWT):
        gate_up[2 * P.ROWT * i:2 * P.ROWT * i + P.ROWT] = gate[P.ROWT * i:P.ROWT * (i + 1)]
        gate_up[(2 * i + 1) * P.ROWT:(2 * i + 2) * P.ROWT] = hidden[P.ROWT * i:P.ROWT * (i + 1)]
    return {
        "patch_embed": one("video_embedder.weight", (P.PATCH_EMBED.N, P.PATCH_EMBED.K)),
        "qkv": qkv,
        "o": one(prefix + "o.weight", (d, d)),
        "gate_up": gate_up,
        "down": one(prefix + "ffn_down.weight", (d, f)),
    }


def layer_norms(path: str, layer: int) -> dict[str, np.ndarray]:
    """A layer's four gammas (the two block norms' and the q / k per-head ones): `set_layer`'s runtime swap."""
    prefix = f"layers.{layer}."
    names = tuple(prefix + n for n in ("norm1.weight", "norm2.weight", "q_norm.weight", "k_norm.weight"))
    return checkpoint_tensors(path, names)


def from_file(path: str, layer: int = 0) -> tuple[MossImage, bytes]:
    """The block's image from a MOSS-Image DiT checkpoint: the image and its bytes at one layer (default 0).

    The same bytes ``pack`` produces for the layer's model matrices; the synthetic default path is untouched."""
    img = MossImage()
    img.verify()
    return img, img.pack(block_weights(path, layer))
