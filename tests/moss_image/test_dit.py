"""MOSS-Image's DiT: the image's layout and the standard loader's pack, the block's designs, the weights against the
vendored torch reference, the stream's host parts, and the device's blocks as their own dispatches.

The host tests need neither a device nor the checkpoint (the synthetic weights pin the image's bytes); the checkpoint
tests skip where it is absent (``tests/moss_image/files.py``). The slow ones (``--run-slow``) run the device's pieces
against the torch reference: a segment rel-L2 <= 2e-2 and cos >= 0.999, the block's output cos >= 0.999, the merged
CFG block and the m2 path bit-identical to the chain's, and the 42-block walk finite. The gates are the model's: the
synthetic image's sha256, the layer-0 segments, the 42 blocks, the CFG merge, the sharded preload's repoint, and the
1024 x 1024 attention's parts.
"""
from __future__ import annotations

import gc
import hashlib
import time
from collections.abc import Callable

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16
from ml_dtypes import bfloat16 as mlbf

import artlite
from artlite import hf_model
from artlite.gemm.gemm_q import GemmQOperator
from artlite.operators import bfp16
from artlite.operators.fused import Library
from artlite.operators.fused.operator import FusedOperator
from artlite.prefill.norm.prefill_norm import Design, PrefillNormOperator
from artlite.vision import adaln
from models.moss_image import dit_chain as C
from models.moss_image import moss_attn as MA
from models.moss_image import moss_attn_chunk as CA
from models.moss_image import moss_block as MB
from models.moss_image import moss_chain as MC
from models.moss_image import moss_driver as DR
from models.moss_image import moss_image as I
from models.moss_image import moss_image as MI
from models.moss_image import moss_pipeline as MP
from models.moss_image import moss_plan as P
from models.moss_image import moss_stream as ST
from models.moss_image import moss_weights as MW

from ..numerics import rel_native
from . import ref as R
from .files import checkpoint as _checkpoint

T = MC.TOKENS
LAYERS = P.LAYERS
SYNTHETIC_SHA = "fdf566ff43baba14ad2f2bd9a4e3f2d74a6d858dca06425d8b540df0197f316b"  # (ab5dd05's seed-11 blob)
WEIGHT_NAMES = ("video_embedder.weight", "layers.0.proj.q.weight", "layers.0.proj.k.weight",
                "layers.0.proj.v.weight", "layers.0.proj.o.weight", "layers.0.proj.ffn_up_gate.weight",
                "layers.0.proj.ffn_down.weight")
BLOCK_NAMES = tuple("layers.0.proj." + n for n in ("q.weight", "k.weight", "v.weight", "o.weight",
                                                   "ffn_up_gate.weight", "ffn_down.weight")) + tuple(
    "layers.0." + n for n in ("norm1.weight", "norm2.weight", "q_norm.weight", "k_norm.weight"))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _report(name: str, got: np.ndarray, ref: np.ndarray, *, gate: float = 2e-2, cos_gate: float = 0.999) -> float:
    rel = rel_native(torch.from_numpy(np.ascontiguousarray(got, np.float32)),
                     torch.from_numpy(np.ascontiguousarray(ref, np.float32)))
    c = _cos(got, ref)
    print(f"  {name:12s} rel-L2 {rel:.3e}  cos {c:.6f}")
    assert rel <= gate, (name, rel)
    assert c >= cos_gate, (name, c)
    return rel


# ---- the packed image's layout (``moss_image``) (test_moss_image.py) ----
def _weights(scale: float = 0.02) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    return {p.name: rng.normal(0, scale, (p.N, p.K)).astype(np.float32) for p in P.PROJECTIONS}


def test_region_layout_and_byte_totals() -> None:
    """The regions' offsets (aligned) and sizes (the projections' bf16 bytes, `moss_plan`'s table), the GEMMs' limits
    (passes <= 32, chain BDs <= 8) and the whole image's size."""
    img = I.MossImage()
    img.verify()
    for p in P.PROJECTIONS:
        off, size = img.at(p.name)
        assert size == p.weight_bytes * 9 // 16 == p.k_padded * p.n_padded * 9 // 8
        assert off % I.ALIGN == 0
        assert p.passes_per_col <= 32 and p.chain_bds <= 8
    # (the tile walk: 8 columns of 16-row tiles over the K chunks)
    want = sum(p.row_tiles * p.k_chunks * P.COLS for p in P.PROJECTIONS)
    data = img.pack(_weights())
    assert len(data) >= img.size and len(data) % I.ALIGN == 0
    assert want * I.TILE_BYTES <= len(data) < want * I.TILE_BYTES + P.COLS * I.ALIGN


def test_the_padding_is_zero_and_the_weights_round_trip() -> None:
    """The model's rows and columns survive the pack (bf16), and the padding (the patch embed's K 128 -> 1024 and the
    rows past the model's N) is zero."""
    img = I.MossImage()
    w = _weights()
    data = img.pack(w)
    pe_off, _ = img.at("patch_embed")
    # (the patch embed's first column, first tile: the first 8 rows of the model's 128 columns, then the K padding)
    tile = np.frombuffer(data[pe_off:pe_off + I.TILE_BYTES], np.uint8).view(mlbf)
    got = np.asarray(bfp16.from_panels(tile, 8, P.KC), np.float32)
    want = np.zeros((8, P.KC), np.float32)
    want[:, :P.PATCH_EMBED.K] = w["patch_embed"][:8]
    assert np.allclose(got, np.asarray(want).astype(mlbf).astype(np.float32), atol=2e-2)  # (bfp16's 7-bit mantissa)
    # (a qkv tile of the model's rows and columns: bf16-rounded)
    q_off, _ = img.at("qkv")
    tile = np.frombuffer(data[q_off:q_off + I.TILE_BYTES], np.uint8).view(mlbf)
    got = np.asarray(bfp16.from_panels(tile, 8, P.KC), np.float32)
    assert np.allclose(got, np.asarray(w["qkv"][:8, :P.KC]).astype(mlbf).astype(np.float32), atol=2e-2)


def test_the_whole_model_s_regions() -> None:
    """The whole model's image: 42 layers of four weight-bearing projections (the block's qkv / o / gate_up / down) and
    one shared patch embed — the offsets contiguous (no overlap), the sizes the block's, and the total the arithmetic
    that separates §42's block figure (the patch embed counted once per block) from the model's (it is shared)."""

    regions = __import__("models.moss_image.moss_image", fromlist=["model_regions"]).model_regions()
    assert len(regions) == P.LAYERS * 4 + 1 == 169
    keys = [k for k in regions if k != "patch_embed"]
    assert keys[0] == "L0.qkv" and keys[-1] == f"L{P.LAYERS - 1}.down"
    ends = []
    for k in keys:
        off, size = regions[k]
        assert off >= (ends[-1] if ends else 0), k
        assert off % I.ALIGN == 0
        ends.append(off + size)
    total = __import__("models.moss_image.moss_image", fromlist=["model_bytes"]).model_bytes()
    block = I.MossImage()
    per = {n: sz for n, (o, sz) in block.regions.items()}
    want = sum(P.LAYERS * per[n] for n in ("qkv", "o", "gate_up", "down")) + per["patch_embed"]
    assert total == want
    # (§42: 232.78 MB a block with the patch embed counted in it; the model shares the embed: 42 * (that - 6.29 MB) + 6.29)
    assert block.size == 130_940_928  # (the image packs 9/16 of the data's bytes)
    assert total == P.LAYERS * (block.size - per["patch_embed"]) + per["patch_embed"] == 5_354_422_272
    # (the model's bf16 arithmetic: 4.76 B params of a block times 42 plus the embed — the index's 10.16 GB is +6.7%)
    assert abs(total - 10_164_617_280) / 10_164_617_280 < 0.5  # (packed at 9/16: the model image is 5.36 GB)


# ---- the projections' tiling and the step's runtime pieces (``moss_plan``) (test_moss_plan.py) ----
def test_the_prefill_tiling_of_the_dit_s_projection_ends() -> None:
    """The N the image must carry: whole passes (64 rows a column, 512 rows a projection); the K: whole `kc` chunks
    (the patch embed's 128 pads to one); and whether each fits one GEMM's fill and pass limits."""
    # (the model's N vs what the tiling needs)
    assert P.PATCH_EMBED.n_padded == 3072 and P.PATCH_EMBED.n_padded == P.D_MODEL
    assert P.QKV.n_padded == 9216 == 3 * 3072
    assert P.GATE_UP.n_padded == 16384 == 2 * P.F_MODEL
    assert P.DOWN.n_padded == 3072
    # (the K chunks: kc 1024; the patch embed's 128 takes one)
    assert P.PATCH_EMBED.k_chunks == 1 and P.PATCH_EMBED.k_padded == 1024
    assert P.QKV.k_chunks == 3 and P.QKV.k_padded == 3072
    assert P.DOWN.k_chunks == 8 and P.DOWN.k_padded == 8192
    # (a column's passes and the chain's BDs, against the GEMM's limits)
    for p in P.PROJECTIONS:
        assert p.n_per_col % P.PASS == 0, p.name
        assert p.fits_one_gemm, p.name
    assert P.GATE_UP.passes_per_col == 16384 // P.COLS // P.PASS == 32
    assert P.QKV.chain_bds == 3
    # (the bytes the image carries: the padded shapes' zeros included)
    assert P.PATCH_EMBED.weight_bytes == 1024 * 3072 * 2 == 6_291_456
    assert P.QKV.weight_bytes == 3072 * 9216 * 2 == 56_623_104


def test_the_step_s_runtime_pieces() -> None:
    """#3 / #5's host side: the gate's B-slot bytes, the step's modulation side buffer, and the fold it feeds — the
    runtime fold must equal the static one (``adaln.fold``) to 1e-6."""


    rng = np.random.default_rng(3)
    gate = rng.normal(0, 1, P.D_MODEL)
    slot = P.gate_slot(gate)
    assert len(slot) == P.DP * 2 and len(slot) % P.GATE_ALIGN == 0
    back = np.frombuffer(slot, np.uint8).view(__import__("ml_dtypes").bfloat16).astype(np.float32)
    assert np.allclose(back[:P.D_MODEL], np.asarray(gate, np.float32).astype(
        __import__("ml_dtypes").bfloat16).astype(np.float32)) and float(np.abs(back[P.D_MODEL:]).max()) == 0
    mod6 = rng.normal(0, 0.2, (P.MOD_SLOTS, P.D_MODEL))
    buf = P.mod_pack(mod6)
    assert len(buf) == P.MOD_SLOTS * P.DP * 2
    gamma = 1 + 0.3 * rng.normal(0, 1, P.D_MODEL)
    for which in (0, 3):
        g_r, b_r = P.fold_from_mod(mod6, gamma, which=which)
        g_s, b_s = adaln.fold(gamma, np.zeros(P.D_MODEL), mod6[which + 1], mod6[which])
        assert np.max(np.abs(g_r - g_s)) <= 1e-6 * np.max(np.abs(g_s)) + 1e-9
        assert np.max(np.abs(b_r - b_s)) <= 1e-6 * np.max(np.abs(b_s)) + 1e-9


# ---- the patch embed as a prefill GEMM (test_moss_prefill_op.py) ----
def test_the_patch_embed_as_a_prefill_gemm() -> None:
    """M 512, K 1024 (the latent's 128 padded to one kc chunk), N 3072: constructs and compiles."""
    M, K, N, KC, ROWS_T, NROWS = 512, 1024, 3072, 1024, 8, 4
    tile_bytes = 9_216
    n_rt = (N // 8) // ROWS_T
    passes = M // (NROWS * 16)
    cols = N // 8
    op = GemmQOperator(fmt="BFP16", rows=ROWS_T, M=M, K=K, N=N, tile_bytes=tile_bytes,
                       col_bytes=n_rt * tile_bytes, passes=passes,
                       out_cols=[[c * cols + p * NROWS for p in range(passes)] for c in range(8)], kc=KC,
                       tiles=8, nrows=NROWS)
    # (the contracts the geometry pins)
    assert op.geo.R == 8 and op.geo.nrows == NROWS and op.geo.passes == passes
    assert op.geo.tile_bytes == tile_bytes and op.geo.col_bytes == n_rt * tile_bytes
    op.compile()


# ---- the qkv as a prefill GEMM (test_moss_prefill_qkv.py) ----
def test_the_qkv_as_a_prefill_gemm() -> None:
    M, K, N, KC, ROWS_T, NROWS = 512, 3072, 9216, 1024, 8, 4
    tile_bytes = 9_216
    n_rt = (N // 8) // ROWS_T
    passes = M // (NROWS * 16)
    cols = N // 8
    op = GemmQOperator(fmt="BFP16", rows=ROWS_T, M=M, K=K, N=N, tile_bytes=tile_bytes, col_bytes=n_rt * tile_bytes,
                       passes=passes, out_cols=[[c * cols + p * NROWS for p in range(passes)] for c in range(8)],
                       kc=KC, tiles=8, nrows=NROWS)
    assert op.geo.nsb == 4 and op.geo.k_rep == 1 and not op.geo.planar
    assert (K // KC) <= 16  # (the fill's chain: a shim BD per K chunk and block)
    op.compile()


# ---- the DiT's norm as the prefill overlay's norm (test_moss_prefill_norm.py) ----
def test_the_dit_norm_as_a_prefill_norm() -> None:
    """T 512, E 3072, 8 columns: the replay design (E > 2048), no delta, and it compiles."""
    op = PrefillNormOperator(T=512, add=False, E=3072, eps=1e-5, cols=8)
    assert op.E == 3072 and op.deltas == 0 and op.ch == 256
    assert op.design is Design.REPLAY
    op.compile()


# ---- the prototype: patch embed / norm / qkv in one design (test_moss_prefill_b4.py) ----
M, KC, ROWS_T, NROWS = 512, 1024, 8, 4


def _gemm(K: int, N: int) -> GemmQOperator:
    tile_bytes, n_rt = 9_216, (N // 8) // ROWS_T
    passes, cols = M // (NROWS * 16), N // 8
    return GemmQOperator(fmt="BFP16", rows=ROWS_T, M=M, K=K, N=N, tile_bytes=tile_bytes, col_bytes=n_rt * tile_bytes,
                         passes=passes, out_cols=[[c * cols + p * NROWS for p in range(passes)] for c in range(8)],
                         kc=KC, tiles=8, nrows=NROWS)


def test_the_prototype_s_three_segments_in_one_design() -> None:
    """The patch embed, the norm and the qkv chained by buffer names: constructs and compiles."""
    pe, qkv = _gemm(1024, 3072), _gemm(3072, 9216)
    nm = PrefillNormOperator(T=512, add=False, E=3072, eps=1e-5, cols=8)
    assert len(pe.get_arg_spec()) == 3 and len(nm.get_arg_spec()) == 3
    fused = FusedOperator(name="moss_b4", runlist=[(pe, "X", "PEW", "H1"), (nm, "H1", "NMW", "H2"),
                                                   (qkv, "H2", "QKVW", "Q")], input_args=["X"], output_args=["Q"])
    fused.compile()


# ---- the block's seven segments in one design (test_moss_prefill_block.py) ----
M, KC, ROWS_T, NROWS = 512, 1024, 8, 4


def _gemm(K: int, N: int) -> GemmQOperator:
    tile_bytes, n_rt = 9_216, (N // 8) // ROWS_T
    passes, cols = M // (NROWS * 16), N // 8
    return GemmQOperator(fmt="BFP16", rows=ROWS_T, M=M, K=K, N=N, tile_bytes=tile_bytes, col_bytes=n_rt * tile_bytes,
                         passes=passes, out_cols=[[c * cols + p * NROWS for p in range(passes)] for c in range(8)],
                         kc=KC, tiles=8, nrows=NROWS)


def test_the_block_s_seven_segments_in_one_design() -> None:
    """The block without the attention (an input buffer in its place): constructs and compiles."""
    pe, qkv, opj = _gemm(1024, 3072), _gemm(3072, 9216), _gemm(3072, 3072)
    gu, dn = _gemm(3072, 16256), _gemm(8192, 3072)
    nm1, nm2 = (PrefillNormOperator(T=512, add=False, E=3072, eps=1e-5, cols=8) for _ in range(2))
    fused = FusedOperator(name="moss_block",
                          runlist=[(pe, "X", "PEW", "H1"), (nm1, "H1", "NMW1", "H2"), (qkv, "H2", "QKVW", "Q3"),
                                   (opj, "Q3b", "OW", "H3"), (nm2, "H3", "NMW2", "H4"), (gu, "H4", "GUW", "GU"),
                                   (dn, "GU", "DW", "H5")],
                          input_args=["X", "Q3b"], output_args=["Q3", "H5"])
    fused.compile()


# ---- the patch embed's one dispatch (test_moss_d1.py) ----
def test_the_patch_embed_dispatches() -> None:
    """One dispatch of the patch embed: rel-L2 <= 2e-2 against the host GEMM at the padded K."""
    T, K, N, KC, NROWS = 512, 1024, 3072, 1024, 4
    img = MI.MossImage((P.PATCH_EMBED,))
    col_bytes = (N // 8) // P.ROWT * MI.TILE_BYTES
    passes = (N // 8) // 64
    op = GemmQOperator(fmt="BFP16", rows=P.ROWT, M=T, K=K, N=N, tile_bytes=MI.TILE_BYTES, col_bytes=col_bytes,
                       passes=passes, out_cols=[[(N // 8) * c + 64 * p for p in range(passes)] for c in range(8)],
                       kc=KC, tiles=8, nrows=NROWS)
    fused = FusedOperator(name="moss_d1_t", runlist=[(op, "X", "W", "C")], input_args=["X", "W"],
                          output_args=["C"])
    fused.compile()
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (T, K)).astype(np.float32)
    w = rng.normal(0, 0.02, (N, K)).astype(np.float32)
    fused.get_buffer("X")[:] = np.asarray(bfp16.to_panels(x))
    nb = np.asarray(fused.get_buffer("W")).size
    fused.get_buffer("W")[:] = np.frombuffer(img.pack({"patch_embed": w[:, :128]}), np.uint8)[:2 * nb].view(mlbf)
    fused.sync_inputs()
    fused()
    fused.sync_outputs()
    c = np.asarray(fused.get_buffer("C"), np.float32).reshape(T, N)
    wref = np.zeros((N, K), np.float32)
    wref[:, :128] = w[:, :128]  # (the op reads the rest of the kc chunk as zero)
    ref = C.linear(wref, x)
    rel = rel_native(torch.from_numpy(c[:, :N]), torch.from_numpy(ref))
    assert rel <= 2e-2, rel


# ---- the dispatch arguments from the image's regions (``moss_driver``) (test_moss_driver.py) ----
T = 512


def test_the_stream_s_buffers_and_the_side_buffer() -> None:
    """The chain's buffers, bf16 elements per token, follow one another; the side buffer is the 6 DP rows."""
    lay = DR.stream_layout(T)
    assert DR.STRIDE["X"] == 576 and DR.STRIDE["GU"] == P.F_MODEL * 9 // 16  # (the gate up's C: the down's K)
    assert lay["H1"] == T * DR.STRIDE["X"] and lay["Q3"] - lay["H2"] == T * DR.STRIDE["H2"]
    assert lay["end"] == T * sum(DR.STRIDE.values())
    assert DR.side_buffer() == 38_400  # (6 rows of the padded 3 200 channels: the fold's shift, gamma', gate)
    n1 = DR.norm_args("norm1", T, lay["H1"] * 2, lay["H2"] * 2, which=0)
    n2 = DR.norm_args("norm2", T, lay["H3"] * 2, lay["H4"] * 2, which=3)
    for n in (n1, n2):
        n.check(lay["end"] * 2)
    assert n1.gamma_off == P.DP * 2 and n1.shift_off == 0  # (row 1 the scale folded into gamma, row 0 the shift)
    assert n2.gamma_off == 4 * P.DP * 2 and n2.shift_off == 3 * P.DP * 2


def test_the_seven_segments_arguments() -> None:
    """Each segment's A / C spans inside the stream, its W the image's region, its side buffer slots, its residual."""
    image = MI.MossImage()
    steps = DR.chain(T, image)
    assert [s.name for s in steps] == ["patch_embed", "norm1", "qkv", "o", "norm2", "gate_up", "down"]
    image_bytes, stream_bytes, side_bytes = image.size, DR.stream_layout(T)["end"] * 2, DR.side_buffer()
    for s in steps:
        s.check(image_bytes, stream_bytes, side_bytes)
    pe, nm1, qkv, opj, nm2, gu, dn = steps
    assert pe.a_off == 0 and pe.a_bytes == T * 576 * 2  # (the latents' panels)
    assert pe.c_off == DR.stream_layout(T)["H1"] * 2 and pe.w_bytes == image.at("patch_embed")[1]
    assert nm1.gamma_off == P.DP * 2 and nm1.shift_off == 0 and nm1.kind == "norm"
    assert qkv.c_bytes == 3 * T * P.D_MODEL * 2  # (q | k | v)
    assert (opj.gate_off, opj.res_off) == (DR.GATE_SLOT["o"], DR.stream_layout(T)["H1"] * 2)
    assert (dn.gate_off, dn.res_off) == (DR.GATE_SLOT["down"], DR.stream_layout(T)["H3"] * 2)
    assert nm2.gamma_off == 4 * P.DP * 2 and nm2.shift_off == 3 * P.DP * 2
    assert gu.w_bytes == image.at("gate_up")[1] and gu.c_bytes == T * 2 * P.F_MODEL * 9 // 16
    # (the projections' passes: a column's 64-row passes; the gate up's C is 8 192 channels, its W 2 F rows)
    assert [s.passes for s in steps if s.kind == "gemm"] == [P.PATCH_EMBED.passes_per_col, P.QKV.passes_per_col,
                                                             P.O_PROJ.passes_per_col, DR.PASSES["gate_up"],
                                                             P.DOWN.passes_per_col]


def test_the_whole_model_s_regions_agree_with_the_block_s() -> None:
    """The single-block image's regions are the model image's layer-0 ones (the same projections, another order)."""
    block = MI.MossImage()
    regions = MI.model_regions()
    for name in ("qkv", "o", "gate_up", "down"):
        assert block.at(name)[1] == regions[f"L0.{name}"][1], name
    args = DR.block(block, T, layer=0)
    for a in args:
        a.check(MI.model_bytes(), DR.stream_layout(T)["end"] * 2)
    assert DR.patch_embed(block, T).c_off == DR.stream_layout(T)["H1"] * 2
    at = DR.attention_args(T, T, DR.stream_layout(T))
    at.check(MI.model_bytes(), DR.stream_layout(T)["end"] * 2)


# ---- the block as one library ELF (``moss_block``) (test_moss_block.py) ----
def test_the_block_is_twelve_designs_over_thirteen_items() -> None:
    """The block's operators (one entry per library entry) and its program: 13 items over 12 entries -- norm 2 is
    ``add=True`` (the o's residual add and the norm in one item, its sum H3 the down's residual); the buffer aliases
    are the chain's host copies (A of qkv = C of norm1, G of the prep = C of qkv, A of o = the attention's A panels,
    A of gate_up = C of norm2, A of down = C of gate_up)."""
    blk = MB.Block(build=False)
    assert len(blk.ops) == 12, len(blk.ops)
    rl = blk.runlist()
    assert len(rl) == 13, len(rl)
    assert sum(1 for op, *_ in rl if op is blk.group["add"][0]) == 2, "the bias and the down's residual adds"
    assert blk.group["norm2"][0].add, "norm 2 carries the o's residual add"
    names = [n for _, *ns in rl for n in ns]
    for x in ("H2", "A", "H4", "GU", "Q3", "H3", "H5"):
        assert x in names, x
    # (the add's inputs / norm's outputs share the buffers the chain copied into)
    assert ("H2", "H2") == (rl[2][-1], rl[3][1])
    assert ("Q3", "Q3") == (rl[3][-1], rl[4][1])
    assert ("A", "A") == (rl[7][3], rl[8][1])
    assert ("H4", "H4") == (rl[9][-1], rl[10][1])  # (norm 2's panels -> gate_up's A)
    assert ("H3", "H3") == (rl[9][-2], rl[12][2])  # (norm 2's sum -> the down's residual add)
    assert ("GU", "GU") == (rl[10][-1], rl[11][1])


def test_the_block_buffers_hold_the_chain_s_layout() -> None:
    """The block's argument sizes are `moss_chain.fused`'s (so a buffer is never smaller than what an entry reads).
    A chunk-exact token count (896 = 2 x 448) keeps the norms' T and the GEMMs' M one size; a padded block's GEMMs
    read the whole chunks and the norms the sequence (the block's buffers take the larger)."""
    blk = MB.Block(896, build=False)
    # (the norm's panel output and the GEMM's A are one size, as are gate_up's C and down's A)
    assert blk.group["norm1"][0].get_arg_spec()[3].nbytes == blk.group["qkv"][0].get_arg_spec()[0].nbytes
    assert blk.group["gate_up"][0].get_arg_spec()[2].nbytes == blk.group["down"][0].get_arg_spec()[0].nbytes
    assert blk.group["attention"][1].get_arg_spec()[2].nbytes == blk.group["o"][0].get_arg_spec()[0].nbytes


def test_the_gemms_token_rows_are_whole_chunks() -> None:
    """The GEMMs run `rows_padded` token rows (whole 448-row chunks: 1088 -> 1344, 3 weight reads; 4160 -> 4480, 10);
    the sequence's operators stay at its T (the attention's ceiling), and `pad=False` is the divisibility-chosen
    baseline."""
    assert MB.rows_padded(1088) == 1344 and MB.rows_padded(4160) == 4480
    blk = MB.Block(1088, build=False)
    assert blk.rows == 1344 and blk.tokens == 1088
    for name in ("patch_embed", "qkv", "o", "gate_up", "down"):
        op = blk.group[name][0]
        assert (op.geo.m, op.geo.mc) == (112, 3), (name, op.geo.m, op.geo.mc)
    # (the GEMMs' A / C are the padded rows; the norms' output and the attention's T are the sequence's)
    assert blk.group["qkv"][0].get_arg_spec()[0].nbytes == 1344 * P.D_MODEL * 9 // 8
    assert blk.group["norm1"][0].get_arg_spec()[3].nbytes == 1088 * P.D_MODEL * 9 // 8
    assert blk.group["attention"][1].get_arg_spec()[2].nbytes == 1088 * P.D_MODEL * 9 // 8
    base = MB.Block(1088, build=False, pad=False)
    assert base.rows == 1088 and base.group["qkv"][0].geo.mc == 17


def test_a_forced_token_chunk() -> None:
    """A forced token chunk (`Block(chunk=)`, `moss_chain.CHUNK_PLANS`): the GEMMs' M is whole chunks of it, m the
    largest whose A strip stays in the memtile, and every core's L1 layout is pinned; the default is the shipped
    448-row chunk (m 112, 3 reads at 1088), 256 (m 64) the baseline."""
    assert MB.rows_padded(1088, 384) == 1152 and MB.rows_padded(4160, 448) == 4480
    assert MB.rows_padded(4160, 512) == 4608
    for chunk, tokens, rows, m, mc in ((384, 1088, 1152, 96, 3), (448, 4160, 4480, 112, 10)):
        blk = MB.Block(tokens, build=False, chunk=chunk)
        assert (blk.rows, blk.gemm_chunk, blk.tokens) == (rows, chunk, tokens)
        for name in ("patch_embed", "qkv", "o", "gate_up", "down"):
            op = blk.group[name][0]
            assert (op.geo.m, op.geo.mc, op.geo.n) == (m, mc, 64), (name, op.geo.m, op.geo.mc, op.geo.n)
            assert op.flow.a_res or name == "down", name  # (down's 8192-K strip never fits the 448 KB cap)
            assert op._l1_bytes(op.geo, op.plan) <= 62 * 1024
            assert op._l1_layout() is not None, name  # (every core's streams in their own bank regions)
    # (512 rows: 9 reads, but qkv / o halve the pass width to keep their strips resident: the chunk-count floor)
    blk = MB.Block(4160, build=False, chunk=512)
    assert (blk.rows, blk.group["qkv"][0].geo.m, blk.group["qkv"][0].geo.mc, blk.group["qkv"][0].geo.n) == (4608, 128, 9, 32)
    assert blk.group["qkv"][0].flow.a_res and blk.group["o"][0].flow.a_res
    # (the default: 448-row chunks, m 112, 3 reads at 1088)
    base = MB.Block(1088, build=False)
    assert base.gemm_chunk == 448 and base.rows == 1344 and base.group["qkv"][0].geo.mc == 3


@pytest.mark.slow
def test_the_block_one_dispatch_equals_the_chain() -> None:
    """The block's one dispatch against the chain's eight on the checkpoint's layer 0 (the gate is the block's own
    output against the vendored torch block, cos >= 0.999, and every buffer equal to the chain's)."""

    path = _checkpoint()
    blk = MB.Block.from_checkpoint(path, 0)
    x = blk.x
    res = blk.run(x, timing=2)
    ch = MB.MC.Chain.from_checkpoint(path, 0, attention="chunk")
    dev = ch.run(x=x, timing=2)
    h1 = np.asarray(res["H1b"], np.float32).reshape(T, P.D_MODEL)
    h5 = np.asarray(res["H5"], np.float32).reshape(T, P.D_MODEL)
    ref = _Reference(_state(path), MB.MC.real_weights(path, 0, timestep=0.5)["mod"])
    _report("block(out)", h5, ref.block_out(h1))
    assert np.array_equal(np.asarray(dev["H1"], np.float32).ravel(), h1.ravel())  # (the chain's own H1: the biased C)
    for mine, theirs in (("H1b", "H1"), ("H3", "H3"), ("H5", "H5")):
        assert np.array_equal(np.asarray(res[mine]).astype(np.float32).ravel(),
                              np.asarray(dev[theirs]).astype(np.float32).ravel()), mine
    t_chain = sum(dev["ms"][n]["step"] for n in ch.SEGMENTS)
    print(f"\n  one dispatch {res['ms']:.3f} ms, the chain {t_chain:.3f} ms "
          f"({100 * (1 - res['ms'] / t_chain):+.1f}%)")
    assert res["ms"] < t_chain, (res["ms"], t_chain)


# ---- the weights as the standard loader packs them (test_moss_weights.py) ----


def _image_bytes(w: MW.PackedWeights, layer: int) -> np.ndarray:
    """A layer's single-image bytes (the `from_file` layout) from the segment BOs and the patch embed."""
    img = MI.MossImage()
    out = np.zeros(img.size, np.uint8)
    for name in MW.SEGMENTS:
        bo, off = w.at(name, layer)
        at, size = img.at(name)
        out[at:at + size] = bo.map()[off:off + size]
    at, size = img.at("patch_embed")
    out[at:at + size] = w.patch
    return out


# ---- the checkpoint --------------------------------------------------------------------------------------------------


def test_the_checkpoint_opens_as_the_moss_image_gguf() -> None:
    """``open_weights`` on the DiT directory: architecture ``moss_image``, the 463 tensors at their GGUF names, the
    image's projections bf16."""
    path = _checkpoint()
    assert hf_model.architecture(path) == MI.GGUF_ARCH
    gguf = MI.open_checkpoint(path)
    assert len(gguf.tensor_info) == 463
    for name in ("layers.0.proj.q.weight", "video_embedder.weight", "layers.41.proj.ffn_down.weight"):
        g = gguf.tensor(MI.gguf_name(name))
        assert g.qtype == "BF16" and g.raw.dtype == np.uint16 and g.raw.shape == (g.rows, g.cols)
    assert gguf.meta[f"{MI.GGUF_ARCH}.block_count"] == P.LAYERS
    cp = MW.Checkpoint(path)
    assert cp.layers == P.LAYERS


# ---- the checkpoint's bytes, packed (slow) ----------------------------------------------------------------------------


@pytest.mark.slow
def test_the_packed_image_is_the_from_file_bytes() -> None:
    """The new pipeline's bytes against `from_file`'s, every layer: sha256 equal, 130 940 928 B a layer (the qkv, o,
    gate up and down segments and the patch embed), and the pack's seconds."""
    path = _checkpoint()
    t0 = time.perf_counter()
    w = MW.PackedWeights(path)
    w.join()
    pack = time.perf_counter() - t0
    shas = []
    for layer in range(P.LAYERS):
        new = _image_bytes(w, layer)
        assert new.size == 130_940_928
        shas.append(hashlib.sha256(new).hexdigest())
    del w, new  # (the BOs go before the old arm's f32 matrices take their peak)
    gc.collect()
    for layer in range(P.LAYERS):
        _, old = MI.from_file(path, layer)
        assert len(old) == 130_940_928
        assert hashlib.sha256(np.frombuffer(old, np.uint8)).hexdigest() == shas[layer], layer
        del old
    print(f"\n  42 layers: pack {pack:.2f} s, 4.98 GiB, sha256 equal a layer ({shas[0][:16]} ... {shas[-1][:16]})")


@pytest.mark.slow
def test_the_pipeline_loads_through_the_pack() -> None:
    """The pipeline's default chain path on the pack: its preloaded bytes are the weight segments' BOs, and one
    sampling step's two branches (the chain on the sharded BOs) is finite."""
    path = _checkpoint()
    pipe = MP.ImagePipeline(path, height=512, width=512, steps=1, vae="cpu")
    assert pipe.chain is not None and pipe.chain.sharded_pre is not None
    assert pipe.preload_bytes() == P.LAYERS * sum(MI.MossImage().at(n)[1] for n in MW.SEGMENTS)
    pos = np.random.default_rng(1).normal(0, 1, (8, 4096)).astype(np.float32)
    neg = np.random.default_rng(2).normal(0, 1, (8, 4096)).astype(np.float32)
    t0 = time.perf_counter()
    latents, timings = pipe.sample(pos, neg, seed=3)
    dt = time.perf_counter() - t0
    assert latents.shape == (1, 128, 32, 32) and np.isfinite(latents).all()
    print(f"\n  pipeline: {pipe.preload_bytes() / 1e9:.2f} GB in the BOs; one step x 2 branches {dt:.2f} s "
          f"(a forward {timings['step0.cond_ms']:.0f} / {timings['step0.uncond_ms']:.0f} ms)")
    pipe.release_dit()


# ---- the stream's host parts: text projection, head, modulations, scheduler (test_moss_stream.py) ----


@pytest.mark.slow
def test_the_text_projection_is_the_official_one() -> None:
    """The text projection (4096 -> 3072 and the two blocks) against the vendored ``_TextProjection`` with the
    checkpoint's tensors: 23 text rows of the real last hidden's magnitudes, the joint rope's text slice."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=ST.TEXT_NAMES + ST.BLOCK_NAMES)
    ref = R._TextProjection(ST.TEXT_DIM, P.D_MODEL, ST.TEXT_FFN, ST.HEADS).to(torch.bfloat16).eval()
    ref.load_state_dict({k.removeprefix("text_embedder."): v for k, v in state.items()}, strict=True)
    for p in ref.parameters():
        p.requires_grad_(False)
    rows = 23
    hidden = adaln.bf(np.random.default_rng(3).normal(0, 1.4, (rows, ST.TEXT_DIM)))
    angles = adaln.rope_angles(2, 2, rows)[4:]  # (a 2 x 2 frame's rope: the text rows' 64 phases)
    rope = R._RoPE(ST.HD, 1e4)(2, 2, rows, torch.device("cpu"))[:, 4:]
    with torch.no_grad():
        want = ref(torch.from_numpy(hidden).to(torch.bfloat16)[None], rope.to(torch.bfloat16))
    got = ST.TextProjection(path)(hidden, angles)
    cos = _cos(got, want[0].float().numpy())
    print(f"  text projection: cos {cos:.6f}, max|d| {float(np.abs(got - want[0].float().numpy()).max()):.3f}")
    assert got.shape == (rows, P.D_MODEL)
    assert cos >= 0.9995, cos


@pytest.mark.slow
def test_the_head_is_the_official_one() -> None:
    """The head (the final RMSNorm, the step's head modulation and the 3072 -> 128 Linear) against the official
    modules with the checkpoint's tensors, at a timestep of the sampling loop."""
    path = _checkpoint()
    head = ST.Head(path)
    t = MC.head_modulation(path, 500.0)
    gamma = R.read_checkpoint(path, names=("final_norm_video.weight",))["final_norm_video.weight"]
    lin = torch.nn.Linear(P.D_MODEL, ST.LATENT_CHANNELS, bias=False).to(torch.bfloat16)
    lin.load_state_dict({"weight": R.read_checkpoint(path, names=("final_linear_video.weight",))[
        "final_linear_video.weight"]})
    norm = R._RMSNorm(P.D_MODEL).to(torch.bfloat16)
    norm.load_state_dict({"weight": gamma})
    rows = 16
    x = adaln.bf(np.random.default_rng(5).normal(0, 1, (rows, P.D_MODEL)))
    hm = torch.from_numpy(np.ascontiguousarray(t)).to(torch.bfloat16)
    with torch.no_grad():
        y = norm(torch.from_numpy(x).to(torch.bfloat16))
        y = y * (1 + hm[1][None]) + hm[0][None]
        want = lin(y)
    got = head(x, t)
    cos = _cos(got, want.float().numpy())
    print(f"  head: cos {cos:.6f} (latents {tuple(got.shape)})")
    assert got.shape == (rows, ST.LATENT_CHANNELS)
    assert cos >= 0.9999, cos


@pytest.mark.slow
def test_the_step_modulations_are_the_officials() -> None:
    """``step_modulation`` and ``head_modulation``: the time MLP of the checkpoint then its two Linears, as the
    vendored model's own modules compute the step's ``mod`` and ``head`` (bf16)."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=("time_embedding.0.weight", "time_embedding.0.bias",
                                           "time_embedding.2.weight", "time_embedding.2.bias",
                                           "shared_block_modulation.weight", "shared_block_modulation.bias",
                                           "video_head_modulation.weight", "video_head_modulation.bias"))
    with torch.device("meta"):
        time_mlp = torch.nn.Sequential(torch.nn.Linear(256, P.D_MODEL), torch.nn.SiLU(),
                                       torch.nn.Linear(P.D_MODEL, P.D_MODEL))
        shared = torch.nn.Linear(P.D_MODEL, P.MOD_SLOTS * P.D_MODEL)
        vhead = torch.nn.Linear(P.D_MODEL, 2 * P.D_MODEL)
    time_mlp.load_state_dict({f"0.{k}": state[f"time_embedding.0.{k}"] for k in ("weight", "bias")}
                             | {f"2.{k}": state[f"time_embedding.2.{k}"] for k in ("weight", "bias")}, assign=True)
    shared.load_state_dict({k: state[f"shared_block_modulation.{k}"] for k in ("weight", "bias")}, assign=True)
    vhead.load_state_dict({k: state[f"video_head_modulation.{k}"] for k in ("weight", "bias")}, assign=True)
    for m in (time_mlp, shared, vhead):
        m.to(torch.bfloat16)
    freq = 10000 ** (-torch.arange(128, dtype=torch.float64) / 128)
    phase = torch.tensor([500.0], dtype=torch.float64)[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float().to(torch.bfloat16)
    with torch.no_grad():
        time = time_mlp(emb).float().to(torch.bfloat16)
        mod_t = shared(time).reshape(P.MOD_SLOTS, P.D_MODEL)
        head_t = vhead(time).reshape(2, P.D_MODEL)
    mod = MC.step_modulation(path, 500.0)
    head = MC.head_modulation(path, 500.0)
    print(f"  modulation cos {_cos(mod, mod_t.float().numpy()):.6f}, head cos "
          f"{_cos(head, head_t.float().numpy()):.6f}")
    assert _cos(mod, mod_t.float().numpy()) >= 0.99999
    assert _cos(head, head_t.float().numpy()) >= 0.99999


def test_the_scheduler_sigmas_are_the_official_ones() -> None:
    """The snapped sigmas and timesteps, pinned (the official ``MOSSImageScheduler``: shift 5, the training grid's
    nearest values in order, then the terminal 0), and the Euler step's arithmetic."""
    want = {1: [1.0, 0.0],
            4: [1.0, 0.91, 0.717, 0.024, 0.0],
            8: [1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024, 0.0]}
    for steps, values in want.items():
        sig = MP.sigmas(steps)
        assert sig.shape == (steps + 1,)
        assert np.allclose(sig, values, atol=5e-4), (steps, sig)
        times = MP.timesteps(sig)
        assert np.allclose(times, np.asarray(values[:-1]) * 1000, rtol=0, atol=0.5), (steps, times)
        assert sig[0] == 1.0 and sig[-1] == 0.0
    # (the denoising order is descending: a sorted schedule would lift the noise again)
    assert (np.diff(MP.sigmas(8)) < 0).all()
    lat = np.random.default_rng(0).standard_normal((1, 4, 2, 2)).astype(np.float32)
    v = np.ones_like(lat)
    sig = MP.sigmas(4)
    assert np.allclose(MP.euler(lat, v, float(sig[0]), float(sig[1])), lat + (sig[1] - sig[0]) * v)
    print(f"  sigmas pinned: 1 {MP.sigmas(1)}; 4 {MP.sigmas(4)}; 8 {MP.sigmas(8)}")


def test_the_joint_angles_are_the_official_rope_rows() -> None:
    """The joint sequence's phases: the video rows turn on (f = the text length, h, w) and the text rows on f alone;
    the padded text rows continue the f axis (their queries and keys are masked)."""
    angles = ST.joint_angles(512, 512, 24, 1088)
    assert angles.shape == (1088, 64)
    ref = adaln.rope_angles(32, 32, 24)  # (the same frame with the text's 24 rows)
    assert np.array_equal(angles[:1024 + 24], ref)
    # (the two schemes: the video rows' f slot is the text length; a text row's is its index)
    assert np.allclose(angles[1024:1048, 16:32], np.arange(24)[:, None] * (1.0 / 1e4 ** (np.arange(16) / 16)))
    assert np.allclose(angles[:1024, 16:32], angles[0, 16:32])  # (every video row the same f = 24)
    assert np.allclose(angles[1024 + 24:, :16], 0.0) and np.allclose(angles[1024 + 24:, 32:], 0.0)


@pytest.mark.slow
def test_a_prompt_s_modulations_are_the_per_step_ones() -> None:
    """`moss_chain.modulations`: one read of the checkpoint, a ``time`` a step — the same values as `step_modulation` and
    `head_modulation` per timestep, bit for bit (the sink the pipeline's sampling loop reads instead of 132 MB a step)."""
    path = _checkpoint()
    times = MP.timesteps(MP.sigmas(8))
    mods, heads = MC.modulations(path, times)
    assert len(mods) == len(heads) == len(times) == 8
    assert mods[0].shape == (P.MOD_SLOTS, P.D_MODEL) and heads[0].shape == (2, P.D_MODEL)
    for i in (0, 3, 7):
        assert np.array_equal(mods[i], MC.step_modulation(path, float(times[i])), i)  # (bit for bit)
        assert np.array_equal(heads[i], MC.head_modulation(path, float(times[i])), i)
    print("\n  8 steps' modulations: one read, == step_modulation / head_modulation per step, bit for bit")


# ---- the checkpoint against the vendored torch reference (test_moss_real.py) ----
LAYER = "layers.0.proj."
WEIGHT_NAMES = ("video_embedder.weight", LAYER + "q.weight", LAYER + "k.weight", LAYER + "v.weight",
                LAYER + "o.weight", LAYER + "ffn_up_gate.weight", LAYER + "ffn_down.weight")
BLOCK_NAMES = tuple(LAYER + n for n in ("q.weight", "k.weight", "v.weight", "o.weight", "ffn_up_gate.weight",
                                        "ffn_down.weight")) + tuple(LAYER.removesuffix("proj.") + n for n in
                                                                 ("norm1.weight", "norm2.weight", "q_norm.weight",
                                                                  "k_norm.weight"))


def _tile(blob: bytes, img: MI.MossImage, p: P.Projection, c: int, rt: int, kc: int) -> np.ndarray:
    """The image's tile (column c, 8-row tile rt, K chunk kc) decoded back to (8, KC) float32."""
    off, _ = img.at(p.name)
    at = off + ((c * p.row_tiles + rt) * p.k_chunks + kc) * MI.TILE_BYTES
    tile = np.frombuffer(blob[at:at + MI.TILE_BYTES], np.uint8).view(mlbf)
    return np.asarray(bfp16.from_panels(tile, P.ROWT, P.KC), np.float32)


def _tile_want(m: np.ndarray, p: P.Projection, c: int, rt: int, kc: int) -> np.ndarray:
    """The model's (8, KC) slice the tile stands for (the padding zero)."""
    out = np.zeros((P.ROWT, P.KC), np.float32)
    rows = slice(c * p.n_per_col + P.ROWT * rt, c * p.n_per_col + P.ROWT * (rt + 1))
    cols = slice(kc * P.KC, min((kc + 1) * P.KC, p.K))
    out[:, :cols.stop - cols.start] = np.asarray(m[rows, cols], np.float32)
    return out


# ---- the synthetic default path (a pin of the bytes) -----------------------------------------------------------------

def test_the_synthetic_image_bytes_are_unchanged() -> None:
    """`moss_chain`'s synthetic block at seed 11 packed by `MossImage`: the exact blob (sha256) of ab5dd05's packer
    (the real loader added no change to the layout: the same 130 940 928 bytes)."""
    img, blob = MC.pack(MC.weights(11)["w"])
    assert img.size == len(blob) == 130_940_928
    assert hashlib.sha256(blob).hexdigest() == "fdf566ff43baba14ad2f2bd9a4e3f2d74a6d858dca06425d8b540df0197f316b"


# ---- the mapping and the image format --------------------------------------------------------------------------------

def test_the_mapping_reassembles_the_official_halves() -> None:
    """`ref.block_matrices`' row orders: qkv = q | k | v, gate_up = the official fused Linear's first half
    (hidden) in the odd 8-row blocks and its second half (gate) in the even ones (the GEMM's situ epilogue reads the
    first block as g)."""
    dim, ffn = 64, 64
    torch.manual_seed(0)
    state = {
        "video_embedder.weight": torch.randn(dim, 8),
        LAYER + "q.weight": torch.randn(dim, dim),
        LAYER + "k.weight": torch.randn(dim, dim),
        LAYER + "v.weight": torch.randn(dim, dim),
        LAYER + "o.weight": torch.randn(dim, dim),
        LAYER + "ffn_up_gate.weight": torch.randn(2 * ffn, dim),
        LAYER + "ffn_down.weight": torch.randn(dim, ffn),
    }
    m = R.block_matrices(state, 0, dim=dim, ffn=ffn)
    want_qkv = torch.cat([state[LAYER + n + ".weight"] for n in ("q", "k", "v")], 0)
    assert torch.equal(m["qkv"], want_qkv)
    fused = state[LAYER + "ffn_up_gate.weight"]
    hidden, gate = fused[:ffn], fused[ffn:]
    blocks = ffn // P.ROWT
    pairs = m["gate_up"].view(blocks, 2, P.ROWT, dim)
    assert torch.equal(pairs[:, 0], gate.view(blocks, P.ROWT, dim))
    assert torch.equal(pairs[:, 1], hidden.view(blocks, P.ROWT, dim))
    assert torch.equal(m["o"], state[LAYER + "o.weight"])
    assert torch.equal(m["down"], state[LAYER + "ffn_down.weight"])
    assert torch.equal(m["patch_embed"], state["video_embedder.weight"])


def test_the_reference_packer_is_the_image_format() -> None:
    """`ref._tile_bytes` (the independent BFP16 encoder) on random, wide-exponent and zero tiles equals
    `artlite.operators.bfp16.to_panels`: 8-row 1024-column panels of 9-byte blocks."""
    rng = np.random.default_rng(3)
    tiles = [rng.normal(0, 0.02, (P.ROWT, P.KC)).astype(np.float32),
             (rng.normal(0, 0.02, (P.ROWT, P.KC)) * np.logspace(0, -8, P.KC)[None, :]).astype(np.float32),
             np.zeros((P.ROWT, P.KC), np.float32)]
    for tile in tiles:
        assert R._tile_bytes(tile) == np.asarray(bfp16.to_panels(tile)).tobytes()


# ---- the vendored torch model: a small forward ----------------------------------------------------------------------

def _small_model() -> R.MOSSImageTransformer:
    torch.manual_seed(7)
    model = R.MOSSImageTransformer(dim=64, ffn_dim=128, num_heads=8, num_layers=2, text_dim=32, freq_dim=16,
                                   latent_channels=8)
    return model.to(torch.bfloat16).eval()


def test_the_torch_reference_small_forward_and_the_mask() -> None:
    """The vendored model's forward on 2 x 2 latents (4 video tokens + text): the output shape/dtype, and that a batch's
    per-sample mask (a shorter second prompt, padded) leaves the rows equal to each sample's own forward."""
    model = _small_model()
    hidden = torch.randn(2, 8, 2, 2).to(torch.bfloat16)
    text = torch.randn(2, 6, 32).to(torch.bfloat16)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[0, :6] = mask[1, :4] = True
    with torch.no_grad():
        batched = model(hidden, torch.tensor(0.5), text, mask).sample
        one = model(hidden[:1], torch.tensor(0.5), text[:1, :6]).sample
        two = model(hidden[1:], torch.tensor(0.5), text[1:, :4]).sample
    assert batched.shape == (2, 8, 2, 2) and torch.isfinite(batched).all()
    assert torch.equal(batched[0], one[0]) and torch.equal(batched[1], two[0])
    print(f"  torch reference: 2 layers, dim 64 -> {tuple(batched.shape)} {batched.dtype}, mask-equal True")


# ---- the real checkpoint: the image, byte for byte -------------------------------------------------------------------

@pytest.mark.slow
def test_the_real_checkpoint_packs_to_the_reference_image() -> None:
    """The checkpoint's layer 0 -> `MossImage.from_file`'s bytes against a torch-derived, independently packed image:
    the matrices element-equal (bf16 -> fp32 exact, no rounding), the whole 130 940 928-byte blob byte-equal, and per
    projection the sampled tiles' BFP16 quantisation of the bf16 weights (cos, max |delta|)."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=WEIGHT_NAMES)
    ref = {k: v.float().numpy() for k, v in R.block_matrices(state, 0).items()}
    w = MI.block_weights(path, 0)
    shapes = {p.name: (p.N, p.K) for p in P.PROJECTIONS}
    for name in w:
        assert w[name].shape == ref[name].shape == shapes[name], name
        assert np.array_equal(w[name], ref[name]), name
    blob_ref = R.image_bytes(ref)
    img, blob = MI.from_file(path, 0)
    assert img.size == len(blob) == len(blob_ref) == MI.MossImage().size == 130_940_928
    assert blob == blob_ref  # (byte for byte; a mismatch reports the first offset)
    samples = ((0, 0, 0), (P.COLS // 2, 24, 0))
    print(f"  image bytes equal: {len(blob):,} (region offsets/sizes {img.regions})")
    for p in P.PROJECTIONS:
        off, size = img.at(p.name)
        picks = samples + ((P.COLS - 1, p.row_tiles - 1, p.k_chunks - 1),)
        worst = 1.0
        delta = 0.0
        for c, rt, kc in picks:
            got, want = _tile(blob, img, p, c, rt, kc), _tile_want(ref[p.name], p, c, rt, kc)
            assert np.array_equal(blob[off:off + size], blob_ref[off:off + size]), p.name
            worst = min(worst, _cos(got, want))
            delta = max(delta, float(np.abs(got - want).max()))
        print(f"  {p.name:11s} off {off:>9d} size {size:>9d} tiles {P.COLS * p.row_tiles * p.k_chunks:>4d} "
              f"bytes-eq True  cos(min {len(picks)} tiles) {worst:.6f}  max|delta| {delta:.2e}")


@pytest.mark.slow
def test_the_real_weights_situ_order() -> None:
    """The official block (torch, bf16) against the host chain on the image's gate_up: the loader's even = gate order
    reaches cos 0.999+; the swapped order (even = hidden) falls to the ~0.6 the a3 chain's synthetic notes measured —
    this is what pins the interleave's direction."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=BLOCK_NAMES)
    block = R._Block(P.D_MODEL, P.F_MODEL, 24).to(torch.bfloat16).eval()
    block.load_state_dict({name.removeprefix(LAYER.removesuffix("proj.")): t for name, t in state.items()},
                          strict=True)
    torch.manual_seed(0)
    tokens, text_len = 12, 8
    x = torch.randn(1, tokens, P.D_MODEL).to(torch.bfloat16)
    mod = torch.randn(1, P.MOD_SLOTS, P.D_MODEL) * 0.2
    rope = R._RoPE(P.D_MODEL // 24, 1e4)(2, 2, text_len, torch.device("cpu")).to(torch.bfloat16)
    with torch.no_grad():
        want = block(x, rope, mod)[0].float().numpy()
    w = MI.block_weights(path, 0)
    fused = np.asarray(state[LAYER + "ffn_up_gate.weight"].float().numpy(), np.float32)
    hidden, gate = fused[:P.F_MODEL], fused[P.F_MODEL:]
    swapped = np.empty_like(fused)
    for i in range(P.F_MODEL // P.ROWT):
        swapped[2 * P.ROWT * i:2 * P.ROWT * i + P.ROWT] = hidden[P.ROWT * i:P.ROWT * (i + 1)]
        swapped[(2 * i + 1) * P.ROWT:(2 * i + 2) * P.ROWT] = gate[P.ROWT * i:P.ROWT * (i + 1)]
    mod_np = mod[0].float().numpy()
    cos = {}
    for tag, gate_up in (("even=gate", w["gate_up"]), ("even=hidden", swapped)):
        cos[tag] = _cos(_real_host_block(dict(w, gate_up=gate_up), x, mod_np, state), want)
    print(f"  official block vs the host chain: even=gate cos {cos['even=gate']:.6f}; "
          f"even=hidden cos {cos['even=hidden']:.6f}")
    assert cos["even=gate"] >= 0.999
    assert cos["even=hidden"] < 0.9


def _real_host_block(weights: dict[str, np.ndarray], x: torch.Tensor, mod: np.ndarray,
                state: dict[str, torch.Tensor]) -> np.ndarray:
    """`dit_chain`'s block on the image's matrices (the device's arithmetic: BFP16 operands, bf16 out): norm 1 with
    the folded modulation, qkv -> the per-head norm + rotate-half attention -> o (+ gate + res), norm 2, gate_up,
    down (+ gate + res)."""
    name = LAYER.removesuffix("proj.")
    xf = np.asarray(x[0].float().numpy(), np.float32)
    gamma = [np.asarray(state[name + n].float().numpy(), np.float32) for n in ("norm1.weight", "norm2.weight")]
    qkn = np.asarray(state[name + "q_norm.weight"].float().numpy(), np.float32)
    angles = adaln.rope_angles(2, 2, len(x[0]) - 4)
    g1, b1 = adaln.fold(gamma[0], np.zeros(P.D_MODEL, np.float32), mod[1], mod[0])
    g2, b2 = adaln.fold(gamma[1], np.zeros(P.D_MODEL, np.float32), mod[4], mod[3])
    y1 = C.norm(xf, g1, b1)
    qkv = C.linear(weights["qkv"], y1)
    qp = C.head_prep(qkv[:, :P.D_MODEL], angles, qkn)[:, :P.D_MODEL]
    kp = C.head_prep(qkv[:, P.D_MODEL:2 * P.D_MODEL], angles, qkn)[:, :P.D_MODEL]
    o = C.attn(qp, kp, qkv[:, 2 * P.D_MODEL:])[:, :P.D_MODEL]
    h3 = adaln.gate_res(mod[2], C.linear(weights["o"], o), xf)
    y2 = C.norm(h3, g2, b2)
    gate, up = MC.deinterleave(C.linear(weights["gate_up"], y2), P.F_MODEL)  # (the deinterleave names are the a3 chain's)
    h = adaln.bf(C.situ(gate, up))  # (C.situ(hidden, gate): with the image's even = gate, this is the official situ)
    return adaln.gate_res(mod[5], C.linear(weights["down"], h), h3)


# ---- the real model: the full 42 blocks, small -----------------------------------------------------------------------

@pytest.mark.slow
def test_the_real_model_small_forward() -> None:
    """The official 42-block model with the checkpoint's bf16 tensors (torch CPU): a 2 x 2 latent patch and 8 text
    tokens -> (1, 128, 2, 2) finite (the shapes and the stack's math on real weights)."""
    path = _checkpoint()
    model = R.load_transformer(path)
    torch.manual_seed(0)
    hidden = torch.randn(1, 128, 2, 2).to(torch.bfloat16)
    text = torch.randn(1, 8, 4096).to(torch.bfloat16)
    with torch.no_grad():
        out = model(hidden, torch.tensor(0.5), text).sample
    assert out.shape == (1, 128, 2, 2) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    print(f"  real 42 blocks -> {tuple(out.shape)} {out.dtype}, |out| mean {float(out.abs().mean()):.4f}")


# ---- the real layer 0's segments and the 42-block walk (test_moss_real_chain.py) ----
T = MC.TOKENS
LAYERS = P.LAYERS
LAYER = "layers.0.proj."
BLOCK_NAMES = tuple(LAYER + n for n in ("q.weight", "k.weight", "v.weight", "o.weight", "ffn_up_gate.weight",
                                        "ffn_down.weight")) + tuple(LAYER.removesuffix("proj.") + n for n in
                                                                 ("norm1.weight", "norm2.weight", "q_norm.weight",
                                                                  "k_norm.weight"))
SYNTHETIC_SHA = "fdf566ff43baba14ad2f2bd9a4e3f2d74a6d858dca06425d8b540df0197f316b"  # (ab5dd05's seed-11 blob)


def _bf(x: np.ndarray) -> torch.Tensor:
    """A device buffer's values (float32, bf16-exact) as the torch block's operand."""
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(torch.bfloat16)


def _state(path: str) -> dict[str, torch.Tensor]:
    """Layer 0's block tensors (bf16), the video embedder's, and the step modulation's."""
    names = BLOCK_NAMES + ("video_embedder.weight", "video_embedder.bias", "time_embedding.0.weight",
                           "time_embedding.0.bias", "time_embedding.2.weight", "time_embedding.2.bias",
                           "shared_block_modulation.weight", "shared_block_modulation.bias")
    return R.read_checkpoint(path, names=names)


class _Reference:
    """The official torch block's segments on the device's own stream: the exact input the device's segment saw."""

    def __init__(self, state: dict[str, torch.Tensor], mod: np.ndarray) -> None:
        self.block = R._Block(P.D_MODEL, P.F_MODEL, 24).to(torch.bfloat16).eval()
        self.block.load_state_dict({n.removeprefix("layers.0."): t for n, t in state.items() if n in BLOCK_NAMES},
                                   strict=True)
        self.ve = torch.nn.Linear(P.PATCH_EMBED.K, P.D_MODEL, bias=True).to(torch.bfloat16)
        self.ve.load_state_dict({"weight": state["video_embedder.weight"], "bias": state["video_embedder.bias"]})
        self.rope = R._RoPE(P.D_MODEL // 24, 1e4)(2, 240, 32, torch.device("cpu")).to(torch.bfloat16)
        self.mod = torch.from_numpy(np.ascontiguousarray(mod.reshape(1, P.MOD_SLOTS, P.D_MODEL))).to(torch.bfloat16)

    def patch_embed(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.asarray(self.ve(_bf(x).reshape(-1, P.PATCH_EMBED.K).reshape(1, T, -1)).float().numpy()[0],
                              np.float32)

    def norm1(self, h1: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = self.block.norm1(_bf(h1).reshape(1, T, P.D_MODEL)) * (1 + self.mod[:, 1, None]) + self.mod[:, 0, None]
            return np.asarray(y.float().numpy()[0], np.float32)

    def qkv(self, h2: np.ndarray) -> np.ndarray:
        y = _bf(h2).reshape(1, T, P.D_MODEL)
        with torch.no_grad():
            return np.asarray(torch.cat([self.block.proj[n](y) for n in ("q", "k", "v")], -1).float().numpy()[0],
                              np.float32)

    def attention(self, q3: np.ndarray) -> np.ndarray:
        q3 = _bf(q3).reshape(1, T, 3 * P.D_MODEL)
        with torch.no_grad():
            q, k, v = q3.chunk(3, -1)
            q = self.block.q_norm(q.unflatten(-1, (24, -1))).flatten(2)
            k = self.block.k_norm(k.unflatten(-1, (24, -1))).flatten(2)
            o = R._attention(q, k, v, self.rope, 24)
            return np.asarray(o.float().numpy()[0], np.float32)

    def o(self, a: np.ndarray, h1: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            d = self.block.proj["o"](_bf(a).reshape(1, T, P.D_MODEL)) * self.mod[:, 2, None]
            return np.asarray((_bf(h1).reshape(1, T, P.D_MODEL) + d).float().numpy()[0], np.float32)

    def norm2(self, h3: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = self.block.norm2(_bf(h3).reshape(1, T, P.D_MODEL)) * (1 + self.mod[:, 4, None]) + self.mod[:, 3, None]
            return np.asarray(y.float().numpy()[0], np.float32)

    def gate_up(self, h4: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            hidden, gate = self.block.proj["ffn_up_gate"](_bf(h4).reshape(1, T, P.D_MODEL)).chunk(2, -1)
            return np.asarray(R._situ(hidden, gate).float().numpy()[0], np.float32)

    def down(self, gu: np.ndarray, h3: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            d = self.block.proj["ffn_down"](_bf(gu).reshape(1, T, P.F_MODEL)) * self.mod[:, 5, None]
            return np.asarray((_bf(h3).reshape(1, T, P.D_MODEL) + d).float().numpy()[0], np.float32)

    def block_out(self, h1: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.asarray(self.block(_bf(h1).reshape(1, T, P.D_MODEL), self.rope, self.mod)[0].float().numpy(),
                              np.float32)


def _chain_latents(seed: int = 11) -> np.ndarray:
    """The chain's synthetic latents (512 rows of the model's 128 latent channels)."""
    return np.random.default_rng(seed).normal(0, 1, (T, P.PATCH_EMBED.K)).astype(np.float32)


def _rows(buf: np.ndarray, cols: int) -> np.ndarray:
    return np.asarray(buf, np.float32).reshape(T, cols)


# ---- the mapping, the modulation and the untouched synthetic path (host: no NPU) --------------------------------------

@pytest.mark.slow
def test_the_real_weights_are_the_chain_s_model() -> None:
    """`moss_chain.real_weights` against the checkpoint: the five projections equal the vendored block's matrices, the
    four gammas by name, the video embedder's bias, and the step's modulation equal to the vendored model's own
    modules (the sinusoid, the time MLP with SiLU, `shared_block_modulation`; bf16 as the official forward's)."""
    path = _checkpoint()
    state = _state(path)
    model = MC.real_weights(path, 0, timestep=0.5)
    w = model["w"]
    matrices = R.block_matrices(state, 0)
    for name in ("patch_embed", "qkv", "o", "gate_up", "down"):
        assert w[name].shape == tuple(matrices[name].shape), name
        assert np.array_equal(w[name], matrices[name].float().numpy()), name
    for src, dst in (("layers.0.norm1.weight", "n1"), ("layers.0.norm2.weight", "n2"),
                     ("layers.0.q_norm.weight", "qkn"), ("layers.0.k_norm.weight", "knn")):
        assert np.array_equal(w[dst], state[src].float().numpy()), dst
    assert np.array_equal(model["bias"], state["video_embedder.bias"].float().numpy())
    assert not np.array_equal(w["qkn"], w["knn"])  # (the checkpoint's two gammas differ: the pair matters)

    with torch.device("meta"):
        time_mlp = torch.nn.Sequential(torch.nn.Linear(256, P.D_MODEL), torch.nn.SiLU(),
                                       torch.nn.Linear(P.D_MODEL, P.D_MODEL))
        shared = torch.nn.Linear(P.D_MODEL, P.MOD_SLOTS * P.D_MODEL)
    time_mlp.load_state_dict({f"0.{k}": state[f"time_embedding.0.{k}"] for k in ("weight", "bias")}
                             | {f"2.{k}": state[f"time_embedding.2.{k}"] for k in ("weight", "bias")}, assign=True)
    shared.load_state_dict({k: state[f"shared_block_modulation.{k}"] for k in ("weight", "bias")}, assign=True)
    freq = 10000 ** (-torch.arange(128, dtype=torch.float64) / 128)
    phase = torch.tensor([0.5], dtype=torch.float64)[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float().to(torch.bfloat16)
    with torch.no_grad():
        time_t = time_mlp(emb).float().to(torch.bfloat16)
        mod_t = shared(time_t).reshape(1, P.MOD_SLOTS, P.D_MODEL)
    delta = float(np.abs(model["mod"] - mod_t[0].float().numpy()).max())  # (fp32 accumulation order: sub-ULP)
    assert delta <= 1e-3, delta
    assert _cos(model["mod"], mod_t[0].float().numpy()) >= 0.99999
    print(f"  real_weights: five projections/norm gammas/bias equal the checkpoint, [q|k] distinct,"
          f" modulation max|delta| {delta:.2e} (|mod| mean {np.abs(model['mod']).mean():.3f})")


@pytest.mark.slow
def test_the_synthetic_default_path_is_unchanged() -> None:
    """The synthetic default path is untouched: `MossImage.pack`'s blob at seed 11 keeps ab5dd05's sha256 (the real
    loader and the chain's additions changed no byte), and its weights dict carries no bias."""
    _, blob = MC.pack(MC.weights(11)["w"])
    assert len(blob) == 130_940_928
    assert hashlib.sha256(blob).hexdigest() == SYNTHETIC_SHA
    assert "bias" not in MC.weights(11)
    print(f"  synthetic seed-11 image: {len(blob):,} B, sha256 {SYNTHETIC_SHA[:16]} (unchanged)")


# ---- layer 0 on the NPU: the seven segments + the chunk attention -----------------------------------------------

@pytest.mark.slow
def test_the_real_layer_zero_segments_and_the_chunk_attention() -> None:
    """The real layer-0 block on the device (chunk attention): each segment against the torch block on the device's
    own input stream (rel-L2 <= 2e-2, cos >= 0.999), the block's output against the block's own forward, then the
    segments' ms (dispatch and step, medians of five passes)."""
    path = _checkpoint()
    state = _state(path)
    model = MC.real_weights(path, 0, timestep=0.5)
    ref = _Reference(state, model["mod"])
    x = _chain_latents()

    chain = MC.Chain.from_checkpoint(path, 0, attention="chunk")
    dev = chain.run(x=MC.x_panels(x))
    h1 = _rows(dev["H1"], P.D_MODEL)
    h2 = MC.values(dev["H2"], P.D_MODEL)
    q3 = _rows(dev["Q3"], 3 * P.D_MODEL)
    q3b = MC.values(dev["Q3b"], P.D_MODEL)
    h3 = _rows(dev["H3"], P.D_MODEL)
    h4 = MC.values(dev["H4"], P.D_MODEL)
    gu = MC.values(dev["GU"], P.F_MODEL)
    h5 = _rows(dev["H5"], P.D_MODEL)

    print("\nB2: the real layer-0 segments (rel-L2 / cos against the torch block on the segment's own input)")
    _report("patch_embed", h1, ref.patch_embed(x))
    _report("norm1", h2, ref.norm1(h1))
    _report("qkv", q3, ref.qkv(h2))
    _report("attention", chain.o_rows, ref.attention(q3))
    _report("o", h3, ref.o(q3b, h1))
    _report("norm2", h4, ref.norm2(h3))
    _report("gate_up", gu, ref.gate_up(h4))
    _report("down", h5, ref.down(gu, h3))
    print("\nB2: the block's output (the whole torch block forward on the device's stream)")
    _report("block(out)", h5, ref.block_out(h1))
    assert np.isfinite(h5).all()

    timed = chain.run(x=MC.x_panels(x), timing=5)
    ms = timed["ms"]
    total = sum(ms[n]["step"] for n in chain.SEGMENTS)
    print("\nB2: the block's ms (median of five passes; dispatch: the ELF call, step: + hand-off + read-back)")
    for name in chain.SEGMENTS:
        print(f"  {name:12s} dispatch {ms[name]['dispatch']:8.3f} ms  step {ms[name]['step']:8.3f} ms")
    print(f"  {'total':12s} step {total:.3f} ms (8 dispatches; the attention {ms['attention']['step']:.3f} ms)")
    print(f"  ({LAYERS} blocks at this block: {LAYERS * total / 1e3:.3f} s per forward)")


# ---- the 42 blocks on the real weights -----------------------------------------------------------------------------

@pytest.mark.slow
def test_the_real_forty_two_layers_forward() -> None:
    """The 42 blocks with the checkpoint's own weights, the host only swapping each layer's image bytes and its four
    gammas (`Chain.set_layer`): one forward of a synthetic 512-token chunk, the stream finite, and the pass's total ms
    (the chain's own per-segment timers summed over the 42 passes; the host's weight swaps measured separately)."""
    path = _checkpoint()
    x = _chain_latents()
    chain = MC.Chain.from_checkpoint(path, 0, attention="chunk")

    def pass_ms(ch: MC.Chain) -> float:
        steps = [r[0] for runs in ch.ms.values() for r in runs] + [r[0] for r in ch.attn_ms]
        return float(sum(steps) * 1e3)

    out = chain.run(x=MC.x_panels(x), record=True)  # (layer 0's image was loaded with the build)
    total = pass_ms(chain)
    stream = _rows(out["H5"], P.D_MODEL)
    print("\nB2: the 42 real blocks' one forward (the pass's segments; the swap is the host's)")
    print(f"  layer  0: pass {total:7.3f} ms  |stream| max {np.abs(stream).max():7.3f}")
    assert np.isfinite(stream).all(), "layer 0's stream"
    loads = []
    for layer in range(1, LAYERS):
        t0 = time.perf_counter()
        chain.set_layer(layer, path)
        loads.append(time.perf_counter() - t0)
        out = chain.run(stream=stream, record=True)
        one = pass_ms(chain)
        total += one
        stream = _rows(out["H5"], P.D_MODEL)
        print(f"  layer {layer:2d}: pass {one:7.3f} ms, the swap {loads[-1] * 1e3:7.1f} ms,"
              f" |stream| max {np.abs(stream).max():7.3f}")
        assert np.isfinite(stream).all(), f"layer {layer}'s stream"
    print(f"  total: {total:.3f} ms over {LAYERS} passes ({total / LAYERS:.3f} ms a layer);"
          f" the host's 41 swaps {np.sum(loads) * 1e3:.0f} ms; out finite")


# ---- the sharded preload and its repoint (test_moss_preload.py) ----
TOKENS = 1088  # (the pipeline's joint chunk: 1024 video rows and 64 text rows)
VIDEO, TEXT = 1024, 64


@pytest.mark.slow
def test_the_sharded_preload_is_the_copy_path() -> None:
    """The sharded path against the chain's own W buffers: layers 15 / 16 / 17 bit-identical (their offsets straddle
    the 4 GB boundaries of the BOs' addresses), the 42 blocks' walk finite, and the swap's cost."""
    path = _checkpoint()
    chain = MC.Chain(TOKENS, attention="chunk", model=MC.real_weights(path, 0, 0.5), image=MI.from_file(path, 0))
    chain.valid = VIDEO + 24
    chain.angles = ST.joint_angles(512, 512, 24, TOKENS)
    x128 = np.zeros((TOKENS, P.PATCH_EMBED.K), np.float32)
    x128[:VIDEO] = np.random.default_rng(7).normal(0, 1, (VIDEO, P.PATCH_EMBED.K))
    h1 = chain.embed(MC.x_panels(x128))
    h1[VIDEO:] = 0.0
    ref: dict[int, np.ndarray] = {}
    copies: dict[int, float] = {}
    for layer in (15, 16, 17):
        t0 = time.perf_counter()
        chain.load_layer(layer, path)
        copies[layer] = time.perf_counter() - t0
        ref[layer] = np.asarray(chain._pass(None, stream=h1)["H5"], np.float32).copy()
        assert np.isfinite(ref[layer]).all()
    pre = chain.preload_sharded(path)
    print(f"\n  preload: {pre.bytes / 2**30:.2f} GiB in {len(pre.bos)} BOs, {pre.table()}")
    swaps, cos = [], {}
    for layer in (15, 16, 17):
        t0 = time.perf_counter()
        chain.load_layer(layer)
        swaps.append(time.perf_counter() - t0)
        got = np.asarray(chain._pass(None, stream=h1)["H5"], np.float32)
        cos[layer] = _cos(got, ref[layer])
        print(f"  layer {layer}: copy {copies[layer] * 1e3:.0f} ms -> swap {swaps[-1] * 1e6:.0f} us, "
              f"|H5| {np.abs(got).mean():.4f}, cos {cos[layer]:.7f}, equal {np.array_equal(got, ref[layer])}")
        assert np.array_equal(got, ref[layer]), layer
    # (the 42-block walk: finite through the layers whose images the BOs hold)
    stream = h1
    t0 = time.perf_counter()
    for layer in range(P.LAYERS):
        chain.load_layer(layer)
        stream = np.asarray(chain._pass(None, stream=stream)["H5"], np.float32).reshape(TOKENS, P.D_MODEL)
    walk = time.perf_counter() - t0
    assert np.isfinite(stream).all()
    swaps_all = 0.0
    t0 = time.perf_counter()
    for layer in range(1, P.LAYERS):
        chain.load_layer(layer)
    swaps_all = time.perf_counter() - t0
    print(f"  42 layers @ {TOKENS} tokens: {walk * 1e3:.0f} ms ({walk * 1e3 / P.LAYERS:.1f} ms a block, the swaps in "
          f"{(swaps_all + walk) * 1e3:.0f} ms); 41 swaps {swaps_all * 1e3:.1f} ms ({swaps_all * 1e6 / 41:.0f} us a "
          f"layer) against the copy path's {np.median(list(copies.values())) * 1e3:.0f} ms")


# ---- the 42 layers one ``moss_block`` dispatch each (test_moss_m2_walk.py) ----
TOKENS = 1088  # (the pipeline's joint chunk: 1024 video rows and 64 text rows)
VIDEO, TEXT = 1024, 64


@pytest.mark.slow
def test_the_42_layers_one_dispatch_each() -> None:
    """The block's 42 dispatches against the chain's 42 passes: ``H5`` per layer, the walk's ms, the block's ms."""
    path = _checkpoint()
    chain = MC.Chain(TOKENS, attention="chunk", model=MC.real_weights(path, 0, 0.5), image=MI.from_file(path, 0))
    chain.valid = VIDEO + 24
    chain.angles = ST.joint_angles(512, 512, 24, TOKENS)
    x128 = np.zeros((TOKENS, P.PATCH_EMBED.K), np.float32)
    x128[:VIDEO] = np.random.default_rng(7).normal(0, 1, (VIDEO, P.PATCH_EMBED.K))
    stream = chain.embed(MC.x_panels(x128))
    stream[VIDEO:] = 0.0
    t0 = time.perf_counter()
    pre = chain.preload_sharded(path)
    t_pre = time.perf_counter() - t0
    print(f"\n  preload {pre.bytes / 2**30:.2f} GiB in {t_pre:.1f} s: {pre.table()}")
    blk = MB.Block(TOKENS, model=MC.real_weights(path, 0, 0.5), image=MI.from_file(path, 0))
    blk.use_sharded(pre)
    blk.set_branch(chain.valid, chain.angles)
    blk.write_stream(stream)

    block_ms, chain_ms, swaps, worst = [], [], [], 0.0
    for layer in range(P.LAYERS):
        t0 = time.perf_counter()
        chain.load_layer(layer)
        swaps.append(time.perf_counter() - t0)
        chain.ms = {}
        t1 = time.perf_counter()
        ref = np.asarray(chain._pass(None, stream=stream)["H5"], np.float32).reshape(TOKENS, P.D_MODEL)
        chain_ms.append(time.perf_counter() - t1)
        blk.ms = []
        blk.run_layer(layer, timing=True)
        got = np.asarray(blk.read_h5(), np.float32).reshape(TOKENS, P.D_MODEL)
        block_ms.append(blk.ms[0])
        d = float(np.max(np.abs(ref - got)))
        worst = max(worst, d)
        if d:
            print(f"  layer {layer}: max|d| {d:.3e}, cos {_cos(ref, got):.7f}")
        stream = np.asarray(got, np.float32)
    print(f"  42 layers @ {TOKENS} tokens: block {sum(block_ms) * 1e3:.0f} ms "
          f"({np.median(block_ms) * 1e3:.2f} ms a layer) | chain {sum(chain_ms) * 1e3:.0f} ms "
          f"({np.median(chain_ms) * 1e3:.2f} ms a layer, its steps: the segments' dispatch + the host) | "
          f"swap {np.median(swaps) * 1e6:.0f} us a layer")
    print(f"  worst per-layer |H5| difference {worst:.3e}; H5 |max| {np.abs(stream).max():.3f} "
          f"finite {bool(np.isfinite(stream).all())}")
    assert worst == 0.0, worst  # (or cos >= 0.9999: the same bytes are expected)


# ---- the block's seven segments with the decode attention (test_moss_c.py) ----
T = MC.TOKENS
LAYERS = 42  # (MOSS-Image's DiT depth, a3-3's projection)


def _host_block(chain: MC.Chain, h1: np.ndarray, g: Callable[[int], np.ndarray]) -> dict[str, np.ndarray]:
    """a3-2 / a3-1's host chain on a residual stream ``h1``: `dit_chain`'s arithmetic segment by segment, the attention
    the host's (the operator's own reference: the per-head norm of the 128, the DiT's rotate-half, softmax over bfp16
    operands)."""
    w = chain.model["w"]
    y1 = C.norm(h1, g(1), g(0))
    qkv = C.linear(w["qkv"], y1)
    q3b = chain.attention(np.asarray(qkv, np.float32))
    h3 = adaln.gate_res(g(2), C.linear(w["o"], q3b), h1)
    y2 = C.norm(h3, g(4), g(3))
    gu = C.linear(w["gate_up"], y2)
    gate, up = MC.deinterleave(gu, P.F_MODEL)
    h = adaln.bf(C.situ(gate, up))
    out = adaln.gate_res(g(5), C.linear(w["down"], h), h3)
    return {"H1": h1, "norm1": y1, "qkv": qkv, "Q3b": q3b, "o": h3, "norm2": y2, "gate_up": h, "out": out}


def _host_latents(chain: MC.Chain, x: np.ndarray | None = None) -> np.ndarray:
    """The patch embed's A as the host chain reads it: the latents' 128 channels in the kc chunk's front, zero after."""
    out = np.zeros((T, MC.KC), np.float32)
    out[:, :128] = chain.model["x128"] if x is None else x
    return out


def _host_chain(chain: MC.Chain, x: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The whole host chain from the latents: the patch embed, then `_host_block`."""
    w = chain.model["w"]
    h1 = C.linear(np.pad(w["patch_embed"], [(0, 0), (0, MC.KC - P.PATCH_EMBED.K)]), _host_latents(chain, x))
    return _host_block(chain, h1, lambda row: np.asarray(chain.side[row, :P.D_MODEL], np.float32))


@pytest.mark.slow
def test_the_block_s_segments_and_attn() -> None:
    """Dispatch the block (the device attention included), check each against `dit_chain` on the device's own input,
    then the block's output against the host chain; time every segment."""
    chain = MC.Chain()
    dev = chain.run()
    w, side = chain.model["w"], chain.side
    g = lambda row: np.asarray(side[row, :P.D_MODEL], np.float32)
    rows = lambda buf, cols: np.asarray(dev[buf], np.float32).reshape(T, cols)
    h1 = rows("H1", P.D_MODEL)
    h2 = MC.values(dev["H2"], P.D_MODEL)
    q3 = rows("Q3", 3 * P.D_MODEL)
    q3b = MC.values(dev["Q3b"], P.D_MODEL)
    h3 = rows("H3", P.D_MODEL)
    h4 = MC.values(dev["H4"], P.D_MODEL)
    gu = MC.values(dev["GU"], P.F_MODEL)
    h5 = rows("H5", P.D_MODEL)

    print("\nC: the segments (one dispatch each; rel-L2 / cos against dit_chain on the segment's own input)")
    rels = {}
    rels["patch_embed"] = _report("patch_embed", h1, C.linear(np.pad(w["patch_embed"], [(0, 0), (0, MC.KC
                                                                                           - P.PATCH_EMBED.K)]),
                                                             _host_latents(chain)))
    rels["norm1"] = _report("norm1", h2, C.norm(h1, g(1), g(0)))
    rels["qkv"] = _report("qkv", q3, C.linear(w["qkv"], h2))
    rels["attention"] = _report("attention", chain.o_rows, chain.attention(np.asarray(q3, np.float32)))
    rels["o"] = _report("o", h3, adaln.gate_res(g(2), C.linear(w["o"], q3b), h1))
    rels["norm2"] = _report("norm2", h4, C.norm(h3, g(4), g(3)))
    gu_ref = C.linear(w["gate_up"], h4)
    gate, up = MC.deinterleave(gu_ref, P.F_MODEL)
    rels["gate_up"] = _report("gate_up", gu, adaln.bf(C.situ(gate, up)))
    rels["down"] = _report("down", h5, adaln.gate_res(g(5), C.linear(w["down"], gu), h3))

    print("\nC: the block's output (the down plus its residual, the whole host chain from the same latents)")
    ref = _host_chain(chain)
    rels["block"] = _report("block(out)", h5, ref["out"])
    cos_out = _cos(h5, ref["out"])
    assert cos_out >= 0.999, cos_out

    timed = chain.run(timing=5)
    ms = timed["ms"]
    total_step = sum(ms[n]["step"] for n in chain.SEGMENTS)
    total_dispatch = sum(ms[n]["dispatch"] for n in chain.SEGMENTS)
    print("\nC: the segments' ms (median of five passes; dispatch: the ELF call, step: + hand-off + read-back)")
    for name in chain.SEGMENTS:
        print(f"  {name:12s} dispatch {ms[name]['dispatch']:.3f} ms  step {ms[name]['step']:.3f} ms")
    print(f"  {'total':12s} dispatch {total_dispatch:.3f} ms  step {total_step:.3f} ms"
          f"  (8 dispatches; the attention's step is its 128 passes)")
    attn = ms["attention"]["step"]
    print(f"\nC: a3-3's projection at this block ({LAYERS} blocks, attention {attn:.1f} ms of {total_step:.1f} ms):"
          f" {LAYERS} * {total_step:.1f} = {LAYERS * total_step / 1e3:.3f} s per forward"
          f" (attention {LAYERS * attn / 1e3:.3f} s of it)")


@pytest.mark.slow
def test_two_blocks_chained() -> None:
    """a3-2: the second block on the first's output plus the step's position / time embedding, against the host chain
    run twice; the cos / ms of the deeper pass."""
    chain = MC.Chain()
    rng = np.random.default_rng(23)
    emb = adaln.bf(rng.normal(0, 0.5, (T, P.D_MODEL)))  # (the step's position / time embedding, synthetic)
    g = lambda row: np.asarray(chain.side[row, :P.D_MODEL], np.float32)

    first = chain.run()
    stream = np.asarray(first["H5"], np.float32).reshape(T, P.D_MODEL) + emb
    second = chain.run(stream=stream, timing=5)

    ref1 = _host_chain(chain)
    ref2 = _host_block(chain, adaln.bf(ref1["out"] + emb), g)
    print("\nC: a3-2 (two blocks: the second's input = the first's output + the step's embedding)")
    _report("block1", np.asarray(first["H5"], np.float32).reshape(T, P.D_MODEL), ref1["out"])
    _report("block2", np.asarray(second["H5"], np.float32).reshape(T, P.D_MODEL), ref2["out"])

    ms = second["ms"]
    one = sum(ms[n]["step"] for n in chain.SEGMENTS if n in ms)
    attn = ms["attention"]["step"]
    print(f"  the second block's step: {one:.3f} ms over {len(ms)} dispatches (the patch embed is skipped: the stream;"
          f" the attention {attn:.1f} ms of it)")
    print(f"  a3-3 ({LAYERS} blocks) at this block: {LAYERS * one / 1e3:.3f} s per forward")


# ---- the attention's chunk form against the decode form (test_moss_a3.py) ----
T = MC.TOKENS
LAYERS = 42  # (MOSS-Image's DiT depth, a3-3's projection)


def _synthetic_attn(seed: int = 11) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The chunk's qkv rows (bf16, the qkv GEMM's C), the heads' norm weight and the tokens' angles."""
    rng = np.random.default_rng(seed)
    angles = adaln.rope_angles(2, 240, 32)
    qkn = (1 + rng.normal(0, 0.1, CA.HD)).astype(np.float32)
    q3 = np.asarray(np.asarray(rng.normal(0, 0.5, (T, 3 * CA.DM)), np.float32), bfloat16).astype(np.float32)
    return q3, qkn, angles


@pytest.mark.slow
def test_the_attention_s_two_forms() -> None:
    """The chunk form against `dit_chain` of the same qkv rows, then the two forms' ms in one session (the decode form's
    step first: the cache's build and 128 passes; the chunk's: one dispatch of the prep and three attentions)."""
    q3, qkn, angles = _synthetic_attn()
    want = CA.ref(q3, qkn, angles)

    chunk = CA.ChunkAttention(T)
    r = chunk.run(q3, qkn, angles)
    rel = _report("chunk", r["o"], want)

    dec = MA.BlockAttention(T)
    dec.cache(q3[:, CA.DM:2 * CA.DM], q3[:, 2 * CA.DM:], qkn, angles)
    rd = dec.run(q3, qkn, angles)
    _report("decode", rd["o"], want)
    print(f"  (the chunk's o is within {rel:.3e} of the host's attention of the same rows)")

    steps_c, steps_d, disp_c = [], [], []
    for _ in range(5):
        rc = chunk.run(q3, qkn, angles, timing=1)
        steps_c.append(rc["step_ms"])
        disp_c.append(rc["ms"])
        t = time.perf_counter()
        dec.cache(q3[:, CA.DM:2 * CA.DM], q3[:, 2 * CA.DM:], qkn, angles)
        dec.run(q3, qkn, angles)
        steps_d.append((time.perf_counter() - t) * 1e3)
    print("\nthe attention's ms (median of five; step: hand-off + dispatches + read-back)")
    print(f"  decode form: step {np.median(steps_d):8.1f} ms (the cache's build + {rd['passes']} passes)")
    print(f"  chunk form : step {np.median(steps_c):8.1f} ms of which the one dispatch {np.median(disp_c):.3f} ms")
    print(f"  the attention is {np.median(steps_d) / np.median(steps_c):.0f}x the chunk form's")
    assert np.median(steps_c) < np.median(steps_d)


@pytest.mark.slow
def test_the_block_with_the_chunk_attention() -> None:
    """a3-1's block with the chunk attention: every segment against `dit_chain` on its own input, the block's output
    against the whole host chain, then the segments' ms — the decode form's block and the chunk's in one session."""

    chain = MC.Chain(attention="chunk")
    dev = chain.run()
    w, side = chain.model["w"], chain.side
    g = lambda row: np.asarray(side[row, :P.D_MODEL], np.float32)
    rows = lambda buf, cols: np.asarray(dev[buf], np.float32).reshape(T, cols)
    h1 = rows("H1", P.D_MODEL)
    h2 = MC.values(dev["H2"], P.D_MODEL)
    q3 = rows("Q3", 3 * P.D_MODEL)
    q3b = MC.values(dev["Q3b"], P.D_MODEL)
    h3 = rows("H3", P.D_MODEL)
    h4 = MC.values(dev["H4"], P.D_MODEL)
    gu = MC.values(dev["GU"], P.F_MODEL)
    h5 = rows("H5", P.D_MODEL)

    print("\nthe block's segments with the chunk attention (rel-L2 / cos against dit_chain on the segment's own input)")
    x = np.zeros((T, MC.KC), np.float32)
    x[:, :128] = chain.model["x128"]
    _report("patch_embed", h1, C.linear(np.pad(w["patch_embed"], [(0, 0), (0, MC.KC - P.PATCH_EMBED.K)]), x))
    _report("norm1", h2, C.norm(h1, g(1), g(0)))
    _report("qkv", q3, C.linear(w["qkv"], h2))
    _report("attention", chain.o_rows, chain.attention(np.asarray(q3, np.float32)))
    _report("o", h3, adaln.gate_res(g(2), C.linear(w["o"], q3b), h1))
    _report("norm2", h4, C.norm(h3, g(4), g(3)))
    gu_ref = C.linear(w["gate_up"], h4)
    gate, up = MC.deinterleave(gu_ref, P.F_MODEL)
    _report("gate_up", gu, adaln.bf(C.situ(gate, up)))
    _report("down", h5, adaln.gate_res(g(5), C.linear(w["down"], gu), h3))

    ref = _host_chain(chain)
    _report("block(out)", h5, ref["out"])
    cos_out = _cos(h5, ref["out"])
    print(f"  cos {cos_out:.6f}")

    timed = chain.run(timing=5)
    ms = timed["ms"]
    total = sum(ms[n]["step"] for n in chain.SEGMENTS)
    attn = ms["attention"]["step"]
    print("\nthe block's ms (median of five passes; the dispatch: the ELF call)")
    for name in chain.SEGMENTS:
        print(f"  {name:12s} dispatch {ms[name]['dispatch']:8.3f} ms  step {ms[name]['step']:8.3f} ms")
    print(f"  {'total':12s} step {total:.3f} ms (8 dispatches + the attention); the attention {attn:.3f} ms"
          f" ({100 * attn / total:.0f}% of it)")
    print(f"  a3-3 at this block ({LAYERS} blocks): {LAYERS * total / 1e3:.3f} s per forward (attention"
          f" {LAYERS * attn / 1e3:.3f} s of it)")

    # the decode form's block, the same session (the chunk's chain first: its contexts released for the second's)
    del chain
    gc.collect()
    dec = MC.Chain(attention="decode")
    dec.run()
    dt = dec.run(timing=5)["ms"]
    dtotal = sum(dt[n]["step"] for n in dec.SEGMENTS)
    dattn = dt["attention"]["step"]
    print("\nA/B in one session (the decode form's block first, then the chunk form's)")
    print(f"  decode: block step {dtotal:8.1f} ms, the attention {dattn:8.1f} ms ({100 * dattn / dtotal:.0f}%)")
    print(f"  chunk : block step {total:8.3f} ms, the attention {attn:8.3f} ms ({100 * attn / total:.0f}%)")
    print(f"  the block {dtotal / total:.1f}x faster; a3-3 {LAYERS * dtotal / 1e3:.2f} s -> {LAYERS * total / 1e3:.2f} s"
          f" per forward")
    assert cos_out >= 0.999
    assert total < dtotal


# ---- the CFG merge: two branches in one chunk (test_moss_cfg.py) ----
CFG_VIDEO, CFG_TEXT = 1024, 64
CFG_CHUNK = CFG_VIDEO + CFG_TEXT
H, W = 512, 512
PANELS = {"H2": P.D_MODEL, "A": P.D_MODEL, "H4": P.D_MODEL, "GU": P.F_MODEL}  # (bfp16 panels: their value grid's cols)


@pytest.mark.slow
def test_the_merged_block_s_one_dispatch_a_layer() -> None:
    """The two-branch block's whole-block dispatch (H1 .. H5) against the one-branch block's, one branch at a time.

    Both blocks run the layer's own image (the checkpoint's layer 0): the merged chunk's rows are the video rows twice
    and the text rows zero (their value enters through ``write_stream`` in the pipeline; here the branches differ in
    their real row counts, so their SEG key windows and their cos / sin rows differ)."""
    path = _checkpoint()
    model, image = MC.real_weights(path, 0, 0.5), MI.from_file(path, 0)
    one = MB.Block(CFG_CHUNK, model=model, image=image)
    two = MB.Block(2 * CFG_CHUNK, model=model, image=image, branches=2)
    one.set_step(model["mod"])
    two.set_step(model["mod"])

    x = np.random.default_rng(7).normal(0, 1, (CFG_VIDEO, P.PATCH_EMBED.K)).astype(np.float32)  # (the frame's rows: both)
    valids = (CFG_VIDEO + 24, CFG_VIDEO + 8)  # (the branches' real rows differ: their SEG windows and their cos / sin rows)
    angles = [ST.joint_angles(H, W, v - CFG_VIDEO, CFG_CHUNK) for v in valids]
    x128 = np.zeros((CFG_CHUNK, P.PATCH_EMBED.K), np.float32)
    x128[:CFG_VIDEO] = x
    xx = np.zeros((2 * CFG_CHUNK, P.PATCH_EMBED.K), np.float32)
    xx[:CFG_VIDEO] = x
    xx[CFG_CHUNK:CFG_CHUNK + CFG_VIDEO] = x

    merged = None
    for b in range(2):
        one.set_branch(valids[b], angles[b])
        ref = one.run(x=MC.x_panels(x128))
        if b == 0:
            two.set_chunk(valids, np.concatenate(angles))
            merged = two.run(x=MC.x_panels(xx), timing=1)
        worst = 0.0
        for name in MB.Block.OUTPUTS:  # (the row buffers as they are, the panel ones back to the rows they carry)
            if name in PANELS:
                cols = PANELS[name]
                a = np.asarray(MC.values(np.asarray(ref[name]), cols, CFG_CHUNK), np.float32)
                panels = np.asarray(merged[name])
                step = panels.size // 2  # (a branch's panel elements: 9 bits a value, not a row)
                got = np.asarray(MC.values(panels[b * step:(b + 1) * step], cols, CFG_CHUNK), np.float32)
            else:
                a = np.asarray(ref[name], np.float32)
                got = np.asarray(merged[name], np.float32)[b * a.size:(b + 1) * a.size]
            d = float(np.abs(a - got).max())
            worst = max(worst, d)
            print(f"  branch {b} {name:4s}: max|d| {d:.3e} cos {_cos(a, got):.7f}")
            assert d == 0.0, (b, name, d)
        print(f"  branch {b}: worst max|d| {worst:.3e}")
    assert np.isfinite(np.asarray(merged["H5"], np.float32)).all()
    print(f"  the two-branch block's one dispatch: {merged['ms']:.2f} ms (a layer's whole block)")


# ---- the 1024 x 1024 attention's parts (test_moss_attn_1024.py) ----
T_1024, VIDEO_1024, TEXT_1024 = 4160, 4096, 64  # (1024 x 1024: (1024 / 16) ** 2 video rows, the text's padded to 64)
PARTS_1024 = CA.parts(T_1024, VIDEO_1024)  # (the chunk's parts: 2048, 2048, the text's 64 -- the prep's ceiling)


def _synthetic_chunk(seed: int = 11, tokens: int = T_1024, video: int = VIDEO_1024, text: int = TEXT_1024) -> tuple[np.ndarray, np.ndarray]:
    """The chunk's qkv rows (bf16, the qkv GEMM's C), the heads' [q | k] norm weights and the rows' angles."""
    rng = np.random.default_rng(seed)
    angles = ST.joint_angles(64, 64, text, tokens)
    assert len(angles) == tokens
    qkn = np.stack([(1 + rng.normal(0, 0.1, CA.HD)), (1 + rng.normal(0, 0.1, CA.HD))]).astype(np.float32)
    q3 = np.asarray(np.asarray(rng.normal(0, 0.5, (tokens, 3 * CA.DM)), np.float32), bfloat16).astype(np.float32)
    return q3, qkn, angles


class Chunk:
    """The chunk's attention through a ``Library`` (one ELF, a piece a prep chunk or a part's three attentions)."""

    def __init__(self, tokens: int = T_1024, parts: tuple[int, ...] = PARTS_1024) -> None:

        self.tokens = tokens
        self.ca = CA.ChunkAttention(tokens, parts=parts)
        self.lib = Library(f"moss_attn_1024_{tokens}", self.ca.ops)
        t0 = time.perf_counter()
        self.lib.compile()
        self.compile_s = time.perf_counter() - t0
        self.lib.load()
        dev = self.lib.device
        self.b = {n: artlite.empty((max(nb // 2, 1),), dtype=bfloat16, device=dev)
                  for n, nb in self.ca.sizes().items()}
        self.items = self.lib.items(self.ca.items(), self.b)
        self.ms: list[float] = []

    def _write(self, name: str, data: np.ndarray, *, raw: bool = False) -> None:
        a = np.ascontiguousarray(data)
        if not raw and a.dtype not in (np.uint8, bfloat16):
            a = a.astype(bfloat16)
        a = a.view(np.uint8)
        self.b[name]._raw.map()[:a.size] = a.reshape(-1)
        self.b[name]._raw.sync_to_device()

    def _read(self, name: str) -> np.ndarray:
        self.b[name]._raw.sync_from_device()
        return self.b[name]._raw.map().view(bfloat16)[:self.b[name].numel()].copy()

    def run(self, q3: np.ndarray, q_norm: np.ndarray, angles: np.ndarray, valid: int | None = None, *,
            timing: int = 0) -> dict:
        """The chunk's attention, dispatching the library's pieces (``parts``' prep chunks, then their attentions)."""
        valid = self.tokens if valid is None else int(valid)
        q = np.asarray(q3, np.float32).reshape(self.tokens, 3 * CA.DM)
        q3b = np.ascontiguousarray(q.astype(bfloat16))
        self._write("G", q3b)
        self._write("CS", CA.cs_rows(np.asarray(angles, np.float32)), raw=True)
        nw = np.zeros(self.ca.prep.nw_bytes(CA.HD) // 4, np.float32)
        qg, kg = MA.norm_pair(q_norm)
        nw[:CA.HD] = qg.reshape(-1)
        nw[CA.HD:2 * CA.HD] = kg.reshape(-1)
        self._write("NW", nw, raw=True)
        self._write("SEG", self.ca.seg(valid), raw=True)
        self.lib.set_params(self.ca.params(valid))
        bufs = [b._raw for b in self.b.values()]
        self.ms = []
        for k in range(1 + timing):
            t0 = time.perf_counter()
            dispatches = self.lib.run(self.items, splits=self.ca.splits, bufs=bufs)
            if k:
                self.ms.append((time.perf_counter() - t0, dispatches))
        a = np.ascontiguousarray(self._read("A")[:self.ca.n_a])
        o = np.asarray(bfp16.from_panels(a, self.tokens, CA.DM), np.float32).reshape(self.tokens, CA.DM)
        out = {"o": o, "a": a, "dispatches": self.ca.splits[-1] if self.ca.splits else 0}
        if self.ms:
            out["ms"] = float(np.median([m[0] for m in self.ms]) * 1e3)
            out["dispatches"] = int(self.ms[0][1])
        return out


@pytest.mark.slow
def test_a_small_two_part_chunk_matches_the_host() -> None:
    """The mechanism at 128 rows (two parts of 64): the slab offsets, the two preps' cache groups and the attentions'
    keys before the 1024 x 1024 sizes."""
    tokens, parts = 128, (64, 64)
    q3, qkn, angles = _synthetic_chunk(tokens=tokens, video=64, text=64)
    want = CA.ref(q3, qkn, angles, tokens)
    ch = Chunk(tokens, parts)
    r = ch.run(q3, qkn, angles, timing=1)
    _report("128 two", r["o"], want)
    print(f"  {r['dispatches']} dispatches; {r['ms']:.3f} ms")


@pytest.mark.slow
def test_the_two_part_chunk_matches_the_host() -> None:
    """The 4160-row chunk (the parts ``parts(4160, 4096)``) against `dit_chain` of the same qkv rows; its ms, and single
    chunk 4096's and 1088's (512 x 512) in the same session for the key count's price."""
    q3, qkn, angles = _synthetic_chunk()
    want = CA.ref(q3, qkn, angles, T_1024)

    two = Chunk(T_1024, PARTS_1024)
    r2 = two.run(q3, qkn, angles, timing=3)
    _report("two-part", r2["o"], want)
    print(f"  compiled {two.compile_s:.1f}s; {r2['dispatches']} dispatches; {r2['ms']:.3f} ms a chunk")

    one = Chunk(4096, CA.parts(4096, 4096))
    q4, kn4, ang4 = _synthetic_chunk(tokens=4096, text=0)
    want4 = CA.ref(q4, kn4, ang4, 4096)
    r1 = one.run(q4, kn4, ang4, timing=3)
    _report("4096", r1["o"], want4)
    print(f"  compiled {one.compile_s:.1f}s; {r1['dispatches']} dispatches; {r1['ms']:.3f} ms a chunk")

    small = Chunk(1088, (1088,))
    q5, kn5, ang5 = _synthetic_chunk(tokens=1088, video=1024, text=64)
    want5 = CA.ref(q5, kn5, ang5, 1088)
    r5 = small.run(q5, kn5, ang5, timing=3)
    _report("1088", r5["o"], want5)
    print(f"  compiled {small.compile_s:.1f}s; {r5['dispatches']} dispatches; {r5['ms']:.3f} ms a chunk")
    print(f"  (the block's attention at 1024 x 1024: the parts {CA.parts(T_1024, VIDEO_1024)}; a prep a part)")
