"""The DiT block's seven segments on the NPU: one ``FusedOperator`` a segment, chained host-side (`moss_driver.chain`).

The shapes are `moss_plan`'s and the image's: the projections' BFP16 tiles (8 rows, 9/16-packed, 8 columns), 512
tokens, the norms the prefill overlay's replay design with the AdaLN shift, the o's and the down's gate the GEMM's
``gate`` epilogue (C := bf16(C * gate), its 4th argument), the gate up's SiTU the ``act="situ"`` epilogue writing the
down's A as bfp16 panels directly. The attention is not a segment: its C enters as the o's A (the prefill
``AttnOperator``'s port); the host's fallback here computes it from the chain's own qkv (`dit_chain`'s interface: the
per-head norm of the 128, the DiT's rotate-half, softmax over bfp16 operands).

The attention is the eighth dispatch: the block's MHA-24 at the qkv segment's rows, writing the o's A, so it sits
between ``qkv`` and ``o`` and its own ms are the chain's (``attention``). Two forms: the decode design driven past the
chunk's cache (`moss_attn.BlockAttention`: 128 passes of 4 rows, the default) and the prefill form
(`moss_attn_chunk.ChunkAttention`: one dispatch of the prep and three attentions, 8 passes of 64 queries;
``Chain(attention="chunk")``, the chain's form for the joint chunk). The host's arithmetic (`attention`) stays as the
reference the tests judge the device by. The residual adds are the host's (``adaln.gate_res``'s arithmetic, one bf16
rounding), because the GEMMs' gate multiplies only.

The default weights are synthetic (the checkpoint's are `real_weights`' path below): random bf16 tensors at the
image's (padded) shapes packed by `moss_image.MossImage.pack` — the model's byte layout, so the offsets, tiles and
GEMM walks are the model's. The gate up's image interleaves the model's gate and up rows in 8-row blocks ([8 gate | 8 up] a SiLU group's
tile pair): `gate_up_weights` builds that, `deinterleave` maps the GEMM's 2 F output rows back to the model's halves.

The real weights are the same image (``moss_weights``: the checkpoint's tensors packed by the native packer):
`real_weights` reads a layer's five projections, its two norms' gammas, its *distinct* q / k per-head gammas (the checkpoint's `q_norm` and `k_norm` differ, and the
prefill prep's NW object carries both as its [q | k] halves), the video embedder's one bias and the step's modulation
(the checkpoint's time MLP -> `shared_block_modulation`). The bias is the host's: the block's GEMMs have none (the
official model's four `proj` Linears are bias-free), while `video_embedder` is a Linear *with* one — its add is one
bf16 rounding of the patch embed's C, where the official block's residual stream starts. `Chain.from_checkpoint`
builds the block on them; `set_layer` swaps a layer's weights in place for the 42-block walk, the patch embed (the
model's shared `video_embedder`) staying.
"""

import time
from collections.abc import Iterable

import numpy as np
from ml_dtypes import bfloat16 as mlbf

from artlite import parallel_compile
from artlite.gemm.gemm_q import GemmQOperator
from artlite.operators import bfp16
from artlite.operators.fused.operator import FusedOperator
from artlite.prefill.norm.prefill_norm import PrefillNormOperator
from artlite.vision import adaln

from . import moss_attn as MA
from . import moss_attn_chunk as Ca
from . import moss_image as MI
from . import moss_plan as P
from . import moss_weights as MW

TOKENS = 512  # (the chain's tokens: the compile tests' M, a multiple of nrows * 16)
KC = P.KC
TILE_BYTES = MI.TILE_BYTES
EPS = 1e-6


# ---- the operators --------------------------------------------------------------------------------------------------

def _col_bytes(rows_per_col: int, K: int) -> int:
    """A column's weight bytes: its row tiles (8 rows), each its K chunks' tiles."""
    return (rows_per_col // P.ROWT) * (-(-K // KC)) * TILE_BYTES


# (a forced token chunk (`moss_block.Block(chunk=)`): the tokens per core row (m = chunk / nrows) and, per
# projection, the pass width (8-row tiles: n = 8 tiles) and the C FIFO's memtile depth. The m's are the largest whose
# A strips stay resident in the memtile (``dataflow.a_res``: m * K * 9 / 8 <= 448 KB and <= the memtile's rest) next
# to the column's B and C objects; ``c_l2`` 1 single-buffers C where the 432-486 KB strip needs the last 32 KB.
# 448: 10 weight reads at 4480 rows (4160 -> 4480, 320 pad rows), every GEMM n 64 and its L1 layout pinned: the
# shipped default (`moss_block.CHUNK`); 256 (no plan: m 64) is the baseline of the A/B.
# 384: 3 reads at 1088's 1152 rows (64 pad rows): the same, at 11 reads when 4160 rows are padded to 4224.
# 512: 9 reads at 4608 rows, but at n 64 the 432 KB strips need C single-buffered *and* 6 KB more than the memtile
# (526 336 B vs 524 288); n 32 (qkv / o, passes 36 / 12) is what fits -- measured slower than 448 (unpinned gate up,
# 256 more pad rows), so 512 is kept as the chunk-count floor's experiment, not the recommendation.)
CHUNK_PLANS = {
    384: {"m": 96},
    448: {"m": 112, "c_l2": {"qkv": 1, "o": 1, "gate_up": 1, "down": 1}},
    512: {"m": 128, "tiles": {"qkv": 4, "o": 4}, "c_l2": {"qkv": 1, "o": 1}},
}


def chunk_plan(chunk: int) -> dict[str, object]:
    """The GEMM keyword arguments of a forced token chunk ({}: the L1-chosen m, the default path)."""
    return dict(CHUNK_PLANS.get(chunk, {}))


def _gemm(K: int, N: int, rows_per_col: int, passes: int, out_step: int, out_base: int, *, tokens: int,
          m: int = 0, tiles: int = P.ROWT, c_l2: int = 2, gate: bool = False, silu: bool = False,
          act: str = "silu") -> GemmQOperator:
    """A projection as the prefill GEMM the image's tiles pin: ``tokens`` the GEMM's M (the token rows, padded), ``m``
    the tokens per core row (0: the operator's L1-chosen, the default path), ``tiles`` the pass width (8-row image
    tiles: the MMUL's n = 8 tiles), ``c_l2`` the C FIFO's memtile depth; ``out_base`` a column's first output column
    (rows of 8 channels), ``out_step`` a pass's step (n for a plain C, n / 2 for the gate up's pairs of 8-row gate and
    up blocks)."""
    out_cols = [[out_base * c + out_step * p for p in range(passes)] for c in range(P.COLS)]
    kw = {"fmt": "BFP16", "rows": P.ROWT, "M": tokens, "K": K, "N": N, "tile_bytes": TILE_BYTES,
              "col_bytes": _col_bytes(rows_per_col, K), "passes": passes, "out_cols": out_cols, "kc": KC,
              "tiles": tiles, "nrows": 4, "c_l2": c_l2}
    if m:
        kw["m"] = m
    if gate:
        kw["gate"] = True
    if silu:
        kw.update(silu=True, act=act, c_bfp16=True)
    return GemmQOperator(**kw)


def gemms(rows: int, *, chunk: int = 0) -> dict[str, object]:
    """The five projections' operators on ``rows`` token rows (the GEMMs' M; the norms' T is the chain's or the
    block's own): a row of tokens is independent of the others in every one of them, so a caller may pad the GEMMs'
    M past its sequence (``moss_block``: whole token chunks), the padding's rows landing in the C objects' tail.
    ``chunk``: a forced token chunk (``CHUNK_PLANS``: the tokens per core row and the pass widths it takes); 0 the
    operator's own L1-chosen m (the default path)."""
    plan = chunk_plan(chunk)
    m = plan.get("m", 0)
    tw = {"patch_embed": P.ROWT, "qkv": P.ROWT, "o": P.ROWT, "gate_up": P.ROWT, "down": P.ROWT}
    tw.update(plan.get("tiles", {}))
    cl = {name: 2 for name in tw}
    cl.update(plan.get("c_l2", {}))
    spec = {
        "patch_embed": (P.PATCH_EMBED.k_padded, P.PATCH_EMBED.n_padded, P.PATCH_EMBED.n_per_col, 384, False, False),
        "qkv": (P.QKV.k_padded, P.QKV.n_padded, P.QKV.n_per_col, 1152, False, False),
        "o": (P.O_PROJ.k_padded, P.O_PROJ.n_padded, P.O_PROJ.n_per_col, 384, True, False),
        "gate_up": (P.GATE_UP.k_padded, P.DOWN.k_padded, P.GATE_UP.n_per_col, 1024, False, True),
        "down": (P.DOWN.k_padded, P.DOWN.n_padded, P.DOWN.n_per_col, 384, True, False),
    }
    out: dict[str, object] = {}
    for name, (K, N, npc, base, gate, silu) in spec.items():
        n = tw[name] * P.ROWT
        assert npc % n == 0, (name, npc, n)
        out[name] = _gemm(K, N, npc, npc // n, (n // 2 if silu else n), base, tokens=rows, m=m, tiles=tw[name],
                          c_l2=cl[name], gate=gate, silu=silu, act="situ" if silu else "silu")
    return out


def operators(tokens: int = TOKENS) -> dict[str, object]:
    """The seven segments' operators (the projections' geometry is `moss_plan`'s, verified by `moss_image`); ``tokens``
    the chain's token rows (the GEMMs' M and the norms' T)."""
    return {
        **gemms(tokens),
        "norm1": PrefillNormOperator(T=tokens, add=False, E=P.D_MODEL, eps=EPS, cols=8, shift=True),
        "norm2": PrefillNormOperator(T=tokens, add=False, E=P.D_MODEL, eps=EPS, cols=8, shift=True),
    }


def fused(tokens: int = TOKENS) -> dict[str, FusedOperator]:
    """The seven segments' dispatches: the buffers named as `moss_driver.chain`'s (A, W, C; the norms' gamma and
    shift; the gated GEMMs' Gate)."""
    ops = operators(tokens)
    return {
        "patch_embed": FusedOperator(name="moss_pe", runlist=[(ops["patch_embed"], "X", "W", "H1")],
                                     input_args=["X", "W"], output_args=["H1"]),
        "norm1": FusedOperator(name="moss_nm1", runlist=[(ops["norm1"], "H1", "G", "T", "H2")],
                               input_args=["H1", "G", "T"], output_args=["H2"]),
        "qkv": FusedOperator(name="moss_qkv", runlist=[(ops["qkv"], "H2", "W", "Q3")],
                             input_args=["H2", "W"], output_args=["Q3"]),
        "o": FusedOperator(name="moss_o", runlist=[(ops["o"], "Q3b", "W", "H3", "Gate")],
                           input_args=["Q3b", "W", "Gate"], output_args=["H3"]),
        "norm2": FusedOperator(name="moss_nm2", runlist=[(ops["norm2"], "H3", "G", "T", "H4")],
                               input_args=["H3", "G", "T"], output_args=["H4"]),
        "gate_up": FusedOperator(name="moss_gu", runlist=[(ops["gate_up"], "H4", "W", "GU")],
                                 input_args=["H4", "W"], output_args=["GU"]),
        "down": FusedOperator(name="moss_dn", runlist=[(ops["down"], "GU", "W", "H5", "Gate")],
                              input_args=["GU", "W", "Gate"], output_args=["H5"]),
    }


WEIGHT_SEGMENTS = ("qkv", "o", "gate_up", "down")  # (the segments whose W a layer's image holds)


def sharded(tokens: int, image: MI.MossImage, weights: dict[str, tuple[object, int]],
            ops: dict[str, object] | None = None) -> dict[str, FusedOperator]:
    """The four weight-bearing segments with their W argument in another host BO (``weights``: segment -> (BO, byte
    offset in it)): the layer's image lies there, so a swap re-addresses the BDs (`FusedOperator.repoint`) instead of
    copying the bytes into the chain's own W buffer. The patch embed, the norms and the attention keep theirs."""
    ops = operators(tokens) if ops is None else ops
    out = {}
    for name, a, c, gate in (("qkv", "H2", "Q3", False), ("o", "Q3b", "H3", True),
                             ("gate_up", "H4", "GU", False), ("down", "GU", "H5", True)):
        bo, off = weights[name]
        run = (ops[name], a, "W", c, "Gate") if gate else (ops[name], a, "W", c)
        out[name] = FusedOperator(name=f"moss_{name}_shard", runlist=[run], input_args=[a, *(["Gate"] if gate else [])],
                                  output_args=[c], buffer_sizes={"W": image.at(name)[1]},
                                  external_buffers={"W": (bo, off)})
    return out


# ---- the synthetic weights and the image ----------------------------------------------------------------------------

def weights(seed: int = 11) -> dict:
    """The model's synthetic weights at the model's shapes (the image pads them): the patch embed's K is the latent's
    128 (its kc chunk's rest zero, the packer's), the qkv's rows q | k | v, the gate up's interleaved 8-row blocks, and
    the step's modulation."""
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(P.D_MODEL)
    n = lambda shape: rng.normal(0, s, shape).astype(np.float32)
    w = {
        "patch_embed": n((P.PATCH_EMBED.N, P.PATCH_EMBED.K)),
        "qkv": n((P.QKV.N, P.QKV.K)),
        "o": n((P.O_PROJ.N, P.O_PROJ.K)),
        "gate_up": gate_up_weights(n((P.F_MODEL, P.D_MODEL)), n((P.F_MODEL, P.D_MODEL))),
        "down": n((P.DOWN.N, P.DOWN.K)),
        "n1": (1 + rng.normal(0, 0.2, P.D_MODEL)).astype(np.float32),
        "n2": (1 + rng.normal(0, 0.2, P.D_MODEL)).astype(np.float32),
        "qkn": (1 + rng.normal(0, 0.1, 128)).astype(np.float32),
    }
    return {"w": w, "mod": adaln.bf(rng.normal(0, 0.2, (P.MOD_SLOTS, P.D_MODEL))),
            "x128": rng.normal(0, 1, (TOKENS, 128)).astype(np.float32)}


def gate_up_weights(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The gate up's image rows from the model's (F_MODEL, D_MODEL) halves: the up's 8-row block, then the gate's
    ([8 up | 8 gate] a tile pair) — the pair's *second* 8-row block is the operand the situ epilogue's g reads at this
    geometry (measured: the device's h block k matches situ(second, first) of the pair k at cos 0.99992, the other
    order 0.70). Shape (2 * F_MODEL, D_MODEL)."""
    g, u = (np.asarray(a, np.float32) for a in (gate, up))
    w = np.zeros((2 * g.shape[0], g.shape[1]), np.float32)
    for i in range(g.shape[0] // P.ROWT):
        w[2 * P.ROWT * i:2 * P.ROWT * i + P.ROWT] = u[P.ROWT * i:P.ROWT * i + P.ROWT]
        w[(2 * i + 1) * P.ROWT:(2 * i + 2) * P.ROWT] = g[P.ROWT * i:P.ROWT * i + P.ROWT]
    return w


def deinterleave(gu: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray]:
    """The GEMM's (tokens, 2 f) rows back to the model's (gate, up) halves (each (tokens, f)): the pair's second
    8-row block the gate (`gate_up_weights`)."""
    gate, up = np.zeros((len(gu), f), np.float32), np.zeros((len(gu), f), np.float32)
    for i in range(f // P.ROWT):
        gate[:, P.ROWT * i:P.ROWT * i + P.ROWT] = gu[:, (2 * i + 1) * P.ROWT:(2 * i + 2) * P.ROWT]
        up[:, P.ROWT * i:P.ROWT * i + P.ROWT] = gu[:, 2 * P.ROWT * i:2 * P.ROWT * i + P.ROWT]
    return gate, up


def pack(w: dict[str, np.ndarray]) -> tuple[MI.MossImage, bytes]:
    """The image and its bytes: the five projections packed as the GEMMs' BFP16 tiles."""
    img = MI.MossImage()
    img.verify()
    return img, img.pack({name: w[name] for name in ("patch_embed", "qkv", "o", "gate_up", "down")})


def load(fused: dict[str, FusedOperator], img: MI.MossImage, blob: bytes,
         names: tuple[str, ...] = ("patch_embed", "qkv", "o", "gate_up", "down")) -> None:
    """Each projection's region into its segment's W argument (bf16 elements: the image's bytes at 9/16)."""
    for name in names:
        off, size = img.at(name)
        dst = fused[name].get_buffer("W")
        assert dst.size * 2 == size, (name, dst.size, size)
        dst[:] = np.frombuffer(blob, np.uint8, size, off).view(mlbf)


# ---- the real weights (the MOSS-Image checkpoint's transformer) ------------------------------------------------------

TIME_HALF = 128  # (the sinusoid's half width: the config's freq_dim 256)
CHECKPOINT_RUNTIME = ("video_embedder.bias", "time_embedding.0.weight", "time_embedding.0.bias",
                      "time_embedding.2.weight", "time_embedding.2.bias", "shared_block_modulation.weight",
                      "shared_block_modulation.bias")  # (the runtime-side tensors: `real_weights`' bias and the step's)


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A bf16 ``nn.Linear`` as torch's CPU kernel computes it: bf16 operands, fp32 accumulate, bf16 out."""
    return adaln.bf(np.asarray(x, np.float32) @ np.asarray(w, np.float32).T + np.asarray(b, np.float32))


def sinusoid(timestep: float, half: int = TIME_HALF) -> np.ndarray:
    """The DiT's fp32 sinusoid (the official forward: 10000^(-i / half) in float64, then cos | sin), one step's."""
    freq = 10000.0 ** (-np.arange(half, dtype=np.float64) / half)
    phase = np.float64(timestep) * freq
    return np.concatenate([np.cos(phase), np.sin(phase)]).astype(np.float32)


MOD_NAMES = ("time_embedding.0.weight", "time_embedding.0.bias", "time_embedding.2.weight", "time_embedding.2.bias",
             "shared_block_modulation.weight", "shared_block_modulation.bias",
             "video_head_modulation.weight", "video_head_modulation.bias")  # (a step's two modulations)


def _time_mlp(t: dict[str, np.ndarray], timestep: float) -> np.ndarray:
    """The step's time MLP output (D_MODEL, bf16 values) from its tensors: the fp32 sinusoid -> ``time_embedding.0``
    (SiLU) -> ``time_embedding.2``."""
    emb = adaln.bf(sinusoid(timestep))
    h = _linear(emb, t["time_embedding.0.weight"], t["time_embedding.0.bias"])
    h = adaln.bf(h * (1.0 / (1.0 + np.exp(-h))))  # (SiLU, bf16 out)
    return _linear(h, t["time_embedding.2.weight"], t["time_embedding.2.bias"])


def time_embedding(path: str, timestep: float = 0.5) -> np.ndarray:
    """The step's time MLP output (D_MODEL, bf16 values): the fp32 sinusoid -> ``time_embedding.0`` (SiLU) ->
    ``time_embedding.2``, the official forward's ``time`` (``.float()`` there)."""
    return _time_mlp(MI.checkpoint_tensors(path, CHECKPOINT_RUNTIME[:5]), timestep)


def modulations(path: str, timesteps: Iterable[float]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """A prompt's step and head modulations for every timestep, from **one** read of the checkpoint (the two Linears are
    ``shared_block_modulation`` 3072 -> 6 D and ``video_head_modulation`` 3072 -> 2 D, 132 MB of bf16; the time MLP was
    computed twice a step, once for each). A step's per-step read measured 0.23 s at 512 x 512 and 0.3-0.4 s at
    1024 x 1024 with the model's 5.35 GB of weights resident (page cache pressure: 47 ms on an idle box).

    Returns ``(mods, heads)``: ``mods[i]`` the (6, D_MODEL) of ``step_modulation`` at ``timesteps[i]``, ``heads[i]``
    the (2, D_MODEL) of ``head_modulation`` — the same arithmetic and the same bf16 roundings (one ``time`` a step,
    the official forward's)."""
    t = MI.checkpoint_tensors(path, MOD_NAMES)
    mods, heads = [], []
    for timestep in timesteps:
        time = _time_mlp(t, float(timestep))
        mods.append(_linear(time, t["shared_block_modulation.weight"],
                            t["shared_block_modulation.bias"]).reshape(P.MOD_SLOTS, P.D_MODEL))
        heads.append(_linear(time, t["video_head_modulation.weight"],
                             t["video_head_modulation.bias"]).reshape(2, P.D_MODEL))
    return mods, heads


def step_modulation(path: str, timestep: float = 0.5) -> np.ndarray:
    """The step's ``mod[6][D_MODEL]`` from the checkpoint: the time MLP -> ``shared_block_modulation`` -> the six slots,
    bf16 (the official forward's ``mod``)."""
    t = MI.checkpoint_tensors(path, ("shared_block_modulation.weight", "shared_block_modulation.bias"))
    return _linear(time_embedding(path, timestep), t["shared_block_modulation.weight"],
                   t["shared_block_modulation.bias"]).reshape(P.MOD_SLOTS, P.D_MODEL)


def head_modulation(path: str, timestep: float = 0.5) -> np.ndarray:
    """The step's head modulation (2, D_MODEL) bf16: the time MLP -> ``video_head_modulation`` (the final norm's
    scale and shift)."""
    t = MI.checkpoint_tensors(path, ("video_head_modulation.weight", "video_head_modulation.bias"))
    return _linear(time_embedding(path, timestep), t["video_head_modulation.weight"],
                   t["video_head_modulation.bias"]).reshape(2, P.D_MODEL)


def runtime_weights(path: str, layer: int = 0, timestep: float = 0.5) -> dict:
    """A layer's runtime-side weights as `real_weights`' dict without the projections: the two norm gammas, its distinct
    q / k per-head gammas, the video embedder's bias, and the step's modulation. The image is a segment BO's
    (``moss_weights``), so the chain's `w` carries no matrices."""
    if not 0 <= layer < P.LAYERS:
        raise ValueError(f"layer {layer} out of [0, P.LAYERS)")
    prefix = f"layers.{layer}."
    names = (prefix + "norm1.weight", prefix + "norm2.weight", prefix + "q_norm.weight", prefix + "k_norm.weight",
             "video_embedder.bias")
    st = MI.checkpoint_tensors(path, names)
    w = {"n1": st[prefix + "norm1.weight"], "n2": st[prefix + "norm2.weight"],
         "qkn": st[prefix + "q_norm.weight"], "knn": st[prefix + "k_norm.weight"]}
    return {"w": w, "mod": step_modulation(path, timestep), "bias": st["video_embedder.bias"]}


def real_weights(path: str, layer: int = 0, timestep: float = 0.5) -> dict:
    """A layer's real weights as `weights`' dict: the five projections (`moss_image.block_weights`), the block's two
    norm gammas, its distinct q / k per-head gammas, the video embedder's bias, and the step's modulation."""
    if not 0 <= layer < P.LAYERS:
        raise ValueError(f"layer {layer} out of [0, {P.LAYERS})")
    prefix = f"layers.{layer}."
    names = (prefix + "norm1.weight", prefix + "norm2.weight", prefix + "q_norm.weight", prefix + "k_norm.weight",
             "video_embedder.bias")
    st = MI.checkpoint_tensors(path, names)
    w = MI.block_weights(path, layer)
    w["n1"], w["n2"] = st[prefix + "norm1.weight"], st[prefix + "norm2.weight"]
    w["qkn"], w["knn"] = st[prefix + "q_norm.weight"], st[prefix + "k_norm.weight"]
    return {"w": w, "mod": step_modulation(path, timestep), "bias": st["video_embedder.bias"]}


def layer_norms(path: str, layer: int) -> dict[str, np.ndarray]:
    """A layer's four gammas (the two block norms' and the q / k per-head ones): `set_layer`'s runtime swap."""
    return MI.layer_norms(path, layer)


def side_buffer(mod: np.ndarray, gamma1: np.ndarray, gamma2: np.ndarray) -> np.ndarray:
    """The step's side buffer as bf16 ``MOD_SLOTS`` rows of ``DP`` (38 400 B): [shift1, gamma1', gate1, shift2,
    gamma2', gate2], each row the model's 3 072 values then the pads — the fold (``adaln.fold``), bf16-rounded."""
    out = np.zeros((P.MOD_SLOTS, P.DP), np.float32)
    for which, gamma in ((0, gamma1), (3, gamma2)):
        g, b = adaln.fold(gamma, np.zeros(P.D_MODEL), mod[which + 1], mod[which])
        out[which, :P.D_MODEL], out[which + 1, :P.D_MODEL] = b, g
        out[which + 2, :P.D_MODEL] = mod[which + 2]
    return np.asarray(out).astype(mlbf)


def gate_arg(op: GemmQOperator, gate: np.ndarray) -> np.ndarray:
    """A gated GEMM's gate argument (``GemmQOperator.gate_bytes``: each column's channels at its B object's front)."""
    return op.gate_bytes(np.asarray(gate, np.float32))


def x_panels(x128: np.ndarray) -> np.ndarray:
    """The latents' 128 channels per token as the patch embed's A: the kc chunk's zero columns, bfp16 panels."""
    x = np.zeros((len(x128), KC), np.float32)
    x[:, :128] = x128
    return bfp16.to_panels(x)


def attention_input(attn: np.ndarray) -> np.ndarray:
    """The attention's C as the o's A: bf16 rows to bfp16 panels (the prefill ``AttnOperator``'s port)."""
    return bfp16.to_panels(adaln.bf(attn))


def values(panel: np.ndarray, cols: int, tokens: int = TOKENS) -> np.ndarray:
    """A bfp16 panel buffer back to the bf16 rows it carries."""
    return bfp16.from_panels(panel, tokens, cols)


# ---- the chain ------------------------------------------------------------------------------------------------------

class Sharded(MW.PackedWeights):
    """Every layer's weight bytes in the weight segments' BOs: one BO per segment (the gate up's two, 21 layers each,
    keep every BO and every layer's offset inside the AIE's 32-bit windows), a layer's image at ``layer * size``.

    ``at`` gives the (BO, byte offset) a segment addresses; the chain's `load_layer` re-points it. The BOs are the
    weights' only copy: the pack (`moss_weights.PackedWeights`) writes the checkpoint's packed regions into them and
    drops the host's image."""


class Chain:
    """The block's seven segments on the device: the weights' image loaded, the step's side buffer placed, and the
    host's chain (each dispatch's C copied to the next's A, the two residuals added)."""

    SEGMENTS = ("patch_embed", "norm1", "qkv", "attention", "o", "norm2", "gate_up", "down")

    def __init__(self, tokens: int = TOKENS, seed: int = 11, attention: str = "decode", *, model: dict | None = None,
                 image: tuple[MI.MossImage, bytes] | None = None) -> None:
        """``model``: the weights dict (the default is `weights(seed)`'s synthetic); ``image``: the (image, bytes)
        pair (the default is the synthetic model's pack; `from_checkpoint` passes the real one). ``blob`` empty (None):
        its four segments' W wait for `preload_sharded` (the pipeline: the checkpoint's image packs meanwhile), and
        only the patch embed is written here."""
        self.tokens = tokens
        self.model = weights(seed) if model is None else model
        self.img, self.blob = pack(self.model["w"]) if image is None else image
        self.ops = operators(tokens)
        self.fused = fused(tokens)
        parallel_compile.compile_all(list(self.fused.values()))
        self.img.verify()
        if self.blob is not None:
            load(self.fused, self.img, self.blob)
        self._side()
        self.x = x_panels(self.model["x128"]) if "x128" in self.model else None
        assert attention in ("decode", "chunk"), attention
        self.attn_form = attention  # (the block's attention: the decode form (4-row passes) or the chunk form)
        self.attn = MA.BlockAttention(tokens) if attention == "decode" else Ca.ChunkAttention(tokens)
        self.angles = adaln.rope_angles(2, 240, 32)  # (the synthetic chain: h * w = 480 video rows and 32 text's)
        self.valid = tokens  # (the token stream's real rows: the joint sequence's video then text; the rest padding)
        self.layer = 0  # (the layer in the chain's W buffers)
        self.sharded_pre = None  # (every layer's image in the segment BOs, `preload_sharded`: a swap re-addresses them)
        self.sharded = {}  # (the weight segments' external-W instances, `preload_sharded`)
        self.q3b = None  # (the attention's C panels)
        self.injected = False  # (the C given as an input port, not the device's own attention)
        self.o_rows = None  # (the device attention's rows, the last pass)
        self.attn_ms: list[tuple[float, float, int]] = []  # (the attention's step: its 128 passes)
        self.ms: dict[str, list[tuple[float, float]]] = {}
        self._record = True

    @classmethod
    def from_checkpoint(cls, path: str, layer: int = 0, attention: str = "chunk", *,
                        timestep: float = 0.5) -> "Chain":
        """The chain on the checkpoint's real weights (default layer 0 and the chunk attention): `real_weights`'
        model (`timestep`'s modulation) and the layer's image (``moss_weights.pack_layer``: `moss_image.from_file`'s
        bytes by the native packer)."""
        return cls(attention=attention, model=real_weights(path, layer, timestep), image=MW.pack_layer(path, layer))

    def set_layer(self, layer: int, path: str | None = None) -> None:
        """A layer's weights into the chain's buffers (the 42-block walk's swap): its four projections' image (the
        segment BOs' re-addressing when `preload_sharded` ran; else the checkpoint's copy), its two norms' gammas
        folded with the step modulation, its q / k gammas. The patch embed is the model's shared video embedder: it
        stays."""
        self.load_layer(layer, path)

    def preload_sharded(self, path: str, layers: int = P.LAYERS, *, weights: "Sharded | None" = None) -> "Sharded":
        """Every layer's image into the segment BOs and the four weight segments re-pointed at them: the walk's swap is
        then `load_layer`'s re-addressing (the checkpoint is read once). ``weights``: a `moss_weights.PackedWeights`
        packing already (the pipeline's: its pack overlaps this chain's build); the patch embed's W is written
        meanwhile."""
        self.sharded_pre = weights if weights is not None else Sharded(path, self.img, layers)
        self.sharded = sharded(self.tokens, self.img, {name: self.sharded_pre.at(name, 0) for name in WEIGHT_SEGMENTS},
                               self.ops)
        parallel_compile.compile_all(list(self.sharded.values()))
        self.fused.update(self.sharded)
        _, size = self.img.at("patch_embed")
        dst = self.fused["patch_embed"].get_buffer("W")
        assert dst.size * 2 == size, (dst.size, size)
        dst[:] = np.frombuffer(self.sharded_pre.patch, np.uint8, size, 0).view(mlbf)
        self.load_layer(0)
        return self.sharded_pre

    def wait(self) -> None:
        """Until the weights are where the segments address them (``preload_sharded``: the pack's thread). A dispatch
        calls it."""
        if self.sharded_pre is not None:
            self.sharded_pre.wait()

    def load_layer(self, layer: int, path: str | None = None) -> None:
        """A layer's weights and gammas in place: the segment BOs re-addressed (`preload_sharded`: the BDs, µs) or the
        checkpoint's image copied into the chain's own W buffers (``path``)."""
        if self.sharded_pre is not None and path is None:
            for name in WEIGHT_SEGMENTS:
                bo, off = self.sharded_pre.at(name, layer)
                self.sharded[name].repoint("W", bo, off)
            st = self.sharded_pre.gammas[layer]
        else:
            if self.sharded:
                raise ValueError("a sharded chain's W are the segment BOs: load_layer(layer) alone")
            if path is None:
                raise ValueError("a layer's weights: preload the checkpoint first or give its path")
            img, blob = MW.pack_layer(path, layer)
            load(self.fused, img, blob, names=("qkv", "o", "gate_up", "down"))
            st = layer_norms(path, layer)
        prefix = f"layers.{layer}."
        w = self.model["w"]
        w["n1"], w["n2"] = st[prefix + "norm1.weight"], st[prefix + "norm2.weight"]
        w["qkn"], w["knn"] = st[prefix + "q_norm.weight"], st[prefix + "k_norm.weight"]
        self.layer = layer
        self._side()

    def set_step(self, mod: np.ndarray) -> None:
        """A step's modulation (`mod` (6, D_MODEL), the checkpoint's ``shared_block_modulation`` of its timestep) into the
        side buffer and the gates: the layer in the buffers keeps its folded norms."""
        self.model["mod"] = np.asarray(mod, np.float32).reshape(P.MOD_SLOTS, P.D_MODEL)
        self._side()

    def _side(self) -> None:
        """The side buffer's rows (`side_buffer`) and the segments that read them: the norms' folds and the gates."""
        w = self.model["w"]
        self.side = side_buffer(self.model["mod"], w["n1"], w["n2"])
        for name, row in (("norm1", 0), ("norm2", 3)):
            self.fused[name].get_buffer("G")[:] = self.side[row + 1, :P.D_MODEL]
            self.fused[name].get_buffer("T")[:] = self.side[row, :P.D_MODEL]
        self._gates()

    def _gates(self) -> None:
        """The two gated GEMMs' gate rows (`gate_arg`)."""
        self.fused["o"].get_buffer("Gate")[:] = gate_arg(self.ops["o"], self.side[2, :P.D_MODEL])
        self.fused["down"].get_buffer("Gate")[:] = gate_arg(self.ops["down"], self.side[5, :P.D_MODEL])

    def gammas(self) -> tuple[np.ndarray, np.ndarray]:
        """The attention's q and k per-head gammas (the checkpoint's distinct ones; the synthetic model's one)."""
        w = self.model["w"]
        q = np.asarray(w["qkn"], np.float32)
        return q, np.asarray(w.get("knn", q), np.float32)

    # ---- one segment's hand-off and dispatch

    def segment(self, name: str, inputs: dict | None = None) -> None:
        """Write the segment's host inputs, sync, dispatch, read back — and (while recording) its ms: ``step`` (the
        hand-off + the dispatch + the read-back), ``dispatch`` (the ELF call alone, its inputs synced)."""
        f = self.fused[name]
        self.wait()
        t0 = time.perf_counter()
        for buf, a in (inputs or {}).items():
            f.get_buffer(buf)[:] = np.asarray(a, mlbf).reshape(-1)
        f.sync_inputs()
        t1 = time.perf_counter()
        f()
        t2 = time.perf_counter()
        f.sync_outputs()
        if self._record:
            self.ms.setdefault(name, []).append((time.perf_counter() - t0, t2 - t1))

    def value(self, name: str, buf: str) -> np.ndarray:
        return self.fused[name].get_buffer(buf).copy()

    def embed(self, x: np.ndarray) -> np.ndarray:
        """The video rows' first segment: the patch embed's C (tokens, D_MODEL) with the video embedder's bias.
        ``x``: the latents' panels as `x_panels` builds them (a joint stream's text rows are overwritten after)."""
        self.fused["patch_embed"].get_buffer("X")[:] = np.asarray(x, mlbf).reshape(-1)
        self.segment("patch_embed")
        return self.biased(self.value("patch_embed", "H1")).reshape(self.tokens, P.D_MODEL)

    def biased(self, h1: np.ndarray) -> np.ndarray:
        """The patch embed's C with the video embedder's bias (``model["bias"]``; the block's GEMMs have none): the
        official Linear's, one bf16 rounding. The synthetic model has no bias (zeros would be the identity)."""
        b = self.model.get("bias")
        if b is None:
            return h1
        v = np.asarray(h1, np.float32).reshape(self.tokens, P.D_MODEL) + np.asarray(b, np.float32)
        return adaln.bf(v).reshape(-1)

    # ---- the chain

    def _prefix(self, x: np.ndarray) -> np.ndarray:
        """The chain's first three segments (the attention's own operands: its qkv rows)."""
        self.fused["patch_embed"].get_buffer("X")[:] = np.asarray(x, mlbf).reshape(-1)
        self.segment("patch_embed")
        self.segment("norm1", {"H1": self.biased(self.value("patch_embed", "H1"))})
        self.segment("qkv", {"H2": self.value("norm1", "H2")})
        return np.asarray(self.value("qkv", "Q3"), np.float32).reshape(self.tokens, 3 * P.D_MODEL)

    def _pass(self, x: np.ndarray, stream: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """One pass of the seven segments: the C's host hand-off to the next A, the residuals added in place.
        ``stream``: the block's residual input (the second block onward: the previous block's output plus the step's
        embedding) —
        the patch embed is then not dispatched and ``H1`` is the stream."""
        f = self.fused
        if stream is None:
            f["patch_embed"].get_buffer("X")[:] = np.asarray(x, mlbf).reshape(-1)
            self.segment("patch_embed")
            out = {"H1": self.biased(self.value("patch_embed", "H1"))}
        else:
            f["patch_embed"].get_buffer("X")[:] = 0
            out = {"H1": np.asarray(stream, np.float32).reshape(self.tokens, P.D_MODEL)}
        self.segment("norm1", {"H1": out["H1"]})
        out["H2"] = self.value("norm1", "H2")
        self.segment("qkv", {"H2": out["H2"]})
        out["Q3"] = q3 = self.value("qkv", "Q3")  # (bf16 rows: the attention's operand stream)
        if not self.injected:  # (the device attention: the qkv's q and raw k, the chunk's own cache)
            self.q3b = self.device_attention(q3 if self.attn_form == "chunk" else
                                             np.asarray(q3, np.float32).reshape(self.tokens, 3 * P.D_MODEL))
        out["Q3b"] = q3b = self.q3b
        self.segment("o", {"Q3b": q3b})
        out["H3"] = h3 = self.value("o", "H3")
        res = np.asarray(out["H1"], np.float32).reshape(-1)  # (the stream: the o's residual)
        h3[:] = adaln.bf(np.asarray(h3, np.float32) + res)
        self.segment("norm2", {"H3": h3})
        out["H4"] = self.value("norm2", "H4")
        self.segment("gate_up", {"H4": out["H4"]})
        out["GU"] = self.value("gate_up", "GU")
        self.segment("down", {"GU": out["GU"]})
        out["H5"] = h5 = self.value("down", "H5")
        h5[:] = adaln.bf(np.asarray(h5, np.float32) + np.asarray(h3, np.float32))  # (the down's residual)
        return out

    def run(self, x: np.ndarray | None = None, attn: np.ndarray | None = None, *, stream: np.ndarray | None = None,
            timing: int = 0, record: bool = False) -> dict:
        """The chain's pass(es): ``x`` the patch embed's A panels (default the model's latents), ``stream`` the block's
        residual input (the second block onward: the previous block's output, no patch embed), ``attn`` the attention's
        C rows
        (the input port: given, not the device's own attention). ``timing``: that many measured passes after a warm-up;
        ``record``: time the one pass (no warm-up: the 42-block walk, whose weight swap dominates each pass anyway).
        Returns the buffers' values and, with ``timing`` or ``record``, each segment's ms (medians of the recorded
        passes)."""
        x = self.x if x is None else x
        self.injected = attn is not None
        if self.injected:
            self.q3b = attention_input(attn)  # (the input port: the C given, not the device's own attention)
        out: dict[str, np.ndarray] = {}
        self.ms = {}
        self.attn_ms = []
        for k in range(1 + timing):
            self._record = bool(timing) and k > 0 or record  # (the first pass warms the host's buffers)
            out = self._pass(x, stream)
        if timing or record:
            out["ms"] = {name: {"step": float(np.median([r[0] for r in runs]) * 1e3),
                                "dispatch": float(np.median([r[1] for r in runs]) * 1e3)}
                         for name, runs in self.ms.items()}
            if self.attn_ms:
                out["ms"]["attention"] = {"step": float(np.median([r[0] for r in self.attn_ms]) * 1e3),
                                          "dispatch": float(np.median([r[1] for r in self.attn_ms]) * 1e3),
                                          "passes": self.attn_ms[-1][2]}
        return out

    def device_attention(self, q3: np.ndarray) -> np.ndarray:
        """The block's attention on the NPU at the chain's qkv rows: the chunk's K / V into the cache, then the 128
        passes of four rows (the chain's per-head norm weight and the chunk's angles); the o's A panels."""
        t0 = time.perf_counter()
        qg, kg = self.gammas()
        if self.attn_form == "decode":
            k, v = q3[:, P.D_MODEL:2 * P.D_MODEL], q3[:, 2 * P.D_MODEL:]
            self.attn.cache(k, v, kg, self.angles)  # (the chunk's K / V into the cache, the host's)
            r = self.attn.run(q3, (qg, kg), self.angles)  # (the decode form's cache is the chunk's 512)
            self.o_rows = r["o"]
            a = attention_input(r["o"])  # (the o's A: bf16 rows to bfp16 panels)
        else:  # (the prefill form writes the o's A itself: the panels, no round trip)
            r = self.attn.run(q3, (qg, kg), self.angles, self.valid, rows=not self._record)
            if r["o"] is not None:
                self.o_rows = r["o"]
            a = r["a"]
        if self._record:  # (the attention's step: the cache's build + the 128 passes' or the one dispatch, host side)
            self.attn_ms.append((time.perf_counter() - t0, time.perf_counter() - t0, r["passes"]))
        return a

    def attention(self, q3: np.ndarray) -> np.ndarray:
        """The host's attention at the chain's own qkv rows (the prefill operator's interface: the per-head norm of
        the 128, the DiT's rotate-half, softmax over bfp16 operands)."""
        from . import dit_chain as C
        q, k, v = (q3[:, i * P.D_MODEL:(i + 1) * P.D_MODEL] for i in range(3))
        qg, kg = (adaln.bf(g) for g in self.gammas())
        angles = adaln.rope_angles(2, 240, 32)  # (h * w + text: 512 tokens)
        assert len(angles) == len(q3), len(angles)
        qp = C.head_prep(q, angles, qg)[:, :P.D_MODEL]
        kp = C.head_prep(k, angles, kg)[:, :P.D_MODEL]
        return C.attn(qp, kp, v)[:, :P.D_MODEL]
