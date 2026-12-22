"""References of MiniCPM5's MoE models: numpy oracles of their blocks (llama.cpp's ``src/models/minicpm5-moe.cpp`` and
``build_moe_ffn``; its goldens: ``goldens.text``).

Oracles in float32 (llama.cpp's CPU ops) with tokens as the leading axis: ``rope`` (NeoX pairs (i, i + d / 2) on every
dim of a head), ``gated_attention`` (causal GQA, then the output gate o sigmoid(g), g = ``attn_gate`` x of the
attention's own normed input, before the o projection), the dense SwiGLU FFN ``dense_ffn`` of the first layer, the
router ``router_logits`` and ``route`` (p = sigmoid, the k largest of p + the layer's bias, a tie: the lower id, weights
p / max(their sum, 2^-14) times the expert scale), the MoE block ``moe_block`` (SwiGLU experts, the ungated shared
expert; the pieces: ``moe.ref``), ``head_logits``; whole layers ``layer``.

llama.cpp rounds the activations of a Q4_K or Q6_K matmul to Q8_K (blocks of 256): ``mm`` does the same
(``numerics.ggml_act``), so a matmul agrees with llama.cpp's to its summation order (~1e-6) instead of the activations'
rounding (~1e-2); ``q8=False`` multiplies the plain fp32 values (the model's math). The router, the norms and the bias
are F32.

The selection adds the bias in fp32, as llama.cpp does: the biases are 168 .. 280, so p + bias resolves p to 1.5e-5 ..
3e-5 and ties at the k-th place happen (``rank_margin``); llama.cpp's choice among tied experts is its sort's.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.model_config import MiniCPM5Config

from ..moe import ref as moe_ref
from ..np_ops import f32, rms_norm, sigmoid, silu
from ..numerics import ggml_act
from ..qwen35.ref import attention_gqa, rope_partial

# ----------------------------------------------------------------------
# Matmuls with llama.cpp's activations
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Weight:
    """A matrix (rows, K) of the file in fp32 with its type, which sets how llama.cpp rounds the matmul's
    activations."""

    w: np.ndarray
    qtype: str


def weight(g: GGUFFile, name: str, rows: range | None = None) -> Weight:
    """A 2-D weight of the file, or ``rows`` of a tensor's (rows x K) view (an expert of a 3-D tensor)."""
    t = g.tensor(name)
    return Weight(g.rows(name, np.arange(t.rows) if rows is None else rows), t.qtype)


def vector(g: GGUFFile, name: str) -> np.ndarray:
    """A 1-D tensor of the file (a norm's weights, a layer's router bias), fp32."""
    return f32(g.tensor(name).dequantize()).reshape(-1)


def mm(x: np.ndarray, w: Weight, *, q8: bool = True) -> np.ndarray:
    """x (T, K) @ w.T; ``q8``: x as llama.cpp's CPU reads it for the weight's type."""
    x = np.array(x, np.float32)
    return f32(ggml_act(x, w.qtype) if q8 else x) @ w.w.T


def ffn(x: np.ndarray, *weights: Weight, q8: bool = True) -> np.ndarray:
    """A SwiGLU FFN, ``weights`` = (gate, up, down), rounded as llama.cpp's graph: gate and up read one rounding of x,
    down another of silu(gate) * up."""
    gate, up, down = weights
    return mm(silu(mm(x, gate, q8=q8)) * mm(x, up, q8=q8), down, q8=q8)


def embeddings(g: GGUFFile, tokens: np.ndarray) -> np.ndarray:
    """The token embeddings (T, H): the first layer's input."""
    return g.rows("token_embd.weight", tokens)


# ----------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------


def rope(x: np.ndarray, *, cfg: MiniCPM5Config, positions: np.ndarray) -> np.ndarray:
    """NeoX RoPE of x (T, heads, d) at ``positions`` (T,): pairs (i, i + d / 2) over all d dims."""
    return rope_partial(x, np.asarray(positions, np.float64)[:, None] * cfg.rope_inv_freq()[None, :])


def gate_output(o: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """The output gate of the heads' output o (T, Hq, d): o sigmoid(gate) per value, gate (T, Hq d) the logits; returns
    (T, Hq d), the o projection's input."""
    return f32(o).reshape(len(o), -1) * sigmoid(f32(gate).reshape(len(o), -1))


def gated_attention(*, q: np.ndarray, k: np.ndarray, v: np.ndarray, gate: np.ndarray, q_pos: np.ndarray) -> np.ndarray:
    """The gated output of causal softmax attention from the rotated q (T, Hq, d) at positions ``q_pos`` (T,), the
    rotated k and v (P, Hkv, d) at positions 0 .. P - 1 and the gate logits (T, Hq d): query head h attends KV head
    h // (Hq / Hkv) at the positions p <= q_pos, scores scaled by 1 / sqrt(d); then ``gate_output``. (T, Hq d)."""
    return gate_output(attention_gqa(q, k, v, scale=1 / np.sqrt(np.shape(q)[-1]), q_pos=q_pos), gate)


def attention_layer(g: GGUFFile, layer: int, *, cfg: MiniCPM5Config, xn: np.ndarray, positions: np.ndarray,
                    q8: bool = True) -> dict[str, np.ndarray]:
    """A layer's attention from its normed input xn (T, H) at consecutive ``positions`` from 0: the projections ``q`` /
    ``k`` / ``v`` (T, heads, d) and ``gate`` (T, Hq d), the rotated ``qr`` / ``kr``, the heads' output ``o``, ``gated``
    (both (T, Hq d)) and ``y`` = gated @ Wo (T, H)."""
    b, T, hd = f"blk.{layer}.", len(xn), cfg.head_dim
    q, k, v, gate = (mm(xn, weight(g, b + f"attn_{n}.weight"), q8=q8) for n in ("q", "k", "v", "gate"))
    q, k, v = (a.reshape(T, -1, hd) for a in (q, k, v))
    qr, kr = (rope(a, cfg=cfg, positions=positions) for a in (q, k))
    o = attention_gqa(qr, kr, v, scale=1 / np.sqrt(hd), q_pos=positions).reshape(T, -1)
    gated = gate_output(o, gate)
    return {"q": q, "k": k, "v": v, "gate": gate, "qr": qr, "kr": kr, "o": o, "gated": gated,
            "y": mm(gated, weight(g, b + "attn_output.weight"), q8=q8)}


# ----------------------------------------------------------------------
# FFN
# ----------------------------------------------------------------------


def dense_ffn(g: GGUFFile, layer: int, x: np.ndarray, *, q8: bool = True) -> np.ndarray:
    """The dense SwiGLU FFN of the first layers (x: the normed input (T, H))."""
    b = f"blk.{layer}."
    return ffn(x, *(weight(g, b + f"ffn_{n}.weight") for n in ("gate", "up", "down")), q8=q8)


def router_logits(g: GGUFFile, layer: int, x: np.ndarray, *, q8: bool = True) -> np.ndarray:
    """The router's logits (T, E) of a MoE layer's normed input x (T, H), fp32 (an F32 router reads x as it is)."""
    return mm(x, weight(g, f"blk.{layer}.ffn_gate_inp.weight"), q8=q8)


def router_bias(g: GGUFFile, layer: int) -> np.ndarray:
    """A MoE layer's selection bias per expert (E,)."""
    return vector(g, f"blk.{layer}.exp_probs_b.bias")


def route(logits: np.ndarray, bias: np.ndarray, *, cfg: MiniCPM5Config) -> tuple[np.ndarray, np.ndarray]:
    """The routed experts (T, k), in the order of p + bias (a tie: the lower id), and their weights (T, k):
    ``moe.ref.moe_route`` with the model's bias and scale."""
    return moe_ref.moe_route(logits, cfg.n_experts_used, "sigmoid", bias=bias, scale=cfg.expert_scale)


def rank_margin(logits: np.ndarray, bias: np.ndarray, *, k: int) -> np.ndarray:
    """(T,) the gap between the k-th and the (k + 1)-th largest p + bias in fp32, the arithmetic of the selection: 0 for
    a tie, which either expert may win."""
    s = -np.sort(-(sigmoid(logits) + f32(bias)), axis=-1)
    return s[:, k - 1] - s[:, k]


def experts(g: GGUFFile, layer: int) -> Callable[[int], tuple[Weight, Weight, Weight]]:
    """Expert e of a layer as (gate, up, down): rows e F .. (e + 1) F of ``ffn_gate_exps`` / ``ffn_up_exps``, e H ..
    (e + 1) H of ``ffn_down_exps``."""
    b = f"blk.{layer}."
    F = g.tensor(b + "ffn_down_exps.weight").cols
    H = g.tensor(b + "ffn_gate_exps.weight").cols

    def get(e: int) -> tuple[Weight, Weight, Weight]:
        return (weight(g, b + "ffn_gate_exps.weight", range(e * F, (e + 1) * F)),
                weight(g, b + "ffn_up_exps.weight", range(e * F, (e + 1) * F)),
                weight(g, b + "ffn_down_exps.weight", range(e * H, (e + 1) * H)))

    return get


def shared_expert(g: GGUFFile, layer: int, x: np.ndarray, *, q8: bool = True) -> np.ndarray:
    """A MoE layer's shared expert of its normed input x (T, H): a SwiGLU FFN with no gate and no scale."""
    b = f"blk.{layer}."
    return ffn(x, *(weight(g, b + f"ffn_{n}_shexp.weight") for n in ("gate", "up", "down")), q8=q8)


def moe_block(g: GGUFFile, layer: int, x: np.ndarray, *, cfg: MiniCPM5Config,
              q8: bool = True) -> dict[str, np.ndarray]:
    """A MoE layer's FFN of its normed input x (T, H): ``logits``, ``ids`` / ``weights`` (T, k), ``moe`` (the routed
    experts' sum), ``shexp`` (the shared expert), ``out`` = their sum."""
    logits = router_logits(g, layer, x, q8=q8)
    ids, w = route(logits, router_bias(g, layer), cfg=cfg)
    moe = moe_ref.moe_ffn(x, ids, w, experts(g, layer), lambda x, *m: ffn(x, *m, q8=q8))
    shexp = shared_expert(g, layer, x, q8=q8)
    return {"logits": logits, "ids": ids, "weights": w, "moe": moe, "shexp": shexp, "out": moe + shexp}


def layer(g: GGUFFile, index: int, x: np.ndarray, *, cfg: MiniCPM5Config, positions: np.ndarray,
          q8: bool = True) -> dict[str, np.ndarray]:
    """A whole layer on x (T, H) at consecutive ``positions`` from 0: ``attn_norm``, ``attention_layer``'s tensors,
    ``ffn_inp``, ``ffn_norm``, ``ffn_out`` (``dense_ffn``) or ``moe_block``'s with the prefix ``ffn_``, ``l_out``."""
    b, eps = f"blk.{index}.", cfg.rms_norm_eps
    xn = rms_norm(x, vector(g, b + "attn_norm.weight"), eps)
    a = attention_layer(g, index, cfg=cfg, xn=xn, positions=positions, q8=q8)
    ffn_inp = f32(x) + a["y"]
    fn = rms_norm(ffn_inp, vector(g, b + "ffn_norm.weight"), eps)
    f = moe_block(g, index, fn, cfg=cfg, q8=q8) if cfg.moe_layer(index) else {"out": dense_ffn(g, index, fn, q8=q8)}
    return {"attn_norm": xn, **a, "ffn_inp": ffn_inp, "ffn_norm": fn, **{"ffn_" + k: v for k, v in f.items()},
            "l_out": ffn_inp + f["out"]}


# ----------------------------------------------------------------------
# Head
# ----------------------------------------------------------------------


def head_logits(g: GGUFFile, h: np.ndarray, *, cfg: MiniCPM5Config, rows: np.ndarray | None = None,
                step: int = 1 << 14, q8: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The final norm and the LM head of the last layer's output h (T, H): result_norm (T, H) and logits (T, V) (or of
    the vocabulary rows ``rows``), computed in pieces of ``step`` rows."""
    hn = rms_norm(h, vector(g, "output_norm.weight"), cfg.rms_norm_eps)
    qtype = g.tensor("output.weight").qtype
    x = f32(ggml_act(np.array(hn), qtype)) if q8 else hn
    idx = np.arange(g.tensor("output.weight").rows) if rows is None else np.asarray(rows)
    logits = np.empty((len(x), len(idx)), np.float32)
    for lo in range(0, len(idx), step):
        sel = idx[lo:lo + step]
        logits[:, lo:lo + len(sel)] = x @ g.rows("output.weight", sel, prefetch=False).T
    return hn, logits
