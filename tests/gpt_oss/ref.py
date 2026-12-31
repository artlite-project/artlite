"""References of gpt-oss: numpy oracles of its blocks (llama.cpp's ``src/models/openai-moe.cpp`` and ``build_moe_ffn``;
its goldens: ``goldens.text``).

Oracles in float32 (llama.cpp's CPU ops) with tokens as the leading axis: ``rope`` (NeoX pairs on every dim of a head,
YaRN's frequencies and attention factor), ``attention_layer`` (the biased projections, causal GQA with a sink per query
head, the window of the sliding-window layers, the biased o projection), the router ``router_logits`` and ``route`` (the
4 largest of the biased logits, a softmax over them), the MoE block ``moe_block`` (experts
down(g sigmoid(1.702 g) (u + 1)) with g = min(gate, 7), u = clamp(up, -7, 7)), ``head_logits``; whole layers ``layer``.

Each block takes its own input, so a test can call one alone: ``attention_layer`` the normed input and the earlier
positions' rotated K / V, ``moe_block`` the normed input.

llama.cpp rounds the activations of a matmul by the weight's type (Q8_0 blocks for MXFP4, Q5_0 and Q8_0, Q8_K for
Q4_K): ``mm`` does the same (``numerics.ggml_act``), so a matmul agrees with llama.cpp's to its summation order (~1e-6)
instead of the activations' rounding (~1e-2); ``q8=False`` multiplies the plain fp32 values (the model's math). The
router, the norms and the biases are F32.
"""

from collections.abc import Callable

import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig

from ..flint.ref import attention
from ..minicpm5.ref import Weight, mm, vector, weight
from ..moe import ref as moe_ref
from ..np_ops import f32, rms_norm, softmax
from ..qwen35.ref import rope_partial

# (the expert's activation: the gate's sigmoid slope and the limit of the gate and of up)
ALPHA = np.float32(1.702)
LIMIT = np.float32(7.0)


def embeddings(g: GGUFFile, tokens: np.ndarray) -> np.ndarray:
    """The token embeddings (T, H): the first layer's input."""
    return g.rows("token_embd.weight", tokens)


def projection(g: GGUFFile, name: str, x: np.ndarray, *, q8: bool = True) -> np.ndarray:
    """x (T, K) through the matmul ``name`` with its bias: x W^T + b."""
    return mm(x, weight(g, name + ".weight"), q8=q8) + vector(g, name + ".bias")


# ----------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------


def rope(x: np.ndarray, *, cfg: GptOssConfig, positions: np.ndarray) -> np.ndarray:
    """NeoX RoPE of x (T, heads, d) at ``positions`` (T,) with YaRN's frequencies, times YaRN's attention factor."""
    theta = np.asarray(positions, np.float64)[:, None] * cfg.rope_inv_freq()[None, :]
    return rope_partial(x, theta) * np.float32(cfg.rope_scale)


def attention_layer(g: GGUFFile, layer: int, *, cfg: GptOssConfig, xn: np.ndarray, positions: np.ndarray,
                    cache: tuple[np.ndarray, np.ndarray] | None = None, q8: bool = True) -> dict[str, np.ndarray]:
    """A layer's attention from its normed input xn (T, H) at consecutive ``positions``. ``cache``: the rotated K and the
    V (P, Hkv, d) of positions 0 .. P - 1 = positions[0] - 1 (``kr`` and ``v`` of earlier calls, concatenated); None:
    the positions start at 0. Returns the biased projections ``q`` / ``k`` / ``v`` (T, heads, d), the rotated and scaled
    ``qr`` / ``kr`` (``rope``), the heads' output ``o`` (T, Hq d) and ``y`` = o Wo^T + bias (T, H)."""
    b, T, hd = f"blk.{layer}.", len(xn), cfg.head_dim
    q, k, v = (projection(g, b + f"attn_{n}", xn, q8=q8).reshape(T, -1, hd) for n in ("q", "k", "v"))
    qr, kr = (rope(a, cfg=cfg, positions=positions) for a in (q, k))
    past_k, past_v = cache if cache is not None else (kr[:0], v[:0])
    assert len(past_k) == len(past_v) == int(positions[0]), "the cache holds the positions before the first one"
    o = attention(qr, np.concatenate([past_k, kr]), np.concatenate([past_v, v]), vector(g, b + "attn_sinks.weight"),
                  window=cfg.sliding_window if cfg.kinds[layer] == "swa" else None, q_pos=positions).reshape(T, -1)
    return {"q": q, "k": k, "v": v, "qr": qr, "kr": kr, "o": o, "y": projection(g, b + "attn_output", o, q8=q8)}


# ----------------------------------------------------------------------
# FFN
# ----------------------------------------------------------------------


def swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """llama.cpp's ``swiglu_oai`` of the biased gate and up: g sigmoid(1.702 g) (u + 1), g = min(gate, 7), u =
    clamp(up, -7, 7)."""
    x = np.minimum(f32(gate), LIMIT)
    with np.errstate(over="ignore"):  # (e^-(1.702 x) overflows to inf far below 0: x / inf = -0, as llama.cpp's)
        return x / (np.float32(1) + np.exp(ALPHA * -x)) * (np.clip(f32(up), -LIMIT, LIMIT) + np.float32(1))


def experts(g: GGUFFile, layer: int) -> Callable[[int], tuple]:
    """Expert e of a layer as (gate, up, down, gate's bias, up's, down's): rows e F .. (e + 1) F of ``ffn_gate_exps`` /
    ``ffn_up_exps``, e H .. (e + 1) H of ``ffn_down_exps`` (``Weight``: one expert's fp32 matrices at a time), row e of
    their biases."""
    b = f"blk.{layer}."
    F = g.tensor(b + "ffn_down_exps.weight").cols
    H = g.tensor(b + "ffn_gate_exps.weight").cols
    biases = [f32(g.tensor(b + f"ffn_{n}_exps.bias").dequantize()) for n in ("gate", "up", "down")]

    def get(e: int) -> tuple:
        return (*(weight(g, b + f"ffn_{n}_exps.weight", range(e * rows, (e + 1) * rows))
                  for n, rows in (("gate", F), ("up", F), ("down", H))), *(x[e] for x in biases))

    return get


def expert(x: np.ndarray, gate: Weight, up: Weight, down: Weight, gate_b: np.ndarray, up_b: np.ndarray,
           down_b: np.ndarray, *, q8: bool = True) -> np.ndarray:
    """An expert of x (T, H): a biased gate and up from one rounding of x, ``swiglu``, a biased down."""
    return mm(swiglu(mm(x, gate, q8=q8) + gate_b, mm(x, up, q8=q8) + up_b), down, q8=q8) + down_b


def router_logits(g: GGUFFile, layer: int, x: np.ndarray) -> np.ndarray:
    """The router's logits (T, E) of a layer's normed input x (T, H), without its bias (an F32 matmul)."""
    return mm(x, weight(g, f"blk.{layer}.ffn_gate_inp.weight"))


def router_bias(g: GGUFFile, layer: int) -> np.ndarray:
    """A layer's router bias (E,)."""
    return vector(g, f"blk.{layer}.ffn_gate_inp.bias")


def route(logits: np.ndarray, *, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The routed experts (T, k) of the biased logits (T, E), largest first (a tie: the lower id), and their weights, the
    softmax of their k logits."""
    lg = f32(logits)
    ids = np.argsort(-lg, axis=-1, kind="stable")[:, :k]
    return ids, softmax(np.take_along_axis(lg, ids, -1))


def rank_margin(logits: np.ndarray, *, k: int) -> np.ndarray:
    """(T,) the gap between the k-th and the (k + 1)-th largest biased logit: 0 for a tie, which either expert may
    win."""
    s = -np.sort(-f32(logits), axis=-1)
    return s[:, k - 1] - s[:, k]


def moe_block(g: GGUFFile, layer: int, x: np.ndarray, *, cfg: GptOssConfig, q8: bool = True) -> dict[str, np.ndarray]:
    """A layer's FFN of its normed input x (T, H): the router's ``logits`` and ``logits_biased`` (T, E), ``ids`` /
    ``weights`` (T, k) and ``out``, the routed experts' weighted sum (T, H)."""
    logits = router_logits(g, layer, x)
    biased = logits + router_bias(g, layer)
    ids, w = route(biased, k=cfg.n_experts_used)
    out = moe_ref.moe_ffn(x, ids, w, experts(g, layer), lambda x, *m: expert(x, *m, q8=q8))
    return {"logits": logits, "logits_biased": biased, "ids": ids, "weights": w, "out": out}


def layer(g: GGUFFile, index: int, x: np.ndarray, *, cfg: GptOssConfig, positions: np.ndarray,
          cache: tuple[np.ndarray, np.ndarray] | None = None, q8: bool = True) -> dict[str, np.ndarray]:
    """A whole layer on x (T, H) at consecutive ``positions`` (``cache``: ``attention_layer``'s): ``attn_norm``,
    ``attention_layer``'s tensors, ``ffn_inp``, ``ffn_norm``, ``moe_block``'s with the prefix ``ffn_``, ``l_out``."""
    b, eps = f"blk.{index}.", cfg.rms_norm_eps
    xn = rms_norm(x, vector(g, b + "attn_norm.weight"), eps)
    a = attention_layer(g, index, cfg=cfg, xn=xn, positions=positions, cache=cache, q8=q8)
    ffn_inp = f32(x) + a["y"]
    fn = rms_norm(ffn_inp, vector(g, b + "post_attention_norm.weight"), eps)
    f = moe_block(g, index, fn, cfg=cfg, q8=q8)
    return {"attn_norm": xn, **a, "ffn_inp": ffn_inp, "ffn_norm": fn, **{"ffn_" + k: v for k, v in f.items()},
            "l_out": ffn_inp + f["out"]}


# ----------------------------------------------------------------------
# Head
# ----------------------------------------------------------------------


def head_logits(g: GGUFFile, h: np.ndarray, *, cfg: GptOssConfig, rows: np.ndarray | None = None,
                step: int = 1 << 14, q8: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The final norm and the LM head of the last layer's output h (T, H): result_norm (T, H) and logits (T, V) (or of
    the vocabulary rows ``rows``), computed in pieces of ``step`` rows."""
    hn = rms_norm(h, vector(g, "output_norm.weight"), cfg.rms_norm_eps)
    t = g.tensor("output.weight")
    idx = np.arange(t.rows) if rows is None else np.asarray(rows)
    logits = np.empty((len(hn), len(idx)), np.float32)
    for lo in range(0, len(idx), step):
        sel = idx[lo:lo + step]
        logits[:, lo:lo + len(sel)] = mm(hn, Weight(g.rows("output.weight", sel, prefetch=False), t.qtype), q8=q8)
    return hn, logits
