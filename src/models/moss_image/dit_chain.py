"""The DiT block's arithmetic on the host side, segment by segment: the reference the chain's segments are judged by.

The shapes are the design's: the channels padded to the 80-channel blocks (3072 -> 3200, 8192 -> 8240); the head
operations (the per-head RMSNorm of the 128, the DiT's rotate-half) on the *real* 3072 dims, their inputs cut back
from the padded stream and their results padded again for the next GEMM's A. The patch embed's K is the latent's 128
(only its weights' rows pad). A norm's rms is over the model's 3072 (the design's record), not the padded row.

``attn()`` is the interface: its device implementation is the prefill overlay's ``AttnOperator`` (non-causal,
``Shape(hd=128, qh=3, per=1)``; each part of the joint chunk holds up to 2 048 rows,
``moss_attn_chunk.parts``); the host fallback is softmax attention over the bfp16 operands, the operator's own
reference arithmetic.
"""

import numpy as np
from ml_dtypes import bfloat16 as mlbf

from artlite.vision import adaln
from artlite.vision import layout as L

DM, DP = 3072, 3200
FM, FP = 8192, 8240
HEADS, HD = 24, 128


def q8(x: np.ndarray) -> np.ndarray:
    """The bfp16 rounding of a row (the panels' operands)."""
    x = np.asarray(x, np.float32)
    return L.unblocks(L.blocks(np.ascontiguousarray(x.reshape(*x.shape[:-1], -1, 8)))).reshape(x.shape)


def bf(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float32).astype(mlbf).astype(np.float32)


def linear(w: np.ndarray, a: np.ndarray) -> np.ndarray:
    """A GEMM as the design runs it: bfp16 operands, fp32 accumulate, bf16 out."""
    return bf(q8(a) @ q8(np.asarray(w, np.float32)).T)


def padv(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32).ravel()
    return np.pad(v, (0, DP - v.size))


def padc(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return np.pad(x, [(0, 0), (0, DP - x.shape[1])])


def wpad2(w: np.ndarray) -> np.ndarray:
    """A (out, in) weight padded to (DP, DP) (the pads zero)."""
    return np.pad(np.asarray(w, np.float32), [(0, DP - w.shape[0]), (0, DP - w.shape[1])])


def patch_embed(w_pe: np.ndarray, x128: np.ndarray) -> np.ndarray:
    """The latents' 128 channels per token to the model's width: a Linear whose K is 128 (its rows pad to 3200)."""
    return padc(linear(np.pad(np.asarray(w_pe, np.float32), [(0, DP - DM), (0, 0)]), np.asarray(x128, np.float32)))


def norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``adaln.apply``: (x / rms) * g + b, the modulation folded into g / b, one bf16 rounding; the rms over the real
    ``DM`` dims (the design's record), not the padded row."""
    ms = (np.asarray(x, np.float32)[:, :DM] ** 2).mean(-1)
    return adaln.apply(x, g, b, mean_square=ms)


def head_prep(x: np.ndarray, angles: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The padded stream's real dims as the heads of 128, each head's RMSNorm (``adaln.head_rms``), then the DiT's
    rotate-half (``adaln.rope_rot``; ``angles`` from ``adaln.rope_angles``: ``h*w + text_len`` tokens), padded to 3200."""
    y = adaln.head_rms(np.asarray(x, np.float32)[:, :DM].reshape(-1, HEADS, HD), g)
    y = adaln.rope_rot(y, angles)
    out = np.zeros((len(x), DP), np.float32)
    out[:, :DM] = y.reshape(len(x), DM)
    return out


def attn(q: np.ndarray, k: np.ndarray, v: np.ndarray, *, chunk: int = 4096) -> np.ndarray:
    """THE INTERFACE: the joint sequence's attention (the queries ``q``, the keys ``k`` and values ``v`` of the padded
    streams). Each chunk of ``chunk`` queries attends to the *whole* KV (the prefill operator's non-causal semantics:
    ``Kind.NONCAUSAL``, ``Shape(hd=128, qh=3, per=1)``; ``chunk`` is the fallback's own query block and does not
    change the result). Host fallback (below): softmax attention over the bfp16 operands, per head — the operator's
    own reference arithmetic."""
    kk = q8(k)[:, :DM].reshape(-1, HEADS, HD).transpose(1, 0, 2)
    vv = q8(v)[:, :DM].reshape(-1, HEADS, HD).transpose(1, 0, 2)
    out = np.zeros((len(q), DP), np.float32)
    for c0 in range(0, len(q), chunk):
        qq = q8(q[c0:c0 + chunk])[:, :DM].reshape(-1, HEADS, HD).transpose(1, 0, 2)
        sc = np.einsum("htd,hsd->hts", qq, kk) / np.sqrt(HD)
        e = np.exp(sc - sc.max(-1, keepdims=True))
        p = bf(e / e.sum(-1, keepdims=True))
        o = np.einsum("hts,hsd->thd", p, vv).reshape(-1, DM)  # (thd: tokens, heads, dims already)
        out[c0:c0 + chunk, :DM] = o
    return out


def situ(hidden: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """SiTU: (4 tanh(gate / 4) * sigmoid(gate)) * (25 tanh(hidden / 25)), the design's LUT grid."""
    return (4.0 * np.tanh(gate / 4.0) * (1 / (1 + np.exp(-gate))) * (25.0 * np.tanh(hidden / 25.0))).astype(np.float32)


def gate_res(gate: np.ndarray, delta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``x + sub(x) * gate`` with the sub the identity (the DiT's): bf16 in and out (``adaln.gate_res``)."""
    return adaln.gate_res(np.asarray(gate, np.float32), delta, x)
