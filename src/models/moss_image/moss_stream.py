"""The DiT's parts outside its 42 blocks, on the host: the text projection and the head.

The official model (`MOSSImageTransformer`) turns the text encoder's last hidden states (4096) into the joint
sequence's *text rows* (``text_embedder``: a 4096 -> 3072 Linear, then two blocks of the MHA-24's 3072-dim pre-norm
attention and SiTU feed-forward, non-causal over the text alone), concatenates them after the video rows
(``x = cat(video, text)``), and after the blocks reads the video rows only through its head (``final_norm_video``,
the step's ``video_head_modulation`` scale and shift, ``final_linear_video``: 3072 -> the latents' 128).

Both are small host work (23 text tokens: 5 GFLOP a block) and both are the official arithmetic: bf16 operands and
out (``adaln.bf`` after each op, as a bf16 torch tensor rounds), fp32 accumulation. The text rows then enter the
chain's bf16 stream and the GEMMs' bfp16 operands like every other row; the head reads the chain's last block
output. The rope is the joint sequence's (`adaln.rope_angles`: the video rows turn on (f = the text length, h, w)
and the text ones on f alone; the text projection reads the text rows' slice).
"""

from __future__ import annotations

import numpy as np

from artlite.vision import adaln

from . import moss_plan as P
from .moss_image import checkpoint_tensors

TEXT_DIM = 4096  # (the text encoder's last hidden: the transformer config's text_dim)
TEXT_FFN = P.F_MODEL  # (the text blocks' feed-forward width: the config's ffn_dim)
TEXT_BLOCKS = 2
HEADS = 24  # (the block attention's heads: the text blocks' too)
HD = P.D_MODEL // HEADS  # (128: a head, its 64 rotated pairs)
EPS = 1e-6
LATENT = 16  # (a pixel per 16 of the frame: the VAE's 8 and its latent patch 2 x 2)
LATENT_CHANNELS = 128  # (the DiT's latent channels: the VAE's 32, patchified 2 x 2)

TEXT_NAMES = ("text_embedder.proj.weight", "text_embedder.proj.bias")
BLOCK_NAMES = tuple(f"text_embedder.blocks.{b}.{n}" for b in range(TEXT_BLOCKS) for n in
                    ("norm1.weight", "norm2.weight", "q_norm.weight", "k_norm.weight", "qkv.weight", "qkv.bias",
                     "proj.weight", "proj.bias", "ffn_gate.weight", "ffn_gate.bias", "ffn_up.weight", "ffn_up.bias",
                     "ffn_down.weight", "ffn_down.bias"))
HEAD_NAMES = ("final_norm_video.weight", "final_linear_video.weight")


def latent_grid(height: int, width: int) -> tuple[int, int]:
    """A frame's latent rows and columns (the pipeline's ``vae_scale_factor`` 16: the VAE's 8 x the latent patch 2 x 2)."""
    assert height % LATENT == 0 and width % LATENT == 0, (height, width)
    return height // LATENT, width // LATENT


def image_tokens(height: int, width: int) -> int:
    """The video rows of a frame: one latent per 16 x 16 pixels."""
    h, w = latent_grid(height, width)
    return h * w


def joint_angles(height: int, width: int, text_len: int, rows: int) -> np.ndarray:
    """The joint sequence's rope angles (``rows`` = the video tokens + the text's, the text padded): the video rows'
    phases (r 0, f = ``text_len``, h / w centred), the text ones' (r 0, f their index, h and w 0), then the padding's
    rows as rows of text would be (their queries are masked and their outputs dropped: the values matter only as
    cache slots the scoring never reads)."""
    h, w = latent_grid(height, width)
    img = image_tokens(height, width)
    angles = adaln.rope_angles(h, w, text_len)
    assert len(angles) == img + text_len
    if rows > len(angles):  # (the padded text rows: f = their index, as a text row's own phase)
        bands = 1.0 / (1e4 ** (np.arange(16, dtype=np.float64) / 16))
        pad = np.zeros((rows - len(angles), 4 * 16), np.float64)
        pad[:, 16:32] = np.arange(text_len, text_len + rows - len(angles))[:, None] * bands[None, :]
        angles = np.concatenate((angles, pad))
    return angles


# ---- the text projection ---------------------------------------------------------------------------------------------

def _rms(x: np.ndarray, gamma: np.ndarray, eps: float = EPS) -> np.ndarray:
    """A pre-norm RMSNorm of the last axis (the official ``_RMSNorm``): fp32 arithmetic, bf16 out, then the gamma's bf16
    multiply, bf16 out."""
    a = 1.0 / np.sqrt((np.asarray(x, np.float32) ** 2).mean(-1, keepdims=True) + eps)
    return adaln.bf(adaln.bf(np.asarray(x, np.float32) * a) * np.asarray(gamma, np.float32))


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A bf16 ``nn.Linear`` as torch's CPU kernel: bf16 operands, fp32 accumulate, bf16 out."""
    return adaln.bf(np.asarray(x, np.float32) @ np.asarray(w, np.float32).T + np.asarray(b, np.float32))


def _rotate(x: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """The rotate-half of a head of 128 over the pairs (k, k + 64) with the rows' 64 phases (the official ``_rotate``):
    the first half turns by cos, the other by sin, bf16 out."""
    x = np.asarray(x, np.float32)
    c = np.cos(angles).astype(np.float32)
    s = np.sin(angles).astype(np.float32)
    mid = (1,) * (x.ndim - 2)
    cos = np.concatenate((c, c), -1).reshape(len(c), *mid, HD)
    sin = np.concatenate((s, s), -1).reshape(len(s), *mid, HD)
    a, b = x[..., :HD // 2], x[..., HD // 2:HD]
    return adaln.bf(x * cos + np.concatenate((-b, a), -1) * sin)


def _attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """The text blocks' MHA-24 over the text (non-causal, no padding: every text row every text row): the per-head
    norm's outputs rotated, softmax(q k / sqrt(hd)) v in fp32 from bf16 operands, bf16 out."""
    h = len(q)
    q, k, v = (np.asarray(a, np.float32).reshape(h, HEADS, HD) for a in (q, k, v))
    q, k = _rotate(q, angles), _rotate(k, angles)
    q, k, v = (a.transpose(1, 0, 2) for a in (q, k, v))  # (heads, rows, dims)
    sc = np.einsum("htd,hsd->hts", q, k) / np.sqrt(HD)
    e = np.exp(sc - sc.max(-1, keepdims=True))
    p = adaln.bf(e / e.sum(-1, keepdims=True))
    o = np.einsum("hts,hsd->thd", p, v).reshape(h, HEADS * HD)  # (thd: rows, heads, dims)
    return adaln.bf(o)


def _situ(hidden: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """SiTU (the official ``_situ(hidden, gate)``): bf16 inputs, one rounding out."""
    h, g = (np.asarray(a, np.float32) for a in (hidden, gate))
    return adaln.bf((4.0 * np.tanh(g / 4.0) * (1.0 / (1.0 + np.exp(-g)))) * (25.0 * np.tanh(h / 25.0)))


class TextProjection:
    """The checkpoint's ``text_embedder``: the 4096 -> 3072 Linear and the two blocks, on the text rows."""

    def __init__(self, path: str) -> None:
        self.t = checkpoint_tensors(path, TEXT_NAMES + BLOCK_NAMES)

    def block(self, b: int, x: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """One text block: the pre-norm attention (q / k normed per head and rotated, MHA-24) then the SiTU ffn."""
        p = f"text_embedder.blocks.{b}."
        t, x = self.t, np.asarray(x, np.float32)
        y = _rms(x, t[p + "norm1.weight"])
        q, k, v = np.split(_linear(y, t[p + "qkv.weight"], t[p + "qkv.bias"]), 3, -1)
        q = _rms(q.reshape(len(q), HEADS, HD), t[p + "q_norm.weight"]).reshape(len(q), HEADS * HD)
        k = _rms(k.reshape(len(k), HEADS, HD), t[p + "k_norm.weight"]).reshape(len(k), HEADS * HD)
        att = _linear(_attention(q, k, v, angles), t[p + "proj.weight"], t[p + "proj.bias"])
        x = adaln.bf(x + att)
        y = _rms(x, t[p + "norm2.weight"])
        up = _linear(y, t[p + "ffn_up.weight"], t[p + "ffn_up.bias"])
        gate = _linear(y, t[p + "ffn_gate.weight"], t[p + "ffn_gate.bias"])
        return adaln.bf(x + _linear(_situ(up, gate), t[p + "ffn_down.weight"], t[p + "ffn_down.bias"]))

    def __call__(self, hidden: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """The text encoder's last hidden (text rows, 4096) and their rope angles (text rows, 64) -> the joint
        sequence's text rows (3072), bf16 values."""
        x = _linear(adaln.bf(hidden), self.t["text_embedder.proj.weight"], self.t["text_embedder.proj.bias"])
        for b in range(TEXT_BLOCKS):
            x = self.block(b, x, np.asarray(angles, np.float32))
        return x


# ---- the head -------------------------------------------------------------------------------------------------------

class Head:
    """The checkpoint's head: the final RMSNorm's gamma and the 3072 -> 128 Linear, on the video rows."""

    def __init__(self, path: str) -> None:
        t = checkpoint_tensors(path, HEAD_NAMES)
        self.gamma, self.w = (np.asarray(t[n], np.float32) for n in HEAD_NAMES)

    def __call__(self, x_rows: np.ndarray, mod: np.ndarray) -> np.ndarray:
        """The video rows' head: the final RMSNorm, the step's head modulation (``x * (1 + scale) + shift``), the
        3072 -> 128 Linear. ``x_rows`` (video tokens, 3072) bf16 values, ``mod`` (2, 3072) bf16 -> the latents
        (video tokens, 128), bf16 values."""
        x = _rms(x_rows, self.gamma)
        x = adaln.bf(x * (1.0 + np.asarray(mod, np.float32)[1]) + np.asarray(mod, np.float32)[0])
        return adaln.bf(np.asarray(x, np.float32) @ self.w.T)
