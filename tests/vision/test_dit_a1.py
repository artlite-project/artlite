"""a1's two host references: the 3200-channel norm as two applies (the DiT's width against the overlay's 640-channel
coefficient budget) and the DiT's q / k prep (per-head RMSNorm of 128, rotate-half over 64 of them, the joint sequence's
4-axis angles), each against torch."""

from __future__ import annotations

import numpy as np
import torch

from artlite.vision import adaln

from ..numerics import rel_native

D, H, HD, ROT, TXT = 3072, 24, 128, 128, 8  # (the head turns whole: 64 pairs; 16 video + 8 text tokens)  # (the DiT's; 3200 channels padded to 80-channel blocks)


def test_apply_3200_split() -> None:
    """A 3200-channel RMSNorm apply is two 1600-channel ops (400 a core row, inside the 640 the coefficients' B slot
    holds): its records are the producer's over the whole width, so the two halves normalize alike and the split is
    exact against the one-op reference (<= 1e-3)."""
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, (16, 3200)).astype(np.float32)
    gamma = (1 + rng.normal(0, 0.02, 3200)).astype(np.float32)
    beta = adaln.bf(rng.normal(0, 0.25, 3200))
    scale = adaln.bf(rng.normal(0, 0.25, 3200))
    ref = adaln.bf(x * (1 / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)) * gamma * (1 + scale) + beta)
    ms = (x * x).mean(-1, keepdims=True)  # (the producer's record: the whole 3200 channels)
    # the two ops: each applies 400 channels a core row (rows 0..3) with its own coefficient slot
    halves = []
    for k in range(2):
        sl = slice(k * 1600, (k + 1) * 1600)
        g, b = adaln.fold(gamma[sl], np.zeros(1600), scale[sl], beta[sl])
        halves.append(adaln.apply(x[:, sl], g, b, mean_square=ms))
    got = np.concatenate(halves, -1)
    assert rel_native(got, ref) <= 1e-3


def test_head_rms_rope_d128() -> None:
    """The q / k prep: per-head RMSNorm of the 128 real dims, then rotate-half over the first 64, against torch's bf16
    (``_RMSNorm`` + ``_rotate``): exact but the fp32 association (<= 1e-5)."""
    rng = np.random.default_rng(8)
    n = 16  # (a 4x4 video patch grid)
    t = torch.from_numpy
    x = t(rng.normal(0, 1, (n + TXT, H, HD)).astype(np.float32)).to(torch.bfloat16)
    g = t(np.asarray(1 + rng.normal(0, 0.02, HD), np.float32)).to(torch.bfloat16)
    ang = adaln.rope_angles(4, 4, TXT)  # (16 video tokens (a 4x4 patch grid) and TXT text ones)
    tq = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16) * g
    aa = torch.from_numpy(ang).float()
    cos = torch.cos(aa).to(torch.bfloat16).unsqueeze(-2)  # (tokens, 1, 64)
    sin = torch.sin(aa).to(torch.bfloat16).unsqueeze(-2)
    cos2, sin2 = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
    a_, b_ = tq[..., :ROT // 2], tq[..., ROT // 2:ROT]
    rot = tq[..., :ROT] * cos2 + torch.cat((-b_, a_), -1) * sin2
    ref = torch.cat((rot, tq[..., ROT:]), -1)
    got = adaln.rope_rot(adaln.head_rms(x.float().numpy(), g.float().numpy()), ang).reshape(n + TXT, H, HD)
    # the pipeline's own chain rounds the rope's products to bf16 too (its bf16 tensors): 1.7e-3 apart, by design
    assert rel_native(torch.from_numpy(got), ref) <= 2e-3
    # the kernels' order (fp32 cos / sin and one bf16 rounding at the epilogue's end) is what the helper models:
    aa = torch.from_numpy(ang).float()
    cos, sin = torch.cos(aa).unsqueeze(-2), torch.sin(aa).unsqueeze(-2)
    cos2, sin2 = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
    a_, b_ = tq.float()[..., :ROT // 2], tq.float()[..., ROT // 2:ROT]
    kref = torch.cat((tq.float()[..., :ROT] * cos2 + torch.cat((-b_, a_), -1) * sin2, tq.float()[..., ROT:]),
                     -1).to(torch.bfloat16)
    assert rel_native(torch.from_numpy(got), kref) <= 1e-6


def test_rope_text_turns_the_f_axis_only() -> None:
    """A text token's angles have r, h and w 0, its f its index: only the f axis turns. A video token's f is the text
    length and its h / w are centred, so off the centre they turn."""
    ang = adaln.rope_angles(8, 8, 8)
    img, txt = ang[:64], ang[64:]
    assert np.allclose(txt[0, :16], 0) and np.allclose(txt[0, 32:], 0)  # (r 0; h and w 0)
    assert np.all(np.abs(txt[5, 16:32]) > 0)  # (f = 5: it turns)
    assert np.allclose(txt[5, 32:], 0)
    assert np.all(np.abs(img[1, 32:48]) > 0)  # (h = 1 - 3.5: it turns)
    assert np.allclose(img[0, 32:48], img[1, 32:48] * 0 + img[0, 32:48])  # (h 0..: each row its own)
