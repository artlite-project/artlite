"""A DiT block's chain on one tile of the overlay (m 64 of a column's tokens) against torch: the ops MOSS-Image's block
runs, at the shapes the DiT design runs them (channels padded to the overlay's 80-channel blocks: 3072 -> 3200,
8192 -> 8240; heads of 128 padded to role s's 160), on the slice of the joint sequence whose keys the attention reads
(4352 keys = 4096 video + 256 text; 64 queries).

Arm A is the design's side in numpy: every GEMM's operands rounded to the bfp16 panels the streams carry, the fp32
accumulator the MMULs leave, every output rounded to bf16 as the C tile is. Arm B is torch's bf16 chain (the
pipeline's). The gate is rel-L2 <= 0.02 and cos >= 0.999 on the block's output; the pads are free (zeros in, zeros out).
"""

from __future__ import annotations

import numpy as np
import torch

from artlite.vision import layout as L

from ..numerics import rel_native

VID, TXT = 4096, 256  # (the joint sequence: video tokens, then the text ones)
NQ = 64  # (a tile: one column's share of 4352 tokens / 68)
D, F, H, HD = 3072, 8192, 24, 128  # (the DiT's dim / ffn / heads / head dim)
DP, FP, HDP = 3200, 8240, 160  # (padded: 80-channel blocks; a head of 160, the role-s geometry)
AP = H * HDP  # 3840: the attention's own width (24 heads of 160, 48 blocks of 80)
TXT_D = 4096


def q(x: np.ndarray) -> np.ndarray:
    """x rounded to bfp16ebs8 blocks of 8 along the last dim (the streams' operands)."""
    x = np.asarray(x, np.float32)
    return L.unblocks(L.blocks(np.ascontiguousarray(x.reshape(*x.shape[:-1], -1, 8)))).reshape(x.shape)


def bf16(x: np.ndarray) -> np.ndarray:
    """x rounded to bf16 (nearest even)."""
    return torch.as_tensor(np.asarray(x, np.float32)).to(torch.bfloat16).float().numpy()


def padc(a: np.ndarray, n: int) -> np.ndarray:
    a = np.asarray(a, np.float32)
    return np.pad(a, [(0, 0), (0, n - a.shape[1])])


def padv(v: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(v, np.float32).ravel()
    return np.pad(v, (0, n - v.size))


def rms(x: np.ndarray, g: np.ndarray, b: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """The apply's arithmetic (``adaln.apply``): (x / rms) * g + b, one bf16 rounding."""
    a = 1.0 / np.sqrt((np.asarray(x, np.float32) ** 2).mean(-1, keepdims=True) + eps)
    return bf16(np.asarray(x, np.float32) * a * np.asarray(g, np.float32) + np.asarray(b, np.float32))


def gemm(w: np.ndarray, a: np.ndarray) -> np.ndarray:
    """A GEMM as the design runs it: bfp16 operands, fp32 accumulate, bf16 out (the C tile)."""
    return bf16(q(a) @ q(np.asarray(w, np.float32)).T)


def pad_heads(w: np.ndarray, *, out: bool = True) -> np.ndarray:
    """A (H * HD, D) projection's weights at the attention's width: each head's 128 dims at its 160 block's start."""
    w = np.asarray(w, np.float32)
    if out:
        o = np.zeros((AP, DP), np.float32)
        o.reshape(H, HDP, DP)[:, :HD, :D] = w.reshape(H, HD, D)
        return o
    o = np.zeros((DP, AP), np.float32)
    o[:D].reshape(D, H, HDP)[:, :, :HD] = w.reshape(D, H, HD)
    return o


def pad_kv(x: np.ndarray) -> np.ndarray:
    """A sequence's (N, H * HD) k / v at the attention's width (the heads' pads zero)."""
    x = np.asarray(x, np.float32)
    o = np.zeros((len(x), AP), np.float32)
    o.reshape(len(x), H, HDP)[:, :, :HD] = x.reshape(len(x), H, HD)
    return o


def head_norm(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Per-head RMSNorm of the real 128 dims (the pad dims of a head of 160 stay zero), g the head's weights."""
    x = np.asarray(x, np.float32).reshape(*x.shape[:-1], H, -1)
    real = x[..., :HD]
    a = 1.0 / np.sqrt((real ** 2).mean(-1, keepdims=True) + 1e-5)
    out = np.zeros_like(x)
    out[..., :HD] = bf16(bf16(real * a) * np.asarray(g, np.float32).ravel()[:HD])
    return out.reshape(*x.shape[:-2], -1)


def angles(height: int, width: int, text_len: int, n: int, *, base: float = 1e4) -> np.ndarray:
    """The joint sequence's 64 phases ((r, f, h, w) * 16 bands each), the first n tokens: video then text."""
    bands = 1.0 / (base ** (np.arange(16, dtype=np.float64) / 16))
    h, w = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    img = np.stack([np.zeros_like(h), np.full_like(h, text_len), h, w], -1).reshape(-1, 4).astype(np.float64)
    img[:, 2] -= (height - 1) / 2
    img[:, 3] -= (width - 1) / 2
    txt = np.zeros((text_len, 4))
    txt[:, 1] = np.arange(text_len)
    return (np.concatenate((img, txt))[:n][:, :, None] * bands[None, None, :]).reshape(n, 64)


def rope(x: np.ndarray, ang: np.ndarray, rot: int = 128) -> np.ndarray:
    """Rotate-half over the first rot channels of each head (``pipeline_moss_image._rotate``): x cos + (-b, a) sin."""
    x = np.asarray(x, np.float32).copy()
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    half = rot // 2
    mid = (1,) * (x.ndim - 2)  # (a head / head axis between the tokens and the dims)
    cos = np.concatenate((c, c), -1).reshape(c.shape[0], *mid, rot)
    sin = np.concatenate((s, s), -1).reshape(s.shape[0], *mid, rot)
    a, b = x[..., :half], x[..., half:rot]
    x[..., :rot] = x[..., :rot] * cos + np.concatenate((-b, a), -1) * sin
    return bf16(x)


def situ(hidden: np.ndarray, gate: np.ndarray) -> np.ndarray:
    return (4.0 * np.tanh(gate / 4.0) * (1 / (1 + np.exp(-gate))) * (25.0 * np.tanh(hidden / 25.0))).astype(np.float32)


def inputs(seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(D)
    w = {k: rng.normal(0, s, shape).astype(np.float32) for k, shape in {
        "q": (D, D), "k": (D, D), "v": (D, D), "o": (D, D), "gu": (2 * F, D), "down": (D, F),
        "n1": (D,), "n2": (D,), "qkn": (HD,), "knn": (HD,)}.items()}
    w["n1"], w["n2"] = 1 + w["n1"], 1 + w["n2"]
    return {"w": w, "x": rng.normal(0, 1, (NQ, D)).astype(np.float32),
            "kv": rng.normal(0, 1, (VID + TXT, D)).astype(np.float32), "mod": bf16(rng.normal(0, 0.2, (6, D)))}


def arm_a(inp: dict) -> np.ndarray:
    """The design's chain: padded channels, bfp16 operands, the residual epilogues' gated adds."""
    w, mod = inp["w"], inp["mod"]
    x = padc(inp["x"], DP)
    y = rms(x, padv(w["n1"], DP) * (1 + padv(mod[1], DP)), padv(mod[0], DP))
    qh = head_norm(gemm(pad_heads(w["q"]), y), padv(w["qkn"], HDP)).reshape(NQ, H, HDP)
    ang = angles(64, 64, TXT, NQ)
    qh = rope(qh, ang).reshape(NQ, AP)
    kk = head_norm(pad_kv(inp["kv"]), padv(w["knn"], HDP)).reshape(VID + TXT, H, HDP)
    kk = rope(kk, angles(64, 64, TXT, VID + TXT)).reshape(VID + TXT, AP)
    vv = pad_kv(inp["kv"])
    out = np.zeros((NQ, AP), np.float32)
    for hh in range(H):
        qs = qh[:, hh * HDP:(hh + 1) * HDP]
        ks = kk[:, hh * HDP:(hh + 1) * HDP]
        sc = qs @ ks.T / np.sqrt(HD)  # (the pad dims of q and k are zero: the dot is the real 128)
        p = np.exp(sc - sc.max(-1, keepdims=True))
        out[:, hh * HDP:(hh + 1) * HDP] = bf16(p / p.sum(-1, keepdims=True)) @ vv[:, hh * HDP:(hh + 1) * HDP]
    x = bf16(x + bf16(gemm(pad_heads(w["o"], out=False), out) * padv(mod[2], DP)))
    y = rms(x, padv(w["n2"], DP) * (1 + padv(mod[4], DP)), padv(mod[3], DP))
    wgu = np.zeros((2 * FP, DP), np.float32)
    wgu[:F, :D], wgu[FP:FP + F, :D] = w["gu"][:F], w["gu"][F:]
    gu = gemm(wgu, y)
    a = bf16(situ(gu[:, :FP], gu[:, FP:]))  # (the pad channels of hid and gate are zero: situ(0, 0) = 0)
    wd = np.zeros((DP, FP), np.float32)
    wd[:D, :F] = w["down"]
    return bf16(x + bf16(gemm(wd, a) * padv(mod[5], DP)))


def arm_b(inp: dict) -> np.ndarray:
    """torch's bf16 chain at the model's sizes (3072 / 8192 / heads of 128), the pipeline's semantics."""
    w, mod = inp["w"], inp["mod"]
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32)).to(torch.bfloat16)
    W = {k: t(v) for k, v in w.items()}
    x = t(inp["x"])
    y = (x * torch.rsqrt((x.float() ** 2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    y = (y * W["n1"] * (1 + t(mod[1])) + t(mod[0])).to(torch.bfloat16)
    qh = (y @ W["q"].T).to(torch.bfloat16).reshape(NQ, H, HD)
    qh = ((qh * torch.rsqrt((qh.float() ** 2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16) * W["qkn"])
    qh = t(rope(qh.float().numpy(), angles(64, 64, TXT, NQ)))
    kk = t(inp["kv"]).reshape(VID + TXT, H, HD)
    kk = ((kk * torch.rsqrt((kk.float() ** 2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16) * W["knn"])
    kk = t(rope(kk.float().numpy(), angles(64, 64, TXT, VID + TXT)))
    vv = t(inp["kv"]).reshape(VID + TXT, H, HD)
    sc = torch.einsum("thd,shd->hts", qh, kk).float() / np.sqrt(HD)
    p = torch.softmax(sc, -1).to(torch.bfloat16)
    o = torch.einsum("hts,shd->thd", p, vv).reshape(NQ, D)
    x = (x + ((o @ W["o"].T).to(torch.bfloat16) * t(mod[2])).to(torch.bfloat16)).to(torch.bfloat16)
    y = (x * torch.rsqrt((x.float() ** 2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    y = (y * W["n2"] * (1 + t(mod[4])) + t(mod[3])).to(torch.bfloat16)
    gu = (y @ W["gu"].T).to(torch.bfloat16)
    a = t(situ(gu[:, :F].float().numpy(), gu[:, F:].float().numpy()))
    d = (a @ W["down"].T).to(torch.bfloat16)
    return (x + (d * t(mod[5])).to(torch.bfloat16)).to(torch.bfloat16).float().numpy()


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_dit_block_padded_matches_torch() -> None:
    """The design's padded, bfp16-operand chain against torch's bf16: rel-L2 <= 0.02 and cos >= 0.999."""
    inp = inputs()
    a, b = arm_a(inp), arm_b(inp)
    r, c = rel_native(a[:, :D], b), cos(a[:, :D], b)
    print(f"  block: rel-L2 {r:.3e}  cos {c:.6f}")
    assert r <= 0.02 and c >= 0.999


def test_dit_block_pads_are_free() -> None:
    """The pad channels and the heads' pad dims carry zeros: a pad that leaked into a real channel would move the block."""
    a = arm_a(inputs(seed=6))
    assert np.abs(a[:, D:]).max() == 0.0, "a padded channel is nonzero"
