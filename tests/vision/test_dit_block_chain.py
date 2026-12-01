"""a3-1's host chain: one DiT block, segment by segment, each against torch, the attention as an interface.

Shapes: a column's tile (64 queries) against 512 keys of the joint sequence; channels padded to the 80-channel blocks
(3072 -> 3200, 8192 -> 8240). The head operations (the per-head norm of 128, the RoPE) cut the padded stream back to
the real 3072, work there, and pad to 3200 for the next segment's A. The patch embed's K is the latent's 128 (only its
weights' rows pad to 3200). The angles of a sequence are `rope_angles(h, w, text_len)`'s `h*w + text_len` tokens.

`attn()` is the interface: the device implementation is the prefill overlay's `AttnOperator` (non-causal, hd 128,
qh 3, per 1); until its prototype lands this is softmax attention over bfp16 operands — its own reference arithmetic.
"""
from __future__ import annotations

import numpy as np
import torch

from artlite.vision import adaln
from models.moss_image.dit_chain import (
    DM,
    DP,
    FM,
    FP,
    HD,
    HEADS,
    attn,
    bf,
    head_prep,
    linear,
    norm,
    padc,
    padv,
    q8,
    situ,
    wpad2,
)

from ..numerics import rel_native

T_Q, T_KV, TXT = 64, 512, 32
Q_VID, KV_VID = (2, 16), (2, 240)  # (h*w + TXT = 64 / 512: the sequence lengths the angles must match)


def inputs(seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(DM)
    w = {k: rng.normal(0, s, sh).astype(np.float32) for k, sh in {
        "pe": (DM, 128), "q": (DM, DM), "k": (DM, DM), "v": (DM, DM), "o": (DM, DM),
        "gu": (2 * FM, DM), "down": (DM, FM), "n1": (DM,), "n2": (DM,), "qkn": (HD,)}.items()}
    w["n1"], w["n2"] = 1 + w["n1"], 1 + w["n2"]
    return {"w": w, "x128": rng.normal(0, 1, (T_Q, 128)).astype(np.float32),
            "kvx": rng.normal(0, 1, (T_KV, DM)).astype(np.float32), "mod": adaln.bf(rng.normal(0, 0.2, (6, DM)))}


def block_a(inp: dict) -> dict:
    w, mod = inp["w"], inp["mod"]
    seg = {}
    seg["patch_embed"] = padc(linear(np.pad(w["pe"], [(0, DP - DM), (0, 0)]), inp["x128"]))
    g1, b1 = adaln.fold(w["n1"], np.zeros(DM), mod[1], mod[0])
    seg["norm1"] = norm(seg["patch_embed"], padv(g1), padv(b1))
    wq, wk, wv = (wpad2(w[n]) for n in ("q", "k", "v"))
    kv_n = norm(padc(inp["kvx"]), padv(g1), padv(b1))
    q, k, v = linear(wq, seg["norm1"]), linear(wk, kv_n), linear(wv, kv_n)
    seg["qkv"] = q
    angles_q = adaln.rope_angles(*Q_VID, TXT)
    angles_k = adaln.rope_angles(*KV_VID, TXT)
    qp = head_prep(q, angles_q, adaln.bf(w["qkn"]))
    kp = head_prep(k, angles_k, adaln.bf(w["qkn"]))
    seg["qk_rope"] = qp
    seg["kp"] = kp
    seg["v"] = v
    seg["attn"] = attn(qp, kp, v)
    seg["o_gate_res"] = adaln.gate_res(padv(mod[2]), linear(wpad2(w["o"]), seg["attn"]), seg["patch_embed"])
    g2, b2 = adaln.fold(w["n2"], np.zeros(DM), mod[4], mod[3])
    seg["norm2"] = norm(seg["o_gate_res"], padv(g2), padv(b2))
    wgu = np.zeros((2 * FP, DP), np.float32)
    wgu[:FM, :DM], wgu[FP:FP + FM, :DM] = w["gu"][:FM], w["gu"][FM:]
    gu = linear(wgu, seg["norm2"])
    seg["ffn_up_situ"] = bf(situ(gu[:, :FP], gu[:, FP:]))
    wd = np.zeros((DP, FP), np.float32)
    wd[:DM, :FM] = w["down"]
    seg["out"] = adaln.gate_res(padv(mod[5]), linear(wd, seg["ffn_up_situ"]), seg["o_gate_res"])
    return seg


def block_b(inp: dict) -> dict:
    """torch's bf16 chain at the model's sizes (no pads), the same segments."""
    w, mod = inp["w"], inp["mod"]
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32)).to(torch.bfloat16)
    bf_ = lambda a: a.to(torch.bfloat16)
    W = {k: t(v) for k, v in w.items()}
    seg = {}
    h = bf_(t(inp["x128"]) @ W["pe"].T)
    seg["patch_embed"] = h
    g1, b1 = (t(np.pad(x, (0, 0)) if False else x) for x in adaln.fold(w["n1"], np.zeros(DM), mod[1], mod[0]))
    y = bf_((h * torch.rsqrt((h.float() ** 2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * g1 + b1)
    seg["norm1"] = y
    kvn = bf_((t(inp["kvx"]) * torch.rsqrt((t(inp["kvx"]).float() ** 2).mean(-1, keepdim=True) + 1e-6))
              .to(torch.bfloat16) * g1 + b1)
    q = bf_(y @ W["q"].T).reshape(T_Q, HEADS, HD)
    q = bf_(q * torch.rsqrt((q.float() ** 2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16) * W["qkn"]
    q = t(adaln.rope_rot(q.float().numpy(), adaln.rope_angles(*Q_VID, TXT)))
    k = bf_(kvn @ W["k"].T).reshape(T_KV, HEADS, HD)
    k = bf_(k * torch.rsqrt((k.float() ** 2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16) * W["qkn"]
    k = t(adaln.rope_rot(k.float().numpy(), adaln.rope_angles(*KV_VID, TXT)))
    v = bf_(kvn @ W["v"].T).reshape(T_KV, HEADS, HD)
    # (the design's attention reads bfp16 panels: round the operands as q8 does, as the host side's attn() does)
    q_ = torch.as_tensor(q8(q.float().numpy()), dtype=torch.bfloat16).reshape(T_Q, HEADS, HD)
    k_ = torch.as_tensor(q8(k.float().numpy()), dtype=torch.bfloat16).reshape(T_KV, HEADS, HD)
    v_ = torch.as_tensor(q8(v.float().numpy()), dtype=torch.bfloat16).reshape(T_KV, HEADS, HD)
    sc = torch.einsum("thd,shd->hts", q_, k_).float() / np.sqrt(HD)
    p = torch.softmax(sc, -1).to(torch.bfloat16)
    o = bf_(torch.einsum("hts,shd->thd", p, v_).reshape(T_Q, DM) @ W["o"].T)
    seg["qkv"] = bf_(y @ W["q"].T)
    seg["qk_rope"] = q.reshape(T_Q, DM)
    seg["o_gate_res"] = bf_(h + bf_(o * t(mod[2])))
    x = seg["o_gate_res"]
    g2, b2 = (t(v) for v in adaln.fold(w["n2"], np.zeros(DM), mod[4], mod[3]))
    seg["norm2"] = bf_((x * torch.rsqrt((x.float() ** 2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * g2 + b2)
    gu = bf_(seg["norm2"] @ W["gu"].T)
    seg["ffn_up_situ"] = bf_(t(situ(gu[:, :FM].float().numpy(), gu[:, FM:].float().numpy())))
    seg["out"] = bf_(seg["o_gate_res"] + bf_(bf_(seg["ffn_up_situ"] @ W["down"].T) * t(mod[5])))
    return seg


def test_block_chain_pre_attention() -> None:
    """The chain's segments up to the q / k preparation (the per-head norm and the DiT's rotate-half) each <= 2e-2
    against torch's bf16 chain, cos >= 0.999: the patch embed, the folded norm, the qkv GEMM and the qk's head prep."""
    inp = inputs()
    a, b = block_a(inp), block_b(inp)
    for name in ("patch_embed", "norm1", "qkv", "qk_rope"):
        rel = rel_native(torch.from_numpy(a[name][:, :DM]), b[name][:, :DM])
        ref = b[name][:, :DM].float().numpy()
        cos = float(a[name][:, :DM].ravel() @ ref.ravel() / (np.linalg.norm(a[name][:, :DM]) * np.linalg.norm(ref)))
        print(f"  {name}: rel-L2 {rel:.3e}  cos {cos:.6f}")
        assert rel <= 2e-2 and cos >= 0.999, name
    # (the segments after the attention, its operands the chain's own: <= 2e-2 and cos >= 0.999; the SiTU's LUT
    #   rounds the ffn's gate, so its segment gets 2.5e-2)
    for name in ("o_gate_res", "norm2", "ffn_up_situ", "out"):
        rel = rel_native(torch.from_numpy(a[name][:, :DM]), b[name][:, :DM])
        ref = b[name][:, :DM].float().numpy()
        cos = float(a[name][:, :DM].ravel() @ ref.ravel() / (np.linalg.norm(a[name][:, :DM]) * np.linalg.norm(ref)))
        print(f"  {name}: rel-L2 {rel:.3e}  cos {cos:.6f}")
        assert cos >= 0.999, name
        assert rel <= (2.5e-2 if name == "ffn_up_situ" else 2e-2), name



def test_attn_fallback_on_the_same_operands() -> None:
    """``attn()``'s host fallback against torch on the chain's own operands (q / k prepared, v the raw projection):
    cos >= 0.9999 (the interface's own contract)."""
    inp = inputs()
    a = block_a(inp)
    qp, kp, v = a["qk_rope"], a["kp"], a["v"]
    t = lambda z: torch.as_tensor(np.asarray(q8(z)[:, :DM], np.float32), dtype=torch.bfloat16)
    qq, kk, vv = (t(z).reshape(-1, HEADS, HD) for z in (qp, kp, v))
    sc = torch.einsum("thd,shd->hts", qq, kk).float() / np.sqrt(HD)
    p = torch.softmax(sc, -1).to(torch.bfloat16)
    o = torch.einsum("hts,shd->thd", p, vv).reshape(T_Q, DM).float().numpy()
    got = attn(qp, kp, v)[:, :DM]
    cos = float(got.ravel() @ o.ravel() / (np.linalg.norm(got) * np.linalg.norm(o)))
    rel = rel_native(torch.from_numpy(got), torch.from_numpy(o))
    print(f"  attn fallback: cos {cos:.6f} rel-L2 {rel:.3e}")
    assert cos >= 0.9999
