"""The NPU's candidate arithmetic for MOSS-Image's DiT as rounding points on the official forward (``ref.py``'s classes):
the numerics reference of the NPU's DiT, its error measured against the official bf16 forward and against exact
arithmetic (fp32).

``Numerics`` switches each rounding point; its default is none: ``Forward`` is then the official forward bit for bit.
- ``w``: the GEMMs' weights rounded once to bfpN (blocks of 8 along K, one shared exponent, N - 8 signed mantissa bits:
  16 = bfp16ebs8, the MMUL's operand; 14 / 13 / 12 storage formats a core unpacks to bfp16 panels), the time MLP's and
  the modulations' left as they are (the host's); ``w_down`` the down projection's (``w_down_layers``: in those
  blocks only).
- ``a``: the GEMMs' A operands as bfp16 panels (blocks of 8 along K), made from the norms in fp32 with the modulation
  folded (one rounding); the residual stream bf16, each gated update added in fp32.
- ``c16``: the C tile rounded to bf16 after each 64-deep k-tile (``c16_k``: in the GEMMs of those K only).
- ``att``: Q (rotated in fp32, times log2(e) / sqrt(head_dim)) and K as bfp16 along the head dimension, P = 2^(s - max)
  as bfp16 along the keys (``p_exp``: "exact" rounded to bf16, kmath's vexp2 "chord" or "chord2",
  tests/operators/kmath_sim.py's emulation), V as bfp16 along the keys, the row sums of the bfp16 P, O / l in fp32.
- ``situ``: kmath.situ(prec="bf16") (kmath_sim's emulation of the kernel).
- ``f32``: the DiT in fp32 (exact arithmetic's stand-in).

``CONFIGS`` names the combinations measured for the DiT's arithmetic: ``all16`` (w, a, att, situ at bfp16, fp32 C),
``d8`` (all16 with bf16 C at K 3072, fp32 C in the down projection, P from chord2: the NPU's arithmetic but for its P,
one chord over integer references), and the single rounding points and narrower weights they are compared with.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from artlite.operators import kmath

from ..operators import kmath_sim
from . import ref

BF = torch.bfloat16
SITU = kmath.situ(32, beta=4.0, linear_beta=25.0, prec="bf16")
P_EXP = {"chord": kmath.exp2(32, bias=0, prec="chord"), "chord2": kmath.exp2(32, bias=0, prec="chord2")}


@dataclass(frozen=True)
class Numerics:
    """A configuration of the rounding points (module docstring)."""

    w: int | None = None
    w_down: int | None = None
    w_down_layers: tuple[int, ...] | None = None
    a: bool = False
    c16: bool = False
    c16_k: tuple[int, ...] | None = None
    att: bool = False
    p_exp: str = "exact"
    situ: bool = False
    f32: bool = False


ALL16 = Numerics(w=16, a=True, att=True, situ=True)
CONFIGS = {
    "ref": Numerics(), "f32": Numerics(f32=True),
    "w16": Numerics(w=16), "w14": Numerics(w=14), "w13": Numerics(w=13), "w12": Numerics(w=12),
    "a": Numerics(a=True), "c16": Numerics(c16=True), "att": Numerics(att=True), "situ": Numerics(situ=True),
    "att_chord": Numerics(att=True, p_exp="chord"), "att_chord2": Numerics(att=True, p_exp="chord2"),
    "all16": ALL16, "all16c": replace(ALL16, c16=True), "all16cq": replace(ALL16, c16=True, c16_k=(3072,)),
    "all14": replace(ALL16, w=14), "all13": replace(ALL16, w=13), "all12": replace(ALL16, w=12),
    "all16_down14": replace(ALL16, w_down=14),
    "d8": replace(ALL16, c16=True, c16_k=(3072,), p_exp="chord2"),
}


def bfp(x: torch.Tensor, bits: int = 16, dim: int = -1) -> torch.Tensor:
    """x rounded to bfp``bits``: blocks of 8 along ``dim`` (zero-padded to a multiple of 8), a shared exponent, signed
    ``bits`` - 8 bit mantissas, to nearest even; a positive maximum rounding past the mantissas' range raises the
    exponent (bfp16 = ``artlite.operators.bfp16.values``, bit for bit). fp32 values."""
    if dim not in (-1, x.ndim - 1):
        return bfp(x.transpose(dim, -1), bits).transpose(dim, -1)
    mb = bits - 8
    n = x.shape[-1]
    pad = (-n) % 8
    xf = F.pad(x.float(), (0, pad)) if pad else x.float()
    xf = xf.reshape(*xf.shape[:-1], -1, 8)
    amax = xf.abs().amax(-1, keepdim=True)
    _, e = torch.frexp(amax.clamp_min(2.0 ** -120))
    s = torch.ldexp(torch.ones_like(amax), (mb - 1) - e)
    m = torch.round(xf * s)
    lim = 2 ** (mb - 1) - 1
    over = m.amax(-1, keepdim=True) > lim
    m = torch.where(over, torch.round(xf * (s * 0.5)), m)
    s = torch.where(over, s * 0.5, s)
    y = (m.clamp(-(lim + 1), lim) / s + 0.0).reshape(*x.shape[:-1], n + pad)  # (+ 0: a zero mantissa is +0)
    return y[..., :n] if pad else y


def bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(BF).float()


def p_exp(x: torch.Tensor, kind: str) -> torch.Tensor:
    """P = 2^x (x <= 0) as the attention's softmax computes it: "exact" rounded to bf16, or kmath's vexp2 forms."""
    if kind == "exact":
        return bf(torch.exp2(x))
    x = x.clamp_min(-120.0)  # (kmath's valid range: 2^-120 is a zero here)
    return torch.from_numpy(kmath_sim.emulate(P_EXP[kind], x.numpy()).astype(np.float32))


def situ_bf16(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """kmath.situ(prec="bf16") of bf16 inputs (kmath_sim's emulation), bf16."""
    out = kmath_sim.situ_bf16(SITU, gate.float().numpy(), hidden.float().numpy())
    return torch.from_numpy(out.astype(np.float32)).to(BF)


def rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Forward:
    """The official forward of a DiT (``ref.MOSSImageTransformer``) at a ``Numerics`` configuration. Its rounded
    weights are made on first use and kept per configuration's weight format."""

    def __init__(self, dit: ref.MOSSImageTransformer, numerics: Numerics | None = None) -> None:
        self.dit, self.n = dit, numerics or Numerics()
        self._weights: dict[tuple[str, int | None], torch.Tensor] = {}

    def weight(self, name: str) -> torch.Tensor:
        """A GEMM's weight at the configuration's format (``name``: its parameter's)."""
        p = self.dit.get_parameter(name)
        n = self.n
        bits = n.w
        if n.w_down and ".proj.ffn_down." in name and (n.w_down_layers is None or
                                                        int(name.split(".")[1]) in n.w_down_layers):
            bits = n.w_down
        if n.f32:
            return p.float()
        if bits is None:
            return p
        key = (name, bits)
        if key not in self._weights:
            self._weights[key] = bfp(p, bits).to(BF)
        return self._weights[key]

    def linear(self, x: torch.Tensor, name: str, bias: bool = False) -> torch.Tensor:
        """x times the Linear ``name``'s weight (+ its bias) at the configuration: bf16 out (fp32 in f32 mode)."""
        n = self.n
        w = self.weight(f"{name}.weight")
        b = self.dit.get_parameter(f"{name}.bias") if bias else None
        if n.f32:
            return F.linear(x.float(), w, None if b is None else b.float())
        x = bfp(x).to(BF) if n.a else x.to(BF)
        if not n.c16 or (n.c16_k is not None and x.shape[-1] not in n.c16_k):
            return F.linear(x, w, b)
        return c16_linear(x, w, b)

    def act(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() if self.n.f32 else x

    def rms(self, x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor | None = None,
            shift: torch.Tensor | None = None) -> torch.Tensor:
        """RMSNorm (eps 1e-6) times w, then the modulation: the official bf16 order, else fp32 with one rounding."""
        if self.n.f32 or self.n.a:
            y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6) * w.float()
            if scale is not None:
                y = y * (1 + scale.float()) + shift.float()
            return y if self.n.f32 else y.to(BF)
        y = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w
        return y if scale is None else y * (1 + scale) + shift

    def residual(self, x: torch.Tensor, update: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        """x + update (times gate): the official bf16 order, fp32 (f32), or added in fp32 and rounded once (a)."""
        n = self.n
        if n.f32 or n.a:
            y = x.float() + update.float() * (1 if gate is None else gate.float())
            return y if n.f32 else y.to(BF)
        return x + (update if gate is None else update * gate)

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rope: torch.Tensor,
                  heads: int) -> torch.Tensor:
        shape = (*q.shape[:2], heads, q.shape[-1] // heads)
        n = self.n
        if n.f32:
            qq, kk = (rotate(t.reshape(shape).float(), rope).transpose(1, 2) for t in (q, k))
            return F.scaled_dot_product_attention(qq, kk, v.reshape(shape).float().transpose(1, 2)).transpose(1, 2) \
                .flatten(2)
        if not n.att:
            return ref._attention(q, k, v, rope.to(BF), heads)
        hd = shape[-1]
        c = math.log2(math.e) / math.sqrt(hd)
        Q = bfp(rotate(q.reshape(shape).float(), rope) * c)[0]  # (S, H, d)
        K = bfp(rotate(k.reshape(shape).float(), rope))[0]
        V = bfp(v.reshape(shape).float()[0], dim=0)  # (blocks of 8 keys)
        out = torch.empty(Q.shape[0], heads, hd)
        for h in range(heads):
            s = Q[:, h] @ K[:, h].T
            p = bfp(p_exp(s - s.amax(-1, keepdim=True), n.p_exp))
            out[:, h] = (p @ V[:, h]) / p.sum(-1, keepdim=True)
        return out.reshape(1, Q.shape[0], -1).to(BF)

    def situ(self, hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if self.n.f32:
            return ref._situ(hidden.float(), gate.float())
        return situ_bf16(hidden, gate) if self.n.situ else ref._situ(hidden, gate)

    def modulation(self, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The official modulations of timestep t (the host's arithmetic: not a rounding point)."""
        d = self.dit
        half = d.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
        phase = torch.tensor([t], dtype=torch.float32).double()[:, None] * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float()
        wd = d.time_embedding[0].weight.dtype
        time = d.time_embedding(emb.to(wd)).float()
        mod = d.shared_block_modulation(time.to(wd)).view(1, 6, -1)
        head = d.video_head_modulation(time.to(wd)).view(1, 2, -1)
        return (mod.float(), head.float()) if self.n.f32 else (mod, head)

    def text(self, context: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        """The text refiner of one sample's rows (1, L, text_dim) (``rope``: the text rows' fp32 RoPE)."""
        te = self.dit.text_embedder
        x = self.linear(self.act(context), "text_embedder.proj", bias=True)
        for i, blk in enumerate(te.blocks):
            p = f"text_embedder.blocks.{i}"
            q, k, v = self.linear(self.rms(x, blk.norm1.weight), f"{p}.qkv", bias=True).chunk(3, -1)
            q = self.rms(q.unflatten(-1, (blk.heads, -1)), blk.q_norm.weight).flatten(2)
            k = self.rms(k.unflatten(-1, (blk.heads, -1)), blk.k_norm.weight).flatten(2)
            x = self.residual(x, self.linear(self.attention(q, k, v, rope, blk.heads), f"{p}.proj", bias=True))
            y = self.rms(x, blk.norm2.weight)
            up, gate = self.linear(y, f"{p}.ffn_up", bias=True), self.linear(y, f"{p}.ffn_gate", bias=True)
            x = self.residual(x, self.linear(self.situ(up, gate), f"{p}.ffn_down", bias=True))
        return x

    def block(self, i: int, x: torch.Tensor, rope: torch.Tensor, mod: torch.Tensor) -> torch.Tensor:
        """Block i of the joint sequence x (1, S, dim) (``rope``: its fp32 RoPE, ``mod``: (1, 6, dim))."""
        blk, p = self.dit.layers[i], f"layers.{i}.proj"
        sa, ca, ga, sf, cf, gf = (m[:, None] for m in mod.unbind(1))
        y = self.rms(x, blk.norm1.weight, ca, sa)
        q = self.rms(self.linear(y, f"{p}.q").unflatten(-1, (blk.heads, -1)), blk.q_norm.weight).flatten(2)
        k = self.rms(self.linear(y, f"{p}.k").unflatten(-1, (blk.heads, -1)), blk.k_norm.weight).flatten(2)
        o = self.linear(self.attention(q, k, self.linear(y, f"{p}.v"), rope, blk.heads), f"{p}.o")
        x = self.residual(x, o, ga)
        y = self.rms(x, blk.norm2.weight, cf, sf)
        hidden, gate = self.linear(y, f"{p}.ffn_up_gate").chunk(2, -1)
        return self.residual(x, self.linear(self.situ(hidden, gate), f"{p}.ffn_down"), gf)

    @torch.no_grad()
    def __call__(self, latents: torch.Tensor, t: float, context: torch.Tensor,
                 skip: frozenset[int] = frozenset()) -> torch.Tensor:
        """The velocity (1, 128, h, w) fp32 of one sample's latents (1, 128, h, w) at timestep t, its text rows
        (1, L, text_dim), the blocks in ``skip`` skipped."""
        d = self.dit
        _, _, H, W = latents.shape
        rope = d.rope(H, W, context.shape[1], "cpu").float()
        mod, head = self.modulation(t)
        video = latents.flatten(2).transpose(1, 2).to(torch.float32 if self.n.f32 else BF).contiguous()
        video = self.linear(self.act(video), "video_embedder", bias=True)
        x = torch.cat((video, self.text(context.to(video.dtype), rope[:, H * W:]).to(video.dtype)), 1)
        for i in range(len(d.layers)):
            if i not in skip:
                x = self.block(i, x, rope, mod)
        x = self.rms(x[:, :H * W], d.final_norm_video.weight, head[:, 1, None], head[:, 0, None])
        x = self.linear(x, "final_linear_video")
        return x.float().transpose(1, 2).reshape(1, -1, H, W)


def c16_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """x w^T (+ b) with the fp32 C tile rounded to bf16 (nearest even) after each 64-deep k-tile, the bias its start
    (bf16 out)."""
    xf = x.float().reshape(-1, x.shape[-1])
    T, K, N = xf.shape[0], xf.shape[1], w.shape[0]
    nk = K // 64
    xs = xf.reshape(T, nk, 64).transpose(0, 1).contiguous()
    out = torch.empty(T, N)
    for n0 in range(0, N, 2048):
        n1 = min(n0 + 2048, N)
        part = torch.bmm(xs, w[n0:n1].float().reshape(n1 - n0, nk, 64).permute(1, 2, 0).contiguous())
        acc = torch.zeros(T, n1 - n0) if b is None else b[n0:n1].float().expand(T, -1).clone()
        bits = acc.view(torch.int32)
        for j in range(nk):
            acc.add_(part[j])
            bits.add_(0x7FFF + ((bits >> 16) & 1))
            bits.bitwise_and_(-65536)
        out[:, n0:n1] = acc
    return out.reshape(*x.shape[:-1], N).to(BF)
