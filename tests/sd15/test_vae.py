"""sd15's VAE decoder (``models.sd15.vae``) on the NPU: its resnet blocks, upsamplers and mid attention per level
vs torch."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from ml_dtypes import bfloat16

from artlite.operators.design import COLS
from artlite.vision import design as D
from artlite.vision import layout as L
from artlite.vision.builder import Builder
from artlite.vision.device import VisionDevice
from artlite.vision.layers import DTensor, alloc, free
from artlite.vision.levels import ImageLevel
from artlite.vision.ops import Gemm
from models.sd15 import vae

from ..numerics import rel_native


def q(x: torch.Tensor) -> torch.Tensor:
    """bfp16ebs8 rounding along the last axis (blocks of 8)."""
    return torch.from_numpy(L.unblocks(L.blocks(x.float().reshape(*x.shape[:-1], -1, 8)))).reshape(x.shape)


def qconv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """torch's conv on the operands as the NPU holds them (bfp16 x and w over the input channels, bf16 bias)."""
    xq = q(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    wq = q(w.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    return F.conv2d(xq, wq, None if b is None else b.bfloat16().float(), padding=1)


def _rand_resnet(p: str, cin: int, cout: int) -> dict:
    g = torch.Generator().manual_seed(5)
    w = {p + "norm1.weight": 1 + 0.2 * torch.randn(cin, generator=g), p + "norm1.bias": 0.2 * torch.randn(cin, generator=g),
         p + "conv1.weight": torch.randn(cout, cin, 3, 3, generator=g) / (9 * cin) ** 0.5,
         p + "conv1.bias": 0.1 * torch.randn(cout, generator=g),
         p + "norm2.weight": 1 + 0.2 * torch.randn(cout, generator=g), p + "norm2.bias": 0.2 * torch.randn(cout, generator=g),
         p + "conv2.weight": torch.randn(cout, cout, 3, 3, generator=g) / (9 * cout) ** 0.5,
         p + "conv2.bias": 0.1 * torch.randn(cout, generator=g)}
    if cin != cout:
        w[p + "conv_shortcut.weight"] = torch.randn(cout, cin, 1, 1, generator=g) / cin ** 0.5
        w[p + "conv_shortcut.bias"] = 0.1 * torch.randn(cout, generator=g)
    return w


def dtensor_bytes(t: DTensor, x: np.ndarray, ch: vae.Chans) -> np.ndarray:
    """The host's x (1, C, H, H) as t's bands' DDR images ([band][col][80-channel block][tile][``layout.ct_bytes``]: C
    tiles of the stored channels ``ch``)."""
    lv, P, ct = t.lv, ch.P, L.ct_bytes(64)
    xt = ch.pad(np.asarray(vae.tokens(x, lv), np.float32).transpose(2, 0, 1)).transpose(1, 2, 0)  # (COLS, tokens, P)
    # (band, col, cb80, t, rb, cb, tok, ch)
    v = xt.reshape(COLS, lv.nb, lv.ntile, 8, 8, P // 80, 10, 8).transpose(1, 0, 5, 2, 3, 6, 4, 7)
    out = np.zeros((lv.nb, COLS, P // 80, lv.ntile, ct), np.uint8)
    out[..., :64 * 160] = v.astype(bfloat16).reshape(lv.nb, COLS, P // 80, lv.ntile, -1).view(np.uint8)
    return out.reshape(lv.nb, -1)


def write_dtensor(bd: Builder, t: DTensor, x: np.ndarray, ch: vae.Chans) -> None:
    for b, v in enumerate(dtensor_bytes(t, x, ch)):
        bd.image(t.band(b), v)


def read_dtensor(npu: VisionDevice, t: DTensor, ch: vae.Chans) -> np.ndarray:
    """t's real channels as (1, C, H, H)."""
    lv, P, ct = t.lv, ch.P, L.ct_bytes(64)
    raw = np.stack([npu.read(t.band(b), COLS * t.nbytes) for b in range(lv.nb)])
    raw = raw.reshape(lv.nb, COLS, P // 80, lv.ntile, ct)
    v = np.ascontiguousarray(raw[..., :64 * 160]).view(bfloat16)
    # (col, band, t, rb, tok, cb80, cb, ch)
    y = v.reshape(lv.nb, COLS, P // 80, lv.ntile, 8, 10, 8, 8).transpose(1, 0, 3, 4, 6, 2, 5, 7)
    return vae.from_tokens(y.astype(np.float32).reshape(COLS, -1, P)[..., ch.phys()], lv)


def _input(bd: Builder, x: torch.Tensor, lv: ImageLevel, name: str) -> DTensor:
    """x as a DTensor the host writes, with its GroupNorm records (a copy op per band: K 0, x as the residual)."""
    ch = vae.chans(x.shape[1])
    t = DTensor(lv, ch.P, name)
    write_dtensor(bd, t, x, ch)
    rec = bd.mem.alloc(4 * D.OCH, top=True)
    for b in range(lv.nb):
        xb = vae.load(bd, t, b)
        y = alloc(bd, lv, ch.P)
        g = Gemm(m=64, ntile=lv.ntile, K=0, N=ch.P, x=0, y=y.addr, out="bf16", res=xb.addr, stats="gn", rec=rec,
                 gsize=ch.gsize, ch_step=ch.stride, ch_real=ch.per, tsplit=4 // ch.slices, stf=vae.stf(b, lv.nb))
        bd.gemm(g, None, None, name=f"{name}.st.{g.stf}")
        free(bd, y)
        free(bd, xb)
    t.rec = vae.records(bd, rec, ch=ch, name=name + ".st.rec")
    return t


@pytest.mark.parametrize("H, cin, cout", [(64, 512, 512), (128, 512, 512), (256, 512, 256),
                                         (512, 256, 128), (512, 128, 128)])
def test_resnet(npu: VisionDevice, H: int, cin: int, cout: int) -> None:
    """The decoder's ResnetBlock2D on a level (GN1 + SiLU, conv1, GN2 + SiLU, conv2 + x or the 1x1 shortcut; the
    halves' statistics joined): within 1.5e-2 of the fp32 reference."""
    from . import ref as reference
    torch.manual_seed(2)
    p, lv = f"r{H}.{cin}.{cout}.", vae.LEVELS[H]
    w = _rand_resnet(p, cin, cout)
    x = torch.randn(1, cin, H, H)
    bd = Builder(npu)
    out = vae.resnet(bd, w, p, _input(bd, x, lv, p + "x"), cin=vae.chans(cin), cout=vae.chans(cout), eps=1e-6,
                     name=p + "y")
    bd.op({}, {})
    npu.run(bd.transaction())
    err = rel_native(read_dtensor(npu, out, vae.chans(cout)), reference.resnet(w, p, x, eps=1e-6))
    print(f"H {H} {cin} -> {cout}: rel err {err:.3e}")
    assert err < 1.5e-2


@pytest.mark.parametrize("H, C", [(64, 512), (256, 256)])
def test_upsample(npu: VisionDevice, H: int, C: int) -> None:
    """The decoder's upsampler (nearest 2x in the drains into the next level's image, then its 3x3 conv): within 8e-3
    of torch on the bfp16 operands."""
    torch.manual_seed(3)
    p, lv = f"u{H}.", vae.LEVELS[H]
    x = torch.randn(1, C, H, H)
    w = {p + "conv.weight": torch.randn(C, C, 3, 3) / (9 * C) ** 0.5, p + "conv.bias": torch.randn(C) * 0.1}
    bd = Builder(npu)
    ch = vae.chans(C)
    xd = DTensor(lv, ch.P, p + "x")
    write_dtensor(bd, xd, x, ch)
    y = vae.upsample(bd, w, p, xd, ch=ch, name=p + "y")
    bd.op({}, {})
    npu.run(bd.transaction())
    up = F.interpolate(x.bfloat16().float(), scale_factor=2.0, mode="nearest")
    err = rel_native(read_dtensor(npu, y, ch), qconv(up, w[p + "conv.weight"], w[p + "conv.bias"]))
    print(f"H {H} -> {2 * H}: rel err {err:.3e}")
    assert err < 8e-3


def test_mid_attention(npu: VisionDevice) -> None:
    """The decoder's mid-block attention on the 64 level (GroupNorm, q / k / v, the d-512 attention over all 4096
    pixels, proj_attn + x): within 1.5e-2 of the fp32 reference."""
    from . import ref as reference
    torch.manual_seed(6)
    p, C, lv = "m.", 512, vae.LEVELS[64]
    g = torch.Generator().manual_seed(8)
    w = {p + "group_norm.weight": 1 + 0.2 * torch.randn(C, generator=g), p + "group_norm.bias": 0.2 * torch.randn(C, generator=g)}
    for n in ("to_q.", "to_k.", "to_v.", "to_out.0."):
        w[p + n + "weight"] = torch.randn(C, C, generator=g) / C ** 0.5
        w[p + n + "bias"] = 0.1 * torch.randn(C, generator=g)
    x = torch.randn(1, C, 64, 64)
    bd = Builder(npu)
    out = vae.mid_attention(bd, w, p, _input(bd, x, lv, "ma.x"), eps=1e-6, name="ma")
    bd.op({}, {})
    npu.run(bd.transaction())
    ref = reference.VaeDecoder.attention(type("R", (), {"w": w, "EPS": 1e-6})(), p, x)
    err = rel_native(read_dtensor(npu, out, vae.chans(C)), ref)
    print(f"rel err {err:.3e}")
    assert err < 1.5e-2
