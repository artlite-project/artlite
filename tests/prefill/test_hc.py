"""Qwen4's HC mixers in a prefill (``artlite.prefill.hc``) on the decode image (``decode.hc``'s regions), against the
dequantized GGUF rows: the down GEMM split over K per column (``GemmQdOperator``'s ``a_split``: each column's partial
sums of every row over its K slice), the up GEMM on the row-group tiles (a block per stream)."""

import numpy as np
import pytest
import torch

from artlite.decode.hc import MIXERS
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.operators.fused import Library
from artlite.prefill.hc import gemm as HG

from ..common import to_numpy, to_torch
from ..numerics import rel_native
from .test_gemm import _image, _run, _tol, _twin

LAYERS = (0,)


def _f32(g: object, name: str) -> torch.Tensor:
    t = g.tensor(name)
    return torch.from_numpy(np.asarray(t.dequantize(), np.float32).reshape(t.rows, t.cols))


@pytest.mark.parametrize("T", [256, 64])
@pytest.mark.parametrize("m", ["a", "f"])
def test_down(T: int, m: str) -> None:
    g, img, W = _image("qwen4", "", "", LAYERS)
    H, hc = img.cfg.hidden_size, img.cfg.hc
    region = img.region(0, f"hcd_{m}")
    pitch = HG.down_pitch(region, T)
    gm = HG.down(img, region, T, pitch=pitch)
    lib = Library("t_hc_down", [gm.op, _twin(gm.op)]).compile().load()
    A = (torch.randn(gm.op.M, COLS * region.K, generator=torch.Generator().manual_seed(T)) * 0.5).bfloat16()
    Aq = to_torch(bfp16.from_panels(bfp16.to_panels(to_numpy(A)), gm.op.M, COLS * region.K))
    C = _run(lib, gm.op, A, W, gm.w_off)[:T].float()
    D = _f32(g, f"blk.0.hc_{MIXERS[m]}_down_inject.weight")
    n = D.shape[0]
    h8 = H // COLS
    for c in range(COLS):
        k = np.concatenate([s * H + h8 * c + np.arange(h8) for s in range(hc)])
        want = Aq[:T, region.K * c:region.K * (c + 1)] @ D[:, k].T
        got = C[:, pitch * c:pitch * c + n]
        assert rel_native(got, want) < _tol(region.K), (c, rel_native(got, want))


@pytest.mark.parametrize("T", [256, 64])
def test_up(T: int) -> None:
    g, img, W = _image("qwen4", "", "", LAYERS)
    H, hc, rank = img.cfg.hidden_size, img.cfg.hc, img.cfg.hc_rank
    region = img.region(0, "hcu_a")
    pitch = HG.up_pitch(region)
    gm = HG.up(img, region, T, pitch=pitch)
    lib = Library("t_hc_up", [gm.op, _twin(gm.op)]).compile().load()
    A = (torch.randn(gm.op.M, rank, generator=torch.Generator().manual_seed(T)) * 0.5).bfloat16()
    Aq = to_torch(bfp16.from_panels(bfp16.to_panels(to_numpy(A)), gm.op.M, rank))
    C = _run(lib, gm.op, A, W, gm.w_off)[:T].float()
    U = _f32(g, "blk.0.hc_attn_up.weight")
    h8, blk = H // COLS, region.blocks[0].tiles * region.blocks[0].G * region.blocks[0].R
    for c in range(COLS):
        for s in range(hc):
            want = Aq[:T] @ U[s * H + h8 * c + np.arange(h8)].T
            got = C[:, pitch * c + blk * s:pitch * c + blk * s + h8]
            assert rel_native(got, want) < _tol(rank), (c, s, rel_native(got, want))
