"""The numerics reference of MOSS-Image's DiT (numerics.py): at no rounding point the official forward bit for bit
(every part: patch embedding, text refiner, blocks, skipped blocks, head); its roundings as Artlite's (bfp16 as
``artlite.operators.bfp16``, the bf16 C tile per k-tile); each configuration of ``CONFIGS`` runs, its error ordered as
its rounding (a tiny random DiT, no NPU). On the checkpoint (slow) the official forward bit for bit at 256², and the
velocity error of the NPU's arithmetic within its measured range."""

import os

import numpy as np
import pytest
import torch

from artlite.model_config import moss_image_dir
from artlite.operators import bfp16

from ..model_files import require
from ..numerics import rel
from . import ref
from .numerics import CONFIGS, Forward, Numerics, bfp, c16_linear


def official(dit: torch.nn.Module, latents: torch.Tensor, t: float, context: torch.Tensor,
             skip: frozenset[int] = frozenset()) -> torch.Tensor:
    with torch.no_grad():
        return dit(latents, torch.tensor(t), context.to(torch.bfloat16), skip_layers=tuple(skip)).sample.float()


@pytest.fixture(scope="module")
def tiny() -> ref.MOSSImageTransformer:
    """A random DiT whose GEMMs all have K a multiple of 64 (the bf16 C tile's k-tiles)."""
    return ref.tiny_transformer(1, layers=6, dim=64, heads=4, text_dim=64)


def inputs(seed: int, h: int = 3, w: int = 5, text: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 128, h, w, generator=g), torch.randn(1, text, 64, generator=g).bfloat16().float()


@pytest.mark.parametrize("skip", [frozenset(), frozenset({2}), frozenset({0, 5})])
def test_official(tiny: ref.MOSSImageTransformer, skip: frozenset[int]) -> None:
    lat, ctx = inputs(0)
    for t in (999.0, 412.5, 1.0):
        got, want = Forward(tiny)(lat, t, ctx, skip), official(tiny, lat, t, ctx, skip)
        assert np.array_equal(got.numpy().view(np.uint32), want.numpy().view(np.uint32)), (t, skip)


def test_roundings() -> None:
    """bfp16 as the production's host rounding; the bf16 C tile as a 64-deep k-tile loop rounding to nearest even."""
    g = torch.Generator().manual_seed(3)
    x = torch.randn(64, 256, generator=g) * torch.logspace(-30, 30, 256)
    x[0, :8] = 0
    x[1, :8] = torch.tensor([127.5, -1, 0, 0, 0, 0, 0, 0]) * 2.0 ** -6  # (a maximum that rounds to 128)
    want = bfp16.values(x.numpy())
    assert np.array_equal(bfp(x).numpy().view(np.uint32), want.view(np.uint32))
    a, w, b = (torch.randn(*s, generator=g).bfloat16() for s in ((5, 192), (7, 192), (7,)))
    c = b.float().double().expand(5, -1).clone()
    for k in range(0, 192, 64):
        c = torch.tensor(np.asarray((c + a[:, k:k + 64].double() @ w[:, k:k + 64].double().T).float().bfloat16().float(),
                                    np.float32)).double()
    assert torch.equal(c16_linear(a, w, b).float(), c.float())


def test_configs(tiny: ref.MOSSImageTransformer) -> None:
    """Every configuration runs; f32 is near the official, narrower weights are worse (against exact arithmetic)."""
    lat, ctx = inputs(1)
    exact = Forward(tiny, CONFIGS["f32"])(lat, 500.0, ctx)
    errors = {}
    for name, n in CONFIGS.items():
        v = Forward(tiny, n)(lat, 500.0, ctx, frozenset({3}))
        assert torch.isfinite(v).all() and v.shape == lat.shape, name
        errors[name] = rel(v, Forward(tiny, CONFIGS["f32"])(lat, 500.0, ctx, frozenset({3})))
    assert errors["f32"] == 0 and errors["ref"] < 0.05, errors
    assert errors["w12"] > errors["w13"] > errors["w14"] > errors["w16"], errors
    assert errors["all12"] > errors["all16"], errors
    assert rel(exact, official(tiny, lat, 500.0, ctx)) < 0.05


# (the velocity's relative distance from the official at 128², t 600, random text rows: measured f32 7.7%, all16 13.5%,
# d8 17.2%: 1.8x and 2.2x exact arithmetic's own distance)
BOUNDS = {"f32": 0.10, "all16": 0.18, "d8": 0.22}


@pytest.mark.slow
def test_checkpoint() -> None:
    """The checkpoint's DiT at 128² (64 image rows, 41 text rows; ~2 min, the roundings emulated eagerly): the official
    forward bit for bit with no rounding point; exact arithmetic (f32), all16 and the NPU's (``d8``) within their
    measured distances from the official velocity (``BOUNDS``)."""
    path = os.path.join(moss_image_dir(), "transformer")
    require(path)
    dit = ref.load_transformer(path)
    g = torch.Generator().manual_seed(11)
    lat = torch.randn(1, 128, 8, 8, generator=g)
    ctx = (torch.randn(1, 41, 4096, generator=g) * 2).bfloat16().float()
    want = official(dit, lat, 600.0, ctx)
    assert torch.equal(Forward(dit)(lat, 600.0, ctx), want)
    for name, bound in BOUNDS.items():
        err = rel(Forward(dit, CONFIGS[name])(lat, 600.0, ctx), want)
        assert err < bound, (name, err)
    assert Numerics() == CONFIGS["ref"]
