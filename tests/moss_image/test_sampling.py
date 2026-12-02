"""MOSS-Image's sampling on the host (models.moss_image.sampling, sizes) against the official computation in torch
(ref.py): the scheduler's sigmas and timesteps bit for bit at every step count and several shifts, the initial noise
bit for bit (artlite._native.torch_randn: shapes, batches, partial last chunks, 64-bit seeds), the sizes and the
official app's presets (no NPU)."""

import numpy as np
import pytest
import torch

from models.moss_image.sampling import Scheduler, linspace, noise
from models.moss_image.sizes import PIXELS, RATIOS, check_size, fit_size

from . import ref

SHIFTS = (5.0, 1.0, 3.0, 7.3, 0.5, 12.0)


def bits(x: np.ndarray | torch.Tensor) -> np.ndarray:
    return np.asarray(x, np.float32).view(np.uint32)


def test_linspace() -> None:
    """torch.linspace's fp32 values at every length up to 1000, between the grids' ends."""
    for shift in SHIFTS:
        lower = shift / (1000 + shift - 1)
        for n in range(1, 1001):
            assert np.array_equal(bits(linspace(1.0, lower, n)), bits(torch.linspace(1, lower, n))), (shift, n)


@pytest.mark.parametrize("shift", SHIFTS)
def test_scheduler(shift: float) -> None:
    """The sigmas (the final 0 included) and timesteps of every step count 1 .. 1000 (the snapped grid shrinks a long
    run: equal lengths too)."""
    mine, theirs = Scheduler(shift=shift), ref.Scheduler(shift=shift)
    for steps in range(1, 1001):
        theirs.set_timesteps(steps)
        sigmas = mine.sigmas(steps)
        assert np.array_equal(bits(sigmas), bits(theirs.sigmas)), (shift, steps)
        assert np.array_equal(bits(mine.timesteps(sigmas)), bits(theirs.timesteps)), (shift, steps)
    assert len(Scheduler().sigmas(1000)) < 1001  # (duplicates dropped)


def test_scheduler_config() -> None:
    """The checkpoint's scheduler_config.json, and the official's refusals."""
    from artlite.model_config import moss_image_dir

    from ..model_files import require

    path = f"{moss_image_dir()}/scheduler/scheduler_config.json"
    require(path)
    assert Scheduler.from_config(path) == Scheduler(shift=5.0, training_shift=1.0, train_steps=1000)
    for bad in (Scheduler(shift=0.0), Scheduler(training_shift=-1.0)):
        with pytest.raises(ValueError, match="positive"):
            bad.sigmas(10)
    with pytest.raises(ValueError, match="positive"):
        Scheduler().sigmas(0)


def test_euler() -> None:
    """The official step's fp32 update, for every step of a run."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 128, 4, 3), np.float32)
    s = ref.Scheduler()
    s.set_timesteps(20)
    from models.moss_image.sampling import euler

    sigmas = Scheduler().sigmas(20)
    y = torch.from_numpy(x)
    for i, t in enumerate(s.timesteps):
        v = rng.standard_normal(x.shape, np.float32)
        y = s.step(torch.from_numpy(v), t, y)
        x = euler(x, v, sigmas[i], sigmas[i + 1])
        assert np.array_equal(bits(x), bits(y)), i


@pytest.mark.parametrize("shape", [(1, 128, 16, 16), (1, 128, 64, 64), (3, 128, 5, 7), (1, 16), (2, 17), (1, 37)])
@pytest.mark.parametrize("seed", [0, 42, 2**31 + 5, 2**32 + 42, 2**53 - 1, 2**64 - 1])
def test_noise(shape: tuple[int, ...], seed: int) -> None:
    """torch.randn of a CPU generator seeded with ``seed``, bit for bit (a batch's noise one draw of its shape)."""
    want = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)
    assert np.array_equal(bits(noise(seed, shape)), bits(want))


def test_noise_refusals() -> None:
    with pytest.raises(ValueError, match="seed"):
        noise(-1, (1, 128, 1, 1))
    with pytest.raises(ValueError, match="at least 16"):
        noise(0, (1, 15))


def test_sizes() -> None:
    """Positive multiples of 16, and the presets of the official app (``gradio_presets.fit_size``)."""
    check_size(16, 4096)
    for w, h in ((0, 512), (512, 8), (520, 512), (512, -16)):
        with pytest.raises(ValueError, match="multiples of 16"):
            check_size(w, h)
    assert fit_size(1048576, "1:1") == (1024, 1024)
    assert fit_size(262144, "1:1") == (512, 512)
    assert fit_size(4194304, "1:1") == (2048, 2048)
    assert fit_size(1048576, "16:9") == (1360, 768)
    assert fit_size(1572864, "2:3") == (1024, 1536)
    assert fit_size(262144, "1:8") == (176, 1456)
    for p in PIXELS:
        for r in RATIOS:
            w, h = fit_size(p, r)
            check_size(w, h)
            assert abs(w * h / p - 1) < 0.1 and abs(w / h / (int(r.split(":")[0]) / int(r.split(":")[1])) - 1) < 0.1
