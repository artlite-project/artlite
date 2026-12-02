"""MOSS-Image's sampling on the host, the official pipeline's (``pipeline_moss_image.py``: ``MOSSImageScheduler``,
``MOSSImagePipeline.__call__``) bit for bit in fp32:

- ``Scheduler``: flow matching's Euler on the training project's snapped grid: ``steps`` sigmas
  ``shift v / (1 + (shift - 1) v)`` over ``linspace(1, shift / (1000 + shift - 1), steps)``, each replaced by the
  nearest of the 1000 training sigmas (ties to the lower), consecutive duplicates dropped (a step count can shrink),
  then a final 0; the timesteps are the sigmas times 1000. The official computes the grids with torch in fp32, whose
  ``linspace`` rounds ``start + step i`` (the first half) and ``end - step (n - 1 - i)`` (the second) once each
  (``linspace``).
- ``noise``: the latents' initial noise of a seed, ``torch.randn`` on a CPU generator (the official app's
  ``torch.Generator("cpu").manual_seed(seed)``) through ``artlite._native.torch_randn``.
- ``guided``: classifier-free guidance ``v_neg + g (v_pos - v_neg)`` and skip-layer guidance ``v + s (v_pos - v_skip)``
  (with guidance 1, ``v_skip + s (v_pos - v_skip)``), fp32 in the official's order.
- ``euler``: ``x + (sigma_next - sigma) v``, fp32.

The guidance windows: the negative branch skips ``uncond_skip_layers`` and the SLG branch runs while
``slg_start <= i / steps < slg_stop`` (``skip_active``), ``steps`` being the snapped grid's.
"""

import json
import math
from dataclasses import dataclass
from typing import Self

import numpy as np

from artlite import _native

F32 = np.float32


def linspace(start: float, end: float, n: int) -> np.ndarray:
    """torch.linspace(start, end, n) in fp32 bit for bit: step = (end - start) / (n - 1) in fp32, then each value
    rounded once from the exact start + step i (i < n / 2) or end - step (n - 1 - i)."""
    s, e = F32(start), F32(end)
    if n == 1:
        return np.array([s], F32)
    step = np.float64((e - s) / F32(n - 1))
    i = np.arange(n, dtype=np.float64)  # (step i and the sums exact in float64: one rounding, as torch's FMA)
    return np.where(i < n // 2, np.float64(s) + step * i, np.float64(e) - step * (n - 1 - i)).astype(F32)


def _grid(count: int, shift: float, total: int) -> np.ndarray:
    """``MOSSImageScheduler.set_timesteps``' ``grid`` in fp32 (the shift's scalars rounded to fp32 as torch's)."""
    v = linspace(1.0, shift / (total + shift - 1), count)
    return F32(shift) * v / (F32(1) + F32(shift - 1) * v)


@dataclass(frozen=True)
class Scheduler:
    """``MOSSImageScheduler``'s configuration (``scheduler/scheduler_config.json``): ``shift`` the sampling grid's,
    ``training_shift`` the training grid's."""

    shift: float = 5.0
    training_shift: float = 1.0
    train_steps: int = 1000

    @classmethod
    def from_config(cls, path: str) -> Self:
        with open(path) as f:
            c = json.load(f)
        return cls(shift=float(c.get("shift", 5.0)), training_shift=float(c.get("training_shift", 1.0)),
                   train_steps=int(c.get("num_train_timesteps", 1000)))

    def sigmas(self, steps: int) -> np.ndarray:
        """The sigmas of a run of ``steps`` steps, the final 0 included (fp32, at most steps + 1 of them)."""
        if steps < 1 or not self.shift > 0 or not self.training_shift > 0:
            raise ValueError("steps and shifts must be positive")
        total = self.train_steps
        want = _grid(steps, self.shift, total)
        training = _grid(total, self.training_shift, total)[::-1]
        upper = np.minimum(np.searchsorted(training, want, side="left"), total - 1)
        lower = np.maximum(upper - 1, 0)
        nearest = np.where(np.abs(want - training[lower]) <= np.abs(training[upper] - want), lower, upper)
        snapped = training[nearest]
        snapped = snapped[np.r_[True, snapped[1:] != snapped[:-1]]]  # (torch.unique_consecutive)
        return np.append(snapped, F32(0))

    def timesteps(self, sigmas: np.ndarray) -> np.ndarray:
        """The DiT's timesteps of a run's sigmas (without the final 0): sigma times the training steps, fp32."""
        return sigmas[:-1] * F32(self.train_steps)


def noise(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    """``torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed))`` (fp32): a batch's noise is one draw
    of its whole shape, as the official's."""
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed {seed}: 0 .. 2^64 - 1")
    if math.prod(shape) < 16:
        raise ValueError(f"noise of shape {shape}: at least 16 values (torch draws fewer through another path)")
    out = np.empty(math.prod(shape), F32)
    _native.torch_randn(seed, out)
    return out.reshape(shape)


def skip_active(step: int, steps: int, start: float, stop: float) -> bool:
    """Whether step ``step`` of ``steps`` (the snapped grid's count) is inside the skipping window."""
    return start <= step / steps < stop


def guided(pos: np.ndarray, neg: np.ndarray | None, skip: np.ndarray | None, *, cfg_scale: float,
           slg_scale: float) -> np.ndarray:
    """The step's velocity from its branches (fp32 each): ``neg`` the negative branch (None without CFG), ``skip`` the
    positive branch with the SLG layers skipped (None outside the SLG window or without SLG)."""
    v = pos if neg is None else neg + F32(cfg_scale) * (pos - neg)
    if skip is not None:
        v = (skip if neg is None else v) + F32(slg_scale) * (pos - skip)
    return v


def euler(latents: np.ndarray, velocity: np.ndarray, sigma: np.float32, sigma_next: np.float32) -> np.ndarray:
    """One Euler step: ``latents + (sigma_next - sigma) velocity`` (fp32)."""
    return latents + F32(sigma_next - sigma) * velocity
