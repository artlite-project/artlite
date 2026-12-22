"""MOSS-Image's time conditioning on the host (models.moss_image.modulation) against the official DiT's in torch
(ref.MOSSImageTransformer.forward's): the sinusoid bit for bit at every timestep of the training grid; each Linear,
given the official's input, equal to torch's bf16 result in all but a few values (torch sums in another order: one
bf16 rounding step apart where a sum lies near a rounding boundary); the whole chain from the timesteps (no NPU)."""

import os
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from artlite.hf_model import HfModel
from artlite.lora import Diff, Dora, Pair
from artlite.model_config import moss_image_dir
from models.moss_image.modulation import Modulation, bf16, embedding
from models.moss_image.sampling import Scheduler

from ..model_files import require
from ..numerics import rel


@pytest.fixture(scope="module")
def checkpoint() -> tuple[Modulation, HfModel]:
    path = os.path.join(moss_image_dir(), "transformer")
    require(path)
    hf = HfModel(path)
    return Modulation(hf), hf


def official_embedding(timesteps: np.ndarray) -> torch.Tensor:
    """The official forward's sinusoid (``times`` -> ``embedding``)."""
    times = torch.as_tensor(timesteps, dtype=torch.float32).reshape(-1)
    half = 128
    freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
    phase = times.double()[:, None] * freq
    return torch.cat((phase.cos(), phase.sin()), -1).float()


def test_embedding() -> None:
    """Bit for bit at every timestep the scheduler can give (the 1000 training sigmas times 1000)."""
    s = Scheduler()
    timesteps = s.timesteps(s.sigmas(1000))
    timesteps = np.union1d(timesteps, np.arange(1, 1001, dtype=np.float32))
    assert np.array_equal(embedding(timesteps).view(np.uint32), official_embedding(timesteps).numpy().view(np.uint32))


def torch_linear(hf: HfModel, name: str, x: torch.Tensor) -> torch.Tensor:
    w = torch.from_numpy(np.array(hf.hf_array(f"{name}.weight"))).view(torch.bfloat16)
    b = torch.from_numpy(np.array(hf.hf_array(f"{name}.bias"))).view(torch.bfloat16)
    return F.linear(x.to(torch.bfloat16), w, b)


def test_linears(checkpoint: tuple[Modulation, HfModel]) -> None:
    """Each Linear (and SiLU) of the chain given the official's input: >= 99.9% of the values torch's (measured: 99.96%
    and more), the rest a rounding step away (relative L2 <= 1e-4; measured <= 4e-5)."""
    mod, hf = checkpoint
    s = Scheduler()
    timesteps = np.concatenate([s.timesteps(s.sigmas(50)), [1.0, 1000.0]]).astype(np.float32)
    x = official_embedding(timesteps).to(torch.bfloat16)
    with torch.no_grad():
        h0 = torch_linear(hf, "time_embedding.0", x)
        h1 = F.silu(h0)
        t = torch_linear(hf, "time_embedding.2", h1).float()
        steps = [("time_embedding.0", x, h0), ("time_embedding.2", h1, t),
                 ("shared_block_modulation", t, torch_linear(hf, "shared_block_modulation", t)),
                 ("video_head_modulation", t, torch_linear(hf, "video_head_modulation", t))]
    silu = bf16(h0.float().numpy() / (np.float32(1) + np.exp(-h0.float().numpy())))
    assert np.array_equal(silu, h1.float().numpy())  # (SiLU: fp32, then bf16)
    for name, inp, want in steps:
        got, want = mod.linear(inp.float().numpy(), name), want.float().numpy()
        assert (got == want).mean() >= 0.999 and rel(got, want) <= 1e-4, (name, (got == want).mean(), rel(got, want))


def test_changes(checkpoint: tuple[Modulation, HfModel]) -> None:
    """LoRAs' changes of a Linear's weights (a pair, a DoRA after it) and bias: the Linear of the changed weights."""
    _, hf = checkpoint
    name, rng = "video_head_modulation", np.random.default_rng(0)
    w = np.asarray(hf.tensor(f"{name}.weight").dequantize(), np.float32)
    bias = hf.tensor(f"{name}.bias").dequantize().reshape(-1)
    pair = Pair((1e-3 * rng.standard_normal((len(w), 4))).astype(np.float32),
                rng.standard_normal((4, w.shape[1])).astype(np.float32), 0.5)
    norm = np.linalg.norm(w, axis=1, keepdims=True).astype(np.float32)
    dora = Dora(replace(pair, scale=-1.0), 1.1 * norm, 1.0)
    diff = Diff(0.1 * bias, 2.0)
    changes = {f"{name}.weight": [pair, dora], f"{name}.bias": [diff], "blk.0.norm1.weight": [diff]}
    x = bf16(rng.standard_normal((3, w.shape[1])).astype(np.float32))
    got = Modulation(hf, changes).linear(x, name)
    first = w + 0.5 * pair.up @ pair.down
    second = 1.1 * norm / np.linalg.norm(first, axis=1, keepdims=True) * (first - pair.up @ pair.down)
    assert rel(got, x @ second.T + 1.2 * bias) < 2e-3  # (bf16's rounding)


def test_modulation(checkpoint: tuple[Modulation, HfModel]) -> None:
    """The whole chain from a 50-step run's timesteps: the blocks' (S, 6, 3072) and the head's (S, 2, 3072)
    modulations: >= 99.7% of the values the official's (measured 99.87%), relative L2 <= 2e-4 (a flipped rounding in
    the time MLP reaches many of the next Linear's sums)."""
    mod, hf = checkpoint
    s = Scheduler()
    timesteps = s.timesteps(s.sigmas(50))
    blocks, head = mod(timesteps)
    assert blocks.shape == (50, 6, 3072) and head.shape == (50, 2, 3072)
    with torch.no_grad():
        h = F.silu(torch_linear(hf, "time_embedding.0", official_embedding(timesteps)))
        t = torch_linear(hf, "time_embedding.2", h).float()
        want_blocks = torch_linear(hf, "shared_block_modulation", t).float().view(50, 6, -1).numpy()
        want_head = torch_linear(hf, "video_head_modulation", t).float().view(50, 2, -1).numpy()
    for got, want in ((blocks, want_blocks), (head, want_head)):
        assert (got == want).mean() >= 0.997 and rel(got, want) <= 2e-4, ((got == want).mean(), rel(got, want))
