"""MiniCPM5's lanes on the NPU (``NpuMiniCPM5(sequences=)``, the dense models' ``NpuLlama``; models/lanes.py): three
conversations on one model object, each on a separate thread, against each one alone: greedy replies token for token,
with the context's drafts and without, the lanes' decode rounds in joint steps (each slot of the 15B's routes to its own
16 experts, a step of three or four reading them in two chains)."""

import pytest

from artlite.model_config import minicpm5_gguf
from models import open_model

from ..lane_checks import alone, chats, together
from ..model_files import require

pytestmark = pytest.mark.slow  # whole models on the NPU: run with --run-slow

N = 64  # a reply's tokens


@pytest.mark.parametrize("size", ["15B-A2.5B", "1B"])
def test_lanes_greedy(size: str) -> None:
    path = minicpm5_gguf(size=size)
    require(path)
    model = open_model(path)
    assert model.parallel
    npu = model.load(capacity=4096, sequences=3)
    assert len(npu.lanes) == 3 and "3 sequences" in npu.describe()
    prompts = chats(model)
    for drafts in (0, 3):
        _, by = together(npu, prompts, alone(npu, prompts, N, drafts=drafts), N, drafts=drafts)
        assert by[1] + by[2] >= 30 and (drafts or by[2] >= 15), by
