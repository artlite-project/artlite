"""Inkling 2's lanes on the NPU (``NpuInkling(sequences=)``, ``artlite-server -np``; models/lanes.py): a conversation
alone on lane 1 against lane 0 (its prompt's chunks go into lane 1's caches, conv rings and history windows), then three
conversations on one model object, each on a separate thread, against each one alone: greedy replies token for token,
with the context's drafts and without (no DSpark drafter: it drafts for one sequence), the lanes' decode rounds in joint
steps."""

import pytest

from artlite.model_config import inkling_gguf
from models import open_model

from ..lane_checks import alone, chats, together
from ..model_files import require

pytestmark = pytest.mark.slow  # the whole model on the NPU: run with --run-slow

N = 48  # a reply's tokens


def test_lanes_greedy() -> None:
    path = inkling_gguf()
    require(path)
    model = open_model(path)
    assert model.parallel
    npu = model.load(capacity=4096, sequences=3)
    assert len(npu.lanes) == 3 and "3 sequences" in npu.describe() and npu.dspark is None
    prompts = chats(model)
    for drafts in (0, 3):
        _, by = together(npu, prompts, alone(npu, prompts, N, drafts=drafts), N, drafts=drafts)
        assert by[1] + by[2] >= 20, by
