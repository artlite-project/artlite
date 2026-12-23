"""LFM3's lanes on the NPU (``NpuLfm(sequences=)``; models/lanes.py): a conversation alone on lane 1 against lane 0 (its
prompt's chunks go into lane 1's caches and conv histories), then three conversations on one model object, each on a
separate thread, against each one alone: greedy replies token for token, with the context's drafts and without, the
lanes' decode rounds in joint steps (a conv pass per sequence)."""

import pytest

from models import open_model

from ..lane_checks import alone, chats, together
from . import ref

pytestmark = pytest.mark.slow  # the whole model on the NPU: run with --run-slow

N = 64  # a reply's tokens


def test_lanes_greedy() -> None:
    model = open_model(ref.path())
    npu = model.load(capacity=4096, sequences=3)
    assert len(npu.lanes) == 3 and "3 sequences" in npu.describe()
    prompts = chats(model)
    for drafts in (0, 3):
        _, by = together(npu, prompts, alone(npu, prompts, N, drafts=drafts), N, drafts=drafts)
        assert by[1] + by[2] >= 30 and (drafts or by[2] >= 15), by
