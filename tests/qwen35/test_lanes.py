"""The dense Qwen3.5 / 3.6 models' lanes on the NPU (``NpuQwen(sequences=)``; models/lanes.py; MiniCPM-V's language
model and the 9B too: on the design of 8 slots, every format's kernels a code page, the screened LM head's plane among
them): a conversation alone on lane 1 against lane 0 (its prompt's chunks go into lane 1's caches, GDN states and conv
states), then three conversations on one model object, each on a separate thread, against each one alone: greedy
replies token for token, with the context's drafts and without, the lanes' decode rounds in joint steps of up to 8
slots (an attention pass and a GDN chain per sequence). No drafter (files without an MTP block)."""

import pytest

from models import open_model

from ..lane_checks import alone, chats, together
from ..model_files import require, size_gguf

pytestmark = pytest.mark.slow  # the whole model on the NPU: run with --run-slow

N = 40  # a reply's tokens


@pytest.mark.parametrize("size", ["1B", "9B", "27B"])
def test_lanes_greedy(size: str) -> None:
    path = size_gguf(size)
    require(path)
    model = open_model(path)
    assert model.parallel
    npu = model.load(capacity=4096, sequences=3)
    assert len(npu.lanes) == 3 and "3 sequences" in npu.describe() and npu.overlay.SLOTS == 8
    prompts = chats(model)
    for drafts in (0, 7):
        _, by = together(npu, prompts, alone(npu, prompts, N, drafts=drafts), N, drafts=drafts)
        # (with 7 drafts the lanes that copy take a few steps of 8 slots: fewer rounds meet)
        assert by[1] + by[2] >= (4 if drafts else 20), by
