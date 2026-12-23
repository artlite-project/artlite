"""Spark-X's lanes on the NPU (``NpuSpark(sequences=)``; models/lanes.py): a conversation alone on lane 1 against lane
0 (its prompt's chunks go into lane 1's caches), then three conversations on one model object, each on a separate
thread, against each one alone: greedy replies token for token, without drafts and with the DSpark drafter's (its rings
per sequence, a lane's rows of the shared steps injected from the staging region), the lanes' decode rounds in joint
steps of up to 8 slots (an attention pass per sequence over its own caches); after the rounds the lanes shared, each
lane's drafter gives the block (bf16 bits of its logits) it gives after the conversation alone."""

import numpy as np
import pytest

from models import open_model
from models.npu_model import NpuModel
from models.spark.spark import NpuSpark

from ..lane_checks import alone, chats, reply, together
from . import ref

pytestmark = pytest.mark.slow  # the whole model on the NPU: run with --run-slow

N = 64  # a reply's tokens


def test_lanes_greedy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(NpuSpark, "BLOCK_MARGIN", 0.0)  # (a block in every round that has a slot for a draft)
    model = open_model(ref.path())
    npu = model.load(capacity=4096, sequences=3)
    assert len(npu.lanes) == 3 and "3 sequences" in npu.describe() and npu.dspark is not None
    prompts = chats(model)

    def probe(lane: NpuModel, token: int) -> np.ndarray:
        """The drafter's block after the token (the next position's), its rows that wait injected: its logits' bits."""
        with lane.device():
            lane._inject(npu.dspark.block_rows(lane._embed([token])[0], lane._mask))
            return npu.dspark.logits().view(np.uint16).copy()

    def counters() -> tuple[int, int, int]:
        return npu._total("blocks"), npu._total("drafted") - npu._total("drafted_ctx"), \
            npu._total("accepted") - npu._total("accepted_ctx")

    for drafts in (0, 7):
        want = alone(npu, prompts, N, drafts=drafts)
        c0 = counters()
        blocks = []  # (again: the head's table has seen every reply by now)
        for ids, w in zip(prompts, want, strict=True):
            assert reply(npu, ids, N, drafts=drafts) == w
            blocks.append(probe(npu, w[-1]))
        c1 = counters()
        _, by = together(npu, prompts, want, N, drafts=drafts, wait=0.3)
        c2 = counters()
        print(f"blocks, their drafts, kept: alone {tuple(b - a for a, b in zip(c0, c1, strict=True))}, together "
              f"{tuple(b - a for a, b in zip(c1, c2, strict=True))}")
        # (with drafts the lanes that copy take a few steps of 8 slots: fewer rounds meet)
        assert by[1] + by[2] >= (6 if drafts else 30) and (drafts or by[2] >= 15), by
        if drafts:  # (the drafter drafted in both, and its guesses were kept)
            assert c1[0] > c0[0] and c2[0] > c1[0] and c2[2] - c1[2] > 0.25 * (c2[1] - c1[1]), (c0, c1, c2)
        for s, lane in enumerate(npu.lanes):  # (each lane's rings, and the rows that wait: the conversation's alone)
            assert np.array_equal(probe(lane, want[s][-1]), blocks[s]), f"{drafts} drafts: lane {s}'s drafter after the shared rounds"
