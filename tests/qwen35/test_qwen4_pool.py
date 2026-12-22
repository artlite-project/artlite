"""Qwen4 35B-A3B on an expert pool (``--moe-slots``: ``artlite.moe.pool``, 128 of each layer's 256 experts in the image)
against the resident image: the chat prompts and an essay of 32K tokens through the prefill (the experts the slots do
not hold through the ring, the slots settled to each chunk's most used), then greedy decode steps of one token (the
misses packed while the step waits after a layer's routing); every prompt's logits and every step's bit for bit the
resident run's, as every routed expert runs whole from a slot or the ring. With a drafter (its MTP block, its experts in
a pool of their own, or DFlash2 on the design of 8 slots, whose steps read the union of their tokens' experts) the
greedy tokens of its rounds, the same as the resident run's, whose rounds' widths differ (the planner times the steps).
Each run in a process of its own (``python -m tests.qwen35.test_qwen4_pool SLOTS SPEC``: the hashes as JSON), one after
the other."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from models.npu_model import auto_capacity
from models.qwen35.qwen import Qwen
from models.sampling import Sampling

from ..common import essays
from ..model_files import require
from . import qwen4_goldens as goldens

pytestmark = pytest.mark.slow  # the whole model, twice: run with --run-slow

SLOTS = 128
ESSAY = 32768  # (the essay's tokens: 8 chunks)
STEPS = 24  # (greedy steps after each prompt)
GENERATED = 96  # (greedy tokens after each prompt with a drafter)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def hashes(slots: int, spec: str) -> dict[str, list[str | int]]:
    """Per prompt the hash of its logits, then of each greedy step's (``spec`` none) or the drafter's greedy tokens,
    on the image of ``slots`` (0: resident)."""
    app = Qwen(goldens.MODEL, spec_type=spec, **({"moe_slots": slots} if slots else {}))
    prompts = {f"chat{i}": list(app.chat(m)) for i, m in enumerate(goldens.CHATS)}
    prompts["essay"] = app.encode(essays())[:ESSAY]
    model = app.load(capacity=auto_capacity(ESSAY + max(STEPS, GENERATED)))
    out: dict[str, list[str | int]] = {}
    for name, ids in prompts.items():
        model.reset()
        model.prepare(len(ids))  # (as the CLI: the steps' transactions built first, so the planner times the steps)
        logits = np.asarray(model.forward(ids))
        out[name] = [digest(logits)]
        if spec != "none":
            out[name] += [int(t) for t in model.generate(logits, GENERATED, Sampling(temp=0.0), ids)]
            continue
        for _ in range(STEPS):
            logits = np.asarray(model.step(int(logits.argmax())))
            out[name].append(digest(logits))
    print(model.stats(), file=sys.stderr)
    return out


@pytest.mark.npu_subprocess
@pytest.mark.parametrize("spec", ["none", "draft-mtp", "draft-dflash"])
def test_pool(spec: str) -> None:
    require(goldens.MODEL)
    runs = []
    for slots in (0, SLOTS):
        r = subprocess.run([sys.executable, "-m", "tests.qwen35.test_qwen4_pool", str(slots), spec], cwd=ROOT,
                           capture_output=True, text=True, check=False)
        print(r.stderr[-2000:])
        assert r.returncode == 0, r.stderr[-4000:]
        runs.append(json.loads(r.stdout.splitlines()[-1]))
    resident, pooled = runs
    assert resident.keys() == pooled.keys()
    for name in resident:
        same = [a == b for a, b in zip(resident[name], pooled[name])]
        assert all(same), f"{name}: {'logits' if spec == 'none' else 'tokens'} differ from position " \
            f"{same.index(False)} (0: the prompt's logits) on"


GROUP = 6000  # (a prompt of a group of two chunks: 4096 and the rest)


@pytest.mark.parametrize("spec", ["draft-mtp", "draft-dflash"])
def test_group_drafter(spec: str) -> None:
    """A drafter's records on a pool of ``SLOTS``: a prompt of ``GROUP`` tokens of the essays as a group of two chunks
    layer-major (``QwenPrefill.run_group``: the drafter's carried buffers copied per chunk, its host work around each
    chunk's last layer) against its chunks one at a time: the prompt's logits, the drafter's device buffers (its caches'
    records) and its drafts after the prompt bit for bit."""
    require(goldens.MODEL)
    app = Qwen(goldens.MODEL, spec_type=spec, moe_slots=SLOTS)
    ids = app.encode(essays())[:GROUP]
    m = app.load(capacity=auto_capacity(GROUP + 64))
    dev = (m.dflash if m.dflash is not None else m.drafter).dev
    assert m.prefill.together == 2

    def prompt(together: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        m.reset()
        m.prefill.together = together
        logits = np.asarray(m.forward(ids)).copy()
        bufs = {}
        for name in dev.buffers:
            if name not in ("W", "MW"):  # (weights: MW is the model's image, whose slots a group settles otherwise)
                v = dev.view(name)
                dev.fetch(name, 0, v.size)
                bufs[name] = v.copy()
        return logits, bufs

    def drafts(together: int) -> list[int]:
        logits, _ = prompt(together)
        token = int(logits.argmax())
        return m.flash.block(token, 7) if m.flash is not None else m.draft(token, 3)

    (a, ra), (b, rb) = prompt(1), prompt(2)  # (no drafts between: the caches past the prompt untouched in both)
    assert np.array_equal(a, b), "the prompt's logits"
    bad = [k for k in ra if not np.array_equal(ra[k], rb[k])]
    assert not bad, f"the drafter's buffers {bad} differ from the chunks' one at a time"
    assert drafts(2) == drafts(1)
    print(m.stats())


if __name__ == "__main__":
    print(json.dumps(hashes(int(sys.argv[1]), sys.argv[2])))
