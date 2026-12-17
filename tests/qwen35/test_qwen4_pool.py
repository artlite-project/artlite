"""Qwen4 35B-A3B on an expert pool (``--moe-slots``: ``artlite.moe.pool``, 128 of each layer's 256 experts in the image)
against the resident image: the chat prompts and an essay of 32K tokens through the prefill (the experts the slots do
not hold through the ring, the slots settled to each chunk's most used), then greedy decode steps of one token (the
misses packed between the step's parts); every prompt's logits and every step's bit for bit the resident run's, as
every routed expert runs whole from a slot or the ring. Each run in a process of its own (``python -m
tests.qwen35.test_qwen4_pool SLOTS``: the hashes as JSON), one after the other."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from models.npu_model import auto_capacity
from models.qwen35.qwen import Qwen

from ..common import essays
from ..model_files import require
from . import qwen4_goldens as goldens

pytestmark = pytest.mark.slow  # the whole model, twice: run with --run-slow

SLOTS = 128
ESSAY = 32768  # (the essay's tokens: 8 chunks)
STEPS = 24  # (greedy steps after each prompt)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def hashes(slots: int) -> dict[str, list[str]]:
    """Per prompt the hash of its logits, then of each greedy step's, on the image of ``slots`` (0: resident)."""
    app = Qwen(goldens.MODEL, spec_type="none", **({"moe_slots": slots} if slots else {}))
    prompts = {f"chat{i}": list(app.chat(m)) for i, m in enumerate(goldens.CHATS)}
    prompts["essay"] = app.encode(essays())[:ESSAY]
    model = app.load(capacity=auto_capacity(ESSAY + STEPS))
    out: dict[str, list[str]] = {}
    for name, ids in prompts.items():
        model.reset()
        logits = np.asarray(model.forward(ids))
        out[name] = [digest(logits)]
        for _ in range(STEPS):
            logits = np.asarray(model.step(int(logits.argmax())))
            out[name].append(digest(logits))
    if (pool := model.overlay.expert_pool) is not None:
        print(pool.stats(), file=sys.stderr)
    return out


def test_pool() -> None:
    require(goldens.MODEL)
    runs = []
    for slots in (0, SLOTS):
        r = subprocess.run([sys.executable, "-m", "tests.qwen35.test_qwen4_pool", str(slots)], cwd=ROOT,
                           capture_output=True, text=True, check=False)
        print(r.stderr[-2000:])
        assert r.returncode == 0, r.stderr[-4000:]
        runs.append(json.loads(r.stdout.splitlines()[-1]))
    resident, pooled = runs
    assert resident.keys() == pooled.keys()
    for name in resident:
        same = [a == b for a, b in zip(resident[name], pooled[name])]
        assert all(same), f"{name}: logits differ from position {same.index(False)} (0: the prompt's) on"


if __name__ == "__main__":
    print(json.dumps(hashes(int(sys.argv[1]))))
