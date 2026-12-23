"""Llama's and Qwen3's lanes on the NPU (``NpuLlama(sequences=)``; models/lanes.py): three conversations on one model
object, each on a separate thread, against each one alone on the same object: greedy replies token for token, with
the context's drafts and without, the lanes' decode rounds in joint steps; one conversation's prompt arrives while the
others decode (its chunks and steps with the device alone, then its rounds with theirs)."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from models import open_model
from models.npu_model import NpuModel

from ..common import essays
from ..lane_checks import GREEDY, alone, chats, together
from ..model_files import llama_path

pytestmark = pytest.mark.slow  # whole models on the NPU: run with --run-slow

N = 96  # a reply's tokens


@pytest.mark.parametrize(("quant", "size"), [("Q4_K_M", "1B"), ("Q4_1", "qwen3:0.6B")])
def test_lanes_greedy(quant: str, size: str) -> None:
    model = open_model(llama_path(quant, size))
    npu = model.load(capacity=4096, sequences=3)
    assert len(npu.lanes) == 3 and "3 sequences" in npu.describe()
    prompts = chats(model)
    for drafts in (0, 3):
        want = alone(npu, prompts, N, drafts=drafts)
        d0 = [lane.dispatches for lane in npu.lanes]
        rounds, by = together(npu, prompts, want, N, drafts=drafts)
        # (the third's prompt comes some 25 of the 0.6B's rounds after the others': as many are its own at the end)
        assert by[2] >= 30 and (drafts or by[1] + by[2] > 0.7 * len(rounds)), by
        if drafts:  # (three lanes: the fourth slot is a draft of one of them; the lanes that copy end rounds earlier)
            assert sum(sum(n for _, n, _ in r.parts) == 4 for r in rounds if len(r.parts) == 3) >= 10
        # (a lane counts the steps it had a part in)
        assert sum(lane.dispatches - d for lane, d in zip(npu.lanes, d0, strict=True)) > len(rounds)


def test_lanes_prompt_beside_decode() -> None:
    """A long prompt on one lane while another generates: the generating lane keeps getting steps, between the
    prompt's chunk's pieces (the chunk lends the NPU: ``Rounds.lend``), and both lanes' tokens are those of each
    alone."""
    model = open_model(llama_path("Q4_K_M", "1B"))
    npu = model.load(capacity=4096, sequences=2)
    a, b = npu.lanes
    text = essays()
    short = model.chat([{"role": "user", "content": "Summarize this text in a few sentences:\n\n" + text[:1200]}])
    long = model.chat([{"role": "user", "content": "List the main claims of this text:\n\n" + text[1200:14000]}])
    assert 2500 < len(long) < 3800

    def reply(lane: NpuModel, ids: list[int], n: int, wait: float = 0.0, during: list[int] | None = None) -> list[int]:
        time.sleep(wait)
        lane.reset()
        k = len(npu._rounds.history)
        logits = lane.forward(ids)
        if during is not None:
            during.append(len(npu._rounds.history) - k)
        return list(lane.generate(logits, n, GREEDY, ids, drafts=0))

    want = [reply(a, short, 160), reply(a, long, 32)]
    during: list[int] = []
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(reply, a, short, 160), pool.submit(reply, b, long, 32, 0.4, during)]
        got = [j.result(timeout=120) for j in jobs]
    print(f"{len(long)} prompt tokens beside a generation: {during[0]} of its rounds ran during the prompt")
    assert got == want
    assert during[0] >= 3, during
