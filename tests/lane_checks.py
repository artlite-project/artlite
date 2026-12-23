"""Three conversations on one model object, each on a lane and a thread of its own (models/lanes.py), against each one
alone: what the models' lanes tests share."""

import time
from concurrent.futures import ThreadPoolExecutor

from models.lanes import Round
from models.npu_model import NpuModel
from models.sampling import Sampling

from .common import essay

GREEDY = Sampling(temp=0.0)


def chats(model: object) -> list[list[int]]:
    """Three chat prompts of a few hundred tokens: two ask for a copy (the context's drafts are kept), the third for a
    summary."""
    texts = [essay("addiction.txt")[:1200], essay("avg.txt")[2000:3000], essay("addiction.txt")[3000:3600]]
    asks = ["Repeat this text exactly, word for word:\n\n", "Repeat this text exactly, word for word:\n\n",
            "Summarize this text in three sentences:\n\n"]
    return [model.chat([{"role": "user", "content": a + t}]) for a, t in zip(asks, texts, strict=True)]


def reply(lane: NpuModel, prompt: list[int], n: int, *, drafts: int, wait: float = 0.0) -> list[int]:
    """A lane's greedy reply of at most n tokens to a prompt after nothing else, ``wait`` seconds from now."""
    time.sleep(wait)
    lane.reset()
    return list(lane.generate(lane.forward(prompt), n, GREEDY, prompt, drafts=drafts))


def alone(npu: NpuModel, prompts: list[list[int]], n: int, *, drafts: int) -> list[list[int]]:
    """The reply to each prompt with the device to itself, on lane 0; the last one's on lane 1 is the same (its prompt's
    chunks go into lane 1's caches and states)."""
    out = [reply(npu, ids, n, drafts=drafts) for ids in prompts]
    assert len({tuple(r) for r in out}) == len(out), "the replies differ"
    assert reply(npu.lanes[1], prompts[-1], n, drafts=drafts) == out[-1], "a reply alone on lane 1 differs from lane 0's"
    return out


def together(npu: NpuModel, prompts: list[list[int]], want: list[list[int]], n: int, *, drafts: int, wait: float = 0.3
             ) -> tuple[list[Round], list[int]]:
    """The replies on a lane each at a time are ``want``, token for token (the last prompt comes ``wait`` seconds later,
    while the others decode). Returns the rounds they ran in and how many of those held one, two, .. lanes."""
    lanes, history = npu.lanes[:len(prompts)], npu._rounds.history
    k, late = len(history), [0.0] * (len(prompts) - 1) + [wait]
    with ThreadPoolExecutor(len(prompts)) as pool:
        jobs = [pool.submit(reply, lane, ids, n, drafts=drafts, wait=w)
                for lane, ids, w in zip(lanes, prompts, late, strict=True)]
        got = [j.result(timeout=600) for j in jobs]
    for s, (a, b) in enumerate(zip(got, want, strict=True)):
        diff = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        assert a == b, f"{drafts} drafts, lane {s}: token {diff} of {len(b)} differs from the reply alone"
    rounds = list(history)[k:]
    by = [sum(len(r.parts) == i + 1 for r in rounds) for i in range(len(prompts))]
    slots = [sum(count for _, count, _ in r.parts) for r in rounds]
    print(f"{drafts} drafts: {len(rounds)} rounds of 1 / 2 / 3 lanes: {by}, {sum(slots)} slots, "
          f"{sum(bool(r.late) for r in rounds)} waited in vain; {npu.stats()}")
    assert max(slots) <= npu.overlay.SLOTS
    return rounds, by
