"""Qwen4 on the NPU (``models.qwen35.qwen.NpuQwen`` with hyper-connections and the Engram: decode steps of one slot,
prompts through the prefill, ``prefill_hc``, where its chunks reach, else as decode steps; on the design of 4 slots and
on the DFlash2 drafter's of 8, whose steps of S slots are S steps of one, ``test_qwen4_dflash``) against llama.cpp
(``qwen4_goldens``), each design to the same gates:

- llama.cpp's greedy replies to the 5 chat prompts (up to 128 tokens) teacher-forced, against llama.cpp's serial run
  through them (a token a graph, what the NPU's steps do: ``greedy_forced``) within llama.cpp's own noise: its
  greedy reply's path (the prompt in one graph, ``greedy_split``) against the same run, as ``test_npu.test_prefill``
  gates the qwen35 models, over the 5 chats' positions: the mean KL (each position's capped at 0.5) within 1.5 x that
  path's + 2e-3, the argmax agreement at the positions whose two best logits the serial run has at least ``TIE``
  apart within 0.05 of that path's. Over the chats, not each: one chat's floor is one sample of llama.cpp's noise
  (chat 1's 0.0035 - 0.0077 by how the text is batched), and the NPU's largest KL (1.25, chat 1's token 38) is at the
  position llama.cpp's own batching moves most (0.34 in ubatches of 16). The model is chaotic: llama.cpp's two paths
  part at ties up to 1.47 apart (its serial run leaves its greedy text by the 11th token of every chat), and the
  free-running texts then differ (printed: where the NPU's greedy reply leaves llama.cpp's);
- the long prompt (2597 tokens, through the prefill: QSA's chunks past 2051 positions, ``prefill.qsa``; its reply's
  steps select, ``decode.qsa``) teacher-forced the same way, against two implementations: llama.cpp's CPU serial run,
  whose activations are rounded to Q8_K as its greedy path's are (that path's KL from it, 0.0410, measures their
  difference, not their error: llama.cpp's Vulkan build, the same weights without that rounding, is 0.0732 from it),
  and the same serial run on the Vulkan build. The NPU's KL from the Vulkan run within 1.5 x the CPU paths' 0.0410 +
  2e-3 (measured 0.0391), its KL from the CPU run within 1.1 x the Vulkan run's (measured 0.0770: the prompt cut into
  a prompt and the rest at six places, 0.0725 - 0.0787, each path one sample of the model's chaos; with the HC gates in
  bf16 instead of bytes 0.0656 - 0.0679, the Vulkan run's 0.0380 - 0.0459 against bytes' 0.0391 - 0.0484), its argmax
  agreement with the CPU run within 0.05 of the greedy path's;
- teacher-forced after 1024 tokens of the essays, the next-token distributions of 33 steps: after the prompt as decode
  steps within a mean KL of 0.043 of llama.cpp's serial run (a token a graph, what a decode does), 1.3 x the KL of its
  batched run (the prompt in one graph) against it, 0.0328; after the prompt through the prefill, cut at ``CUTS``
  (each cut a prefill path: one chunk, or a prompt then the rest; one path's KL is one sample of the model's chaos,
  0.0234 - 0.0340 between the NPU's two paths over the cuts), over the cuts' mean: the KL between the NPU's two paths
  (the decode after a prefill as the decode after decode steps) within that of llama.cpp's batched and serial runs
  (measured 0.0288), and the prefill path's KL from the serial run within the chats' rule (1.5 x its batched run's +
  2e-3; measured 0.0420); the step's time (the median of all those steps) within ``STEP_MS``;
- teacher-forced after 8192 tokens of the essays through the prefill (QSA's chunks past 2051 positions: the selection
  and the masked attention), the next-token distributions of 33 steps within a mean KL of 1.3 x llama.cpp's own
  distance between its batched run (the prompt in ubatches of 512) and its serial run, against the serial run (0.0376
  -> 0.049; measured 0.0445, median 0.0189; the argmax agreement printed, also at the positions clear of a tie);
- a prompt through the prefill after another sequence as alone, bit for bit."""

import gc
import time
from collections.abc import Iterator

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen_dflash_of
from models.qwen35.qwen import NpuQwen

from ..numerics import kl_rows
from . import qwen4_goldens as goldens

pytestmark = pytest.mark.slow  # the whole model: run with --run-slow

KL_GATE, TIE = 0.043, 0.5
STEP_MS = {4: 48.5, 8: 59.0}  # (a step of one's median at 1K, by the design's slots)
CUTS = ((1023,), (100, 923), (300, 723), (1000, 23), (37, 986), (700, 323))  # (test_decode_kl's prompt paths)


@pytest.fixture(scope="module", params=["s4", "s8"])
def model(request: pytest.FixtureRequest) -> Iterator[NpuQwen]:
    """The model on its design of 4 slots (s4) or on the DFlash2 drafter's design of 8 (s8: its steps of one; the
    prefill with the drafter's records)."""
    goldens.require_qwen4()
    dflash = qwen_dflash_of(goldens.MODEL) if request.param == "s8" else None
    if request.param == "s8" and dflash is None:
        pytest.skip(f"no DFlash2 drafter of {goldens.MODEL}")
    m = NpuQwen(GGUFFile(goldens.MODEL), capacity=16384, dflash=dflash)  # (the 8K essay's prompt and steps)
    assert m.overlay.SLOTS == int(request.param[1:])
    yield m
    del m
    gc.collect()  # (the image's buffers before the other design's)


def _forced(model: NpuQwen, i: int | str) -> tuple[np.ndarray, np.ndarray, int, int, int, np.ndarray]:
    """llama.cpp's greedy reply to chat i teacher-forced (printed): the KL per position against llama.cpp's serial run
    and its greedy path's; the positions clear of a tie, the NPU's argmax hits there and the greedy path's; the NPU's
    logits."""
    reply = np.asarray(goldens.greedy(i))
    want = np.asarray(goldens.greedy_forced(i).logits, np.float32)
    split = np.asarray(goldens.greedy_split(i).logits, np.float32)
    model.reset()
    rows = [np.asarray(model.forward(list(goldens.chat_tokens(i))), np.float32)]
    rows += [np.asarray(model.step(int(t)), np.float32) for t in reply[:-1]]
    got = np.stack(rows)
    kl, kl_llama = kl_rows(want, got), kl_rows(want, split)
    top2 = np.partition(want, -2, -1)[:, -2:]
    sure = top2[:, 1] - top2[:, 0] >= TIE
    best = want.argmax(-1)
    miss = np.nonzero(sure & (got.argmax(-1) != best))[0]
    miss_llama = np.nonzero(sure & (split.argmax(-1) != best))[0]
    part = next((k for k in range(len(reply)) if got[k].argmax() != reply[k]), len(reply))
    print(f"chat {i}: {len(goldens.chat_tokens(i))} prompt tokens, {len(reply)} reply tokens: KL vs llama.cpp's "
          f"serial run {kl.mean():.4f}, at most {kl.max():.3f} (token {kl.argmax()}) (its greedy path "
          f"{kl_llama.mean():.4f}, {kl_llama.max():.3f}); of {int(sure.sum())} positions clear of a tie, the "
          f"argmax departs at {miss.tolist()} ({miss_llama.tolist()}); free-running, the NPU's text leaves "
          f"llama.cpp's at token {part}"
          + (f" (llama.cpp's two best {float(top2[part, 1] - top2[part, 0]):.2f} apart there)" if part < len(reply)
             else ""))
    n = int(sure.sum())
    return kl, kl_llama, n, n - len(miss), n - len(miss_llama), got


def _gate(what: str, kl: np.ndarray, kl_llama: np.ndarray, n: int, hits: int, hits_llama: int) -> None:
    """The KL (each position's capped at 0.5) within 1.5 x llama.cpp's greedy path's + 2e-3, the argmax agreement within
    0.05 of its."""
    kl, kl_llama = np.minimum(kl, 0.5).mean(), np.minimum(kl_llama, 0.5).mean()
    agree, agree_llama = hits / n, hits_llama / n
    print(f"{what}: KL {kl:.4f} (llama.cpp's greedy path {kl_llama:.4f}; each position's capped at 0.5), argmax "
          f"agreement {agree:.3f} ({agree_llama:.3f}) over {n} positions")
    assert kl < 1.5 * kl_llama + 2e-3, f"KL {kl:.4f}"
    assert agree > agree_llama - 0.05, f"argmax agreement {agree:.3f}"


def test_greedy(model: NpuQwen) -> None:
    """llama.cpp's greedy replies to the chat prompts teacher-forced: their KL and argmax agreement against llama.cpp's
    serial run, next to llama.cpp's greedy path's (module docstring)."""
    runs = [_forced(model, i)[:5] for i in range(len(goldens.CHATS))]
    kl, kl_llama, n, hits, hits_llama = zip(*runs, strict=True)
    _gate("the chats", np.concatenate(kl), np.concatenate(kl_llama), sum(n), sum(hits), sum(hits_llama))


def test_greedy_long(model: NpuQwen) -> None:
    """The long prompt's greedy reply teacher-forced (QSA's selection past 2051 positions) against llama.cpp's CPU and
    Vulkan serial runs (module docstring)."""
    vk = np.asarray(goldens.greedy_vulkan("long").logits, np.float32)  # (the iGPU's run before the NPU's)
    want = np.asarray(goldens.greedy_forced("long").logits, np.float32)
    kl, kl_llama, n, hits, hits_llama, got = _forced(model, "long")
    kl, floor = np.minimum(kl, 0.5).mean(), np.minimum(kl_llama, 0.5).mean()
    kl_vk, vk_cpu = np.minimum(kl_rows(vk, got), 0.5).mean(), np.minimum(kl_rows(want, vk), 0.5).mean()
    print(f"the long prompt: KL vs llama.cpp's Vulkan serial run {kl_vk:.4f} (its CPU paths' {floor:.4f}); vs its CPU "
          f"serial run {kl:.4f} (the Vulkan run's {vk_cpu:.4f}, x 1.1); argmax agreement {hits / n:.3f} "
          f"({hits_llama / n:.3f}) over {n} positions (each position's KL capped at 0.5)")
    assert kl_vk < 1.5 * floor + 2e-3, f"KL vs the Vulkan run {kl_vk:.4f}"
    assert kl <= 1.1 * vk_cpu, f"KL vs the CPU run {kl:.4f}"
    assert hits / n > hits_llama / n - 0.05, f"argmax agreement {hits / n:.3f}"


def test_decode_kl(model: NpuQwen) -> None:
    """Teacher-forced decode steps after 1024 tokens of the essays, the prompt as decode steps and through the prefill in
    ``CUTS``: their KL and the step's time (module docstring)."""
    tokens, serial, batched = goldens.decode_1k()
    p = 1024
    want = np.asarray(serial.logits, np.float32)
    floor = kl_rows(want, np.asarray(batched.logits, np.float32)).mean()
    ms: list[float] = []
    prefill = model.prefill

    def run(cut: tuple[int, ...] | None) -> np.ndarray:
        """The steps' logits after the prompt as decode steps (None) or as prompts of ``cut`` tokens."""
        model.prefill = None if cut is None else prefill
        try:
            model.reset()
            q = 0
            for n in cut or (p - 1,):
                model.prompt(list(tokens[q:q + n]))
                q += n
        finally:
            model.prefill = prefill
        rows = []
        for t in tokens[p - 1:]:
            t0 = time.perf_counter()
            row = model.steps([t])[0]
            if hasattr(row, "top"):  # (a greedy choice: a screened head's exact top, ``decode.screen``)
                row.top(1)
            ms.append(1e3 * (time.perf_counter() - t0))
            rows.append(np.asarray(row, np.float32))  # (every logit exact: the test's alone, untimed)
        got = np.stack(rows)
        print(f"after the prompt {'as decode steps' if cut is None else f'through the prefill in {cut}'}: KL vs "
              f"llama.cpp's serial run over {len(got)} steps: mean {kl_rows(want, got).mean():.4f} (its batched run "
              f"{floor:.4f}), max {kl_rows(want, got).max():.4f}; argmax agreement "
              f"{float((want.argmax(-1) == got.argmax(-1)).mean()):.3f}")
        return got

    dec = run(None)
    paths = [run(cut) for cut in CUTS]
    kl_d = kl_rows(want, dec).mean()
    kl_p = float(np.mean([kl_rows(want, g).mean() for g in paths]))
    apart = [kl_rows(dec, g).mean() for g in paths]
    step = float(np.median(ms))
    print(f"the two paths apart: KL {np.mean(apart):.4f} over the cuts ({np.min(apart):.4f} - {np.max(apart):.4f}; "
          f"llama.cpp's {floor:.4f}); the prefill path's KL {kl_p:.4f}; step {step:.1f} ms (median), p10 "
          f"{np.percentile(ms, 10):.1f} ms")
    assert kl_d <= KL_GATE, f"KL after decode steps {kl_d:.4f}"
    assert np.mean(apart) <= floor, f"KL between the paths {np.mean(apart):.4f}"
    assert kl_p < 1.5 * floor + 2e-3, f"KL after the prefill {kl_p:.4f}"
    assert step <= STEP_MS[model.overlay.SLOTS], f"step {step:.1f} ms"


def test_essay_8k(model: NpuQwen) -> None:
    """Teacher-forced decode steps after 8192 tokens of the essays through the prefill: their KL against llama.cpp's
    serial run (module docstring), the median and the paired next-token NLL printed."""
    tokens, batched, serial = goldens.essay_8k()
    p = 8192
    want = np.asarray(serial.logits, np.float32)
    floor = kl_rows(want, np.asarray(batched.logits, np.float32))
    model.reset()
    model.prompt(list(tokens[:p - 1]))
    got = np.stack([np.asarray(model.steps([t])[0], np.float32) for t in tokens[p - 1:]])
    kl = kl_rows(want, got)
    top2 = np.partition(want, -2, -1)[:, -2:]
    sure = top2[:, 1] - top2[:, 0] >= TIE

    def nll(lg: np.ndarray) -> float:  # (of the essay's next tokens)
        lg = lg[:-1].astype(np.float64)
        m = lg.max(-1, keepdims=True)
        lse = (m[:, 0] + np.log(np.exp(lg - m).sum(-1)))
        return float((lse - lg[np.arange(len(lg)), list(tokens[p:])]).mean())

    print(f"after the 8K essay through the prefill: KL vs llama.cpp's serial run over {len(kl)} steps: mean "
          f"{kl.mean():.4f} median {np.median(kl):.4f} max {kl.max():.4f} (its batched run {floor.mean():.4f}, median "
          f"{np.median(floor):.4f}); NLL {nll(got):.4f} (serial {nll(want):.4f}, batched "
          f"{nll(np.asarray(batched.logits, np.float32)):.4f}); argmax agreement "
          f"{float((want.argmax(-1) == got.argmax(-1)).mean()):.3f}, at the {int(sure.sum())} positions clear of a "
          f"tie {float((want.argmax(-1) == got.argmax(-1))[sure].mean()):.3f}")
    assert kl.mean() <= 1.3 * floor.mean(), f"KL {kl.mean():.4f}"


def test_prefill_alone(model: NpuQwen) -> None:
    """A prompt's logits through the prefill are those of the same prompt after another sequence, bit for bit: a chunk
    reads nothing of the sequence before (its padding rows' inputs are zero, not the last chunk's)."""
    tokens = list(goldens.decode_1k()[0][:1023])  # (a 1024 chunk's padding row)
    model.reset()
    first = np.asarray(model.forward(tokens), np.float32)
    model.reset()
    model.forward(list(goldens.chat_tokens(4)))  # (1469 tokens: the padding row's position a valid one)
    model.reset()
    again = np.asarray(model.forward(tokens), np.float32)
    assert np.array_equal(first, again), f"logits {np.abs(first - again).max():.4f} apart"
