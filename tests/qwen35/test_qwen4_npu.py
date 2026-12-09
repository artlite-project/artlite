"""Qwen4 on the NPU (``models.qwen35.qwen.NpuQwen`` with hyper-connections and the Engram: decode steps of one slot,
prompts as decode steps) against llama.cpp (``qwen4_goldens``):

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
- the long prompt (2597 tokens: QSA's selection past 2051 positions, ``decode.qsa``) teacher-forced the same way, against
  two implementations: llama.cpp's CPU serial run, whose activations are rounded to Q8_K as its greedy path's are (that
  path's KL from it, 0.0410, measures their difference, not their error: llama.cpp's Vulkan build, the same weights
  without that rounding, is 0.0733 from it), and the same serial run on the Vulkan build. The NPU's KL from the
  Vulkan run within 1.5 x the CPU paths' 0.0410 + 2e-3 (0.0383: the two implementations' distance), its KL from the CPU
  run within the Vulkan run's (0.0685), its argmax agreement with the CPU run within 0.05 of the greedy path's;
- teacher-forced after 1024 tokens of the essays, the next-token distributions of 33 steps within a mean KL of 0.043 of
  llama.cpp's serial run (a token a graph, what a decode does): 1.3 x the KL of its batched run (the prompt in one
  graph) against it, 0.0328; the step's time (the median of those steps) within ``STEP_MS``."""

import time

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from models.qwen35.qwen import NpuQwen

from ..numerics import kl_rows
from . import qwen4_goldens as goldens

pytestmark = pytest.mark.slow  # the whole model: run with --run-slow

KL_GATE, STEP_MS, TIE = 0.043, 48.5, 0.5


@pytest.fixture(scope="module")
def model() -> NpuQwen:
    goldens.require_qwen4()
    return NpuQwen(GGUFFile(goldens.MODEL))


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
          f"serial run {kl:.4f} (the Vulkan run's {vk_cpu:.4f}); argmax agreement {hits / n:.3f} "
          f"({hits_llama / n:.3f}) over {n} positions (each position's KL capped at 0.5)")
    assert kl_vk < 1.5 * floor + 2e-3, f"KL vs the Vulkan run {kl_vk:.4f}"
    assert kl <= vk_cpu, f"KL vs the CPU run {kl:.4f}"
    assert hits / n > hits_llama / n - 0.05, f"argmax agreement {hits / n:.3f}"


def test_decode_kl(model: NpuQwen) -> None:
    """Teacher-forced decode steps after 1024 tokens of the essays: their KL and the step's time (module docstring)."""
    tokens, serial, batched = goldens.decode_1k()
    p = 1024
    model.reset()
    model.prompt(list(tokens[:p - 1]))
    rows, ms = [], []
    for t in tokens[p - 1:]:
        t0 = time.perf_counter()
        row = model.steps([t])[0]
        if hasattr(row, "top"):  # (a greedy choice: a screened head's exact top, ``decode.screen``)
            row.top(1)
        ms.append(1e3 * (time.perf_counter() - t0))
        rows.append(np.asarray(row, np.float32))  # (every logit exact: the test's alone, untimed)
    want = np.asarray(serial.logits, np.float32)
    kl = kl_rows(want, np.stack(rows))
    floor = kl_rows(want, np.asarray(batched.logits, np.float32))
    agree = float((want.argmax(-1) == np.stack(rows).argmax(-1)).mean())
    step = float(np.median(ms))
    print(f"KL vs llama.cpp's serial run over {len(kl)} steps: mean {kl.mean():.4f} (its batched run "
          f"{floor.mean():.4f}), max {kl.max():.4f}; argmax agreement {agree:.3f}; step {step:.1f} ms (median), p10 "
          f"{np.percentile(ms, 10):.1f} ms")
    assert kl.mean() <= KL_GATE, f"KL {kl.mean():.4f}"
    assert step <= STEP_MS, f"step {step:.1f} ms"
