"""gpt-oss-20b on the NPU (models.gpt_oss) against llama.cpp's runs of the same GGUF file (logits, tests/goldens/text.py), the
whole model over ``TEXTS`` (an MoE model's near-tied experts make one text's KL a sample of its noise):

- teacher-forced decode steps: KL of the next-token distributions and argmax agreement against llama.cpp's decode (ubatch
  1), next to llama.cpp's own prompt run against it;
- the app's prompt path: the prompt through the prefill, the last token's logits from the LM head alone, then
  teacher-forced decode steps from the prefill's caches, against llama.cpp's split run (the prompt in one graph, then one
  token per graph), next to llama.cpp's decode-only run against it.
"""

import numpy as np
import pytest
import torch

from artlite.model_config import gpt_oss_gguf
from models.gpt_oss.gpt_oss import GptOss

from ..common import essay, forced_logits
from ..goldens.text import golden
from ..llama_cpp import llama_tokenize
from ..model_files import require
from ..numerics import kl_rows

pytestmark = pytest.mark.slow  # whole GGUF models: run with --run-slow

TEXTS = ("founders.txt", "apple.txt", "avg.txt")


def _path() -> str:
    path = gpt_oss_gguf()
    require(path)
    return path


def _tokens(path: str, text: str, n: int) -> list[int]:
    """An essay's first n tokens."""
    out = llama_tokenize(path, essay(text))[:n]
    assert len(out) == n
    return out


def _agreement(want: torch.Tensor, got: torch.Tensor) -> tuple[int, int]:
    """(the argmaxes that agree, of) the positions whose top two in ``want`` are at least 1 apart: rounding flips near-tied
    experts, then the next token where its top two are near ties."""
    top2 = torch.topk(want, 2).values
    sure = top2[:, 0] - top2[:, 1] >= 1
    return int((want.argmax(-1) == got.argmax(-1))[sure].sum()), int(sure.sum())


def test_teacher_forced() -> None:
    path = _path()
    model = GptOss(path).load(capacity=256, prefill=False)
    kls, agrees = [], []
    for text in TEXTS:
        tokens = _tokens(path, text, 128)
        dec, pro = (torch.from_numpy(np.asarray(golden(path, tokens, ubatch=u, logits="f32").logits, np.float32).copy())
                    for u in (1, 0))
        got = torch.from_numpy(forced_logits(model, tokens))
        kls.append((float(kl_rows(dec, got).mean()), float(kl_rows(dec, pro).mean())))
        agrees.append((*_agreement(dec, got), _agreement(dec, pro)[0]))
        print(f"{text}: KL {kls[-1][0]:.4f} (llama.cpp prompt vs decode {kls[-1][1]:.4f}), argmaxes agree "
              f"{agrees[-1][0]} ({agrees[-1][2]}) of {agrees[-1][1]}")
    kl, kl_llama = np.mean(kls, 0)
    agree, n, agree_llama = np.sum(agrees, 0)
    print(f"mean KL {kl:.4f} ({kl_llama:.4f})")
    assert kl < 1.5 * kl_llama and agree > agree_llama - 0.05 * n


def test_prefill() -> None:
    """Per text a prompt of 300 tokens through the prefill (one chunk, the rest of it padding), then 24 teacher-forced
    decode steps; each position's KL capped at 0.5 before the mean (an ill-conditioned position's rounding moves its
    distribution far). The prefill rounds more than llama.cpp's graphs (weights and inputs in blocks of 8-bit mantissas,
    partial sums in bf16), which leaves about twice the KL of llama.cpp's own two paths."""
    path = _path()
    P, K = 300, 24
    model = GptOss(path).load(capacity=4096)
    kls, agrees = [], []
    for text in TEXTS:
        tokens = _tokens(path, text, P + K)
        split, dec = (torch.from_numpy(np.asarray(golden(path, tokens, logits="f32", logits_from=P - 1, **kw).logits,
                                                  np.float32)[:K].copy()) for kw in ({"split": P}, {"ubatch": 1}))
        model.reset()
        got = torch.from_numpy(np.stack([model.forward(tokens[:P])] + [model.step(t) for t in tokens[P:P + K - 1]]))
        kl, kl_llama = kl_rows(split, got), kl_rows(split, dec)
        kls.append((float(kl.clamp(max=0.5).mean()), float(kl_llama.clamp(max=0.5).mean())))
        agrees.append((*_agreement(split, got), _agreement(split, dec)[0]))
        print(f"{text}: KL vs llama.cpp's split run: prompt's last token {float(kl[0]):.4f} (llama.cpp decode-only "
              f"{float(kl_llama[0]):.4f}), mean over {K} positions {kls[-1][0]:.4f} ({kls[-1][1]:.4f}); argmaxes agree "
              f"{agrees[-1][0]} ({agrees[-1][2]}) of {agrees[-1][1]}")
    kl, kl_llama = np.mean(kls, 0)
    agree, _, agree_llama = np.sum(agrees, 0)
    print(f"mean KL {kl:.4f} ({kl_llama:.4f})")
    assert kl < 2.2 * kl_llama and agree >= agree_llama - 1
