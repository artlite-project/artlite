"""MiniCPM5 on the NPU (models.minicpm5) against llama.cpp's runs of the same GGUF file (logits, tests/goldens/text.py),
the whole model:

- teacher-forced decode steps over an essay: KL of the next-token distributions and argmax agreement against llama.cpp's
  decode (ubatch 1), next to llama.cpp's own prompt run against it (its graphs round differently, and an MoE model's
  routing flips near-tied experts);
- the app's prompt path over the openings of ``TEXTS``: the prompt through the prefill, the last token's logits from the
  LM head alone, then teacher-forced decode steps from the prefill's caches, against llama.cpp's split run (the prompt
  in one graph, then one token per graph), next to llama.cpp's decode-only run against it.
"""

import numpy as np
import pytest
import torch

from artlite.model_config import minicpm5_gguf
from models.minicpm5.minicpm5 import MiniCPM5

from ..common import essay, forced_logits
from ..goldens.text import golden
from ..llama_cpp import llama_tokenize
from ..model_files import require
from ..numerics import kl_rows

pytestmark = pytest.mark.slow  # whole GGUF models: run with --run-slow

TEXTS = ("founders.txt", "love.txt", "wisdom.txt", "island.txt")  # (of one text's 24 positions, llama.cpp's own KL
# varies between 1e-2 and 2e-2)


def _path() -> str:
    path = minicpm5_gguf()
    require(path)
    return path


def _tokens(path: str, n: int, name: str = TEXTS[0]) -> list[int]:
    """An essay's first n tokens."""
    out = llama_tokenize(path, essay(name))[:n]
    assert len(out) == n
    return out


def _logits(path: str, tokens: list[int], **kw: int) -> torch.Tensor:
    return torch.from_numpy(np.asarray(golden(path, tokens, logits="f32", **kw).logits, np.float32).copy())


def _compared(want: torch.Tensor, got: torch.Tensor, base: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """The KL per position of ``got`` and of ``base`` (llama.cpp's other run) to ``want``, the positions whose top two
    ``want`` has at least 1 apart (near ties flip on any rounding), and on how many of those each has its argmax."""
    top2 = torch.topk(want, 2).values
    sure = top2[:, 0] - top2[:, 1] >= 1
    hits = [int((want.argmax(-1) == x.argmax(-1))[sure].sum()) for x in (got, base)]
    return kl_rows(want, got), kl_rows(want, base), int(sure.sum()), *hits


def test_teacher_forced() -> None:
    path = _path()
    tokens = _tokens(path, 128)
    dec, pro = (_logits(path, tokens, ubatch=u) for u in (1, 0))
    model = MiniCPM5(path).load(capacity=256, prefill=False)
    got = torch.from_numpy(forced_logits(model, tokens))
    kl, kl_llama, n, hits, hits_llama = _compared(dec, got, pro)
    print(f"KL {float(kl.mean()):.4f} (llama.cpp prompt vs decode {float(kl_llama.mean()):.4f}), argmax agreement "
          f"{hits} ({hits_llama}) of {n} clear tokens")
    assert kl.mean() < 1.5 * kl_llama.mean() and hits > hits_llama - 0.05 * n


def test_prefill() -> None:
    """300 tokens through the prefill (a chunk of 512, 212 of them padding), then 24 teacher-forced decode steps, per
    text; each position's KL capped at 0.5 before the mean (one ill-conditioned position would carry it)."""
    path = _path()
    P, K = 300, 24
    texts = [_tokens(path, P + K, name) for name in TEXTS]
    split, dec = ([_logits(path, t, logits_from=P - 1, **kw)[:K] for t in texts]
                  for kw in ({"split": P}, {"ubatch": 1}))
    model = MiniCPM5(path).load(capacity=4096)
    got = []
    for t in texts:
        model.reset()
        got.append(torch.from_numpy(np.stack([model.forward(t[:P])] + [model.step(x) for x in t[P:P + K - 1]])))
    kl, kl_llama, n, hits, hits_llama = _compared(torch.cat(split), torch.cat(got), torch.cat(dec))
    per = [x.clamp(max=0.5).reshape(len(TEXTS), K).mean(1) for x in (kl, kl_llama)]  # (per text)
    each = [", ".join(f"{float(v):.4f}" for v in x) for x in per]
    mean, llama = (float(x.mean()) for x in per)
    print(f"P {P}: KL vs llama.cpp's split run over {K} positions of {len(TEXTS)} texts {mean:.4f} ({each[0]}), "
          f"llama.cpp decode-only {llama:.4f} ({each[1]}); argmax agreement {hits} ({hits_llama}) of {n} clear tokens")
    assert mean < 1.5 * llama + 2e-3 and hits > hits_llama - 0.05 * n
