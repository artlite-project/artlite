"""Qwen4 with an image on the NPU (``models.qwen35.qwen.Qwen`` with Qwen4's mmproj: Qwen3-VL's encoder,
``models.qwen3vl``) against llama.cpp's media path on the CPU (``qwen4_goldens.image``: the astronaut and a question,
llama.cpp's greedy answer teacher-forced):

- the encoder on llama.cpp's pixels (its inp_raw) per merged token against the float64 encoder (``tests.qwen3vl.ref``)
  within the Qwen3-VL encoder's bounds (``tests/qwen3vl/test_encoder``: median 0.055, p90 0.17; measured 0.041 /
  0.121). Not against llama.cpp's embeddings: those are 1.8% (rel-rms) from the float64 encoder themselves, its
  activations in bf16, the NPU's 5.4%;
- the app's path (``Qwen(mmproj=)``: the chat prompt with the image, the NPU encoder's embeddings through the prefill
  and decode steps) teacher-forced over the answer: the prompt's tokens and positions llama.cpp's; the KL against
  llama.cpp's run within 1.3 x that of the same prompt with llama.cpp's own embeddings (the language model's own
  distance; measured 0.0416 against 0.0506, the two NPU runs 0.0164 apart), the argmax agreement within 0.05 of it
  (both 0.932)."""

import numpy as np
import pytest
import torch

from models.qwen3vl import host as Q
from models.qwen35.qwen import Qwen
from models.sequence import MEDIA

from ..common import ASTRONAUT
from ..numerics import kl_report, kl_rows, rel_rows
from ..qwen3vl import ref as V
from . import qwen4_goldens as goldens

pytestmark = pytest.mark.slow  # the whole model: run with --run-slow


def test_image() -> None:
    goldens.require_qwen4()
    text, answer, gold = goldens.image()
    answer = list(answer)
    app = Qwen(goldens.MODEL, mmproj=goldens.MMPROJ, spec_type="none")
    # (the encoder on llama.cpp's pixels: (x / 255 - 0.5) / 0.5 back to their 8-bit values)
    raw = gold.tensor("inp_raw", 0)
    px = np.rint((raw * 0.5 + 0.5) * 255).astype(np.uint8).transpose(1, 2, 0).copy()
    e = rel_rows(np.asarray(app.vision.encoder(px), np.float64), V.Encoder(goldens.MMPROJ).forward(raw).numpy())
    print(f"encoder vs float64 per token: median {np.median(e):.4f}, p90 {np.percentile(e, 90):.4f}, max {e.max():.3f}")
    assert np.median(e) < 0.055 and np.percentile(e, 90) < 0.17

    question = goldens.IMAGE_QUESTION[0]["content"][1]["text"]
    prompt = app.chat([{"role": "user", "content": [{"type": "image", "image": ASTRONAUT},
                                                    {"type": "text", "text": question}]}])
    grid = Q.Grid(raw.shape[1] // 32, raw.shape[2] // 32)
    head, tail = text.split(Q.IMAGE_PAD)
    seq = app.encode(head) + grid.sequence(gold.embd(0)) + app.encode(tail)
    ids = [t for c in gold.chunks for t in c.get("text", [MEDIA] * c.get("image", 0))]
    assert ids == list(seq.ids) + answer, "the prompt's tokens: llama.cpp's"
    assert np.array_equal(prompt.ids, seq.ids) and np.array_equal(prompt.pos, seq.pos)
    want = torch.from_numpy(np.asarray(gold.logits, np.float32)[-len(answer) - 1:-1].copy())
    model = app.load(capacity=1024)

    def forced(p: object) -> torch.Tensor:
        model.reset()
        return torch.from_numpy(np.stack([model.forward(p)] + [model.step(t) for t in answer[:-1]]))
    npu, llama = forced(prompt), forced(seq)
    kl, agree = kl_report("the NPU encoder", want, npu)
    kl0, agree0 = kl_report("llama.cpp's embeddings", want, llama)
    print(f"the two NPU runs: KL {float(kl_rows(llama, npu).mean()):.4f}")
    assert kl < 1.3 * kl0 and agree > agree0 - 0.05
