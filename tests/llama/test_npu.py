"""Llama, Qwen3 and MiniCPM5's dense models on the NPU against the fp32 CPU model of the same GGUF weights
(models.llama, models.minicpm5.dense, tests/llama/cpu.py), teacher-forced: KL(same) of the next-token distributions
measures the implementation error alone. A chat prompt runs through the prefill (one chunk), then its continuation one
token and four tokens per dispatch, in both K formats of the KV cache (Qwen3: hi + lo, its default); a 4800-token essay
prompt (prefill chunks) and 128 tokens after it (single positions reach a KL of 0.1, so few of them would measure
one)."""

import pytest
import torch

from artlite.gguf_model import GGUFFile
from artlite.model_config import LlamaConfig
from artlite.overlay import WeightBuffer
from models import open_model
from models.llama.image import LlamaImage
from models.llama.llama import Llama, NpuLlama
from models.llama.tokenizer import chat_prompt
from models.npu_model import auto_capacity

from ..common import cached_ref, essays, forced_logits, model_key
from ..model_files import llama_path
from ..numerics import kl_agree
from . import cpu as llama_cpu

pytestmark = pytest.mark.slow  # GGUF models + CPU references: run with --run-slow

PROMPT = "Explain how photosynthesis works in plants, step by step."
DATE = "26 Jul 2024"  # a fixed system-header date: today's would change the CPU references' cache key daily
# a fixed continuation (teacher forcing): the CPU and NPU models see the same tokens
TEXT = ("Photosynthesis is the process by which plants, algae and some bacteria convert light energy into "
        "chemical energy. It takes place in the chloroplasts, mainly in the leaves.")
# the model-level gates, one per architecture the apps run (a qwen3 model has no single K: model_config.qwen3_gguf);
# the other formats' slices run in test_decode.py
CASES = [("Q4_K_M", "1B", "single"), ("Q4_K_M", "1B", "hilo"), ("BF16", "1B", "single"), ("Q4_K_M", "3B", "single"),
         ("Q4_K_S", "8B", "single"), ("Q4_1", "qwen3:0.6B", "hilo"), ("Q8_0", "qwen3:embedding-0.6B", "hilo"),
         ("Q4_K_M", "minicpm5:1B", "single"), ("Q4_K_M", "minicpm5:1B", "hilo"), ("Q4_K_M", "minicpm5:2B", "single")]


def _cpu_logits(path: str, seq: list[int], first: int) -> torch.Tensor:
    """CPU fp32 logits of positions first .. len(seq) - 1 of seq (cached in tests/refs)."""
    return cached_ref(path, "cpu_logits", (model_key(path), seq, first),
                      lambda: llama_cpu.LlamaCpu(GGUFFile(path)).logits(seq, slice(first, None)),
                      sources=[llama_cpu.__file__])


@pytest.mark.parametrize(("quant", "size", "kv_k"), CASES, ids=[f"{q}-{s}-{k}" for q, s, k in CASES])
def test_llama_npu_teacher_forced(quant: str, size: str, kv_k: str) -> None:
    path = llama_path(quant, size)
    model = open_model(path, kv_k=kv_k)
    assert model.generates == (size != "qwen3:embedding-0.6B")
    messages = [{"role": "user", "content": PROMPT}]
    prompt = model.tokenizer.encode(chat_prompt(model.gguf, messages, date=DATE)) if isinstance(model, Llama) else \
        model.chat(messages)
    seq = prompt + model.tokenizer.encode(TEXT)
    first = len(prompt) - 1  # (the prompt's tokens before its last run without logits)
    want = _cpu_logits(path, seq, first)
    # (an embedding model's file, whose app holds no LM head: its Q8_0 tiles of 8 rows on an image that does)
    if model.generates:
        npu = model.load(capacity=256)
    else:
        g = GGUFFile(path)
        npu = NpuLlama(g, capacity=256, kv_k=kv_k, weights=WeightBuffer(LlamaImage(g, LlamaConfig.from_gguf(g))))
    for batch in (1, 4):
        got = forced_logits(npu, seq, first, batch=batch)
        kl, agree = kl_agree(want, got)
        print(f"{size} {quant} {kv_k}, {batch} per dispatch: KL(same) {kl:.5f}, argmax agreement {agree:.3f}")
        assert kl < 0.006 and agree > 0.9, f"KL(same) {kl:.5f}, argmax agreement {agree:.3f}"


@pytest.mark.parametrize(("quant", "size"), [("Q4_K_M", "1B"), ("Q4_K_S", "8B"), ("Q4_1", "qwen3:0.6B"),
                                             ("Q4_K_M", "minicpm5:1B"), ("Q4_K_M", "minicpm5:2B")])
def test_llama_npu_long_prompt(quant: str, size: str) -> None:
    """A 4800-token essay prompt (prefill chunks) and 128 tokens after it, one per dispatch."""
    path = llama_path(quant, size)
    P, N = 4800, 128
    model = open_model(path)
    ids = model.encode(essays())[:P + N]
    want = _cpu_logits(path, ids, P - 1)
    npu: NpuLlama = model.load(capacity=auto_capacity(P + N))
    got = forced_logits(npu, ids, P - 1, batch=1)
    kl, agree = kl_agree(want, got)
    print(f"{size} {quant} at {P}: KL(same) {kl:.5f}, argmax agreement {agree:.3f}")
    assert kl < 0.006 and agree > 0.85, f"KL(same) {kl:.5f}, argmax agreement {agree:.3f}"
