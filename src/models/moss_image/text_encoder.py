"""MOSS-Image's text encoder on the NPU (``TextEncoder``): Qwen3.5-9B's text model through ``models.qwen35`` as a
readout model (its weight image without an LM head), a prompt's rows the output-normed hidden states of every token,
as the official ``encode_prompt`` takes ``last_hidden_state``.

A prompt is encoded as the official encodes it: alone (no padding, no other prompt in its sequence), in Qwen's chat
template as the user's message with thinking enabled (``<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n
<think>\\n``), its first ``max_length`` tokens. The ids come from the pipeline's own tokenizer (``tokenizer/``), whose
split differs from Qwen3.5's on combining marks (``hf_model._Qwen35Text``), whatever file holds the weights.

The weights: the checkpoint's ``text_encoder/`` (bf16, rounded to bfp16 tiles at load: 7.9 GB on the NPU without the
head), or a GGUF file of the same network (Qwen3.5-9B; a Q4_K_M one is 5.3 GB, its rows further from the official's yet
its images within the official's: the low-memory option). Each new prompt runs alone from position 0 (one weight pass
for a short prompt, ~165 ms): packed prefill chunks (``NpuModel.readouts``) would encode a few prompts in one pass, but
a prompt's rows would then round by its chunk's company (its segment's place in the GDN scan), and so would a seed's
image. The rows of recent prompts are kept (``CACHE_BYTES``, by their ids): the official's default negative prompt
(empty) is encoded at load, a seed sweep's prompt once."""

import os
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np

from artlite.hf_model import HfModel, open_weights
from artlite.model_config import QwenConfig

from .. import architecture, open_model
from ..templating import chat_template, file_template
from ..tokenizer import BpeTokenizer

MAX_SEQUENCE_LENGTH = 4096  # (the official's longest prompt, in tokens)
CACHE_BYTES = 256 << 20  # (the rows kept of recent prompts: an empty prompt's 160 KB, a 4096-token one's 64 MB)


def prompt_ids(tokenizer: BpeTokenizer, template: str, prompt: str, max_length: int) -> list[int]:
    """A prompt's token ids as the official encodes it: the chat template's user turn with thinking enabled up to the
    assistant's turn, special tokens parsed, the first ``max_length`` ids (the tokenizer's right truncation)."""
    text = chat_template(template, [{"role": "user", "content": prompt}], enable_thinking=True)
    return tokenizer.encode(text)[:max_length]


def check_weights(path: str, weights: str, vocab: HfModel | None = None) -> None:
    """ValueError unless ``weights`` (a GGUF file) holds the network of the MOSS-Image directory's text encoder,
    Qwen3.5-9B (its architecture and shapes; ``vocab``: the directory's ``text_encoder/`` opened)."""
    enc = os.path.join(path, "text_encoder")
    if architecture(weights) != "qwen35":
        raise ValueError(f"{weights}: not a Qwen3.5 model (MOSS-Image's text encoder is Qwen3.5-9B)")
    want, got = QwenConfig.from_gguf(vocab or HfModel(enc)), QwenConfig.from_gguf(open_weights(weights))
    shape = ("hidden_size", "num_hidden_layers", "intermediate_size", "attention", "vocab_size")
    if differ := [k for k in shape if getattr(want, k) != getattr(got, k)]:
        raise ValueError(f"{weights}: not the network of {enc}, Qwen3.5-9B (its {', '.join(differ)} differ)")


class TextEncoder:
    """The text encoder of a MOSS-Image directory on the NPU (``weights``: a GGUF file of the same network in place
    of its ``text_encoder/``); ``prompt_dim``: the DiT's text width (its rows' width)."""

    def __init__(self, path: str, *, weights: str | None = None, prompt_dim: int = 4096):
        enc = os.path.join(path, "text_encoder")
        vocab = HfModel(enc)  # (the pipeline's tokenizer and template, whatever file holds the weights)
        if weights is not None:
            check_weights(path, weights, vocab)
        self.model = open_model(weights or enc, readout=True)
        if self.model.cfg.hidden_size != prompt_dim:
            raise ValueError(f"{weights or enc}: rows of {self.model.cfg.hidden_size}, the DiT reads {prompt_dim}")
        self.tokenizer = self.model.tokenizer if weights is None else BpeTokenizer(vocab)
        self.template = file_template(vocab)
        self.npu = self.model.load(capacity=MAX_SEQUENCE_LENGTH)
        self._rows: OrderedDict[tuple[int, ...], np.ndarray] = OrderedDict()
        self([""])  # (the official's default negative prompt, at load: also the first chunk's transactions built)

    def describe(self) -> str:
        return self.npu.describe()

    def ids(self, prompt: str, max_length: int = MAX_SEQUENCE_LENGTH) -> list[int]:
        """The prompt's token ids (``prompt_ids``)."""
        return prompt_ids(self.tokenizer, self.template, prompt, max_length)

    def length(self, prompt: str) -> int:
        """The prompt's tokens in its chat template before the cut at ``max_length``."""
        return len(prompt_ids(self.tokenizer, self.template, prompt, 1 << 62))

    def __call__(self, prompts: Sequence[str], max_length: int = MAX_SEQUENCE_LENGTH) -> list[np.ndarray]:
        """Each prompt's rows (L, 4096) fp32 (the ones not kept from earlier calls encoded, each alone)."""
        if not 1 <= max_length <= MAX_SEQUENCE_LENGTH:
            raise ValueError(f"max_length must be between 1 and {MAX_SEQUENCE_LENGTH}")
        keys = [tuple(self.ids(p, max_length)) for p in prompts]
        for k in dict.fromkeys(keys):
            if k not in self._rows:
                self.npu.reset()
                self._rows[k] = self.npu.outputs(list(k))
        out = []
        for k in keys:
            self._rows.move_to_end(k)
            out.append(self._rows[k])
        size = sum(r.nbytes for r in self._rows.values())
        while size > CACHE_BYTES and len(self._rows) > len(set(keys)):
            size -= self._rows.popitem(last=False)[1].nbytes
        return out
