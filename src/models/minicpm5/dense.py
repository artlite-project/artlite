"""MiniCPM5 1B and 2B, dense models in GGUF architecture ``llama``: Llama's layers with 2 KV heads of 8 query heads each
(``models.llama.llama.NpuLlama``: its overlay and prefill), under MiniCPM5's tokenizer and chat template
(``chat.MiniCPM5Chat``). ``models.architecture`` names such a file ``minicpm5`` by its vocabulary (``is_minicpm5``): the
converted files of the family carry chat templates of several kinds, and the 1B's name Llama 3's pre-tokenizer. The
official files: ``model_config.minicpm5_gguf(size="1B")``, ``"2B"``."""

import json

import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.model_config import LlamaConfig

from ..llama.image import LlamaImage
from ..llama.llama import NpuLlama
from ..llama.overlay import check_formats
from .chat import MiniCPM5Chat


def is_minicpm5(gguf: GGUFFile) -> bool:
    """Whether a file's vocabulary is MiniCPM5's: its pre-tokenizer says so, or ``<function`` is among its first tokens
    (one of the markers of the model's calls)."""
    key = "tokenizer.ggml.tokens"
    if gguf.meta.get("tokenizer.ggml.pre") == "minicpm5":
        return True
    return gguf.has_strings(key) and gguf.string_count(key) > 64 and \
        "<function" in json.loads(gguf.strings_json(key, np.arange(64)))


class MiniCPM5Dense(MiniCPM5Chat):
    """A dense MiniCPM5's GGUF file (``chat.MiniCPM5Chat``)."""

    TEMPERATURES = (0.7, 0.9)  # (the 1B's model card; the 2B's files hold theirs)

    def _image(self) -> LlamaImage:
        image = LlamaImage(self.gguf, LlamaConfig.from_gguf(self.gguf))
        check_formats(image)
        return image

    def load(self, *, capacity: int, prefill: bool = True, sequences: int = 1) -> NpuLlama:
        return NpuLlama(self.gguf, capacity=capacity, kv_k=self.kv_k, prefill=prefill, weights=self.weights,
                        sequences=sequences)


__all__ = ["MiniCPM5Dense", "is_minicpm5"]
