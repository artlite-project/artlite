"""OpenAI's gpt-oss-20b from a GGUF file (``artlite.model_config.GptOssConfig``): 21B parameters in 24 layers, sliding-window
layers of 128 keys and full ones in turn with learned attention sinks, a mixture of 32 experts of which 4 run per token
(3.6B active) and no shared expert. Tested: unsloth's Q4_K_M (``model_config.gpt_oss_gguf()``), whose experts are the
model's trained MXFP4 weights.

A decode dispatch runs 1 .. 4 consecutive tokens through every layer and the LM head on one stream of the weights
(``gpt_oss.overlay.GptOssOverlay``): the projections and the experts on the main cores and their helpers, the routing on
the helpers (the experts' tiles pushed by the columns themselves: ``decode.route``), the attention and its KV caches on
the attention cores. Prompts run in chunks of up to 8192 tokens through the prefill (``gpt_oss.prefill.GptOssPrefill``:
the same weight image and caches). The host reads the tokens' embedding rows from the mapped file and samples from the
logits.

Without a drafter, rounds of drafts come from the context alone (a step's other slots: ``speculative``). A device may
hold several sequences, each with KV caches of its own, and be a model per sequence (``OverlayModel.lanes``): the lanes
that generate share their decode steps, a slot each.

The KV caches hold K as hi + lo bfp16 blocks by default (``kv_k``; "single": one block per 8 dims, a third fewer bytes,
the attention's error 3 - 4 times as large): 41.5 KB a position over the 24 layers."""

from artlite.decode.kv import kv_precision
from artlite.gguf_model import GGUFFile
from artlite.overlay import WeightBuffer

from ..overlay_model import OverlayModel
from .chat import GptOssChat
from .image import GptOssImage
from .overlay import GptOssOverlay
from .prefill import GptOssPrefill


class NpuGptOss(OverlayModel):
    """The model on the NPU. ``capacity``: the positions the KV caches hold; ``kv_k``: their K precision ("hilo",
    "single"); ``prefill``: prompts in chunks through the prefill (else as decode steps); ``weights``: the weight image's
    buffer, allocated ahead (``WeightBuffer``); ``wrap``: the sliding-window caches' ring (``GptOssOverlay``);
    ``sequences``: the sequences the device holds, each with KV caches of ``capacity`` positions (``lanes``: the model of
    each; their generations share decode steps)."""

    STEP_COST = (1.0, 1.38, 1.58, 1.78)  # (steps of 1 .. 4 slots at 1K: 41.7 ms for one; each slot's own experts)
    LANE_SHARED = (*OverlayModel.LANE_SHARED, "gguf")

    @property
    def recurrent(self) -> bool:
        """(sliding-window caches as rings, ``GptOssOverlay``'s past ``WRAP`` groups: the sequence goes back only to a
        checkpoint, which holds their windows)"""
        return self.overlay.wraps

    def __init__(self, gguf: GGUFFile, *, capacity: int = 4096, kv_k: str = "hilo", prefill: bool = True,
                 weights: WeightBuffer, wrap: int | None = None, sequences: int = 1):
        self.gguf = gguf
        self.overlay = GptOssOverlay(gguf, max_positions=capacity, kv_k=kv_k, weights=weights, wrap=wrap,
                                     sequences=sequences)
        self.cfg = self.overlay.cfg
        self.eos_token_ids = self.cfg.eos_token_ids
        self.prefill = GptOssPrefill(self.overlay) if prefill else None
        self._open()
        self._w_out = gguf.tensor("output_norm.weight").dequantize().reshape(-1)
        gguf.release()
        self.position = 0
        self._open_lanes()

    def describe(self) -> str:
        ov = self.overlay
        return (f"{ov.image.nbytes / 1e9:.2f} GB of weights ({ov.image.streamed_bytes() / 1e9:.2f} GB dense), "
                f"{self._kv_phrase()} ({self.capacity} positions, K {'hi + lo' if ov.kp == 2 else 'single'})")


class GptOss(GptOssChat):
    """A gpt-oss GGUF file (``chat.GptOssChat``). Opening the file allocates the weight image's buffer and packs it in a
    thread (``WeightBuffer``) while the tokenizer and the designs load. ``kv_k``: the KV caches' K precision ("hilo",
    the default; "single")."""

    parallel = True

    def __init__(self, path: str, *, kv_k: str = "hilo"):
        kv_precision(kv_k)  # (a K precision the overlay takes, before the file opens)
        super().__init__(path)
        self.weights = WeightBuffer(GptOssImage(self.gguf, self.cfg))
        self.kv_k = kv_k

    def load(self, *, capacity: int, prefill: bool = True, sequences: int = 1) -> NpuGptOss:
        return NpuGptOss(self.gguf, capacity=capacity, kv_k=self.kv_k, prefill=prefill, weights=self.weights,
                         sequences=sequences)


__all__ = ["GptOss", "NpuGptOss"]
