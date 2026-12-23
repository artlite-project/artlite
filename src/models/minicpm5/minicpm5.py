"""MiniCPM5-15B-A2.5B from a GGUF file (``artlite.model_config.MiniCPM5Config``): 28 layers of full attention with an
output gate, a dense first FFN, then a mixture of 160 experts of which 16 run per token and a shared expert. The
official file: ``model_config.minicpm5_gguf()``.

A decode dispatch runs 1 .. 4 consecutive tokens through every layer and the LM head on one stream of the weights
(``minicpm5.overlay.MiniCPM5Overlay``): the projections and the experts on the main cores and their helpers, the routing
on the helpers (the experts' tiles pushed by the columns themselves: ``decode.route``), the attention, its output gate
and its KV caches on the attention cores. Prompts run in chunks of up to 4096 tokens through the prefill
(``minicpm5.prefill.MiniCPM5Prefill``: layer-major from one library ELF on the same weight image, the host routing each
MoE layer's tokens between its pieces), which leaves the caches the decode continues from. The host reads the tokens'
embedding rows from the mapped file and samples from the logits.

Without a drafter, rounds of drafts come from the context alone (a step's other slots: ``speculative``). A device may
hold several sequences, each with KV caches of its own, and be a model per sequence (``OverlayModel.lanes``): the lanes
that generate share their decode steps, a slot each.

The KV caches hold K as one bfp16 block per 8 dims by default (``kv_k``; "hilo": hi + lo blocks, half as many bytes
more): on 32 texts of 512 tokens the next tokens' likelihood is the same with either."""

from artlite.gguf_model import GGUFFile
from artlite.model_config import MiniCPM5Config
from artlite.overlay import WeightBuffer

from ..overlay_model import OverlayModel
from .chat import MiniCPM5Chat
from .image import MiniCPM5Image
from .overlay import MiniCPM5Overlay
from .prefill import MiniCPM5Prefill


class NpuMiniCPM5(OverlayModel):
    """The model on the NPU. ``capacity``: the positions the KV caches hold; ``kv_k``: their K precision ("single",
    "hilo"); ``prefill``: prompts in chunks through the prefill (else as decode steps); ``weights``: the weight image's
    buffer, allocated ahead (``WeightBuffer``); ``sequences``: the sequences the device holds, each with KV caches of
    ``capacity`` positions (``lanes``: the model of each; their generations share decode steps)."""

    STEP_COST = (1.0, 1.33, 1.72, 2.01)  # (steps of 1 .. 4 slots at 1K: 27.3 ms for one; each slot's own experts)
    LANE_SHARED = (*OverlayModel.LANE_SHARED, "gguf")

    def __init__(self, gguf: GGUFFile, *, capacity: int = 4096, kv_k: str = "single", prefill: bool = True,
                 weights: WeightBuffer, sequences: int = 1):
        self.gguf = gguf
        self.overlay = MiniCPM5Overlay(gguf, max_positions=capacity, kv_k=kv_k, weights=weights, sequences=sequences)
        self.cfg = self.overlay.cfg
        self.eos_token_ids = self.cfg.eos_token_ids
        self.prefill = MiniCPM5Prefill(self.overlay) if prefill else None
        self._open()
        self._w_out = gguf.tensor("output_norm.weight").dequantize().reshape(-1)
        gguf.release()
        self.position = 0
        self._open_lanes()

    def describe(self) -> str:
        ov = self.overlay
        return (f"{ov.image.nbytes / 1e9:.2f} GB of weights ({ov.image.streamed_bytes() / 1e9:.2f} GB dense), "
                f"{self._kv_phrase()} ({self.capacity} positions, K {'hi + lo' if ov.kp == 2 else 'single'})")


class MiniCPM5(MiniCPM5Chat):
    """A minicpm5_moe GGUF file (``chat.MiniCPM5Chat``)."""

    TEMPERATURES = (1.0, 1.0)

    def _image(self) -> MiniCPM5Image:
        return MiniCPM5Image(self.gguf, MiniCPM5Config.from_gguf(self.gguf))

    def load(self, *, capacity: int, prefill: bool = True, sequences: int = 1) -> NpuMiniCPM5:
        return NpuMiniCPM5(self.gguf, capacity=capacity, kv_k=self.kv_k, prefill=prefill, weights=self.weights,
                           sequences=sequences)


__all__ = ["MiniCPM5", "NpuMiniCPM5"]
