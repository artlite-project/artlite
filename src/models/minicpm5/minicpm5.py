"""MiniCPM5-15B-A2.5B from a GGUF file (``artlite.model_config.MiniCPM5Config``): 28 layers of full attention with an
output gate, a dense first FFN, then a mixture of 160 experts of which 16 run per token and a shared expert. The
official file: ``model_config.minicpm5_gguf()``.

A decode dispatch runs 1 or 2 consecutive tokens through every layer and the LM head on one stream of the weights
(``minicpm5.overlay.MiniCPM5Overlay``): the projections and the experts on the main cores and their helpers, the routing
on the helpers (the experts' tiles pushed by the columns themselves: ``decode.route``), the attention, its output gate
and its KV caches on the attention cores. Prompts run in chunks of up to 4096 tokens through the prefill
(``minicpm5.prefill.MiniCPM5Prefill``: layer-major from one library ELF on the same weight image, the host routing each
MoE layer's tokens between its pieces), which leaves the caches the decode continues from. The host reads the tokens'
embedding rows from the mapped file and samples from the logits.

Without a drafter, rounds of drafts come from the context alone (a step's second slot: ``speculative``). A device may
hold several sequences, each with KV caches of its own, and be a model per sequence (``OverlayModel.lanes``): the lanes
that generate share their decode steps, a slot each.

The KV caches hold K as one bfp16 block per 8 dims by default (``kv_k``; "hilo": hi + lo blocks, half as many bytes
more): on 32 texts of 512 tokens the next tokens' likelihood is the same with either.

The chat template (the file's): ChatML turns ``<|im_start|>`` role .. ``<|im_end|>`` after the file's BOS (the template
writes it); a reply begins ``<think>`` (thinking) or with an empty thought; every earlier reply keeps its thought, from
``reasoning_content`` or from the start of its content (``preserve``; else dropped); tool results in ``<tool_response>``
in a user turn; tools as JSON lines in ``<tools>``, calls as
``<function name="F"><param name="K">V</param></function>``, a value with ``<``, ``&`` or a newline in CDATA
(``server.tools``). The markers of the calls are control tokens, which a generation's text keeps (``Model.markers``). An
argument of an earlier call that is not a string goes to the template as its JSON text (``json_arguments``): the file's
template writes such a value as Python does (``True``, ``{'a': 1}``), the Hugging Face repository's as JSON. A
generation ends at ``</s>`` or ``<|im_end|>``."""

import json
import re

from artlite.decode.kv import kv_precision
from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights
from artlite.model_config import MiniCPM5Config
from artlite.overlay import WeightBuffer

from ..model import Model
from ..overlay_model import OverlayModel
from ..sampling import TOP_K_ALL, Sampling
from ..templating import drop_reasoning, switches
from ..tokenizer import BpeTokenizer, chat_prompt
from .image import MiniCPM5Image
from .overlay import MiniCPM5Overlay
from .prefill import MiniCPM5Prefill

_INLINE_THOUGHT = re.compile(r"\A\s*<think>.*?</think>\n*", re.DOTALL)


class NpuMiniCPM5(OverlayModel):
    """The model on the NPU. ``capacity``: the positions the KV caches hold; ``kv_k``: their K precision ("single",
    "hilo"); ``prefill``: prompts in chunks through the prefill (else as decode steps); ``weights``: the weight image's
    buffer, allocated ahead (``WeightBuffer``); ``sequences``: the sequences the device holds, each with KV caches of
    ``capacity`` positions (``lanes``: the model of each; their generations share decode steps)."""

    STEP_COST = (1.0, 1.4)  # (a step of 2 slots: each slot's own experts)
    LANE_SHARED = (*OverlayModel.LANE_SHARED, "gguf")

    def __init__(self, gguf: GGUFFile, *, capacity: int = 4096, kv_k: str = "single", prefill: bool = True,
                 weights: WeightBuffer, sequences: int = 1):
        self.gguf = gguf
        self.overlay = MiniCPM5Overlay(gguf, max_positions=capacity, kv_k=kv_k, weights=weights, sequences=sequences)
        self.DRAFTS = self.overlay.step_slots - 1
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


def _joined(message: dict[str, object]) -> dict[str, object]:
    """The message with its content's text parts as one string (the file's template takes a string alone: a list would
    render as an empty message). ValueError: a part that is not text."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    if not all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        kinds = [p.get("type") if isinstance(p, dict) else type(p).__name__ for p in content]
        raise ValueError(f"MiniCPM5 takes text parts alone, not parts of types {kinds}")
    return {**message, "content": "\n".join(str(p.get("text", "")) for p in content)}


def _without_thoughts(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """The messages without their thoughts: every ``reasoning_content``, and a thought written at the start of an
    assistant's content (the template would read it from there)."""
    return [{**m, "content": _INLINE_THOUGHT.sub("", m["content"])}
            if m.get("role") == "assistant" and isinstance(m.get("content"), str) else m
            for m in drop_reasoning(messages)]


def _json_values(call: dict[str, object]) -> dict[str, object]:
    """A tool call (OpenAI's, or its ``function`` alone, as the template takes both) with every argument that is not a
    string as its JSON text. ValueError: not a call (the template would write one without a name)."""
    function = (call.get("function") or call) if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise ValueError(f"not a tool call: {call!r}")  # noqa: TRY004 (the server answers 400)
    args = function.get("arguments")
    if not isinstance(args, dict):
        return call
    function = {**function, "arguments": {k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                                          for k, v in args.items()}}
    return {**call, "function": function} if call.get("function") else function


def json_arguments(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """The messages with every argument of their tool calls a string (module docstring). ValueError: ``tool_calls`` that
    are not a list of calls."""
    for m in messages:
        if not isinstance(m.get("tool_calls") or [], list):
            raise ValueError(f"tool_calls is not a list: {m['tool_calls']!r}")  # noqa: TRY004 (as above)
    return [{**m, "tool_calls": [_json_values(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m
            for m in messages]


class MiniCPM5(Model):
    """A minicpm5_moe GGUF file: the architecture, tokenizer and chat template from its metadata (module docstring).
    Opening the file allocates the weight image's buffer and packs it in a thread (``WeightBuffer``) while the tokenizer
    and the designs load. ``kv_k``: the KV caches' K precision ("single", the default; "hilo")."""

    name = "MiniCPM5"
    parallel = True
    thinks = True
    reasoning = ("<think>", "</think>")
    thought_first = True
    markers = ("<think>", "</think>", "<function", "</function>", "<param", "</param>")

    def __init__(self, path: str, *, kv_k: str = "single"):
        kv_precision(kv_k)  # (a K precision the overlays take, before the file opens)
        self.gguf = open_weights(path)
        self.cfg = MiniCPM5Config.from_gguf(self.gguf)
        if (bos := self.gguf.meta.get("tokenizer.ggml.bos_token_id")) is None:
            raise ValueError(f"{self.gguf.path}: no tokenizer.ggml.bos_token_id in the metadata")
        self.weights = WeightBuffer(MiniCPM5Image(self.gguf, self.cfg))
        self.tokenizer = BpeTokenizer(self.gguf, preserved=self.markers)
        self.eos_token_ids = self.cfg.eos_token_ids
        self.bos = int(bos)
        self.bos_token = self.tokenizer.decode([self.bos], special=True)
        self.kv_k = kv_k

    def encode(self, text: str) -> list[int]:
        """Token ids of a raw text, after the BOS where the file asks for one (``add_bos_token``, as llama.cpp)."""
        bos = [self.bos] if self.gguf.meta.get("tokenizer.ggml.add_bos_token", True) else []
        return bos + self.tokenizer.encode(text)

    def chat_text(self, messages: list[dict[str, object]], *, think: bool = False,
                  tools: list[dict[str, object]] | None = None, preserve: bool = False,
                  variables: dict[str, object] | None = None) -> str:
        """The chat template's text of a conversation up to the assistant's turn (``preserve``: the earlier replies keep
        their thoughts; a continued last message keeps its own either way). Content given as text parts is joined by
        newlines; ValueError: a part that is not text."""
        think, preserve, variables = switches(variables, think=think, preserve=preserve)
        messages = [_joined(m) for m in messages]
        if not preserve:
            end = len(messages) - (variables.get("continue_final_message") is not None)
            messages = [*_without_thoughts(messages[:end]), *messages[end:]]
        return chat_prompt(self.gguf, json_arguments(messages), enable_thinking=think, tools=tools,
                           preserve_thinking=preserve, template=self.chat_template,
                           **{"bos_token": self.bos_token, **variables})

    def sampling(self, *, think: bool = False) -> Sampling:
        """The file's sampling (general.sampling.*: temperature 1, top-p 0.95; top-k off)."""
        s = {"temp": 1.0, "top_k": -1, "top_p": 0.95} | self.cfg.sampling
        k = int(s["top_k"])
        return Sampling(temp=s["temp"], top_k=k if k > 0 else TOP_K_ALL, top_p=s["top_p"],
                        repeat_penalty=s.get("penalty_repeat", 1.0), repeat_last_n=int(s.get("penalty_last_n", 64)))

    def load(self, *, capacity: int, prefill: bool = True, sequences: int = 1) -> NpuMiniCPM5:
        return NpuMiniCPM5(self.gguf, capacity=capacity, kv_k=self.kv_k, prefill=prefill, weights=self.weights,
                           sequences=sequences)


__all__ = ["MiniCPM5", "NpuMiniCPM5", "json_arguments"]
