"""MiniCPM5's host side, the same for its MoE model (``minicpm5``) and its dense ones (``dense``): the tokenizer, the
chat template, the thoughts and the tool calls.

The chat template (the file's): ChatML turns ``<|im_start|>`` role .. ``<|im_end|>`` after the file's BOS (the template
writes it); a reply begins ``<think>`` (thinking) or with an empty thought; every earlier reply keeps its thought, from
``reasoning_content`` or from the start of its content (``preserve``; else dropped; the 1B's template writes only those
after the last user message); tool results in ``<tool_response>`` in a user turn; tools as JSON lines in ``<tools>``,
calls as ``<function name="F"><param name="K">V</param></function>``, a value with ``<``, ``&`` or a newline in CDATA
(``server.tools``). The markers of the calls are control tokens, which a generation's text keeps (``Model.markers``). An
argument of an earlier call that is not a string goes to the template as its JSON text (``json_arguments``): the files'
templates write such a value as Python does (``True``, ``{'a': 1}``), the Hugging Face repository's as JSON. A
generation ends at ``</s>`` or ``<|im_end|>``."""

import json
import re
from typing import Any, ClassVar

from artlite.decode.image import NormedImage
from artlite.decode.kv import kv_precision
from artlite.hf_model import open_weights
from artlite.model_config import LlamaConfig, MiniCPM5Config
from artlite.overlay import WeightBuffer

from ..model import Model
from ..sampling import Sampling
from ..templating import drop_reasoning, switches
from ..tokenizer import BpeTokenizer, chat_prompt

_INLINE_THOUGHT = re.compile(r"\A\s*<think>.*?</think>\n*", re.DOTALL)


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


def _without_thoughts(messages: list[dict[str, Any]]) -> list[dict[str, object]]:
    """The messages without their thoughts: every ``reasoning_content``, and a thought written at the start of an
    assistant's content (the template would read it from there)."""
    return [{**m, "content": _INLINE_THOUGHT.sub("", content)}
            if m.get("role") == "assistant" and isinstance(content := m.get("content"), str) else m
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


def json_arguments(messages: list[dict[str, Any]]) -> list[dict[str, object]]:
    """The messages with every argument of their tool calls a string (module docstring). ValueError: ``tool_calls`` that
    are not a list of calls."""
    for m in messages:
        if not isinstance(m.get("tool_calls") or [], list):
            raise ValueError(f"tool_calls is not a list: {m['tool_calls']!r}")  # noqa: TRY004 (as above)
    return [{**m, "tool_calls": [_json_values(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m
            for m in messages]


class MiniCPM5Chat(Model):
    """A MiniCPM5 file: the architecture, tokenizer and chat template from its metadata (module docstring). Opening the
    file allocates the weight image's buffer and packs it in a thread (``WeightBuffer``) while the tokenizer and the
    designs load. ``kv_k``: the KV caches' K precision ("single", the default; "hilo")."""

    name = "MiniCPM5"
    parallel = True
    thinks = True
    reasoning = ("<think>", "</think>")
    thought_first = True
    markers = ("<think>", "</think>", "<function", "</function>", "<param", "</param>")
    TEMPERATURES: ClassVar[tuple[float, float]]  # (not thinking, thinking) of a file without general.sampling.temp

    def __init__(self, path: str, *, kv_k: str = "single"):
        kv_precision(kv_k)  # (a K precision the overlays take, before the file opens)
        self.gguf = open_weights(path)
        image = self._image()
        self.cfg: MiniCPM5Config | LlamaConfig = image.cfg
        if (bos := self.gguf.meta.get("tokenizer.ggml.bos_token_id")) is None:
            raise ValueError(f"{self.gguf.path}: no tokenizer.ggml.bos_token_id in the metadata")
        self.weights = WeightBuffer(image)
        # (MiniCPM5's split whatever the file's tokenizer.ggml.pre says: minicpm5, or the 1B's llama-bpe)
        self.tokenizer = BpeTokenizer(self.gguf, preserved=self.markers, pre="minicpm5")
        self.eos_token_ids = self.cfg.eos_token_ids
        self.bos = int(bos)
        self.bos_token = self.tokenizer.decode([self.bos], special=True)
        self.kv_k = kv_k

    def _image(self) -> NormedImage:
        """The file's weight image, laid out (its ``cfg``: the model's configuration). NotImplementedError: a file whose
        shapes or formats the model does not take."""
        raise NotImplementedError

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
        """The file's sampling (general.sampling.*), else the model card's: ``TEMPERATURES``, top-p 0.95, top-k off."""
        return Sampling.of_file(self.cfg.sampling, temp=self.TEMPERATURES[think], top_p=0.95)
