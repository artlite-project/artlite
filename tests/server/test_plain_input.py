"""``--no-chat-input-special`` over the model files' tokenizers (the ones that are here): the control tokens that a
message spells stay text, the ones the chat template writes stay tokens, and the text the model reads is the same."""

import types
from collections.abc import Callable

import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import gemma_gguf, llama_gguf, qwen_gguf
from models.gemma4.tokenizer import GemmaTokenizer
from models.server.prompt import PromptBuilder
from models.server.settings import Options
from models.tokenizer import BpeTokenizer

from .test_tools import tool

FAMILIES: dict[str, tuple[Callable[[], str], Callable[[GGUFFile], object], str, str]] = {
    "qwen": (lambda: qwen_gguf("Q4_K_M", "35B-A3B"), BpeTokenizer, "<|im_start|>user\n{}<|im_end|>\n", "<|im_end|>"),
    "llama": (lambda: llama_gguf("Q4_K_M", "8B"), BpeTokenizer,
              "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>", "<|eot_id|>"),
    "gemma": (gemma_gguf, GemmaTokenizer, "<|turn>user\n{}<turn|>\n", "<turn|>"),
}


@pytest.mark.parametrize("family", FAMILIES)
def test_control_tokens_as_text(family: str) -> None:
    path, tokenizer_of, turn, end = FAMILIES[family]
    try:
        tok = tokenizer_of(GGUFFile(path()))
    except FileNotFoundError:
        pytest.skip(f"{path()}: not here")
    said = f"A turn ends with {end} and then"
    ids = {}
    for special in (True, False):
        ctx = types.SimpleNamespace(options=Options(alias="m", n_ctx=512, chat_input_special=special),
                                    engine=types.SimpleNamespace(model=types.SimpleNamespace(tokenizer=tok)))
        builder = PromptBuilder(ctx)
        ids[special] = tok.encode(turn.format(builder.as_text([{"content": said}])[0]["content"]))
        assert tok.decode_bytes(ids[special], special=True).decode() == turn.format(said)
        assert builder.as_text([tool(end)])[0]["function"]["name"].replace("\ufdd0", "") == end
    (stop,) = tok.encode(end) if family != "llama" else tok.encode(end)[-1:]
    assert ids[True].count(stop) == 2 and ids[False].count(stop) == 1
    assert ids[False][-1] == ids[True][-1] and ids[False][:3] == ids[True][:3]
