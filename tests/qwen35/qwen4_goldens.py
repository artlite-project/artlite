"""Qwen4's llama.cpp goldens (CPU, UD-IQ4_XS; a llama.cpp build with Qwen4: ``ARTLITE_LLAMA_CPP_DIR``), cached in
``tests/refs`` (``python -m tests.qwen35.qwen4_goldens`` builds them all):

- ``CHATS``: 5 chat prompts of at most 2K tokens, and ``LONG``, one past QSA's 2051 dense positions (a summary of an
  essay), thinking off; ``greedy``: llama.cpp's greedy tokens after one (llama-server: the prompt in one graph, then a
  token a graph); ``greedy_forced``: its serial run teacher-forced through a chat and that reply (the logits that chose
  each token), ``greedy_split``: the same through llama-server's path (the floor), ``greedy_vulkan``: the serial run on
  llama.cpp's Vulkan build (another implementation);
- ``decode_1k``: 1024 tokens of the essays and 32 more, teacher-forced: llama.cpp's serial run (a token a graph: what
  a decode does) and its batched one (the prompt in one graph), whose KL is the floor of a decode's KL gate;
  ``decode_1k_vulkan``: the serial run on the Vulkan build;
- ``essay_8k``: 8192 tokens of the essays and 32 more: the prompt in ubatches of 512 then a token a graph, and the
  serial run (every token a graph): a prefill's KL gate and its floor; ``essay_8k_vulkan``: the serial run on the
  Vulkan build;
- ``selection``: the indexer's queries, raw keys and chosen blocks at every attention layer of a long prompt (the
  essays at 8K and 32K, a document in a chat at ~8K; ubatches of 2048: a query's choice of 512 blocks in each);
- ``image``: llama.cpp's media path for an image and a question, its greedy answer teacher-forced."""

import functools
import hashlib
import os

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf, qwen4_mmproj
from models.tokenizer import BpeTokenizer, chat_prompt

from ..common import ASTRONAUT, cached_ref, essays, model_key
from ..goldens.media import VisionGolden
from ..goldens.media import golden as media_golden
from ..goldens.text import Golden, golden
from ..llama_cpp import QWEN4, lib_identity, llama_server_requests, llama_tokenize, require_name
from ..model_files import require

MODEL = qwen4_gguf()
MMPROJ = qwen4_mmproj()
CHATS = [
    [{"role": "user", "content": "Why is the sky blue? Answer in three sentences."}],
    [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively, with a "
                                 "docstring and one usage example."}],
    [{"role": "system", "content": "You are a careful math tutor."},
     {"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Explain step by "
                                 "step."}],
    [{"role": "user", "content": "Translate into French, German and Japanese: \"The meeting has been moved to Thursday "
                                 "afternoon.\""},
     {"role": "assistant", "content": "French: « La réunion a été déplacée à jeudi après-midi. »"},
     {"role": "user", "content": "Now German and Japanese, please, one line each."}],
    [{"role": "user", "content": "Here is a text.\n\n{essay}\n\nWhat is its main argument, and do you agree?"}],
]
LONG = [{"role": "user", "content": "Summarize the following essay in three sentences.\n\n{essay}"}]
GREEDY = 128
IMAGE_PAD = "<|vision_start|><|image_pad|><|vision_end|>"  # (the template's image; llama.cpp's mtmd adds the markers)


def require_qwen4() -> None:
    """Skip a test without the model's files or a llama.cpp build that runs it."""
    require(MODEL)
    require_name(QWEN4)


@functools.cache
def _gguf() -> GGUFFile:
    return GGUFFile(MODEL)


def _render(messages: list[dict], essay: str) -> str:
    return chat_prompt(_gguf(), [m | {"content": m["content"].format(essay=essay)} for m in messages])


@functools.cache
def chat_tokens(i: int | str) -> tuple[int, ...]:
    """The tokens of chat prompt i (``CHATS``) or "long" (``LONG``: past 2051 positions), thinking off."""
    text = _render(LONG, essays()[:11000]) if i == "long" else _render(CHATS[i], essays()[20000:26000])
    return tuple(llama_tokenize(MODEL, text))


@functools.cache
def greedy(i: int | str) -> tuple[int, ...]:
    """llama.cpp's greedy reply to chat prompt i (``chat_tokens``): up to ``GREEDY`` tokens, its end of turn
    included."""
    tokens = list(chat_tokens(i))
    body = {"prompt": tokens, "n_predict": GREEDY, "temperature": 0, "cache_prompt": False, "return_tokens": True}
    out = cached_ref(MODEL, "greedy", (model_key(MODEL), tokens, GREEDY),
                     lambda: {"tokens": llama_server_requests(MODEL, "/completion", [body])[0]["tokens"]},
                     version=lib_identity())
    return tuple(int(t) for t in out["tokens"])


def greedy_forced(i: int | str) -> Golden:
    """llama.cpp's serial run (a token a graph: what a decode does) teacher-forced through chat prompt i and its greedy
    reply (``greedy``): the logits before each of the reply's tokens (row j: the one that chose token j)."""
    prompt, reply = list(chat_tokens(i)), list(greedy(i))
    return golden(MODEL, prompt + reply[:-1], ubatch=1, logits="f16", logits_from=len(prompt) - 1)


def greedy_vulkan(i: int | str) -> Golden:
    """``greedy_forced``'s run on llama.cpp's Vulkan build (``build-vulkan`` of ``ARTLITE_LLAMA_CPP_DIR``, every layer on
    the iGPU: fp16 / fp32 activations, none rounded to Q8_K as the CPU's are): another implementation's logits."""
    prompt, reply = list(chat_tokens(i)), list(greedy(i))
    return golden(MODEL, prompt + reply[:-1], ubatch=1, logits="f16", logits_from=len(prompt) - 1,
                  build="build-vulkan")


def greedy_split(i: int | str) -> Golden:
    """``greedy_forced``'s logits from llama-server's path: the prompt in one graph, then a token a graph (its argmax
    is the reply; against the serial run, the floor of a decode's KL)."""
    prompt, reply = list(chat_tokens(i)), list(greedy(i))
    return golden(MODEL, prompt + reply[:-1], split=len(prompt), logits="f16", logits_from=len(prompt) - 1)


@functools.cache
def essay_tokens(n: int, start: int = 0) -> tuple[int, ...]:
    """n tokens of the essays from character ``start``."""
    tokens = llama_tokenize(MODEL, essays()[start:start + 5 * n])[:n]
    assert len(tokens) == n
    return tuple(tokens)


def decode_1k(k: int = 32) -> tuple[tuple[int, ...], Golden, Golden]:
    """1024 tokens of the essays and k more: (tokens, the serial run's logits of the last k + 1, the batched run's)."""
    tokens, p = essay_tokens(1024 + k), 1024
    return (tokens, golden(MODEL, tokens, ubatch=1, logits="f32", logits_from=p - 1),
            golden(MODEL, tokens, split=p, logits="f32", logits_from=p - 1))


def decode_1k_vulkan(k: int = 32) -> Golden:
    """``decode_1k``'s serial run on llama.cpp's Vulkan build (``greedy_vulkan``)."""
    return golden(MODEL, decode_1k(k)[0], ubatch=1, logits="f32", logits_from=1023, build="build-vulkan")


def essay_8k(k: int = 32) -> tuple[tuple[int, ...], Golden, Golden]:
    """8192 tokens of the essays and k more: (tokens, the batched run's logits of the last k + 1 (the prompt in ubatches
    of 512), the serial run's)."""
    tokens, p = essay_tokens(8192 + k), 8192
    return (tokens, golden(MODEL, tokens, ubatch=512, split=p, logits="f16", logits_from=p - 1),
            golden(MODEL, tokens, ubatch=1, logits="f16", logits_from=p - 1))


def essay_8k_vulkan(k: int = 32) -> Golden:
    """``essay_8k``'s serial run on llama.cpp's Vulkan build (``greedy_vulkan``)."""
    return golden(MODEL, essay_8k(k)[0], ubatch=1, logits="f16", logits_from=8191, build="build-vulkan")


def selection_tokens(what: str) -> tuple[int, ...]:
    """A long prompt of ``selection``: "essay8k", "essay32k", "chat8k" (a document in the chat template)."""
    if what == "chat8k":  # (~8.2K tokens)
        doc = essays()[300000:335000]
        text = chat_prompt(_gguf(), [{"role": "system", "content": "Answer from the document only."},
                                     {"role": "user", "content": f"{doc}\n\nWhich of these essays argues for startups "
                                                                 "in hard times, and why?"}])
        return tuple(llama_tokenize(MODEL, text))
    return essay_tokens({"essay8k": 8192, "essay32k": 32768}[what])


def selection(what: str) -> Golden:
    """The indexer's queries ("indexer_q"), raw keys ("indexer_k_raw") and chosen blocks ("indexer_top_k") at every
    attention layer of a long prompt (``selection_tokens``), in ubatches of 2048."""
    layers = tuple(i for i, a in enumerate(QwenConfig.from_gguf(_gguf()).attention) if a)
    return golden(MODEL, selection_tokens(what), ubatch=2048, layers=layers, names="indexer_(q|k_raw|top_k)",
                  logits="none")


IMAGE_QUESTION = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image in two "
                                                                                           "sentences."}]}]


def image() -> tuple[str, tuple[int, ...], VisionGolden]:
    """The astronaut image and a question: (the prompt's text, llama.cpp's greedy answer's tokens, the golden of its
    media path with that answer teacher-forced)."""
    import base64

    text = chat_prompt(_gguf(), IMAGE_QUESTION)
    with open(ASTRONAUT, "rb") as f:
        uri = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                         {"type": "text", "text": IMAGE_QUESTION[0]["content"][1]["text"]}]}]
    body = {"messages": msgs, "max_tokens": 96, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    args = ("--mmproj", MMPROJ, "--no-mmproj-offload")
    key = (model_key(MODEL), model_key(MMPROJ), hashlib.sha256(uri.encode()).hexdigest(), msgs[0]["content"][1],
           body["max_tokens"])
    reply = cached_ref(MODEL, "image_answer", key,
                       lambda: {"text": llama_server_requests(MODEL, "/v1/chat/completions", [body], args)[0]
                                ["choices"][0]["message"]["content"]},
                       version=lib_identity())
    answer = tuple(BpeTokenizer(_gguf()).encode(reply["text"]))
    return text, answer, media_golden(MODEL, MMPROJ, ASTRONAUT, text.replace(IMAGE_PAD, "<__media__>"), answer=answer)


def main() -> None:
    """Build every golden, the cheap ones first."""
    require_qwen4()
    for i in [*range(len(CHATS)), "long"]:
        print(f"chat {i}: {len(chat_tokens(i))} tokens, greedy {len(greedy(i))}", flush=True)
    for i in [*range(len(CHATS)), "long"]:
        greedy_forced(i)
        greedy_split(i)
    print("greedy_forced, greedy_split", flush=True)
    greedy_vulkan("long")
    print("greedy_vulkan", flush=True)
    _, ans, _ = image()
    print(f"image: answer of {len(ans)} tokens", flush=True)
    decode_1k()
    decode_1k_vulkan()
    print("decode_1k", flush=True)
    for what in ("essay8k", "chat8k", "essay32k"):
        g = selection(what)
        print(what, os.path.basename(g.path), flush=True)
    essay_8k()
    essay_8k_vulkan()
    print("essay_8k", flush=True)


if __name__ == "__main__":
    main()
