"""Llama 3's chat template (the GGUF file's ``tokenizer.chat_template``); its tokenizer is ``models.tokenizer``'s."""

from typing import Any

from artlite.gguf_model import GGUFFile

from ..templating import render_chat

BOS = "<|begin_of_text|>"


def chat_prompt(gguf: GGUFFile, messages: list[dict[str, Any]], *, date: str | None = None,
                tools: list[dict[str, object]] | None = None, template: str | None = None, **variables: object) -> str:
    """The prompt text of a conversation, rendered with the file's chat template (``template``: another in its place;
    it begins with the BOS: encode it as it is) up to the assistant's turn; ``date`` ("26 Jul 2024") replaces today's
    date in the system header (reproducible prompts); ``tools``: the functions the model may call; ``variables``: the
    template's others (Llama 3.1's ``tools_in_user_message``, ...). The template takes one tool call per message: a
    message of several is rendered as one message per call."""
    messages = [one for m in messages
                for one in ([{**m, "tool_calls": [c]} for c in m["tool_calls"]] if len(m.get("tool_calls") or []) > 1
                            else [m])]
    return render_chat(gguf, messages, tools=tools, template=template,
                       **{"bos_token": BOS, **({"date_string": date} if date else {}), **variables})
