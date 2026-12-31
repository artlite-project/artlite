"""gpt-oss's host side: the tokenizer, the chat template and its turns in OpenAI's harmony format.

The file's template: a system message of its own (the identity, today's date, ``Reasoning: low | medium | high``), the
conversation's first system or developer message as the developer message (``# Instructions``, the tools as a TypeScript
namespace), messages ``<|start|>`` role .. ``<|message|>`` .. ``<|end|>``, a tool call ``to=functions.NAME`` on the
commentary channel; the model's turn begins after ``<|start|>assistant`` (``models.model.Harmony``). The conversation is
put in the form the template takes first (``harmony_messages``):

- a thought is its ``thinking``, not ``reasoning_content``, and only a message with a tool call (and a continued one)
  has it: another's content would be written as a thought; beside it that message's content is empty (the template
  raises);
- the template writes a message's first tool call alone: a message of several is one message per call, each followed by
  its result;
- it names a result after the last call written: an earlier call's result that comes after a user or system message goes
  back to its call;
- it drops every system message but a first one: the leading ones are joined, later ones are user messages;
- content is a string (text parts joined);
- it cannot continue a thought: that prompt is composed here.

The model always writes a thought first; ``reasoning_effort`` (low, medium, the template's default, high) sets how much.
A generation ends at ``<|return|>`` (the answer), ``<|call|>`` (a tool call) or ``<|endoftext|>``."""

import json
from typing import Any

from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig

from ..model import Harmony, Model
from ..sampling import Sampling
from ..templating import switches
from ..tokenizer import BpeTokenizer, chat_prompt

HARMONY = Harmony()
LEVELS = ("low", "medium", "high")  # (the reasoning_effort levels the model was trained with)


def _content(message: dict[str, Any]) -> object:
    """A message's content as the template takes it: text parts joined by newlines, none as "", another value as it is
    (a tool's result of JSON). ValueError: a part that is not text."""
    content = message.get("content")
    if not isinstance(content, list):
        return "" if content is None else content
    if not all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        kinds = [p.get("type") if isinstance(p, dict) else type(p).__name__ for p in content]
        raise ValueError(f"gpt-oss takes text parts alone, not parts of types {kinds}")
    return "\n".join(str(p.get("text", "")) for p in content)


def _ident(call: object) -> object:
    return call.get("id") if isinstance(call, dict) else None


def _results_of(call: object, results: list[dict[str, Any]], *, shared: bool) -> list[dict[str, Any]]:
    """The results of one call of a message of several, taken from ``results``: those of its id, where the results have
    ids (``shared``: another call has the id too, the first one alone), else the next one."""
    ident = _ident(call)
    if ident is not None and any(r.get("tool_call_id") is not None for r in results):
        mine = [r for r in results if r.get("tool_call_id") == ident][:1 if shared else None]
    else:
        mine = results[:1]
    results[:] = [r for r in results if not any(r is m for m in mine)]
    return mine


def harmony_messages(messages: list[dict[str, Any]], *, continued: bool = False) -> list[dict[str, object]]:
    """The messages as gpt-oss's template takes them (module docstring); ``continued``: the last one goes on, so it
    keeps its thought. ValueError: content that is not text, ``tool_calls`` that are not a list."""
    messages = list(messages)  # (an earlier call's late result moves)
    lead = next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "developer")), len(messages))
    out: list[dict[str, object]] = []
    if lead:
        out.append({"role": "developer", "content": "\n\n".join(str(_content(m)) for m in messages[:lead])})
    i = lead
    while i < len(messages):
        m = messages[i]
        role = "user" if m.get("role") in ("system", "developer") else m.get("role")
        base: dict[str, object] = {k: v for k, v in m.items() if k not in ("thinking", "tool_calls")}
        base |= {"role": role, "content": _content(m)}
        i += 1
        if role != "assistant":
            out.append(base)
            continue
        thought = m.get("reasoning_content") or m.get("thinking")
        calls = m.get("tool_calls") or []
        if not isinstance(calls, list):
            raise ValueError(f"tool_calls is not a list: {calls!r}")  # noqa: TRY004 (the server answers 400)
        if not calls:
            out.append(base | ({"thinking": thought} if thought and continued and i == len(messages) else {}))
            continue
        results = []
        while i < len(messages) and messages[i].get("role") == "tool":
            results.append({**messages[i], "content": _content(messages[i])})
            i += 1
        ids, j = [_ident(c) for c in calls], i
        while j < len(messages) and not (messages[j].get("role") == "assistant" and messages[j].get("tool_calls")):
            late = messages[j]
            ident = late.get("tool_call_id") if late.get("role") == "tool" else None
            if ident is not None and ident != ids[-1] and ident in ids:  # (not the last call's: its name is wrong here)
                results.append({**messages.pop(j), "content": _content(late)})
            else:
                j += 1
        for k, call in enumerate(calls):
            turn = base | {"tool_calls": [call], "content": "" if k or thought else base["content"]}
            if thought and not k:
                turn["thinking"] = thought
            out.append(turn)
            out += _results_of(call, results, shared=ids.count(ids[k]) > 1) if len(calls) > 1 else results
        if len(calls) > 1:
            out += results  # (results of no call here: the template writes them as the last call's)
    return out


def _written(tool: dict[str, Any]) -> dict[str, Any]:
    """A tool as the template can write it: a parameter's default beside an ``enum`` or ``oneOf`` is added to a string
    there, so another value goes as its JSON text."""
    function = tool.get("function")
    parameters = function.get("parameters") if isinstance(function, dict) else None
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    if not isinstance(properties, dict):
        return tool
    out = {k: {**p, "default": json.dumps(p["default"], ensure_ascii=False)}
           if isinstance(p, dict) and ("enum" in p or "oneOf" in p) and not isinstance(p.get("default", ""), str) else p
           for k, p in properties.items()}
    return {**tool, "function": {**function, "parameters": {**parameters, "properties": out}}}


class GptOssChat(Model):
    """A gpt-oss file: the architecture, tokenizer and chat template from its metadata (module docstring)."""

    name = "gpt-oss"
    thinks = True
    blocks = HARMONY
    reasoning = (HARMONY.analysis, HARMONY.end)
    thought_first = True
    markers = HARMONY.tokens
    effort_levels = LEVELS  # (the template takes any text)
    # (what clients send besides: no request is without a thought)
    efforts = {"none": "low", "minimal": "low", "xhigh": "high", "max": "high"}  # noqa: RUF012
    turn = "<|start|>"
    user_turn = "<|start|>user"

    def __init__(self, path: str):
        self.gguf = GGUFFile(path)
        self.cfg = GptOssConfig.from_gguf(self.gguf)
        self.tokenizer = BpeTokenizer(self.gguf, preserved=self.markers)
        self.eos_token_ids = self.cfg.eos_token_ids

    def encode(self, text: str) -> list[int]:
        """Token ids of a raw text (the file's template writes no BOS, and llama.cpp adds none)."""
        return self.tokenizer.encode(text)

    def chat_text(self, messages: list[dict[str, object]], *, think: bool = False,
                  tools: list[dict[str, object]] | None = None, preserve: bool = False,
                  variables: dict[str, object] | None = None) -> str:
        """The chat template's text of a conversation up to the assistant's turn. ``think`` and ``preserve`` change
        nothing: the model always writes a thought (the variable ``reasoning_effort``: how much; a level it does not
        know is left to the template's default), and the template keeps the thoughts of the tool calls since the last
        answer and drops the others. ValueError: content that is not text, a conversation or tools it cannot write."""
        think, preserve, variables = switches(variables, think=think, preserve=preserve)
        if (effort := variables.pop("reasoning_effort", None)) is not None:
            level = self.efforts.get(str(effort), str(effort))
            if level in LEVELS:
                variables["reasoning_effort"] = level
        continued = variables.get("continue_final_message")
        turns = harmony_messages(messages, continued=continued is not None)
        thought = None
        if continued == "reasoning_content":  # (the template's text up to the turn, then the thought so far)
            del variables["continue_final_message"]
            if len(turns) < 2:
                raise ValueError("continue_final_message: gpt-oss continues a thought after a message alone")
            thought = str(turns.pop().get("thinking") or "")
        try:
            text = chat_prompt(self.gguf, turns, enable_thinking=think, preserve_thinking=preserve,
                               tools=[_written(t) for t in tools] if tools else None, template=self.chat_template,
                               **variables)
        except TypeError as e:  # (the template's macros on a schema of another shape)
            raise ValueError(f"the chat template does not write this conversation and its tools: {e}") from None
        return text if thought is None else text + self.blocks.analysis + thought

    def sampling(self, *, think: bool = False) -> Sampling:
        """The file's sampling (general.sampling.*), else llama.cpp's for gpt-oss: temperature 1, min-p 0.01, top-k off,
        top-p 1."""
        return Sampling.of_file(self.cfg.sampling, temp=1.0, min_p=0.01)
