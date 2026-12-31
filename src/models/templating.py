"""Chat templates: a model file's Jinja2 templates rendered in a sandbox as transformers and llama.cpp render them
(``chat_template``, ``render_template``; ``render_chat``: a conversation with the file's own), and the options that give
another (``template_option``)."""

import argparse
import functools
import json
from datetime import datetime

import jinja2.ext
import jinja2.nodes
import jinja2.parser
import jinja2.sandbox

from artlite.gguf_model import GGUFFile

TEMPLATE_KEY = "tokenizer.chat_template"  # (the model file's chat template; its variants: ``.asr``, ``.tts``, ...)


def _raise(message: str) -> None:
    raise jinja2.TemplateError(message)


def _tojson(value: object, ensure_ascii: bool = False, indent: int | None = None,
            separators: tuple[str, str] | None = None, sort_keys: bool = False) -> str:
    """The templates' ``tojson`` as transformers and llama.cpp render it: the keys in their order, no HTML escapes
    (Jinja2's own sorts the keys and escapes ``<>&'``)."""
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class _Generation(jinja2.ext.Extension):
    """``{% generation %} .. {% endgeneration %}``: transformers' marker of the assistant's tokens (its training masks;
    LFM3's template), rendered as its body."""

    tags: set[str] = {"generation"}  # noqa: RUF012 (no ClassVar in Jinja2's ``Extension`` either)

    def parse(self, parser: jinja2.parser.Parser) -> list[jinja2.nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


@functools.lru_cache(maxsize=16)
def _compiled(template: str) -> jinja2.Template:
    """A chat template compiled (~10 ms: once per template, not per request)."""
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                       extensions=[jinja2.ext.loopcontrols, _Generation])
    env.filters["tojson"] = _tojson
    env.globals.update(raise_exception=_raise, strftime_now=lambda fmt: datetime.now().astimezone().strftime(fmt))
    return env.from_string(template)


def render_template(template: str, **variables: object) -> str:
    """A template of a model file's (``tokenizer.chat_template.<name>``) rendered as the chat templates are (Jinja2 in
    the sandbox, compiled once)."""
    return _compiled(template).render(**variables)


CONTINUE = ("content", "reasoning_content")  # (what of the last message a continued one ends in)
_END = "\ue000\ue001"  # (where a continued message's text ends: private-use characters, which no template changes)


def chat_template(template: str, messages: list[dict[str, object]], *, tools: list[dict[str, object]] | None = None,
                  continue_final_message: str | None = None, **variables: object) -> str:
    """The prompt text of a conversation rendered with a model's chat template (a GGUF file's
    ``tokenizer.chat_template``, Jinja2 in a sandbox, as transformers renders it) up to the assistant's turn;
    ``tools``: the functions the model may call (OpenAI's ``{"type": "function", "function": {...}}``; a tool call's
    ``arguments`` in the messages are objects); ``variables``: the template's own (``enable_thinking``, ``bos_token``,
    ``date_string``, ...). ``continue_final_message`` (one of ``CONTINUE``): the last message, an assistant's, goes on
    instead (transformers' and llama.cpp's continuation): the conversation is rendered whole and cut where that
    message's content (or, ``reasoning_content``, its thought: its content is dropped) ends, in the template's own form
    of the turn; ValueError: the template does not render that text."""
    t = _compiled(template)
    if continue_final_message is None:
        return t.render(messages=messages, add_generation_prompt=True, tools=tools or None, **variables)
    last = dict(messages[-1])
    if continue_final_message == "content":
        content = last.get("content")
        last["content"] = [*content, {"type": "text", "text": _END}] if isinstance(content, list) else \
            str(content or "") + _END
    else:
        last["reasoning_content"], last["content"] = str(last.get("reasoning_content") or "") + _END, ""
    text = t.render(messages=[*messages[:-1], last], add_generation_prompt=False, tools=tools or None, **variables)
    if (i := text.rfind(_END)) < 0:
        raise ValueError(f"the chat template does not render the last message's {continue_final_message}: it "
                         f"cannot be continued")
    return text[:i]


# (no variables: the conversation's, how it ends, and the names the renderers take for themselves)
TEMPLATE_RESERVED = frozenset({"messages", "tools", "add_generation_prompt", "continue_final_message", "template",
                               "gguf", "self"})
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")  # (reasoning_effort levels clients send, lowest first)
# (the variables that name a switch a model takes as an argument; the last is llama-server's name)
SWITCHES = ("enable_thinking", "preserve_thinking", "preserve_reasoning")


def switch(variables: dict[str, object], name: str, default: bool) -> bool:
    """The switch ``name`` of ``SWITCHES`` as the variables give it, ``default`` without it (or null). ValueError: a
    string, as llama-server refuses it (``"false"`` would turn the switch on)."""
    value = variables.get(name)
    if isinstance(value, str):
        raise ValueError(  # noqa: TRY004 (the server answers 400)
            f'chat_template_kwargs: {name} takes true or false, not the string "{value}"')
    return default if value is None else bool(value)


def template_kwargs(text: str) -> dict[str, object]:
    """``--chat-template-kwargs``'s JSON object (an argparse type)."""
    try:
        kwargs = json.loads(text)
        if not isinstance(kwargs, dict):
            raise ValueError("not a JSON object")  # noqa: TRY004 (caught below)
        switches(kwargs, think=True, preserve=True)  # (refuses a string)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r}: {e}") from None
    return kwargs


def switches(variables: dict[str, object] | None, *, think: bool, preserve: bool
             ) -> tuple[bool, bool, dict[str, object]]:
    """``think`` and ``preserve`` of a conversation and its other template variables: a variable that names a switch
    (``SWITCHES``) wins over the argument and is not passed on beside it."""
    given = variables or {}
    think = switch(given, "enable_thinking", think)
    preserve = switch(given, "preserve_thinking", switch(given, "preserve_reasoning", preserve))
    return think, preserve, {k: v for k, v in given.items() if k not in SWITCHES}


def drop_reasoning(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """The messages without their ``reasoning_content``: what a template renders that writes a thought wherever a message
    has one, when the earlier answers do not keep theirs."""
    return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]


def template_variables(kwargs: dict[str, object], effort: str | None) -> dict[str, object]:
    """A command line's template variables: ``--chat-template-kwargs`` without what the conversation gives
    (``TEMPLATE_RESERVED``), and ``--reasoning-effort``'s level (None, "" or "default": none)."""
    variables = {k: v for k, v in kwargs.items() if k not in TEMPLATE_RESERVED}
    if effort and effort != "default":
        variables["reasoning_effort"] = effort
    return variables


def effort_levels(template: str) -> list[str]:
    """The ``reasoning_effort`` levels a chat template renders distinctly (``none`` too, before ``EFFORTS``), lowest
    first, as llama.cpp finds them (its ``chat_template_caps.reasoning_effort_levels``: the web UI's reasoning menu): a
    user message rendered with the thought on at each level; a level that fails or renders as an unknown one does is
    not honored, and levels that render alike are one, named by the highest."""
    def render(level: str) -> str | None:
        try:
            return chat_template(template, [{"role": "user", "content": "User message"}], enable_thinking=True,
                                 reasoning_effort=level)
        except Exception:  # noqa: BLE001 (any failure of the template's: not this level)
            return None

    unknown = render("REASONING_EFFORT_UNKNOWN")
    renders: list[str] = []
    levels: list[str] = []
    for level in ("none", *EFFORTS):
        if (r := render(level)) is None or r == unknown:
            continue
        if r in renders:
            levels[renders.index(r)] = level
        else:
            renders.append(r)
            levels.append(level)
    return levels


def thought_end(template: str, close: str) -> str:
    """What a chat template writes between an answer's thought and its text, the close marker among it (Qwen3.5's
    ``"\\n</think>\\n\\n"``; ``close`` alone where it writes the thought no other way): the text that ends a thought
    a budget cuts, so that the next request, which renders the thought again, continues the tokens the device ran."""
    thought, answer = "\ue002", "\ue003"  # (private-use characters, which no template changes)
    try:
        text = chat_template(template, [{"role": "user", "content": "Q"},
                                        {"role": "assistant", "content": answer, "reasoning_content": thought}],
                             enable_thinking=True, preserve_thinking=True)
    except Exception:  # noqa: BLE001 (any failure of the template's: the marker alone)
        return close
    i, j = text.find(thought), text.find(answer)
    end = text[i + len(thought):j] if 0 <= i < j else ""
    return end if close in end else close


@functools.lru_cache(maxsize=16)
def closes_thought(template: str) -> bool:
    """Whether a chat template writes an empty thought even when asked to think (``enable_thinking``; openbmb's
    MiniCPM-V 4.7): its model has no thinking mode. False where the template refuses the message."""
    try:
        text = chat_template(template, [{"role": "user", "content": "User message"}], enable_thinking=True)
    except Exception:  # noqa: BLE001 (any failure of the template's: a request reports it)
        return False
    return text.rstrip().endswith("</think>")


def check_chat_template(template: str, **variables: object) -> None:
    """ValueError unless a chat template renders a user message with ``variables`` (llama.cpp's check of a template
    it is given: a broken one fails at load, not at the first request)."""
    try:
        chat_template(template, [{"role": "user", "content": "test"}], **variables)
    except Exception as e:  # noqa: BLE001 (any failure of the template's)
        given = f" with {json.dumps(variables, ensure_ascii=False)}" if variables else ""
        raise ValueError(f"the chat template does not render a user message{given}: {type(e).__name__}: {e}") from None


def template_option(text: str | None, file: str | None) -> str | None:
    """The chat template of the options ``--chat-template`` (its text) or ``--chat-template-file`` (a file's text),
    as llama.cpp's, in place of the model file's; None: neither (empty: not given). OSError: the file does not open;
    ValueError: both given, or the template does not render (``check_chat_template``)."""
    if text and file:
        raise ValueError("--chat-template and --chat-template-file: give one of them")
    if file:
        with open(file, encoding="utf-8") as f:
            text = f.read()
        if not text.strip():
            raise ValueError(f"--chat-template-file {file}: the file is empty")
    if not text:
        return None
    try:
        check_chat_template(text)
    except ValueError as e:
        raise ValueError(f"--chat-template{'-file ' + file if file else ''}: {e}") from None
    return text


def file_template(gguf: GGUFFile, template: str | None = None) -> str:
    """The chat template a model renders with: ``template`` (another in the file's place), else the file's."""
    return template or str(gguf.meta[TEMPLATE_KEY])


def render_chat(gguf: GGUFFile, messages: list[dict[str, object]], *, tools: list[dict[str, object]] | None = None,
                template: str | None = None, **variables: object) -> str:
    """The prompt text of a conversation rendered with the file's chat template (``template``: another in its place) up
    to the assistant's turn (``chat_template``: ``tools``, ``variables``); the models' ``chat_prompt`` add their own
    variables and fix-ups."""
    return chat_template(file_template(gguf, template), messages, tools=tools, **variables)
