"""A chat request's prompt: its messages as the chat template takes them (``PromptBuilder.messages_of``: media parts
as bytes for the model's encoders, the system messages a template that takes one first, a spoken reply as the model said
it), the template's variables from the request and the server's options, the tokens through the template, and the
request's tools as the template and the parser need them.

A chat's messages go to the template as llama-server hands them over, and more: ``developer`` is ``system``
(llama.cpp's rule), and a template that takes a system message only first (Qwen's raise otherwise) gets the leading
ones joined and the later ones as user messages - Claude Code sends system messages between the turns, Codex its
``instructions`` and a developer message."""

from __future__ import annotations

import asyncio
import base64
import functools
import logging
import re
from typing import TYPE_CHECKING, Any

import jinja2
from fastapi import Request
from starlette.concurrency import run_in_threadpool

from ..model import MEDIA_MARKER
from ..sequence import data_bytes, token_ids
from ..structured import ends_inside, prompt_thinks
from ..templating import CONTINUE, SWITCHES, TEMPLATE_RESERVED, chat_template, switches
from ..tokenizer import marked, texts_of
from .app_base import attended
from .errors import bad_request
from .fetch import with_images
from .listing import Modalities
from .schemas import ROLES, ChatRequest, Message, TemplateRequest
from .tools import Calls, call_arguments, customs, functions, tool_name

if TYPE_CHECKING:
    from ..sequence import Sequence
    from .context import ApiContext

log = logging.getLogger("artlite.server")

MEDIA_TYPES = ("image", "audio", "video")  # (the kinds of a message's media parts, as the template gets them)


def image_bytes(url: object) -> bytes:
    """An ``image_url`` part's image: a data URI's bytes (base64 or percent-encoded), or base64 alone (llama-server's; an
    http URL's image is a data URI by now: ``fetch``)."""
    u = url.get("url") if isinstance(url, dict) else url
    if not isinstance(u, str) or not u or (":" in u and not u.startswith("data:")):
        raise bad_request("an image_url must be a data URI (data:image/...;base64,...), an http(s) URL or base64")
    try:
        return data_bytes(u) if u.startswith("data:") else base64.b64decode(u, validate=True)
    except ValueError:
        raise bad_request("an image_url's base64 data does not decode") from None


def video_bytes(part: dict[str, Any]) -> bytes:
    """An ``input_video`` / ``video_url`` part's video (llama-server's: ``data`` or ``url``, a data URL or base64)."""
    v = part.get(part.get("type")) or {}
    u = v.get("data") or v.get("url") if isinstance(v, dict) else v
    if not isinstance(u, str) or not u:
        raise bad_request(f"a {part.get('type')} part without data (a data URL or base64)")
    try:
        return data_bytes(u) if u.startswith("data:") else base64.b64decode(u, validate=True)
    except ValueError:
        raise bad_request(f"a {part.get('type')} part's data does not decode") from None


def audio_clip(part: dict[str, Any]) -> bytes:
    """An ``input_audio`` part's clip (base64 data) or an ``audio_url`` part's (a data URI)."""
    from ..audio import part_audio  # (numpy only)
    try:
        # (``input_audio`` and ``audio_url`` parts' clips are bytes)
        return part_audio(part)  # ty: ignore[invalid-explicit-return]
    except ValueError as e:
        raise bad_request(str(e)) from None


def takes_parts(template: str) -> bool:
    """Whether a chat template renders a message's content given as a list of text parts (Qwen's and Gemma's join
    them their own way; others take text, which the server joins with newlines: llama.cpp's rule)."""
    parts = [{"type": "text", "text": "\x01a"}, {"type": "text", "text": "\x01b"}]
    try:
        text = chat_template(template, [{"role": "user", "content": parts}])
    except Exception:  # noqa: BLE001 (any failure: it does not)
        return False
    return "\x01a" in text and "\x01b" in text and "'type'" not in text


def system_first(template: str) -> bool:
    """Whether a chat template takes a system message only as the first message (Qwen's raise for a later one)."""
    try:
        chat_template(template, [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}])
    except jinja2.TemplateError:
        return True
    except Exception:  # noqa: BLE001 (another failure: not this one)
        return False
    return False


def text_of(content: object) -> str:
    """A message's text: its content, or its text parts joined by blank lines."""
    if isinstance(content, list):
        return "\n\n".join(str(p.get("text", "")) for p in content if p.get("type") == "text")
    return str(content or "")


class PromptBuilder:
    """The prompts of ``ctx``'s model: its chat template's properties and the server's options."""

    def __init__(self, ctx: ApiContext):
        self.ctx = ctx

    def messages_of(self, messages: list[Message], *, media: bool = False) -> list[dict[str, object]]:
        """The messages for the chat template: content as text parts if the template takes them (else joined by
        newlines), with images (``image_url`` parts of data URIs, a model with a vision encoder) as parts
        ``{"type": "image", "image": bytes}``, audio clips (``input_audio`` parts, ``audio_url`` ones of data URIs,
        a model with a speech encoder) as parts ``{"type": "audio", "audio": bytes}`` and videos (``input_video`` /
        ``video_url`` parts, a model that takes them: ``Capabilities.video``) as ``{"type": "video", "video":
        bytes}`` among the text parts; ``media``: images, clips and videos as the text ``MEDIA_MARKER`` (the
        template's text alone)."""
        ctx = self.ctx
        out = []
        mods = Modalities.of(ctx.engine)
        vision, audio, video = mods.vision, mods.audio, mods.video
        for m in messages:
            if m.role not in ROLES:
                raise bad_request(f"message role {m.role!r} (one of {', '.join(ROLES)})")
            role = "system" if m.role == "developer" else m.role
            content = m.content
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for part in content:
                    kind = part.get("type")
                    if kind == "text":
                        parts.append({"type": "text", "text": str(part.get("text", ""))})
                    elif kind == "image_url" and vision:
                        parts.append({"type": "text", "text": MEDIA_MARKER} if media else
                                     {"type": "image", "image": image_bytes(part.get("image_url"))})
                    elif kind in ("input_audio", "audio_url") and audio:
                        parts.append({"type": "text", "text": MEDIA_MARKER} if media else
                                     {"type": "audio", "audio": audio_clip(part)})
                    elif kind in ("input_video", "video_url") and video:
                        parts.append({"type": "text", "text": MEDIA_MARKER} if media else
                                     {"type": "video", "video": video_bytes(part)})
                    else:
                        takes = [n for n, ok in (("images (image_url)", vision), ("audio (input_audio)", audio),
                                                 ("videos (input_video)", video)) if ok]
                        raise bad_request(f"content of type {kind!r} is not supported: this server's model takes "
                                          f"text{' and ' + ' and '.join(takes) if takes else ' only'}")
                content = parts if ctx.typed or any(p["type"] in MEDIA_TYPES for p in parts) else \
                    "\n".join(p["text"] for p in parts)
            d: dict[str, object] = {**(m.model_extra or {}), "role": role, "content": content or ""}
            if m.reasoning_content:
                d["reasoning_content"] = m.reasoning_content
            try:  # (an earlier spoken reply as the model said it, its control tokens too)
                out.append(ctx.replies.said_as(self.as_text(call_arguments(d))))
            except ValueError as e:
                raise bad_request(str(e)) from None
        if not out:
            raise bad_request("no messages")
        if ctx.first:  # (the template takes a system message only first)
            lead = next((i for i, d in enumerate(out) if d["role"] != "system"), len(out))
            if lead > 1:
                out[:lead] = [{"role": "system",
                               "content": "\n\n".join(text_of(d["content"]) for d in out[:lead]).strip()}]
            for d in out[1:]:
                if d["role"] == "system":
                    d["role"] = "user"
        return out

    def template_options(self, kwargs: dict[str, Any] | None, effort: str | None = None
                         ) -> tuple[bool, bool, dict[str, Any]]:
        """Whether the model thinks (``enable_thinking``), whether the earlier answers keep their thoughts
        (``preserve_reasoning``, llama-server's, or the templates' own ``preserve_thinking``) and the template's other
        variables (``reasoning_effort``, ...), of a request's ``chat_template_kwargs`` over its ``reasoning_effort``
        (``effort``: ``none``, no thought; another level: a thought and the template's ``reasoning_effort``, as the
        model maps it, ``Model.efforts``) over the server's (``--reasoning-effort`` over ``--chat-template-kwargs``). A
        switch given as a string fails the request."""
        ctx = self.ctx
        options = ctx.options
        server = {**options.chat_template_kwargs,
                  **({"reasoning_effort": options.reasoning_effort} if options.reasoning_effort else {})}
        level = ctx.engine.model.efforts.get(effort, effort)  # (the template's spelling of a level: ``Model.efforts``)
        asked = {} if effort is None else {"enable_thinking": effort != "none"} | \
            ({"reasoning_effort": level} if effort != "none" else {})
        kw = {**server, **asked, **(kwargs or {})}
        if effort == "none" and "reasoning_effort" not in (kwargs or {}):
            kw.pop("reasoning_effort", None)
        for k in kw.keys() & TEMPLATE_RESERVED:
            ctx.warn_once(("chat_template_kwargs", k), "chat_template_kwargs.%s is the request's, not a variable: "
                          "ignored", k)
        think, preserve = ctx.default_think(), options.preserve_reasoning
        try:
            for given in (server, asked, kwargs or {}):  # (each over those before it: a null switch leaves theirs)
                think, preserve, _ = switches(given, think=think, preserve=preserve)
        except ValueError as e:
            raise bad_request(str(e)) from None
        variables = {k: v for k, v in kw.items() if k not in TEMPLATE_RESERVED.union(SWITCHES)}
        return think and ctx.engine.model.thinks, preserve, variables

    def continuation(self, req: ChatRequest | TemplateRequest) -> str | None:
        """What of its last message a request's prompt ends in, where the model continues that message (llama-server's
        ``continue_final_message``: true, ``content`` or ``reasoning_content``; a conversation that ends with an
        assistant's message, ``--prefill-assistant``: true, but where it has tool calls): ``content`` (true: where the
        message has content, or no thought), ``reasoning_content`` (its thought; its content is dropped), or None: a
        new answer."""
        cont, msgs = req.continue_final_message, req.messages
        last = msgs[-1] if msgs else None
        if cont is None or cont is False:
            if not self.ctx.options.prefill_assistant or last is None or last.role != "assistant" or \
                    (last.model_extra or {}).get("tool_calls"):
                return None
            if len(msgs) > 1 and msgs[-2].role == "assistant":
                raise bad_request("Cannot have 2 or more assistant messages at the end of the list.")
            cont = True
        elif req.add_generation_prompt:
            raise bad_request("Cannot set both add_generation_prompt and continue_final_message to true.")
        if cont is not True and cont not in CONTINUE:
            raise bad_request('continue_final_message: true, "content" or "reasoning_content"')
        if last is None or last.role != "assistant":
            raise bad_request("continue_final_message: the last message is not an assistant's")
        if (last.model_extra or {}).get("tool_calls"):
            raise bad_request("Cannot continue an assistant message that contains tool calls.")
        if cont is True:
            cont = "reasoning_content" if last.reasoning_content and not text_of(last.content) else "content"
        if cont == "reasoning_content" and self.ctx.engine.model.reasoning is None:
            raise bad_request("continue_final_message: reasoning_content, of a model that does not think")
        return cont

    async def fetched(self, messages: list[Message]) -> list[Message]:
        """The messages with the images they name by URL (``fetch.with_images``), of a model that takes images."""
        if not Modalities.of(self.ctx.engine).vision:
            return messages
        return await with_images(messages, private=self.ctx.options.media_allow_private_urls)

    @functools.cached_property
    def controls(self) -> re.Pattern[str]:
        """The texts of the control tokens; the tokenizer reads marked ones as text from here on (``marked``)."""
        tokenizer: Any = self.ctx.engine.model.tokenizer
        tokenizer.plain_data = True
        pieces, special = tokenizer.vocabulary()
        return texts_of([pieces[i].decode("utf-8", "replace") for i in special if pieces[i]])

    def as_text[T](self, value: T) -> T:
        """Messages or tools as they are; with ``--no-chat-input-special`` the control tokens that their texts spell stay
        text (a file about chat templates would else begin and end turns)."""
        return value if self.ctx.options.chat_input_special else marked(value, self.controls)

    async def render(self, messages: list[Message], kwargs: dict[str, Any] | None, *, effort: str | None = None,
                     media: bool = False, tools: list[dict[str, Any]] | None = None, cont: str | None = None,
                     request: Request | None = None) -> tuple[list[int] | Sequence, bool]:
        """The prompt's tokens through the chat template (with images: ids and embedding rows, the encoder run on the
        engine's worker between its jobs; ``media``: images as text, ``messages_of``; ``tools``: the functions the
        model may call; ``kwargs``, ``effort``: a request's ``chat_template_kwargs`` and ``reasoning_effort``,
        ``template_options``; ``cont``: the prompt ends in the last message, ``continuation``; ``request``: whose client
        is looked at while the encoder waits, ``attended``), and whether the model thinks, as the prompt says where the
        template decided (``structured.prompt_thinks``: a template's inline tags over ``enable_thinking``; a continued
        thought: it does; a model of blocks thinks at any effort, but where its answer's text goes on). A request's
        ``reasoning_effort`` level that the template refuses (Qwen3.8's takes xhigh, medium and low; clients send high
        or minimal) gives way to the server's, else the template's default, with a log line; one in
        ``chat_template_kwargs`` fails the request."""
        ctx = self.ctx
        engine = ctx.engine
        think, preserve, variables = self.template_options(kwargs, effort)
        if not media:
            messages = await self.fetched(messages)
        msgs = self.messages_of(messages, media=media)
        if cont is not None:
            variables = {**variables, "continue_final_message": cont}
        tools = self.as_text(tools) or None

        async def run(variables: dict[str, Any]) -> list[int] | Sequence:
            def chat() -> list[int] | Sequence:
                return engine.model.chat(msgs, think=think, tools=tools, preserve=preserve, variables=variables)

            if any(p.get("type") in MEDIA_TYPES for m in msgs if isinstance(m["content"], list)
                   for p in m["content"]):  # (an encoder on the NPU: between the worker's jobs)
                work = asyncio.wrap_future(engine.run(chat))
                return await (attended(work, request) if request is not None else work)
            return await run_in_threadpool(chat)

        try:
            try:
                ids = await run(variables)
            except jinja2.TemplateError as e:
                if not effort or variables.get("reasoning_effort") != engine.model.efforts.get(effort, effort) or \
                        "reasoning_effort" in (kwargs or {}):
                    raise
                # (the server's, else the template's)
                default = self.template_options(kwargs)[2].get("reasoning_effort")
                ids = await run({**variables, "reasoning_effort": default} if default else
                                {k: v for k, v in variables.items() if k != "reasoning_effort"})
                # (the template took the level away: it refused it)
                ctx.warn_once(("reasoning_effort", effort), "reasoning_effort %r: the chat template refuses it (%s): "
                              "%s instead", effort, e, f"the server's {default!r}" if default else "the template's "
                              "default")
        except jinja2.TemplateError as e:
            raise bad_request(f"the chat template failed: {e}") from None
        except (OSError, ValueError) as e:  # (an image or video that does not open, or does not fit the prompt)
            raise bad_request(str(e)) from None
        if cont == "reasoning_content":
            return ids, True
        if cont == "content" and engine.model.blocks is not None:  # (the answer's text block goes on)
            return ids, False
        return ids, prompt_thinks(engine.model.tokenizer, token_ids(ids), engine.model.reasoning, think,
                                  blocks=engine.model.blocks)

    def inside(self, ids: list[int] | Sequence) -> bool:
        """Whether a prompt ends inside a thought (its last text is the model's open marker)."""
        model = self.ctx.engine.model
        return model.reasoning is not None and ends_inside(model.tokenizer, token_ids(ids), model.reasoning[0])

    def calls_of(self, req: ChatRequest) -> tuple[list[dict[str, Any]], Calls | None]:
        """A request's functions for the template and how to read its answer's calls (None: as text: no tools, or
        ``tool_choice`` none). ``tool_choice`` required or a named function (or custom tool): the answer begins with a
        call (its opener forced; a named function's call alone); ``allowed_tools``: the calls are of its functions (the prompt keeps
        them all, its cached prefix too), required or not. A template that takes no tools: they are ignored (the web
        UI sends its own)."""
        syntax = self.ctx.syntax
        try:
            fns, custom = functions(req.tools), customs(req.tools)
        except ValueError as e:
            raise bad_request(str(e)) from None
        choice = "auto" if req.tool_choice is None else req.tool_choice
        name, allowed = None, None
        if isinstance(choice, dict) and choice.get("type") == "allowed_tools":  # (a subset: the prompt keeps them all)
            spec = choice.get("allowed_tools") if isinstance(choice.get("allowed_tools"), dict) else {}
            mode, listed = spec.get("mode", "auto"), spec.get("tools")
            if mode not in ("auto", "required") or not isinstance(listed, list):
                raise bad_request('tool_choice allowed_tools: {"mode": "auto" or "required", "tools": [...]}')
            allowed = {tool_name(t) for t in listed if isinstance(t, dict)}
            if unknown := allowed - {f["function"]["name"] for f in fns}:
                raise bad_request(f"tool_choice allowed_tools names {sorted(map(str, unknown))}, not among the tools")
            if not allowed and mode == "required":
                raise bad_request("tool_choice allowed_tools: required, of no tool")
            choice = mode if allowed else "none"  # (none allowed: no call, as none)
        if isinstance(choice, dict):
            name = tool_name(choice) if choice.get("type") in ("function", "custom") else None
            if not isinstance(name, str):
                raise bad_request('tool_choice: "auto", "none", "required", {"type": "function", "function": '
                                  '{"name": ...}}, {"type": "custom", "custom": {"name": ...}} or '
                                  '{"type": "allowed_tools", ...}')
            if name not in {f["function"]["name"] for f in fns}:
                raise bad_request(f"tool_choice names {name!r}, not one of the tools")
        elif choice not in ("auto", "none", "required"):
            raise bad_request(f'tool_choice {choice!r} (one of "auto", "none", "required" or a function)')
        if fns and syntax is None:
            self.ctx.warn_once(("tools", ""), "tools are ignored: this model's chat template takes none")
            fns = []
        if not fns:
            if choice not in ("auto", "none"):
                raise bad_request("tool_choice without tools" if syntax is not None else
                                  f"tool_choice {choice!r}: this model's chat template takes no tools")
            return [], None
        if choice == "none":
            return fns, None
        force = syntax.opener(name) if choice == "required" or name else None
        parallel = req.parallel_tool_calls is not False and name is None  # (a named function: that call alone)
        callable_ = fns if allowed is None else [f for f in fns if f["function"]["name"] in allowed]
        strict = frozenset(t["function"]["name"] for t in req.tools or [] if isinstance(t, dict) and
                           isinstance(t.get("function"), dict) and t["function"].get("strict") is True)
        return fns, Calls(syntax, callable_, parallel=parallel, force=force,
                          choice="auto" if force is None else "required", name=name, strict=strict, custom=custom)

    async def counted(self, req: ChatRequest) -> int:
        """The prompt tokens of a chat request."""
        ids, _ = await self.render(req.messages, req.chat_template_kwargs, effort=req.reasoning_effort,
                                   tools=self.calls_of(req)[0], cont=self.continuation(req))
        return len(ids)
