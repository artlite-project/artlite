"""The agents' APIs, on the chat route's jobs (``agents`` converts their requests to chat completions and the job's
parts to their shapes): Anthropic's Messages (``/v1/messages``, ``/v1/messages/count_tokens``: Claude Code) and
OpenAI's Responses (``/v1/responses``, ``/v1/responses/input_tokens``, the stored responses: Codex)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from . import agents
from .app_base import ANTHROPIC, NO_CACHE
from .context import ApiContext
from .errors import ApiError, bad_request, cancelled, server_error
from .schemas import ChatRequest, chat_request
from .streaming import Format, collect, stream_response
from .tools import whole

# The chat fields that a request of either API may have under their own names: the ones the APIs share and llama-server's
# own (the others have another form there: ``agents``).
SHARED = ({f.alias or k for k, f in ChatRequest.model_fields.items()} | {"repetition_penalty"}) - {
    "model", "messages", "tools", "tool_choice", "logprobs", "top_logprobs"}


def chat_of(body: dict[str, Any], chat: dict[str, Any]) -> ChatRequest:
    """A request of either API as the chat route's: ``chat`` (``agents``' conversion) over the request's fields that are
    chat fields (``SHARED``), and over both its ``extra_params`` (llama-server's: chat fields). ValueError: these are
    not an object."""
    extra = body.get("extra_params") or {}
    if not isinstance(extra, dict):
        raise ValueError("extra_params: not an object")  # noqa: TRY004 (the server answers 400)
    return chat_request({k: v for k, v in body.items() if k in SHARED and v is not None} | chat | extra)


class AnthropicFormat(Format):
    """Anthropic's stream of ``out`` (``agents.Anthropic``)."""

    def __init__(self, out: agents.Anthropic):
        self.out = out

    def ping(self) -> list[str]:
        return [agents.event("ping", {"type": "ping"})]

    def progress(self, data: dict[str, Any]) -> list[str]:
        if self.out.started:
            return []
        return ["".join(self.out.start(n_prompt=data["total"], cached=data["cache"]))]

    def delta(self, data: dict[str, Any]) -> list[str]:
        return ["".join(self.out.parts(data["parts"]))]

    def done(self, data: dict[str, Any]) -> list[str]:
        return ["".join(self.out.end(data))]

    def error(self, kind: str, data: dict[str, Any]) -> list[str]:
        e = server_error(data["message"]) if kind == "error" else cancelled()
        return [agents.event("error", agents.anthropic_error(e.status, e.message))]


class ResponsesFormat(Format):
    """The Responses API's stream of ``out`` (``agents.Responses``; ``timings``: ``timings_per_token``); the finished
    response is stored in ``store`` (with ``inputs``: its own input items)."""

    def __init__(self, out: agents.Responses, *, store: agents.Store | None, inputs: list[dict[str, Any]],
                 timings: bool):
        self.out, self.store, self.inputs, self.timings = out, store, inputs, timings

    def start(self) -> list[str]:
        return ["".join(self.out.start())]

    def ping(self) -> list[str]:
        return [self.out.in_progress()]

    def progress(self, data: dict[str, Any]) -> list[str]:
        return [self.out.in_progress(prompt_progress=data)]

    def delta(self, data: dict[str, Any]) -> list[str]:
        return ["".join(self.out.parts(data["parts"], timings=data["timings"] if self.timings else None))]

    def done(self, data: dict[str, Any]) -> list[str]:
        end, r = self.out.end(data)
        if self.store is not None:
            self.store.put(r, self.inputs)
        return ["".join(end)]

    def error(self, kind: str, data: dict[str, Any]) -> list[str]:
        return ["".join(self.out.failed("server_error", data["message"] if kind == "error" else
                                        "the request was cancelled"))]


def add_routes(api: APIRouter, ctx: ApiContext) -> None:
    """The Anthropic and Responses routes on ``api``."""
    options, store = ctx.options, ctx.store

    def anthropic_request(body: dict[str, Any]) -> ChatRequest:
        """An Anthropic request as a chat request. One without ``thinking`` does not turn the thought on by its effort (a
        chat request's does): the server's ``-rea`` decides, and a structured answer has none, as Claude Code expects it
        for a session's title."""
        try:
            chat = agents.anthropic_chat(body, ctx.ignored(ANTHROPIC))
            kwargs = chat.get("chat_template_kwargs") or {}
            if kwargs.get("enable_thinking") is None and ("reasoning_effort" in chat or "response_format" in chat):
                think = "response_format" not in chat and ctx.prompts.template_options(None)[0]
                chat["chat_template_kwargs"] = {**kwargs, "enable_thinking": think}
            return chat_of(body, chat)
        except ValueError as e:
            raise bad_request(str(e)) from None

    @api.post("/v1/messages")
    async def messages(body: dict[str, Any], request: Request) -> Any:
        """Anthropic's Messages (``agents.Anthropic``)."""
        req = anthropic_request(body)
        req.return_progress = bool(req.stream)  # (the job's start: its message_start, with the cached tokens)
        j, events = await ctx.start(req, api="anthropic", request=request)
        out = agents.Anthropic(options.alias)
        if not req.stream:
            out.blocks, done = await collect(j, events, request)
            return out.message(done)
        return await stream_response(j, events, ctx.ping_of(req), AnthropicFormat(out), request=request)

    @api.post("/v1/messages/count_tokens")
    async def count_tokens(body: dict[str, Any]) -> dict[str, int]:
        return {"input_tokens": len(await ctx.prompts.prompt(anthropic_request(body)))}

    def responses_request(body: dict[str, Any]) -> tuple[ChatRequest, list[dict[str, Any]]]:
        """A Responses request as a chat request, after the response it continues (``previous_response_id``), and its
        own input items."""
        prev = body.get("previous_response_id")
        try:
            history = store.items(prev) if prev else []
        except KeyError:
            raise ApiError(400, "invalid_request_error", f"Previous response with id '{prev}' not found.",
                           code="previous_response_not_found", param="previous_response_id") from None
        try:
            inputs = store.resolved(agents.input_items(body.get("input")))
            return chat_of(body, agents.responses_chat(body, history + inputs, ctx.ignored("/v1/responses"))), inputs
        except ValueError as e:
            raise bad_request(str(e)) from None

    @api.post("/v1/responses")
    @api.post("/responses")
    async def responses(body: dict[str, Any], request: Request) -> Any:
        """OpenAI's Responses (``agents.Responses``); a response is stored unless ``store`` is false."""
        body = whole(body)  # (the response repeats its fields)
        req, inputs = responses_request(body)
        out = agents.Responses(options.alias, body, parallel=ctx.parallel_calls)
        keep = body.get("store") is not False
        try:
            j, events = await ctx.start(req, api="responses", request=request)
        except ApiError as e:  # (an overflow while streaming: response.failed, as clients expect it)
            if not req.stream or e.extra.get("code") != "context_length_exceeded":
                raise
            lines = out.start() + out.failed("context_length_exceeded", e.message)

            async def failed() -> AsyncIterator[str]:
                yield "".join(lines)

            return StreamingResponse(failed(), media_type="text/event-stream", headers=NO_CACHE)
        if not req.stream:
            out.blocks, done = await collect(j, events, request)
            r = out.response(done)
            if keep:
                store.put(r, inputs)
            return r
        fmt = ResponsesFormat(out, store=store if keep else None, inputs=inputs, timings=bool(req.timings_per_token))
        return await stream_response(j, events, ctx.ping_of(req), fmt, request=request)

    @api.post("/v1/responses/input_tokens")
    @api.post("/responses/input_tokens")
    async def input_tokens(body: dict[str, Any]) -> dict[str, Any]:
        return {"object": "response.input_tokens",
                "input_tokens": len(await ctx.prompts.prompt(responses_request(body)[0]))}

    @api.get("/v1/responses/{rid}")
    @api.get("/responses/{rid}")
    async def stored_response(rid: str) -> dict[str, Any]:
        r = store.get(rid)
        if r is None:
            raise ApiError(404, "not_found_error", f"No response with id '{rid}' found.")
        return r

    @api.delete("/v1/responses/{rid}")
    @api.delete("/responses/{rid}")
    async def delete_response(rid: str) -> dict[str, Any]:
        if not store.delete(rid):
            raise ApiError(404, "not_found_error", f"No response with id '{rid}' found.")
        return {"id": rid, "object": "response.deleted", "deleted": True}
