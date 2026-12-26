"""What the model's server and the router's app share: the FastAPI app whose errors all answer in the API's shape
(OpenAI's, Anthropic's and AUTOMATIC1111's on their routes), the API keys, the routes of llama-server's features that
Artlite does not have, the web UI's page, server-sent events and what stops a request's work when its client goes away:
while its response waits for it (``attended``) and while the response streams (``CancellingResponse``)."""

import asyncio
import base64
import inspect
import json
import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import APIRouter, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import agents
from .errors import ApiError, bad_request, cancelled, not_supported

log = logging.getLogger("artlite.server")

ANTHROPIC = "/v1/messages"  # (the routes under it answer errors in Anthropic's shape)
SDAPI = "/sdapi/"  # (the routes under it answer errors in AUTOMATIC1111's shape)
NOT_SUPPORTED = ["/infill", "/lora-adapters", "/metrics"]
NO_CACHE = {"Cache-Control": "no-cache"}
CLIENT_POLL_S = 0.5  # seconds between the checks that a waiting request's client is still there


def sse(data: object, *, ensure_ascii: bool = False) -> str:
    """A server-sent event of a JSON value."""
    return f"data: {json.dumps(data, ensure_ascii=ensure_ascii)}\n\n"


async def attended[T](work: Awaitable[T], request: Request, gone: Callable[[], object] | None = None) -> T:
    """``work``'s result. The request's client is looked at meanwhile (every ``CLIENT_POLL_S``): once it has left,
    ``gone()`` ends the work early (default: the work is cancelled, and the request with it)."""
    task = asyncio.ensure_future(work)
    gone = gone or task.cancel
    try:
        while not (await asyncio.wait([task], timeout=CLIENT_POLL_S))[0]:
            if await request.is_disconnected():
                gone()
    except BaseException:  # (the handler cancelled: shutdown)
        gone()
        task.cancel()
        raise
    if task.cancelled():
        raise cancelled()
    return task.result()


class CancellingResponse(StreamingResponse):
    """A streamed response whose work stops when the response ends, early or not (its client went away): ``on_end``
    (a function, or a coroutine function) runs then. A body with no place for an error (audio samples) raises its
    ``ApiError``: the connection closes before the response's last chunk, which the client sees as a failure."""

    def __init__(self, body: AsyncIterator[Any], *, on_end: Callable[[], Awaitable[None] | None],
                 media_type: str | None = None, headers: dict[str, str] | None = None, status_code: int = 200):
        super().__init__(body, status_code=status_code, headers=headers, media_type=media_type)
        self.on_end = on_end

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except ApiError as e:
            log.error("%s: %s", scope["path"], e)
        finally:
            if inspect.isawaitable(done := self.on_end()):
                await done


def validation_message(errors: list[dict[str, Any]], *, skip: int = 1) -> str:
    """A request's validation errors as one line (``skip``: the leading parts of their locations, FastAPI's
    ``body``)."""
    return "; ".join(f"{'.'.join(str(x) for x in err['loc'][skip:])}: {err['msg']}" for err in errors) or \
        "invalid request"


def error_response(request: Request, e: ApiError) -> JSONResponse:
    """An error in the shape of the request's API: Anthropic's and AUTOMATIC1111's on their routes, else OpenAI's."""
    if request.url.path.startswith(ANTHROPIC):
        return JSONResponse(agents.anthropic_error(e.status, e.message), status_code=e.status)
    if request.url.path.startswith(SDAPI):
        return JSONResponse({"error": "HTTPException", "detail": e.message, "body": "", "errors": e.message},
                            status_code=e.status)
    return JSONResponse(e.body(), status_code=e.status)


class JsonBodies:
    """(ASGI) A body that begins as a JSON object is one whatever its content type says (llama-server's rule, near
    enough: ``curl -d`` calls its body a form)."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = next((v for k, v in scope.get("headers", ()) if k == b"content-type"), b"").lower()
        if scope["type"] != "http" or scope["method"] != "POST" or \
                kind.startswith((b"application/json", b"multipart/form-data")):
            await self.app(scope, receive, send)
            return
        messages = [await receive()]
        if messages[0].get("body", b"").lstrip().startswith(b"{"):
            scope = {**scope, "headers": [*((k, v) for k, v in scope["headers"] if k != b"content-type"),
                                          (b"content-type", b"application/json")]}

        async def rest() -> Message:
            return messages.pop() if messages else await receive()

        await self.app(scope, rest, send)


def new_app(*, build_info: str, cors_origins: list[str], lifespan: Callable | None = None) -> FastAPI:
    """A FastAPI app whose errors all answer in the API's shape (``error_response``), with CORS; where any origin may
    call, the body's content type does not matter (``JsonBodies``: a page of another origin sends one that is not JSON
    without asking)."""
    app = FastAPI(title="artlite-server", version=build_info, docs_url="/docs", redoc_url=None, lifespan=lifespan)
    if "*" in cors_origins:
        app.add_middleware(JsonBodies)
    app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(ApiError)
    async def api_error(request: Request, e: ApiError) -> JSONResponse:
        return error_response(request, e)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, e: RequestValidationError) -> JSONResponse:
        return error_response(request, bad_request(validation_message(e.errors())))

    @app.exception_handler(Exception)
    async def failure(request: Request, e: Exception) -> JSONResponse:
        log.exception("%s %s failed", request.method, request.url.path)
        return error_response(request, ApiError(500, "server_error", f"{type(e).__name__}: {e}"))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, e: StarletteHTTPException) -> JSONResponse:
        kind = {401: "authentication_error", 403: "permission_error", 404: "not_found_error"}.get(e.status_code,
                                                                                                 "invalid_request_error")
        return error_response(request, ApiError(e.status_code, kind, str(e.detail)))

    return app


def key_valid(api_keys: frozenset[str], authorization: str | None, x_api_key: str | None, *,
              basic: bool = False) -> bool:
    """Whether a request's ``Authorization: Bearer`` or ``X-Api-Key`` is one of the server's keys (any, without keys);
    ``basic``: or its ``Authorization: Basic``, the credentials or the password of ``user:password`` (how
    AUTOMATIC1111's clients authenticate)."""
    if not api_keys:
        return True
    authorization = authorization or ""
    offered = [(x_api_key or (authorization[7:].strip() if authorization.startswith("Bearer ") else "")).encode()]
    if basic and authorization.startswith("Basic "):
        try:
            credentials = base64.b64decode(authorization[6:].strip(), validate=True)
        except ValueError:
            credentials = b""
        offered += [credentials, credentials.partition(b":")[2]]
    return any(secrets.compare_digest(key, k.encode()) for key in offered for k in api_keys)


def key_check(api_keys: frozenset[str]) -> Callable[..., Awaitable[None]]:
    """The dependency of the routes that need an API key (``key_valid``; Basic too on AUTOMATIC1111's routes), when the
    server has keys."""

    async def authorized(request: Request, authorization: str | None = Header(None),
                         x_api_key: str | None = Header(None)) -> None:
        if not key_valid(api_keys, authorization, x_api_key, basic=request.url.path.startswith(SDAPI)):
            raise ApiError(401, "authentication_error", "Invalid API Key")

    return authorized


def add_unsupported(router: APIRouter) -> None:
    """llama-server's routes that Artlite does not have (501), and ``/tools``: 403, which the web UI reads as its server
    tools being off."""

    @router.get("/tools")
    @router.post("/tools")
    async def tools() -> JSONResponse:
        return JSONResponse({"error": {"message": "this feature is disabled", "type": "feature_disabled"}},
                            status_code=403)

    async def unsupported(request: Request) -> None:
        raise not_supported(f"{request.url.path} is not supported by artlite-server")

    for path in NOT_SUPPORTED:
        router.add_api_route(path, unsupported, methods=["GET", "POST"], include_in_schema=False)


def add_ui(app: FastAPI, ui: Callable[[FastAPI], None] | None, no_ui: str) -> None:
    """The web UI's files at ``/`` (after the app's routes), or a page that says why there is none."""
    if ui is not None:
        ui(app)
        return

    @app.get("/", include_in_schema=False)
    async def page() -> HTMLResponse:
        return HTMLResponse(f"<!doctype html><title>artlite-server</title><p>{no_ui}</p>")
