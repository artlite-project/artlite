"""artlite-server's router mode (no ``-m``), as llama-server's: the models of a directory (``catalog``), each served,
once a request or the web UI asks for it, by a separate server process (``main``'s, through ``child``) that the
router starts, proxies to and stops. The web UI shows them in its model picker (``/props`` says ``role: router``).

Why a process per model: the router never opens the NPU, and a model's process leaving gives its memory, buffers and
hardware contexts back whatever its state; a model that crashes ends its own process only. A model's server stops
when its stdin ends, at its running request's next token or prompt chunk (a load first ends), as on SIGTERM, and is
killed with the processes it started when it still runs ``STOP_GRACE_S`` later (a cancelled load still compiling, a
stuck server); when the router ends, its models' servers see their stdin end too, and a second signal kills them. One
server process is kept started ahead of the next load, its interpreter and imports done (the spare: ~1.5 s of a
load); it starts once no model is loading (its imports would slow the load).

Loading (``Router.ensure``): a request for a model that is not loaded loads it (``--models-autoload``; a request's
``?autoload=false`` does not) and waits; at most ``--models-max`` models run (loading, loaded or stopping), so a load
first stops the least recently used loaded model that has no request running and none waiting for it, or waits until
there is one: a model is not stopped under a request. Loads wait their turn in the order requests asked for them.
``POST /models/load`` loads in the background, ``POST /models/unload`` stops at once (its running request is
cancelled; during a load, the requests waiting for it fail: the UI's cancel). A model's status (``GET /v1/models``,
the feed ``GET /models/sse``): unloaded (``failed`` and its ``exit_code`` when its last load failed or its server
crashed), loading - with the share of its last load's time passed (``progress``) - and loaded.

Requests: the routes of a model (``/v1/chat/completions``, ``/completion``, ``/tokenize``, ..., the readouts'
``/v1/embeddings``, ``/v1/rerank``, ``/v1/systemone``, ..., the audio's ``/v1/audio/transcriptions`` and
``/v1/audio/speech``, ``/props?model=``, ``/slots``) go to the server of the model their ``model`` field (JSON or a
form's) or parameter names (an id, an alias or the file's path; none: the model running), their responses stream
back as they come (``Proxied``; ``/props?model=`` with the router's ``ui``: the web UI leaves out the models whose
props say they have none); a client that goes away closes the model server's response, which cancels its
generation. The realtime websocket (``/v1/realtime?model=``: the web UI's voice input) is relayed to the model's
server message by message (``Router.relay``); a model that cannot be had is an error event. A client that goes away
before its model's server answers (a response that is not streamed) closes the router's request to it, which cancels
it there. The UI's Stop (``DELETE /v1/stream?conv_id=``) goes to the server of the conversation's last request
(``X-Conversation-Id``), or cancels the request still waiting for its model.
Each model's server listens on 127.0.0.1 with a dedicated API key (``ARTLITE_ARG_API_KEY``) that the router sends,
and with --models-max above 1 its default prompt cache takes its part of the RAM (``settings.ROUTER_MODELS``).
Models loaded together take turns on the NPU (``csrc/artlite/turn.h``: a long prompt's pieces are shorter while another process uses
the NPU, and none is queued ahead of its requests: ``prefill.chunks.PEER_PIECE_S``, ``Library.run``).

Image models (a diffusers directory's pipeline: ``catalog``) are models like the others - one process each, under
--models-max - with their own routes (``image_api``), and a model of one kind answers 501 on the other's routes without
being loaded. ``/v1/images/generations`` goes by ``model``. AUTOMATIC1111's ``/sdapi/v1/txt2img`` names no model: it
goes to ``override_settings.sd_model_checkpoint``'s, else the one of the last ``POST /sdapi/v1/options``
(``Router.checkpoint``), else the only image model (else a 400). The router answers the API's other routes itself, so
that a front end's connecting and polling load no model: the image models, the selected one's samplers and options, the
schedulers, and ``/sdapi/v1/progress``, which is asked of an image model's server that has a request running."""

import argparse
import asyncio
import collections
import contextlib
import json
import logging
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import HTTPConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import WebSocketException

from artlite import portable, settings

from .. import pipeline_class
from . import cli_options
from .app_base import (
    CLIENT_POLL_S,
    NO_CACHE,
    CancellingResponse,
    add_ui,
    add_unsupported,
    key_check,
    key_valid,
    new_app,
    sse,
)
from .catalog import Catalog, Entry, read_preset, stamp
from .errors import ApiError, bad_request, not_supported
from .image_api import NO_IMAGES, ignored_fields, images_only, progress_body, sampler_list, scheduler_list, sd_model
from .image_engine import Progress
from .listing import IMAGE_ARCHITECTURE, architecture, model_entries, model_meta
from .process import Server, end_now, listen

log = logging.getLogger("artlite.server")

# the routes of a model: POST by the body's "model" (JSON or a form's), GET and the websocket by the "model" parameter
POSTED = ["/v1/chat/completions", "/chat/completions", "/v1/chat/completions/control",
          "/v1/chat/completions/input_tokens", "/chat/completions/input_tokens", "/v1/completions", "/completion",
          "/completions", "/tokenize", "/detokenize", "/apply-template", "/v1/messages", "/v1/messages/count_tokens",
          "/v1/responses", "/responses", "/v1/responses/input_tokens", "/responses/input_tokens", "/v1/embeddings",
          "/embeddings", "/embedding", "/v1/rerank", "/rerank", "/reranking", "/v1/reranking", "/classify", "/v1/systemone",
          "/v1/audio/transcriptions", "/audio/transcriptions", "/v1/audio/speech", "/audio/speech", "/tts"]
FORMS = ("multipart/form-data", "application/x-www-form-urlencoded")
CONVERSATIONS = 1024  # conversations whose model the router remembers (the UI's Stop)
PROGRESS_S = 0.5  # seconds between a load's progress events
STOP_GRACE_S = 30.0  # seconds a model's server has to stop before it is killed (a request stops at its next token or
# prompt chunk: a 27B model's 4096-token chunk takes ~15 s; a load does not stop before it ends)
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "te", "trailer",
       "transfer-encoding", "upgrade"}
REQUEST_DROP = HOP | {"host", "content-length", "authorization", "x-api-key", "accept-encoding"}
RESPONSE_DROP = HOP | {"content-length", "server", "date"}
LOG_LINE = re.compile(r"([DIWEC]) ([\w.\-]+): (.*)")
LEVELS = {"D": logging.DEBUG, "I": logging.INFO, "W": logging.WARNING, "E": logging.ERROR, "C": logging.CRITICAL}


class RequestCancelled(Exception):
    """A request stopped waiting for its model: its client went away, the UI's Stop, the router's shutdown."""


class LoadError(Exception):
    """A model's load failed."""


class Child:
    """A model server's process (``python -m models.server.child``, in a separate process group: a terminal's
    signals go to the router alone): ``start`` gives it its command line, ``stop`` closes its stdin and kills it
    ``grace`` seconds later if it still runs (``killed``). Threads read its messages (``on_message``, on the event
    loop), its log (into the router's, under ``name``) and its exit (``on_exit``, on the event loop); ``key``: its API
    key."""

    def __init__(self, command: list[str], env: dict[str, str], loop: asyncio.AbstractEventLoop, *,
                 grace: float = STOP_GRACE_S):
        self.key = secrets.token_urlsafe(24)
        self.name = "spare"
        self.loop = loop
        self.grace = grace
        self.killed = False
        self._timer: threading.Timer | None = None
        self.on_message: Callable[[dict[str, Any]], None] | None = None
        self.on_exit: Callable[[int], None] | None = None
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     env={**env, settings.arg_name("API_KEY"): self.key}, encoding="utf-8",
                                     errors="replace", bufsize=1, **portable.group_options())
        threading.Thread(target=self._messages, name="child-messages", daemon=True).start()
        threading.Thread(target=self._log, name="child-log", daemon=True).start()

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def _call(self, fn: Callable[..., None] | None, *args: object) -> None:
        if fn is not None:
            with contextlib.suppress(RuntimeError):  # (the event loop is gone: the router ends)
                self.loop.call_soon_threadsafe(fn, *args)

    def _messages(self) -> None:
        assert self.proc.stdout is not None  # (a pipe)
        for line in self.proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                log.info("[%s] %s", self.name, line.rstrip())
                continue
            self._call(self.on_message, message)
        self._call(lambda code: self.on_exit and self.on_exit(code), self.proc.wait())

    def _log(self) -> None:
        level = logging.INFO
        assert self.proc.stderr is not None  # (a pipe)
        for line in self.proc.stderr:
            line = line.rstrip("\n")
            if m := LOG_LINE.fullmatch(line):
                level = LEVELS[m[1]]
                logging.getLogger(m[2]).log(level, "[%s] %s", self.name, m[3])
            elif line:  # (a traceback's lines, a library's output)
                log.log(level, "[%s] %s", self.name, line)

    def start(self, argv: list[str]) -> None:
        try:
            self.proc.stdin.write(json.dumps(argv) + "\n")
            self.proc.stdin.flush()
        except OSError:  # (it ended: its exit says so)
            pass

    def stop(self) -> None:
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        if self._timer is None and self.alive:
            self._timer = threading.Timer(self.grace, self._overdue)
            self._timer.daemon = True
            self._timer.start()

    def _overdue(self) -> None:
        if self.alive:
            log.warning("[%s] its server did not stop within %g s: killing it (pid %d)", self.name, self.grace,
                        self.proc.pid)
            self.kill()

    def kill(self) -> None:
        """Kill it now, with the processes it started."""
        if self.alive:
            self.killed = True
            portable.kill_group(self.proc)


@dataclass(eq=False)
class Instance:
    """A model's server: ``state`` loading (until it reports ready), loaded, stopping (asked to stop), exited;
    ``requests``: the proxied requests running."""

    entry: Entry
    child: Child
    args: list[str]
    signature: tuple
    state: str = "loading"
    port: int = 0
    requests: int = 0
    loaded: bool = False  # it was loaded (a stopping server is still reported loaded)
    started: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)
    error: str | None = None
    settled: asyncio.Event = field(default_factory=asyncio.Event)  # loaded or exited
    exited: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.child.key}"}


class Router:
    """The models of ``catalog`` and their servers (module docstring). ``models_max``: models running at a time (0:
    any number); ``autoload``: a request loads its model; ``defaults``: the command line's values (a model's context:
    ``-c``); ``command``: a model server's process (default: ``python -m models.server.child``); ``spare``: keep one
    started ahead; ``stop_grace``: seconds a model's server has to stop before it is killed."""

    def __init__(self, catalog: Catalog, *, models_max: int, autoload: bool, defaults: argparse.Namespace,
                 command: list[str] | None = None, spare: bool = True, stop_grace: float = STOP_GRACE_S):
        self.catalog = catalog
        self.models_max, self.autoload, self.spare_on = models_max, autoload, spare
        self.stop_grace = stop_grace
        self.defaults = defaults
        self.command = command or [sys.executable, "-m", "models.server.child"]
        hidden = cli_options.ROUTER | cli_options.MODEL  # (the children's env: none of the router's own, nor a model's)
        self.env = {k: v for k, v in os.environ.items()
                    if not (settings.ARG.owns(k) and settings.arg_option(k) in hidden)}
        # (the models' servers answer a page's request that the router passes on: the origins are theirs too)
        self.env[settings.arg_name("CORS_ORIGINS")] = defaults.cors_origins
        if models_max > 1:  # (each model's default prompt cache: its part of the RAM)
            self.env[settings.ROUTER_MODELS.name] = str(models_max)
        self.instances: dict[str, Instance] = {}
        self.failures: dict[str, dict[str, Any]] = {}  # id -> exit_code, error of its last failed load
        self.queue: list[str] = []  # the models requests wait to load, in the order they asked
        self.convs: collections.OrderedDict[str, str] = collections.OrderedDict()  # conversation -> model
        self.checkpoint: str | None = None  # the image model of the last POST /sdapi/v1/options
        self.parked: dict[str, set[asyncio.Event]] = {}  # conversation -> requests waiting for their model
        self.feeds: set[asyncio.Queue] = set()
        self.children: list[Child] = []
        self.spare: Child | None = None
        self.closing = False
        self.loop: asyncio.AbstractEventLoop | None = None
        self.client: httpx.AsyncClient | None = None
        self.scanned = asyncio.Event()
        self._changed = asyncio.Event()
        self._scan_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------
    # Start, models, shutdown
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """(the app's startup) Scan the models in a thread, start the spare, then load the preset's startup models."""
        self.loop = asyncio.get_running_loop()
        transport = httpx.AsyncHTTPTransport(  # (a request's headers and body are two writes: no Nagle delay)
            socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)],
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=32))
        self.client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(None, connect=10.0), trust_env=False)
        self._refill()
        self._spawn_task(self._startup())

    async def _startup(self) -> None:
        try:
            await self.reload()
        except ValueError as e:
            log.error("%s", e)
            return
        for entry in self.catalog.entries.values():
            if entry.load_on_startup:
                self.load_later(entry)

    async def reload(self) -> None:
        """Scan the models again: a running model whose files or server's options changed, or that is gone, stops."""
        async with self._scan_lock:
            try:
                await asyncio.to_thread(self.catalog.scan)
            finally:
                first = not self.scanned.is_set()
                self.scanned.set()
            log.info("%d models in %s%s", len(self.catalog.entries), self.catalog.models_dir,
                     f" and {self.catalog.preset}" if self.catalog.preset else "")
        for inst in list(self.instances.values()):
            entry = self.catalog.entries.get(inst.entry.id)
            if entry is None or self.signature(entry) != inst.signature:
                self._stop(inst, "its files or options changed" if entry else "it is gone")
        if not first:
            self._publish({"model": "*", "event": "models_reload"})

    def signature(self, entry: Entry) -> tuple:
        """What a model's server is started from (a changed one restarts it)."""
        return (entry.path, stamp(entry.path), tuple(self.catalog.argv(entry)))

    def close(self) -> None:
        """(any thread) The shutdown: stop every model's server and the spare, end the feeds, cancel the requests
        waiting for their models."""
        if self.loop is not None and self.loop.is_running():
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self._close)
                return
        self.closing = True
        for child in self.children:
            child.stop()

    def _close(self) -> None:
        self.closing = True
        for inst in list(self.instances.values()):
            self._stop(inst, "shutdown")
        for child in self.children:
            child.stop()
        for q in self.feeds:
            q.put_nowait(None)
        self._change()

    def wait(self) -> None:
        """(after the event loop) Until every model's server has ended (``Child.stop``: killed after ``stop_grace``
        seconds)."""
        for child in self.children:
            child.stop()
        for child in self.children:
            child.proc.wait()

    def kill(self) -> None:
        """(a second signal) Kill every model's server now."""
        for child in self.children:
            child.kill()

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self, entry: Entry) -> dict[str, Any]:
        """A model's status, as llama-server's router reports it."""
        inst = self.instances.get(entry.id)
        if inst is not None:
            return {"value": "loaded" if inst.loaded else "loading", "args": inst.args}
        st: dict[str, Any] = {"value": "unloaded", "args": ["artlite-server", *self.catalog.argv(entry)]}
        if (f := self.failures.get(entry.id)) is not None:
            st |= {"failed": True, **f}
        return st

    def n_ctx(self, entry: Entry) -> int:
        """The KV cache positions its server will have."""
        if entry.image:
            return 0
        return cli_options.capacity(entry.options.get("ctx_size", self.defaults.ctx_size), entry.header["n_ctx_train"])

    def listing(self) -> dict[str, Any]:
        """GET /v1/models: every model with its status, and (aligned) details as llama-server's ``models``."""
        data, details = [], []
        for e in self.catalog.entries.values():
            h, media = e.header, e.media
            family = h["pipeline"] if e.image else h["arch"]
            entry, detail = model_entries(
                e.id, aliases=e.aliases, created=int(time.time()), multimodal=bool(media),
                arch=IMAGE_ARCHITECTURE if e.image else architecture(media, decision=bool(h["decision"])),
                meta=model_meta(arch=family, n_vocab=h.get("n_vocab", 0), n_ctx=self.n_ctx(e),
                                n_ctx_train=h.get("n_ctx_train", 0), n_embd=h.get("n_embd", 0),
                                n_params=h.get("n_params", 0), size=h.get("size", 0), ftype=h.get("ftype", "")),
                family=family, parameter_size=h.get("size_label", ""), quantization=e.tag,
                extra={"path": e.path, "status": self.status(e), "source": e.source, "can_remove": False,
                       "context_length": h.get("n_ctx_train", 0)})
            data.append(entry)
            details.append(detail)
        return {"object": "list", "data": data, "models": details}

    def _publish(self, event: dict[str, Any]) -> None:
        for q in self.feeds:
            q.put_nowait(event)

    def _notify(self, entry: Entry, status: str, **data: object) -> None:
        self._publish({"model": entry.id, "event": "model_status", "data": {"status": status, **data}})

    def _change(self) -> None:
        """Wake whatever waits for a change (a load's turn, a free slot, an idle model)."""
        self._changed.set()
        self._changed = asyncio.Event()

    def _spawn_task(self, coro: Awaitable[None]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ------------------------------------------------------------------
    # Loading and stopping
    # ------------------------------------------------------------------

    def find(self, name: str | None, *, image: bool | None = None) -> Entry:
        """The model a request names (none: the one model running, or the only one there is), of the kind its route
        takes (``image``: an image model's, a language model's, None: either)."""
        if name:
            entry = self.catalog.find(name)
            if entry is None:
                raise bad_request(f"model '{name}' not found")
            if image is not None and entry.image != image:
                raise not_supported(NO_IMAGES if image else images_only(pipeline_class(entry.path).name))
            return entry

        def fits(entry: Entry) -> bool:
            return image is None or entry.image == image

        running = [i.entry for i in self.instances.values() if fits(i.entry)]
        if len(running) == 1:
            return running[0]
        entries = [e for e in self.catalog.entries.values() if fits(e)]
        if len(entries) == 1:
            return entries[0]
        if image and not entries:
            raise bad_request("there is no image model among the models")
        raise bad_request("model name is missing from the request")

    # ------------------------------------------------------------------
    # AUTOMATIC1111's model
    # ------------------------------------------------------------------

    def image_models(self) -> list[Entry]:
        return [e for e in self.catalog.entries.values() if e.image]

    def selected(self) -> Entry | None:
        """The image model that AUTOMATIC1111's requests without a checkpoint go to: the last POSTed, else the only
        one."""
        entry = self.catalog.entries.get(self.checkpoint) if self.checkpoint is not None else None
        if entry is not None and entry.image:
            return entry
        models = self.image_models()
        return models[0] if len(models) == 1 else None

    def checkpoint_entry(self, name: object) -> Entry:
        """The image model a ``sd_model_checkpoint`` names."""
        entry = self.catalog.find(name) if isinstance(name, str) else None
        if entry is None or not entry.image:
            names = ", ".join(e.id for e in self.image_models()) or "none"
            raise bad_request(f"sd_model_checkpoint {name!r}: no such image model (the image models: {names})")
        return entry

    def generating(self) -> Instance | None:
        """The image model's server whose progress ``/sdapi/v1/progress`` reports: a loaded one with a request running,
        the selected model's first."""
        busy = [i for i in self.instances.values() if i.entry.image and i.state == "loaded" and i.requests]
        selected = self.selected()
        return min(busy, key=lambda i: (selected is None or i.entry.id != selected.id, -i.last_used), default=None)

    async def ensure(self, entry: Entry, *, load: bool = True,
                     cancelled: Callable[[], Awaitable[bool]] | None = None) -> Instance:
        """The model's server once it is loaded: loaded (``load``), or one loading waited for (module docstring).
        ApiError 400: not loaded (``load`` false); LoadError: its load failed; RequestCancelled: ``cancelled`` became true
        or the router shuts down."""
        self.queue.append(entry.id)
        try:
            while True:
                if self.closing:
                    raise RequestCancelled("the server is shutting down")
                inst = self.instances.get(entry.id)
                if inst is not None and inst.state == "loaded":
                    return inst
                if inst is not None and inst.state == "loading":
                    await self._wait(inst.settled, cancelled)
                    if inst.state == "exited":
                        raise LoadError(inst.error or "its server ended")
                    if inst.state == "stopping":  # (an unload during the load: the UI's cancel)
                        raise LoadError(inst.error)
                    continue
                if inst is not None:  # (stopping: load it again once it ended)
                    await self._wait(inst.exited, cancelled)
                    continue
                if not load:
                    raise bad_request("model is not loaded")
                if self._turn(entry.id):
                    if self.models_max <= 0 or len(self.instances) < self.models_max:
                        self._spawn(entry)
                        continue
                    if (victim := self._victim()) is not None:
                        self._stop(victim, f"for {entry.id}")
                await self._wait(self._changed, cancelled)
        finally:
            self.queue.remove(entry.id)
            self._change()

    def load_later(self, entry: Entry) -> None:
        """Load a model in the background (POST /models/load, a preset's load-on-startup)."""

        async def load() -> None:
            with contextlib.suppress(LoadError, RequestCancelled):
                await self.ensure(entry)

        self._spawn_task(load())

    async def _wait(self, event: asyncio.Event, cancelled: Callable[[], Awaitable[bool]] | None) -> None:
        while True:
            try:
                await asyncio.wait_for(event.wait(), 0.5)
                return
            except TimeoutError:
                if self.closing:
                    raise RequestCancelled("the server is shutting down") from None
                if cancelled is not None and await cancelled():
                    raise RequestCancelled("the request was cancelled while its model was loading") from None

    def _turn(self, model_id: str) -> bool:
        """The model is the first one requests wait for that is not running."""
        return next((m for m in self.queue if m not in self.instances), None) == model_id

    def _victim(self) -> Instance | None:
        """The least recently used loaded model without requests, running or waiting."""
        idle = [i for i in self.instances.values() if i.state == "loaded" and i.requests == 0
                and i.entry.id not in self.queue]
        return min(idle, key=lambda i: i.last_used, default=None)

    def _child(self) -> Child:
        self.children = [c for c in self.children if c.alive]
        child = Child(self.command, self.env, self.loop, grace=self.stop_grace)
        self.children.append(child)
        return child

    def _refill(self) -> None:
        """Start the spare when there is none and no model loads."""
        if not self.spare_on or self.closing or (self.spare is not None and self.spare.alive):
            return
        if any(i.state == "loading" for i in self.instances.values()):
            return
        child = self.spare = self._child()

        def ended(code: int) -> None:
            if self.spare is child:
                self.spare = None
                if not self.closing:
                    log.warning("the spare server process ended (exit code %d)", code)

        child.on_exit = ended

    def _spawn(self, entry: Entry) -> Instance:
        child, self.spare = self.spare, None
        if child is None or not child.alive:
            child = self._child()
        argv = [*self.catalog.argv(entry), "--host", "127.0.0.1", "--port", "0", "--no-ui"]
        inst = Instance(entry=entry, child=child, args=["artlite-server", *argv], signature=self.signature(entry))
        child.name = entry.name
        child.on_message = lambda m: self._message(inst, m)
        child.on_exit = lambda code: self._exited(inst, code)
        self.instances[entry.id] = inst
        self.failures.pop(entry.id, None)
        log.info("loading %s: artlite-server %s", entry.id, " ".join(argv))
        child.start(argv)
        self._notify(entry, "loading")
        if entry.load_s > 0:
            self._spawn_task(self._progress(inst))
        self._change()
        return inst

    async def _progress(self, inst: Instance) -> None:
        """The loading bar: the share of the model's last load time passed."""
        while inst.state == "loading":
            await asyncio.sleep(PROGRESS_S)
            if inst.state == "loading":
                value = min((time.monotonic() - inst.started) / inst.entry.load_s, 0.99)
                self._notify(inst.entry, "loading",
                             progress={"stages": ["text_model"], "current": "text_model", "value": round(value, 3)})

    def _message(self, inst: Instance, message: dict[str, Any]) -> None:
        if "port" in message:
            inst.port = int(message["port"])
        if "error" in message:
            inst.error = str(message["error"])
        if "ready" in message and inst.state == "loading":
            seconds = time.monotonic() - inst.started
            inst.state, inst.loaded = "loaded", True
            log.info("%s: loaded in %.1f s (%s)", inst.entry.id, seconds, message["ready"].get("describe", ""))
            self.catalog.record_load(inst.entry, seconds)
            inst.settled.set()
            self._notify(inst.entry, "loaded")
            self._change()
            self._refill()

    def _exited(self, inst: Instance, code: int) -> None:
        stopped = inst.state == "stopping"
        inst.state = "exited"
        if self.instances.get(inst.entry.id) is inst:
            del self.instances[inst.entry.id]
        failed = (code != 0 and not inst.child.killed) or not (inst.loaded or stopped)
        extra: dict[str, Any] = {}
        if failed:
            error = inst.error or f"its server ended with exit code {code}"
            extra = {"exit_code": code or 1}
            self.failures[inst.entry.id] = {**extra, "error": error}
            inst.error = error
            log.warning("%s: %s", inst.entry.id, error)
        else:
            log.info("%s: unloaded", inst.entry.id)
        inst.settled.set()
        inst.exited.set()
        self._notify(inst.entry, "unloaded", **extra)
        self._change()
        self._refill()

    def _stop(self, inst: Instance, why: str = "") -> None:
        if inst.state in ("stopping", "exited"):
            return
        log.info("unloading %s%s", inst.entry.id, f" ({why})" if why else "")
        inst.state = "stopping"
        inst.child.stop()
        if not inst.loaded:  # (the requests waiting for its load fail now)
            inst.error = f"its load was cancelled ({why})" if why else "its load was cancelled"
            inst.settled.set()
        self._change()

    def unload(self, inst: Instance) -> None:
        self._stop(inst, "unload")

    # ------------------------------------------------------------------
    # Requests
    # ------------------------------------------------------------------

    def remember(self, conv_id: str | None, entry: Entry) -> None:
        if conv_id:
            self.convs[conv_id] = entry.id
            self.convs.move_to_end(conv_id)
            while len(self.convs) > CONVERSATIONS:
                self.convs.popitem(last=False)

    @contextlib.contextmanager
    def parking(self, conv_id: str | None) -> Any:
        """A request waiting for its model, cancelled by its conversation's Stop: the event its Stop sets."""
        stop = asyncio.Event()
        if conv_id:
            self.parked.setdefault(conv_id, set()).add(stop)
        try:
            yield stop
        finally:
            if conv_id:
                self.parked[conv_id].discard(stop)
                if not self.parked[conv_id]:
                    del self.parked[conv_id]

    def stop_parked(self, conv_id: str) -> int:
        """The UI's Stop of requests still waiting for their models; how many."""
        events = self.parked.get(conv_id, set())
        for e in events:
            e.set()
        return len(events)

    def hold(self, inst: Instance) -> Callable[[], None]:
        """A request running at the model's server (it is not stopped under one); the function that ends it."""
        inst.requests += 1
        inst.last_used = time.monotonic()

        def done() -> None:
            inst.requests -= 1
            inst.last_used = time.monotonic()
            self._change()

        return done

    async def forward(self, request: Request, inst: Instance, body: bytes | None) -> Response:
        """The request to the model's server; its response, streamed through (``Proxied``)."""
        headers = {k: v for k, v in request.headers.items() if k.lower() not in REQUEST_DROP} | inst.headers
        url = inst.url + request.url.path + (f"?{request.url.query}" if request.url.query else "")
        done = self.hold(inst)
        send = asyncio.ensure_future(self.client.send(
            self.client.build_request(request.method, url, headers=headers, content=body), stream=True))
        answered = False
        try:
            while not (await asyncio.wait([send], timeout=CLIENT_POLL_S))[0]:
                if await request.is_disconnected():
                    raise bad_request("the request's client went away")
            r = send.result()
            answered = True
        except httpx.HTTPError as e:
            raise ApiError(502, "server_error", f"{inst.entry.id}: its server did not answer ({e})") from None
        finally:
            if not answered:
                send.cancel()  # (closes the connection: the model's server cancels the request)
                done()
        return Proxied(r, done)

    async def relay(self, ws: WebSocket, inst: Instance) -> None:
        """An accepted websocket (``/v1/realtime``) to the same route of the model's server: the messages both ways
        until either side closes, then the other (the model server's close code; 1011: it went away)."""
        url = "ws" + inst.url.removeprefix("http") + ws.url.path + (f"?{ws.url.query}" if ws.url.query else "")
        done = self.hold(inst)
        code, reason = 1011, "the model's server did not answer"
        try:
            async with ws_connect(url, additional_headers=inst.headers, max_size=None, ping_interval=None,
                                  compression=None) as up:

                async def client() -> None:
                    while (m := await ws.receive())["type"] != "websocket.disconnect":
                        await up.send(m["text"] if m.get("text") is not None else m.get("bytes") or b"")

                async def server() -> None:
                    async for m in up:
                        await (ws.send_text(m) if isinstance(m, str) else ws.send_bytes(m))

                tasks = [asyncio.ensure_future(t()) for t in (client, server)]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            if up.close_code not in (None, 1005, 1006):  # (1005, 1006: no close frame, which the client cannot get)
                code, reason = up.close_code, up.close_reason or ""
        except (OSError, WebSocketException) as e:
            log.warning("%s: its realtime websocket failed (%s)", inst.entry.id, e)
        finally:
            done()
        with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):  # (the client left first)
            await ws.close(code=code, reason=reason)


class Proxied(CancellingResponse):
    """A model server's response, streamed through as it comes; its end, or the client's going away, closes it (the
    model's server then cancels its generation)."""

    def __init__(self, r: httpx.Response, done: Callable[[], None]):
        async def end() -> None:
            with anyio.CancelScope(shield=True):
                await r.aclose()
            done()

        super().__init__(r.aiter_raw(), on_end=end, status_code=r.status_code,
                         headers={k: v for k, v in r.headers.items() if k.lower() not in RESPONSE_DROP})


@dataclass
class RouterOptions:
    """The router's settings (the command line, ``serve``)."""

    api_keys: frozenset[str] = frozenset()
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    ui: Callable[[FastAPI], None] | None = None
    no_ui: str = "The web UI is off: the API is at /v1."
    build_info: str = "Artlite"


def create_router_app(router: Router, options: RouterOptions) -> FastAPI:
    """The router's FastAPI app: its own routes, the models' routes proxied (module docstring), the web UI."""

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        await router.start()
        yield
        await router.client.aclose()

    app = new_app(build_info=options.build_info, cors_origins=options.cors_origins, lifespan=lifespan)
    public = APIRouter()
    api = APIRouter(dependencies=[Depends(key_check(options.api_keys))])

    def autoload(request: HTTPConnection) -> bool:
        value = request.query_params.get("autoload")
        return router.autoload if value is None else value.lower() in ("1", "true")

    async def instance(request: HTTPConnection, name: str | None, *, image: bool | None = False) -> Instance:
        """The server of a request's model once it is loaded (module docstring); ``image``: ``Router.find``'s; a
        websocket waits for it whatever its client does meanwhile."""
        await router.scanned.wait()
        entry = router.find(name, image=image)
        conv_id = request.headers.get("x-conversation-id")
        router.remember(conv_id, entry)
        with router.parking(conv_id) as stop:

            async def cancelled() -> bool:
                return stop.is_set() or (isinstance(request, Request) and await request.is_disconnected())

            try:
                inst = await router.ensure(entry, load=autoload(request), cancelled=cancelled)
            except LoadError as e:
                raise ApiError(500, "server_error", f"{entry.id} failed to load: {e}") from None
            except RequestCancelled as e:
                raise ApiError(503 if router.closing else 400,
                               "unavailable_error" if router.closing else "invalid_request_error", str(e)) from None
        return inst

    async def route(request: Request, name: str | None, body: bytes | None = None, *, image: bool | None = False
                    ) -> Response:
        """A model's request, to its server once loaded."""
        return await router.forward(request, await instance(request, name, image=image), body)

    @public.get("/health")
    @public.get("/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/props")
    async def props(request: Request, model: str | None = None) -> Any:
        if model:  # (the model's, with the router's web UI: the UI leaves out the models whose props say ui false)
            inst = await instance(request, model, image=None)
            try:
                r = await router.client.get(f"{inst.url}/props", headers=inst.headers)
            except httpx.HTTPError as e:
                raise ApiError(502, "server_error", f"{inst.entry.id}: its server did not answer ({e})") from None
            body = r.json()
            if r.status_code == 200 and not inst.entry.image:  # (an image model has no chat: the UI leaves it out)
                body["ui"] = options.ui is not None
            return JSONResponse(body, status_code=r.status_code)
        return {"role": "router", "max_instances": router.models_max, "models_autoload": router.autoload,
                "model_alias": "artlite-server", "model_path": "none",
                "default_generation_settings": {"params": {}, "n_ctx": 0}, "ui": options.ui is not None,
                "ui_settings": {}, "build_info": options.build_info, "cors_proxy_enabled": False}

    @api.get("/v1/models")
    @api.get("/models")
    async def models(reload: str = "") -> dict[str, Any]:
        if reload:
            try:
                await router.reload()
            except ValueError as e:
                raise bad_request(str(e)) from None
        else:
            await router.scanned.wait()
        return router.listing()

    async def named(request: Request) -> Entry:
        try:
            body = await request.json()
        except ValueError:
            raise bad_request("the request body is not JSON") from None
        name = body.get("model") if isinstance(body, dict) else None
        await router.scanned.wait()
        if not isinstance(name, str) or (entry := router.catalog.find(name)) is None:
            raise ApiError(404, "not_found_error", "model is not found")
        return entry

    @api.post("/models/load")
    async def load(request: Request) -> dict[str, bool]:
        entry = await named(request)
        if entry.id in router.instances:
            raise bad_request("model is already running")
        router.load_later(entry)
        return {"success": True}

    @api.post("/models/unload")
    async def unload(request: Request) -> dict[str, bool]:
        entry = await named(request)
        inst = router.instances.get(entry.id)
        if inst is None:
            raise bad_request("model is not running")
        router.unload(inst)
        return {"success": True}

    @api.get("/models/sse")
    async def feed() -> StreamingResponse:
        q: asyncio.Queue = asyncio.Queue()

        async def events() -> AsyncIterator[str]:
            router.feeds.add(q)
            try:
                while not router.closing:
                    try:
                        event = await asyncio.wait_for(q.get(), 15)
                    except TimeoutError:
                        yield ":\n\n"
                        continue
                    if event is None:
                        return
                    yield sse(event)
            finally:
                router.feeds.discard(q)

        return StreamingResponse(events(), media_type="text/event-stream", headers=NO_CACHE)

    @api.post("/models")
    @api.delete("/models")
    async def downloads() -> None:
        raise ApiError(501, "not_supported_error", "artlite-server does not download models: put GGUF files in "
                       f"{router.catalog.models_dir}/<account>/<repository>/ (hf download ... --local-dir), then "
                       "GET /v1/models?reload=1")

    async def posted(request: Request) -> Response:
        body = await request.body()
        if request.headers.get("content-type", "").split(";")[0].strip().lower() in FORMS:
            try:
                async with request.form() as form:  # (the body read above, parsed again)
                    name = form.get("model")
            except (AssertionError, ValueError) as e:  # (python-multipart's errors)
                raise bad_request(f"the request's form: {e}") from None
        else:
            try:
                data = json.loads(body) if body else {}
            except ValueError:
                raise bad_request("the request body is not JSON") from None
            name = data.get("model") if isinstance(data, dict) else None
        return await route(request, name if isinstance(name, str) else None, body)

    for path in POSTED:
        api.add_api_route(path, posted, methods=["POST"])

    def json_object(body: bytes) -> dict[str, Any]:
        try:
            data = json.loads(body) if body else {}
        except ValueError:
            raise bad_request("the request body is not JSON") from None
        if not isinstance(data, dict):
            raise bad_request("the request body is not a JSON object")
        return data

    @api.post("/v1/images/generations")
    @api.post("/images/generations")
    async def generations(request: Request) -> Response:
        """OpenAI's image generations, at its ``model``'s server."""
        body = await request.body()
        name = json_object(body).get("model")
        return await route(request, name if isinstance(name, str) else None, body, image=True)

    @api.post("/sdapi/v1/txt2img")
    async def txt2img(request: Request) -> Response:
        """AUTOMATIC1111's txt2img, at the server of its checkpoint's model or of the selected one."""
        body = await request.body()
        data = json_object(body)
        await router.scanned.wait()
        override = data.get("override_settings")
        if isinstance(override, dict) and "sd_model_checkpoint" in override:
            entry = router.checkpoint_entry(override["sd_model_checkpoint"])
            override["sd_model_checkpoint"] = entry.id  # (the name its server knows)
            body = json.dumps(data).encode()
        elif (entry := router.selected()) is None:
            if not router.image_models():
                raise bad_request("there is no image model among the models")
            raise bad_request(f"several image models: name one with override_settings.sd_model_checkpoint or POST "
                              f"/sdapi/v1/options ({', '.join(e.id for e in router.image_models())})")
        return await route(request, entry.id, body, image=True)

    @api.get("/sdapi/v1/progress")
    async def progress(request: Request) -> Any:
        """The running image request's progress, as its server reports it; idle without one."""
        if (inst := router.generating()) is not None:
            try:
                r = await router.client.get(f"{inst.url}/sdapi/v1/progress", headers=inst.headers)
                return JSONResponse(r.json(), status_code=r.status_code)
            except httpx.HTTPError:  # (its server is ending)
                pass
        return progress_body(Progress())

    @api.get("/sdapi/v1/sd-models")
    async def sd_models() -> list[dict[str, Any]]:
        await router.scanned.wait()
        return [sd_model(e.id, e.path) for e in router.image_models()]

    @api.get("/sdapi/v1/samplers")
    async def samplers() -> list[dict[str, Any]]:
        """The selected image model's samplers (none selected: every image model's), from its pipeline's class."""
        await router.scanned.wait()
        entries = [entry] if (entry := router.selected()) is not None else router.image_models()
        return sampler_list(dict.fromkeys(s for e in entries for s in pipeline_class(e.path).samplers))

    @api.get("/sdapi/v1/schedulers")
    async def schedulers() -> list[dict[str, Any]]:
        return scheduler_list()

    @api.get("/sdapi/v1/options")
    async def get_options() -> dict[str, Any]:
        await router.scanned.wait()
        entry = router.selected()
        return {"sd_model_checkpoint": "" if entry is None else entry.id, "samples_format": "png"}

    ignored = ignored_fields()

    @api.post("/sdapi/v1/options")
    async def set_options(body: dict[str, Any]) -> None:
        """``sd_model_checkpoint`` selects an image model (loaded by its next request); A1111 answers null."""
        await router.scanned.wait()
        rest = dict(body)
        if "sd_model_checkpoint" in rest:
            router.checkpoint = router.checkpoint_entry(rest.pop("sd_model_checkpoint")).id
        ignored("/sdapi/v1/options", rest)

    @api.get("/slots")
    async def slots(request: Request, model: str | None = None) -> Response:
        return await route(request, model)

    @api.get("/v1/responses/{rid}")
    @api.get("/responses/{rid}")
    @api.delete("/v1/responses/{rid}")
    @api.delete("/responses/{rid}")
    async def stored_response(request: Request, rid: str, model: str | None = None) -> Response:
        """A stored response (the Responses API's): at the model's server (``?model=``, else the one loaded)."""
        return await route(request, model)

    @api.delete("/v1/stream")
    async def stop_stream(request: Request, conv_id: str = "") -> Any:
        """The UI's Stop: the conversation's request, at its model's server or waiting for its model."""
        if not conv_id:
            return {"success": True, "cancelled": 0}
        if n := router.stop_parked(conv_id):
            return {"success": True, "cancelled": n}
        inst = router.instances.get(router.convs.get(conv_id, ""))
        if inst is None or inst.state != "loaded":
            return {"success": True, "cancelled": 0}
        return await router.forward(request, inst, None)

    @api.get("/v1/stream")
    async def resume_stream() -> None:
        raise ApiError(404, "not_found_error", "no resumable streams")

    @api.post("/v1/streams/lookup")
    async def lookup_streams() -> list[Any]:
        return []

    @public.websocket("/v1/realtime")
    async def realtime(ws: WebSocket) -> None:
        """OpenAI's realtime API at the model's server (``?model=``); a model that cannot be had: an error event."""
        if not key_valid(options.api_keys, ws.headers.get("authorization"), ws.headers.get("x-api-key")):
            await ws.close(code=1008, reason="Invalid API Key")
            return
        await ws.accept()
        try:
            inst = await instance(ws, ws.query_params.get("model"))
        except ApiError as e:
            with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):  # (the client left)
                await ws.send_text(json.dumps({"type": "error", **e.body()}))
                await ws.close()
            return
        await router.relay(ws, inst)

    add_unsupported(api)
    app.include_router(public)
    app.include_router(api)
    add_ui(app, options.ui, options.no_ui)
    return app


def serve(p: argparse.ArgumentParser, args: argparse.Namespace, given: set[str]) -> None:
    """Router mode (``main``): ``given``, the options of the command line (to the models' servers: the ones that are
    not the router's)."""
    if given & cli_options.MODEL:
        p.error(f"{', '.join(sorted('--' + d.replace('_', '-') for d in given & cli_options.MODEL))}: one model's option "
                f"(router mode: a preset's, --models-preset)")
    if args.models_max < 0:
        p.error("--models-max: 0 (any number) or more")
    try:
        keys = cli_options.api_keys(args)
        if args.models_preset:
            read_preset(args.models_preset, p)
    except (OSError, ValueError) as e:
        sys.exit(f"artlite-server: {e}")
    if not os.path.isdir(args.models_dir) and not args.models_preset:
        sys.exit(f"artlite-server: {args.models_dir}: no such directory (--models-dir, ARTLITE_MODELS_DIR, or a "
                 f"model: -m)")
    forwarded = {d: getattr(args, d) for d in given - cli_options.ROUTER - cli_options.MODEL}
    catalog = Catalog(args.models_dir, parser=p, preset=args.models_preset, options=forwarded)
    router = Router(catalog, models_max=args.models_max, autoload=args.models_autoload, defaults=args)
    ui, no_ui = cli_options.web_ui(args)
    options = RouterOptions(api_keys=keys, cors_origins=cli_options.parse_cors(args.cors_origins), ui=ui,
                            no_ui=no_ui or RouterOptions.no_ui, build_info=cli_options.build_info())
    config = uvicorn.Config(create_router_app(router, options), host=args.host, port=args.port, log_config=None,
                            access_log=args.verbose, timeout_keep_alive=int(args.timeout), lifespan="on")
    srv = Server(config, router.close, now=router.kill)
    sock = listen(config)
    log.info("router mode: the models of %s (at most %s at a time); %s, the API at /v1", catalog.models_dir,
             args.models_max or "any number", "the web UI at /" if ui else "no web UI")
    try:
        srv.run(sockets=[sock])
    finally:
        for s in (signal.SIGINT, signal.SIGTERM):  # (while the models' servers end: a signal kills them)
            signal.signal(s, lambda sig, _: end_now(sig, router.kill))
        router.close()
        router.wait()
