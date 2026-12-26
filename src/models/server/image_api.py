"""The HTTP side of an image model's server (``artlite-server -m <diffusers directory>``: MOSS-Image, Stable Diffusion
1.5), on an ``image_engine.ImageEngine``:

- OpenAI's ``POST /v1/images/generations``: ``prompt``, ``n`` (1 to 10), ``size`` (``WxH``, or ``auto``),
  ``response_format`` (``b64_json`` only: the server hosts no files), ``output_format`` (``png``), ``model`` (any), and
  the pipelines' options as extra fields under their official names (``schemas.ImageRequest``; ``sampler``).
  ``quality``, ``style``, ``user`` and other fields are ignored, with a log line; ``stream`` is refused.
- AUTOMATIC1111's API as far as front ends use it to generate from text: ``POST /sdapi/v1/txt2img`` (``batch_size``
  times ``n_iter`` images; ``info`` as A1111's JSON string, its ``infotexts`` the PNGs' parameters), ``GET
  /sdapi/v1/progress``, ``/sdapi/v1/sd-models``, ``/sdapi/v1/samplers``, ``/sdapi/v1/schedulers``, and
  ``/sdapi/v1/options`` (a POST is accepted where ``sd_model_checkpoint`` names the loaded model). What would change
  the image and the pipelines do not have (hires fix, scripts, variation seeds, another schedule) is refused; the
  pipeline's own schedule goes by the names clients send by default (``SCHEDULERS``).
- ``/v1/models``, ``/health``, ``/props``, and at ``/`` a page that names the endpoints.

A request's options default to the pipeline's (``txt2img``'s). Its image k has the seed ``seed + k``
(``image_engine``), a random ``seed`` when it is -1. ``models.check_options`` refuses a request before it is queued (an
option its pipeline does not have, and what ``check_request`` refuses). A response comes once all its images are made;
a client that goes away cancels its request. The chat model's routes answer 501, as these routes do on a chat model's
server (``add_no_images``). The router answers the same routes for the image models of its directory (``router``), in
these shapes (``sd_model``, ``sampler_list``, ``scheduler_list``, ``progress_body``)."""

import asyncio
import base64
import html
import inspect
import json
import logging
import os
import re
import secrets
import time
from collections.abc import Callable, Iterable
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .. import check_options
from ..infotext import SAMPLER_NAMES
from .app_base import CLIENT_POLL_S, add_unsupported, key_check, new_app
from .errors import ApiError, bad_request, cancelled, not_supported, unavailable
from .image_engine import ImageEngine, ImageJob, Picture, Progress
from .jobs import Cancelled
from .listing import IMAGE_ARCHITECTURE
from .schemas import ImageRequest, ImagesRequest, Txt2ImgRequest
from .settings import ImageOptions

log = logging.getLogger("artlite.server")

IMAGE_PATHS = ("/v1/images/generations", "/images/generations", "/sdapi/v1/txt2img", "/sdapi/v1/progress",
               "/sdapi/v1/sd-models", "/sdapi/v1/samplers", "/sdapi/v1/schedulers", "/sdapi/v1/options")
CHAT_PATHS = ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/completion",
              "/v1/chat/completions/control", "/v1/chat/completions/input_tokens", "/chat/completions/input_tokens",
              "/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
              "/responses", "/v1/responses/input_tokens", "/responses/input_tokens", "/v1/embeddings", "/embeddings",
              "/embedding", "/v1/rerank", "/rerank", "/v1/reranking", "/reranking", "/classify", "/v1/systemone",
              "/v1/audio/transcriptions", "/audio/transcriptions", "/v1/audio/speech", "/audio/speech", "/tts",
              "/tokenize", "/detokenize", "/apply-template", "/slots")
# the txt2img options that both APIs take as fields (the seed apart: an image's own)
OPTIONS = tuple(name for name in ImageRequest.model_fields if name != "seed")
# a sampler's name in a request (A1111's, k-diffusion's, the pipelines') -> the pipelines'
SAMPLERS = {name.lower(): sampler for sampler, name in SAMPLER_NAMES.items()} | \
    {sampler: sampler for sampler in SAMPLER_NAMES} | {"k_euler": "euler", "k_euler_a": "euler_a"}
# a request's names for the pipeline's own schedule: A1111's, stable-diffusion.cpp's, SillyTavern's default
SCHEDULERS = ("", "automatic", "default", "normal")
NO_IMAGES = ("The current model does not generate images: start artlite-server -m with an image pipeline's diffusers "
             "directory (MOSS-Image, Stable Diffusion 1.5)")
MAX_STEPS = 1000  # (the training timesteps of both pipelines' schedules)
MAX_IMAGES = 100  # (a txt2img request's)


def add_refusals(router: APIRouter, paths: tuple[str, ...], message: str) -> None:
    """``paths`` answer 501 with ``message``."""

    async def refuse() -> None:
        raise not_supported(message)

    for path in paths:
        router.add_api_route(path, refuse, methods=["GET", "POST"], include_in_schema=False)


def add_no_images(router: APIRouter) -> None:
    """The image routes of a chat model's server: 501."""
    add_refusals(router, IMAGE_PATHS, NO_IMAGES)


def images_only(pipeline: str) -> str:
    """What a chat route answers for an image model (``pipeline``: its pipeline's name)."""
    return f"The current model generates images ({pipeline}): use /v1/images/generations or /sdapi/v1/txt2img"


def ignored_fields() -> Callable[[str, dict[str, Any] | None], None]:
    """``ignored(route, fields)``: a log line for each field of a request that nothing reads, the first time it
    comes."""
    warned: set[str] = set()

    def ignored(route: str, fields: dict[str, Any] | None) -> None:
        for name in fields or {}:
            if (key := f"{route}: {name}") not in warned:
                warned.add(key)
                log.info("%s is not used: ignored", key)

    return ignored


def sd_model(name: str, path: str) -> dict[str, Any]:
    """An image model's entry of ``/sdapi/v1/sd-models``."""
    return {"title": name, "model_name": name, "hash": None, "sha256": None, "filename": path, "config": None}


def sampler_list(samplers: Iterable[str]) -> list[dict[str, Any]]:
    """``/sdapi/v1/samplers``'s answer for a pipeline's ``samplers``."""
    return [{"name": SAMPLER_NAMES[s], "aliases": [s], "options": {}} for s in samplers]


def scheduler_list() -> list[dict[str, Any]]:
    """``/sdapi/v1/schedulers``'s answer: the pipeline's own schedule alone."""
    return [{"name": "automatic", "label": "Automatic"}]


def progress_body(at: Progress) -> dict[str, Any]:
    """``/sdapi/v1/progress``'s answer for where the running job is (``Progress()``: idle), as A1111's (no preview
    image)."""
    job, count, fraction, eta = at.job, 0, 0.0, 0.0
    if job is not None:
        count = len(job.seeds)
        fraction = min((at.image + (at.step / at.steps if at.steps else 0.0)) / count, 1.0)
        if fraction > 0:
            eta = (time.perf_counter() - at.started) * (1 - fraction) / fraction
    return {"progress": fraction, "eta_relative": eta, "current_image": None, "textinfo": None,
            "state": {"skipped": False, "interrupted": job is not None and job.cancel.is_set(),
                      "job": "" if job is None else "txt2img", "job_count": count, "job_timestamp": "0",
                      "job_no": at.image, "sampling_step": at.step, "sampling_steps": at.steps}}


def sampler_of(name: str | None) -> str | None:
    """A request's sampler as the pipelines name it (None, "" or "default": the pipeline's; an unknown one: as it is,
    which ``check_request`` refuses)."""
    if name is None or name.strip().lower() in ("", "default"):
        return None
    return SAMPLERS.get(name.strip().lower(), name)


def size_of(size: str | None) -> dict[str, int]:
    """OpenAI's ``size`` as ``width`` and ``height`` (none or ``auto``: the pipeline's)."""
    if size is None or size == "auto":
        return {}
    if not (m := re.fullmatch(r"(\d{1,6})x(\d{1,6})", size)):
        raise bad_request(f"size {size!r}: WIDTHxHEIGHT (1024x768), or auto")
    return {"width": int(m[1]), "height": int(m[2])}


def create_image_app(engine: ImageEngine, options: ImageOptions) -> FastAPI:
    """The FastAPI app of an image model's server: its routes (module docstring) on ``engine``."""
    app = new_app(build_info=options.build_info, cors_origins=options.cors_origins)
    pipe = engine.pipe
    defaults = {name: p.default for name, p in inspect.signature(pipe.txt2img).parameters.items()
                if p.default is not inspect.Parameter.empty and name != "progress"}
    names = (options.alias, os.path.basename(os.path.normpath(options.path)))  # (what names the loaded model)
    ignored = ignored_fields()

    async def loaded() -> None:
        if not engine.ready:
            raise unavailable("Loading model")

    authorized = key_check(options.api_keys)
    public = APIRouter()  # no key, any state
    listed = APIRouter(dependencies=[Depends(authorized)])  # also while the pipeline loads
    api = APIRouter(dependencies=[Depends(authorized), Depends(loaded)])

    def check_checkpoint(name: object) -> None:
        if name not in names:
            raise bad_request(f"sd_model_checkpoint {name!r}: the server serves {options.alias!r} only")

    async def generate(request: Request, prompt: str, given: dict[str, Any], *, seed: int | None, n: int
                       ) -> list[Picture]:
        """``n`` images of ``prompt`` with the options ``given`` (``txt2img``'s names; None: not given), checked
        before they are queued; the client going away cancels them."""
        opts = {name: value for name, value in given.items() if value is not None}
        opts.setdefault("steps", defaults["steps"])  # (the progress counts them before the first step)
        if opts["steps"] > MAX_STEPS:
            raise bad_request(f"{opts['steps']} steps: {MAX_STEPS} at most")
        seed = options.seed if seed is None else seed
        try:
            check_options(pipe, opts | {"seed": seed})
            if seed == -1:
                seed = secrets.randbelow(2**32)
            check_options(pipe, opts | {"seed": seed + n - 1})
        except ValueError as e:
            raise bad_request(str(e)) from None
        job = ImageJob(prompt, opts, [seed + k for k in range(n)])
        try:
            engine.submit(job)
        except RuntimeError as e:
            raise unavailable(str(e)) from None
        done = asyncio.wrap_future(job.future)
        done.add_done_callback(lambda f: f.cancelled() or f.exception())  # (retrieved, should the handler be gone)
        try:
            while not done.done():
                await asyncio.wait([done], timeout=CLIENT_POLL_S)
                if not done.done() and await request.is_disconnected():
                    job.cancel.set()
            return done.result()
        except Cancelled:
            raise cancelled() from None
        except ValueError as e:  # (what the pipeline refuses only while it runs: a forward's tokens with the prompt's)
            raise bad_request(str(e)) from None
        finally:
            job.cancel.set()  # (nothing when it ended; the handler cancelled: shutdown)

    def b64(png: bytes) -> str:
        return base64.b64encode(png).decode("ascii")

    @api.post("/v1/images/generations")
    @api.post("/images/generations")
    async def generations(body: ImagesRequest, request: Request) -> dict[str, Any]:
        """OpenAI's image generations (module docstring)."""
        if body.response_format not in (None, "b64_json"):
            raise bad_request(f"response_format {body.response_format!r}: b64_json only (the server hosts no files)")
        if body.output_format not in (None, "png"):
            raise bad_request(f"output_format {body.output_format!r}: png only")
        if body.stream:
            raise bad_request("stream is not supported: the images come in one response")
        ignored("/v1/images/generations", body.model_extra)
        given = {name: getattr(body, name) for name in OPTIONS} | size_of(body.size) | \
            {"sampler": sampler_of(body.sampler)}
        pictures = await generate(request, body.prompt, given, seed=body.seed, n=body.n or 1)
        params = pictures[0].params
        return {"created": int(time.time()), "data": [{"b64_json": b64(p.png)} for p in pictures],
                "output_format": "png", "size": f"{params['width']}x{params['height']}"}

    @api.post("/sdapi/v1/txt2img")
    async def txt2img(body: Txt2ImgRequest, request: Request) -> dict[str, Any]:
        """AUTOMATIC1111's txt2img (module docstring)."""
        if body.enable_hr:
            raise bad_request("enable_hr: there is no hires fix")
        if body.restore_faces or body.tiling:
            raise bad_request("restore_faces and tiling are not supported")
        if body.subseed_strength:
            raise bad_request("subseed_strength: there are no variation seeds")
        if body.script_name:
            raise bad_request(f"script_name {body.script_name!r}: there are no scripts")
        if (body.scheduler or "").lower() not in SCHEDULERS:
            raise bad_request(f"scheduler {body.scheduler!r}: the pipeline's own schedule only (Automatic)")
        override = dict(body.override_settings or {})
        if "sd_model_checkpoint" in override:
            check_checkpoint(override.pop("sd_model_checkpoint"))
        ignored("/sdapi/v1/txt2img", (body.model_extra or {}) | override)
        n = body.batch_size * body.n_iter
        if n > MAX_IMAGES:
            raise bad_request(f"batch_size x n_iter = {n} images: {MAX_IMAGES} at most")
        given = {name: getattr(body, name) for name in OPTIONS} | \
            {"width": body.width, "height": body.height, "sampler": sampler_of(body.sampler_name or body.sampler_index)}
        pictures = await generate(request, body.prompt, given, seed=body.seed, n=n)
        params, seeds = pictures[0].params, [p.seed for p in pictures]
        negative = params["negative_prompt"]
        info = {"prompt": body.prompt, "all_prompts": [body.prompt] * n, "negative_prompt": negative,
                "all_negative_prompts": [negative] * n, "seed": seeds[0], "all_seeds": seeds,
                "width": params["width"], "height": params["height"], "steps": params["steps"],
                "cfg_scale": params["cfg_scale"], "sampler_name": SAMPLER_NAMES[params["sampler"]],
                "batch_size": body.batch_size, "sd_model_name": options.alias, "index_of_first_image": 0,
                "infotexts": [p.infotext for p in pictures], "version": options.build_info}
        return {"images": [b64(p.png) for p in pictures], "parameters": body.model_dump(exclude_unset=True),
                "info": json.dumps(info)}  # (a string holding JSON, as A1111's)

    @api.get("/sdapi/v1/progress")
    async def progress() -> dict[str, Any]:
        """Where the running request is."""
        return progress_body(engine.progress)

    @api.get("/sdapi/v1/sd-models")
    async def sd_models() -> list[dict[str, Any]]:
        return [sd_model(options.alias, options.path)]

    @api.get("/sdapi/v1/samplers")
    async def samplers() -> list[dict[str, Any]]:
        return sampler_list(pipe.samplers)

    @api.get("/sdapi/v1/schedulers")
    async def schedulers() -> list[dict[str, Any]]:
        return scheduler_list()

    @api.get("/sdapi/v1/options")
    async def get_options() -> dict[str, Any]:
        return {"sd_model_checkpoint": options.alias, "samples_format": "png"}

    @api.post("/sdapi/v1/options")
    async def set_options(body: dict[str, Any]) -> None:
        """Accepted where it names the loaded model or none (A1111 answers null)."""
        rest = dict(body)
        if "sd_model_checkpoint" in rest:
            check_checkpoint(rest.pop("sd_model_checkpoint"))
        ignored("/sdapi/v1/options", rest)

    @public.get("/health")
    @public.get("/v1/health")
    async def health() -> JSONResponse:
        if engine.ready:
            return JSONResponse({"status": "ok"})
        e: ApiError = unavailable("Loading model")
        return JSONResponse(e.body(), status_code=e.status)

    @api.get("/props")
    async def props() -> dict[str, Any]:
        return {"default_generation_settings": defaults | {"seed": options.seed}, "total_slots": 1,
                "model_alias": options.alias,
                "model_path": options.path, "modalities": {"vision": False, "audio": False, "video": False},
                "ui": False, "build_info": options.build_info, "is_sleeping": False}

    @listed.get("/v1/models")
    @listed.get("/models")
    async def models() -> dict[str, Any]:
        entry = {"id": options.alias, "object": "model", "created": int(time.time()), "owned_by": "artlite",
                 "architecture": IMAGE_ARCHITECTURE}
        return {"object": "list", "data": [entry]}

    @public.get("/", include_in_schema=False)
    async def page() -> HTMLResponse:
        name = html.escape(f"{options.alias} ({pipe.name})")
        return HTMLResponse(
            f"<!doctype html><title>artlite-server</title><h1>artlite-server: {name}</h1>"
            "<p>An image model: there is no web UI. Endpoints:</p><ul>"
            "<li><code>POST /v1/images/generations</code> (OpenAI's images API)</li>"
            "<li><code>POST /sdapi/v1/txt2img</code>, <code>GET /sdapi/v1/progress</code>, <code>/sdapi/v1/sd-models"
            "</code>, <code>/sdapi/v1/samplers</code>, <code>/sdapi/v1/schedulers</code>, <code>/sdapi/v1/options"
            "</code> (AUTOMATIC1111's API)</li>"
            "<li><code>GET /v1/models</code>, <code>/props</code>, <code>/health</code></li></ul>")

    add_refusals(listed, CHAT_PATHS, images_only(pipe.name))
    add_unsupported(listed)
    app.include_router(public)
    app.include_router(listed)
    app.include_router(api)
    return app
