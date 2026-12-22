"""artlite-server: the command line, the engine and uvicorn, the shutdown. The options follow llama.cpp's
``llama-server`` where it has an equivalent; each also reads ``ARTLITE_ARG_<NAME>`` (the long option's name in upper
case, dashes as underscores: ``ARTLITE_ARG_CTX_SIZE``), which the command line overrides. With ``-m`` the server
serves that model - a diffusers directory: an image model (``image_engine``, ``image_api``), which takes the options
of ``cli_options.IMAGE`` only; without, the models of a directory, each in a separate server (``router``):

    artlite-server -m lmstudio-community/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_0.gguf
    artlite-server -m OpenMOSS-Team/MOSS-Image-SFT
    artlite-server --models-dir ~/models
"""

import argparse
import dataclasses
import inspect
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, NoReturn

import uvicorn
from fastapi import FastAPI

from artlite import settings

from .. import is_diffusers, open_model, pipeline_class, structured
from ..hostenv import memory_note, performance_mode, stale_install
from ..model import Model
from ..npu_model import NpuModel
from ..sampling import Sampling
from ..spec_options import model_options
from ..templating import check_chat_template, template_option, template_variables
from .api import create_app
from .cli_options import IMAGE, MODELS, api_keys, arg_parser, build_info, capacity, given, parse_cors, web_ui
from .engine import Engine
from .image_api import create_image_app
from .image_engine import ImageEngine
from .process import Server, end_now, listen, setup_logging
from .router import serve
from .settings import PENALTIES, ImageOptions, ModelInfo, Options

log = logging.getLogger("artlite.server")

Report = Callable[[dict[str, Any]], None]  # a router's child: a message to the router


def main(argv: list[str] | None = None, *, report: Report | None = None) -> None:
    """The server of ``argv``'s options. ``report``: the server is a router's child (``child``): it reports its port,
    its readiness and a failed load through it, and the end of its stdin shuts it down."""
    argv = sys.argv[1:] if argv is None else argv
    p = arg_parser()
    args = p.parse_args(argv)
    explicit = given(argv)
    if args.parallel < 1:
        p.error("-np/--parallel: 1 at least")
    setup_logging(args, child=report is not None)
    if report is None:  # (a router's children: its checks, under its mode)
        if stale := stale_install():
            log.warning("%s", stale)
        performance_mode(log.info)
    if args.model is None:
        serve(p, args, explicit)
        return
    if explicit & MODELS:
        p.error(f"{', '.join(sorted('--' + d.replace('_', '-') for d in explicit & MODELS))}: router mode's options "
                f"(without -m)")
    if is_diffusers(args.model):
        serve_images(args, report, explicit)
        return
    if "text_encoder" in explicit:
        refuse(report, "--text-encoder is an image model's option (a diffusers directory as -m)")
    serve_model(args, report)


def refuse(report: Report | None, message: str, error: Exception | None = None) -> NoReturn:
    """Exit before the server starts (a router's child also reports why)."""
    if report is not None:
        report({"error": message if error is None else f"{type(error).__name__}: {error}"})
    sys.exit(f"artlite-server: {message}")


def serve_model(args: argparse.Namespace, report: Report | None) -> None:
    """One model's server (``-m``)."""
    name = os.path.basename(args.model)
    effort = None if args.reasoning_effort == "default" else args.reasoning_effort
    try:
        template = template_option(args.chat_template, args.chat_template_file)
        info = ModelInfo.from_gguf(args.model)
        if template is not None:
            info = dataclasses.replace(info, chat_template=template)
        variables = template_variables(args.chat_template_kwargs, effort)
        if info.chat_template and (template is not None or variables):  # (the file's own, alone: as it is)
            check_chat_template(info.chat_template, **variables)
        if args.reasoning_budget < -1:
            raise ValueError("--reasoning-budget: -1 (no budget) or a number of tokens")
        keys = api_keys(args)
        penalties = {k: getattr(args, k) for k in PENALTIES if getattr(args, k) is not None}
        Sampling(**penalties)  # (ValueError: out of range)
        pooling = "rank" if args.rerank else args.pooling or info.readouts.pooling
        if pooling == "rank" and info.readouts.head is None:
            raise ValueError(f"{name}: rank pooling (--rerank) needs a reranker's file: this one has no classifier head "
                             f"(cls.output)")
        constraint = structured.from_args(args)  # (compiled against the model's tokens by the first request)
    except (OSError, ValueError, NotImplementedError) as e:
        refuse(report, str(e), e)
    n_ctx = capacity(args.ctx_size, info.n_ctx_train)
    if info.n_ctx_train and n_ctx > info.n_ctx_train:
        log.warning("-c %d is above the %d positions the model was trained for", n_ctx, info.n_ctx_train)
    options = Options.from_args(args, alias=args.alias or name, n_ctx=n_ctx, api_keys=keys, reasoning_effort=effort,
                                penalties=penalties, pooling=pooling)
    options.constraint = constraint
    options.ui, no_ui = web_ui(args)
    options.no_ui = no_ui or options.no_ui

    def load() -> tuple[Model, NpuModel]:
        t0 = time.perf_counter()
        model = open_model(args.model, chat_template=template, **model_options(args))
        if args.reasoning == "on" and not model.thinks:
            log.warning("%s has no thinking mode: --reasoning on has no effect", model.name)
        if args.parallel > 1 and not model.parallel:
            log.warning("%s holds one sequence on the NPU: -np %d serves its requests one at a time", model.name,
                        args.parallel)
        several = {"sequences": args.parallel} if args.parallel > 1 and model.parallel else {}
        npu = model.load(capacity=n_ctx, prefill=not args.no_prefill, **several)
        npu.configure(lookup=args.lookup, drafts=args.spec_draft_n_max)
        log.info("%s (%s): loaded in %.1f s: %s%s", name, model.name, time.perf_counter() - t0, npu.describe(),
                 memory_note())
        return model, npu

    def create(on_ready: Callable[[], None], on_exit: Callable[[], None]) -> Served:
        engine = Engine(load, warmup=args.warmup, on_ready=on_ready, on_exit=on_exit,
                        cache_ram=None if args.cache_ram is None else
                        args.cache_ram << 20 if args.cache_ram >= 0 else -1,
                        share=settings.ROUTER_MODELS.get(), checkpoints=args.ctx_checkpoints)
        return Served(engine, create_app(engine, options, info), lambda: {
            "name": engine.model.name, "n_ctx": engine.npu.capacity, "describe": engine.npu.describe()})

    run_server(args, report, create, name=name,
               loading=f"loading {name} with {n_ctx} KV cache positions ("
                       f"{'the web UI at /' if options.ui else 'no web UI'}; the API at /v1)")


def serve_images(args: argparse.Namespace, report: Report | None, explicit: set[str]) -> None:
    """An image model's server (``-m`` with a diffusers directory)."""
    name = os.path.basename(os.path.normpath(args.model))
    if others := sorted(explicit - IMAGE):
        refuse(report, f"{', '.join('--' + d.replace('_', '-') for d in others)}: not options of an image model's "
                       f"server ({name} is a diffusers directory)")
    try:
        if args.seed < -1:
            raise ValueError("--seed: -1 (random) or a seed")
        keys = api_keys(args)
        cls = pipeline_class(args.model)
        load = {"text_encoder": args.text_encoder} if args.text_encoder else {}
        if load and "text_encoder" not in inspect.signature(cls).parameters:
            raise ValueError(f"{cls.name} has no option --text-encoder")
        pipe = cls(args.model, **load)
    except (OSError, ValueError, NotImplementedError) as e:
        refuse(report, str(e), e)
    alias = args.alias or name
    options = ImageOptions(alias=alias, path=args.model, api_keys=keys, cors_origins=parse_cors(args.cors_origins),
                           seed=args.seed, build_info=build_info())

    def create(on_ready: Callable[[], None], on_exit: Callable[[], None]) -> Served:
        engine = ImageEngine(pipe, name=alias, text_encoder=args.text_encoder, on_ready=on_ready, on_exit=on_exit)
        return Served(engine, create_image_app(engine, options),
                      lambda: {"name": pipe.name, "n_ctx": 0, "describe": "image model"})

    run_server(args, report, create, name=name,
               loading=f"loading {name} ({pipe.name}; the API at /v1/images/generations and /sdapi/v1)")


@dataclasses.dataclass
class Served:
    """A model's server: its engine, its app, and what a router's child reports of it once it is loaded."""

    engine: Engine | ImageEngine
    app: FastAPI
    ready: Callable[[], dict[str, Any]]


def run_server(args: argparse.Namespace, report: Report | None,
               create: Callable[[Callable[[], None], Callable[[], None]], Served], *, name: str, loading: str) -> None:
    """Listen, load the model on its engine's worker and serve it until a signal (or a router's child: stdin's end)
    stops it; ``create(on_ready, on_exit)`` makes the engine and the app; ``name``: the model's, for errors;
    ``loading``: the line logged as the load starts."""
    server: Server | None = None

    def failed() -> None:
        if server is not None:
            server.should_exit = True

    def ready() -> None:
        while server is not None and not server.started and not server.should_exit:  # (and uvicorn listens)
            time.sleep(0.01)
        if report is None:  # (a client may wait for this line: the API answers 503 until then)
            log.info("ready: the API at http://%s:%d/v1", args.host, sock.getsockname()[1])
            return
        report({"ready": served.ready()})

    served = create(ready, failed)
    engine = served.engine
    config = uvicorn.Config(served.app, host=args.host, port=args.port, log_config=None,
                            access_log=args.verbose, timeout_keep_alive=int(args.timeout), lifespan="off")
    server = Server(config, engine.stop)
    sock = listen(config)
    if report is not None:
        report({"port": sock.getsockname()[1]})

        def watch() -> None:  # (the router closes this process's stdin to stop it; so does its end)
            sys.stdin.read()
            server.handle_exit(signal.SIGTERM, None)

        threading.Thread(target=watch, name="router", daemon=True).start()
    log.info("%s", loading)
    engine.start()
    try:
        server.run(sockets=[sock])
    finally:
        for s in (signal.SIGINT, signal.SIGTERM):  # (while the worker ends: a signal ends the process at once)
            signal.signal(s, lambda sig, _: end_now(sig))
        engine.stop()
        engine.join()
    if engine.error:
        if report is not None:
            report({"error": engine.error})
        sys.exit(f"artlite-server: {name}: {engine.error}")


if __name__ == "__main__":
    main()
