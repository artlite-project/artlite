"""The server process: uvicorn's listening socket and server (a first signal ends the process after the running NPU
dispatch, a second at once) and the log."""

import argparse
import contextlib
import logging
import os
import signal
import socket
import sys
import threading
from collections.abc import Callable, Generator
from types import FrameType
from typing import NoReturn

import uvicorn

log = logging.getLogger("artlite.server")


def listen(config: uvicorn.Config) -> socket.socket:
    """uvicorn's listening socket (``bind_socket``: a busy port fails before the model loads) as a socket of protocol
    TCP: asyncio sets TCP_NODELAY only on the connections of such a socket, and without it a keep-alive connection's
    response, written in parts, waits for the client's delayed ACK (~40 ms each)."""
    sock = config.bind_socket()
    return socket.socket(sock.family, sock.type, socket.IPPROTO_TCP, fileno=sock.detach())


def end_now(sig: int, before: Callable[[], None] | None = None) -> NoReturn:
    """A second signal: end the process at once, its running dispatch included (the driver ends it and frees the
    process's NPU contexts); ``before``: the router's, which kills its models' servers."""
    log.warning("stopping at once")
    if before is not None:
        before()
    for handler in logging.getLogger().handlers:
        with contextlib.suppress(Exception):
            handler.flush()
    with contextlib.suppress(Exception):
        sys.stderr.flush()
    os._exit(128 + sig)


class Server(uvicorn.Server):
    """uvicorn, whose shutdown (SIGINT, SIGTERM) first calls ``stop`` - the engine's: the running job stops at its next
    token or prompt chunk; the router's: its models' servers stop - and ends the process once that is done; a second
    signal ends it at once (``end_now`` with ``now``). A router's model server is asked to stop by its stdin's end
    (``main``), which counts as the first signal."""

    def __init__(self, config: uvicorn.Config, stop: Callable[[], None], now: Callable[[], None] | None = None):
        super().__init__(config)
        self.stop, self.now = stop, now
        self.signals = 0

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self.signals += 1
        if self.signals > 1:
            end_now(sig, self.now)
        if sig == signal.SIGINT:
            log.warning("stopping (Ctrl+C again: at once)")
        self.stop()
        super().handle_exit(sig, frame)

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None]:
        """(as uvicorn's, but the signals are not raised again after the shutdown: SIGTERM's default action would end
        the process before the worker's dispatch; the callers' ``finally`` take the next signal)"""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        old = {s: signal.signal(s, self.handle_exit) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            yield
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)


def setup_logging(args: argparse.Namespace, *, child: bool = False) -> None:
    """The log on stderr (and ``--log-file``); a router's child logs without times (the router adds them). Without
    ``-v``: no line per proxied request (httpx's), nor a child's uvicorn banner."""
    fmt = "%(levelname).1s %(name)s: %(message)s" if child else "%(asctime)s %(levelname).1s %(name)s: %(message)s"
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format=fmt, datefmt="%H:%M:%S")
    if not args.verbose:
        for name in ("httpx", *(("uvicorn.error",) if child else ())):
            logging.getLogger(name).setLevel(logging.WARNING)
    if args.log_file:
        handler = logging.FileHandler(args.log_file)
        handler.setFormatter(logging.getLogger().handlers[0].formatter)
        logging.getLogger().addHandler(handler)
