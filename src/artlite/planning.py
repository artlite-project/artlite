"""Planning mode (``ARTLITE_PLANNING=1``): a process that runs code to learn which designs it compiles, without
building them or opening the NPU. ``compile()`` hands each rendered spec to the process that started this one
(``planned``: its ``precompile.Precompiler``) with its entry of the render manifest, and what needs a built design (``PLANNED``) or the NPU (``no_device``)
raises ``PlanStop``. Subprocesses inherit the mode."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection
from typing import TYPE_CHECKING, Any

from . import settings

if TYPE_CHECKING:
    from .operators.build import BuildSpec
    from .operators.render_cache import Entry


class PlanStop(BaseException):
    """Raised in planning mode where the code would need a built design or the NPU (a BaseException:
    ``except Exception`` blocks let it through)."""


class _Planned:
    """The program of an operator compiled in planning mode: any use raises PlanStop."""

    def __getattr__(self, name: str) -> Any:
        raise PlanStop(f"planning: {name} needs a built design")


PLANNED: Any = _Planned()


def _exit_with_parent() -> None:
    """End this planning process once the process that started it has ended (a pytest killed before its
    ``Precompiler.close``, which runs in a process group of its own): an orphan would go on running its tests' code,
    one that never returns included (POSIX: an orphan's parent changes; planning holds no NPU context). The starter
    passes its pid (``ARTLITE_PLAN_PARENT``; this process passes its own to its subprocesses): one that ended while this
    process was still importing has already handed it to another parent, so it ends at once (another parent with the
    starter alive: a wrapper between them, such as a shell)."""
    parent, starter = os.getppid(), settings.PLAN_PARENT.get()
    if os.name == "posix" and starter not in (None, parent) and not _alive(starter):
        os._exit(1)
    os.environ[settings.PLAN_PARENT.name] = str(os.getpid())

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1.0)
        os._exit(1)

    threading.Thread(target=watch, name="artlite-plan-parent", daemon=True).start()


def _alive(pid: int) -> bool:
    """Whether process ``pid`` exists (POSIX: signal 0 checks without sending)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # (another user's)
        pass
    return True


def _sink_from_env() -> Callable[[BuildSpec, Entry | None], None] | None:
    """A process started in planning mode (or a subprocess of one): the specs go to its Precompiler's listener (an
    authenticated connection, opened at the first), else nowhere."""
    if not settings.PLANNING.get():
        return None
    _exit_with_parent()
    key, _, address = settings.PLAN_SINK.get().partition(":")
    if not address:
        return lambda spec, entry: None
    lock = threading.Lock()
    conn: Connection | None = None

    def sink(spec: BuildSpec, entry: Entry | None) -> None:
        nonlocal conn
        with lock, contextlib.suppress(OSError, EOFError, AuthenticationError):  # (the Precompiler stopped listening)
            if conn is None:
                conn = Client(address, authkey=bytes.fromhex(key))
            conn.send((spec, entry))

    return sink


_plan_sink: Callable[[BuildSpec, Entry | None], None] | None = _sink_from_env()


def planning_active() -> bool:
    return _plan_sink is not None


def planned(spec: BuildSpec, entry: Entry | None) -> bool:
    """In planning mode: hand ``spec`` and its render's ``entry`` to the sink and return True (``compile()`` then builds
    nothing)."""
    sink = _plan_sink
    if sink is None:
        return False
    sink(spec, entry)
    return True


def no_device() -> None:
    """Called before opening the NPU: raises PlanStop in planning mode."""
    if _plan_sink is not None:
        raise PlanStop("planning: the NPU is not used")
