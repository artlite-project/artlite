"""The image server's NPU side: one worker thread owns the pipeline (``models.pipeline_class``), loads it and runs the
requests (``ImageJob``) one at a time, in arrival order, so that every NPU call is that thread's.

A job is one image per seed, each a ``txt2img`` run of its own: image k of a request with seed s is the image of seed
s + k (AUTOMATIC1111's and stable-diffusion.cpp's numbering), so each image can be made again alone, and no request
exceeds what one forward of the NPU runs (MOSS-Image's ``images`` of one run would draw one noise for all of them,
and its step costs as much as the runs' steps together). The worker makes each image's PNG with its parameters as
text (``infotext``).

A job is cancelled (its ``cancel`` set: its client went away, or ``stop``) between steps: the pipeline's ``progress``
call raises ``jobs.Cancelled``, after a step's dispatches and before the next one's, which leaves nothing running on the
device; the next run starts its state over. ``progress`` is where the running job is, for ``/sdapi/v1/progress``."""

from __future__ import annotations

import collections
import concurrent.futures
import functools
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .. import Txt2Img
from ..hostenv import memory_note
from ..infotext import infotext
from ..png import encode_png
from .jobs import Cancelled

if TYPE_CHECKING:
    from ..moss_image.pipeline import MossImage
    from ..sd15.pipeline import StableDiffusion

log = logging.getLogger("artlite.server")


@dataclass(eq=False)
class ImageJob:
    """A request's images: ``prompt`` and ``options`` (``txt2img``'s, without the seed), an image per seed of
    ``seeds``; ``future``: its ``Picture``s, or the exception that ended it (``jobs.Cancelled``; ValueError: what the
    pipeline refuses only while it runs)."""

    prompt: str
    options: dict[str, Any]
    seeds: list[int]
    cancel: threading.Event = field(default_factory=threading.Event)
    future: concurrent.futures.Future = field(default_factory=concurrent.futures.Future)


@dataclass(frozen=True)
class Picture:
    """An image of a job."""

    png: bytes  # (with ``infotext`` as its "parameters" text)
    infotext: str
    seed: int
    params: dict[str, Any]  # (the options the run took, defaults included: ``Txt2Img.params``)


@dataclass(frozen=True)
class Progress:
    """Where the running job is: its image ``image`` of ``len(job.seeds)``, ``step`` of ``steps`` steps of that image
    done (0 of the steps asked before the first: the steps run can be fewer). ``job`` None: no job runs."""

    job: ImageJob | None = None
    image: int = 0
    step: int = 0
    steps: int = 0
    started: float = 0.0  # (time.perf_counter() at the job's start)


class ImageEngine:
    """The worker thread of the image server's pipeline ``pipe`` (module docstring). ``name``, ``text_encoder`` (a
    file given for it) and ``lora`` (``--lora``'s files) go into the images' parameters; ``on_ready``: called on the
    worker once the pipeline is loaded; ``on_exit``: when the load failed (``error``: why)."""

    def __init__(self, pipe: StableDiffusion | MossImage, *, name: str, text_encoder: str | None = None,
                 lora: str | None = None, on_ready: Callable[[], None] | None = None,
                 on_exit: Callable[[], None] | None = None):
        self.pipe, self.name, self.text_encoder, self.lora = pipe, name, text_encoder, lora
        self.error: str | None = None
        self.progress = Progress()  # (replaced as a whole: readers on other threads see one state)
        self._on_ready, self._on_exit = on_ready, on_exit
        self._queue: collections.deque[ImageJob] = collections.deque()
        self._running: ImageJob | None = None
        self._cv = threading.Condition()
        self._stopping = False
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="artlite-npu")

    @property
    def ready(self) -> bool:
        """The pipeline is loaded: jobs run."""
        return self._ready.is_set()

    def start(self) -> None:
        self._thread.start()

    def submit(self, job: ImageJob) -> None:
        """Queue a job (after the ones waiting). RuntimeError: the server is shutting down."""
        with self._cv:
            if self._stopping:
                raise RuntimeError("the server is shutting down")
            self._queue.append(job)
            if self._stopping:  # (the shutdown's signal handler ran in this thread meanwhile)
                job.cancel.set()
            self._cv.notify_all()

    def stop(self) -> None:
        """Shut down: cancel the running and the queued jobs, end the worker after the running step."""
        with self._cv:
            self._stopping = True
            for job in (self._running, *self._queue):
                if job is not None:
                    job.cancel.set()
            self._cv.notify_all()

    def join(self, timeout: float | None = None) -> None:
        if self._thread.is_alive():
            self._thread.join(timeout)

    # ------------------------------------------------------------------
    # The worker
    # ------------------------------------------------------------------

    def _run(self) -> None:
        t0 = time.perf_counter()
        try:
            parts = self.pipe.load().load_times
        except Exception as e:  # (any failure of the load: reported, the server exits)
            log.exception("loading the pipeline failed")
            self.error = f"{type(e).__name__}: {e}"
            if self._on_exit is not None:
                self._on_exit()
            return
        log.info("%s (%s): loaded in %.1f s%s%s", self.name, self.pipe.name, time.perf_counter() - t0,
                 f" ({', '.join(f'{k} {v:.1f} s' for k, v in parts.items())})" if parts else "", memory_note())
        self._ready.set()
        if self._on_ready is not None:
            self._on_ready()
        while True:
            with self._cv:
                while not self._queue and not self._stopping:
                    self._cv.wait()
                if not self._queue:
                    return
                job = self._running = self._queue.popleft()
            try:
                job.future.set_result(self._generate(job))
            except Cancelled as e:
                log.info("an image request was cancelled")
                job.future.set_exception(e)
            except Exception as e:  # (the request's error)
                log.exception("generating an image failed")
                job.future.set_exception(e)
            finally:
                self.progress = Progress()
                with self._cv:
                    self._running = None

    def _generate(self, job: ImageJob) -> list[Picture]:
        pictures, started = [], time.perf_counter()
        for k, seed in enumerate(job.seeds):
            if job.cancel.is_set():
                raise Cancelled
            self.progress = Progress(job, k, 0, job.options.get("steps", 0), started)
            t0 = time.perf_counter()
            progress = functools.partial(self._step, job=job, image=k, started=started)
            out = self.pipe.txt2img(job.prompt, seed=seed, progress=progress, **job.options)
            pictures.append(self._picture(job.prompt, out))
            log.info("image %d of %d: %dx%d, %d steps, seed %d in %.2f s", k + 1, len(job.seeds), out.params["width"],
                     out.params["height"], out.steps, out.seed, time.perf_counter() - t0)
        return pictures

    def _step(self, step: int, steps: int, *, job: ImageJob, image: int, started: float) -> None:
        """``txt2img``'s ``progress``: a step of image ``image`` is done."""
        self.progress = Progress(job, image, step, steps, started)
        if job.cancel.is_set():
            raise Cancelled

    def _picture(self, prompt: str, out: Txt2Img) -> Picture:
        used, total = out.tokens[0]
        if total > used:
            log.warning("the prompt has %d tokens: the text encoder reads its first %d", total, used)
        encoder = None if self.text_encoder is None else os.path.basename(self.text_encoder)
        text = infotext(out, prompt=prompt, model=self.name, index=0, text_encoder=encoder, lora=self.lora)
        return Picture(encode_png(out.images[0], text={"parameters": text}), text, out.seed, out.params)
