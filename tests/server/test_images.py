"""artlite-server with an image model (``server.image_api``, ``server.image_engine``; no NPU): both APIs' fields reach
the pipeline's ``txt2img``, the PNGs and their parameters are the pipeline's own run's, the requests refused before they
are queued, progress, a client that goes away, the shutdown, the other routes, a chat model's server's refusals of the
image routes, and ``main``'s path for a diffusers directory. The pipeline is MOSS-Image on a tiny random DiT with a
stand-in text encoder and decoder (``test_cli``), and for what takes time a pipeline whose steps the test holds."""

import base64
import collections
import contextlib
import functools
import io
import json
import os
import signal
import socket
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import numpy as np
import openai
import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

from artlite.model_config import sd15_dir
from models import Txt2Img, is_diffusers
from models.infotext import infotext
from models.moss_image import pipeline as moss
from models.moss_image.dit import MAX_PIXELS, check_forward
from models.sd15 import pipeline as sd
from models.server.image_api import create_image_app
from models.server.image_engine import ImageEngine
from models.server.main import main
from models.server.settings import ImageOptions

from ..moss_image import ref
from ..moss_image.test_pipeline import TEXT_DIM, tiny_dir
from ..test_cli import Text
from .fakes import client_of

ENGINES: list[ImageEngine] = []


@pytest.fixture(autouse=True)
def _stop_image_engines() -> Iterator[None]:
    yield
    while ENGINES:
        e = ENGINES.pop()
        e.stop()
        e.join(5)


class SlowPipe:
    """A pipeline of 16 x 16 images of its seed's value whose step ``hold`` waits for ``release``, each step taking
    ``delay`` seconds; ``calls``: each run's arguments, ``steps``: the steps run."""

    name = "Slow <pipe>"
    samplers = ("euler",)

    def __init__(self, *, delay: float = 0.0, hold: int = 0, load: Callable[[], None] = lambda: None) -> None:
        self.delay, self.hold, self.on_load = delay, hold, load
        self.held, self.release = threading.Event(), threading.Event()
        self.calls: list[dict] = []
        self.steps = 0

    def load(self) -> object:
        self.on_load()
        return types.SimpleNamespace(load_times={"net": 0.0})

    def check_request(self, *, steps: int = 4, seed: int = 0) -> None:
        if not -1 <= seed < 2**64 or steps < 1:
            raise ValueError(f"seed {seed}, {steps} steps")

    def txt2img(self, prompt: str, *, negative_prompt: str = "", width: int = 16, height: int = 16, steps: int = 4,
                cfg_scale: float = 1.0, sampler: str = "euler", seed: int = 0,
                progress: Callable[[int, int], None] | None = None) -> Txt2Img:
        self.calls.append({"prompt": prompt, "steps": steps, "seed": seed, "width": width, "height": height})
        if prompt == "too long":
            raise ValueError("too many tokens")
        for i in range(steps):
            time.sleep(self.delay)
            self.steps += 1
            if i + 1 == self.hold:
                self.held.set()
                assert self.release.wait(10)
            if progress is not None:
                progress(i + 1, steps)
        params = {"width": width, "height": height, "steps": steps, "sampler": sampler, "cfg_scale": cfg_scale,
                  "seed": seed, "negative_prompt": negative_prompt}
        return Txt2Img(images=[np.full((height, width, 3), seed % 256, np.uint8)], latents=np.zeros(1), seed=seed,
                       steps=steps, tokens=[(1, 1)], params=params, t_text=0.0, t_first=0.0, t_steps=0.0, t_vae=0.0)


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, list[dict]]:
    """A tiny MOSS-Image directory whose ``load`` takes the tiny DiT's backend, and each ``txt2img`` call's prompt and
    options."""
    model = ref.Memo(ref.tiny_transformer(text_dim=TEXT_DIM))
    path = tiny_dir(tmp_path, model.transformer)
    calls: list[dict] = []
    txt2img = moss.MossImage.txt2img

    def load(self: moss.MossImage) -> moss.Backend:
        if self.backend is None:
            b, text = ref.backend(model), Text()
            self.backend = moss.Backend(text_encoder=text, length=text.length, transformer=b.transformer,
                                        decoder=b.decoder)
        return self.backend

    @functools.wraps(txt2img)
    def recorded(self: moss.MossImage, prompt: str, **kw: object) -> Txt2Img:
        calls.append({"prompt": prompt} | {k: v for k, v in kw.items() if k != "progress"})
        return txt2img(self, prompt, **kw)
    monkeypatch.setattr(moss.MossImage, "load", load)
    monkeypatch.setattr(moss.MossImage, "txt2img", recorded)
    return path, calls


def start(pipe: object, **options: object) -> tuple[ImageEngine, object]:
    """A started engine of ``pipe`` and its app (``options``: ``ImageOptions``'), once it is loaded."""
    opts = ImageOptions(**{"alias": "img", "path": "/models/org/img"} | options)
    engine = ImageEngine(pipe, name=opts.alias)
    ENGINES.append(engine)
    engine.start()
    assert engine._ready.wait(30)
    return engine, create_image_app(engine, opts)


@contextlib.contextmanager
def serve(pipe: object, **options: object) -> Iterator[tuple[ImageEngine, TestClient]]:
    engine, app = start(pipe, **options)
    with TestClient(app) as client:
        yield engine, client


def png(data: str) -> tuple[np.ndarray, str]:
    """A base64 PNG's pixels and ``parameters`` text."""
    with Image.open(io.BytesIO(base64.b64decode(data))) as im:
        return np.asarray(im.convert("RGB")), im.text["parameters"]


def direct(path: str, prompt: str, call: dict) -> Txt2Img:
    """The pipeline's own run of a recorded call."""
    return moss.MossImage(path).txt2img(prompt, **{k: v for k, v in call.items() if k != "prompt"})


OPTIONS = {"negative_prompt": "blurry", "steps": 3, "cfg_scale": 4.5, "shift": 2.5, "uncond_skip_layers": [3, 22],
           "slg_layers": [5], "slg_scale": 1.5, "slg_start": 0.25, "slg_stop": 0.75, "cfg_reuse": 2}


def test_openai(tiny: tuple[str, list[dict]]) -> None:
    """Every option reaches txt2img by its name, image k with seed + k; the PNGs and their parameters are those runs';
    fields that nothing reads are ignored."""
    path, calls = tiny
    with serve(moss.MossImage(path)) as (_engine, client):
        r = client.post("/v1/images/generations", json={
            "prompt": "a red fox", "size": "64x48", "seed": 7, "n": 2, "sampler": "Euler", "quality": "hd",
            "user": "u", "model": "other", "response_format": "b64_json", "output_format": "png", **OPTIONS})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["size"] == "64x48" and body["output_format"] == "png" and body["created"] > 0
    want = {"prompt": "a red fox", "width": 64, "height": 48, "sampler": "euler", **OPTIONS}
    assert calls == [want | {"seed": 7}, want | {"seed": 8}]
    for k, item in enumerate(body["data"]):
        pixels, text = png(item["b64_json"])
        out = direct(path, "a red fox", want | {"seed": 7 + k})
        assert np.array_equal(pixels, out.images[0])
        assert text == infotext(out, prompt="a red fox", model="img", index=0)
        assert f"Seed: {7 + k}, Size: 64x48, Model: img, Shift: 2.5" in text and "Batch" not in text
    assert not np.array_equal(png(body["data"][0]["b64_json"])[0], png(body["data"][1]["b64_json"])[0])


def test_sdapi(tiny: tuple[str, list[dict]]) -> None:
    """AUTOMATIC1111's fields reach txt2img; batch_size x n_iter images of consecutive seeds; ``info`` is A1111's JSON
    string, ``parameters`` the request; -1 draws a seed."""
    path, calls = tiny
    request = {"prompt": "a red fox", "width": 32, "height": 48, "seed": 40, "batch_size": 2, "n_iter": 2,
               "sampler_name": "Euler", "scheduler": "Automatic", "enable_hr": False, "restore_faces": False,
               "subseed_strength": 0, "save_images": False, "override_settings": {"sd_model_checkpoint": "img"},
               **OPTIONS}
    with serve(moss.MossImage(path), build_info="Artlite test") as (_engine, client):
        r = client.post("/sdapi/v1/txt2img", json=request)
        assert r.status_code == 200, r.text
        drawn = client.post("/sdapi/v1/txt2img", json={"prompt": "x", "width": 32, "height": 32, "steps": 2,
                                                       "seed": -1, "batch_size": 2, "sampler_index": "k_euler"})
    body = r.json()
    want = {"prompt": "a red fox", "width": 32, "height": 48, "sampler": "euler", **OPTIONS}
    assert calls[:4] == [want | {"seed": 40 + k} for k in range(4)]
    info = json.loads(body["info"])
    images = [png(data) for data in body["images"]]
    assert [text for _, text in images] == info["infotexts"]
    assert np.array_equal(images[3][0], direct(path, "a red fox", want | {"seed": 43}).images[0])
    assert (info["seed"], info["all_seeds"], info["batch_size"]) == (40, [40, 41, 42, 43], 2)
    assert (info["width"], info["height"], info["steps"], info["cfg_scale"], info["sampler_name"]) == \
        (32, 48, 3, 4.5, "Euler")
    assert info["all_prompts"] == ["a red fox"] * 4 and info["negative_prompt"] == "blurry"
    assert info["sd_model_name"] == "img" and info["version"] == "Artlite test"
    assert body["parameters"] == request
    seeds = json.loads(drawn.json()["info"])["all_seeds"]
    assert seeds[1] == seeds[0] + 1 and 0 <= seeds[0] < 2**32
    assert f"Seed: {seeds[1]}," in png(drawn.json()["images"][1])[1]


def test_defaults() -> None:
    """A request without options takes the pipeline's defaults, and the server's --seed."""
    pipe = SlowPipe()
    with serve(pipe, seed=5) as (_engine, client):
        assert client.post("/v1/images/generations", json={"prompt": "a", "size": "auto"}).status_code == 200
        assert client.post("/sdapi/v1/txt2img", json={"scheduler": "normal"}).status_code == 200
    assert pipe.calls == [{"prompt": "a", "steps": 4, "seed": 5, "width": 16, "height": 16},
                          {"prompt": "", "steps": 4, "seed": 5, "width": 16, "height": 16}]


OPENAI, SDAPI = "/v1/images/generations", "/sdapi/v1/txt2img"


@pytest.mark.parametrize(("route", "fields", "message"), [
    (OPENAI, {"size": "520x512"}, "multiples of 16"),
    (OPENAI, {"size": "2064x2064"}, f"at most {MAX_PIXELS} pixels"),
    (OPENAI, {"size": "large"}, "WIDTHxHEIGHT"),
    (OPENAI, {"response_format": "url"}, "b64_json only"),
    (OPENAI, {"output_format": "jpeg"}, "png only"),
    (OPENAI, {"stream": True}, "stream is not supported"),
    (OPENAI, {"n": 11}, "n:"),
    (OPENAI, {"prompt": ""}, "prompt:"),
    (OPENAI, {"sampler": "euler_a"}, "runs the official Euler sampler only"),
    (OPENAI, {"steps": 0}, "positive"),
    (OPENAI, {"steps": 1001}, "1000 at most"),
    (OPENAI, {"seed": -2}, "seed -2"),
    (OPENAI, {"seed": 2**64 - 1, "n": 2}, f"seed {2**64}"),
    (OPENAI, {"uncond_skip_layers": [24]}, "uncond_skip_layers"),
    (SDAPI, {"sampler_name": "DPM++ 2M"}, "runs the official Euler sampler only"),
    (SDAPI, {"width": 520}, "multiples of 16"),
    (SDAPI, {"width": "wide"}, "width:"),
    (SDAPI, {"batch_size": 20, "n_iter": 6}, "100 at most"),
    (SDAPI, {"enable_hr": True}, "no hires fix"),
    (SDAPI, {"tiling": True}, "not supported"),
    (SDAPI, {"subseed_strength": 0.5}, "variation seeds"),
    (SDAPI, {"script_name": "x/y/z plot"}, "no scripts"),
    (SDAPI, {"scheduler": "Karras"}, "own schedule only"),
    (SDAPI, {"override_settings": {"sd_model_checkpoint": "sdxl"}}, "serves 'img' only"),
])
def test_refusals(tiny: tuple[str, list[dict]], route: str, fields: dict, message: str) -> None:
    """400 in the API's error shape before anything is queued (the NPU's limits too: the backend's ``check``)."""
    path, calls = tiny
    pipe = moss.MossImage(path)
    pipe.load().check = check_forward
    with serve(pipe) as (_engine, client):
        r = client.post(route, json={"prompt": "a cat", **fields})
    assert r.status_code == 400, r.text
    body = r.json()
    assert message in (body["detail"] if route == SDAPI else body["error"]["message"]), body
    if route == SDAPI:
        assert set(body) == {"error", "detail", "body", "errors"}
    else:
        assert body["error"]["type"] == "invalid_request_error"
    assert not calls


def test_errors_while_running() -> None:
    """What the pipeline refuses while it runs is a 400, another failure a 500; the next request runs."""
    pipe = SlowPipe()
    with serve(pipe) as (_engine, client):
        r = client.post("/v1/images/generations", json={"prompt": "too long"})
        assert r.status_code == 400 and r.json()["error"]["message"] == "too many tokens"
        r = client.post("/v1/images/generations", json={"prompt": "a", "shift": 2})
        assert r.status_code == 400 and r.json()["error"]["message"] == "Slow <pipe> has no option shift"
        txt2img = pipe.txt2img

        @functools.wraps(txt2img)
        def broken(*args: object, **kw: object) -> Txt2Img:
            raise RuntimeError("NPU gone")

        pipe.txt2img = broken
        r = TestClient(client.app, raise_server_exceptions=False).post("/sdapi/v1/txt2img", json={"prompt": "a"})
        assert r.status_code == 500 and r.json()["detail"] == "RuntimeError: NPU gone"
        pipe.txt2img = txt2img
        assert client.post("/v1/images/generations", json={"prompt": "a"}).status_code == 200


def test_progress() -> None:
    """/sdapi/v1/progress: the running request's image and step, idle before and after."""
    pipe = SlowPipe(hold=2)
    with serve(pipe) as (_engine, client):
        idle = client.get("/sdapi/v1/progress").json()
        assert idle["progress"] == 0 and idle["eta_relative"] == 0 and idle["state"]["job_count"] == 0
        out: list[httpx.Response] = []
        t = threading.Thread(target=lambda: out.append(client.post("/sdapi/v1/txt2img",
                                                                 json={"prompt": "a", "n_iter": 2})))
        t.start()
        assert pipe.held.wait(10)
        at = client.get("/sdapi/v1/progress").json()
        state = at["state"]
        assert (state["job"], state["job_count"], state["job_no"], state["sampling_step"], state["sampling_steps"]) == \
            ("txt2img", 2, 0, 1, 4)  # (the step held is not reported yet)
        assert at["progress"] == 0.125 and at["eta_relative"] > 0 and not state["interrupted"]
        pipe.release.set()
        t.join(10)
        assert out[0].status_code == 200 and len(out[0].json()["images"]) == 2
        assert client.get("/sdapi/v1/progress").json() == idle


@contextlib.contextmanager
def live(app: object) -> Iterator[str]:
    """``app`` under uvicorn on a free port: its URL."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    try:
        while not server.started:
            time.sleep(0.01)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(10)


def test_sd15() -> None:
    """Stable Diffusion 1.5 (networks that return zeros): its samplers by AUTOMATIC1111's names, its refusals."""
    path = sd15_dir()
    if not is_diffusers(path):
        pytest.skip(f"{path}: not present")
    pipe = sd.StableDiffusion(path)
    pipe.backend = sd.Backend(text_encoder=lambda ids: np.zeros((2, 77, 768), np.float32),
                              unet=lambda x, t, context: np.zeros_like(x),
                              vae=lambda z: np.zeros((1, 3, 512, 512), np.float32))
    with serve(pipe, alias="sd") as (_engine, client):
        r = client.post("/sdapi/v1/txt2img", json={"prompt": "a cat", "sampler_name": "DDIM", "steps": 2, "seed": 1,
                                                   "batch_size": 2})
        assert r.status_code == 200, r.text
        text = png(r.json()["images"][1])[1]
        assert "Steps: 2, Sampler: DDIM, CFG scale: 7, Seed: 2, Size: 512x512, Model: sd" in text
        assert [s["name"] for s in client.get("/sdapi/v1/samplers").json()] == ["Euler a", "Euler", "DDIM"]
        for fields, message in (({"size": "1024x1024"}, "only 512x512"), ({"shift": 2}, "has no option shift")):
            r = client.post("/v1/images/generations", json={"prompt": "a", **fields})
            assert r.status_code == 400 and message in r.json()["error"]["message"]


def test_openai_client() -> None:
    """The openai package's ``images.generate``, its extra body the pipeline's options."""
    pipe = SlowPipe()
    _engine, app = start(pipe, api_keys=frozenset({"k"}))
    with live(app) as url, openai.OpenAI(base_url=f"{url}/v1", api_key="k") as client:
        r = client.images.generate(prompt="a fox", size="16x16", n=2, extra_body={"seed": 3, "steps": 2})
        with pytest.raises(openai.BadRequestError, match="b64_json only"):
            client.images.generate(prompt="a fox", response_format="url")
    assert [png(image.b64_json)[0][0, 0, 0] for image in r.data] == [3, 4]
    assert [c["steps"] for c in pipe.calls] == [2, 2]


def test_disconnect() -> None:
    """A client that goes away cancels its request between steps; the next one runs."""
    pipe = SlowPipe(delay=0.05)
    engine, app = start(pipe)
    with live(app) as url:
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(f"{url}/sdapi/v1/txt2img", json={"prompt": "a", "steps": 1000}, timeout=0.3)
        t0 = time.perf_counter()
        while engine.progress.job is not None and time.perf_counter() - t0 < 5:
            time.sleep(0.01)
        assert engine.progress.job is None and pipe.steps < 100
        r = httpx.post(f"{url}/sdapi/v1/txt2img", json={"prompt": "b"}, timeout=10)
        assert r.status_code == 200 and len(r.json()["images"]) == 1


def test_shutdown() -> None:
    """The shutdown cancels the running and the queued requests (503), and takes no more."""
    pipe = SlowPipe(hold=1)
    engine, app = start(pipe)
    with TestClient(app) as client:
        out: list[httpx.Response] = []

        def post() -> None:
            out.append(client.post("/v1/images/generations", json={"prompt": "a"}))

        threads = [threading.Thread(target=post) for _ in range(2)]
        threads[0].start()
        assert pipe.held.wait(10)
        threads[1].start()
        t0 = time.perf_counter()
        while not engine._queue and time.perf_counter() - t0 < 5:
            time.sleep(0.01)
        engine.stop()
        pipe.release.set()
        for t in threads:
            t.join(10)
        engine.join(10)
        assert [r.status_code for r in out] == [503, 503] and len(pipe.calls) == 1 and pipe.steps == 1
        assert out[0].json()["error"]["message"] == "the request was cancelled"
        r = client.post("/v1/images/generations", json={"prompt": "a"})
        assert r.status_code == 503 and "shutting down" in r.json()["error"]["message"]


def test_shutdown_while_submitting() -> None:
    """The shutdown's signal handler runs in the thread that submits, also within ``submit``: that request ends too."""
    pipe = SlowPipe()
    engine, app = start(pipe)

    class Queue(collections.deque):
        def append(self, job: object) -> None:
            engine.stop()
            super().append(job)

    engine._queue = Queue()
    with TestClient(app) as client:
        assert client.post("/v1/images/generations", json={"prompt": "a"}).status_code == 503 and not pipe.calls


def test_loading() -> None:
    """503 until the pipeline is loaded; a failed load is reported (the server exits)."""
    release = threading.Event()
    pipe = SlowPipe(load=lambda: release.wait(10))
    engine = ImageEngine(pipe, name="img")
    ENGINES.append(engine)
    engine.start()
    with TestClient(create_image_app(engine, ImageOptions(alias="img", path="/x/img"))) as client:
        assert client.get("/health").status_code == 503
        r = client.post("/v1/images/generations", json={"prompt": "a"})
        assert r.status_code == 503 and r.json()["error"]["message"] == "Loading model"
        assert client.get("/sdapi/v1/options").json()["detail"] == "Loading model"
        assert client.get("/v1/models").status_code == 200
        release.set()
        assert engine._ready.wait(10) and client.get("/health").json() == {"status": "ok"}
    exited = threading.Event()

    def fail() -> None:
        raise OSError("no weights")

    engine = ImageEngine(SlowPipe(load=fail), name="img", on_exit=exited.set)
    ENGINES.append(engine)
    engine.start()
    assert exited.wait(10) and engine.error == "OSError: no weights" and not engine.ready


def test_routes() -> None:
    """The model's lists and settings, the page at / (escaped), the chat routes' refusals and the API keys."""
    with serve(SlowPipe(), alias="<img>", path="/models/org/img", api_keys=frozenset({"k"})) as (_engine, client):
        assert client.get("/health").status_code == 200
        page = client.get("/").text
        assert "&lt;img&gt; (Slow &lt;pipe&gt;)" in page and "<img>" not in page and "/sdapi/v1/txt2img" in page
        assert client.get("/v1/models").status_code == 401 and client.get("/sdapi/v1/sd-models").status_code == 401
        client.headers["Authorization"] = "Bearer k"
        model = client.get("/v1/models").json()["data"][0]
        assert model["id"] == "<img>" and model["architecture"]["output_modalities"] == ["image"]
        assert client.get("/sdapi/v1/sd-models").json()[0] == {
            "title": "<img>", "model_name": "<img>", "hash": None, "sha256": None, "filename": "/models/org/img",
            "config": None}
        assert client.get("/sdapi/v1/samplers").json() == [{"name": "Euler", "aliases": ["euler"], "options": {}}]
        assert client.get("/sdapi/v1/schedulers").json() == [{"name": "automatic", "label": "Automatic"}]
        assert client.get("/sdapi/v1/options").json()["sd_model_checkpoint"] == "<img>"
        for name in ("<img>", "img"):  # (the alias, the directory's name)
            r = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": name, "CLIP_stop_at_last_layers": 2})
            assert r.status_code == 200 and r.json() is None
        r = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": "sdxl"})
        assert r.status_code == 400 and "serves '<img>' only" in r.json()["detail"]
        props = client.get("/props").json()
        assert props["model_alias"] == "<img>"
        assert props["default_generation_settings"] == {"negative_prompt": "", "width": 16, "height": 16, "steps": 4,
                                                        "cfg_scale": 1.0, "sampler": "euler", "seed": -1}
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 501 and "generates images (Slow <pipe>)" in r.json()["error"]["message"]
        assert client.post("/v1/messages", json={}).json()["type"] == "error"
        for path in ("/completion", "/v1/completions", "/v1/responses", "/v1/embeddings", "/tokenize", "/slots"):
            assert client.post(path, json={}).status_code == 501, path


def test_sdapi_basic_auth() -> None:
    """AUTOMATIC1111's clients' HTTP Basic: on the /sdapi/ routes alone, a key as the credentials or as the password."""

    def basic(credentials: str) -> dict[str, str]:
        return {"Authorization": "Basic " + base64.b64encode(credentials.encode()).decode("ascii")}

    with serve(SlowPipe(), api_keys=frozenset({"k"})) as (_engine, client):
        for credentials in ("k", "user:k"):
            r = client.post("/sdapi/v1/txt2img", json={"prompt": "a"}, headers=basic(credentials))
            assert r.status_code == 200, r.text
        for headers in (basic("x"), basic("k:x"), basic(""), {"Authorization": "Basic k!"}):
            assert client.get("/sdapi/v1/options", headers=headers).status_code == 401, headers
        assert client.get("/sdapi/v1/options", headers={"Authorization": "Bearer k"}).status_code == 200
        assert client.get("/v1/models", headers=basic("k")).status_code == 401


def test_chat_server_refuses_images() -> None:
    with client_of() as (_model, _npu, _engine, client):
        r = client.post("/v1/images/generations", json={"prompt": "a"})
        assert r.status_code == 501 and "does not generate images" in r.json()["error"]["message"]
        for method, path in (("POST", "/sdapi/v1/txt2img"), ("GET", "/sdapi/v1/progress"),
                             ("GET", "/sdapi/v1/sd-models"), ("GET", "/sdapi/v1/schedulers"),
                             ("GET", "/sdapi/v1/options")):
            r = client.request(method, path)
            assert r.status_code == 501 and "does not generate images" in r.json()["detail"], path


@pytest.mark.parametrize(("args", "message"), [
    (["-c", "4096", "--temp", "0"], "--ctx-size, --temp: not options of an image model's server"),
    (["-np", "2"], "--parallel: not options"),
    (["--path", "x"], "--path: not options"),
    (["--text-encoder", "none.gguf"], "none.gguf: no such file"),
    (["--seed", "-2"], "--seed: -1 (random) or a seed"),
])
def test_main_refusals(tiny: tuple[str, list[dict]], args: list[str], message: str) -> None:
    """A diffusers directory takes the image server's options only."""
    with pytest.raises(SystemExit) as e:
        main(["-m", tiny[0], *args], report=lambda m: None)
    assert message in str(e.value.code)


@pytest.mark.parametrize("option", ["--text-encoder", "--lora"])
def test_main_image_options_need_images(tmp_path: Path, option: str) -> None:
    with pytest.raises(SystemExit) as e:
        main(["-m", str(tmp_path / "m.gguf"), option, "x.gguf"], report=lambda m: None)
    assert f"{option} is an image model's option" in str(e.value.code)


def test_main(tiny: tuple[str, list[dict]], monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` serves a diffusers directory: a router's child reports its port and readiness, serves, and ends with its
    stdin; the model's id is the directory's name."""
    path, calls = tiny
    read, write = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(read))
    reports: list[dict] = []
    replies: list[object] = []
    client: list[threading.Thread] = []

    def request() -> None:
        url = f"http://127.0.0.1:{reports[0]['port']}"
        try:
            replies.append(httpx.get(f"{url}/v1/models", timeout=30).json()["data"][0]["id"])
            replies.append(httpx.post(f"{url}/v1/images/generations", timeout=60,
                                      json={"prompt": "a", "size": "32x32", "steps": 2}).status_code)
        finally:
            os.close(write)

    def report(message: dict) -> None:
        reports.append(message)
        if "ready" in message:
            client.append(threading.Thread(target=request))
            client[0].start()

    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        main(["-m", path, "--port", "0"], report=report)
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
    client[0].join(10)
    assert reports[1] == {"ready": {"name": "MOSS-Image", "n_ctx": 0, "describe": "image model"}}
    assert replies == [os.path.basename(path), 200] and calls[0]["width"] == 32
