"""MOSS-Image's pipeline (``models.moss_image.pipeline``): the registration in ``models.PIPELINES``, the request's
sizes, and ``MossImage.txt2img``'s glue around the three networks — a fake backend's, since the real one's is a 5.3 GB
text encoder and a 4.98 GiB DiT on the NPU (the slow gates: tests/moss_image/test_dit.py).

Also the CLI's request (``models.cli``): an option left out is the pipeline's own default (MOSS-Image's 8 steps / 3.0,
Stable Diffusion's 20 / 7.0), and the backend's one image a process (``MossBackend``'s released 9B encoder)."""

import inspect
import io
import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from artlite.model_config import moss_image_dir
from models import PIPELINES, cli, pipeline_class
from models.moss_image import moss_pipeline
from models.moss_image import pipeline as PP
from models.sd15.pipeline import StableDiffusion, Txt2Img


def _model_dir() -> str:
    path = moss_image_dir()
    if not os.path.isfile(os.path.join(path, "model_index.json")):
        pytest.skip(f"{path}: the checkpoint is absent")
    return path


def _checkpoint_dir(tmp_path: Path) -> str:
    """A directory ``check_pipeline`` accepts (the class, the DiT's shapes, the shift-5 Euler; no weights)."""
    path = tmp_path / "MOSS-Image-SFT"
    for sub in ("transformer", "vae", "scheduler"):
        (path / sub).mkdir(parents=True)
    (path / "model_index.json").write_text(json.dumps({"_class_name": "MOSSImagePipeline"}))
    (path / "transformer" / "config.json").write_text(
        json.dumps({"dim": 3072, "num_layers": 42, "text_dim": 4096, "latent_channels": 128}))
    (path / "scheduler" / "scheduler_config.json").write_text(json.dumps({"shift": 5.0}))
    return str(path)


class Backend:
    """The three networks without the NPU: fixed rows, zero latents, a gradient image in [0, 1]."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def encode(self, prompt: str, negative_prompt: str) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append(("encode", prompt, negative_prompt))
        return np.zeros((3, 4096), np.float32), np.ones((1, 4096), np.float32)

    def sample(self, positive: np.ndarray, negative: np.ndarray, *, steps: int, guidance: float, seed: int,
               width: int, height: int, progress: Callable[[int, int], None] | None = None) -> tuple[np.ndarray, float]:
        self.calls.append(("sample", steps, guidance, seed, width, height))
        if progress is not None:
            for i in range(steps):
                progress(i + 1, steps)
        return np.zeros((1, 128, height // 16, width // 16), np.float32), 0.5

    def decode(self, latents: np.ndarray, *, width: int, height: int) -> np.ndarray:
        self.calls.append(("decode", width, height))
        x, y = np.meshgrid(np.linspace(0, 1, width, dtype=np.float32), np.linspace(0, 1, height, dtype=np.float32))
        return np.stack([x, y, np.full_like(x, 0.5)])[np.newaxis]


class FakeEncoder:
    """The 9B text encoder without the NPU (``MossBackend``'s ``TextEncoder9B``): fixed rows, the calls and releases
    counted."""

    def __init__(self, path: str) -> None:
        self.path, self.calls, self.released = path, 0, 0

    def __call__(self, prompt: str, negative_prompt: str) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        return np.zeros((3, 4096), np.float32), np.ones((1, 4096), np.float32)

    def release(self) -> None:
        self.released += 1


def _stub_pipeline(record: list[tuple[str, dict[str, object]]]) -> type:
    """``moss_pipeline.ImagePipeline`` without the DiT: the constructor's arguments and the loop's four calls."""

    class StubPipeline:
        tokens, video, parts = 2, 1, (1,)

        def __init__(self, path: str, **kwargs: object) -> None:
            record.append((path, kwargs))

        def preload_bytes(self) -> int:
            return 0

        def sample(self, positive: np.ndarray, negative: np.ndarray, *, seed: int,
                   progress: Callable[[int, int], None] | None = None) -> tuple[np.ndarray, dict[str, float]]:
            self.seed = seed
            return np.zeros((1, 128, 32, 32), np.float32), {"sampling": 0.0}

        def release_dit(self) -> None:
            pass

        def load_vae(self) -> None:
            pass

        def decode(self, latents: np.ndarray) -> np.ndarray:
            return np.zeros((1, 3, 8, 8), np.float32)

    return StubPipeline


def test_the_pipeline_is_registered() -> None:
    assert PIPELINES["MOSSImagePipeline"] == ("models.moss_image.pipeline", "MossImage")
    assert pipeline_class(_model_dir()) is PP.MossImage


def test_the_request_is_a_512_or_1024_square() -> None:
    assert PP.MossImage.sizes == (512, 1024)
    PP.MossImage.check_request(width=512, height=512, steps=1)
    PP.MossImage.check_request(width=1024, height=1024, steps=50)
    for width, height in ((768, 768), (512, 1024)):
        with pytest.raises(ValueError, match="only square"):
            PP.MossImage.check_request(width=width, height=height, steps=8)
    with pytest.raises(ValueError, match="at least one"):
        PP.MossImage.check_request(width=512, height=512, steps=0)


@pytest.mark.parametrize("cls, steps, cfg_scale, sampler", [
    (PP.MossImage, 8, 3.0, "euler"),
    (StableDiffusion, 20, 7.0, "euler_a"),
])
def test_the_defaults_are_the_pipelines_own(cls: type, steps: int, cfg_scale: float, sampler: str) -> None:
    """The class attributes the CLI resolves an unset option to are ``txt2img``'s signature defaults."""
    params = inspect.signature(cls.txt2img).parameters
    assert (cls.default_steps, cls.default_cfg_scale, cls.default_sampler) == (steps, cfg_scale, sampler)
    assert params["steps"].default == steps
    assert params["cfg_scale"].default == cfg_scale
    assert params["sampler"].default == sampler


def test_the_help_names_the_pipelines_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--steps`` / ``--cfg-scale`` / ``--sampler`` are unset by default, and the help says what each then is."""
    monkeypatch.setenv("COLUMNS", "200")  # (the formatter wraps to the terminal's width, hyphenating "MOSS-Image")
    text = " ".join(cli.arg_parser().format_help().split())
    assert "8 for MOSS-Image, 20 for Stable Diffusion 1.5" in text
    assert "3.0 for MOSS-Image, 7.0 for Stable Diffusion 1.5" in text
    assert "euler_a for Stable Diffusion 1.5" in text
    assert "--text-model" not in text


def test_the_cli_leaves_an_unset_option_to_the_pipeline(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """No ``--steps`` / ``--cfg-scale`` / ``--sampler`` on the command line: ``txt2img`` is not given them (the model's
    own defaults run), while the CLI's report and its early refusal name the resolved values."""
    seen: dict[str, dict[str, object]] = {}

    class Cls:
        default_steps, default_cfg_scale, default_sampler = 8, 3.0, "euler"

        @staticmethod
        def check_request(**kwargs: object) -> None:
            seen["request"] = kwargs

    class Pipe:
        name = "a stub pipeline"

        def txt2img(self, prompt: str, **kwargs: object) -> Txt2Img:
            seen["txt2img"] = kwargs
            return Txt2Img(pixels=np.zeros((4, 4, 3), np.uint8), latents=np.zeros((1, 1, 1, 1), np.float32),
                           t_text=0.1, t_steps=0.0, t_vae=0.2)

    monkeypatch.setattr(cli, "pipeline_class", lambda path: Cls)
    monkeypatch.setattr(cli, "open_pipeline", lambda path: Pipe())

    def run(argv: list[str], output: Path) -> None:
        seen.clear()
        args = cli.arg_parser().parse_args(["-m", str(tmp_path), "-p", "a red apple", "-o", str(output), *argv])
        cli.generate_image(args)
        assert output.is_file()

    args = cli.arg_parser().parse_args(["-m", str(tmp_path), "-p", "a red apple"])  # (the parser's own defaults)
    assert (args.steps, args.cfg_scale, args.sampler) == (None, None, None)

    run([], tmp_path / "default.png")
    assert seen["request"] == {"width": 512, "height": 512, "steps": 8}
    assert not {"steps", "cfg_scale", "sampler"} & set(seen["txt2img"])
    err = capsys.readouterr().err
    assert "8 steps (euler, cfg scale 3)" in err and "0.00 s per step" in err

    run(["--steps", "2", "--cfg-scale", "4.5", "--sampler", "euler"], tmp_path / "given.png")
    assert seen["request"] == {"width": 512, "height": 512, "steps": 2}
    assert (seen["txt2img"]["steps"], seen["txt2img"]["cfg_scale"], seen["txt2img"]["sampler"]) == (2, 4.5, "euler")
    assert "2 steps (euler, cfg scale 4.5)" in capsys.readouterr().err


def test_txt2img_is_the_three_networks_and_the_png() -> None:
    backend, steps = Backend(), []
    sd = PP.MossImage(_model_dir(), backend=backend)
    out = sd.txt2img("a red apple", negative_prompt="", steps=2, cfg_scale=3.0, sampler="euler", seed=42, width=512,
                     height=512, progress=lambda step, n: steps.append((step, n)))
    assert steps == [(1, 2), (2, 2)]
    assert backend.calls == [("encode", "a red apple", ""), ("sample", 2, 3.0, 42, 512, 512), ("decode", 512, 512)]
    assert out.pixels.shape == (512, 512, 3) and out.pixels.dtype == np.uint8
    assert out.pixels.min() == 0 and out.pixels.max() == 255
    assert out.latents.shape == (1, 128, 32, 32)
    assert out.png == PP.png(out.pixels)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(out.png))), out.pixels)
    assert out.t_steps == 0.5 and out.t_text >= 0 and out.t_vae >= 0


def test_txt2img_without_steps_is_the_pipelines_eight_and_three() -> None:
    """``txt2img``'s own defaults: 8 steps at guidance 3.0 (the card's few-step run), 20 / 7.0 for SD's."""
    backend = Backend()
    PP.MossImage(_model_dir(), backend=backend).txt2img("a red apple", width=512, height=512)
    assert backend.calls[1] == ("sample", 8, 3.0, 42, 512, 512)


def test_one_image_a_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``MossBackend.encode`` releases the 9B encoder, and a second request (a second ``txt2img``'s first step) is the
    explicit ValueError -- the released encoder is never called again."""
    encoders: list[FakeEncoder] = []

    def encoder(path: str) -> FakeEncoder:
        encoders.append(FakeEncoder(path))
        return encoders[-1]

    monkeypatch.setattr(PP, "TextEncoder9B", encoder)
    backend = PP.MossBackend(str(tmp_path), text_model="Qwen3.5-9B-Q4_K_M.gguf")
    positive, negative = backend.encode("a red apple", "")
    assert positive.shape == (3, 4096) and negative.shape == (1, 4096)
    assert encoders[0].calls == 1 and encoders[0].released == 1
    assert backend.text_encoder is None
    with pytest.raises(ValueError, match="one image a process"):
        backend.encode("a blue apple", "")
    assert encoders[0].calls == 1  # (the released encoder is not touched)


def test_the_backend_injects_the_checkpoints_vae(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The DiT is built on the checkpoint's ``transformer/`` with ``vae="npu"`` and the checkpoint's ``vae/`` (no model
    path in ``moss_pipeline``); the request's steps and guidance reach it unchanged."""
    path = _checkpoint_dir(tmp_path)
    monkeypatch.setattr(PP, "TextEncoder9B", FakeEncoder)
    built: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(moss_pipeline, "ImagePipeline", _stub_pipeline(built))
    backend = PP.MossBackend(path, text_model="Qwen3.5-9B-Q4_K_M.gguf")
    sd = PP.MossImage(path, backend=backend)
    out = sd.txt2img("a red apple", steps=2, cfg_scale=3.0)
    assert out.pixels.shape == (8, 8, 3)
    assert built[0][0] == os.path.join(path, "transformer")
    assert built[0][1]["vae"] == "npu" and built[0][1]["vae_dir"] == os.path.join(path, "vae")
    assert (built[0][1]["steps"], built[0][1]["guidance"], built[0][1]["block"]) == (2, 3.0, "cfg")
    with pytest.raises(ValueError, match="one image a process"):
        sd.txt2img("a blue apple", steps=2)


def test_the_absent_text_encoder_names_the_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The error names ARTLITE_MOSS_TEXT (there is no ``--text-model`` option)."""
    path = _checkpoint_dir(tmp_path)
    monkeypatch.setattr(PP, "model_path", lambda p: os.path.join(str(tmp_path), "absent.gguf"))
    with pytest.raises(ValueError, match="ARTLITE_MOSS_TEXT") as e:
        PP.MossImage(path)
    assert "--text-model" not in str(e.value)
