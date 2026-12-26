"""artlite-cli's image path (models.cli.generate_image): the options reach the pipeline's ``txt2img`` under its names,
the defaults are the pipeline's (MOSS-Image's the official's), refusals come before the load, ``--size``'s forms, the
output files' names, a drawn seed and a cut prompt reported. MOSS-Image runs on a tiny random DiT with a stand-in text
encoder and decoder, Stable Diffusion 1.5 on networks that return zeros (no NPU). Its text path on the server tests' fakes: the
sampling options, a transcription's token limit, a spoken reply's voice. Slow, on the NPU: artlite-cli makes the
committed poster512 image (test_pipeline's ``test_image`` bound) in a subprocess."""

import argparse
import dataclasses
import functools
import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from artlite.model_config import moss_image_dir, sd15_dir
from models import cli, is_diffusers
from models.cli import image_size, main, output_paths
from models.lfm3a.speech import wav
from models.moss_image import pipeline as moss
from models.moss_image.dit import MAX_PIXELS, T_MAX
from models.moss_image.sizes import fit_size
from models.sd15 import pipeline as sd
from models.server import cli_options

from .model_files import require
from .moss_image import make_goldens, ref
from .moss_image.test_pipeline import IMAGE_BOUND, TEXT_DIM, tiny_dir
from .server.fakes import FakeAudio, FakeNpu

LONG = "a prompt the stand-in text encoder counts as 5000 tokens"


class Text:
    """A stand-in text encoder: a prompt's rows from its bytes (a word a row, at most 8), ``length``: its tokens before
    the cut (``LONG``: 5000)."""

    def __call__(self, prompts: list[str], max_length: int) -> list[np.ndarray]:
        out = []
        for p in prompts:
            rng = np.random.default_rng(list(p.encode()) or [0])
            out.append(rng.standard_normal((min(len(p.split()) + 3, 8, max_length), TEXT_DIM)).astype(np.float32))
        return out

    def length(self, prompt: str) -> int:
        return 5000 if prompt == LONG else min(len(prompt.split()) + 3, 8)


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, list[dict]]:
    """A tiny MOSS-Image directory whose ``load`` takes the tiny DiT's backend, and the keyword arguments of each
    ``txt2img`` call."""
    model = ref.Memo(ref.tiny_transformer(text_dim=TEXT_DIM))
    path = tiny_dir(tmp_path, model.transformer)
    calls: list[dict] = []
    txt2img = moss.MossImage.txt2img

    def load(self: moss.MossImage) -> moss.Backend:
        if self.backend is None:
            b, text = ref.backend(model), Text()
            self.backend = moss.Backend(text_encoder=text, length=text.length, transformer=b.transformer,
                                        decoder=b.decoder, load_times={"text encoder": 0.0, "DiT": 0.0, "VAE decoder": 0.0})
        return self.backend

    @functools.wraps(txt2img)
    def recorded(self: moss.MossImage, prompt: object = None, **kw: object) -> moss.Txt2Img:
        calls.append({k: v for k, v in kw.items() if k != "progress"})
        return txt2img(self, prompt, **kw)
    monkeypatch.setattr(moss.MossImage, "load", load)
    monkeypatch.setattr(moss.MossImage, "txt2img", recorded)
    return path, calls


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """artlite-cli with ``argv``: its stderr (SystemExit: its message raised as one)."""
    main(argv)
    return capsys.readouterr().err


def png(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def parameters(path: str) -> str:
    """A PNG's ``parameters`` text chunk."""
    with Image.open(path) as im:
        return im.text["parameters"]


def test_official_defaults() -> None:
    """MOSS-Image's defaults (the CLI passes only what is given) are the official pipeline's and app's."""
    d = {k: p.default for k, p in inspect.signature(moss.MossImage.txt2img).parameters.items()
         if p.default is not inspect.Parameter.empty}
    assert (d["width"], d["height"], d["steps"], d["cfg_scale"], d["seed"], d["images"], d["negative_prompt"]) == \
        (1024, 1024, 50, 3.0, 42, 1, "")
    assert (d["shift"], tuple(d["uncond_skip_layers"]), d["slg_layers"], d["slg_scale"], d["slg_start"],
            d["slg_stop"], d["cfg_reuse"], d["sampler"]) == (None, (22,), None, 0.0, 0.0, 1.0, 1, "euler")
    assert moss.MAX_SEQUENCE_LENGTH == 4096


def test_options(tiny: tuple[str, list[dict]], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Every MOSS-Image option reaches txt2img by its name; -b writes <stem>_1.png, <stem>_2.png, each with its
    parameters; the run equals a direct call's."""
    path, calls = tiny
    out = str(tmp_path / "img.png")
    err = run(["-m", path, "-p", "a red fox", "--negative-prompt", "blurry", "--size", "64x48", "--steps", "3",
               "--cfg-scale", "4.5", "--flow-shift", "2.5", "-s", "7", "-b", "2", "--uncond-skip-layers", "3,22",
               "--slg-layers", "5", "--slg-scale", "1.5", "--slg-start", "0.25", "--slg-stop", "0.75", "--cfg-reuse", "2",
               "--sampler", "Euler", "-o", out], capsys)
    assert calls == [{"negative_prompt": "blurry", "steps": 3, "cfg_scale": 4.5, "sampler": "Euler", "shift": 2.5,
                      "seed": 7, "width": 64, "height": 48, "images": 2, "uncond_skip_layers": (3, 22),
                      "slg_layers": (5,), "slg_scale": 1.5, "slg_start": 0.25, "slg_stop": 0.75, "cfg_reuse": 2}]
    files = [str(tmp_path / "img_1.png"), str(tmp_path / "img_2.png")]
    assert not os.path.exists(out) and all(png(f).shape == (48, 64, 3) for f in files)
    pipe = moss.MossImage(path)
    want = pipe.txt2img("a red fox", **calls[0])
    assert all(np.array_equal(png(f), w) for f, w in zip(files, want.images, strict=True))
    steps = ('a red fox\nNegative prompt: blurry\nSteps: 3, Sampler: Euler, CFG scale: 4.5, Seed: 7, Size: 64x48, '
             f'Model: {os.path.basename(path)}, Shift: 2.5, Uncond skip layers: "3,22", SLG layers: 5, SLG scale: 1.5, '
             'SLG start: 0.25, SLG stop: 0.75, CFG reuse: 2, Batch size: 2, Batch pos: ')
    assert [parameters(f) for f in files] == [f"{steps}0", f"{steps}1"]
    assert "prompt: 6 tokens\n" in err and f"{files[0]}, {files[1]}: 64x48, seed 7" in err
    assert ("3 steps (euler, cfg scale 4.5, shift 2.5, skip-layer guidance 1.5 on 5, the negative branch every 2 "
            "steps)") in err
    assert "loaded in" in err and "text encoder 0.0 s, DiT 0.0 s, VAE decoder 0.0 s" in err


def test_defaults_given(tiny: tuple[str, list[dict]], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Without options the CLI passes none (the pipeline's defaults apply); -s -1 draws a seed and reports it, a cut
    prompt is reported, a snapped grid's step count too."""
    path, calls = tiny
    out = str(tmp_path / "a.png")
    run(["-m", path, "-p", "x", "-W", "32", "-H", "32", "--steps", "3", "-o", out], capsys)
    assert calls[-1] == {"width": 32, "height": 32, "steps": 3}
    err = run(["-m", path, "-p", LONG, "--size", "32x32", "--steps", "3", "-s", "-1", "-o", out], capsys)
    assert calls[-1]["seed"] == -1
    seed = int(err.rsplit("seed ", 1)[1])
    assert f", Seed: {seed}, " in parameters(out)
    assert seed >= 0 and "warning: the prompt has 5000 tokens: the text encoder reads its first 8" in err
    first = png(out)
    run(["-m", path, "-p", LONG, "--size", "32x32", "--steps", "3", "-s", str(seed), "-o", out], capsys)
    assert np.array_equal(png(out), first)
    err = run(["-m", path, "-p", "x", "--size", "32x32", "--steps", "220", "--cfg-scale", "1", "-o", out], capsys)
    n = len(moss.Scheduler().sigmas(220)) - 1
    assert n < 220 and f"{n} steps (euler, cfg scale 1, shift 5; 220 asked, the snapped grid runs {n})" in err


@pytest.mark.parametrize(("args", "message"), [
    (["--sampler", "euler_a"], "runs the official Euler sampler only"),
    (["-W", "520"], "multiples of 16"),
    (["--size", "512x512", "-W", "512"], "--size or -W / -H, not both"),
    (["--uncond-skip-layers", "24"], "uncond_skip_layers must contain integer block indices"),
    (["--slg-start", "0.6", "--slg-stop", "0.5"], "slg_start"),
    (["--steps", "0"], "positive"),
    (["-b", "0"], "image count"),
    (["-s", "-2"], "seed -2"),
    (["--size", "2064x2064"], f"at most {MAX_PIXELS} pixels"),
    (["--size", "2048x2048", "-b", "2"], f"the {T_MAX} the NPU runs at once: at most 1 image at a time"),
    (["--size", "1024x1024", "-b", "8"], f"the {T_MAX} the NPU runs at once: at most "),
    (["--size", "16:9@2M", "--slg-layers", "7", "--slg-scale", "1", "-b", "2"], f"the {T_MAX} the NPU runs at once"),
])
def test_refusals(tiny: tuple[str, list[dict]], monkeypatch: pytest.MonkeyPatch, args: list[str],
                  message: str) -> None:
    """MOSS-Image's refusals come before the load (the pipeline's checks, and the NPU's limits with the prompt's tokens
    unknown yet)."""
    path, calls = tiny
    monkeypatch.setattr(moss.MossImage, "load", lambda self: pytest.fail("loaded"))
    with pytest.raises(SystemExit) as e:
        main(["-m", path, "-p", "a cat", *args])
    assert message in str(e.value.code) and not calls


def test_lora_option(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--lora`` and ``--lora-scaled`` repeated add up (the server's: over its environment default); a chat model
    refuses them before its load."""
    twice = ["--lora", "a.safetensors", "--lora-scaled", "b.safetensors:0.5,c.safetensors"]
    want = "a.safetensors,b.safetensors:0.5,c.safetensors"
    assert cli.arg_parser().parse_args(["-m", "x", *twice]).lora == want
    monkeypatch.setenv("ARTLITE_ARG_LORA", "d.safetensors")
    assert cli_options.arg_parser(env=True).parse_args([]).lora == "d.safetensors"
    assert cli_options.arg_parser(env=True).parse_args(twice).lora == want
    with pytest.raises(SystemExit, match="--lora is an image model's option"):
        main(["-m", "x.gguf", "-p", "hi", "--lora", "a.safetensors"])


def test_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The sampling options reach ``generate`` (the others stay the model's); a transcription without -n ends at the
    tokens its audio's length allows (``Model.transcript_tokens``), with -n there; ``--speak`` in another voice than the
    model's is refused before the load."""
    calls: list[tuple[int, object]] = []

    class Npu(FakeNpu):
        def generate(self, logits: np.ndarray, max_tokens: int, sampling: object, *args: object, **kw: object) -> object:
            calls.append((max_tokens, sampling))
            return super().generate(logits, max_tokens, sampling, *args, **kw)

    model = FakeAudio()
    monkeypatch.setattr(model.audio, "t_encode", 0.0, raising=False)
    monkeypatch.setattr(model, "load", lambda **kw: Npu(model, capacity=kw["capacity"]), raising=False)
    monkeypatch.setattr(cli, "open_model", lambda *a, **kw: model)
    monkeypatch.setattr(cli, "is_diffusers", lambda path: False)
    main(["-m", "x.gguf", "-p", "hi", "--min-p", "0.05", "--top-k", "5"])
    assert capsys.readouterr().out == "ok"
    assert calls.pop() == (-1, dataclasses.replace(model.sampling(), min_p=0.05, top_k=5))
    clip = tmp_path / "clip.wav"
    clip.write_bytes(wav(np.zeros(3 * 16000, np.float32), 16000))
    base, rate = model.transcript_tokens
    for given, limit in (([], base + 3 * rate), (["-n", "9"], 9)):
        main(["-m", "x.gguf", "--audio", str(clip), *given])
        assert calls.pop()[0] == limit
    monkeypatch.setattr(cli, "open_model", lambda *a, **kw: pytest.fail("opened"))
    with pytest.raises(SystemExit, match="--voice male is --tts's"):
        main(["-m", "x.gguf", "-p", "hi", "--speak", str(tmp_path / "a.wav"), "--voice", "male"])


def test_size_forms() -> None:
    assert image_size("1184x1776") == (1184, 1776)
    assert image_size("1:1@0.25M") == (512, 512) == image_size("1:1@0.25")
    assert image_size("16:9@2M") == fit_size(2097152, "16:9") and image_size("3:2") == fit_size(1048576, "3:2")
    assert image_size("1:8@4m") == fit_size(4194304, "1:8")
    for bad in ("1024", "16:9@", "0:1", "16:9@0M", "1024x", "axb"):
        with pytest.raises(argparse.ArgumentTypeError):
            image_size(bad)
    assert output_paths("out.png", 1) == ["out.png"]
    assert output_paths("dir/out.png", 3) == ["dir/out_1.png", "dir/out_2.png", "dir/out_3.png"]
    assert output_paths("out", 2) == ["out_1.png", "out_2.png"]


def _sd_dir() -> str:
    path = sd15_dir()
    if not is_diffusers(path):
        pytest.skip(f"{path}: not present")
    return path


def test_sd15(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Stable Diffusion 1.5's path: its defaults (20 euler_a steps, CFG 7, seed 1608560892, 512x512), its refusals
    before the load, MOSS-Image's options refused."""
    path = _sd_dir()
    calls = []
    zeros = sd.Backend(text_encoder=lambda ids: np.zeros((2, 77, 768), np.float32),
                       unet=lambda x, t, context: np.zeros_like(x), vae=lambda z: np.zeros((1, 3, 512, 512), np.float32))

    def load(self: sd.StableDiffusion) -> sd.Backend:
        calls.append("load")
        self.backend = self.backend or zeros
        return self.backend
    monkeypatch.setattr(sd.StableDiffusion, "load", load)
    out = str(tmp_path / "sd.png")
    err = run(["-m", path, "-p", "a cat", "-o", out], capsys)
    assert "20 steps (euler_a, cfg scale 7)" in err and f"{out}: 512x512, seed 1608560892" in err
    assert "prompt: 4 tokens\n" in err and png(out).shape == (512, 512, 3)
    assert parameters(out) == ("a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1608560892, Size: 512x512, "
                               f"Model: {os.path.basename(path)}")
    for args, message in ((["-W", "640"], "640x512: only 512x512"), (["--steps", "0"], "at least one"),
                          (["--sampler", "dpm"], "unknown sampler"),
                          (["--shift", "3"], "Stable Diffusion 1.5 has no option --shift"),
                          (["-b", "2", "--slg-scale", "1"], "has no option -b, --slg-scale"),
                          (["--text-encoder", out], "has no option --text-encoder")):
        calls.clear()
        with pytest.raises(SystemExit) as e:
            main(["-m", path, "-p", "a cat", *args])
        assert message in str(e.value.code) and not calls


@pytest.mark.slow
@pytest.mark.npu_subprocess
def test_npu(tmp_path: Path) -> None:
    """artlite-cli in a subprocess on poster512's inputs (its defaults but the size): the committed image within
    ``test_image``'s bound, the report on stderr."""
    path = moss_image_dir()
    require(f"{path}/model_index.json", f"{path}/vae/diffusion_pytorch_model.safetensors")
    case = make_goldens.manifest()["images"]["poster512"]
    assert (case["negative_prompt"], case["steps"], case["cfg_scale"], case["seed"], case["uncond_skip_layers"]) == \
        ("", 50, 3.0, 42, [22])
    out = str(tmp_path / "poster.png")
    r = subprocess.run([sys.executable, "-m", "models.cli", "-m", path, "-p", make_goldens.PROMPTS[case["prompt"]],
                        "-W", "512", "-H", "512", "-o", out], capture_output=True, text=True, check=False)
    print(r.stderr)
    assert r.returncode == 0, r.stderr
    d = png(out).astype(np.float64) - make_goldens.image("poster512")
    mean, psnr = np.abs(d).mean(), 10 * np.log10(255**2 / np.mean(d**2))
    print(f"poster512 by artlite-cli: mean |diff| {mean:.2f}, PSNR {psnr:.2f} dB")
    assert mean <= IMAGE_BOUND[0] and psnr >= IMAGE_BOUND[1], (mean, psnr)
    assert "50 steps (euler, cfg scale 3, shift 5)" in r.stderr and f"{out}: 512x512, seed 42" in r.stderr

