"""MOSS-Image's host pipeline (models.moss_image.pipeline) against the official computation in torch (ref.py): the same
DiT behind both, the prompts' rows those of the official's prompt embeddings (a backend's text encoder of a table), the
final latents equal bit for bit in every option the pipeline takes (CFG with the negative branch's skipped blocks and
their window, SLG with and without CFG, batches of images, the scheduler's shift), its refusals, the pixels as
diffusers' postprocessing makes them. A tiny random DiT runs the options (no NPU, seconds); the checkpoint's DiT at 256²
(slow: ~25 s, 10 GB of memory-mapped weights) gives the official latents bit for bit, and its VAE's pixels."""

import json
import os
import shutil
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from artlite.model_config import moss_image_dir
from models import pipeline_class
from models.moss_image import dit as dit_module
from models.moss_image import pipeline as P
from models.moss_image import text_encoder as text_module
from models.moss_image import vae as vae_module
from models.moss_image.branch import Branch
from models.moss_image.pipeline import MossImage, pixels
from models.moss_image.sampling import Scheduler, euler, guided, noise, skip_active

from ..model_files import require
from ..numerics import rel
from . import make_goldens, ref

TEXT_DIM = 16


def tiny_dir(tmp: Path, model: torch.nn.Module) -> str:
    """A diffusers directory of MOSS-Image's pipeline whose DiT config is ``model``'s (no weights: the backend is)."""
    (tmp / "transformer").mkdir()
    (tmp / "scheduler").mkdir()
    index = {"_class_name": "MOSSImagePipeline", "scheduler": ["pipeline_moss_image", "MOSSImageScheduler"],
             "transformer": ["pipeline_moss_image", "MOSSImageTransformer"], "vae": ["diffusers", "AutoencoderKLFlux2"]}
    (tmp / "model_index.json").write_text(json.dumps(index))
    c = model.config
    (tmp / "transformer" / "config.json").write_text(json.dumps(
        {"_class_name": "MOSSImageTransformer", "dim": c.dim, "ffn_dim": c.ffn_dim, "num_heads": c.num_heads,
         "num_layers": c.num_layers, "text_dim": c.text_dim, "freq_dim": c.freq_dim,
         "latent_channels": c.latent_channels, "rope_base": c.rope_base}))
    (tmp / "scheduler" / "scheduler_config.json").write_text(json.dumps(
        {"_class_name": "MOSSImageScheduler", "num_train_timesteps": 1000, "shift": 5.0, "training_shift": 1.0}))
    return str(tmp)


def pipeline(path: str, backend: P.Backend) -> MossImage:
    """The directory's pipeline on ``backend`` (``load``'s place)."""
    pipe = MossImage(path)
    pipe.backend = backend
    return pipe


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[MossImage, ref.Memo]:
    """The pipeline of a tiny random DiT (24 blocks of 32 channels), and that DiT; its text encoder ``TEXTS``'."""
    model = ref.Memo(ref.tiny_transformer(text_dim=TEXT_DIM))
    path = tiny_dir(tmp_path_factory.mktemp("moss_image"), model.transformer)
    return pipeline(path, ref.backend(model, texts=TEXTS)), model


def rows(seed: int, *lengths: int) -> list[np.ndarray]:
    return ref.bf16_rows(np.random.default_rng(seed), lengths, TEXT_DIM)


# (prompts of rows of these lengths: "p<n>" / "n<n>" positive / negative)
TEXTS = {f"p{n}": r for n, r in zip(range(3, 10), rows(1, *range(3, 10)), strict=True)} | \
    {f"n{n}": r for n, r in zip(range(2, 5), rows(2, *range(2, 5)), strict=True)} | {"": rows(2, 3)[0]}
CASES = {  # (the options; "prompt" / "negative_prompt": ``TEXTS``')
    "cfg": {"prompt": "p5", "negative_prompt": "n3", "steps": 6},
    "plain_cfg": {"prompt": "p5", "negative_prompt": "n3", "steps": 5, "uncond_skip_layers": ()},
    "skip_window": {"prompt": "p5", "negative_prompt": "n3", "steps": 8, "uncond_skip_layers": (22, 3),
                    "slg_start": 0.25, "slg_stop": 0.6},
    "slg": {"prompt": "p6", "negative_prompt": "n4", "steps": 6, "slg_layers": (5, 7), "slg_scale": 2.0,
            "slg_start": 0.2, "slg_stop": 0.8},
    "slg_cfg1": {"prompt": "p6", "steps": 5, "cfg_scale": 1.0, "slg_layers": (9,), "slg_scale": 1.5},
    "cfg1": {"prompt": "p4", "steps": 4, "cfg_scale": 1.0},
    "cfg0": {"prompt": "p4", "negative_prompt": "n2", "steps": 3, "cfg_scale": 0.0},
    "batch": {"prompt": "p9", "negative_prompt": "n3", "steps": 4, "images": 2, "cfg_scale": 4.5, "width": 32,
              "height": 80},
    "shift": {"prompt": "p5", "negative_prompt": "n3", "steps": 7, "shift": 2.5, "cfg_scale": 2.25},
    "seed": {"prompt": "p5", "negative_prompt": "n3", "steps": 3, "seed": 2**40 + 7},
}


@pytest.mark.parametrize("case", CASES)
def test_official_latents(tiny: tuple[MossImage, ref.Memo], case: str) -> None:
    """The host pipeline's latents are the official loop's, bit for bit, on the same DiT."""
    pipe, model = tiny
    o = {"width": 64, "height": 48, "steps": 50, "cfg_scale": 3.0, "seed": 42, "images": 1, "uncond_skip_layers": (22,),
         "shift": None, "slg_layers": None, "slg_scale": 0.0, "slg_start": 0.0, "slg_stop": 1.0,
         "negative_prompt": ""} | CASES[case]
    pos, neg = [TEXTS[o["prompt"]]], [TEXTS[o["negative_prompt"]]]
    scheduler = ref.Scheduler(shift=o["shift"] or 5.0)
    want = ref.pipeline(model, scheduler, prompt_rows=pos, negative_rows=neg, height=o["height"], width=o["width"],
                        num_inference_steps=o["steps"], guidance_scale=o["cfg_scale"],
                        num_images_per_prompt=o["images"],
                        generator=torch.Generator("cpu").manual_seed(o["seed"]),
                        uncond_skip_layers=o["uncond_skip_layers"], slg_layers=o["slg_layers"],
                        slg_scale=o["slg_scale"], slg_start=o["slg_start"], slg_stop=o["slg_stop"])
    calls = model.calls
    seen = []
    got = pipe.txt2img(progress=lambda i, n: seen.append((i, n)), **o)
    assert got.latents.dtype == np.float32 and np.array_equal(got.latents.view(np.uint32), want.numpy().view(np.uint32))
    assert model.calls == calls  # (every forward the official's, input for input)
    assert got.steps == len(seen) == seen[-1][1] and got.seed == o["seed"] and len(got.images) == o["images"]


@pytest.mark.parametrize("slg", [False, True], ids=["cfg", "cfg_slg"])
def test_cfg_reuse(tiny: tuple[MossImage, ref.Memo], slg: bool) -> None:
    """With ``cfg_reuse`` 3 the negative branch runs in every third step, the steps between guided by its last
    direction, and the skip-layer guidance's branch in each of its window; with 1 every step has it."""
    pipe, model = tiny
    calls: list[tuple[np.ndarray, float, list[Branch]]] = []
    inner = pipe.backend

    def spy(x: np.ndarray, t: float, branches: list[Branch]) -> list[np.ndarray]:
        calls.append((x, t, branches))
        return inner.transformer(x, t, branches)

    b = ref.backend(model, texts=TEXTS)
    b.transformer = spy
    o = {"negative_prompt": "n3", "width": 32, "height": 48, "steps": 8, "cfg_scale": 3.0, "seed": 5} | \
        ({"slg_layers": (5,), "slg_scale": 1.5} if slg else {})
    got = pipeline(pipe.path, b).txt2img("p5", cfg_reuse=3, **o)
    n = len(calls)
    assert [len(c[2]) - slg for c in calls] == [2 if i % 3 == 0 else 1 for i in range(n)] and n > 4
    sigmas = Scheduler().sigmas(o["steps"])
    for i, (x, t, branches) in enumerate(calls):
        v = inner.transformer(x, t, branches)
        if i % 3 == 0:
            away = v[0] - v[1]
        want = v[0] - away + np.float32(3.0) * away + (np.float32(1.5) * (v[0] - v[-1]) if slg else 0)
        want = x + np.float32(sigmas[i + 1] - sigmas[i]) * want
        assert rel(calls[i + 1][0] if i + 1 < n else got.latents, want) < 1e-6
    calls.clear()
    pipeline(pipe.path, b).txt2img("p5", cfg_reuse=1, **o)
    assert all(len(c[2]) == 2 + slg for c in calls)


def test_pixels(tiny: tuple[MossImage, ref.Memo]) -> None:
    """The decoded images clamped and converted as diffusers' postprocessing (a stand-in decoder)."""
    rng = np.random.default_rng(0)
    images = rng.uniform(-1.3, 1.3, (2, 3, 32, 48)).astype(np.float32)
    images[0, 0, 0, :4] = [-1.0, 1.0, 1 / 255 - 1, 0.5 / 127.5 - 1]  # (edges, a rounding tie)
    want = ref.postprocess(torch.from_numpy(images).clamp(-1, 1))
    got = pixels(np.clip(images, -1, 1))
    assert len(got) == 2 and all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))
    pipe, _ = tiny
    out = pipe.txt2img("p4", negative_prompt="n2", width=32, height=16, steps=2)
    assert len(out.images) == 1 and out.images[0].shape == (16, 32, 3) and out.images[0].dtype == np.uint8


def test_prompts(tiny: tuple[MossImage, ref.Memo]) -> None:
    """The prompt and the negative prompt go to the text encoder in one call per run, each distinct one once (no
    negative one without guidance), at the official's longest prompt."""
    pipe, model = tiny
    calls = []

    def encoder(prompts: list[str], max_length: int) -> list[np.ndarray]:
        calls.append((list(prompts), max_length))
        return [TEXTS[p] for p in prompts]

    b = ref.backend(model)
    b.text_encoder = encoder
    pipe2 = pipeline(pipe.path, b)
    o = {"width": 32, "height": 32, "steps": 3}
    pipe2.txt2img("p5", negative_prompt="n3", **o)
    pipe2.txt2img("p5", negative_prompt="p5", **o)
    pipe2.txt2img("p6", cfg_scale=1.0, **o)
    assert calls == [(["p5", "n3"], 4096), (["p5"], 4096), (["p6"], 4096)]


@pytest.mark.parametrize(("options", "message"), [
    ({"uncond_skip_layers": (24,)}, "uncond_skip_layers must contain integer block indices"),
    ({"slg_layers": (1.0,)}, "slg_layers must contain integer block indices"),
    ({"slg_scale": -1.0}, "slg_scale"),
    ({"slg_scale": float("inf")}, "slg_scale"),
    ({"slg_start": 0.6, "slg_stop": 0.5}, "slg_start"),
    ({"width": 520}, "multiples of 16"),
    ({"height": 0}, "multiples of 16"),
    ({"images": 0}, "image count"),
    ({"cfg_scale": -1.0}, "guidance"),
    ({"cfg_scale": float("nan")}, "guidance"),
    ({"steps": 0}, "positive"),
    ({"cfg_reuse": 0}, "cfg_reuse"),
])
def test_refusals(tiny: tuple[MossImage, ref.Memo], options: dict, message: str) -> None:
    """The official pipeline's ValueErrors (and the scheduler's), and ``cfg_reuse``'s."""
    pipe, _ = tiny
    with pytest.raises(ValueError, match=message):
        pipe.txt2img("p3", **({"negative_prompt": "n2", "width": 32, "height": 32} | options))


def test_load_backend_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """``load_backend``'s backend checks a request against the NPU's limits (``Backend.check``), which
    ``check_request`` asks once the networks are loaded."""
    part = types.SimpleNamespace(npu=None, begin=None, prepare=None, length=None)
    monkeypatch.setattr(dit_module, "NpuDit", lambda path, loras: part)
    monkeypatch.setattr(vae_module, "NpuVae", lambda path, npu: part)
    monkeypatch.setattr(text_module, "TextEncoder", lambda path, weights: part)
    assert P.load_backend("moss").check is dit_module.check_forward


def test_pipeline_class(tmp_path: Path) -> None:
    """The checkpoint's directory opens as ``MossImage`` by its model_index.json (its networks not loaded: no NPU),
    another pipeline's class is refused."""
    path = moss_image_dir()
    require(f"{path}/model_index.json")
    pipe = pipeline_class(path)(path)
    assert isinstance(pipe, MossImage) and pipe.depth == 42 and pipe.scheduler.shift == 5.0
    shutil.copy(f"{path}/model_index.json", tmp_path / "model_index.json")
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"latent_channels": 64}))
    with pytest.raises(NotImplementedError, match="not a MOSS-Image pipeline"):
        MossImage(str(tmp_path))


@pytest.mark.slow
def test_checkpoint_256() -> None:
    """The host pipeline with the checkpoint's DiT reproduces the official latents bit for bit at 256²
    (4 steps, CFG 3 with block 22 skipped in its window, SLG on blocks 7 and 24 in steps 1 and 2; prompt rows of the
    text encoder's width), and the VAE's pixels are the official postprocessing's."""
    path = moss_image_dir()
    require(f"{path}/model_index.json", f"{path}/vae/diffusion_pytorch_model.safetensors")
    model = ref.Memo(ref.load_transformer(os.path.join(path, "transformer")))
    vae = ref.Vae(os.path.join(path, "vae"))
    rng = np.random.default_rng(42)
    pos, neg = ([r * np.float32(2) for r in ref.bf16_rows(rng, [n], 4096)] for n in (41, 10))
    o = {"steps": 4, "uncond_skip_layers": (22,), "slg_layers": (7, 24), "slg_scale": 1.5, "slg_start": 0.25,
         "slg_stop": 0.75}
    want = ref.pipeline(model, ref.Scheduler(), prompt_rows=pos, negative_rows=neg, height=256, width=256,
                        num_inference_steps=o["steps"], generator=torch.Generator("cpu").manual_seed(7),
                        uncond_skip_layers=o["uncond_skip_layers"], slg_layers=o["slg_layers"],
                        slg_scale=o["slg_scale"], slg_start=o["slg_start"], slg_stop=o["slg_stop"])
    calls = model.calls
    got = pipeline(path, ref.backend(model, vae, texts={"p": pos[0], "n": neg[0]})).txt2img(
        "p", negative_prompt="n", width=256, height=256, seed=7, **o)
    assert np.array_equal(got.latents.view(np.uint32), want.numpy().view(np.uint32)) and model.calls == calls == 10
    assert np.array_equal(got.images[0], ref.postprocess(vae(want))[0])


@pytest.mark.slow
def test_npu_run() -> None:
    """The DiT on the NPU through a run whose branch sets change between steps (two prompts at 384 x 256, 6 steps, CFG
    3 with block 22 skipped and SLG on blocks 7 and 8 in steps 2 and 3, the branches as the pipeline forms them), each
    step on the official trajectory: every velocity within 0.1 of the official bf16 forward's, a step's median within
    0.05 (measured 0.014 - 0.041, medians 0.017 - 0.040, and one 0.072: the fridge prompt's positive branch at step 1,
    an input on which each rounding point alone moves the velocity 2-6% and exact arithmetic 2.2%, the precision
    study's d8 3.4%; a 6-step run with CFG 3 takes that step to a final latents' cosine of 0.88)."""
    from models.moss_image.dit import NpuDit

    path = moss_image_dir()
    require(os.path.join(path, "transformer"))
    pos = tuple(make_goldens.text_rows(make_goldens.PROMPTS[p]) for p in ("fridge", "poster"))
    neg = (make_goldens.text_rows(""),) * 2
    official = ref.backend(ref.load_transformer(os.path.join(path, "transformer"))).transformer
    sched = Scheduler.from_config(os.path.join(path, "scheduler", "scheduler_config.json"))
    sigmas = sched.sigmas(6)
    ts = sched.timesteps(sigmas)
    dit = NpuDit(path)
    dit.begin(ts)
    x = noise(7, (2, 128, 16, 24))
    for i, t in enumerate(ts):
        active = skip_active(i, len(ts), 0.3, 0.6)
        branches = [Branch(pos), Branch(neg, frozenset({22}) if active else frozenset())]
        if active:
            branches.append(Branch(pos, frozenset({7, 8})))
        want, got = official(x, t, branches), dit(x, t, branches)
        e = [rel(got[b][k], want[b][k]) for b in range(len(branches)) for k in range(2)]
        print(f"step {i}: {' '.join(f'{v:.4f}' for v in e)}")
        assert max(e) <= 0.1 and np.median(e) <= 0.05, (i, e)
        v = guided(want[0], want[1], want[2] if active else None, cfg_scale=3.0, slg_scale=1.5 if active else 0.0)
        x = euler(x, v, sigmas[i], sigmas[i + 1])


# The committed images that the NPU must reproduce: those that fork neither under the official pipeline's own move of
# the noise by 1e-6 (at most LPIPS 0.005: poster512 0.0005) nor under the text encoder's rounding. fridge512 passes the
# first (0.0014), not the second: through one DiT and decoder, the rows of NPU text encoders that round differently at
# the same precision (each ~3.5% from llama.cpp's BF16 run) put it 1.95 .. 4.92 mean |diff| from its image, llama.cpp's
# rows 2.40. The noise moves the 1024² ones by 0.021 / 0.0085. The forks' NPU images are checked by eye instead
# (coherent, the prompt's text exact).
STABLE = ("poster512",)
IMAGE_BOUND = (2.5, 33.0)  # (mean |diff| at most, PSNR dB at least)


@pytest.fixture(scope="module")
def npu_pipe() -> MossImage:
    """The pipeline on the NPU (the text encoder, the DiT, the VAE's decoder)."""
    path = moss_image_dir()
    require(f"{path}/model_index.json", f"{path}/vae/diffusion_pytorch_model.safetensors")
    pipe = MossImage(path)
    pipe.load()
    return pipe


@pytest.mark.slow
@pytest.mark.parametrize("name", STABLE)
def test_image(npu_pipe: MossImage, name: str) -> None:
    """The NPU's image of a committed official image's inputs (``make_goldens``: the prompt's text, 50 steps, CFG 3,
    block 22 skipped, seed 42) against it in pixel space (measured: mean |diff| 1.71, PSNR 38.4 dB)."""
    case = make_goldens.manifest()["images"][name]
    got = npu_pipe.txt2img(make_goldens.PROMPTS[case["prompt"]], negative_prompt=case["negative_prompt"],
                           width=case["width"], height=case["height"], steps=case["steps"], cfg_scale=case["cfg_scale"],
                           seed=case["seed"], uncond_skip_layers=case["uncond_skip_layers"]).images[0]
    want = make_goldens.image(name)
    d = got.astype(np.float64) - want
    mean, psnr = np.abs(d).mean(), 10 * np.log10(255**2 / np.mean(d**2))
    print(f"{name}: mean |diff| {mean:.2f}, PSNR {psnr:.2f} dB")
    assert mean <= IMAGE_BOUND[0] and psnr >= IMAGE_BOUND[1], (mean, psnr)
