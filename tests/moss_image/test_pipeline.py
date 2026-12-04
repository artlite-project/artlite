"""MOSS-Image's host pipeline (models.moss_image.pipeline) against the official computation in torch (ref.py): the same
DiT behind both, the final latents equal bit for bit in every option of the official pipeline (CFG with the negative
branch's skipped blocks and their window, SLG with and without CFG, batches of prompts and images, given latents, the
scheduler's shift), its refusals, the pixels as diffusers' postprocessing makes them. A tiny random DiT runs the
options (no NPU, seconds); the checkpoint's DiT at 256² (slow: ~25 s, 10 GB of memory-mapped weights) gives the
official latents bit for bit, and its VAE's pixels."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from artlite.model_config import moss_image_dir
from models import open_pipeline
from models.moss_image.pipeline import Branch, MossImage, load_backend, pixels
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


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[MossImage, ref.Memo]:
    """The pipeline of a tiny random DiT (24 blocks of 32 channels), and that DiT."""
    model = ref.Memo(ref.tiny_transformer(text_dim=TEXT_DIM))
    path = tiny_dir(tmp_path_factory.mktemp("moss_image"), model.transformer)
    return MossImage(path, backend=ref.backend(model)), model


def rows(seed: int, *lengths: int) -> list[np.ndarray]:
    return ref.bf16_rows(np.random.default_rng(seed), lengths, TEXT_DIM)


CASES = {  # (the official __call__'s options; "prompts" / "negatives": the rows' lengths)
    "cfg": {"prompts": (5,), "negatives": (3,), "steps": 6},
    "plain_cfg": {"prompts": (5,), "negatives": (3,), "steps": 5, "uncond_skip_layers": ()},
    "skip_window": {"prompts": (5,), "negatives": (3,), "steps": 8, "uncond_skip_layers": (22, 3), "slg_start": 0.25,
                    "slg_stop": 0.6},
    "slg": {"prompts": (6,), "negatives": (4,), "steps": 6, "slg_layers": (5, 7), "slg_scale": 2.0, "slg_start": 0.2,
            "slg_stop": 0.8},
    "slg_cfg1": {"prompts": (6,), "steps": 5, "cfg_scale": 1.0, "slg_layers": (9,), "slg_scale": 1.5},
    "cfg1": {"prompts": (4,), "steps": 4, "cfg_scale": 1.0},
    "cfg0": {"prompts": (4,), "negatives": (2,), "steps": 3, "cfg_scale": 0.0},
    "batch": {"prompts": (5, 9), "negatives": (3, 3), "steps": 4, "images": 2, "cfg_scale": 4.5, "width": 32,
              "height": 80},
    "shift": {"prompts": (5,), "negatives": (3,), "steps": 7, "shift": 2.5, "cfg_scale": 2.25},
    "seed": {"prompts": (5,), "negatives": (3,), "steps": 3, "seed": 2**40 + 7},
}


@pytest.mark.parametrize("case", CASES)
def test_official_latents(tiny: tuple[MossImage, ref.Memo], case: str) -> None:
    """The host pipeline's latents are the official loop's, bit for bit, on the same DiT."""
    pipe, model = tiny
    o = {"width": 64, "height": 48, "steps": 50, "cfg_scale": 3.0, "seed": 42, "images": 1, "uncond_skip_layers": (22,),
         "shift": None, "slg_layers": None, "slg_scale": 0.0, "slg_start": 0.0, "slg_stop": 1.0} | CASES[case]
    pos = rows(1, *o.pop("prompts"))
    neg = rows(2, *o.pop("negatives")) if "negatives" in o else None
    scheduler = ref.Scheduler(shift=o["shift"] or 5.0)
    want = ref.pipeline(model, scheduler, prompt_rows=pos, negative_rows=neg, height=o["height"], width=o["width"],
                        num_inference_steps=o["steps"], guidance_scale=o["cfg_scale"],
                        num_images_per_prompt=o["images"],
                        generator=torch.Generator("cpu").manual_seed(o["seed"]),
                        uncond_skip_layers=o["uncond_skip_layers"], slg_layers=o["slg_layers"],
                        slg_scale=o["slg_scale"], slg_start=o["slg_start"], slg_stop=o["slg_stop"])
    calls = model.calls
    seen = []
    got = pipe.txt2img(prompt_rows=pos, negative_rows=neg, output="latents", progress=lambda i, n: seen.append((i, n)),
                       **o)
    assert got.latents.dtype == np.float32 and np.array_equal(got.latents.view(np.uint32), want.numpy().view(np.uint32))
    assert model.calls == calls  # (every forward the official's, input for input)
    assert got.steps == len(seen) == seen[-1][1] and got.seed == o["seed"] and not got.images


def test_given_latents(tiny: tuple[MossImage, ref.Memo]) -> None:
    pipe, model = tiny
    pos, neg = rows(3, 7), rows(4, 2)
    x0 = torch.randn(1, 128, 3, 4, generator=torch.Generator().manual_seed(5))
    want = ref.pipeline(model, ref.Scheduler(), prompt_rows=pos, negative_rows=neg, height=48, width=64,
                        num_inference_steps=4, latents=x0)
    got = pipe.txt2img(prompt_rows=pos, negative_rows=neg, height=48, width=64, steps=4, latents=x0.numpy(),
                       output="latents")
    assert np.array_equal(got.latents, want.numpy())
    with pytest.raises(ValueError, match="latents must have shape"):
        pipe.txt2img(prompt_rows=pos, negative_rows=neg, height=64, width=64, steps=4, latents=x0.numpy())


def test_pixels(tiny: tuple[MossImage, ref.Memo]) -> None:
    """The decoded images clamped and converted as diffusers' postprocessing (a stand-in decoder)."""
    rng = np.random.default_rng(0)
    images = rng.uniform(-1.3, 1.3, (2, 3, 32, 48)).astype(np.float32)
    images[0, 0, 0, :4] = [-1.0, 1.0, 1 / 255 - 1, 0.5 / 127.5 - 1]  # (edges, a rounding tie)
    want = ref.postprocess(torch.from_numpy(images).clamp(-1, 1))
    got = pixels(np.clip(images, -1, 1))
    assert len(got) == 2 and all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))
    pipe, model = tiny
    b = ref.backend(model)
    b.decoder = lambda z: np.repeat(np.repeat(z[:, :3], 16, 2), 16, 3) * np.float32(0.7)
    out = MossImage(pipe.path, backend=b).txt2img(prompt_rows=rows(5, 4), negative_rows=rows(6, 2), width=32, height=16,
                                                  steps=2)
    assert len(out.images) == 1 and out.images[0].shape == (16, 32, 3) and out.images[0].dtype == np.uint8


def test_prompts(tiny: tuple[MossImage, ref.Memo]) -> None:
    """Prompts go to the text encoder in one call per run, each distinct one once (the positive ones, then the negative
    ones not among them; none without guidance), and their rows reach the branches as given rows do."""
    pipe, model = tiny
    table = dict(zip(("a", "b", "", "c"), rows(9, 5, 7, 3, 4), strict=True))
    calls = []

    def encoder(prompts: list[str], max_length: int) -> list[np.ndarray]:
        calls.append((list(prompts), max_length))
        return [table[p] for p in prompts]

    b = ref.backend(model)
    b.text_encoder = encoder
    pipe2 = MossImage(pipe.path, backend=b)
    o = {"width": 32, "height": 32, "steps": 3, "output": "latents"}
    got = pipe2.txt2img(["a", "b", "a"], negative_prompt=["", "c", "b"], max_sequence_length=77, **o)
    assert calls == [(["a", "b", "", "c"], 77)]
    want = pipe.txt2img(prompt_rows=[table[p] for p in "aba"], negative_rows=[table[p] for p in ("", "c", "b")], **o)
    assert np.array_equal(got.latents, want.latents)
    pipe2.txt2img("c", cfg_scale=1.0, **o)
    assert calls[-1] == (["c"], 4096)
    pipe2.txt2img(prompt_rows=[table["a"]], negative_prompt="b", **o)
    assert calls[-1] == (["b"], 4096)
    with pytest.raises(ValueError, match="negative_prompt must match"):
        pipe2.txt2img(["a", "b"], negative_prompt=["c"], **o)


@pytest.mark.parametrize(("options", "message"), [
    ({"uncond_skip_layers": (24,)}, "uncond_skip_layers must contain integer block indices"),
    ({"slg_layers": (1.0,)}, "slg_layers must contain integer block indices"),
    ({"slg_scale": -1.0}, "slg_scale"),
    ({"slg_scale": float("inf")}, "slg_scale"),
    ({"slg_start": 0.6, "slg_stop": 0.5}, "slg_start"),
    ({"width": 520}, "multiples of 16"),
    ({"height": 0}, "multiples of 16"),
    ({"output": "pil"}, "output"),
    ({"images": 0}, "image count"),
    ({"cfg_scale": -1.0}, "guidance"),
    ({"cfg_scale": float("nan")}, "guidance"),
    ({"max_sequence_length": 0}, "max_sequence_length"),
    ({"max_sequence_length": 4097}, "max_sequence_length"),
    ({"prompt": "a cat"}, "exactly one of prompt"),
    ({"negative_rows": []}, "negative_rows must match"),
    ({"steps": 0}, "positive"),
])
def test_refusals(tiny: tuple[MossImage, ref.Memo], options: dict, message: str) -> None:
    """The official pipeline's ValueErrors (and the scheduler's)."""
    pipe, _ = tiny
    with pytest.raises(ValueError, match=message):
        pipe.txt2img(**({"prompt_rows": rows(7, 3), "negative_rows": rows(8, 2), "width": 32, "height": 32}
                        | options))


def test_open_pipeline(tmp_path: Path) -> None:
    """The checkpoint's directory opens as ``MossImage`` by its model_index.json (its VAE is not on the NPU:
    NotImplementedError), another pipeline's class is refused."""
    path = moss_image_dir()
    require(f"{path}/model_index.json")
    with pytest.raises(NotImplementedError, match="does not run on the NPU"):
        open_pipeline(path)
    pipe = MossImage(path, backend=ref.backend(torch.nn.Identity()))
    assert pipe.depth == 42 and pipe.scheduler.shift == 5.0
    shutil.copy(f"{path}/model_index.json", tmp_path / "model_index.json")
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"latent_channels": 64}))
    with pytest.raises(NotImplementedError, match="not a MOSS-Image pipeline"):
        MossImage(str(tmp_path), backend=ref.backend(torch.nn.Identity()))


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
    got = MossImage(path, backend=ref.backend(model, vae)).txt2img(prompt_rows=pos, negative_rows=neg, width=256,
                                                                   height=256, seed=7, **o)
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


# The committed images that the NPU must reproduce: those the official pipeline's own move of the noise by 1e-6 changes
# by at most LPIPS 0.005 (fridge512 0.0014, poster512 0.0005). It changes the 1024² ones by 0.021 / 0.0085: forks that
# no other arithmetic reproduces, whose NPU images are checked by eye instead (coherent, the prompt's text exact).
STABLE = ("fridge512", "poster512")
IMAGE_BOUND = (2.5, 33.0)  # (mean |diff| at most, PSNR dB at least)


@pytest.fixture(scope="module")
def npu_pipe() -> MossImage:
    """The pipeline on the NPU (the text encoder and the DiT; the official VAE on the CPU until the NPU runs it)."""
    path = moss_image_dir()
    require(f"{path}/model_index.json", f"{path}/vae/diffusion_pytorch_model.safetensors")
    vae = ref.Vae(os.path.join(path, "vae"))
    return MossImage(path, backend=load_backend(path, decoder=lambda z: vae(torch.from_numpy(z)).numpy()))


@pytest.mark.slow
@pytest.mark.parametrize("name", STABLE)
def test_image(npu_pipe: MossImage, name: str) -> None:
    """The NPU's image of a committed official image's inputs (``make_goldens``: the prompt's text, 50 steps, CFG 3,
    block 22 skipped, seed 42) against it in pixel space (measured: mean |diff| 1.93 / 1.87, PSNR 35.4 / 37.9 dB; LPIPS
    0.0063 / 0.0065, latent cosine 0.9959 / 0.9953)."""
    case = make_goldens.manifest()["images"][name]
    got = npu_pipe.txt2img(make_goldens.PROMPTS[case["prompt"]], negative_prompt=case["negative_prompt"],
                           width=case["width"], height=case["height"], steps=case["steps"], cfg_scale=case["cfg_scale"],
                           seed=case["seed"], uncond_skip_layers=case["uncond_skip_layers"]).images[0]
    want = make_goldens.image(name)
    d = got.astype(np.float64) - want
    mean, psnr = np.abs(d).mean(), 10 * np.log10(255**2 / np.mean(d**2))
    print(f"{name}: mean |diff| {mean:.2f}, PSNR {psnr:.2f} dB")
    assert mean <= IMAGE_BOUND[0] and psnr >= IMAGE_BOUND[1], (mean, psnr)
