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
from models.moss_image.pipeline import MossImage, pixels

from ..model_files import require
from . import ref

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
    """The checkpoint's directory opens as ``MossImage`` by its model_index.json (its networks are not on the NPU:
    NotImplementedError), another pipeline's class is refused."""
    path = moss_image_dir()
    require(f"{path}/model_index.json")
    with pytest.raises(NotImplementedError, match="do not run on the NPU"):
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
