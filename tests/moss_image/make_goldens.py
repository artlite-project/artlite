"""MOSS-Image's committed reference images (``data/``): the official pipeline's 50-step images of a few prompts, which
take ~7 min (512²) to over half an hour (1024²) of CPU each, so the tests read them instead of computing them.
``manifest.json`` holds each image's inputs and the checkpoint's identity (its files' SHA-256, as the Hub lists them);
an image is replaced only when the official computation or the checkpoint changes. Nothing else is committed: the
tests compute their other references (trajectories, velocities) and cache them in ``tests/refs``. The images outside
``test_pipeline.STABLE`` (fridge512, the 1024² ones) are forks: references to compare the NPU's by eye.

An image is the official computation (``ref.py``: the DiT in bf16, the scheduler, the guidance loop, FLUX.2's decoder,
diffusers' postprocessing) from the prompt's rows of llama.cpp's text model (``result_norm`` of the checkpoint's
``text_encoder/`` written as a BF16 GGUF: fp32 sums, closer to exact than the official bf16 encoder), rounded to bf16 as
the official pipeline takes its encoder's output. The official encoder (transformers) is no dependency of the tests;
its rows give the same images within LPIPS ~0.002 at 512².

    python -m tests.moss_image.make_goldens [NAME ...] [--threads N] [--latents DIR]

writes ``data/<NAME>.png`` for the named images (default: the missing ones) and the manifest; ``--latents``: also each
image's final latents (``<NAME>.npy``, fp32) into DIR, for research comparisons."""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from ml_dtypes import bfloat16
from PIL import Image

from artlite.hf_model import HfModel
from artlite.model_config import MODELS_DIR, moss_image_dir
from models.moss_image.text_encoder import MAX_SEQUENCE_LENGTH, prompt_ids
from models.png import write_png
from models.templating import file_template
from models.tokenizer import BpeTokenizer

from ..goldens.paro import PseudoGguf
from ..goldens.text import golden
from . import ref

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MANIFEST = os.path.join(DATA, "manifest.json")

PROMPTS = {  # (the precision study's: Chinese handwriting, an English title, a tag list, the empty negative prompt)
    "fridge": "A wide view of a refrigerator beside a kitchen counter with a fruit bowl. A small sticky note on the "
              "refrigerator door is handwritten in Chinese:“\n记得买牛奶和鸡蛋！\n牛奶两盒，鸡蛋一打。\n顺便带一袋面包。”",
    "poster": "A vintage travel poster with the bold title \"VISIT MARS\" at the top, a red desert landscape with two "
              "small moons in a dusty orange sky, a lone astronaut walking toward a domed colony, flat illustration style.",
    "portrait": "best quality, highres, 1girl, silver hair, blue eyes, school uniform, cherry blossoms, wind, looking at "
                "viewer, soft lighting",
    "neg": "",
}
OPTIONS = {"negative_prompt": "", "steps": 50, "cfg_scale": 3.0, "seed": 42, "uncond_skip_layers": [22]}
IMAGES = {f"{p}{s}": {"prompt": p, "width": s, "height": s} | OPTIONS for p in ("fridge", "poster") for s in (512, 1024)}


def text_rows(prompt: str) -> np.ndarray:
    """A prompt's rows (L, 4096): llama.cpp's ``result_norm`` of the checkpoint's text model as a BF16 GGUF (cached in
    tests/refs), rounded to bf16 values (fp32)."""
    path = os.path.join(moss_image_dir(), "text_encoder")
    hf = HfModel(path)
    ids = prompt_ids(BpeTokenizer(hf), file_template(hf), prompt, MAX_SEQUENCE_LENGTH)
    g = golden(PseudoGguf(path, bf16=True), ids, layers=("g",), names="result_norm")
    rows = np.asarray(g["result_norm"], np.float32).reshape(len(ids), -1)
    return rows.astype(bfloat16).astype(np.float32)


def manifest() -> dict:
    with open(MANIFEST) as f:
        return json.load(f)


def image(name: str) -> np.ndarray:
    """A committed image (H, W, 3) uint8."""
    with Image.open(os.path.join(DATA, f"{name}.png")) as im:
        return np.asarray(im.convert("RGB"))


def checkpoint_identity(path: str) -> dict[str, str]:
    """The SHA-256 of every weight file of a checkpoint directory (relative path -> hex digest)."""
    out = {}
    for sub in sorted(os.listdir(path)):
        d = os.path.join(path, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".safetensors"):
                h = hashlib.sha256()
                with open(os.path.join(d, f), "rb") as fh:
                    while chunk := fh.read(64 << 20):
                        h.update(chunk)
                out[f"{sub}/{f}"] = h.hexdigest()
    return out


def official(case: dict, threads: int) -> torch.Tensor:
    """The official pipeline's final latents of an image's inputs."""
    torch.set_num_threads(threads)
    path = moss_image_dir()
    dit = ref.load_transformer(os.path.join(path, "transformer"))
    neg = case["negative_prompt"]
    return ref.pipeline(dit, ref.Scheduler(), prompt_rows=[text_rows(PROMPTS[case["prompt"]])],
                        negative_rows=[text_rows(neg)], height=case["height"], width=case["width"],
                        num_inference_steps=case["steps"], guidance_scale=case["cfg_scale"],
                        generator=torch.Generator("cpu").manual_seed(case["seed"]),
                        uncond_skip_layers=case["uncond_skip_layers"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help=f"images to make (of {', '.join(IMAGES)}; default: the missing ones)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 16)
    ap.add_argument("--latents", help="also write each image's final latents (NAME.npy) into this directory")
    a = ap.parse_args()
    names = a.names or [n for n in IMAGES if not os.path.exists(os.path.join(DATA, f"{n}.png"))]
    if unknown := set(names) - set(IMAGES):
        ap.error(f"unknown images: {', '.join(sorted(unknown))}")
    path = moss_image_dir()
    os.makedirs(DATA, exist_ok=True)
    if os.path.exists(MANIFEST):
        man = manifest()
    else:
        man = {"checkpoint": os.path.relpath(path, MODELS_DIR), "license": "Apache-2.0 (the checkpoint's)",
               "files": checkpoint_identity(path),
               "prompts": {k: v for k, v in PROMPTS.items() if k != "neg"},
               "text rows": "llama.cpp's result_norm of text_encoder/ as a BF16 GGUF, rounded to bf16", "images": {}}
    vae = ref.Vae(os.path.join(path, "vae"))
    for name in names:
        case = IMAGES[name]
        t0 = time.time()
        latents = official(case, a.threads)
        pixels = ref.postprocess(vae(latents))[0]
        write_png(os.path.join(DATA, f"{name}.png"), pixels)
        if a.latents:
            os.makedirs(a.latents, exist_ok=True)
            np.save(os.path.join(a.latents, f"{name}.npy"), latents.numpy())
        man["images"][name] = case
        with open(MANIFEST, "w") as f:
            json.dump(man, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
