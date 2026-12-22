"""The generation parameters of an image (models.infotext): A1111's text for both image pipelines' options, the keys
that apply, the quoting and the batch's places (no NPU)."""

import json
import re

import numpy as np

from models import Txt2Img
from models.infotext import infotext

# (a pair of the last line: the key, the value bare or a JSON string)
PAIR = re.compile(r'(\w[\w ]+): ("(?:\\.|[^\\"])*"|[^,]*)(?:, |$)')

MOSS = {"width": 1184, "height": 1776, "steps": 50, "sampler": "euler", "cfg_scale": 3.0, "shift": 5.0, "seed": 42,
        "images": 1, "negative_prompt": "", "uncond_skip_layers": [22], "slg_layers": [], "slg_scale": 0.0,
        "slg_start": 0.0, "slg_stop": 1.0, "cfg_reuse": 1}
SD = {"width": 512, "height": 512, "steps": 20, "sampler": "euler_a", "cfg_scale": 7.0, "seed": 1608560892,
      "negative_prompt": ""}


def run(params: dict, *, images: int = 1) -> Txt2Img:
    return Txt2Img(images=[np.zeros((1, 1, 3), np.uint8)] * images, latents=np.zeros(1), seed=params["seed"],
                   steps=params["steps"], tokens=[(1, 1)], params=params, t_text=0.0, t_first=0.0, t_steps=0.0,
                   t_vae=0.0)


def pairs(text: str) -> dict[str, str]:
    """The last line's pairs, quoted values decoded; the whole line is pairs."""
    line = text.rsplit("\n", 1)[1]
    found = PAIR.findall(line)
    assert ", ".join(f"{k}: {v}" for k, v in found) == line
    return {k: json.loads(v) if v.startswith('"') else v for k, v in found}


def test_moss() -> None:
    assert infotext(run(MOSS), prompt="a red fox", model="MOSS-Image-SFT", index=0) == (
        "a red fox\n"
        "Steps: 50, Sampler: Euler, CFG scale: 3, Seed: 42, Size: 1184x1776, Model: MOSS-Image-SFT, Shift: 5, "
        "Uncond skip layers: 22")


def test_sd() -> None:
    """Stable Diffusion's: no MOSS-Image keys, A1111's sampler names, a negative prompt's line."""
    o = SD | {"negative_prompt": "blurry, dark", "cfg_scale": 7.5}
    assert infotext(run(o), prompt="a cat", model="stable-diffusion-v1-5", index=0) == (
        "a cat\n"
        "Negative prompt: blurry, dark\n"
        "Steps: 20, Sampler: Euler a, CFG scale: 7.5, Seed: 1608560892, Size: 512x512, Model: stable-diffusion-v1-5")
    for sampler, name in (("euler", "Euler"), ("ddim", "DDIM")):
        assert pairs(infotext(run(SD | {"sampler": sampler}), prompt="a", model="m", index=0))["Sampler"] == name


def test_skips() -> None:
    """The skip and skip-layer guidance keys where they apply."""
    def keys(**kw: object) -> dict[str, str]:
        base = pairs(infotext(run(MOSS), prompt="p", model="m", index=0))
        o = pairs(infotext(run(MOSS | kw), prompt="p", model="m", index=0))
        return {k: v for k, v in o.items() if k not in base or k == "Uncond skip layers"}

    assert keys() == {"Uncond skip layers": "22"}
    assert keys(uncond_skip_layers=[]) == {"Uncond skip layers": "none"}
    assert keys(uncond_skip_layers=[7, 8]) == {"Uncond skip layers": "7,8"}
    assert keys(slg_layers=[5, 9], slg_scale=2.5) == {"Uncond skip layers": "22", "SLG layers": "5,9",
                                                      "SLG scale": "2.5"}
    # layers without a scale, or a scale without layers: no skip-layer guidance
    assert keys(slg_layers=[5]) == keys(slg_scale=2.5) == keys()
    assert keys(slg_stop=0.5) == {"Uncond skip layers": "22", "SLG start": "0", "SLG stop": "0.5"}
    # the window matters only where a branch skips: the negative branch's blocks, or skip-layer guidance
    assert keys(slg_start=0.25, uncond_skip_layers=[]) == {"Uncond skip layers": "none"}
    assert pairs(infotext(run(MOSS | {"cfg_scale": 1.0, "slg_start": 0.25}), prompt="p", model="m", index=0)).keys() \
        == {"Steps", "Sampler", "CFG scale", "Seed", "Size", "Model", "Shift"}
    o = pairs(infotext(run(MOSS | {"cfg_scale": 1.0, "slg_layers": [5], "slg_scale": 1.0, "slg_start": 0.25}),
                       prompt="p", model="m", index=0))
    assert "Uncond skip layers" not in o and (o["SLG layers"], o["SLG start"], o["SLG stop"]) == ("5", "0.25", "1")


def test_cfg_reuse() -> None:
    """Named where the negative branch runs and not in every step."""
    def key(**kw: object) -> str | None:
        return pairs(infotext(run(MOSS | kw), prompt="p", model="m", index=0)).get("CFG reuse")

    assert (key(), key(cfg_reuse=2), key(cfg_reuse=2, cfg_scale=1.0)) == (None, "2", None)


def test_quoting_and_lines() -> None:
    """A value with a comma, a colon or a newline is a JSON string (A1111's quote); prompts keep their lines; a
    text encoder's file and the LoRAs are named."""
    text = infotext(run(MOSS | {"negative_prompt": "low\nquality"}), prompt='{"summary": {"caption": "招牌"}}\n第二行',
                    model='the "best": 招牌, v2', index=0, text_encoder="/models/Qwen3.5-9B-Q4_K_M.gguf",
                    lora="/loras/four steps.safetensors,/loras/b.safetensors:0.5")
    assert text.startswith('{"summary": {"caption": "招牌"}}\n第二行\nNegative prompt: low\nquality\nSteps: 50, ')
    assert 'Model: "the \\"best\\": 招牌, v2"' in text
    o = pairs(text)
    assert o["Model"] == 'the "best": 招牌, v2' and o["TE"] == "Qwen3.5-9B-Q4_K_M.gguf"
    assert o["LoRA"] == "four steps: 1, b: 0.5"


def test_batch() -> None:
    """The images of a batch share the seed: each names the batch's size and its place."""
    out = run(MOSS | {"images": 3}, images=3)
    for k in range(3):
        o = pairs(infotext(out, prompt="p", model="m", index=k))
        assert (o["Seed"], o["Batch size"], o["Batch pos"]) == ("42", "3", str(k))
    assert "Batch size" not in pairs(infotext(run(MOSS), prompt="p", model="m", index=0))
