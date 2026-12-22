"""The generation parameters of an image as AUTOMATIC1111's "infotext", which front ends read back: the PNG's
``parameters`` text chunk (``png.write_png``).

The prompt, a ``Negative prompt:`` line when there is one, then one line of ``Key: value`` pairs separated by commas,
a value with a comma, a colon or a newline quoted as a JSON string (A1111's ``create_infotext`` and ``quote``; its
reader takes the last line as the pairs). The keys are A1111's where it has one. MOSS-Image adds its official options:
``Shift``; with classifier-free guidance ``Uncond skip layers`` ("none": the negative branch skips no block); with
skip-layer guidance ``SLG layers`` and ``SLG scale``; where a branch skips blocks in part of the run only,
``SLG start`` and ``SLG stop``; and ``CFG reuse`` where the negative branch does not run in every step. ``TE``
(stable-diffusion.cpp's key) names a text encoder's file given in place of the pipeline's own, ``LoRA`` the files
merged into the DiT with their strengths. The images of a batch share the seed (one noise draw), so each names its
place: ``Batch size`` and ``Batch pos`` (from 0).
"""

import json
import os

from artlite.lora import parse

from . import Txt2Img

SAMPLER_NAMES = {"euler": "Euler", "euler_a": "Euler a", "ddim": "DDIM"}  # (A1111's names)


def number(x: float) -> str:
    """A number without a float's trailing zeros (3.0: "3")."""
    return format(x, ".15g")


def quote(value: str) -> str:
    """A value as A1111 writes it: a JSON string where it has a comma, a colon or a newline."""
    return json.dumps(value, ensure_ascii=False) if any(c in value for c in ",:\n") else value


def infotext(out: Txt2Img, *, prompt: str, model: str, index: int, text_encoder: str | None = None,
             lora: str | None = None) -> str:
    """The infotext of image ``index`` of a run (``out.images``; its ``prompt``, the pipeline directory's name
    ``model``, the ``text_encoder`` file if one was given, ``--lora``'s files)."""
    o = out.params
    values = {"Steps": str(o["steps"]), "Sampler": SAMPLER_NAMES[o["sampler"]], "CFG scale": number(o["cfg_scale"]),
              "Seed": str(out.seed), "Size": f"{o['width']}x{o['height']}", "Model": model}
    if "shift" in o:  # (MOSS-Image's options)
        guidance = o["cfg_scale"] != 1
        slg = bool(o["slg_layers"]) and o["slg_scale"] > 0
        values["Shift"] = number(o["shift"])
        if guidance:
            values["Uncond skip layers"] = ",".join(map(str, o["uncond_skip_layers"])) or "none"
        if slg:
            values["SLG layers"] = ",".join(map(str, o["slg_layers"]))
            values["SLG scale"] = number(o["slg_scale"])
        if (slg or guidance and o["uncond_skip_layers"]) and (o["slg_start"], o["slg_stop"]) != (0, 1):
            values["SLG start"] = number(o["slg_start"])
            values["SLG stop"] = number(o["slg_stop"])
        if guidance and o["cfg_reuse"] > 1:
            values["CFG reuse"] = str(o["cfg_reuse"])
    if text_encoder is not None:
        values["TE"] = os.path.basename(text_encoder)
    if lora:
        values["LoRA"] = ", ".join(f"{os.path.splitext(os.path.basename(path))[0]}: {number(strength)}"
                                   for path, strength in parse(lora))
    if len(out.images) > 1:
        values["Batch size"] = str(len(out.images))
        values["Batch pos"] = str(index)
    negative = f"Negative prompt: {o['negative_prompt']}\n" if o["negative_prompt"] else ""
    return f"{prompt}\n{negative}" + ", ".join(f"{k}: {quote(v)}" for k, v in values.items())
