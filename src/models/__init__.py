"""Artlite's models: a package per GGUF architecture (the model on the NPU and its host side: tokenizer, chat
template, the inputs the host computes) or diffusers pipeline, what they share (``model``, ``npu_model``,
``overlay_model``, ``speculative``, ``sampling``, ``templating``, ...) and the command lines (``cli``: ``artlite-cli``;
``bench``: ``artlite-bench``; ``server``: ``artlite-server``, an OpenAI-compatible server with a web chat, or an
image pipeline's server).

``open_model`` reads a GGUF file's architecture from its metadata (``general.architecture``; a dense MiniCPM5's, whose
is ``llama``: ``minicpm5``, by its vocabulary; a Hugging Face checkpoint directory: the GGUF architecture it opens as,
``artlite.hf_model``) and opens it with the ``Model`` of its package;
``pipeline_class`` is the pipeline class of a diffusers directory (its ``model_index.json``), which ``open_pipeline``
opens. A pipeline reads its configurations when it opens and its networks at ``load()`` (or its first run); its
``check_request(**options)`` refuses a request that ``txt2img(prompt, **options)`` would refuse before anything
runs, ``txt2img`` returns a ``Txt2Img``, and ``samplers`` names its samplers. ``check_options`` checks a command's or
a request's options against both.

Which architecture opens which package: ``ARCHITECTURES`` and ``PIPELINES`` below; the tested files:
``docs/models/README.md``.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.hf_model import architecture as hf_architecture
from artlite.hf_model import is_checkpoint

from .model import Model

if TYPE_CHECKING:
    from .moss_image.pipeline import MossImage
    from .sd15.pipeline import StableDiffusion

# architecture -> (module, Model subclass), imported on use
ARCHITECTURES = {
    "llama": ("models.llama.llama", "Llama"),
    "qwen3": ("models.llama.qwen3", "Qwen3"),
    "vllm-decision2": ("models.llama.qwen3", "Qwen3"),
    "gemma4": ("models.gemma4.gemma", "Gemma"),
    "qwen35": ("models.qwen35.qwen", "Qwen"),
    "qwen35moe": ("models.qwen35.qwen", "Qwen"),
    "qwen4exp": ("models.qwen35.qwen", "Qwen"),
    "lfm3": ("models.lfm.lfm", "Lfm"),
    "spark2_5": ("models.spark.spark", "Spark"),
    "flint": ("models.flint.flint", "Flint"),
    "inkling2_loop": ("models.inkling2.inkling", "Inkling"),
    "inkling2": ("models.inkling2.inkling", "Inkling"),
    "moss": ("models.moss.moss", "Moss"),
    "gpt-oss": ("models.gpt_oss.gpt_oss", "GptOss"),
    "minicpm5_moe": ("models.minicpm5.minicpm5", "MiniCPM5"),
    "minicpm5": ("models.minicpm5.dense", "MiniCPM5Dense"),  # (its files': ``llama``)
}
# diffusers pipeline class (``_class_name`` of model_index.json) -> (module, class), imported on use
PIPELINES = {
    "StableDiffusionPipeline": ("models.sd15.pipeline", "StableDiffusion"),
    "MOSSImagePipeline": ("models.moss_image.pipeline", "MossImage"),
}


def architecture(path: str) -> str:
    """The architecture of a GGUF file (``general.architecture``: ``llama``, ``gemma4``, ...; ``minicpm5`` for a
    ``llama`` file with MiniCPM5's vocabulary: ``minicpm5.dense``) or of a Hugging Face checkpoint directory (the GGUF
    architecture it opens as: ``artlite.hf_model``)."""
    if is_diffusers(path):
        raise ValueError(f"{path}: a diffusers pipeline, not a GGUF file")
    if is_checkpoint(path):
        return hf_architecture(path)
    if os.path.isdir(path):
        raise ValueError(f"{path}: a directory without config.json and safetensors (not a checkpoint)")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: no such file")
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
    gguf = GGUFFile(path)
    if gguf.arch == "llama":
        from .minicpm5.dense import is_minicpm5

        if is_minicpm5(gguf):
            return "minicpm5"
    return str(gguf.arch)


def model_class(arch: str) -> type[Model]:
    """The ``Model`` subclass of an architecture."""
    if arch not in ARCHITECTURES:
        raise NotImplementedError(f"architecture {arch!r} is not supported (supported: {', '.join(ARCHITECTURES)})")
    module, name = ARCHITECTURES[arch]
    return getattr(importlib.import_module(module), name)


def open_model(path: str, *, chat_template: str | None = None, **options: object) -> Model:
    """Open a GGUF file or a Hugging Face checkpoint directory with the ``Model`` of its architecture; ``chat_template``: a Jinja chat template in place of the
    file's (``Model.chat_template``); ``options``: that class's keyword arguments (one given as False or "none": where
    the class has it, a value that turns a feature off applies to every model, ``spec_type="none"`` to one without a
    drafter)."""
    arch = architecture(path)
    try:
        cls = model_class(arch)
    except NotImplementedError as e:
        raise NotImplementedError(f"{path}: {e}") from None
    params = inspect.signature(cls).parameters
    unknown = {k for k, v in options.items() if k not in params and v is not False and v != "none"}
    if unknown:
        raise ValueError(f"{cls.name} has no option {', '.join(sorted(unknown))}")
    model = cls(path, **{k: v for k, v in options.items() if k in params})
    model.chat_template = chat_template
    return model


def is_diffusers(path: str) -> bool:
    """A diffusers model directory (``model_index.json``)."""
    return os.path.isfile(os.path.join(path, "model_index.json"))


def pipeline_class(path: str) -> type[StableDiffusion | MossImage]:
    """The class of a diffusers directory's pipeline (``_class_name`` of its model_index.json)."""
    with open(os.path.join(path, "model_index.json")) as f:
        name = json.load(f).get("_class_name")
    if name not in PIPELINES:
        raise NotImplementedError(f"{path}: pipeline {name!r} is not supported (supported: {', '.join(PIPELINES)})")
    module, cls = PIPELINES[name]
    return getattr(importlib.import_module(module), cls)


def open_pipeline(path: str, *, text_encoder: str | None = None,
                  lora: str | None = None) -> StableDiffusion | MossImage:
    """The pipeline of a diffusers directory (``pipeline_class``), with ``text_encoder`` as its text encoder's file
    (``--text-encoder``) and ``lora``'s files merged into its denoiser (``--lora``; ValueError: the pipeline takes no
    such option)."""
    cls = pipeline_class(path)
    load = {k: v for k, v in (("text_encoder", text_encoder), ("lora", lora)) if v}
    if unknown := load.keys() - inspect.signature(cls).parameters.keys():
        raise ValueError(f"{cls.name} has no option {', '.join('--' + k.replace('_', '-') for k in sorted(unknown))}")
    return cls(path, **load)


def check_options(pipe: StableDiffusion | MossImage, options: Mapping[str, Any], *,
                  names: Mapping[str, str] | None = None) -> None:
    """ValueError for what ``pipe.txt2img(prompt, **options)`` would refuse before anything runs: an option it does
    not take (``names``: how the caller spells it) and what ``check_request`` refuses."""
    takes = inspect.signature(pipe.txt2img).parameters
    if unknown := [(names or {}).get(name, name) for name in options if name not in takes]:
        raise ValueError(f"{pipe.name} has no option {', '.join(unknown)}")
    checks = inspect.signature(pipe.check_request).parameters
    pipe.check_request(**{name: value for name, value in options.items() if name in checks})


@dataclass
class Txt2Img:
    """A text-to-image run's images, what it ran, and where the time went."""

    images: list[np.ndarray]  # (H, W, 3) uint8 per image (none when the run's output is latents)
    latents: np.ndarray  # (B, C, h, w) fp32: the sampler's result
    seed: int  # (the noise's: a drawn one for seed -1)
    steps: int  # (the steps run: MOSS-Image's snapped grid may run fewer than asked)
    tokens: list[tuple[int, int]]  # (per prompt: its tokens the text encoder read, its tokens before the cut)
    params: dict[str, Any]  # (the options the run took, defaults included: ``txt2img``'s names)
    t_text: float  # seconds: text encoder
    t_first: float  # the first step (its programs built where a size runs for the first time)
    t_steps: float  # every step, the first's included
    t_vae: float  # VAE decoder
