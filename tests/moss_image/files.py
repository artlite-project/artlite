"""MOSS-Image's files: the checkpoint's directories, the VAE's, the 9B text encoder's GGUF file, and the environment's
overrides.

A test skips where a file it needs is absent (the checkpoint is not in the repository: ``AGENTS.md``, no file holds a
copy of the weights). The environment overrides each path:

    MOSS_IMAGE_CKPT     the exported transformer directory (``transformer/``: the tests of the DiT alone)
    MOSS_IMAGE_VAE      a python with torch and diffusers (``tests/moss_image/moss_vae.py``: the CPU reference decode)
    ARTLITE_MOSS_TEXT   the text encoder's GGUF file (``settings.MOSS_TEXT``: Qwen3.5-9B Q4_K_M)
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from artlite import settings
from artlite.model_config import model_path, moss_image_dir

PROMPT = "A red apple on a wooden table, soft daylight, photorealistic"  # (the reference image's)
NEGATIVE = ""  # (the card's example: the empty string)
STEPS = 8  # (the reference image's sampling steps)
GUIDANCE = 3.0  # (the official pipeline's guidance scale)
SIZE_512 = 512
SIZE_1024 = 1024
TEXT_PAD = 64  # (the text rows the joint sequence carries)
IMAGE_512_SHA256 = "0804fc11f82b75bf0f8ed30d0498bb77a3e89022aefa9a7e1d7bcfbb057dd8ab"  # (the 512 x 512 apple)
REF_1024 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "refs", "moss_image", "apple_1024.png")
SHARDS = tuple(f"diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))


def env(name: str) -> str:
    """An environment variable, ``~`` expanded (empty: unset)."""
    return os.path.expanduser(os.environ.get(name, ""))


def pipeline_dir() -> str:
    """The diffusers directory of MOSS-Image (skip: absent): ``model_index.json``, ``transformer/``, ``vae/``."""
    path = moss_image_dir()
    if not os.path.isfile(os.path.join(path, "model_index.json")):
        pytest.skip(f"{path}: the checkpoint is absent")
    return path


def checkpoint() -> str:
    """The exported transformer directory (``MOSS_IMAGE_CKPT``: skip when absent or incomplete)."""
    path = env("MOSS_IMAGE_CKPT") or model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer")
    if not os.path.isdir(path):
        pytest.skip(f"no MOSS-Image DiT checkpoint at {path}")
    missing = [s for s in SHARDS if not os.path.isfile(os.path.join(path, s))]
    if missing:
        pytest.skip(f"checkpoint shards not finished: {', '.join(missing)} (.incomplete?)")
    return path


def vae_dir() -> str:
    """The checkpoint's ``vae/`` directory (skip: absent)."""
    path = model_path("OpenMOSS-Team/MOSS-Image-SFT/vae")
    if not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip(f"{path}: the VAE's directory is absent")
    return path


def text_model() -> str:
    """The 9B text encoder's GGUF file (``ARTLITE_MOSS_TEXT`` / ``settings.MOSS_TEXT``; skip: absent)."""
    path = model_path(settings.MOSS_TEXT.get())
    if not os.path.isfile(path):
        pytest.skip(f"{path}: the text encoder's GGUF file is absent (ARTLITE_MOSS_TEXT)")
    return path


def text_rows() -> tuple[np.ndarray, np.ndarray] | None:
    """The two branches' pre-made rows (``MOSS_IMAGE_TEXT``: a directory with ``text_pos.npy`` / ``text_neg.npy``) or
    None (the pipeline's own encoder)."""
    path = env("MOSS_IMAGE_TEXT")
    if not path or not os.path.isdir(path):
        return None
    pos = np.load(os.path.join(path, "text_pos.npy"))
    neg = np.load(os.path.join(path, "text_neg.npy"))
    return pos, neg


def cos(a: np.ndarray, b: np.ndarray) -> float:
    """The cosine of two arrays' rows (float64)."""
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """The peak signal-to-noise ratio of two images in [0, 1] (dB)."""
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return float("inf") if mse == 0.0 else float(10 * np.log10(1.0 / mse))
