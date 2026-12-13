"""``Model``'s declarations against the apps' model files, from their skeletons (``skeletons.py``: no model files, no
NPU): each model's markers (``Model.markers``) are special tokens of its files, which the parsers of its text then find
only as those tokens (``Model.marks``)."""

import json
import os

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from models import model_class
from models.tokenizer import T_CONTROL, T_USER

from . import skeletons as sk
from .apps import APPS

FILES = sorted({path for path, _ in APPS.values() if path.endswith(".gguf")})
# the markers a file has as no token, which stay text (``Marks``; llama.cpp's literals): an embedding model's vocabulary,
# from before Qwen3's thoughts
TEXT = {"Qwen3-Embedding-4B-Q4_K_M.gguf": {"<think>", "</think>"}}


@pytest.mark.parametrize("path", FILES, ids=[os.path.basename(p) for p in FILES])
def test_markers(path: str) -> None:
    g = GGUFFile(sk.path(path))
    types = np.asarray(g.meta["tokenizer.ggml.token_type"])
    special = json.loads(g.strings_json("tokenizer.ggml.tokens", np.flatnonzero((types == T_CONTROL) | (types == T_USER))))
    markers = model_class(g.meta["general.architecture"]).markers
    assert set(markers) - set(special) == TEXT.get(os.path.basename(path), set())
