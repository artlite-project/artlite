"""Model files of random weights: a committed skeleton's header (``skeletons.py``) with tensors of other types, random
values (``tensors.random_tensor``) in the tensors a test reads and a hole as the rest. The operators run on them in a
real model's shapes and in formats of which no model file is at hand."""

import hashlib
import json
import math
import os
import re

from artlite.gguf_model import _BLOCKS
from artlite.model_config import MODELS_DIR

from . import skeletons, tensors

ALIGN = 32  # (GGUF's default alignment of a tensor's data)


def random_gguf(model: str, *, types: dict[str, str], fill: str) -> str:
    """A GGUF file with the header of ``model`` (a models dir path that has a skeleton), written once into the cache:
    ``types``: a pattern of tensor names -> the type of those it matches; ``fill``: the pattern of the tensors with
    random values (the others read as zeros)."""
    rel = os.path.relpath(model, MODELS_DIR)
    with open(skeletons.file_of(rel), encoding="utf-8") as f:
        text = f.read()
    h = hashlib.sha256(repr((rel, text, sorted(types.items()), fill)).encode())
    for module in (__file__, skeletons.__file__, tensors.__file__):
        with open(module, "rb") as f:
            h.update(f.read())

    def write(directory: str) -> None:
        skel, end = json.loads(text), 0
        for t in skel["tensors"]:
            t[1] = next((q for pattern, q in types.items() if re.search(pattern, t[0])), t[1])
            per, nbytes = _BLOCKS[t[1]]
            t[3] = end
            end += -(-math.prod(t[2]) // per * nbytes // ALIGN) * ALIGN
        skel["data"] = end
        path = os.path.join(directory, os.path.basename(rel))
        skeletons.write_gguf(path, skel)
        base = os.path.getsize(path) - end
        with open(path, "r+b") as f:
            for i, (name, qtype, dims, off, *_) in enumerate(skel["tensors"]):
                if re.search(fill, name):
                    f.seek(base + off)
                    f.write(tensors.random_tensor(qtype, math.prod(dims[1:]), dims[0], i).raw.tobytes())

    return os.path.join(skeletons.written_once(h.hexdigest()[:16], f"random {rel}", write), os.path.basename(rel))
