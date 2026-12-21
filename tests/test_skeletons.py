"""The model files' skeletons (``skeletons.py``), for each file present: the committed skeleton is the file's own, and
the readers (``hf_model.open_weights``) see the same model in the file and in its stand-in of the skeletons' tree (a
directory of JSON files alone, a pipeline's: its files only): the metadata, the vocabulary's length, the tensors' types
and shapes in order, a checkpoint's PARO linears and computed tensors, ``VALUED``'s values (the vocabulary's strings,
the merges and the chat templates aside). No NPU."""

import json
import os

import numpy as np
import pytest

from artlite.gguf_model import _SPLIT_NAME
from artlite.hf_model import is_checkpoint, open_weights
from artlite.model_config import MODELS_DIR

from . import skeletons as sk


def _meta(g: object) -> dict:
    """A reader's metadata without the vocabulary and the chat templates."""
    return {k: v for k, v in g.meta.items()
            if not k.startswith("tokenizer.chat_template") and not (k.startswith("tokenizer.") and np.ndim(v))}


def _ids(skel: dict) -> dict:
    """A skeleton with its GGUF tensor types as ggml's ids: one written before the reader named a type (the id)
    describes the same file as one written after (the name)."""
    if "tensors" in skel:
        skel["tensors"] = [[t[0], sk._TENSOR_IDS.get(t[1], t[1]), *t[2:]] for t in skel["tensors"]]
    return skel


@pytest.mark.parametrize("rel", [rel for _, rel in sk.skeletons()])
def test_skeleton(rel: str) -> None:
    real = os.path.join(MODELS_DIR, rel)
    if not os.path.exists(real):
        pytest.skip(f"{real} missing")
    with open(sk.file_of(rel), encoding="utf-8") as f:
        assert _ids(json.load(f)) == _ids(json.loads(sk.dumps(sk.capture(rel)))), \
            f"{rel} changed: python -m tests.skeletons add {rel}"
    split = _SPLIT_NAME.match(os.path.basename(real))
    if split and int(split.group(2)) != 1:  # (a later file of a split model: read with its first)
        return
    if os.path.isdir(real) and not is_checkpoint(real):  # (JSON files alone, which a checkpoint beside them reads: a
        return  # pipeline's model_index.json, its tokenizer's)
    a, b = open_weights(real), open_weights(sk.path(real))
    assert (a.arch, a.string_count("tokenizer.ggml.tokens")) == (b.arch, b.string_count("tokenizer.ggml.tokens"))
    ma, mb = _meta(a), _meta(b)
    assert list(ma) == list(mb)
    for k, v in ma.items():
        assert np.array_equal(v, mb[k]) if np.ndim(v) else v == mb[k], k
    assert [(n, d, t, nb) for n, (d, t, _, nb) in a.tensor_info.items()] == \
        [(n, d, t, nb) for n, (d, t, _, nb) in b.tensor_info.items()]
    assert [(a.is_paro(n), a.computed(n)) for n in a.tensor_info] == \
        [(b.is_paro(n), b.computed(n)) for n in b.tensor_info]
    assert getattr(a, "paro_bits", 0) == getattr(b, "paro_bits", 0)
    for n in sk.VALUED:
        if n in a.tensor_info:
            assert np.array_equal(a.tensor(n).raw, b.tensor(n).raw), n

