"""MiniCPM5 files the model cannot run (models.minicpm5.minicpm5): each ends at the opening, before any weight is
packed, in an error that names the file and the reason. The files: the official Q4_K_M's header (its skeleton) with one
thing changed (no NPU)."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import MODELS_DIR, MiniCPM5Config, minicpm5_gguf
from models import open_model

from .. import skeletons

Skeleton = dict[str, list]
_ARCH = "minicpm5_moe."
_I8 = 24  # (a ggml type by its id, for the packed experts)


def _drop_meta(*keys: str) -> Callable[[Skeleton], None]:
    def change(s: Skeleton) -> None:
        assert set(keys) <= {m[0] for m in s["meta"]}
        s["meta"] = [m for m in s["meta"] if m[0] not in keys]
    return change


def _set_meta(key: str, value: object, *, kind: str = "UINT32") -> Callable[[Skeleton], None]:
    def change(s: Skeleton) -> None:
        s["meta"] = [m for m in s["meta"] if m[0] != key] + [[key, kind, value]]
    return change


def _retype(suffix: str, qtype: str | int) -> Callable[[Skeleton], None]:
    def change(s: Skeleton) -> None:
        hits = [t for t in s["tensors"] if t[0].endswith(suffix)]
        assert hits, suffix
        for t in hits:
            t[1] = qtype
    return change


def _drop_tensor(name: str) -> Callable[[Skeleton], None]:
    def change(s: Skeleton) -> None:
        assert name in {t[0] for t in s["tensors"]}
        s["tensors"] = [t for t in s["tensors"] if t[0] != name]
    return change


def _pack_experts(s: Skeleton) -> None:
    """The experts of every MoE layer as one I8 tensor per layer (the expert_major_packed layout)."""
    exps = (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")
    packed = [[t[0].replace(exps[0], ".moe_exps_packed.weight"), _I8, [1024], t[3]]
              for t in s["tensors"] if t[0].endswith(exps[0])]
    s["tensors"] = [t for t in s["tensors"] if not t[0].endswith(exps)] + packed


def _file(tmp_path: Path, change: Callable[[Skeleton], None] | None) -> str:
    """The official Q4_K_M's header with ``change``, and a hole as its data."""
    with open(skeletons.file_of(os.path.relpath(minicpm5_gguf(), MODELS_DIR)), encoding="utf-8") as f:
        skel = json.load(f)
    if change is not None:
        change(skel)
    path = str(tmp_path / "crafted.gguf")
    skeletons.write_gguf(path, skel)
    return path


# name -> (the change, the error, its reason)
REFUSED: dict[str, tuple[Callable[[Skeleton], None], type[Exception], str]] = {
    "q4_1-downs": (_retype(".ffn_down_exps.weight", "Q4_1"), NotImplementedError, "no decode kernel of row groups"),
    "gate-up-formats": (_retype(".ffn_up_exps.weight", "Q3_K"), NotImplementedError, "one tile format per block"),
    "packed-experts": (_pack_experts, NotImplementedError, "moe_exps_packed"),
    "tied-head": (_drop_tensor("output.weight"), NotImplementedError, r"no output\.weight"),
    "no-tensor": (_drop_tensor("blk.3.attn_q.weight"), ValueError, r"no tensor blk\.3\.attn_q\.weight"),
    "unknown-type": (_retype("blk.3.attn_q.weight", 99), NotImplementedError, "type99 is not supported"),
    **{f"no-{key}": (_drop_meta(_ARCH + key), ValueError, f"no {_ARCH}{key}".replace(".", r"\."))
       for key in ("leading_dense_block_count", "expert_shared_count", "attention.key_length", "expert_weights_scale")},
    **{f"no-{key}": (_drop_meta(f"tokenizer.ggml.{key}"), ValueError, rf"no tokenizer\.ggml\.{key}")
       for key in ("eos_token_id", "bos_token_id")},
    "value-length": (_set_meta(_ARCH + "attention.value_length", 64), NotImplementedError, "values of 64"),
    "kv-heads": (_set_meta(_ARCH + "attention.head_count_kv", 4), NotImplementedError, "over 4 KV heads"),
    **{f"{E}-experts": (_set_meta(_ARCH + "expert_count", E), NotImplementedError, f"16 of {E} experts")
       for E in (8, 80, 256)},
    "24-of-160-experts": (_set_meta(_ARCH + "expert_used_count", 24), NotImplementedError, "24 of 160 experts"),
    "expert-ffn": (_set_meta(_ARCH + "expert_feed_forward_length", 384), NotImplementedError, "experts of 384"),
    "no-shared-expert": (_set_meta(_ARCH + "expert_shared_count", 0), NotImplementedError, "shared expert of 0"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_refused(tmp_path: Path, name: str) -> None:
    change, error, reason = REFUSED[name]
    path = _file(tmp_path, change)
    with mock.patch("models.minicpm5.minicpm5.WeightBuffer") as weights, pytest.raises(error, match=reason) as e:
        open_model(path)
    assert path in str(e.value) and not weights.called


def test_end_of_generation_ids(tmp_path: Path) -> None:
    """The header unchanged but for ``tokenizer.ggml.eog_token_ids``: it reads, and the listed ids end a generation."""
    path = _file(tmp_path, _set_meta("tokenizer.ggml.eog_token_ids", [5], kind="INT32[]"))
    assert 5 in MiniCPM5Config.from_gguf(GGUFFile(path)).eos_token_ids
