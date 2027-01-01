"""The model files the tests run: a size's file, and the tests' skip when it is missing; safetensors files they write."""

import json
import os
import struct
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from gguf import GGMLQuantizationType, quants

from artlite.gguf_model import GGUFFile
from artlite.model_config import (
    decision_gguf,
    llama_gguf,
    minicpm5_gguf,
    occamy_gguf,
    qwen3_gguf,
    qwen_gguf,
    swift_gguf,
    unsloth_mtp_gguf,
    unsloth_qwen_gguf,
)


def size_gguf(size: str) -> str:
    """The file a test runs for a size: lmstudio's Q4_K_M of it (``qwen_gguf``), "occamy": Occamy 1.0 APEX
    (``occamy_gguf``: Qwen3.6-35B-A3B's shapes in Q3_K, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q8_0 and F32 tensors), "kev": Kev-4B
    (``decision_gguf``: a hidden size of 2560, part of a K chunk; Q8_0 and Q4_K tensors), or "d3-lite" (``decision_gguf``:
    MiniCPM-V's shapes, every tensor Q8_0: gate / up tiles of 8 rows), "swift": Swift 1.5 (``swift_gguf``: Qwen3.8-27B's
    shapes in IQ4_XS, IQ3_S, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0 and F32 tensors), "ud-iq4xs" / "ud-iq3xxs" / "ud-iq1m":
    unsloth's Qwen3.8-27B UD-IQ4_XS (``unsloth_qwen_gguf``: IQ2_XS and IQ2_S tensors, gate and up of two formats in 24 layers)
    / UD-IQ3_XXS (14 tile formats, IQ1_S and IQ1_M FFN tensors in layers 0, 12 .. 15, 17) / UD-IQ1_M (no MTP block),
    "9B-mtp": unsloth's Qwen3.5-9B with its MTP block (``unsloth_mtp_gguf``: a column-major image, F32 alpha and beta),
    "35B-A3B-ggml": ggml-org's Qwen3.6-35B-A3B Q4_K_M (its shared experts in Q8_0: gate / up passes of half a SiLU group)."""
    if size == "35B-A3B-ggml":
        return qwen_gguf("Q4_K_M", "35B-A3B", org="ggml-org")
    if size == "9B-mtp":
        return unsloth_mtp_gguf("9B")
    if size in ("kev", "d3-lite"):
        return decision_gguf(size)
    if size == "swift":
        return swift_gguf()
    if size in ("ud-iq4xs", "ud-iq3xxs", "ud-iq1m"):
        return unsloth_qwen_gguf({"ud-iq4xs": "UD-IQ4_XS", "ud-iq3xxs": "UD-IQ3_XXS", "ud-iq1m": "UD-IQ1_M"}[size])
    return occamy_gguf() if size == "occamy" else qwen_gguf("Q4_K_M", size)


def require(*paths: str | None) -> None:
    """Skip the test unless every file exists (None: one that a helper such as ``inkling_mmproj_of`` did not find)."""
    for path in paths:
        if path is None or not os.path.exists(path):
            pytest.skip(f"{path or 'a model file'} missing")


def llama_path(quant: str, size: str) -> str:
    """The file of a Llama test case (``size`` "qwen3:<size>": a Qwen3 file, "minicpm5:<size>": MiniCPM5's ``quant`` of
    it, any other Llama's), or skip the test without it."""
    family, _, name = size.rpartition(":")
    path = {"qwen3": lambda: qwen3_gguf(name), "minicpm5": lambda: minicpm5_gguf(quant, name),
            "": lambda: llama_gguf(quant, name)}[family]()
    require(path)
    return path


def reencoded(path: str, types: dict[str, str], directory: Path) -> GGUFFile:
    """A GGUF file with some of its tensors in other types ({name: Q4_0, Q4_1, Q5_0, Q5_1 or Q8_0}: their values encoded
    again by ``gguf``'s quantizers), read from a second file in ``directory``."""
    g, second = GGUFFile(path), directory / "reencoded.bin"
    infos, at = {}, 0
    with second.open("wb") as f:
        for name, qtype in types.items():
            values = np.asarray(g.tensor(name).dequantize(), np.float32)
            raw = quants.quantize(values, GGMLQuantizationType[qtype]).tobytes()
            f.write(raw + bytes(-len(raw) % 32))
            infos[name] = (g.tensor_info[name][0], qtype, at, len(raw))
            at = f.tell()
    g.shards.append((str(second), np.memmap(second, np.uint8, "r")))
    for name, info in infos.items():
        g._place(name, info, len(g.shards) - 1)
    return g


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], meta: dict[str, str] | None = None) -> str:
    """A safetensors file (uint16: BF16) with the metadata ``meta``; its path."""
    kinds = {np.dtype(np.float64): "F64", np.dtype(np.float32): "F32", np.dtype(np.float16): "F16",
             np.dtype(np.uint16): "BF16", np.dtype(np.int32): "I32", np.dtype(np.int64): "I64",
             np.dtype(ml_dtypes.float8_e4m3fn): "F8_E4M3"}
    header, at = {"__metadata__": meta} if meta else {}, 0
    for name, a in tensors.items():
        header[name] = {"dtype": kinds[a.dtype], "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        at += a.nbytes
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(a.tobytes() for a in tensors.values()))
    return str(path)
