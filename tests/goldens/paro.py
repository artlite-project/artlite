"""A checkpoint's reference GGUF for llama.cpp: a PARO checkpoint's (``artlite.paro``) pseudo-quantized model, an F32
GGUF whose every PARO linear is the plain linear it computes, W_eff = W M^T (W = s (q - z), M the exact fp64 matrix of its input transform), every other
tensor as the virtual GGUF has it (``artlite.hf_model``, whose metadata and names llama.cpp's converter agrees with:
tests/test_hf_model.py), so that llama.cpp runs the PARO model exactly (``goldens.text.golden`` on the file; Gemma 4:
``tests/gemma4/cpu.py``). Written tensor by tensor (an 8B's F32 file is 32 GB: large models get F16 tensors, or a slice
of their first layers as a model of that many, Gemma's per-layer tables cut to them and its layers' KV sharing to the
slice's: a 27B's F16 file would be 54 GB); an unquantized checkpoint's conversion with its BF16 matrices as stored
(``bf16``: what llama.cpp's converter writes of it, e.g. MOSS-Image's Qwen3.5-9B text encoder, which it does not
convert: 16.8 GB).

The file is the input of references, not one: it is written into a temporary folder (``tempfile``: ``TMPDIR``) only
when a reference that runs on it is missing (Qwen3.5-0.8B's 3 GB in ~20 s, a 27B's slice of 9 GB in ~70 s), and
removed when the next one is written or the process exits. Its references are cached under its name in
``tests/refs/<name>/``; their tokens come from a GGUF of its metadata alone (``PseudoGguf.tokenize``)."""

import dataclasses
import os
import tempfile

import gguf
import numpy as np

from artlite.hf_model import HfModel
from artlite.paro import ParoTensor

from .. import common
from ..llama_cpp import llama_tokenize

_KEPT: dict[str, tempfile.TemporaryDirectory] = {}  # (the folder of the last file written, by its name: one at a time)


class PseudoGguf:
    """The pseudo-quantized GGUF of a PARO checkpoint directory (``f16``: F16 tensors; ``layers``: its first layers
    only, a model of that many layers without an MTP block; ``bf16``: the BF16 tensors as stored). ``name``: its
    references' key, from the checkpoint files' identity, the options and this module's source."""

    def __init__(self, path: str, *, f16: bool = False, bf16: bool = False, layers: int = 0) -> None:
        self.hf = HfModel(path)
        self.f16, self.bf16, self.layers = f16, bf16, layers
        ident = [(n, os.path.getsize(f), os.path.getmtime(f)) for n, (f, _) in enumerate(self.hf.files)]
        key = (os.path.basename(os.path.normpath(path)), ident, f16) + ((layers,) if layers else ()) + \
            (("bf16",) if bf16 else ())
        self.name = os.path.basename(common.ref_entry(path, "pseudo", key, common.source_version([__file__])))

    def tokenize(self, text: str) -> list[int]:
        """llama.cpp's token ids of a text (``llama_tokenize``: llama-tokenize loads the vocabulary alone, from a GGUF of
        the file's metadata)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "vocab.gguf")
            w = gguf.GGUFWriter(path, self.hf.arch)
            self.hf.adapter.write_metadata(w)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_ti_data_to_file()
            w.close()
            return llama_tokenize(path, text)

    def file(self) -> str:
        """The file's path, written on first use (the previous file removed)."""
        if self.name not in _KEPT:
            for d in _KEPT.values():
                d.cleanup()
            _KEPT.clear()
            d = tempfile.TemporaryDirectory(prefix="artlite-pseudo-")
            self._write(os.path.join(d.name, f"{self.name}.gguf"))
            _KEPT[self.name] = d
        return os.path.join(_KEPT[self.name].name, f"{self.name}.gguf")

    def _write(self, out: str) -> None:
        hf, layers = self.hf, self.layers
        w = gguf.GGUFWriter(out, hf.arch)
        hf.adapter.write_metadata(w)
        names = sorted(hf.tensor_info)
        if layers:  # (the slice: its block count, its per-layer arrays cut, no MTP block, the other layers' tensors left out)
            kv = w.kv_data[0]
            n = kv[f"{hf.arch}.block_count"].value
            for k, v in list(kv.items()):
                if v.type == gguf.GGUFValueType.ARRAY and len(v.value) == n:
                    kv[k] = dataclasses.replace(v, value=v.value[:layers])
            shared = f"{hf.arch}.attention.shared_kv_layers"  # (Gemma 4: the layers that share a cache, at the end)
            own = n - kv[shared].value if shared in kv else n
            for k, v in ((f"{hf.arch}.block_count", layers), (f"{hf.arch}.nextn_predict_layers", 0),
                         (shared, max(0, layers - own))):
                if k in kv:
                    kv[k] = dataclasses.replace(kv[k], value=v)
            names = [n for n in names if not n.startswith("blk.") or int(n.split(".")[1]) < layers]
        shapes = {n: tuple(reversed(hf.tensor_info[n][0])) for n in names}
        # (Gemma 4's per-layer tables: the slice's layers' rows of 256 each)
        npl = int(hf.meta.get(f"{hf.arch}.embedding_length_per_layer_input", 0))
        cut = {"per_layer_token_embd.weight": 1, "per_layer_model_proj.weight": 0} if layers and npl else {}
        for n, axis in cut.items():
            shapes[n] = tuple(layers * npl if i == axis else d for i, d in enumerate(shapes[n]))
        # (f16: the matrices llama.cpp multiplies, the PARO linears' and the embeddings' and head's; the rest F32, e.g. a
        # GDN layer's conv weights, which its ssm_conv takes in F32 only)
        half = ("token_embd.weight", "output.weight", "per_layer_token_embd.weight", "per_layer_model_proj.weight")
        dts = {n: np.dtype(np.float16 if self.f16 and (hf.tensor_info[n][1].startswith("P") or n in half) else np.float32)
               for n in names}
        raw = {n for n in names if self.bf16 and hf.tensor_info[n][1] == "BF16"}  # (as stored: their bits)
        for n in names:
            if n in raw:
                w.add_tensor_info(n, shapes[n], np.dtype(np.uint16), 2 * int(np.prod(shapes[n])),
                                  raw_dtype=gguf.GGMLQuantizationType.BF16)
            else:
                w.add_tensor_info(n, shapes[n], dts[n], dts[n].itemsize * int(np.prod(shapes[n])))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        for n in names:
            t = hf.tensor(n)
            if n in raw:
                w.write_tensor_data(np.ascontiguousarray(t.raw, np.uint16).reshape(shapes[n]))
                continue
            if n in cut:  # (the slice's rows of a per-layer table, read in place: a whole one is 11 GB of fp32)
                a = np.asarray(t.raw)[:, :shapes[n][1]] if cut[n] else np.asarray(t.raw)[:shapes[n][0]]
            else:
                a = t.effective() if isinstance(t, ParoTensor) else t.dequantize()
            w.write_tensor_data(np.ascontiguousarray(a, dts[n]).reshape(shapes[n]))
        w.close()
