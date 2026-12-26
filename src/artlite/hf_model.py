"""Hugging Face checkpoints as model files: a directory of ``config.json``, safetensors (one file, or shards listed by
``model.safetensors.index.json``, a diffusers component's by ``diffusion_pytorch_model.safetensors.index.json``),
``tokenizer.json`` (with ``tokenizer_config.json``, ``generation_config.json``, ``chat_template.jinja``; a diffusers
pipeline's text encoder: in the pipeline's ``tokenizer/``) opens as a *virtual GGUF file* (``HfModel``, a
``GGUFFile``), so the models and their weight images take a checkpoint as they take a GGUF file (``open_weights``:
either, by the path).

The metadata is what llama.cpp's converter writes for the checkpoint (``convert_hf_to_gguf.py``,
``conversion/{llama,qwen}.py``): the architecture's keys from config.json, the vocabulary from tokenizer.json (the
tokens with their types, ``[PAD<i>]`` up to the config's ``vocab_size``) and gguf-py's ``SpecialVocab`` (merges,
special token ids, the chat template), the sampling defaults of generation_config.json. The tensors carry their GGUF
names and are read in place from the memory-mapped safetensors; the converter's transforms (Qwen3.5's norm offsets,
``A_log`` -> A, the conv1d squeeze, its V heads in tiled order) are computed on read as F32 (vectors) or in memory
(row permutations). Two differences: a Llama's Q / K rows stay in the checkpoint's rotate-half order (``unpermuted``;
the converter interleaves them and the weight images undo it, ``gguf_model.unpermute_rows``), and a Qwen3.5 GDN layer's
projections stay separate tensors (the converter concatenates attn_qkv and attn_gate, ssm_beta and ssm_alpha, which
``GGUFFile`` splits back).

Supported: ``Qwen3ForCausalLM`` (``qwen3``), ``LlamaForCausalLM`` (``llama``), ``Qwen3_5ForConditionalGeneration`` /
``Qwen3_5ForCausalLM`` (``qwen35``; its MTP block as the nextn layer), ``Qwen3_5Model`` (``qwen35`` without a head:
MOSS-Image's text encoder), ``Qwen3_5MoeForConditionalGeneration`` (``qwen35moe``), ``Gemma4ForConditionalGeneration``
/ ``Gemma4ForCausalLM`` (``gemma4``), ``MossTranscribeDiarizeForConditionalGeneration`` (``moss``), and a diffusers
component by its ``_class_name``: ``MOSSImageTransformer`` (``moss_image``, MOSS-Image's DiT).

A checkpoint's vision tower opens as the mmproj file the converter makes of it (``open_mmproj``, ``HfModel(mmproj=)``;
``--mmproj`` the checkpoint directory): Qwen3.5's / 3.6's (``model.visual.*``, ``conversion/qwen3vl.py``'s
``Qwen3VLVisionModel``: projector ``qwen3vl_merger``, the patch embedding's Conv3D as its two temporal kernels). MOSS-Transcribe-Diarize's audio tower
opens likewise (``model.whisper_encoder.*``, ``model.vq_adaptor.*``: a Whisper encoder's mmproj as the converter writes
ultravox's, projector ``moss``), its language model as architecture ``moss`` (``_Moss``).
"""

import dataclasses
import json
import math
import os
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass

import gguf
import numpy as np

from . import paro, transcribe_cpp
from .gguf_model import GGUFFile, QTensor

# safetensors dtypes -> (GGUF type, numpy dtype of the raw view)
_DTYPES = {"F32": ("F32", np.float32), "F16": ("F16", np.float16), "BF16": ("BF16", np.uint16),
           "I32": ("I32", np.int32), "I16": ("I16", np.int16), "I8": ("I8", np.int8), "U8": ("U8", np.uint8)}
# GGUF token types (llama.cpp's)
T_NORMAL, T_UNKNOWN, T_CONTROL, T_USER, T_UNUSED, T_BYTE = 1, 2, 3, 4, 5, 6


def is_checkpoint(path: str) -> bool:
    """A Hugging Face checkpoint directory (config.json and safetensors)."""
    return os.path.isfile(os.path.join(path, "config.json")) and bool(_shard_names(path))


def open_weights(path: str) -> GGUFFile:
    """A model file: a GGUF file (a transcribe.cpp file: its language model, ``transcribe_cpp``), or a checkpoint
    directory as its virtual GGUF file (``HfModel``)."""
    if os.path.isdir(path):
        return HfModel(path)
    g = GGUFFile(path)
    return transcribe_cpp.language_model(g) if transcribe_cpp.is_stt(g) else g


def open_mmproj(path: str) -> GGUFFile:
    """An mmproj file: a GGUF file (a transcribe.cpp file: its audio tower), or a checkpoint directory's vision or
    audio tower as its virtual mmproj (``HfModel(mmproj=)``)."""
    if os.path.isdir(path):
        return HfModel(path, mmproj=True)
    g = GGUFFile(path)
    return transcribe_cpp.tower(g) if transcribe_cpp.is_stt(g) else g


def has_vision_tower(path: str) -> bool:
    """Whether a checkpoint directory has a vision tower ``open_mmproj`` reads (from its config.json alone)."""
    try:
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
    except OSError:
        return False
    return bool(cfg.get("vision_config")) and _hf_arch(cfg) in _TOWERS


def model_files(path: str) -> list[str]:
    """The files of a model: a GGUF file, or a checkpoint directory's safetensors (a cache's key covers them)."""
    return [os.path.join(path, n) for n in _shard_names(path)] if os.path.isdir(path) else [path]


_INDEXES = ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json")


def _shard_names(path: str) -> list[str]:
    """The safetensors files of a checkpoint (its index's shards in order, else every ``*.safetensors``)."""
    for name in _INDEXES:
        if os.path.isfile(index := os.path.join(path, name)):
            with open(index) as f:
                return list(dict.fromkeys(json.load(f)["weight_map"].values()))
    if not os.path.isdir(path):
        return []
    return sorted(n for n in os.listdir(path) if n.endswith(".safetensors"))


def _hf_arch(config: dict) -> str:
    """The class a config.json names: its ``architectures``' first, else a diffusers component's ``_class_name``."""
    return (config.get("architectures") or [""])[0] or config.get("_class_name") or ""


@dataclass(frozen=True)
class _Entry:
    """A tensor of a checkpoint: the GGUF type of its raw view, its shape as the checkpoint has it, and where its bytes
    are (shard index, offset in the shard, bytes); or ``compute``: an array computed on read (``shape`` its shape)."""

    qtype: str
    shape: tuple[int, ...]
    shard: int = -1
    offset: int = 0
    nbytes: int = 0
    compute: Callable[[], np.ndarray] | None = None
    paro: str = ""  # (a PARO linear: its checkpoint name's prefix; ``ParoTensor``)
    rows_of: np.ndarray | None = None  # (PARO) its rows / groups in another order (``ParoTensor``)
    groups_of: np.ndarray | None = None
    experts: int = 0  # (PARO experts stacked: ``paro`` a prefix with "{e}", ``rot`` their shared rotation's; ``ParoExperts``)
    rot: str = ""
    source: "_Entry | None" = None  # (a computed tensor's checkpoint tensor: its pages, given back by ``release``)


class HfModel(GGUFFile):
    """A checkpoint directory as a GGUF file (module docstring): ``meta``, ``tensor_info`` and ``tensor`` in GGUF
    naming; ``hparams``: the config (a multimodal config's ``text_config`` merged in); ``config``: config.json as it
    is; ``files``: the shards and their mappings."""

    unpermuted = True  # (a Llama's Q / K rows in rotate-half order: module docstring)

    def __init__(self, path: str, *, mmproj: bool = False):
        """``mmproj``: the checkpoint's vision or audio tower as its mmproj (module docstring)."""
        self.path = path
        with open(os.path.join(path, "config.json")) as f:
            self.config = json.load(f)
        self.hparams = {**self.config, **self.config.get("text_config", {})}
        qc = self.config.get("quantization_config") or self.hparams.get("quantization_config")
        self.paro_bits = self.paro_group = 0  # (a PARO checkpoint's: ``artlite.paro``)
        if qc:
            if qc.get("quant_method") != "paroquant":
                raise NotImplementedError(f"{path}: quantization method {qc.get('quant_method')!r} (Artlite runs "
                                          f"unquantized and ParoQuant checkpoints)")
            self.paro_bits, self.paro_group = paro.check_config(path, qc)
        hf_arch = _hf_arch(self.config)
        table = _TOWERS if mmproj else _ADAPTERS
        if hf_arch not in table:
            raise NotImplementedError(f"{path}: Hugging Face architecture {hf_arch!r} is not supported{' (a tower)' if mmproj else ''} "
                                      f"(supported: {', '.join(table)})")
        self._shards: list[tuple[str, np.memmap]] = []
        self._hf: dict[str, _Entry] = {}
        for name in _shard_names(path):
            self._read_header(os.path.join(path, name))
        self.adapter = table[hf_arch](self)
        self.arch = self.adapter.arch
        self._entries: dict[str, _Entry] = {}
        for name in self._hf:
            for gname, e in self.adapter.tensors(name):
                self._entries[gname] = e
        for gname, e in self.adapter.extra():
            self._entries[gname] = e
        self.meta, self._strings = self.adapter.metadata()
        self._string_arrays = {k: (0, len(v)) for k, v in self._strings.items()}
        self.tensor_info = {n: (tuple(reversed(e.shape)) or (1,), e.qtype, e.offset if e.compute is None else -1,
                                e.nbytes) for n, e in self._entries.items()}

    def _read_header(self, path: str) -> None:
        data = np.memmap(path, dtype=np.uint8, mode="r")
        (n,) = struct.unpack_from("<Q", data, 0)
        header = json.loads(bytes(data[8:8 + n]))
        header.pop("__metadata__", None)
        shard = len(self._shards)
        self._shards.append((path, data))
        for name, e in header.items():
            if e["dtype"] not in _DTYPES:
                raise NotImplementedError(f"{path}: {name}: safetensors dtype {e['dtype']}")
            qtype, dt = _DTYPES[e["dtype"]]
            begin, end = e["data_offsets"]
            shape = tuple(e["shape"])
            if end - begin != math.prod(shape) * np.dtype(dt).itemsize:
                raise ValueError(f"{path}: {name}: a byte range that does not fit the shape")
            self._hf[name] = _Entry(qtype, shape, shard, 8 + n + begin, end - begin)

    # -- the checkpoint's tensors by their Hugging Face names

    def hf_names(self) -> list[str]:
        return list(self._hf)

    def hf_array(self, name: str) -> np.ndarray:
        """A tensor of the checkpoint as it is stored (its shape, BF16 as uint16), read in place."""
        return self._array(self._hf[name])

    def hf_f32(self, name: str) -> np.ndarray:
        """A tensor of the checkpoint as float32 (a copy)."""
        e = self._hf[name]
        a = self._array(e)
        return (a.astype(np.uint32) << 16).view(np.float32) if e.qtype == "BF16" else a.astype(np.float32)

    def _array(self, e: _Entry) -> np.ndarray:
        if e.compute is not None:
            return e.compute()
        data = self._shards[e.shard][1]
        dt = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I32": np.int32, "I16": np.int16,
              "I8": np.int8, "U8": np.uint8}[e.qtype]
        return data[e.offset:e.offset + e.nbytes].view(dt).reshape(e.shape)

    # -- GGUFFile

    @property
    def files(self) -> list[tuple[str, np.ndarray]]:
        return list(self._shards)

    def _mapped(self, name: str) -> tuple[np.ndarray, int, int] | None:
        e = self._entries[name]
        return None if e.compute is not None else (self._shards[e.shard][1], e.offset, e.nbytes)

    def tensor_file(self, name: str) -> tuple[str, np.ndarray] | None:
        e = self._entries[name]
        return None if e.compute is not None or e.paro else self._shards[e.shard]

    def computed(self, name: str) -> bool:
        return self._entries[name].compute is not None

    def is_paro(self, name: str) -> bool:
        return bool(self._entries[name].paro)

    def _sources(self, name: str) -> list[tuple[np.ndarray, int, int | None]]:
        e = self._entries[name]
        if e.compute is not None:  # (the checkpoint tensor it is computed from)
            s = e.source
            return [] if s is None or s.shard < 0 else [(self._shards[s.shard][1], s.offset, s.nbytes)]
        if not e.paro:
            return super()._sources(name)
        hf = [f"{p}.{c}" for p in ([e.paro.format(e=i) for i in range(e.experts)] if e.experts else [e.paro])
              for c in _PARO_CODES]
        return [(self._shards[x.shard][1], x.offset, x.nbytes) for x in (self._hf[n] for n in hf if n in self._hf)]

    def strings(self, key: str, first: int = 0) -> list[str]:
        return self._strings[key][first:]

    def strings_json(self, key: str, ids: np.ndarray | None = None) -> bytes:
        s = self._strings[key]
        out = s if ids is None else {s[int(i)]: int(i) for i in ids}
        return json.dumps(out, ensure_ascii=False).encode()

    def tensor(self, name: str) -> QTensor:
        e = self._entries[name]
        if e.paro:
            return self._paro(name, e)
        a = self._array(e)
        if a.ndim < 2:
            a = a.reshape(1, -1)
        a = a.reshape(-1, a.shape[-1])
        return QTensor(name=name, qtype=e.qtype, rows=a.shape[0], cols=a.shape[1], raw=a)

    def _paro(self, name: str, e: _Entry) -> paro.ParoTensor:
        """A PARO linear's ``ParoTensor`` (stacked experts: ``ParoExperts``)."""
        if e.experts:
            r = {p: self.hf_array(f"{e.rot}_weight_{p}") for p in ("theta", "pairs", "channel_scales")}
            rot = self._rotation(r)
            ts = [self._linear(name, e.paro.format(e=i), e.shape[1:], rot, e) for i in range(e.experts)]
            t0 = ts[0]
            return paro.ParoExperts(name=name, qtype=e.qtype, rows=e.experts * t0.rows, cols=t0.cols, raw=t0.raw,
                                    qweight=t0.qweight, qzeros=t0.qzeros, scales=t0.scales, group=self.paro_group,
                                    rotation=rot, qweight_hi=t0.qweight_hi, qzeros_hi=t0.qzeros_hi, experts=ts)
        r = {p: self.hf_array(f"{e.paro}.{p}") for p in ("theta", "pairs", "channel_scales")}
        return self._linear(name, e.paro, e.shape, self._rotation(r), e)

    def _rotation(self, r: dict[str, np.ndarray]) -> paro.Rotation:
        return paro.Rotation(np.asarray(r["theta"], np.float64), np.asarray(r["pairs"], np.int64),
                             np.asarray(r["channel_scales"], np.float64).reshape(-1), self.paro_group)

    def _linear(self, name: str, prefix: str, shape: tuple[int, ...], rot: paro.Rotation, e: _Entry) -> paro.ParoTensor:
        """The ``ParoTensor`` (N, K) = shape of the codes at ``<prefix>.qweight`` .."""
        a = {p: self.hf_array(f"{prefix}.{p}") for p in _PARO_CODES if f"{prefix}.{p}" in self._hf}
        N, K = shape
        return paro.ParoTensor(name=name, qtype=e.qtype, rows=N, cols=K, raw=a["qweight"], qweight=a["qweight"],
                               qzeros=a["qzeros"], scales=a["scales"], group=self.paro_group, rotation=rot,
                               qweight_hi=a.get("qweight_hi"), qzeros_hi=a.get("qzeros_hi"), rows_of=e.rows_of,
                               groups_of=e.groups_of)


# ----------------------------------------------------------------------
# Architectures (llama.cpp's converter: conversion/base.py's TextModel, llama.py, qwen.py)
# ----------------------------------------------------------------------


class _Adapter:
    """An architecture's metadata and tensors (the converter's ``set_gguf_parameters``, ``set_vocab``,
    ``modify_tensors``, ``generate_extra_tensors``)."""

    arch = ""
    model_arch: gguf.MODEL_ARCH
    pre = ""  # tokenizer.ggml.pre (the converter finds it by a hash of a tokenization; one per architecture here)
    split = ""  # the tokenizer.json's split regex that pre stands for
    n_mtp = 0  # (MTP blocks: layers past num_hidden_layers)

    def __init__(self, hf: HfModel):
        self.hf, self.hp = hf, hf.hparams
        self.block_count = int(self.hp["num_hidden_layers"])
        self.names = gguf.get_tensor_name_map(self.model_arch, self.block_count + 1)
        self.rope = self._rope_parameters()

    def _rope_parameters(self) -> dict:
        """TextModel's rope_parameters: the config's (rope_parameters, else rope_scaling) with the global values
        mirrored."""
        hp = self.hp
        rp = dict(hp.get("rope_parameters") or hp.get("rope_scaling") or {})
        if "full_attention" not in rp and "sliding_attention" not in rp:
            if "rope_theta" not in rp and hp.get("rope_theta") is not None:
                rp["rope_theta"] = hp["rope_theta"]
            if "rope_type" not in rp and rp.get("type") is not None:
                rp["rope_type"] = rp["type"]
            if "partial_rotary_factor" not in rp and hp.get("partial_rotary_factor") is not None:
                rp["partial_rotary_factor"] = hp["partial_rotary_factor"]
        return rp

    @property
    def tokenizer_path(self) -> str:
        """The directory of the tokenizer's files: the checkpoint's, or for a diffusers pipeline's component without
        them (its ``text_encoder/``) the pipeline's ``tokenizer/``."""
        path = self.hf.path
        root = os.path.dirname(os.path.normpath(path))
        sibling = os.path.join(root, "tokenizer")
        if not os.path.isfile(os.path.join(path, "tokenizer.json")) and \
                os.path.isfile(os.path.join(root, "model_index.json")) and \
                os.path.isfile(os.path.join(sibling, "tokenizer.json")):
            return sibling
        return path

    # metadata

    def write_metadata(self, w: gguf.GGUFWriter) -> None:
        """The metadata into a GGUF writer."""
        self.params(w)
        self.vocab(w)
        self.sampling(w)

    def metadata(self) -> tuple[dict[str, object], dict[str, list[str]]]:
        """(meta, string arrays) as ``GGUFFile`` holds them."""
        w = gguf.GGUFWriter(path=None, arch=self.arch)
        self.write_metadata(w)
        meta: dict[str, object] = {}
        strings: dict[str, list[str]] = {}
        for k, v in w.kv_data[0].items():
            if v.type == gguf.GGUFValueType.ARRAY:
                if v.sub_type == gguf.GGUFValueType.STRING or (v.value and isinstance(v.value[0], str | bytes)):
                    strings[k] = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else x for x in v.value]
                else:  # (the element type gguf-py writes: its sub_type, else that of the first element)
                    t = v.sub_type or (gguf.GGUFValueType.get_type(v.value[0]) if len(v.value) else None)
                    meta[k] = np.asarray(v.value, _ARRAY_DTYPES.get(t))
            else:  # (a float32 key as the file holds it)
                meta[k] = float(np.float32(v.value)) if v.type == gguf.GGUFValueType.FLOAT32 else v.value
        return meta, strings

    def key(self, w: gguf.GGUFWriter, name: str, value: object) -> None:
        """``{arch}.<name>`` = value (a key the installed gguf-py may have no ``add_*`` for)."""
        k = f"{self.arch}.{name}"
        if isinstance(value, bool):
            w.add_bool(k, value)
        elif isinstance(value, int):
            w.add_uint32(k, value)
        elif isinstance(value, float):
            w.add_float32(k, value)
        else:
            w.add_array(k, list(value))

    def params(self, w: gguf.GGUFWriter) -> None:
        """TextModel.set_gguf_parameters."""
        hp, rp = self.hp, self.rope
        w.add_block_count(self.block_count + self.n_mtp)
        w.add_context_length(int(hp["max_position_embeddings"]))
        w.add_embedding_length(int(hp["hidden_size"]))
        if (ff := hp.get("intermediate_size")) is not None:
            w.add_feed_forward_length(int(ff))
        w.add_head_count(int(hp["num_attention_heads"]))
        if (kv := hp.get("num_key_value_heads")) is not None:
            w.add_head_count_kv(int(kv))
        if hp.get("is_causal") is False or hp.get("use_bidirectional_attention") is True:
            w.add_causal_attention(False)
        full = rp.get("full_attention", rp)
        if (rt := full.get("rope_type")) is not None:
            if rt == "linear" and full.get("factor") is not None:
                w.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                w.add_rope_scaling_factor(full["factor"])
            elif rt == "yarn" and full.get("factor") is not None:
                raise NotImplementedError(f"{self.hf.path}: YaRN RoPE scaling")
            elif rt not in ("default", "llama3", "proportional", "dynamic"):
                raise NotImplementedError(f"{self.hf.path}: RoPE type {rt!r}")
        if "mrope_section" in rp:
            w.add_rope_dimension_sections([*rp["mrope_section"], 0, 0, 0, 0][:4])
        if (theta := full.get("rope_theta")) is not None:
            w.add_rope_freq_base(theta)
        if (theta := rp.get("sliding_attention", {}).get("rope_theta")) is not None:
            w.add_rope_freq_base_swa(theta)
        if (eps := hp.get("rms_norm_eps")) is not None:
            w.add_layer_norm_rms_eps(eps)
        if (n := hp.get("num_experts", hp.get("num_local_experts"))) is not None:
            w.add_expert_count(int(n))
        if (n := hp.get("num_experts_per_tok")) is not None:
            w.add_expert_used_count(int(n))
        if (hd := hp.get("head_dim")) is not None:
            w.add_key_length(int(hd))
            w.add_value_length(int(hd))

    def vocab(self, w: gguf.GGUFWriter) -> None:
        """TextModel._set_vocab_gpt2: GPT-2 byte-level BPE (get_vocab_base: transformers' vocabulary of the
        tokenizer.json, its added tokens CONTROL when special or special-looking, else USER_DEFINED)."""
        path = os.path.join(self.tokenizer_path, "tokenizer.json")
        with open(path, encoding="utf-8") as f:
            tj = json.load(f)
        model = tj["model"]
        if model["type"] != "BPE" or model.get("byte_fallback"):
            raise NotImplementedError(f"{path}: a {model['type']} tokenizer (byte-level BPE expected)")
        split = _split_regex(tj)
        if split != self.split:
            raise NotImplementedError(f"{path}: pre-tokenizer split {split!r}, not {self.arch}'s")
        n = int(self.hp.get("vocab_size", 0))
        added = {t["id"]: t for t in tj.get("added_tokens", [])}
        cfg = os.path.join(self.tokenizer_path, "tokenizer_config.json")
        tc: dict = {}
        if os.path.isfile(cfg):
            with open(cfg, encoding="utf-8") as f:
                tc = json.load(f)
        for i, t in tc.get("added_tokens_decoder", {}).items():  # (transformers adds these too)
            added.setdefault(int(i), t)
        rev = {i: t for t, i in model["vocab"].items()}
        rev.update({i: t["content"] for i, t in added.items()})
        n = max(n, max(rev) + 1)
        tokens, types = [], []
        for i in range(n):
            if i not in rev:
                tokens.append(f"[PAD{i}]")
                types.append(T_UNUSED)
                continue
            t = rev[i]
            if i in added:
                if added[i].get("special") or _looks_special(t):
                    types.append(T_CONTROL)
                else:
                    t = t.replace("▁", " ")
                    types.append(T_USER)
            else:
                types.append(T_NORMAL)
            tokens.append(t)
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre(self.pre)
        w.add_token_list(tokens)
        w.add_token_types(types)
        if (aps := tc.get("add_prefix_space")) is not None and self.arch == "llama":
            w.add_add_space_prefix(aps)
        _special_vocab(self.tokenizer_path, tj, w, self.hf.config)

    def sampling(self, w: gguf.GGUFWriter) -> None:
        """gguf-py's Metadata: the sampling defaults of generation_config.json."""
        path = os.path.join(self.hf.path, "generation_config.json")
        if not os.path.isfile(path):
            return
        with open(path) as f:
            g = json.load(f)
        keys = {"top_k": ("top_k", int), "top_p": ("top_p", float), "min_p": ("min_p", float),
                "temperature": ("temp", float), "repetition_penalty": ("penalty_repeat", float)}
        for src, (dst, kind) in keys.items():
            if g.get(src) is not None:
                (w.add_int32 if kind is int else w.add_float32)(f"general.sampling.{dst}", kind(g[src]))

    # tensors

    def gguf_name(self, name: str) -> str | None:
        """The GGUF name of a (filtered) Hugging Face name (gguf-py's tensor map)."""
        return self.names.get_name(name, try_suffixes=(".weight", ".bias"))

    def tensors(self, name: str) -> list[tuple[str, _Entry]]:
        """The GGUF tensors of a checkpoint tensor (none: not a language-model tensor; a PARO linear's parts: one
        tensor at its ``qweight``)."""
        hf_name = self.filter(name)
        if hf_name is None:
            return []
        if (part := name.rpartition(".")[2]) in _PARO_PARTS or name.endswith(_PARO_SHARED):
            if part != "qweight":
                return []
            prefix = name.removesuffix(".qweight")
            if m := re.fullmatch(r"(.*\.experts)\.(\d+)\.(\w+)", prefix):  # (the stack, at expert 0's qweight)
                if m[2] != "0":
                    return []
                e = self.experts_entry(m[1], m[3])
                hf_name = re.sub(r"\.experts\.0\.(\w+)\.qweight$", r".experts.\1.weight", hf_name)
            else:
                e = self.paro_entry(prefix)
                hf_name = hf_name.removesuffix(".qweight") + ".weight"
        elif ".experts." in name:
            raise NotImplementedError(f"{self.hf.path}: unquantized experts ({name}; PARO experts run)")
        else:
            e = self.hf._hf[name]
        g = self.gguf_name(hf_name)
        if g is None:
            raise NotImplementedError(f"{self.hf.path}: no GGUF name for {name}")
        return [(g, self.transform(name, hf_name, e))]

    def paro_entry(self, prefix: str) -> _Entry:
        """The entry of the PARO linear whose checkpoint tensors are ``<prefix>.qweight`` ..."""
        hf = self.hf
        parts = [f"{prefix}.{p}" for p in _PARO_PARTS if f"{prefix}.{p}" in hf._hf]
        missing = {"qweight", "qzeros", "scales", "theta", "pairs", "channel_scales"} - {p.rpartition(".")[2] for p in parts}
        if missing or (hf.paro_bits == 5) != (f"{prefix}.qweight_hi" in hf._hf):
            raise ValueError(f"{hf.path}: PARO linear {prefix} without {', '.join(sorted(missing)) or 'its fifth bits'}")
        q = hf._hf[f"{prefix}.qweight"]
        K, N = q.shape[0], q.shape[1] * 8
        return _Entry(f"P{hf.paro_bits}_{hf.paro_group}", (N, K), q.shard, q.offset,
                      sum(hf._hf[p].nbytes for p in parts), paro=prefix)

    def experts_entry(self, prefix: str, proj: str) -> _Entry:
        """The entry of an MoE layer's PARO experts ``<prefix>.<e>.<proj>`` stacked (E, N, K), their rotation the shared
        ``<prefix>.gate_up_weight_*`` (gate_proj, up_proj) or ``<prefix>.down_weight_*``."""
        hf = self.hf
        E = int(self.hp["num_experts"])
        rot = f"{prefix}.{'down' if proj == 'down_proj' else 'gate_up'}"
        codes = ("qweight", "qzeros", "scales") + (("qweight_hi", "qzeros_hi") if hf.paro_bits == 5 else ())
        parts = [f"{prefix}.{i}.{proj}.{p}" for i in range(E) for p in codes]
        parts += [f"{rot}_weight_{p}" for p in ("theta", "pairs", "channel_scales")]
        if missing := [p for p in parts if p not in hf._hf]:
            raise ValueError(f"{hf.path}: PARO experts {prefix}.*.{proj} without {missing[0]}")
        q = hf._hf[f"{prefix}.0.{proj}.qweight"]
        K, N = q.shape[0], q.shape[1] * 8
        return _Entry(f"P{hf.paro_bits}_{hf.paro_group}", (E, N, K), q.shard, q.offset,
                      sum(hf._hf[p].nbytes for p in parts), paro=f"{prefix}.{{e}}.{proj}", experts=E, rot=rot)

    def filter(self, name: str) -> str | None:
        """A language-model tensor's name as the tensor map knows it (None: skip the tensor)."""
        if name.startswith(("model.visual.", "visual.", "model.vision_tower.", "mtp.")):
            return None
        return name.replace("model.language_model.", "model.")

    def transform(self, name: str, hf_name: str, e: _Entry) -> _Entry:
        """A tensor's value in the GGUF file: as stored (2 dims and more), or F32 (vectors: the converter writes 1-D
        tensors as F32)."""
        if len(e.shape) < 2:
            return self.computed(name, lambda a: a)
        return e

    def computed(self, name: str, fn: Callable[[np.ndarray], np.ndarray]) -> _Entry:
        """An F32 tensor computed on read from a checkpoint tensor (float32)."""
        hf = self.hf
        shape = np.shape(fn(np.zeros(hf._hf[name].shape, np.float32)))
        return _Entry("F32", tuple(shape), nbytes=4 * math.prod(shape),
                      compute=lambda: np.ascontiguousarray(fn(hf.hf_f32(name)), np.float32), source=hf._hf[name])

    def extra(self) -> list[tuple[str, _Entry]]:
        """generate_extra_tensors."""
        return []


def _const(a: np.ndarray) -> _Entry:
    a = np.ascontiguousarray(a, np.float32)
    return _Entry("F32", a.shape, nbytes=a.nbytes, compute=lambda: a)


_ARRAY_DTYPES = {gguf.GGUFValueType.UINT8: np.uint8, gguf.GGUFValueType.INT8: np.int8,
                 gguf.GGUFValueType.UINT16: np.uint16, gguf.GGUFValueType.INT16: np.int16,
                 gguf.GGUFValueType.UINT32: np.uint32, gguf.GGUFValueType.INT32: np.int32,
                 gguf.GGUFValueType.FLOAT32: np.float32, gguf.GGUFValueType.UINT64: np.uint64,
                 gguf.GGUFValueType.INT64: np.int64, gguf.GGUFValueType.FLOAT64: np.float64,
                 gguf.GGUFValueType.BOOL: np.bool_}


def _special_vocab(path: str, tj: dict, w: gguf.GGUFWriter, config: dict) -> None:
    """llama.cpp's gguf-py ``SpecialVocab(path, load_merges=True).add_to_gguf`` (its current form, which the installed
    gguf-py may predate) of the tokenizer's files in ``path``: the merges, the special token ids (tokenizer_config.json's
    ``<typ>_token`` found among the added tokens, else the model's ``config``'s ``<typ>_token_id``), ``add_bos`` /
    ``add_eos`` (the post-processor's: ByteLevel adds none, a TemplateProcessing its single template's leading /
    trailing special tokens; else tokenizer_config.json's),
    the chat template (chat_template.jinja, chat_template.json, tokenizer_config.json's, in that order); an NFC
    normalizer as ``tokenizer.ggml.normalizer.nfc`` (llama.cpp then normalizes a text before it splits it)."""
    merges = tj.get("model", {}).get("merges") or []
    if merges and isinstance(merges[0], list):  # ([a, b] pairs: a space in a part as U+0120)
        merges = [" ".join("".join(chr(ord(c) + 256) if c == " " else c for c in part) for part in pair) for pair in merges]
    if not merges and os.path.isfile(mt := os.path.join(path, "merges.txt")):
        with open(mt, encoding="utf-8") as f:
            merges = [" ".join(p) for line in f if not line.startswith("#") and len(p := line.split()) == 2]
    tc: dict = {}
    if os.path.isfile(cf := os.path.join(path, "tokenizer_config.json")):
        with open(cf, encoding="utf-8") as f:
            tc = json.load(f)
    types = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"]
    add: dict[str, bool] = {}
    bos, eos = tc.get("bos_token") or tc.get("cls_token"), tc.get("eos_token") or tc.get("sep_token")
    if not tc.get("bos_token") and bos and tc:
        tc["bos_token"] = bos
    if not tc.get("eos_token") and eos and tc:
        tc["eos_token"] = eos
    pp = tj.get("post_processor") or {}
    for proc in pp.get("processors", [pp]) if pp else []:
        kind = proc.get("type")
        if kind == "ByteLevel":
            add.setdefault("bos", False)
            add.setdefault("eos", False)
        elif kind == "TemplateProcessing":
            single, first, last = proc.get("single", []), None, None
            if len(single) > 1:
                if first := single[0].get("SpecialToken", {}).get("id"):
                    if not tc:
                        bos = first
                    elif first not in (bos, tc.get("cls_token")) and not bos:
                        tc["bos_token"] = bos = first
                    add["bos"] = first in (bos, tc.get("cls_token"))
                if last := single[-1].get("SpecialToken", {}).get("id"):
                    if not tc:
                        eos = last
                    elif last != eos:
                        types.append("eot")
                        tc["eot_token"], tc["eos_token"] = eos, last
                        eos = last
                    add["eos"] = last == eos
            pair = proc.get("pair", [])
            if pair:  # (A [sep] [eos] B: whether a separator goes between a pair's sequences)
                lead = 1 if first and pair[0].get("SpecialToken", {}).get("id") == first else 0
                trail = -1 if last and pair[-1].get("SpecialToken", {}).get("id") == last else None
                pair = pair[lead:trail]
                if (pair and pair[0].get("Sequence", {}).get("id") == "A" and pair[-1].get("Sequence", {}).get("id") == "B"
                        and (mid := pair[1:-1])):
                    seps = (tc.get("sep_token"), eos)
                    sep = bool(mid[0].get("SpecialToken", {}).get("id") in seps and not last)
                    if len(mid) == 2 and mid[1].get("SpecialToken", {}).get("id") in seps:
                        sep = True
                    add["sep"] = sep
        elif kind is not None and kind != "ByteLevel":
            raise NotImplementedError(f"{path}: tokenizer post-processor {kind}")
    template = tc.get("chat_template")
    if os.path.isfile(cj := os.path.join(path, "chat_template.jinja")):
        with open(cj, encoding="utf-8") as f:
            template = f.read()
    elif os.path.isfile(cj := os.path.join(path, "chat_template.json")):
        with open(cj, encoding="utf-8") as f:
            template = json.load(f).get("chat_template")
    ids: dict[str, int] = {}
    added = tj.get("added_tokens", [])
    for typ in types:
        if isinstance(entry := tc.get(f"add_{typ}_token"), bool):
            add.setdefault(typ, entry)
        entry = tc.get(f"{typ}_token")
        content = entry.get("content") if isinstance(entry, dict) else entry
        if isinstance(content, str):
            tid = next((a.get("id") for a in added if a.get("content") == content), None)
            if isinstance(tid, int):
                ids.setdefault(typ, tid)
    for typ in types:
        tid = config.get(f"{typ}_token_id", config.get("text_config", {}).get(f"{typ}_token_id"))
        if isinstance(tid, int):
            ids.setdefault(typ, tid)
    if _nfc(tj.get("normalizer") or {}):
        w.add_bool("tokenizer.ggml.normalizer.nfc", True)
    if merges:
        w.add_token_merges(merges)
    keys = {"unk": "unknown", "sep": "seperator", "pad": "padding"}  # (gguf-py's key names)
    for typ, tid in ids.items():
        w.add_uint32(f"tokenizer.ggml.{keys.get(typ, typ)}_token_id", tid)
    for typ, value in add.items():
        w.add_bool(f"tokenizer.ggml.add_{typ}_token", value)
    if isinstance(template, str):
        w.add_chat_template(template)


def _nfc(normalizer: dict) -> bool:
    """Whether a tokenizer.json normalizer applies NFC (alone or in a Sequence)."""
    if normalizer.get("type") == "Sequence":
        return any(_nfc(n) for n in normalizer.get("normalizers", []))
    return normalizer.get("type") == "NFC"


def _looks_special(t: str) -> bool:
    """TextModel.does_token_look_special."""
    return (t in ("<pad>", "<mask>", "<2mass>", "[@BOS@]") or (t.startswith("<|") and t.endswith("|>"))
            or (t.startswith("<｜") and t.endswith("｜>")) or (t.startswith("<unused") and t.endswith(">")))


def _split_regex(tj: dict) -> str:
    """The split regex of a tokenizer.json's pre-tokenizer ("" when it has none)."""
    pre = tj.get("pre_tokenizer") or {}
    parts = pre.get("pretokenizers", [pre])
    for p in parts:
        if p.get("type") == "Split":
            return p["pattern"].get("Regex", p["pattern"].get("String", ""))
    return ""


# the tokenizer.json split regexes of the vocabularies (Qwen2 / Qwen3, Qwen3.5, Llama 3)
_QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|"
                r"\s+(?!\S)|\s+")
_QWEN35_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|"
                 r"\s*[\r\n]+|\s+(?!\S)|\s+")
_LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
                 r"\s*[\r\n]+|\s+(?!\S)|\s+")


class _Qwen3(_Adapter):
    """Qwen3ForCausalLM (Qwen2Model, Qwen3Model)."""

    arch, model_arch, pre, split = "qwen3", gguf.MODEL_ARCH.QWEN3, "qwen2", _QWEN2_SPLIT


class _Moss(_Qwen3):
    """MossTranscribeDiarizeForConditionalGeneration's language model (``model.language_model.*``: a Qwen3, its output
    weight the tokens' embedding; the checkpoint has no ``lm_head.weight``) as architecture ``moss``, transcribe.cpp's
    name for the model: Qwen3's keys and tensors, and the prompt's audio span from processor_config.json
    (``moss.audio.tokens_per_second``, ``moss.audio.time_marker_seconds``: 0, no markers). The audio tower is the
    mmproj's (``_MossAudio``)."""

    arch = "moss"

    def params(self, w: gguf.GGUFWriter) -> None:
        super().params(w)
        with open(os.path.join(self.hf.path, "processor_config.json")) as f:
            pc = json.load(f)
        self.key(w, "audio.tokens_per_second", float(pc["audio_tokens_per_second"]))
        self.key(w, "audio.time_marker_seconds", int(pc["time_marker_every_seconds"]) * bool(pc["enable_time_marker"]))

    def filter(self, name: str) -> str | None:
        return super().filter(name) if name.startswith("model.language_model.") else None

    def extra(self) -> list[tuple[str, _Entry]]:
        return [("output.weight", self.hf._hf["model.language_model.embed_tokens.weight"])]


class _Llama(_Adapter):
    """LlamaForCausalLM (LlamaModel): ``vocab_size`` and ``rope.dimension_count`` keys, the llama3 RoPE factors as
    ``rope_freqs``."""

    arch, model_arch, pre, split = "llama", gguf.MODEL_ARCH.LLAMA, "llama-bpe", _LLAMA3_SPLIT

    def params(self, w: gguf.GGUFWriter) -> None:
        super().params(w)
        w.add_vocab_size(int(self.hp["vocab_size"]))
        w.add_rope_dimension_count(int(self.hp.get("head_dim") or self.hp["hidden_size"] // self.hp["num_attention_heads"]))

    def extra(self) -> list[tuple[str, _Entry]]:
        rp = self.rope.get("full_attention", self.rope)
        if rp.get("rope_type", "").lower() != "llama3":
            return []
        base = rp.get("rope_theta", 10000.0)
        dim = self.hp.get("head_dim") or self.hp["hidden_size"] // self.hp["num_attention_heads"]
        freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        factor, lo, hi = rp.get("factor", 8.0), rp.get("low_freq_factor", 1.0), rp.get("high_freq_factor", 4.0)
        old = rp.get("original_max_position_embeddings", 8192)
        lo_wl, hi_wl = old / lo, old / hi
        out = []
        for f in freqs:  # (the converter's loop, its float32 frequencies and Python float arithmetic)
            wl = 2 * math.pi / f
            if wl < hi_wl:
                out.append(1)
            elif wl > lo_wl:
                out.append(factor)
            else:
                s = (old / wl - lo) / (hi - lo)
                out.append(1 / ((1 - s) / factor + s))
        return [("rope_freqs.weight", _const(np.asarray(out, np.float32)))]


class _Qwen35(_Adapter):
    """Qwen3_5ForConditionalGeneration (Qwen3NextModel, _LinearAttentionVReorderBase, Qwen3_5TextModel): the Gated
    DeltaNet keys, norms + 1 (but the GDN's gated norm), A = -exp(A_log), the conv1d squeezed, the V heads of the GDN
    tensors in tiled order (where V heads outnumber K heads), the MTP block as layer ``num_hidden_layers``."""

    arch, model_arch, pre, split = "qwen35", gguf.MODEL_ARCH.QWEN35, "qwen35", _QWEN35_SPLIT

    def __init__(self, hf: HfModel):
        super().__init__(hf)
        self.n_mtp = int(self.hp.get("mtp_num_hidden_layers", 0)) if any(n.startswith("mtp.") for n in hf._hf) else 0

    def params(self, w: gguf.GGUFWriter) -> None:
        hp = self.hp
        super().params(w)
        if hp.get("moe_intermediate_size") is not None:
            w.add_expert_feed_forward_length(int(hp["moe_intermediate_size"]))
        if hp.get("shared_expert_intermediate_size") is not None:
            w.add_expert_shared_feed_forward_length(int(hp["shared_expert_intermediate_size"]))
        w.add_ssm_conv_kernel(int(hp["linear_conv_kernel_dim"]))
        w.add_ssm_state_size(int(hp["linear_key_head_dim"]))
        w.add_ssm_group_count(int(hp["linear_num_key_heads"]))
        w.add_ssm_time_step_rank(int(hp["linear_num_value_heads"]))
        w.add_ssm_inner_size(int(hp["linear_value_head_dim"]) * int(hp["linear_num_value_heads"]))
        if (lt := hp.get("layer_types")) is not None:
            self.key(w, "attention.recurrent_layers", [t == "linear_attention" for t in lt] + [False] * self.n_mtp)
        w.add_full_attention_interval(int(hp.get("full_attention_interval", 4)))
        hd = hp.get("head_dim") or hp["hidden_size"] // hp["num_attention_heads"]
        w.add_rope_dimension_count(int(hd * self.rope.get("partial_rotary_factor", 0.25)))
        if self.n_mtp:
            w.add_nextn_predict_layers(self.n_mtp)
        if "mrope_section" not in self.rope:
            w.add_rope_dimension_sections([11, 11, 10, 0])

    def filter(self, name: str) -> str | None:
        name = name.replace("model.mtp.", "mtp.", 1) if name.startswith("model.mtp.") else name
        if name.startswith("mtp."):
            if not self.n_mtp:
                return None
            remap = {"fc": "eh_proj", "pre_fc_norm_embedding": "enorm", "pre_fc_norm_hidden": "hnorm",
                     "norm": "shared_head.norm"}
            parts = name.split(".", 3)
            if len(parts) == 4 and parts[1] == "layers" and parts[2].isdecimal():
                return f"model.layers.{self.block_count + int(parts[2])}.{parts[3]}"
            if len(parts) == 3 and parts[1] in remap:
                return f"model.layers.{self.block_count}.{remap[parts[1]]}.{parts[2]}"
            raise NotImplementedError(f"{self.hf.path}: MTP tensor {name}")
        return super().filter(name)

    def gguf_name(self, name: str) -> str | None:
        m = re.fullmatch(r"model\.layers\.(\d+)\.(eh_proj|enorm|hnorm|shared_head\.norm)\.weight", name)
        if m:
            return f"blk.{m[1]}.{_NEXTN[m[2]]}.weight"
        return super().gguf_name(name.replace(".dt_bias", ".dt_proj.bias"))

    def transform(self, name: str, hf_name: str, e: _Entry) -> _Entry:
        hp = self.hp
        nk, nv = int(hp["linear_num_key_heads"]), int(hp["linear_num_value_heads"])
        dk, dv = int(hp["linear_key_head_dim"]), int(hp["linear_value_head_dim"])
        r = nv // nk
        tiled = nk != nv and "linear_attn." in name

        def heads(n: int, dim: int) -> np.ndarray:
            """Grouped -> tiled order of n = nk r heads of dim (``_reorder_v_heads``)."""
            return np.arange(n * dim).reshape(nk, r, dim).transpose(1, 0, 2).reshape(-1)

        if name.endswith(".A_log"):  # (exp in float64, rounded once: within an ulp of the converter's torch.exp)
            p = heads(nv, 1) if tiled else slice(None)
            return self.computed(name, lambda a: (-np.exp(a.astype(np.float64))).astype(np.float32)[p])
        if name.endswith(".dt_bias"):
            p = heads(nv, 1) if tiled else slice(None)
            return self.computed(name, lambda a: a[p])
        if "conv1d" in name:
            qk = 2 * nk * dk
            p = np.concatenate([np.arange(qk), qk + heads(nv, dv)]) if tiled else slice(None)
            return self.computed(name, lambda a: a.reshape(a.shape[0], -1)[p])
        if hf_name.endswith("norm.weight") and not hf_name.endswith("linear_attn.norm.weight"):
            return self.computed(name, lambda a: a + 1)
        if tiled and (".in_proj_qkv." in name or ".in_proj_z." in name or ".in_proj_a." in name
                      or ".in_proj_b." in name or ".out_proj." in name):
            if ".in_proj_qkv." in name:
                qk = 2 * nk * dk
                perm, axis = np.concatenate([np.arange(qk), qk + heads(nv, dv)]), 0
            elif ".out_proj." in name:
                perm, axis = heads(nv, dv), 1
            else:
                perm, axis = heads(nv, dv if ".in_proj_z." in name else 1), 0
            return self.permuted(e, perm, axis)
        return super().transform(name, hf_name, e)

    def permuted(self, e: _Entry, perm: np.ndarray, axis: int) -> _Entry:
        """A matrix with its rows (axis 0) or columns (axis 1) in the order ``perm``, in memory; a PARO linear's as its
        index maps (columns: whole groups move, ``ParoTensor.groups_of``)."""
        hf = self.hf
        if e.paro:
            if axis == 0:
                return dataclasses.replace(e, rows_of=perm)
            g = hf.paro_group
            groups = perm.reshape(-1, g)[:, 0] // g
            assert np.array_equal(perm.reshape(-1, g), groups[:, None] * g + np.arange(g)), "columns not in whole groups"
            return dataclasses.replace(e, groups_of=groups)
        return _Entry(e.qtype, e.shape, nbytes=e.nbytes,
                      compute=lambda: np.ascontiguousarray(np.take(hf._array(e), perm, axis=axis)), source=e)


class _Qwen35Moe(_Qwen35):
    """Qwen3_5MoeForConditionalGeneration (Qwen3_5MoeTextModel: Qwen2MoeModel's experts stacked per layer, E N rows; a
    PARO checkpoint's at expert 0's ``qweight``, ``ParoExperts``): the shared expert's gate as a vector (F32, as the
    converter writes 1-D tensors)."""

    arch, model_arch = "qwen35moe", gguf.MODEL_ARCH.QWEN35MOE

    def transform(self, name: str, hf_name: str, e: _Entry) -> _Entry:
        if hf_name.endswith("shared_expert_gate.weight"):
            return self.computed(name, lambda a: a.reshape(-1))
        return super().transform(name, hf_name, e)


class _Qwen35Text(_Qwen35):
    """Qwen3_5Model, Qwen3.5's text model without a head (``language_model.*``; the vision tower's tensors skipped):
    MOSS-Image's text encoder, whose output is the output-normed hidden states. No ``output.weight``, and pooling none:
    an embedding model of every token's rows, not a chat model (llama.cpp would read the tokens' embedding as the head,
    ``src/models/qwen35.cpp``, which Qwen3.5-9B does not tie). Its pre-tokenizer is the split of its
    tokenizer.json, which may be Qwen2's (``\\p{L}+``: MOSS-Image's tokenizer) instead of Qwen3.5's
    (``[\\p{L}\\p{M}]+``): text with combining marks (Devanagari, Thai, ...) splits differently."""

    def __init__(self, hf: HfModel):
        super().__init__(hf)
        with open(os.path.join(self.tokenizer_path, "tokenizer.json"), encoding="utf-8") as f:
            if _split_regex(json.load(f)) == _QWEN2_SPLIT:
                self.pre, self.split = "qwen2", _QWEN2_SPLIT

    def params(self, w: gguf.GGUFWriter) -> None:
        super().params(w)
        w.add_pooling_type(gguf.PoolingType.NONE)

    def filter(self, name: str) -> str | None:
        return super().filter("model." + name) if name.startswith("language_model.") else None


class _MossImage(_Adapter):
    """MOSSImageTransformer, MOSS-Image's DiT (a diffusers component: ``_class_name``, no ``architectures``, no
    tokenizer), as architecture ``moss_image``: its config's geometry (``block_count``, ``embedding_length`` = dim,
    ``feed_forward_length``, ``attention.head_count``, ``rope.freq_base``, ``text_embedding_length``,
    ``time_embedding_length`` = the sinusoid's width, ``latent_channels``), its tensors under their checkpoint names with
    ``layers.<i>.`` as ``blk.<i>.`` (vectors as F32, matrices as stored), but ``rope.bands`` (constants the official
    makes again at load, in fp32). ComfyUI's single-file repack fuses each layer's Q, K and V projections
    (``proj.qkv.weight``, their rows concatenated): read as the three tensors, in place (``_split_qkv``)."""

    arch = "moss_image"

    def __init__(self, hf: HfModel):
        self.hf, self.hp = hf, hf.hparams
        self.block_count = int(self.hp.get("num_layers", 42))
        self._split_qkv()

    def _split_qkv(self) -> None:
        for name in [n for n in self.hf._hf if n.startswith("layers.") and n.endswith(".proj.qkv.weight")]:
            e = self.hf._hf.pop(name)
            rows, nbytes = e.shape[0] // 3, e.nbytes // 3
            if e.shape[0] % 3:
                raise ValueError(f"{self.hf.path}: {name}: {e.shape[0]} rows are not a fused Q, K and V")
            for i, c in enumerate("qkv"):
                self.hf._hf[name.replace(".qkv.", f".{c}.")] = dataclasses.replace(
                    e, shape=(rows, *e.shape[1:]), offset=e.offset + i * nbytes, nbytes=nbytes)

    def write_metadata(self, w: gguf.GGUFWriter) -> None:
        hp = self.hp
        w.add_block_count(self.block_count)
        w.add_embedding_length(int(hp.get("dim", 3072)))
        w.add_feed_forward_length(int(hp.get("ffn_dim", 8192)))
        w.add_head_count(int(hp.get("num_heads", 24)))
        w.add_rope_freq_base(float(hp.get("rope_base", 10000.0)))
        self.key(w, "text_embedding_length", int(hp.get("text_dim", 4096)))
        self.key(w, "time_embedding_length", int(hp.get("freq_dim", 256)))
        self.key(w, "latent_channels", int(hp.get("latent_channels", 128)))

    def tensors(self, name: str) -> list[tuple[str, _Entry]]:
        if name == "rope.bands":
            return []
        g = "blk." + name.removeprefix("layers.") if name.startswith("layers.") else name
        return [(g, self.transform(name, g, self.hf._hf[name]))]


class _Gemma4(_Adapter):
    """Gemma4ForConditionalGeneration (Gemma3Model, Gemma4Model; its text model: the towers are not read here): the
    per-layer inputs, KV-shared layers (a PARO checkpoint has no K / V projections there), sliding-window layers with
    a separate head dim and RoPE base, the double-wide MLP of the KV-shared layers, the full layers' proportional RoPE as
    ``rope_freqs`` (1e30 past the rotated pairs); norms as stored (no offset); the vocabulary of gguf-py's LlamaHfVocab
    (byte-fallback BPE: tokenizer.json's tokens, scored -1000, special ones CONTROL but those the chat parser reads,
    byte tokens BYTE)."""

    arch, model_arch = "gemma4", gguf.MODEL_ARCH.GEMMA4
    VISIBLE = frozenset({"<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>",
                         "<tool_response|>", "<|\"|>"})

    def params(self, w: gguf.GGUFWriter) -> None:
        hp = self.hp
        super().params(w)
        for k in ("feed_forward_length", "attention.key_length", "attention.value_length"):  # (written again below)
            w.kv_data[0].pop(f"{self.arch}.{k}", None)
        swa = [t == "sliding_attention" for t in hp["layer_types"]]
        shared = int(hp["num_kv_shared_layers"])
        ff = int(hp["intermediate_size"])
        if hp.get("use_double_wide_mlp"):  # (the KV-shared layers' MLP twice as wide)
            w.add_feed_forward_length([ff if il < self.block_count - shared else 2 * ff for il in range(self.block_count)])
        else:
            w.add_feed_forward_length(ff)
        full_hd = hp.get("global_head_dim")
        full_kv = hp.get("num_global_key_value_heads")
        for il, lc in (hp.get("per_layer_config") or {}).items():  # (the first full layer's own head dim / KV heads)
            if int(il) < len(swa) and not swa[int(il)]:
                full_hd = full_hd if full_hd is not None else lc.get("head_dim")
                full_kv = full_kv if full_kv is not None else lc.get("num_key_value_heads")
        assert full_hd is not None, f"{self.hf.path}: no full-attention head dim"
        if full_kv is not None and hp.get("num_key_value_heads") is not None:
            w.add_head_count_kv([int(hp["num_key_value_heads"]) if s else int(full_kv) for s in swa])
        w.add_key_length(int(full_hd))
        w.add_value_length(int(full_hd))
        w.add_key_length_swa(int(hp["head_dim"]))
        w.add_value_length_swa(int(hp["head_dim"]))
        if (cap := hp.get("final_logit_softcapping")) is not None:
            w.add_final_logit_softcapping(cap)
        if hp.get("sliding_window_pattern") != 1:
            w.add_sliding_window(int(hp["sliding_window"]))
        w.add_shared_kv_layers(shared)
        w.add_embedding_length_per_layer_input(int(hp.get("hidden_size_per_layer_input") or 0))
        w.add_sliding_window_pattern(swa)
        if (eff := hp.get("expert_intermediate_size", hp.get("moe_intermediate_size"))) is not None:
            w.add_expert_feed_forward_length(int(eff))
        w.add_rope_dimension_count(int(full_hd))
        w.add_rope_dimension_count_swa(int(hp["head_dim"] * self.rope.get("sliding_attention", {}).get(
            "partial_rotary_factor", 1.0)))

    def vocab(self, w: gguf.GGUFWriter) -> None:
        path = os.path.join(self.hf.path, "tokenizer.json")
        with open(path, encoding="utf-8") as f:
            tj = json.load(f)
        model = tj["model"]
        if model["type"] != "BPE" or not model.get("byte_fallback") or tj["decoder"]["type"] != "Sequence":
            raise NotImplementedError(f"{path}: not a byte-fallback BPE tokenizer (LlamaHfVocab's)")
        rev = {i: t for t, i in model["vocab"].items()}
        base = len(model["vocab"])  # (transformers' vocab_size: the model's vocabulary)
        added = sorted(tj.get("added_tokens", []), key=lambda a: a["id"])
        special = {a["id"] for a in added if a.get("special")}
        rev.update({a["id"]: a["content"] for a in added if a["id"] < base})
        extra = [a for a in added if a["id"] >= base]  # (added tokens past the vocabulary: appended in id order)
        tokens, types = [], []
        for i in range(base):
            t = rev[i]
            tokens.append(t)
            types.append(T_BYTE if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", t) else T_CONTROL if i in special else T_NORMAL)
        for a in extra:
            tokens.append(a["content"])
            types.append(T_CONTROL if a["id"] in special else T_USER)
        types = [T_USER if t in self.VISIBLE else k for t, k in zip(tokens, types, strict=True)]
        w.add_tokenizer_model("gemma4")
        w.add_token_list(tokens)
        w.add_token_scores([-1000.0] * len(tokens))
        w.add_token_types(types)
        _special_vocab(self.hf.path, tj, w, self.hf.config)
        w.add_add_space_prefix(False)
        w.add_add_bos_token(True)

    def filter(self, name: str) -> str | None:
        if not name.startswith("model.language_model."):  # (the vision and audio towers, their embedders)
            return None
        name = name.replace("model.language_model.", "model.")
        return f"{name}.weight" if name.endswith(("per_dim_scale", "layer_scalar")) else name

    def extra(self) -> list[tuple[str, _Entry]]:
        full = self.rope["full_attention"]
        assert full["rope_type"] == "proportional", full
        hd = int(self.hp.get("global_head_dim") or 0)
        for il, lc in (self.hp.get("per_layer_config") or {}).items():
            if not hd and self.hp["layer_types"][int(il)] == "full_attention":
                hd = int(lc["head_dim"])
        n_rot = int(hd * full["partial_rotary_factor"] / 2)
        return [("rope_freqs.weight", _const(np.asarray([1.0] * n_rot + [1e30] * (hd // 2 - n_rot), np.float32)))]


# a PARO linear's checkpoint tensors (``artlite.paro``) and the suffixes of an MoE layer's shared rotations
_PARO_PARTS = ("qweight", "qzeros", "scales", "theta", "pairs", "channel_scales", "qweight_hi", "qzeros_hi")
_PARO_CODES = ("qweight", "qzeros", "scales", "qweight_hi", "qzeros_hi")
_PARO_SHARED = ("_weight_theta", "_weight_pairs", "_weight_channel_scales")

# the MTP block's tensors (the converter's names past the tensor map)
_NEXTN = {"eh_proj": "nextn.eh_proj", "enorm": "nextn.enorm", "hnorm": "nextn.hnorm",
          "shared_head.norm": "nextn.shared_head_norm"}

_ADAPTERS: dict[str, type[_Adapter]] = {
    "Qwen3ForCausalLM": _Qwen3,
    "LlamaForCausalLM": _Llama,
    "Qwen3_5ForConditionalGeneration": _Qwen35,
    "Qwen3_5ForCausalLM": _Qwen35,
    "Qwen3_5MoeForConditionalGeneration": _Qwen35Moe,
    "Qwen3_5MoeForCausalLM": _Qwen35Moe,
    "Gemma4ForConditionalGeneration": _Gemma4,
    "Gemma4ForCausalLM": _Gemma4,
    "MossTranscribeDiarizeForConditionalGeneration": _Moss,
    "Qwen3_5Model": _Qwen35Text,
    "MOSSImageTransformer": _MossImage,
}


class _Qwen3VLVision(_Adapter):
    """Qwen3-VL's vision tower as its mmproj (``conversion/qwen3vl.py``'s ``Qwen3VLVisionModel`` and ``MmprojModel``:
    the ``clip`` keys, the tensors by gguf-py's mmproj map, the merger's fc1 / fc2 as mm.0 / mm.2, its norm as
    v.post_ln, the deepstack mergers per layer, the patch embedding's temporal kernels as v.patch_embd.weight and
    .weight.1)."""

    arch = "clip"
    model_arch = gguf.MODEL_ARCH.MMPROJ

    def __init__(self, hf: HfModel):
        self.hf, self.hp = hf, hf.hparams
        v = dict(hf.config.get("vision_config") or {})
        if not v:
            raise ValueError(f"{hf.path}: no vision_config (no vision tower)")
        v.setdefault("image_size", int(v.get("num_position_embeddings", 2304) ** 0.5 * v.get("patch_size", 16)))
        self.v, self.block_count = v, int(v["depth"])
        self.names = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self.deepstack = [i in v.get("deepstack_visual_indexes", []) for i in range(self.block_count)]
        self.pre: dict = {}
        for name, sub in (("preprocessor_config.json", "media_proc_cfg"), ("processor_config.json", "image_processor")):
            if os.path.isfile(p := os.path.join(hf.path, name)):
                with open(p) as f:
                    cfg = json.load(f)
                # (here the preprocessor's config, not the base's tokenizer.ggml.pre: an mmproj writes no vocabulary)
                self.pre |= cfg | cfg.get(sub, {})  # ty: ignore[invalid-assignment]

    def write_metadata(self, w: gguf.GGUFWriter) -> None:
        v = self.v
        w.add_type(gguf.GGUFType.MMPROJ)
        w.add_clip_has_vision_encoder(True)
        w.add_vision_projection_dim(int(self.hp["hidden_size"]))  # (the language model's width)
        w.add_vision_image_size(int(v["image_size"]))
        w.add_vision_patch_size(int(v["patch_size"]))
        w.add_vision_embedding_length(int(v["hidden_size"]))
        w.add_vision_feed_forward_length(int(v["intermediate_size"]))
        w.add_vision_block_count(self.block_count)
        w.add_vision_head_count(int(v["num_heads"]))
        w.add_vision_image_mean(self.pre["image_mean"])
        w.add_vision_image_std(self.pre["image_std"])
        w.add_clip_projector_type(gguf.VisionProjectorType.QWEN3VL)
        w.add_vision_use_gelu(True)
        if v.get("spatial_merge_size") is not None:
            w.add_vision_spatial_merge_size(int(v["spatial_merge_size"]))
        w.add_vision_attention_layernorm_eps(self.hf.config.get("text_config", {}).get("rms_norm_eps", 1e-6))
        w.add_vision_is_deepstack_layers(self.deepstack)

    def tensors(self, name: str) -> list[tuple[str, _Entry]]:
        if not name.startswith(("model.visual.", "visual.")):
            return []
        n = name.replace("model.visual.", "visual.", 1)
        e = self.hf._hf[name]
        names = gguf.TENSOR_NAMES
        if n == "visual.patch_embed.proj.weight":  # (Conv3D (C, 3, 2, P, P): its two temporal kernels)
            if e.shape[2] != 2:
                raise NotImplementedError(f"{self.hf.path}: {name}: a temporal patch of {e.shape[2]} (2 runs)")
            g = names[gguf.MODEL_TENSOR.V_ENC_EMBD_PATCH] + ".weight"
            return [(g + s, self.computed(name, lambda a, t=t: a[:, :, t])) for t, s in enumerate(("", ".1"))]
        if n == "visual.patch_embed.proj.bias":
            g = names[gguf.MODEL_TENSOR.V_ENC_EMBD_PATCH] + ".bias"
        elif n.startswith("visual.merger."):
            part, _, tail = n.split(".", 2)[2].partition(".")
            if part.startswith("linear_fc"):
                g = names[gguf.MODEL_TENSOR.V_MMPROJ].format(bid={"linear_fc1": 0, "linear_fc2": 2}[part]) + "." + tail
            elif part == "norm":
                g = names[gguf.MODEL_TENSOR.V_POST_NORM] + "." + tail
            else:
                raise NotImplementedError(f"{self.hf.path}: merger tensor {name}")
        elif n.startswith("visual.deepstack_merger_list."):
            i, part, tail = n.split(".", 4)[2:]
            kind = {"norm": gguf.MODEL_TENSOR.V_DS_NORM, "linear_fc1": gguf.MODEL_TENSOR.V_DS_FC1,
                    "linear_fc2": gguf.MODEL_TENSOR.V_DS_FC2}[part]
            g = names[kind].format(bid=self.v["deepstack_visual_indexes"][int(i)]) + "." + tail
        else:
            g = self.gguf_name(n)
            if g is None:
                raise NotImplementedError(f"{self.hf.path}: no mmproj name for {name}")
        return [(g, self.transform(name, n, e))]


class _MossAudio(_Adapter):
    """MOSS-Transcribe-Diarize's audio tower as its mmproj: a Whisper encoder (``model.whisper_encoder.*``) by gguf-py's
    mmproj map as the converter names ultravox's (``conversion/ultravox.py``: ``a.conv1d.{1,2}``, ``a.position_embd``,
    ``a.blk.<i>.*``, ``a.post_ln``) and the VQ adaptor (``model.vq_adaptor.layers.{0,2}``: its linears, ``.3``: its
    LayerNorm) as ``mm.a.mlp.{0,2,3}``; the ``clip.audio`` keys of both (projector ``moss``; the adaptor's rows of
    ``stack_factor`` encoder rows each, its LayerNorm's eps the language model's ``rms_norm_eps``)."""

    arch = "clip"
    model_arch = gguf.MODEL_ARCH.MMPROJ

    def __init__(self, hf: HfModel):
        self.hf, self.hp = hf, hf.hparams
        self.a = a = dict(hf.config.get("audio_config") or {})
        if a.get("model_type") != "whisper":
            raise NotImplementedError(f"{hf.path}: an audio tower of type {a.get('model_type')!r} (a Whisper encoder runs)")
        self.block_count = int(a["encoder_layers"])
        self.names = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def write_metadata(self, w: gguf.GGUFWriter) -> None:
        a = self.a
        w.add_type(gguf.GGUFType.MMPROJ)
        w.add_clip_has_audio_encoder(True)
        w.add_clip_audio_projector_type("moss")
        w.add_audio_projection_dim(int(self.hp["hidden_size"]))  # (the language model's width)
        w.add_audio_embedding_length(int(a["d_model"]))
        w.add_audio_feed_forward_length(int(a["encoder_ffn_dim"]))
        w.add_audio_block_count(self.block_count)
        w.add_audio_head_count(int(a["encoder_attention_heads"]))
        w.add_audio_attention_layernorm_eps(1e-5)  # (WhisperEncoder's nn.LayerNorm: no config field)
        w.add_audio_num_mel_bins(int(a["num_mel_bins"]))
        w.add_audio_max_pos_emb(int(a["max_source_positions"]))
        w.add_audio_stack_factor(int(self.hf.config["audio_merge_size"]))
        w.add_float32("clip.audio.projector.layer_norm_epsilon", float(self.hp.get("rms_norm_eps", 1e-6)))
        w.add_string("clip.audio.activation", str(a.get("activation_function", "gelu")))

    def tensors(self, name: str) -> list[tuple[str, _Entry]]:
        if name.startswith("model.whisper_encoder."):
            n = "audio_tower." + name.removeprefix("model.whisper_encoder.")
        elif name.startswith("model.vq_adaptor.layers."):
            n = "audio.multi_modal_projector.linear_" + name.removeprefix("model.vq_adaptor.layers.")
        else:
            return []
        g = self.gguf_name(n)
        if g is None:
            raise NotImplementedError(f"{self.hf.path}: no mmproj name for {name}")
        return [(g, self.transform(name, n, self.hf._hf[name]))]


# a checkpoint's media tower as its mmproj (``HfModel(mmproj=True)``)
_TOWERS: dict[str, type[_Adapter]] = {
    "Qwen3_5ForConditionalGeneration": _Qwen3VLVision,
    "Qwen3_5MoeForConditionalGeneration": _Qwen3VLVision,
    "MossTranscribeDiarizeForConditionalGeneration": _MossAudio,
}


def architecture(path: str) -> str:
    """The GGUF architecture a checkpoint directory opens as (from its config.json alone: ``_hf_arch``)."""
    with open(os.path.join(path, "config.json")) as f:
        hf_arch = _hf_arch(json.load(f))
    if hf_arch not in _ADAPTERS:
        raise NotImplementedError(f"{path}: Hugging Face architecture {hf_arch!r} is not supported (supported: "
                                  f"{', '.join(_ADAPTERS)})")
    return _ADAPTERS[hf_arch].arch
