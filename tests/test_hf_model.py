"""Hugging Face checkpoint directories as model files (``artlite.hf_model``) against llama.cpp's conversion of each as
published (``CONVERTED``: BF16 files of the models dir; skipped without one): every metadata key of the converted GGUF
but general.* (the architecture and the sampling defaults kept) and the decode option llama.cpp alone reads
(``tokenizer.ggml.clean_spaces``; a file converted before llama.cpp wrote a key lacks it: ``NEWER_KEYS``),
every tensor equal as float32 (a Llama's Q / K rows in the checkpoint's rotate-half order: ``HfModel.unpermuted``;
Qwen3.5's A = -exp(A_log) within an ulp: another exp; its fused GDN projections as ``GGUFFile`` splits them); the virtual GGUF's tokenizer against the checkpoint's
tokenizer.json (gigatoken; Gemma 4: its tokenizer on the converted file) on the essay corpus and the TEXTS of
test_tokenizer.py, its chat prompt against the converted file's (no NPU). On the NPU (slow) a checkpoint gives the same teacher-forced logits as its converted file."""

import json
import struct
from pathlib import Path

import gigatoken
import numpy as np
import pytest

from artlite.gguf_model import GGUFFile, unpermute_rows
from artlite.hf_model import HfModel, has_vision_tower, is_checkpoint, open_mmproj, open_weights
from artlite.model_config import (
    AudioConfig,
    LlamaConfig,
    QwenConfig,
    checkpoint,
    gemma_gguf,
    llama_gguf,
    moss_image_dir,
    qwen3_gguf,
    qwen_gguf,
)
from models import architecture, open_model
from models.templating import render_chat
from models.tokenizer import BpeTokenizer

from .common import essays, forced_logits
from .model_files import require
from .test_tokenizer import MESSAGES, TEXTS

CASES = ["qwen3-0.6B", "qwen3.5-0.8B", "llama-1B", "gemma-4-E2B"]
# llama.cpp's conversion of each checkpoint as published: ggml-org's BF16 files, lmstudio-community's Llama 3.2 1B
CONVERTED = {"qwen3-0.6B": qwen3_gguf("0.6B-BF16"), "qwen3.5-0.8B": qwen_gguf("BF16", "0.8B"),
             "llama-1B": llama_gguf("BF16"), "gemma-4-E2B": gemma_gguf("BF16", "E2B")}
# the keys llama.cpp's converter writes that a published file converted before it did lacks
NEWER_KEYS = {"llama-1B": {"general.sampling.temp", "general.sampling.top_p", "tokenizer.ggml.add_eos_token",
                           "tokenizer.ggml.add_sep_token"},
              "qwen3-0.6B": {"tokenizer.ggml.add_eos_token", "tokenizer.ggml.normalizer.nfc"}}
SKIP_KEYS = ("general.", "tokenizer.ggml.clean_spaces")
KEEP_KEYS = ("general.architecture", "general.sampling.")
_FILES: dict[str, tuple[HfModel, GGUFFile]] = {}


def _files(case: str) -> tuple[HfModel, GGUFFile]:
    if case not in _FILES:
        require(checkpoint(case), CONVERTED[case])
        _FILES[case] = HfModel(checkpoint(case)), GGUFFile(CONVERTED[case])
    return _FILES[case]


@pytest.mark.parametrize("case", CASES)
def test_metadata(case: str) -> None:
    hf, gg = _files(case)
    assert hf.arch == gg.arch == architecture(checkpoint(case))
    assert is_checkpoint(checkpoint(case)) and isinstance(open_weights(checkpoint(case)), HfModel)
    want = {k for k in [*gg.meta, *gg._string_arrays] if not k.startswith(SKIP_KEYS) or k.startswith(KEEP_KEYS)}
    got = {*hf.meta, *hf._strings}
    newer = NEWER_KEYS.get(case, set())
    assert want == got - newer and newer <= got, (sorted(want - got), sorted(got - want))
    for k in sorted(want):
        if k in gg._string_arrays:
            assert hf.strings(k) == gg.strings(k), k
        elif isinstance(gg.meta[k], np.ndarray):
            assert np.array_equal(hf.meta[k], gg.meta[k]) and hf.meta[k].dtype == gg.meta[k].dtype, k
        elif isinstance(gg.meta[k], float):
            assert np.float32(hf.meta[k]) == np.float32(gg.meta[k]), (k, hf.meta[k], gg.meta[k])
        else:
            assert hf.meta[k] == gg.meta[k], (k, hf.meta[k], gg.meta[k])


@pytest.mark.parametrize("case", CASES)
def test_tensors(case: str) -> None:
    hf, gg = _files(case)
    assert set(hf.tensor_info) == set(gg.tensor_info)
    heads = {"attn_q": hf.hparams["num_attention_heads"], "attn_k": hf.hparams["num_key_value_heads"]}
    for name, (dims, qtype, _, _) in gg.tensor_info.items():
        assert hf.tensor_info[name][:2] == (dims, qtype), (name, hf.tensor_info[name][:2], (dims, qtype))
        want, got = gg.tensor(name).dequantize(), hf.tensor(name).dequantize()
        kind = name.split(".")[-2]
        if hf.arch == "llama" and kind in heads:
            want = want[unpermute_rows(heads[kind], want.shape[0])]
        if name.endswith("ssm_a"):
            assert np.abs(want.view(np.int32) - got.view(np.int32)).max() <= 1, name
        else:
            assert np.array_equal(want, got), name


@pytest.mark.parametrize("case", CASES)
def test_tokenizer(case: str) -> None:
    """The virtual GGUF's vocabulary tokenizes as the checkpoint's tokenizer.json."""
    hf, gg = _files(case)
    with open(f"{checkpoint(case)}/tokenizer.json", "rb") as f:
        ref = gigatoken.Tokenizer.from_json(f.read())
    if hf.arch == "gemma4":  # (its own tokenizer on the metadata: against the converted file's)
        from models.gemma4.tokenizer import GemmaTokenizer

        encode, theirs = GemmaTokenizer(hf).encode, GemmaTokenizer(gg).encode
        for text in [*TEXTS, essays()[:400_000]]:
            assert encode(text) == theirs(text), text[:80]
        assert render_chat(hf, MESSAGES) == render_chat(gg, MESSAGES)
        return
    else:
        encode = BpeTokenizer(hf).encode
    for text in [*TEXTS, essays()[:400_000]]:
        assert encode(text) == ref.encode(text).tolist(), text[:80]
    assert render_chat(hf, MESSAGES) == render_chat(gg, MESSAGES)


def test_moss() -> None:
    """MOSS-Transcribe-Diarize's checkpoint (llama.cpp converts none): its language model as architecture ``moss`` with
    Qwen3's keys and tensor names, the output weight the tokens' embedding, the audio span's keys of its processor;
    its audio tower as an mmproj of gguf-py's Whisper encoder names, a conv's filters in the file's order."""
    path = checkpoint("moss-transcribe-diarize")
    require(path)
    hf = HfModel(path)
    assert hf.arch == architecture(path) == "moss" and not has_vision_tower(path)
    cfg = LlamaConfig.from_gguf(hf)
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
            cfg.qk_norm) == (28, 1024, 16, 8, 128, True)
    assert (hf.meta["moss.audio.tokens_per_second"], hf.meta["moss.audio.time_marker_seconds"]) == (12.5, 5)
    assert all(n.startswith(("blk.", "token_embd.", "output")) for n in hf.tensor_info) and len(hf.tensor_info) == 311
    assert hf.tensor_info["output.weight"] == hf.tensor_info["token_embd.weight"]
    assert np.shares_memory(hf.tensor("output.weight").raw, hf.tensor("token_embd.weight").raw)
    assert "<|audio_pad|>" in render_chat(hf, [{"role": "user", "content": [{"type": "audio", "audio": ""}]}])
    mm = open_mmproj(path)
    a = AudioConfig.from_gguf(mm)
    assert (a.projector, a.hidden, a.ffn, a.layers, a.heads, a.mel_bins, a.projection_dim) == \
        ("moss", 1024, 4096, 24, 16, 80, 1024)
    assert abs(a.eps - 1e-5) < 1e-12 and mm.meta["clip.audio.projector.stack_factor"] == 4
    assert mm.meta["clip.audio.max_pos_emb"] == 1500 and abs(mm.meta["clip.audio.projector.layer_norm_epsilon"] - 1e-6) < 1e-12
    names = set(mm.tensor_info)
    per_layer = {f"a.blk.5.{t}.{k}" for t in ("attn_q", "attn_v", "attn_out", "ffn_up", "ffn_down", "ln1", "ln2")
                 for k in ("weight", "bias")} | {"a.blk.5.attn_k.weight"}
    assert per_layer <= names and "a.blk.5.attn_k.bias" not in names and len(names) == 24 * 15 + 13
    assert {"a.conv1d.1.weight", "a.conv1d.2.bias", "a.position_embd.weight", "a.post_ln.weight", "mm.a.mlp.0.weight",
            "mm.a.mlp.2.bias", "mm.a.mlp.3.weight"} <= names
    assert mm.tensor_info["a.conv1d.2.weight"][:2] == ((3, 1024, 1024), "BF16")
    w = hf.hf_f32("model.whisper_encoder.conv1.weight")  # ((out, in, taps): a filter's elements in the file's order)
    assert np.array_equal(mm.tensor("a.conv1d.1.weight").dequantize().reshape(w.shape), w)


def test_moss_image_dit() -> None:
    """MOSS-Image's DiT (a diffusers component, its class in ``_class_name``; llama.cpp converts none) as architecture
    ``moss_image``: the config's geometry as keys, the checkpoint's tensors under their names with ``layers.<i>.`` as
    ``blk.<i>.`` (matrices as stored, vectors F32), the RoPE bands left out."""
    path = f"{moss_image_dir()}/transformer"
    require(path)
    hf = HfModel(path)
    assert hf.arch == architecture(path) == "moss_image" and is_checkpoint(path) and not has_vision_tower(path)
    assert {k: v for k, v in hf.meta.items() if k.startswith("moss_image.")} == {
        "moss_image.block_count": 42, "moss_image.embedding_length": 3072, "moss_image.feed_forward_length": 8192,
        "moss_image.attention.head_count": 24, "moss_image.rope.freq_base": 10000.0,
        "moss_image.text_embedding_length": 4096, "moss_image.time_embedding_length": 256,
        "moss_image.latent_channels": 128}
    assert len(hf.tensor_info) == len(hf.hf_names()) - 1 and "rope.bands" not in hf.tensor_info
    assert not any(n.startswith("layers.") for n in hf.tensor_info)
    assert sum(n.startswith("blk.41.") for n in hf.tensor_info) == 10
    for name, hf_name, info in (
            ("blk.7.proj.ffn_up_gate.weight", "layers.7.proj.ffn_up_gate.weight", ((3072, 16384), "BF16")),
            ("blk.0.q_norm.weight", "layers.0.q_norm.weight", ((128,), "F32")),
            ("text_embedder.blocks.1.qkv.bias", "text_embedder.blocks.1.qkv.bias", ((9216,), "F32")),
            ("shared_block_modulation.weight", "shared_block_modulation.weight", ((3072, 18432), "BF16"))):
        assert hf.tensor_info[name][:2] == info, name
        assert np.array_equal(hf.tensor(name).dequantize().reshape(hf.hf_f32(hf_name).shape), hf.hf_f32(hf_name)), name


def test_moss_image_fused_qkv(tmp_path: Path) -> None:
    """A MOSS-Image DiT with fused Q, K and V projections (ComfyUI's single-file repack) reads as the same tensors as
    one that has them apart, in place."""
    rng = np.random.default_rng(5)
    q, k, v = (rng.standard_normal((8, 6)).astype(np.float32) for _ in "qkv")
    norm = rng.standard_normal(6).astype(np.float32)
    parts = {"apart": {f"layers.0.proj.{c}.weight": w for c, w in zip("qkv", (q, k, v), strict=True)},
             "fused": {"layers.0.proj.qkv.weight": np.concatenate([q, k, v])}}
    files = {}
    for case, tensors in parts.items():
        (tmp_path / case).mkdir()
        (tmp_path / case / "config.json").write_text(json.dumps({"_class_name": "MOSSImageTransformer", "num_layers": 1}))
        header, data = {}, b""
        for name, w in {**tensors, "layers.0.q_norm.weight": norm}.items():
            header[name] = {"dtype": "F32", "shape": w.shape, "data_offsets": [len(data), len(data) + w.nbytes]}
            data += w.tobytes()
        head = json.dumps(header).encode()
        head += b" " * (-len(head) % 8)
        (tmp_path / case / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + data)
        files[case] = HfModel(str(tmp_path / case))
    apart, fused = files["apart"], files["fused"]
    assert set(fused.hf_names()) == set(apart.hf_names()) and set(fused.tensor_info) == set(apart.tensor_info)
    for name in apart.tensor_info:
        assert fused.tensor_info[name][:2] == apart.tensor_info[name][:2], name
        assert np.array_equal(fused.tensor(name).dequantize(), apart.tensor(name).dequantize()), name
        assert fused.computed(name) == apart.computed(name)  # (matrices in place, vectors as F32)


def test_moss_image_text_encoder() -> None:
    """MOSS-Image's text encoder (``Qwen3_5Model``: Qwen3.5-9B's text model without a head, the tokenizer in the
    pipeline's ``tokenizer/``) against llama.cpp's conversion of Qwen3.5-9B (the same network): its keys and values
    (but the pre-tokenizer, Qwen2's in this tokenizer.json, the keys the converter writes since that file, and pooling
    none: an embedding model), its tensors and their shapes (no ``output.weight``); its tokenizer as the checkpoint's tokenizer.json (combining marks
    split as Qwen2's), the official prompt of a caption."""
    path, converted = f"{moss_image_dir()}/text_encoder", qwen_gguf("Q4_K_M", "9B")
    require(path, converted)
    hf, gg = HfModel(path), GGUFFile(converted)
    assert hf.arch == architecture(path) == "qwen35" and hf.meta["tokenizer.ggml.pre"] == "qwen2"
    want = {k for k in [*gg.meta, *gg._string_arrays] if not k.startswith(SKIP_KEYS) or k.startswith(KEEP_KEYS)}
    newer = {"qwen35.attention.recurrent_layers", "tokenizer.ggml.add_eos_token", "tokenizer.ggml.normalizer.nfc"}
    assert want == {*hf.meta, *hf._strings} - newer - {"qwen35.pooling_type"} and hf.meta["qwen35.pooling_type"] == 0
    for k in sorted(want - {"tokenizer.ggml.pre"}):
        if k in gg._string_arrays:
            assert hf.strings(k) == gg.strings(k), k
        elif isinstance(gg.meta[k], np.ndarray):
            assert np.array_equal(hf.meta[k], gg.meta[k]), k
        else:
            assert hf.meta[k] == gg.meta[k] or np.float32(hf.meta[k]) == np.float32(gg.meta[k]), k
    assert set(gg.tensor_info) - set(hf.tensor_info) == {"output.weight"} and set(hf.tensor_info) < set(gg.tensor_info)
    assert all(hf.tensor_info[n][0] == gg.tensor_info[n][0] for n in hf.tensor_info)
    assert QwenConfig.from_gguf(hf).hidden_size == 4096
    with open(f"{moss_image_dir()}/tokenizer/tokenizer.json", "rb") as f:
        ref = gigatoken.Tokenizer.from_json(f.read())
    encode = BpeTokenizer(hf).encode
    marks = "नमस्ते दुनिया, สวัสดีครับ"  # (the official tokenizer's ids, transformers 5.24)
    assert encode(marks) == [58069, 84237, 75681, 196965, 33228, 148799, 70184, 58069, 153503, 23121, 11, 148340, 35982,
                             22547, 149082, 27399, 148323, 80665]
    for text in [*TEXTS, marks, essays()[:200_000]]:
        assert encode(text) == ref.encode(text).tolist(), text[:80]
    prompt = render_chat(hf, [{"role": "user", "content": "A cat"}], enable_thinking=True)
    assert prompt == "<|im_start|>user\nA cat<|im_end|>\n<|im_start|>assistant\n<think>\n"


@pytest.mark.slow
@pytest.mark.parametrize("case", [c for c in CASES if c != "gemma-4-E2B"])  # (E2B's double-wide MLP: not run)
def test_npu_logits(case: str) -> None:
    """A checkpoint and its converted file: the same weight image and logits (Qwen3.5: its A within an ulp, the logits
    within 1e-3 of their range)."""
    require(checkpoint(case), CONVERTED[case])
    text = "Photosynthesis is the process by which plants convert light energy into chemical energy."
    out = []
    for path in (checkpoint(case), CONVERTED[case]):
        model = open_model(path)
        seq = model.chat([{"role": "user", "content": "Explain photosynthesis."}]) + model.encode(text)
        out.append(forced_logits(model.load(capacity=256), seq, len(seq) - 24, batch=1))
    if case.startswith("qwen3.5"):
        assert np.abs(out[0] - out[1]).max() < 1e-3 * np.ptp(out[1])
        assert (out[0].argmax(-1) == out[1].argmax(-1)).all()
    else:
        assert np.array_equal(out[0], out[1])
