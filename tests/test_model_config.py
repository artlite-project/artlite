"""The check of a model's file (``artlite.model_config.check_file``) on the host: what each configuration refuses and
warns about, on small written files, and no warning on the published ones."""

import dataclasses
import inspect
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import gguf
import numpy as np
import pytest

from artlite import model_config as mc
from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights
from models.gemma4.draft import TENSORS as ASSISTANT
from models.gemma4.draft import DraftImage

from . import skeletons
from .model_files import require

LAYER = ("blk.0.attn_norm.weight", "blk.1.attn_q.weight")
# each configuration's files here: (architecture, the tensors and the metadata that make a file its own)
FILES: dict[type, list[tuple[str, tuple[str, ...], dict[str, bool]]]] = {
    **{c: [(a, LAYER, {}) for a in c.ARCHS] for c in (mc.LlamaConfig, mc.LfmConfig, mc.SparkConfig, mc.FlintConfig,
                                                      mc.MiniCPM5Config, mc.GptOssConfig, mc.InklingConfig,
                                                      mc.QwenConfig)},
    mc.GemmaConfig: [("gemma4", LAYER, {})],
    mc.DFlashConfig: [("dflash", LAYER, {})],
    mc.DSpineConfig: [("dflash", (*LAYER, "dspine_codebook.weight"), {})],
    mc.DSparkConfig: [("dflash", (*LAYER, "markov_w1.weight"), {})],
    mc.InklingDSparkConfig: [("dflash", (*LAYER, "joint_proj.weight"), {})],
    mc.ClipConfig: [("clip", ("v.patch_embd.weight",), {"clip.has_vision_encoder": True})],
    mc.AudioConfig: [("clip", ("a.position_embd.weight",), {"clip.has_audio_encoder": True})],
    mc.GenConfig: [("clip", ("a.gen.code.embd.weight",), {"clip.has_gen_audio_encoder": True})],
}


def _file(path: Path, arch: str, tensors: Iterable[str] = LAYER, **meta: bool | float | str) -> GGUFFile:
    """A GGUF file of ``arch`` with ``tensors`` (F32, (4, 4)) and the metadata ``meta`` (``__`` for a dot)."""
    w = gguf.GGUFWriter(str(path), arch)
    add: dict[type, Callable[[str, object], None]] = {bool: w.add_bool, int: w.add_uint32, float: w.add_float32,
                                                      str: w.add_string}
    for key, value in meta.items():
        add[type(value)](key.replace("__", "."), value)
    for name in tensors:
        w.add_tensor(name, np.zeros((4, 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return GGUFFile(str(path))


def test_every_config(tmp_path: Path) -> None:
    """Every configuration (and Gemma's drafter, which has none) checks its file: folded weights raise."""
    configs = [c for _, c in inspect.getmembers(mc, inspect.isclass) if hasattr(c, "from_gguf")]
    assert configs
    for c in configs:
        for arch, tensors, meta in FILES[c]:
            g = _file(tmp_path / f"{c.__name__}-{arch}.gguf", arch, tensors, prism__hadamard__version=1, **meta)
            with pytest.raises(NotImplementedError, match=r"\.gguf: weights in a Hadamard basis"):
                c.from_gguf(g)
    g = _file(tmp_path / "assistant.gguf", "gemma4-assistant", prism__hadamard__version=1)
    with pytest.raises(NotImplementedError, match="Hadamard"):
        DraftImage(g, None)


def test_repackaged_qwen4() -> None:
    """A Qwen4 file whose metadata has no EOS token takes the end tokens by their texts, and one that counts an MTP block
    it does not hold has none (published files of both kinds)."""
    g = GGUFFile(skeletons.path(mc.qwen4_gguf()))
    whole = mc.QwenConfig.from_gguf(g)
    assert whole.nextn_layers == 1 and len(whole.eos_token_ids) == 2
    del g.meta["tokenizer.ggml.eos_token_id"]
    g.tensor_info = {n: t for n, t in g.tensor_info.items() if not n.startswith("blk.40.")}
    cfg = mc.QwenConfig.from_gguf(g)
    assert sorted(cfg.eos_token_ids) == sorted(whole.eos_token_ids)
    assert dataclasses.replace(cfg, eos_token_ids=whole.eos_token_ids, nextn_layers=1) == whole
    assert cfg.nextn_layers == 0


def test_scales(tmp_path: Path) -> None:
    """A matrix's ``.scale`` is refused where the model's code does not apply it; an ``.input_scale`` and Inkling's two
    pass."""
    exps = ("blk.3.ffn_down_exps.scale", "blk.3.ffn_gate_up_exps.scale")
    for arch, name in (("qwen35", "blk.0.attn_q.scale"), ("qwen4exp", exps[0]), ("inkling2_loop", "blk.0.attn_q.scale"),
                       ("qwen4exp", "per_layer_token_embd.scale"), ("dflash", "fc.scale"), ("clip", "mm.0.scale")):
        why = mc.refusal(_file(tmp_path / "a.gguf", arch, (*LAYER, name)))
        assert why is not None and name in why and "\n" not in why, (arch, name, why)
    for arch, names in (("qwen35", ("blk.0.attn_q.input_scale",)), ("inkling2_loop", exps), ("inkling2", exps)):
        assert mc.refusal(_file(tmp_path / "b.gguf", arch, (*LAYER, *names))) is None, arch


def test_rotated_experts(tmp_path: Path) -> None:
    """Experts stored in a Hadamard basis are refused, the matrix named."""
    name = "blk.0.ffn_rot_ff_had.weight"
    why = mc.refusal(_file(tmp_path / "a.gguf", "inkling2_loop", (*LAYER, name)))
    assert why is not None and name in why


@pytest.mark.parametrize("scaling, refused", [
    ({}, False), ({"type": "none"}, False), ({"type": "none", "factor": 4.0}, False),
    ({"type": "linear", "factor": 1.0}, False), ({"type": "linear"}, False), ({"type": "linear", "factor": 4.0}, True),
    ({"factor": 4.0}, True), ({"type": "yarn", "factor": 4.0}, True), ({"type": "longrope"}, True)])
def test_rope_scaling(tmp_path: Path, caplog: pytest.LogCaptureFixture, scaling: dict[str, float | str],
                      refused: bool) -> None:
    """RoPE scaling as llama.cpp reads it (no type: linear; a linear factor of 1: none) is refused, a drafter's warned
    about."""
    path = tmp_path / "m.gguf"
    model = _file(path, "qwen35", **{f"qwen35.rope.scaling.{k}": v for k, v in scaling.items()})
    assert (mc.refusal(model) is not None) == refused
    with caplog.at_level(logging.WARNING, "artlite"):
        mc.check_file(_file(path, "dflash", **{f"dflash.rope.scaling.{k}": v for k, v in scaling.items()}))
    assert ("RoPE scaling" in caplog.text) == refused


def test_old_rope_scale(tmp_path: Path) -> None:
    """``rope.scale_linear``, the older key of a linear factor."""
    assert mc.refusal(_file(tmp_path / "a.gguf", "llama", llama__rope__scale_linear=2.0)) is not None
    assert mc.refusal(_file(tmp_path / "b.gguf", "llama", llama__rope__scale_linear=1.0)) is None


@pytest.mark.parametrize("scaling, refused", [
    ({"type": "yarn", "factor": 32.0}, False), ({"type": "linear", "factor": 4.0}, True), ({"factor": 4.0}, True),
    ({"type": "longrope"}, True)])
def test_applied_yarn(tmp_path: Path, scaling: dict[str, float | str], refused: bool) -> None:
    """gpt-oss's YaRN is applied by its code: not refused; another scaling type of it is."""
    meta = {f"gpt-oss.rope.scaling.{k}": v for k, v in scaling.items()}
    assert (mc.refusal(_file(tmp_path / "m.gguf", "gpt-oss", **meta)) is not None) == refused


def test_gpt_oss() -> None:
    """gpt-oss-20b's configuration: its layer kinds, the tokens that end a turn (not <|end|>) and YaRN's frequencies, as
    ggml's: the first 9 pairs unchanged, from pair 18 on divided by the factor, blended between them."""
    g = GGUFFile(skeletons.path(mc.gpt_oss_gguf()))
    cfg = mc.GptOssConfig.from_gguf(g)
    assert cfg.kinds == ("swa", "full") * 12 and cfg.layers("swa") == list(range(0, 24, 2))
    assert cfg.layers("moe") == list(range(24)) and not cfg.layers("dense")
    assert (cfg.hidden_size, cfg.expert_ffn, cfg.n_experts, cfg.n_experts_used, cfg.q_per_kv) == (2880, 2880, 32, 4, 8)
    assert sorted(cfg.eos_token_ids) == [199999, 200002, 200012]  # (<|endoftext|>, <|return|>, <|call|>)
    assert cfg.rope_scale == pytest.approx(1.3465736, abs=1e-6)
    plain = 150000.0 ** (-np.arange(32) / 32)
    inv = cfg.rope_inv_freq()
    assert np.allclose(inv[:9], plain[:9]) and np.allclose(inv[18:], plain[18:] / 32)
    assert np.allclose(inv[13], plain[13] * (0.5 + 0.5 / 32))


def test_unread_tensors(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Tensors the model's code does not read are named in one warning per file, a kind of them once."""
    extra = [f"blk.{layer}.{name}" for layer in range(3) for name in ("attn_q.bias", "attn_k.bias")]
    extra += ["a.weight", "b.weight", "c.weight", "blk.0.attn_q.input_scale"]
    g = _file(tmp_path / "m.gguf", "llama", (*LAYER, *extra))
    with caplog.at_level(logging.WARNING, "artlite"):
        mc.check_file(_file(tmp_path / "ok.gguf", "llama"), mc.LlamaConfig.TENSORS)
        assert not caplog.records
        for _ in range(2):
            mc.check_file(g, mc.LlamaConfig.TENSORS)
    text = "tensors that Artlite does not read (blk.*.attn_q.bias, blk.*.attn_k.bias, a.weight, b.weight, 1 more)"
    assert [r.getMessage() for r in caplog.records] == [f"{g.path}: {text}: its output may be wrong"]


@pytest.mark.parametrize("config, path", [
    *((mc.LlamaConfig, p) for p in (mc.llama_gguf("Q4_0"), mc.llama_gguf("Q4_K_M", "8B"), mc.checkpoint("llama-1B"),
                                    mc.qwen3_gguf(), mc.minicpm5_gguf("Q4_K_M", "1B"), mc.decision_gguf("kai"),
                                    mc.moss_gguf())),
    (mc.GemmaConfig, mc.gemma_gguf()), (mc.SparkConfig, mc.spark_gguf()), (mc.FlintConfig, mc.flint_gguf()),
    (mc.MiniCPM5Config, mc.minicpm5_gguf()), (mc.GptOssConfig, mc.gpt_oss_gguf()),
    (mc.InklingConfig, mc.inkling_gguf()),
    *((mc.LfmConfig, p) for p in (mc.lfm3_gguf(), mc.lfm3omni_gguf(), mc.d1_gguf())),
    *((mc.QwenConfig, p) for p in (mc.qwen_gguf(), mc.unsloth_mtp_gguf(), mc.occamy_gguf(), mc.swift_gguf(),
                                   mc.minicpmv_gguf(), mc.decision_gguf("kev"), mc.qwen4_gguf(), mc.qwen4_gsq_gguf(),
                                   mc.checkpoint("qwen3.5-0.8B")))])
def test_published_files(caplog: pytest.LogCaptureFixture, config: type, path: str) -> None:
    """A published file's tensors are all read: no warning."""
    require(path)
    with caplog.at_level(logging.WARNING, "artlite"):
        config.from_gguf(open_weights(path))
    assert not caplog.records


def test_published_drafters(caplog: pytest.LogCaptureFixture) -> None:
    """The same of the drafters that the models find beside them."""
    with caplog.at_level(logging.WARNING, "artlite"):
        for config, path in ((mc.DFlashConfig, mc.qwen_dflash_of(mc.qwen_gguf())),
                             (mc.DSpineConfig, mc.qwen_dspine_of(mc.qwen_gguf())),
                             (mc.DSparkConfig, mc.spark_dspark_of(mc.spark_gguf())),
                             (mc.InklingDSparkConfig, mc.inkling_dspark_of(mc.inkling_gguf()))):
            if path is not None:
                config.from_gguf(GGUFFile(path))
        path = mc.assistant_of(mc.gemma_gguf())
        if Path(path).exists():
            mc.check_file(GGUFFile(path), ASSISTANT)
    assert not caplog.records
