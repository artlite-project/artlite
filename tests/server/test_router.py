"""artlite-server's router mode on the host (no NPU): the catalog of a directory of small GGUF files and image
pipelines' diffusers directories without weights (ids, skipped files, vision encoders, the header cache, presets), and
the router under uvicorn with model servers that run ``models.server.child`` with the fake model of ``fakes`` (it
replies with its file's name; a file named ``fail-*`` fails to load, ``waitload-*`` loads slowly, ``stuckload-*`` never
ends its load, ``slow-*`` replies slowly and long) and with a fake image pipeline (``FakePipe``). Each model server is a
process (~2 s to start). Serving the fake models with the web UI, for a manual check of its model picker in a browser:

    python tests/server/test_router.py [--port 8080]
"""

import argparse
import base64
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections.abc import Callable, Iterator

import httpx
import numpy as np
import pytest
import uvicorn
from gguf import GGMLQuantizationType, GGUFWriter
from PIL import Image
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK, InvalidStatus
from websockets.sync.client import connect as ws_connect

from artlite import settings
from artlite.model_config import checkpoint
from models import Txt2Img
from models.audio import wav_bytes
from models.server import catalog as catalog_module
from models.server import ui
from models.server.catalog import Catalog, read_preset, render
from models.server.cli_options import arg_parser, parse_cors
from models.server.process import listen
from models.server.realtime import TRANSCRIPTION_EVENT as TRANSCRIPTION
from models.server.router import Router, RouterOptions, create_router_app

if __package__:  # (not when run as a script: the router's model servers, the manual check)
    from ..model_files import require

CHILD = [sys.executable, os.path.abspath(__file__), "--child"]


def write_gguf(path: str, *, arch: str = "llama", n_embd: int = 64,
               qtype: GGMLQuantizationType = GGMLQuantizationType.Q4_0, projector: str = "minicpmv4_7",
               audio: str | None = None, omni: bool = False, strings: dict[str, str] | None = None,
               split: bool = False) -> str:
    """A small GGUF file: a model of ``arch`` with one matrix of ``qtype`` and the metadata ``strings``, or a vision
    encoder (``arch="clip"``; with ``audio``: a speech encoder of that projector instead; ``omni``: LFM3-Omni's, a vision
    tower, a speech encoder and a speech generator); ``split``: the model in two files, as gguf-split names them (the
    first one's path returned); written next to the path and moved there (a server may have the old one mapped)."""
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=folder)
    w = GGUFWriter(os.path.join(tmp, os.path.basename(path)), arch, split_max_tensors=int(split))
    if omni:
        for k in ("vision", "audio", "gen_audio"):
            w.add_bool(f"clip.has_{k}_encoder", True)
        w.add_string("clip.vision.projector_type", "lfm3vl")
        w.add_string("clip.audio.projector_type", "lfm3a")
        w.add_string("clip.gen.audio.projector_type", "lfm3a_gen")
        w.add_uint32("clip.vision.projection_dim", n_embd)
        w.add_tensor("v.patch_embd.weight", np.zeros((4, 4), np.float32))
    elif arch == "clip" and audio is not None:
        w.add_bool("clip.has_audio_encoder", True)
        w.add_string("clip.audio.projector_type", audio)
        w.add_uint32("clip.audio.projection_dim", n_embd)
        w.add_tensor("a.position_embd.weight", np.zeros((4, 4), np.float32))
    elif arch == "clip":
        w.add_string("clip.projector_type", projector)
        w.add_uint32("clip.vision.projection_dim", n_embd)
        w.add_tensor("v.patch_embd.weight", np.zeros((4, 4), np.float32))
    else:
        w.add_context_length(8192)
        w.add_embedding_length(n_embd)
        w.add_tokenizer_model("gpt2")
        w.add_token_list(["<s>", "</s>", "a"])
        w.add_bos_token_id(0)
        w.add_eos_token_id(1)
        w.add_file_type(2)
        for key, value in (strings or {}).items():
            w.add_string(key, value)
        block, nbytes = {GGMLQuantizationType.Q4_0: (32, 18), GGMLQuantizationType.TQ1_0: (256, 54)}[qtype]
        w.add_tensor("token_embd.weight", np.zeros((n_embd, 256 // block * nbytes), np.uint8), raw_dtype=qtype)
        w.add_tensor("output_norm.weight", np.ones(n_embd, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    written = sorted(os.listdir(tmp))
    for name in written:
        os.replace(os.path.join(tmp, name), os.path.join(folder, name))
    os.rmdir(tmp)
    return os.path.join(folder, written[0])


@pytest.fixture
def models_dir(tmp_path: object) -> str:
    """org/a-GGUF: two quantizations and a drafter; org/vl-GGUF: a qwen35 model and two vision encoders;
    org/bad-GGUF: a file of a type without a tile format, one of an unknown architecture, one with RoPE scaling,
    a LoRA adapter; a file at the top."""
    d = str(tmp_path / "models")
    for name in ("a-Q4_0.gguf", "a-Q8_0.gguf", "mtp-a-Q4_0.gguf"):
        write_gguf(f"{d}/org/a-GGUF/{name}")
    write_gguf(f"{d}/org/vl-GGUF/vl-1B-Q4_K_M.gguf", arch="qwen35", n_embd=96)
    write_gguf(f"{d}/org/vl-GGUF/mmproj-model-f16.gguf", arch="clip", n_embd=96)
    write_gguf(f"{d}/org/vl-GGUF/mmproj-model-f16-4x.gguf", arch="clip", n_embd=96)
    write_gguf(f"{d}/org/bad-GGUF/bad-TQ1_0.gguf", qtype=GGMLQuantizationType.TQ1_0)
    write_gguf(f"{d}/org/bad-GGUF/other-Q4_0.gguf", arch="phi3")
    write_gguf(f"{d}/org/bad-GGUF/yarn-Q4_0.gguf", strings={"llama.rope.scaling.type": "yarn"})
    write_gguf(f"{d}/org/bad-GGUF/lora-Q4_0.gguf", strings={"general.type": "adapter"})
    write_gguf(f"{d}/top.gguf")
    return d


def write_pipeline(path: str, *, pipeline: str = "MOSSImagePipeline") -> str:
    """A diffusers directory of ``pipeline`` with MOSS-Image's configurations (no weights: the fake child's ``FakePipe``
    takes the pipeline's place)."""
    index = {"_class_name": pipeline, "scheduler": ["pipeline_moss_image", "MOSSImageScheduler"],
             "text_encoder": ["transformers", "Qwen3_5Model"], "transformer": ["pipeline_moss_image",
                                                                               "MOSSImageTransformer"],
             "vae": ["diffusers", "AutoencoderKLFlux2"]}
    for name, config in (("", index), ("transformer", {"latent_channels": 128}), ("scheduler", {})):
        os.makedirs(os.path.join(path, name), exist_ok=True)
        with open(os.path.join(path, name, "config.json" if name == "transformer" else
                               "scheduler_config.json" if name else "model_index.json"), "w") as f:
            json.dump(config, f)
    return path


def write_checkpoint(path: str) -> str:
    """A headless Qwen3.5 text model's directory, as a pipeline's ``text_encoder/`` (no weights)."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3_5Model"], "model_type": "qwen3_5_text"}, f)
    with open(os.path.join(path, "model.safetensors"), "wb"):
        pass
    return path


def catalog_of(models_dir: str, tmp_path: object, **kw: object) -> Catalog:
    return Catalog(models_dir, parser=arg_parser(env=False), cache=str(tmp_path / "cache"), **kw)


def router_of(catalog: Catalog, **kw: object) -> Router:
    """A router with the command line's defaults (one model at a time, loaded by its requests) under ``kw``."""
    return Router(catalog, **{"models_max": 1, "autoload": True, "defaults": arg_parser(env=False).parse_args([])} | kw)


# ----------------------------------------------------------------------
# The catalog
# ----------------------------------------------------------------------


def test_catalog_qwen3vl(tmp_path: object) -> None:
    """A Qwen model's directory: its vision encoder is the Qwen3-VL mmproj of its width (neither another model's wider
    mmproj nor MiniCPM-V's matches it)."""
    d = str(tmp_path / "models")
    write_gguf(f"{d}/org/q-GGUF/q-35B-A3B-Q4_K_M.gguf", arch="qwen35moe", n_embd=128)
    write_gguf(f"{d}/org/q-GGUF/mmproj-q-BF16.gguf", arch="clip", n_embd=128, projector="qwen3vl_merger")
    write_gguf(f"{d}/org/q-GGUF/mmproj-27B-BF16.gguf", arch="clip", n_embd=256, projector="qwen3vl_merger")
    write_gguf(f"{d}/org/q-GGUF/mmproj-f16.gguf", arch="clip", n_embd=128, projector="other_projector")
    entries = catalog_of(d, tmp_path).scan()
    assert os.path.basename(entries["org/q-GGUF:Q4_K_M"].mmproj) == "mmproj-q-BF16.gguf"
    assert entries["org/q-GGUF:Q4_K_M"].media == ["image", "video"]


def test_catalog_split(tmp_path: object, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A split model is one entry, its first file, in the layouts of Qwen4's repositories: unsloth's folder per
    quantization (left out of the id, the encoder beside it), bartowski's folder named as the model, ISTA-DASLab's flat
    files with the second one a link to ``ngram/``. A file missing: skipped, by name. A change of any file is one of the
    model."""
    caplog.set_level("INFO")
    d = str(tmp_path / "models")
    u, i = f"{d}/unsloth/q-GGUF", f"{d}/ista/q-GGUF"
    first = write_gguf(f"{u}/UD-IQ4_XS/q-UD-IQ4_XS.gguf", arch="qwen4exp", n_embd=96, split=True)
    assert os.path.basename(first) == "q-UD-IQ4_XS-00001-of-00002.gguf"
    write_gguf(f"{u}/UD-Q4_K_XL/q-UD-Q4_K_XL.gguf", arch="qwen4exp", n_embd=96, split=True)
    write_gguf(f"{u}/v2/q-Q4_0.gguf", arch="qwen4exp", n_embd=96)  # (no quantization's folder)
    write_gguf(f"{u}/mmproj-BF16.gguf", arch="clip", n_embd=96, projector="qwen3vl_merger")
    write_gguf(f"{d}/bartowski/q-GGUF/q-Q8_0/q-Q8_0.gguf", split=True)
    flat = write_gguf(f"{i}/q-IQ3_S.gguf", arch="qwen4exp", split=True).replace("-00001-", "-00002-")
    os.mkdir(f"{i}/ngram")
    os.rename(flat, f"{i}/ngram/q-ngram-Q8_0.gguf")
    os.symlink("ngram/q-ngram-Q8_0.gguf", flat)
    os.remove(write_gguf(f"{i}/q-IQ2_S.gguf", split=True).replace("-00001-", "-00002-"))
    os.remove(write_gguf(f"{i}/q-Q3_K.gguf", split=True))
    cat = catalog_of(d, tmp_path)
    entries = cat.scan()
    IQ4 = "unsloth/q-GGUF:IQ4_XS"
    assert list(entries) == ["bartowski/q-GGUF:Q8_0", "ista/q-GGUF:IQ3_S", "unsloth/q-GGUF/v2:Q4_0", IQ4,
                             "unsloth/q-GGUF:Q4_K_XL"]
    e = entries[IQ4]
    assert e.path == first and e.name == "q-UD-IQ4_XS" and e.mmproj == f"{u}/mmproj-BF16.gguf" and \
        e.media == ["image", "video"]
    assert cat.argv(e) == ["-m", first, "-a", IQ4, "--mmproj", e.mmproj]
    assert cat.find("unsloth/q-GGUF/UD-IQ4_XS/q-UD-IQ4_XS-00001-of-00002.gguf") is e
    assert e.header["n_params"] == 96 * 256 + 96  # (both files' tensors)
    assert entries["unsloth/q-GGUF/v2:Q4_0"].mmproj is None and entries["ista/q-GGUF:IQ3_S"].mmproj is None
    logged = sorted(r.getMessage() for r in caplog.records if r.getMessage().startswith("not served"))
    assert len(logged) == 2, logged
    assert logged[0].startswith("not served: ista/q-GGUF/q-IQ2_S-00001-of-00002.gguf (") and \
        "q-IQ2_S-00002-of-00002.gguf is missing: the model is split into 2 files" in logged[0]
    assert logged[1] == ("not served: ista/q-GGUF/q-Q3_K-00002-of-00002.gguf (a split model's file without its first "
                         "one, q-Q3_K-00001-of-00002.gguf)")
    # the header cache and a running model's signature: any of the files
    read: list[str] = []
    real = catalog_module.header
    monkeypatch.setattr(catalog_module, "header", lambda p: read.append(p) or real(p))
    router = router_of(cat, spare=False)
    before = router.signature(e)
    table = f"{i}/ngram/q-ngram-Q8_0.gguf"
    catalog_of(d, tmp_path).scan()
    assert first not in read and router.signature(e) == before
    read.clear()
    os.utime(first.replace("-00001-", "-00002-"), ns=(1, 1))
    os.utime(table, ns=(1, 1))
    assert set(catalog_of(d, tmp_path).scan()) == set(entries) and router.signature(e) != before
    assert {first, flat.replace("-00002-", "-00001-")} <= set(read)
    os.remove(table)
    assert "ista/q-GGUF:IQ3_S" not in catalog_of(d, tmp_path).scan()
    # the models directory is the repository, or the quantization's folder
    top = catalog_of(u, tmp_path).scan()
    assert top["q-UD-IQ4_XS"].mmproj == e.mmproj
    assert list(catalog_of(f"{u}/UD-IQ4_XS", tmp_path).scan()) == ["q-UD-IQ4_XS"]


def test_catalog_same_names(tmp_path: object) -> None:
    """Files whose ids would be one without their quantization's folder or their file numbers: an id each."""
    d = str(tmp_path / "models")
    write_gguf(f"{d}/org/a-GGUF/a-Q4_0.gguf")
    write_gguf(f"{d}/org/a-GGUF/a-Q4_0.gguf", split=True)
    write_gguf(f"{d}/org/a-GGUF/Q4_0/a-Q4_0.gguf")
    write_gguf(f"{d}/org/a-GGUF/Q8_0/a-Q8_0.gguf")
    entries = catalog_of(d, tmp_path).scan()
    assert {i: os.path.relpath(e.path, f"{d}/org/a-GGUF") for i, e in entries.items()} == {
        "org/a-GGUF:a-Q4_0": "a-Q4_0.gguf", "org/a-GGUF:a-Q4_0-00001-of-00002": "a-Q4_0-00001-of-00002.gguf",
        "org/a-GGUF/Q4_0:a-Q4_0": "Q4_0/a-Q4_0.gguf", "org/a-GGUF:Q8_0": "Q8_0/a-Q8_0.gguf"}


def test_catalog_audio(tmp_path: object) -> None:
    """An LFM3 model's directory with LFM3-Audio's mmproj: its speech encoder (a model of another class does not take
    it)."""
    d = str(tmp_path / "models")
    write_gguf(f"{d}/org/a-GGUF/a-Q4_K_M.gguf", arch="lfm3", n_embd=128)
    write_gguf(f"{d}/org/a-GGUF/mmproj-a-Q8_0.gguf", arch="clip", n_embd=128, audio="lfm3a")
    write_gguf(f"{d}/org/q-GGUF/q-Q4_K_M.gguf", arch="qwen35", n_embd=128)
    write_gguf(f"{d}/org/q-GGUF/mmproj-a-Q8_0.gguf", arch="clip", n_embd=128, audio="lfm3a")
    entries = catalog_of(d, tmp_path).scan()
    a, q = entries["org/a-GGUF:Q4_K_M"], entries["org/q-GGUF:Q4_K_M"]
    assert os.path.basename(a.mmproj) == "mmproj-a-Q8_0.gguf" and a.media == ["audio"]
    assert q.mmproj is None and q.media == []


def test_catalog_omni(tmp_path: object) -> None:
    """An LFM3 model's directory with LFM3-Omni's mmproj (a tower, a speech encoder, a speech generator): images, audio
    and videos in, speech out (the listing's modalities)."""
    d = str(tmp_path / "models")
    write_gguf(f"{d}/org/o-GGUF/o-Q4_K_M.gguf", arch="lfm3", n_embd=128)
    write_gguf(f"{d}/org/o-GGUF/mmproj-o-Q8_0.gguf", arch="clip", n_embd=128, omni=True)
    cat = catalog_of(d, tmp_path)
    entries = cat.scan()
    o = entries["org/o-GGUF:Q4_K_M"]
    assert os.path.basename(o.mmproj) == "mmproj-o-Q8_0.gguf" and o.media == ["image", "audio", "video", "speech"]
    cat.entries = entries
    m = router_of(cat, spare=False).listing()["data"][0]["architecture"]
    assert m["input_modalities"] == ["text", "image", "audio", "video"] and m["output_modalities"] == ["text", "audio"]


def test_catalog_checkpoint(tmp_path: object) -> None:
    """A Hugging Face checkpoint directory in the models directory: a model named by its path."""
    src = checkpoint("qwen3-0.6B")
    require(src)
    d = tmp_path / "models"
    (d / "Qwen").mkdir(parents=True)
    os.symlink(src, d / "Qwen" / "Qwen3-0.6B")
    entries = catalog_of(str(d), tmp_path).scan()
    assert list(entries) == ["Qwen/Qwen3-0.6B"] and entries["Qwen/Qwen3-0.6B"].header["arch"] == "qwen3"
    assert entries["Qwen/Qwen3-0.6B"].names == ["Qwen/Qwen3-0.6B"]


def test_catalog_checkpoint_tower(tmp_path: object) -> None:
    """A checkpoint directory with a Qwen3-VL vision tower (z-lab's Qwen3.5-0.8B-PARO) as its encoder."""
    src = checkpoint("qwen3.5-0.8B-paro")
    require(src)
    d = tmp_path / "models"
    (d / "z-lab").mkdir(parents=True)
    os.symlink(src, d / "z-lab" / "Qwen3.5-0.8B-PARO")
    e = catalog_of(str(d), tmp_path).scan()["z-lab/Qwen3.5-0.8B-PARO"]
    assert e.mmproj == e.path and e.media == ["image"]


def test_catalog_own_tower(tmp_path: object) -> None:
    """A model whose files hold its encoder (MOSS-Transcribe-Diarize's checkpoint directory: its audio tower): audio in
    its listing, no encoder file."""
    src = checkpoint("moss-transcribe-diarize")
    require(src)
    d = tmp_path / "models"
    (d / "OpenMOSS-Team").mkdir(parents=True)
    os.symlink(src, d / "OpenMOSS-Team" / "MOSS-Transcribe-Diarize")
    cat = catalog_of(str(d), tmp_path)
    cat.entries = cat.scan()
    e = cat.entries["OpenMOSS-Team/MOSS-Transcribe-Diarize"]
    assert e.header["arch"] == "moss" and e.mmproj is None and e.media == ["audio"]
    assert router_of(cat, spare=False).listing()["data"][0]["architecture"]["input_modalities"] == ["text", "audio"]


def test_catalog_diffusers(tmp_path: object, caplog: pytest.LogCaptureFixture) -> None:
    """A diffusers directory is one image model, named by its path and its own name; its components are no models, not
    when they link elsewhere (transformer/ outside the models directory, a text_encoder/ two pipelines share inside it);
    a pipeline Artlite does not run is skipped; the log says why, once."""
    caplog.set_level("INFO")
    d = tmp_path / "models"
    sft, base = str(d / "OpenMOSS-Team" / "MOSS-Image-SFT"), str(d / "OpenMOSS-Team" / "MOSS-Image-Base")
    shared = write_checkpoint(str(d / "shared" / "text_encoder"))
    write_gguf(f"{shared}/te-Q4_0.gguf")
    for path in (sft, base):
        write_pipeline(path)
        os.symlink(shared, os.path.join(path, "text_encoder"))
    elsewhere = tmp_path / "elsewhere" / "transformer"
    elsewhere.parent.mkdir()
    os.rename(os.path.join(sft, "transformer"), elsewhere)
    os.symlink(elsewhere, os.path.join(sft, "transformer"))
    write_pipeline(str(d / "other" / "xl"), pipeline="StableDiffusionXLPipeline")
    write_checkpoint(str(d / "other" / "xl" / "text_encoder"))
    write_gguf(f"{d}/org/a-GGUF/a-Q4_0.gguf")
    cat = catalog_of(str(d), tmp_path)
    ids = ["OpenMOSS-Team/MOSS-Image-Base", "OpenMOSS-Team/MOSS-Image-SFT", "org/a-GGUF:Q4_0"]
    assert list(cat.scan()) == list(cat.scan()) == ids
    logged = sorted(r.getMessage() for r in caplog.records if r.getMessage().startswith("not served"))
    assert len(logged) == 3, logged
    assert "other/xl" in logged[0] and "'StableDiffusionXLPipeline' is not supported" in logged[0]
    assert logged[1].startswith("not served: shared/text_encoder (a component of the image pipeline OpenMOSS-Team/")
    assert logged[2].startswith("not served: shared/text_encoder/te-Q4_0.gguf (a component of the image pipeline")
    e = cat.scan()["OpenMOSS-Team/MOSS-Image-SFT"]
    assert e.image and e.header == {"pipeline": "MOSSImagePipeline"} and e.mmproj is None and e.media == []
    assert e.names == ["OpenMOSS-Team/MOSS-Image-SFT", "MOSS-Image-SFT"]
    cat.entries = cat.scan()
    assert cat.find("MOSS-Image-SFT") is not None and cat.argv(e) == ["-m", sft, "-a", e.id]
    m = next(m for m in router_of(cat, spare=False).listing()["data"] if m["id"] == e.id)
    assert m["architecture"] == {"input_modalities": ["text"], "output_modalities": ["image"]}
    assert m["meta"]["architecture"] == "MOSSImagePipeline" and m["meta"]["n_ctx"] == 0
    # a models directory that is one pipeline: none of its components is a model
    assert catalog_of(sft, tmp_path).scan() == {}


def test_catalog_image_options(models_dir: str, tmp_path: object) -> None:
    """An image model's server takes its own options only: the command line's and [*]'s others are left out (a chat
    model's), its section's are passed on (a LoRA list's files found as models are); [*]'s text-encoder goes to no chat
    model."""
    img = write_pipeline(f"{models_dir}/org/img")
    other = write_pipeline(str(tmp_path / "elsewhere" / "img2"))
    preset = tmp_path / "models.ini"
    encoder = write_gguf(str(tmp_path / "te-Q4_0.gguf"))
    preset.write_text(f"""[*]
c = 8192
seed = 3
text-encoder = {encoder}

[org/img]
alias = painter
load-on-startup = true

[mine]
model = {other}
text-encoder =
lora = org/a-GGUF/a-Q4_0.gguf:0.5,{encoder}
""")
    c = catalog_of(models_dir, tmp_path, preset=str(preset), options={"temp": 0.5, "verbose": True})
    entries = c.scan()
    e, a = entries["org/img"], entries["org/a-GGUF:Q4_0"]
    assert e.options == {"seed": 3, "text_encoder": encoder, "verbose": True} and c.find("painter") is e
    assert e.load_on_startup and c.argv(e) == ["-m", img, "-a", "org/img", "--seed", "3", "--text-encoder", encoder,
                                               "--verbose"]
    assert entries["mine"].image and entries["mine"].source == "preset"
    loras = f"{models_dir}/org/a-GGUF/a-Q4_0.gguf:0.5,{encoder}"
    assert entries["mine"].options == {"seed": 3, "text_encoder": None, "verbose": True, "lora": loras}
    argv = c.argv(entries["mine"])
    assert "--text-encoder" not in argv and argv[argv.index("--lora-scaled") + 1] == loras
    assert a.options == {"ctx_size": 8192, "seed": 3, "temp": 0.5, "verbose": True}


def test_catalog(models_dir: str, tmp_path: object, monkeypatch: pytest.MonkeyPatch,
                 caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    c = catalog_of(models_dir, tmp_path)
    entries = c.scan()
    assert sorted(entries) == ["org/a-GGUF:Q4_0", "org/a-GGUF:Q8_0", "org/vl-GGUF:Q4_K_M", "top"]
    a = entries["org/a-GGUF:Q4_0"]
    assert a.names == ["org/a-GGUF/a-Q4_0.gguf", "a-Q4_0.gguf"] and a.aliases == [] and a.mmproj is None
    assert a.header["n_embd"] == 64
    assert c.find("org/a-GGUF/a-Q4_0.gguf") is a and c.find("a-Q4_0.gguf") is a and c.find(a.path) is a
    assert c.find("org/a-GGUF:Q2_K") is None
    vl = entries["org/vl-GGUF:Q4_K_M"]
    assert os.path.basename(vl.mmproj) == "mmproj-model-f16.gguf"  # (the shortest name)
    skipped = caplog.text
    assert "bad-TQ1_0.gguf (TQ1_0 tensors: no tile format)" in skipped and "architecture 'phi3'" in skipped
    assert "yarn-Q4_0.gguf (yarn RoPE scaling (rope.scaling.*) is not supported)" in skipped
    assert "lora-Q4_0.gguf (a LoRA adapter, not a model)" in skipped and "mtp-" not in skipped
    assert c.argv(vl)[:6] == ["-m", vl.path, "-a", vl.id, "--mmproj", vl.mmproj]
    # the header cache: a second catalog reads no header, a changed file again
    read: list[str] = []
    real = catalog_module.header
    monkeypatch.setattr(catalog_module, "header", lambda p: read.append(p) or real(p))
    assert sorted(catalog_of(models_dir, tmp_path).scan()) == sorted(entries) and read == []
    write_gguf(a.path, n_embd=128)
    assert catalog_of(models_dir, tmp_path).scan()["org/a-GGUF:Q4_0"].header["n_embd"] == 128 and read == [a.path]
    # two files of one quantization in a directory: ids by file name
    write_gguf(f"{models_dir}/org/a-GGUF/b-Q4_0.gguf")
    assert {"org/a-GGUF:a-Q4_0", "org/a-GGUF:b-Q4_0"} <= set(catalog_of(models_dir, tmp_path).scan())
    # a file name without a quantization: the file's type
    write_gguf(f"{models_dir}/org/c-GGUF/c-1.0.Tuned-Abliterated.gguf")
    assert "org/c-GGUF:Q4_0" in catalog_of(models_dir, tmp_path).scan()


def test_preset(models_dir: str, tmp_path: object) -> None:
    preset = tmp_path / "models.ini"
    extra = write_gguf(str(tmp_path / "elsewhere" / "extra-Q4_0.gguf"))
    preset.write_text(f"""version = 1
; every model
[*]
c = 8192
no-warmup = true
ARTLITE_ARG_TEMP = 0.5

[org/a-GGUF:Q4_0]
ctx-size = 4096
alias = small, tiny
load-on-startup = true
kv-k = hilo
spec-type = none
spec-draft-n-max = 2

[org/vl-GGUF/vl-1B-Q4_K_M.gguf]
mmproj =
md = org/vl-GGUF/mtp-vl-Q4_0.gguf
reasoning = on
chat-template-kwargs = {{"enable_thinking": false}}
chat-template-file = templates/vl.jinja
reasoning-effort = low

[extra]
model = {extra}
cache-prompt = false
""")
    c = catalog_of(models_dir, tmp_path, preset=str(preset), options={"temp": 0.25})
    entries = c.scan()
    a = entries["org/a-GGUF:Q4_0"]
    assert a.options == {"ctx_size": 4096, "warmup": False, "temp": 0.25, "kv_k": "hilo", "spec_type": "none",
                         "spec_draft_n_max": 2}  # (the command line's temp)
    assert a.load_on_startup and c.find("tiny") is a and c.find("small") is a
    assert c.argv(a)[4:] == ["--ctx-size", "4096", "--no-warmup", "--temp", "0.25", "--kv-k", "hilo", "--spec-type",
                             "none", "--spec-draft-n-max", "2"]
    vl = entries["org/vl-GGUF:Q4_K_M"]
    assert vl.mmproj is None and vl.options["reasoning"] == "on"
    assert vl.options["spec_draft_model"] == os.path.join(models_dir, "org/vl-GGUF/mtp-vl-Q4_0.gguf")  # (as a model's path)
    assert c.argv(vl)[c.argv(vl).index("--spec-draft-model") + 1] == vl.options["spec_draft_model"]
    assert "--chat-template-kwargs" in c.argv(vl) and '{"enable_thinking": false}' in c.argv(vl)
    assert c.argv(vl)[-4:] == ["--chat-template-file", "templates/vl.jinja", "--reasoning-effort", "low"]
    e = entries["extra"]
    assert e.source == "preset" and e.path == extra and e.options["cache_prompt"] is False
    assert entries["org/a-GGUF:Q8_0"].options == {"ctx_size": 8192, "warmup": False, "temp": 0.25}
    p = arg_parser(env=False)
    for text, error in [("[*]\nport = 9000\n", "the router's option"), ("[*]\nctx = 1\n", "no such option"),
                        ("[*]\nkv-k = big\n", "one of single, hilo"), ("[*]\nc = many\n", "invalid literal"),
                        ("[*]\nspec-type = mtp\n", "one of auto, none"), ("[*]\nspec-draft-n-max = -1\n", "0 or more"),
                        ("x = 1\n[*]\n", "keys before the first section"), ("[*]\nwarmup = maybe\n", "true or false"),
                        ('[*]\nchat-template-kwargs = {"enable_thinking": "no"}\n', "enable_thinking takes true or false"),
                        ("[a]\nlora = x.safetensors:nan\n", r"\[a\] lora: LoRA 'x.safetensors:nan'")]:
        preset.write_text(text)
        with pytest.raises(ValueError, match=error):
            read_preset(str(preset), p)
    assert render({"slots": False, "no_prefill": True, "verbose": False, "seed": 7}, p) == \
        ["--no-slots", "--no-prefill", "--seed", "7"]


# ----------------------------------------------------------------------
# The router
# ----------------------------------------------------------------------


@contextlib.contextmanager
def live_router(models_dir: str, tmp_path: object, *, api_keys: frozenset[str] = frozenset(), ui: bool = False,
                preset: str | None = None, **kw: object) -> Iterator[tuple[str, Router]]:
    """The router of ``models_dir`` under uvicorn on a free port (fake model servers; ``ui``: a web UI without files;
    ``preset``: a preset file): its URL and the router; at the end every model server has ended."""
    router = router_of(catalog_of(models_dir, tmp_path, preset=preset), command=CHILD, **kw)
    cors = parse_cors(router.defaults.cors_origins)
    app = create_router_app(router, RouterOptions(api_keys=api_keys, cors_origins=cors,
                                                  ui=(lambda app: None) if ui else None))
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    sock = listen(config)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    try:
        while not server.started:
            time.sleep(0.01)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", router
    finally:
        router.close()
        server.should_exit = True
        thread.join(30)
        router.wait()
        assert all(not c.alive for c in router.children)


class Feed:
    """The events of GET /models/sse, collected by a thread."""

    def __init__(self, url: str, headers: dict[str, str] | None = None):
        self.events: list[dict] = []
        self._client = httpx.Client(timeout=None)
        self._thread = threading.Thread(target=self._read, args=(url, headers or {}), daemon=True)
        self._thread.start()
        while not self.connected:
            time.sleep(0.01)

    connected = False

    def _read(self, url: str, headers: dict[str, str]) -> None:
        with contextlib.suppress(httpx.HTTPError), \
                self._client.stream("GET", f"{url}/models/sse", headers=headers) as r:
            self.connected = True
            for line in r.iter_lines():
                if line.startswith("data: "):
                    self.events.append(json.loads(line[6:]))

    def statuses(self, model: str) -> list[str]:
        return [e["data"]["status"] for e in self.events if e["model"] == model and "progress" not in e["data"]]

    def wait(self, model: str, status: str, timeout: float = 30) -> None:
        t0 = time.monotonic()
        while status not in self.statuses(model):
            assert time.monotonic() - t0 < timeout, (model, status, self.events)
            time.sleep(0.02)


def ask(url: str, model: str | None, text: str = "hi", **body: object) -> httpx.Response:
    req = {"messages": [{"role": "user", "content": text}], **body} | ({"model": model} if model else {})
    return httpx.post(f"{url}/v1/chat/completions", json=req, timeout=60)


def reply(r: httpx.Response) -> str:
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["message"]["content"]


def status(url: str, model: str) -> dict:
    return next(m["status"] for m in httpx.get(f"{url}/v1/models").json()["data"] if m["id"] == model)


def test_router(models_dir: str, tmp_path: object) -> None:
    """Listing, autoload, switching models (the idle one stops), the feed, explicit load and unload, the model's own
    routes, a vision encoder's model."""
    A, B, VL = "org/a-GGUF:Q4_0", "org/a-GGUF:Q8_0", "org/vl-GGUF:Q4_K_M"
    with live_router(models_dir, tmp_path, ui=True) as (url, router):
        props = httpx.get(f"{url}/props", params={"autoload": "false"}).json()
        assert props["role"] == "router" and props["max_instances"] == 1 and props["models_autoload"] is True
        listing = httpx.get(f"{url}/v1/models").json()
        assert [m["id"] for m in listing["data"]] == [A, B, VL, "top"] == [m["model"] for m in listing["models"]]
        vl = next(m for m in listing["data"] if m["id"] == VL)
        assert vl["architecture"]["input_modalities"] == ["text", "image"] and vl["status"]["value"] == "unloaded"
        assert "--mmproj" in vl["status"]["args"] and vl["meta"]["n_ctx"] == 8192 and vl["context_length"] == 8192
        feed = Feed(url)
        assert reply(ask(url, A)) == "a-Q4_0"  # (autoload)
        assert feed.statuses(A) == ["loading", "loaded"] and status(url, A)["value"] == "loaded"
        r = httpx.get(f"{url}/props", params={"model": A, "autoload": "false"}).json()
        assert r["model_alias"] == A and r["default_generation_settings"]["n_ctx"] == 8192
        assert r["ui"] is True  # (the router's web UI: a model's server has none, and the UI hides "ui": false)
        assert httpx.get(f"{url}/props", params={"model": B, "autoload": "false"}).status_code == 400
        assert httpx.post(f"{url}/tokenize", json={"model": A, "content": "a b"}).json()["tokens"]
        r = httpx.post(f"{url}/v1/messages", json={"model": A, "max_tokens": 9, "messages": [
            {"role": "user", "content": "hi"}]}, timeout=60).json()  # (the agents' APIs)
        assert r["content"] == [{"type": "text", "text": "a-Q4_0"}]
        r = httpx.post(f"{url}/v1/responses", json={"model": A, "input": "hi"}, timeout=60).json()
        assert r["output"][0]["content"][0]["text"] == "a-Q4_0"
        assert httpx.get(f"{url}/v1/responses/{r['id']}").json()["id"] == r["id"]
        r = httpx.post(f"{url}/v1/messages", json={"model": "nope", "messages": []}, timeout=60)
        assert r.status_code == 400 and r.json()["type"] == "error" and "not found" in r.json()["error"]["message"]
        assert reply(ask(url, None)) == "a-Q4_0"  # (no model: the one running)
        # requests on a kept-alive connection, the router's and a model's (no wait for delayed ACKs: TCP_NODELAY)
        with httpx.Client() as client:
            for path, body in [("/v1/models", None), ("/tokenize", {"model": A, "content": "a"})]:
                times = []
                for _ in range(8):
                    t0 = time.perf_counter()
                    r = client.request("POST" if body else "GET", url + path, json=body)
                    assert r.status_code == 200
                    times.append(time.perf_counter() - t0)
                assert sorted(times)[4] < 0.02, (path, times)
        # another model: the idle one stops first (one at a time), through the spare process
        spare = router.spare
        assert spare is not None and spare.alive
        assert reply(ask(url, "org/a-GGUF/a-Q8_0.gguf")) == "a-Q8_0"  # (by its path)
        assert router.instances[B].child is spare
        feed.wait(A, "unloaded")
        assert feed.statuses(A) == ["loading", "loaded", "unloaded"] and list(router.instances) == [B]
        assert "exit_code" not in next(e for e in feed.events if e["model"] == A and e["data"]["status"] == "unloaded"
                                       )["data"]
        assert ask(url, None).status_code == 200  # (the one running: B)
        # explicit unload and load
        assert httpx.post(f"{url}/models/unload", json={"model": A}).status_code == 400  # (not running)
        assert httpx.post(f"{url}/models/unload", json={"model": B}).json() == {"success": True}
        feed.wait(B, "unloaded")
        assert ask(url, None).status_code == 400  # (several models, none running: name one)
        assert httpx.post(f"{url}/models/load", json={"model": "nope"}).status_code == 404
        assert httpx.post(f"{url}/models/load", json={"model": VL}).json() == {"success": True}
        assert httpx.post(f"{url}/models/load", json={"model": VL}).status_code == 400  # (already running)
        feed.wait(VL, "loaded")
        assert reply(ask(url, VL)) == "vl-1B-Q4_K_M mmproj"  # (its vision encoder: the server's --mmproj)
        r = ask(url, "org/a-GGUF:Q2_K")
        assert r.status_code == 400 and "not found" in r.json()["error"]["message"]
        # without autoload
        router.autoload = False
        assert ask(url, A).json()["error"]["message"] == "model is not loaded"
        r = httpx.post(f"{url}/v1/chat/completions?autoload=true", json={"model": A, "messages": [
            {"role": "user", "content": "x"}]}, timeout=60)
        assert reply(r) == "a-Q4_0"


def test_router_failure(models_dir: str, tmp_path: object) -> None:
    """A model that fails to load: the request's error, its status, its feed event; the next model loads. An unload
    during a load (the UI's cancel): the request waiting for it fails, the model is unloaded (not failed)."""
    write_gguf(f"{models_dir}/org/f-GGUF/fail-Q4_0.gguf")
    write_gguf(f"{models_dir}/org/w-GGUF/waitload-Q4_0.gguf")
    F, W = "org/f-GGUF:Q4_0", "org/w-GGUF:Q4_0"
    with live_router(models_dir, tmp_path, spare=False) as (url, router):
        out: dict[str, httpx.Response] = {}
        t = threading.Thread(target=lambda: out.setdefault("r", ask(url, W)))
        t.start()
        while W not in router.instances:
            time.sleep(0.01)
        assert httpx.post(f"{url}/models/unload", json={"model": W}).json() == {"success": True}
        t.join(30)
        r = out["r"]
        assert r.status_code == 500 and "its load was cancelled (unload)" in r.json()["error"]["message"], r.text
        while W in router.instances:
            time.sleep(0.05)
        assert status(url, W) == {"value": "unloaded", "args": status(url, W)["args"]}
        feed = Feed(url)
        r = ask(url, F)
        assert r.status_code == 500 and "no kernels for it" in r.json()["error"]["message"], r.text
        st = status(url, F)
        assert st["value"] == "unloaded" and st["failed"] is True and st["exit_code"] == 1
        assert "no kernels for it" in st["error"]
        feed.wait(F, "unloaded")
        assert next(e for e in feed.events if e["model"] == F and e["data"]["status"] == "unloaded")["data"][
            "exit_code"] == 1
        assert reply(ask(url, "org/a-GGUF:Q4_0")) == "a-Q4_0" and router.spare is None


def test_router_stuck(models_dir: str, tmp_path: object) -> None:
    """A model's server that does not stop (its load never ends) is killed ``stop_grace`` seconds after it was asked
    to, and reported unloaded, not failed: at an unload, and at the router's end."""
    write_gguf(f"{models_dir}/org/k-GGUF/stuckload-Q4_0.gguf")
    K = "org/k-GGUF:Q4_0"
    with live_router(models_dir, tmp_path, spare=False, stop_grace=1.0) as (url, router):
        out: dict[str, httpx.Response] = {}
        t = threading.Thread(target=lambda: out.setdefault("r", ask(url, K)))
        t.start()
        while K not in router.instances:
            time.sleep(0.01)
        t0 = time.monotonic()
        assert httpx.post(f"{url}/models/unload", json={"model": K}).json() == {"success": True}
        t.join(30)
        assert "its load was cancelled (unload)" in out["r"].json()["error"]["message"], out["r"].text
        while K in router.instances:
            assert time.monotonic() - t0 < 15
            time.sleep(0.05)
        assert status(url, K) == {"value": "unloaded", "args": status(url, K)["args"]}
        assert reply(ask(url, "org/a-GGUF:Q4_0")) == "a-Q4_0"
        t = threading.Thread(target=lambda: ask(url, K), daemon=True)  # (the router's end kills it)
        t.start()
        while K not in router.instances:
            time.sleep(0.01)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_server_second_signal(models_dir: str) -> None:
    """A model's server stops at a first Ctrl+C once its running work ends (here never: its load does not end) and at
    once at a second (exit code 130)."""
    write_gguf(f"{models_dir}/org/k-GGUF/stuckload-Q4_0.gguf")
    proc = subprocess.Popen(CHILD, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True)
    try:
        proc.stdin.write(json.dumps(["-m", f"{models_dir}/org/k-GGUF/stuckload-Q4_0.gguf", "--host", "127.0.0.1",
                                     "--port", "0", "--no-ui"]) + "\n")
        proc.stdin.flush()
        port = json.loads(proc.stdout.readline())["port"]
        while True:  # (uvicorn listens: its signal handlers are in place)
            with contextlib.suppress(httpx.HTTPError):
                httpx.get(f"http://127.0.0.1:{port}/health", timeout=5)
                break
            time.sleep(0.05)
        proc.send_signal(signal.SIGINT)
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(1.5)
        proc.send_signal(signal.SIGINT)
        assert proc.wait(10) == 130
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_router_busy(models_dir: str, tmp_path: object) -> None:
    """A model is not stopped under a request: the next model's load waits for it; the UI's Stop and a client that
    goes away reach the model's server."""
    write_gguf(f"{models_dir}/org/s-GGUF/slow-Q4_0.gguf")
    S, A = "org/s-GGUF:Q4_0", "org/a-GGUF:Q4_0"
    with live_router(models_dir, tmp_path) as (url, router):
        assert reply(ask(url, S, max_tokens=2)).startswith("slow-Q4_0")
        out: dict[str, object] = {}
        long = threading.Thread(target=lambda: out.setdefault("slow", reply(ask(url, S, max_tokens=200))))
        long.start()
        while router.instances[S].requests == 0:
            time.sleep(0.01)
        t = threading.Thread(target=lambda: out.setdefault("a", (reply(ask(url, A)), time.monotonic())))
        t.start()
        long.join(60)
        done = time.monotonic()
        t.join(60)
        assert str(out["slow"]).startswith("slow-Q4_0 w0 w1") and out["a"][0] == "a-Q4_0" and out["a"][1] > done
        # the UI's Stop of a streamed request (its X-Conversation-Id), at the model's server
        assert reply(ask(url, S, max_tokens=1))
        headers = {"X-Conversation-Id": "conv-1::" + S}
        body = {"model": S, "messages": [{"role": "user", "content": "go"}], "stream": True}
        with httpx.Client(timeout=30) as client, client.stream("POST", f"{url}/v1/chat/completions", json=body,
                                                               headers=headers) as r:
            lines = r.iter_lines()
            next(line for line in lines if '" w' in line)
            stop = httpx.delete(f"{url}/v1/stream", params={"conv_id": headers["X-Conversation-Id"]}).json()
            assert stop["cancelled"] == 1
            rest = list(lines)
        assert any("the request was cancelled" in line for line in rest) and "data: [DONE]" not in rest
        # a client that goes away cancels its generation at the model's server
        with httpx.Client(timeout=30) as client, client.stream("POST", f"{url}/v1/chat/completions",
                                                               json=body) as r:
            next(line for line in r.iter_lines() if '" w' in line)
        port = router.instances[S].port
        key = {"Authorization": f"Bearer {router.instances[S].child.key}"}
        t0 = time.monotonic()
        while httpx.get(f"http://127.0.0.1:{port}/slots", headers=key).json()[0]["is_processing"]:
            assert time.monotonic() - t0 < 2  # (the reply: 10 s)
            time.sleep(0.02)
        assert router.instances[S].requests == 0


def test_router_several(models_dir: str, tmp_path: object) -> None:
    """--models-max 2: two models loaded; a third stops the least recently used; the router's API key, the model
    servers' own."""
    A, B, VL = "org/a-GGUF:Q4_0", "org/a-GGUF:Q8_0", "org/vl-GGUF:Q4_K_M"
    keys = frozenset({"secret"})
    with live_router(models_dir, tmp_path, models_max=2, api_keys=keys) as (url, router):
        auth = {"Authorization": "Bearer secret"}
        assert httpx.get(f"{url}/v1/models").status_code == 401 and httpx.get(f"{url}/health").status_code == 200

        def ask_(model: str) -> str:
            r = httpx.post(f"{url}/v1/chat/completions", json={"model": model, "messages": [
                {"role": "user", "content": "hi"}]}, headers=auth, timeout=60)
            return reply(r)

        assert ask_(A) == "a-Q4_0" and ask_(B) == "a-Q8_0" and sorted(router.instances) == [A, B]
        # (each model server's default prompt cache is half of what it would have alone)
        assert router.env[settings.ROUTER_MODELS.name] == "2"
        port = router.instances[A].port
        assert httpx.get(f"http://127.0.0.1:{port}/props", headers=auth).status_code == 401  # (its own key)
        assert ask_(A) == "a-Q4_0"  # (B is now the least recently used)
        assert ask_(VL).startswith("vl-1B") and sorted(router.instances) == [A, VL]


def test_router_cors(models_dir: str, tmp_path: object) -> None:
    """The model servers have the router's ``--cors-origins``: they refuse what it refuses."""
    args = arg_parser(env=False).parse_args(["--cors-origins", "http://localhost"])
    router = router_of(catalog_of(models_dir, tmp_path), defaults=args)
    assert router.env[settings.arg_name("CORS_ORIGINS")] == "http://localhost"
    with live_router(models_dir, tmp_path, defaults=args) as (url, _router):
        body = json.dumps({"model": "org/a-GGUF:Q4_0", "messages": [{"role": "user", "content": "hi"}]})
        for kind, status in (("application/json", 200), ("text/plain", 400)):
            r = httpx.post(f"{url}/v1/chat/completions", content=body, headers={"Content-Type": kind}, timeout=60)
            assert r.status_code == status, (kind, r.text)


def test_router_readouts(models_dir: str, tmp_path: object) -> None:
    """A side model beside a chat model: the readout routes go to the model they name (a preset's --embedding), and
    another model's server answers them as it would alone (501)."""
    A, B = "org/a-GGUF:Q4_0", "org/a-GGUF:Q8_0"
    preset = tmp_path / "models.ini"
    preset.write_text(f"[{B}]\nembedding = true\npooling = mean\n")
    with live_router(models_dir, tmp_path, models_max=2, preset=str(preset)) as (url, router):
        assert reply(ask(url, A)) == "a-Q4_0"
        r = httpx.post(f"{url}/v1/embeddings", json={"model": B, "input": ["a b", "c"]}, timeout=60)
        assert r.status_code == 200, r.text
        data = r.json()["data"]
        assert [d["index"] for d in data] == [0, 1] and np.isclose(np.linalg.norm(data[0]["embedding"]), 1)
        assert httpx.post(f"{url}/embeddings", json={"model": B, "content": "a b"}, timeout=60).json()[0]["embedding"]
        assert sorted(router.instances) == [A, B]
        for path, body in [("/v1/embeddings", {"input": "a"}), ("/v1/rerank", {"query": "q", "documents": ["d"]}),
                           ("/classify", {"input": "a"}), ("/v1/systemone", {"state": "s", "questions": {}})]:
            r = httpx.post(url + path, json={"model": A, **body}, timeout=60)
            assert r.status_code == 501, (path, r.status_code, r.text)  # (A's server's, not the router's 404)


def test_router_audio(models_dir: str, tmp_path: object) -> None:
    """The audio routes go to the model they name: a transcription by its form's model, speech by its body's, the
    realtime websocket by its ?model= (the web UI's voice input), relayed both ways; a model that cannot be had is an
    error event; the router's API key."""
    write_gguf(f"{models_dir}/org/au-GGUF/audio-Q4_0.gguf")
    A, AU = "org/a-GGUF:Q4_0", "org/au-GGUF:Q4_0"
    wav = wav_bytes(np.full(1600, 0.25, np.float32))
    pcm = base64.b64encode((np.full(1600, 0.25) * 32768).astype("<i2").tobytes()).decode()
    with live_router(models_dir, tmp_path, spare=False) as (url, router):
        ws_url = "ws" + url.removeprefix("http") + "/v1/realtime?intent=transcription"
        r = httpx.post(f"{url}/v1/audio/transcriptions", files={"file": ("a.wav", wav, "audio/wav")},
                       data={"model": AU}, timeout=60)  # (autoload by the form's model)
        assert r.status_code == 200 and r.json()["text"] == "audio-Q4_0", r.text
        r = httpx.post(f"{url}/audio/transcriptions", files={"file": ("a.wav", wav, "audio/wav")}, timeout=60)
        assert r.status_code == 200 and r.json()["text"] == "audio-Q4_0", r.text  # (no model: the one running)
        r = httpx.post(f"{url}/v1/audio/transcriptions", files={"file": ("a.wav", wav)}, data={"model": "nope"})
        assert r.status_code == 400 and "not found" in r.json()["error"]["message"]
        r = httpx.post(f"{url}/v1/audio/speech", json={"model": AU, "input": "hi"}, timeout=60)
        assert r.status_code == 501 and "speech output" in r.json()["error"]["message"]  # (the model server's)
        with ws_connect(f"{ws_url}&model={AU}") as ws:
            assert json.loads(ws.recv())["session"]["type"] == "transcription"
            assert router.instances[AU].requests == 1  # (a model is not stopped under its session)
            ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": pcm}))
            ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            evs = [json.loads(ws.recv()) for _ in range(3)]
            assert [e["type"] for e in evs] == ["input_audio_buffer.committed", TRANSCRIPTION + ".delta",
                                                TRANSCRIPTION + ".completed"]
            assert evs[-1]["transcript"] == "audio-Q4_0"
        t0 = time.monotonic()
        while router.instances[AU].requests:
            assert time.monotonic() - t0 < 5
            time.sleep(0.02)
        with ws_connect(f"{ws_url}&model=nope") as ws:
            ev = json.loads(ws.recv())
            assert ev["type"] == "error" and "not found" in ev["error"]["message"]
            with pytest.raises(ConnectionClosed):
                ws.recv()
        with ws_connect(f"{ws_url}&model={A}") as ws:  # (A's server: no speech encoder, an error, then its close)
            ev = json.loads(ws.recv())
            assert ev["type"] == "error" and "does not support realtime transcription" in ev["error"]["message"]
            with pytest.raises(ConnectionClosedOK):
                ws.recv()
        assert list(router.instances) == [A]
    with live_router(models_dir, tmp_path, spare=False, api_keys=frozenset({"secret"})) as (url, router):
        ws_url = "ws" + url.removeprefix("http") + "/v1/realtime?intent=transcription"
        with pytest.raises(InvalidStatus) as e:  # (refused before the handshake, as a model's server refuses it)
            ws_connect(f"{ws_url}&model={AU}")
        assert e.value.response.status_code == 403
        r = httpx.post(f"{url}/v1/audio/transcriptions", files={"file": ("a.wav", wav)}, data={"model": AU})
        assert r.status_code == 401
        with ws_connect(f"{ws_url}&model={AU}", additional_headers={"Authorization": "Bearer secret"}) as ws:
            assert json.loads(ws.recv())["session"]["type"] == "transcription"


def test_router_reload(models_dir: str, tmp_path: object) -> None:
    """GET /v1/models?reload=1: a new file is listed; a running model whose file changed stops; the feed says so."""
    A = "org/a-GGUF:Q4_0"
    with live_router(models_dir, tmp_path, spare=False) as (url, router):
        feed = Feed(url)
        assert reply(ask(url, A)) == "a-Q4_0"
        write_gguf(f"{models_dir}/org/n-GGUF/new-Q4_0.gguf")
        write_gguf(router.catalog.entries[A].path, n_embd=128)
        ids = [m["id"] for m in httpx.get(f"{url}/v1/models", params={"reload": "1"}).json()["data"]]
        assert "org/n-GGUF:Q4_0" in ids
        feed.wait(A, "unloaded")
        assert any(e["event"] == "models_reload" for e in feed.events)


# ----------------------------------------------------------------------
# Image models
# ----------------------------------------------------------------------


def txt2img(url: str, **body: object) -> httpx.Response:
    return httpx.post(f"{url}/sdapi/v1/txt2img", json={"prompt": "a", **body}, timeout=60)


def painted(r: httpx.Response) -> str:
    """The model that made a txt2img response's image."""
    assert r.status_code == 200, r.text
    return json.loads(r.json()["info"])["sd_model_name"]


def test_router_images(models_dir: str, tmp_path: object) -> None:
    """Two image models beside the chat models: what a front end asks without loading anything, the checkpoint that
    selects a txt2img's model, OpenAI's by ``model``, the refusals of one kind's routes for the other, and one model at
    a time over both kinds."""
    for name in ("org/sft", "org/base"):
        write_pipeline(f"{models_dir}/{name}")
    A = "org/a-GGUF:Q4_0"
    with live_router(models_dir, tmp_path, ui=True) as (url, router):

        def get(path: str) -> object:
            return httpx.get(f"{url}{path}", timeout=30).json()

        assert [m["title"] for m in get("/sdapi/v1/sd-models")] == ["org/base", "org/sft"]
        assert get("/sdapi/v1/sd-models")[0]["filename"] == f"{models_dir}/org/base"
        assert get("/sdapi/v1/options") == {"sd_model_checkpoint": "", "samples_format": "png"}
        assert get("/sdapi/v1/samplers") == [{"name": "Euler", "aliases": ["euler"], "options": {}}]
        assert get("/sdapi/v1/schedulers") == [{"name": "automatic", "label": "Automatic"}]
        idle = get("/sdapi/v1/progress")
        assert idle["progress"] == 0 and idle["state"]["job_count"] == 0
        r = txt2img(url)
        assert r.status_code == 400 and "several image models" in r.json()["detail"] and set(r.json()) == \
            {"error", "detail", "body", "errors"}
        for name in ("nope", A, 3):
            r = httpx.post(f"{url}/sdapi/v1/options", json={"sd_model_checkpoint": name})
            assert r.status_code == 400 and "no such image model" in r.json()["detail"], r.text
            assert txt2img(url, override_settings={"sd_model_checkpoint": name}).status_code == 400
        # one kind's routes for the other: refused, nothing loaded
        r = ask(url, "org/sft")
        assert r.status_code == 501 and "generates images (MOSS-Image)" in r.json()["error"]["message"], r.text
        r = httpx.post(f"{url}/v1/images/generations", json={"model": A, "prompt": "a"})
        assert r.status_code == 501 and "does not generate images" in r.json()["error"]["message"], r.text
        assert not router.instances
        # the last POSTed checkpoint (by the directory's own name), then a request's own
        assert httpx.post(f"{url}/sdapi/v1/options", json={"sd_model_checkpoint": "sft", "x": 1}).json() is None
        assert get("/sdapi/v1/options")["sd_model_checkpoint"] == "org/sft" and not router.instances
        r = txt2img(url)
        assert painted(r) == "org/sft" and list(router.instances) == ["org/sft"]
        assert get("/props?model=org/sft")["ui"] is False  # (the web UI leaves a loaded image model out)
        r = txt2img(url, override_settings={"sd_model_checkpoint": "base"})
        assert painted(r) == "org/base" and r.json()["parameters"]["override_settings"] == \
            {"sd_model_checkpoint": "org/base"}
        assert list(router.instances) == ["org/base"]  # (one at a time)
        assert painted(txt2img(url)) == "org/sft"  # (the override did not select)
        # OpenAI's: by model, else the one image model running; a chat model in between
        r = httpx.post(f"{url}/v1/images/generations", json={"model": "org/base", "prompt": "a"}, timeout=60)
        assert r.status_code == 200 and "Model: org/base" in png_text(r.json()["data"][0]["b64_json"]), r.text
        r = httpx.post(f"{url}/images/generations", json={"prompt": "a"}, timeout=60)
        assert r.status_code == 200 and "Model: org/base" in png_text(r.json()["data"][0]["b64_json"]), r.text
        assert reply(ask(url, A)) == "a-Q4_0" and list(router.instances) == [A]
        r = httpx.post(f"{url}/v1/images/generations", json={"prompt": "a"}, timeout=60)
        assert r.status_code == 400 and "model name is missing" in r.json()["error"]["message"]
        assert painted(txt2img(url)) == "org/sft"


def test_router_image_progress(models_dir: str, tmp_path: object) -> None:
    """The only image model needs no checkpoint; progress is its server's while a request runs, and a client that goes
    away before the response (none is streamed) cancels the request there."""
    write_pipeline(f"{models_dir}/org/img")
    with live_router(models_dir, tmp_path, spare=False) as (url, router):
        assert painted(txt2img(url)) == "org/img"

        def progress() -> dict:
            return httpx.get(f"{url}/sdapi/v1/progress", timeout=30).json()

        out: list[httpx.Response] = []
        t = threading.Thread(target=lambda: out.append(txt2img(url, prompt="slow", steps=40)))
        t.start()
        t0 = time.monotonic()
        while progress()["state"]["sampling_step"] < 2:
            assert time.monotonic() - t0 < 30
            time.sleep(0.02)
        at = progress()
        assert at["state"]["sampling_steps"] == 40 and 0 < at["progress"] < 1 and router.instances["org/img"].requests
        t.join(60)
        assert out[0].status_code == 200 and progress()["state"]["job_count"] == 0
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(f"{url}/sdapi/v1/txt2img", json={"prompt": "slow", "steps": 1000}, timeout=1.0)
        inst = router.instances["org/img"]
        key = {"Authorization": f"Bearer {inst.child.key}"}
        t0 = time.monotonic()
        while inst.requests or httpx.get(f"{inst.url}/sdapi/v1/progress", headers=key).json()["state"]["job_count"]:
            assert time.monotonic() - t0 < 5  # (the request: 50 s)
            time.sleep(0.05)
        assert painted(txt2img(url)) == "org/img"


def test_router_client_gone(models_dir: str, tmp_path: object) -> None:
    """A client that goes away before a response that is not streamed cancels the generation at the model's server."""
    write_gguf(f"{models_dir}/org/s-GGUF/slow-Q4_0.gguf")
    S = "org/s-GGUF:Q4_0"
    with live_router(models_dir, tmp_path, spare=False) as (url, router):
        assert reply(ask(url, S, max_tokens=1))
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(f"{url}/v1/chat/completions", json={"model": S, "messages": [{"role": "user", "content": "go"}]},
                       timeout=1.0)
        inst = router.instances[S]
        key = {"Authorization": f"Bearer {inst.child.key}"}
        t0 = time.monotonic()
        while inst.requests or httpx.get(f"{inst.url}/slots", headers=key).json()[0]["is_processing"]:
            assert time.monotonic() - t0 < 4  # (the reply: 10 s)
            time.sleep(0.05)


# ----------------------------------------------------------------------
# The fake model servers (this file run with --child)
# ----------------------------------------------------------------------


class FakePipe:
    """An image pipeline in the fake child: an 8 x 8 image per run; the prompt ``slow``'s steps take 50 ms each."""

    name = "Fake"
    samplers = ("euler",)

    def __init__(self, path: str):
        self.path = path

    def load(self) -> object:
        return types.SimpleNamespace(load_times={})

    def check_request(self, *, steps: int = 2, seed: int = 0) -> None:
        pass

    def txt2img(self, prompt: str, *, negative_prompt: str = "", steps: int = 2, cfg_scale: float = 1.0,
                sampler: str = "euler", seed: int = 0, progress: Callable[[int, int], None] | None = None) -> Txt2Img:
        for i in range(steps):
            time.sleep(0.05 if prompt == "slow" else 0.0)
            if progress is not None:
                progress(i + 1, steps)
        params = {"width": 8, "height": 8, "steps": steps, "sampler": sampler, "cfg_scale": cfg_scale, "seed": seed,
                  "negative_prompt": negative_prompt}
        return Txt2Img(images=[np.zeros((8, 8, 3), np.uint8)], latents=np.zeros(1), seed=seed, steps=steps,
                       tokens=[(1, 1)], params=params, t_text=0.0, t_first=0.0, t_steps=0.0, t_vae=0.0)


def png_text(data: str) -> str:
    """A base64 PNG's ``parameters`` text."""
    with Image.open(io.BytesIO(base64.b64decode(data))) as im:
        return im.text["parameters"]


def fake_child() -> None:
    """``models.server.child`` with the fake model of ``fakes``: it replies with its file's name (and " mmproj" with a
    vision encoder); ``fail-*`` fails to load, ``waitload-*`` takes 3 s, ``stuckload-*`` never ends (its server stops
    only when killed), ``slow-*`` replies with 2000 more words, 5 ms each. An image pipeline is a ``FakePipe``."""
    from fakes import FakeAudio, FakeModel, FakeNpu

    import models
    from models.server import child, main

    class FileModel(FakeModel):
        def __init__(self, path: str, options: dict):
            super().__init__()
            self.file, self.options = os.path.basename(path).removesuffix(".gguf"), options

        def load(self, *, capacity: int, prefill: bool = True) -> FakeNpu:
            slow = self.file.startswith("slow")
            npu = FakeNpu(self, capacity=capacity, delay=0.005 if slow else 0.0)
            words = [self.file] + [" mmproj"] * ("mmproj" in self.options)
            words += [f" w{i % 100}" for i in range(2000 * slow)]
            npu.replies = [words] * 1000
            return npu

    class AudioModel(FileModel, FakeAudio):  # (a speech encoder without live ASR: commits transcribed alone)
        def __init__(self, path: str, options: dict):
            super().__init__(path, options)
            self.gguf = types.SimpleNamespace(meta={})

    def open_model(path: str, **options: object) -> FileModel:
        if os.path.basename(path).startswith("fail"):
            raise NotImplementedError(f"{os.path.basename(path)}: no kernels for it")
        if os.path.basename(path).startswith("waitload"):
            time.sleep(3)
        if os.path.basename(path).startswith("stuckload"):
            threading.Event().wait()
        return (AudioModel if os.path.basename(path).startswith("audio") else FileModel)(path, options)

    main.open_model = open_model
    models.pipeline_class = lambda path: FakePipe  # (what main's ``open_pipeline`` opens)
    child.main()


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        fake_child()
        sys.exit()
    a = argparse.ArgumentParser(description="Serve fake models with the web UI in router mode (a manual check)")
    a.add_argument("--port", type=int, default=8080)
    a.add_argument("--path", help="the UI's files (default: the pinned build)")
    args = a.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("org/a-GGUF/a-1B-Q4_0.gguf", "org/a-GGUF/a-1B-Q8_0.gguf", "org/s-GGUF/slow-3B-Q4_K_M.gguf",
                     "org/f-GGUF/fail-1B-Q4_0.gguf"):
            write_gguf(f"{tmp}/{name}")
        d = args.path or ui.fetch()
        r = router_of(Catalog(tmp, parser=arg_parser(env=False), cache=tmp), command=CHILD)
        uvicorn.run(create_router_app(r, RouterOptions(ui=lambda app: ui.mount(app, d))), port=args.port,
                    lifespan="on")
        r.close()
        r.wait()
