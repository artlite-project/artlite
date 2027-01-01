"""The apps' designs as the apps build them (no NPU): per app its model file and its builder, which compiles the app's
designs and returns what it built (``AppBuild``): the decode overlays and prefill libraries of the models present
(Qwen3 on Llama's path with its q / k norm weights, and Qwen3-0.6B-PARO's, Qwen3.5-0.8B-PARO's, Qwen3.6-35B-A3B-PARO's and
Qwen3.8-27B-PARO's (int4: gate and up as two GEMMs; int5) and Gemma 4 E4B PARO's checkpoint directories: their rotated
inputs, the 27B's also with its base model's DFlash2 drafter; Qwen3.6-35B-A3B (and its PARO checkpoint) also with its
MTP drafter file, the app's default: the design runs the drafter's formats too; Qwen3.8 27B on its design of 8 slots
with its MTP block and with its DFlash2 drafter (also unsloth's UD-IQ4_XS: gate and up in two formats); the dense
Qwen3.5 / 3.6 files' models of several sequences (-np8); Qwen4's decode overlay (hyper-connections, the Engram) with its
MTP block, without a drafter, and with its DFlash2 drafter (also UD-Q4_K_XL's: down tiles of fewer than 16 rows at 8
slots); Qwen3.5-4B's half regions in pairs; an IQ4_NL file; LFM3's QAD-Q4_0 and Q4_K_M images; the readout models' (no LM
head, the prefill's packed chunks): Qwen3-Embedding-4B and Qwen3-Reranker-0.6B, MOSS-Image's text encoder
(Qwen3.5-9B's checkpoint), the decision models d3-lite (non-causal), Kev-4B and d1-2B (LFM3, non-causal);
Spark-X2.6-4B with its DSpark drafter; Flint with its DFlash2 drafter; Inkling 2's whole step: UD-Q4_K_XL, UD-Q4_K_M,
and of 8 sequences without its drafter; MiniCPM5's; gpt-oss's), the vision overlay (the Stable Diffusion UNet's and
the media encoders' design), the DiT overlay (MOSS-Image's; these two read no model file: path "").
``test_app_designs.py`` builds them, ``schedule_ledger.py`` reads their builds: from the model files' skeletons
(``skeletons.path``), or from the files."""

import contextlib
import os
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
from unittest import mock

import pytest

from artlite import parallel_compile
from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights
from artlite.model_config import (
    InklingDSparkConfig,
    checkpoint,
    decision_gguf,
    flint_dflash_of,
    flint_gguf,
    gemma_gguf,
    gpt_oss_gguf,
    inkling_dspark_of,
    inkling_gguf,
    lfm3_gguf,
    llama_gguf,
    minicpm5_gguf,
    moss_image_dir,
    occamy_gguf,
    qwen3_gguf,
    qwen4_gguf,
    qwen4_gsq_gguf,
    qwen_dflash_of,
    qwen_dspine_of,
    qwen_gguf,
    qwen_mtp_of,
    spark_dspark_of,
    spark_gguf,
    swift_gguf,
    unsloth_qwen_gguf,
)
from artlite.operators import paging
from artlite.operators.base import ArtcOperator
from artlite.operators.fused.elf import FusedElf

from . import skeletons


class AppBuild(NamedTuple):
    """An app's compiled designs, its prefill (the chunks' runlists; None without one), its decode overlay (None: the
    vision overlay) and per design the pagers of its paged cores (none: an empty list)."""

    designs: list[ArtcOperator | FusedElf]
    prefill: Any
    overlay: Any
    pagers: list[list[paging.Pager]]


def _built(designs: list[ArtcOperator | FusedElf], prefill: Any, overlay: Any) -> AppBuild:
    """Compile ``designs`` and link their code pages (the overlay's, a drafter's)."""
    parallel_compile.compile_all(designs)
    stores = [getattr(d, "page_store", lambda: None)() or () for d in designs]
    return AppBuild(designs, prefill, overlay, [[pg for store in s for pg in store.pagers] for s in stores])


@contextlib.contextmanager
def unbuilt(app: str) -> Iterator[AppBuild]:
    """Within: what the app of ``APPS`` builds from its file's skeleton, no design compiled (for the fake device of
    ``txn_dump``); ``<app>-pool``: an MoE model on an expert pool of 128 slots a layer, whose steps run without the host's
    answers (``artlite.moe.mailbox``)."""
    path, build = APPS[app.removesuffix("-pool")]
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch(f"{__name__}._built", lambda ds, pf, ov: AppBuild(ds, pf, ov, [])))
        if app.endswith("-pool"):
            from artlite.moe.mailbox import Mailbox
            from models.qwen35.image import QwenImage

            init = QwenImage.__init__
            stack.enter_context(mock.patch.object(QwenImage, "__init__",
                                                  lambda self, *a, **kw: init(self, *a, **kw | {"pool": 128})))
            stack.enter_context(mock.patch.object(Mailbox, "_run", lambda self, tr, S: self.dev.submit(tr) or True))
        yield build(skeletons.path(path) if path else path)


def _llama(path: str, kv_k: str, *, readout: bool = False) -> tuple[str, Callable[[str], AppBuild]]:
    """readout: a readout model (Qwen3-Embedding, Qwen3-Reranker: ``models.readouts.readout_model``) as ``Qwen3`` loads
    it: no LM head on the NPU, its half regions unpaired, the prefill's precise variants and packed chunks."""
    def build(path: str) -> AppBuild:
        from models.llama.image import LlamaImage
        from models.llama.overlay import LlamaOverlay
        from models.llama.prefill import LlamaPrefill
        from models.readouts import READOUT_VOCAB

        g = open_weights(path)
        ov = LlamaOverlay(g, kv_k=kv_k, image=LlamaImage(g, vocab=READOUT_VOCAB, pairs=False) if readout else None)
        pf = LlamaPrefill(ov, readout=readout)
        return _built([ov.op, pf.lib], pf, ov)

    return path, build


def _gemma(path: str) -> AppBuild:
    from models.gemma4.gemma import BATCH
    from models.gemma4.overlay import GemmaOverlay
    from models.gemma4.prefill import GemmaPrefill

    ov = GemmaOverlay(open_weights(path), max_positions=4096 + BATCH)
    pf = GemmaPrefill(ov)
    return _built([ov.op, pf.lib], pf, ov)


def _qwen(path: str, mtp: bool = False) -> AppBuild:
    """mtp: with the model's MTP drafter file (``Qwen``'s default for an MoE model: ``model_config.qwen_mtp_of``)."""
    from models.qwen35.draft import QwenDraft, draft_formats, draft_gate_up
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill import QwenPrefill

    drafter = None
    if mtp:
        if (file := qwen_mtp_of(path)) is None:
            pytest.skip(f"no MTP drafter of {path}")
        drafter = GGUFFile(file)
    ov = QwenOverlay(open_weights(path), max_positions=4096, formats=draft_formats(drafter) if drafter else (),
                     gate_up=draft_gate_up(drafter) if drafter else ())
    pf = QwenPrefill(ov, draft=QwenDraft(ov, drafter) if drafter else None)
    return _built([ov.op, pf.lib], pf, ov)


def _qwen_readout(path: str) -> AppBuild:
    """A qwen35 readout model (``models.readouts.readout_model``: the decision models, causal or not; MOSS-Image's text
    encoder, a chat model's checkpoint opened with ``readout``) as ``Qwen`` loads it: no LM head on the NPU, its half
    regions unpaired, no drafter; the prefill's precise variants and packed chunks (a causal model's tree chunks, a
    non-causal one's fresh chunks)."""
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill import QwenPrefill
    from models.readouts import READOUT_VOCAB

    g = open_weights(path)
    ov = QwenOverlay(g, max_positions=4096, image=QwenImage(g, mtp=False, vocab=READOUT_VOCAB, pairs=False),
                     drafts=False)
    pf = QwenPrefill(ov, precise=True, pack=True)
    return _built([ov.op, pf.lib], pf, ov)


def _qwen4(path: str, mtp: bool = True) -> AppBuild:
    """Qwen4 (hyper-connections, the Engram, QSA) as ``NpuQwen`` builds it: its decode overlay, which runs its MTP
    block's formats too, and its prefill (``prefill_hc``) with the block's records; without ``mtp`` (``--spec-type
    none``): no drafter, the image without the block."""
    from models.qwen35.draft import QwenDraft, draft_formats, draft_gate_up
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill_hc import HcPrefill

    g = open_weights(path)
    if not mtp:
        ov = QwenOverlay(g, max_positions=4096, image=QwenImage(g, mtp=False), drafts=False)
        pf = HcPrefill(ov)
        return _built([ov.op, pf.lib], pf, ov)
    ov = QwenOverlay(g, max_positions=4096, formats=draft_formats(g), gate_up=draft_gate_up(g), drafts=True)
    pf = HcPrefill(ov, draft=QwenDraft(ov, g))
    return _built([ov.op, pf.lib], pf, ov)


def _qwen4_dflash(path: str) -> AppBuild:
    """Qwen4 with its DFlash2 drafter (``model_config.qwen_dflash_of``) as ``NpuQwen`` builds it: the image with the
    drafter's head rows and taps, the model's design of 8 slots, the drafter's design beside it, the prefill with the
    drafter's records (``prefill_hc``)."""
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill_hc import HcPrefill
    from models.qwen35.qwen import block_drafter, dflash_taps

    if (file := qwen_dflash_of(path)) is None:
        pytest.skip(f"no DFlash2 drafter of {path}")
    g = open_weights(path)
    ov = QwenOverlay(g, max_positions=4096, image=QwenImage(g, mtp=False, dflash=dflash_taps(file)), drafts=True, slots=8)
    drafter = block_drafter(ov, file)
    pf = HcPrefill(ov, dflash=drafter)
    return _built([ov.op, drafter.op, pf.lib], pf, ov)


def _qwen_drafts(path: str, dflash: bool, spine: bool = False) -> AppBuild:
    """A dense qwen35 file with an MTP block (Qwen3.8 27B, Swift 1.5: a design of 8 slots, the one-pass attention) as its
    app builds it: the file's own block as the drafter, or (``dflash``) its DFlash2 drafter's file
    (``model_config.qwen_dflash_of``, the app's default where there is one; ``spine``: its DSpine drafter's,
    ``model_config.qwen_dspine_of``: both on the design of 16 slots) on a separate design beside the model's."""
    from artlite.model_config import QwenConfig
    from models.qwen35.draft import QwenDraft, draft_formats, draft_gate_up
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill import QwenPrefill
    from models.qwen35.qwen import app_image, block_drafter, drafter_file, drafts_eight

    gguf = GGUFFile(path)
    cfg = QwenConfig.from_gguf(gguf)  # (the image ``NpuQwen`` lays out: the drafter's head rows, a design of 8 slots)
    if not dflash:  # (the block in the image, or, past a screened head, from its own buffer: ``qwen.drafter_file``)
        image = QwenImage(gguf, cfg, mtp=True, eight=drafts_eight(gguf, cfg))
        own = drafter_file(path, cfg, image)
        mtp = gguf if own == path else GGUFFile(own) if own else None
        ov = QwenOverlay(gguf, max_positions=4096, image=image, drafts=True,
                         formats=draft_formats(mtp) if mtp else (), gate_up=draft_gate_up(mtp) if mtp else ())
        pf = QwenPrefill(ov, draft=QwenDraft(ov, mtp) if mtp else QwenDraft(ov))
        return _built([ov.op, pf.lib], pf, ov)
    if (file := (qwen_dspine_of if spine else qwen_dflash_of)(path)) is None:
        pytest.skip(f"no {'DSpine' if spine else 'DFlash2'} drafter of {path}")
    image = app_image(gguf, cfg, mtp=False, dflash=file, eight=drafts_eight(gguf, cfg))
    ov = QwenOverlay(gguf, max_positions=4096, image=image, drafts=True, slots=16 if spine else None)
    drafter = block_drafter(ov, file)
    pf = QwenPrefill(ov, draft=None, dflash=drafter)
    return _built([ov.op, drafter.op, pf.lib], pf, ov)


def _qwen_lanes(path: str) -> AppBuild:
    """A dense qwen35 file's model of several sequences as ``artlite-server -np 8`` loads it (``Qwen.load``): the design
    of 8 slots, its formats' kernels code pages past two (the screened LM head's plane among them), no drafter (its
    prefill: the model's app's, on the same image)."""
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay

    gguf = GGUFFile(path)
    ov = QwenOverlay(gguf, max_positions=4096, image=QwenImage(gguf, mtp=False), drafts=False, sequences=8)
    return _built([ov.op], None, ov)


def _qwen_paro_dflash(path: str) -> AppBuild:
    """A PARO checkpoint of a model with a DFlash2 drafter (Qwen3.8-27B-PARO, int4 or int5) as its app builds it: the
    drafter's head on the screened head's plane, its taps as plain copies (``qwen35.image.QwenImage``'s ``dflash``)."""
    from artlite.decode.dflash.overlay import DFlashOverlay
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill import QwenPrefill
    from models.qwen35.qwen import dflash_taps

    if (file := qwen_dflash_of(path)) is None:
        pytest.skip(f"no DFlash2 drafter of {path}")
    g, taps = open_weights(path), dflash_taps(file)
    ov = QwenOverlay(g, max_positions=4096, image=QwenImage(g, mtp=False, dflash=taps), drafts=True, taps=taps)
    drafter = DFlashOverlay(ov, GGUFFile(file))
    pf = QwenPrefill(ov, draft=None, dflash=drafter)
    return _built([ov.op, drafter.op, pf.lib], pf, ov)


def _lfm(path: str, readout: bool = False) -> AppBuild:
    """readout: a readout model (d1's decision models, non-causal: ``models.readouts.readout_model``) as ``Lfm`` loads
    it: no LM head on the NPU."""
    from models.lfm.overlay import LfmOverlay
    from models.lfm.prefill import LfmPrefill
    from models.readouts import READOUT_VOCAB

    ov = LfmOverlay(GGUFFile(path), vocab=READOUT_VOCAB if readout else None)
    pf = LfmPrefill(ov)
    return _built([ov.op, pf.lib], pf, ov)


def _flint(path: str, dflash: bool = False) -> AppBuild:
    """dflash: with its DFlash2 drafter (``flint_dflash_of``: the app's default where its file is) as ``NpuFlint``
    builds it: the image with the drafter's head, the drafter's design beside the model's, the prefill with the
    drafter's records."""
    import itertools

    from artlite.decode.dflash.overlay import DFlashOverlay
    from models.flint.overlay import FlintOverlay
    from models.flint.prefill import SIZES, FlintPrefill

    drafter = None
    if dflash and (file := flint_dflash_of(path)) is None:
        pytest.skip(f"no DFlash2 drafter of {path}")
    ov = FlintOverlay(GGUFFile(path), max_positions=32768, head=dflash)
    if dflash:
        gap = max(b - a for a, b in itertools.pairwise((0, *SIZES)))
        drafter = DFlashOverlay(ov, GGUFFile(file), max_chunk=SIZES[-1], max_padding=gap)
    pf = FlintPrefill(ov, dflash=drafter)
    return _built([ov.op, *([drafter.op] if drafter is not None else []), pf.lib], pf, ov)


def _spark(path: str) -> AppBuild:
    """With the model's DSpark drafter (``spark_dspark_of``: the app's default): the overlay runs the drafter's formats
    too and the prefill's chunks write its records."""
    from models.spark.dspark import DSparkOverlay, needs
    from models.spark.overlay import SparkOverlay
    from models.spark.prefill import SparkPrefill

    if (file := spark_dspark_of(path)) is None:
        pytest.skip(f"no DSpark drafter of {path}")
    dg = GGUFFile(file)
    ov = SparkOverlay(GGUFFile(path), max_positions=4096, **needs(dg))
    pf = SparkPrefill(ov, dspark=DSparkOverlay(ov, dg))
    return _built([ov.op, pf.lib], pf, ov)


def _inkling(path: str, sequences: int = 1) -> AppBuild:
    """Inkling 2's whole step and its prefill (the sliding-window caches linear: ``NpuInkling(prefill=True)``), with its
    DSpark drafter (``inkling_dspark_of``: the app's default) where its file is: the steps' taps, the chunks' drafter
    records, the drafter's design; ``sequences``: several, as ``artlite-server -np`` loads it (no drafter)."""
    from models.inkling2.dspark import DSparkOverlay, listed_tokens
    from models.inkling2.overlay import InklingOverlay
    from models.inkling2.prefill import InklingPrefill

    file = inkling_dspark_of(path) if sequences == 1 else None
    dg = GGUFFile(file) if file is not None else None
    taps = InklingDSparkConfig.from_gguf(dg).taps[:-1] if dg is not None else ()
    ov = InklingOverlay(GGUFFile(path), max_positions=4096, wrap=0, taps=taps, sequences=sequences,
                        listed=listed_tokens(dg) if dg is not None else None)
    ds = DSparkOverlay(ov, dg, wrap=0, pad=InklingPrefill.DRAFTER_PAD) if dg is not None else None
    pf = InklingPrefill(ov, dspark=ds)
    return _built([ov.op, pf.lib, *([ds.op] if ds is not None else [])], pf, ov)


def _gpt_oss(path: str) -> AppBuild:
    from models.gpt_oss.overlay import GptOssOverlay
    from models.gpt_oss.prefill import GptOssPrefill

    ov = GptOssOverlay(GGUFFile(path), max_positions=32768)
    pf = GptOssPrefill(ov)
    return _built([ov.op, pf.lib], pf, ov)


def _minicpm5(path: str) -> AppBuild:
    from models.minicpm5.overlay import MiniCPM5Overlay
    from models.minicpm5.prefill import MiniCPM5Prefill

    ov = MiniCPM5Overlay(GGUFFile(path), max_positions=4096)
    pf = MiniCPM5Prefill(ov)
    return _built([ov.op, pf.lib], pf, ov)


def _sd15(path: str) -> AppBuild:
    from artlite.vision.design import VisionDesign
    from artlite.vision.device import role_pages

    design = VisionDesign()
    parallel_compile.compile_all([design])
    return AppBuild([design], None, None, [[role_pages(design.program.build)]])


def _moss_image(path: str) -> AppBuild:
    from artlite.dit.design import DitDesign
    from artlite.dit.device import pages

    design = DitDesign()
    parallel_compile.compile_all([design])
    return AppBuild([design], None, None, [[pages(design.program.build)]])


APPS: dict[str, tuple[str, Callable[[str], AppBuild]]] = {
    "llama-1B-Q4_K_M": _llama(llama_gguf("Q4_K_M", "1B"), "single"),
    "llama-1B-Q4_K_M-hilo": _llama(llama_gguf("Q4_K_M", "1B"), "hilo"),
    "llama-1B-Q5_K_M": _llama(llama_gguf("Q5_K_M", "1B"), "single"),
    "llama-3B-Q4_K_M": _llama(llama_gguf("Q4_K_M", "3B"), "single"),
    "llama-8B-Q4_K_S": _llama(llama_gguf("Q4_K_S", "8B"), "single"),
    "qwen3-0.6B-Q4_1": _llama(qwen3_gguf("0.6B"), "hilo"),
    # a generative model of Qwen3-Embedding-4B's shapes (Qwen3-4B's), and the readout model
    "qwen3-embedding-4B-Q4_K_M": _llama(qwen3_gguf("embedding-4B"), "hilo"),
    "qwen3-embedding-4B-Q4_K_M-readout": _llama(qwen3_gguf("embedding-4B"), "hilo", readout=True),
    # (its prefill attention: rings over the memory tiles, which the 4B's 32 queries do not take)
    "qwen3-reranker-0.6B-Q8_0": _llama(qwen3_gguf("reranker-0.6B"), "hilo", readout=True),
    "qwen3-0.6B-PARO": _llama(checkpoint("qwen3-0.6B-paro"), "hilo"),
    "qwen3.5-0.8B-PARO": (checkpoint("qwen3.5-0.8B-paro"), _qwen),
    "qwen3.6-35B-A3B-PARO": (checkpoint("qwen3.6-35B-A3B-paro"), _qwen),
    "qwen3.6-35B-A3B-PARO-mtp": (checkpoint("qwen3.6-35B-A3B-paro"), lambda path: _qwen(path, mtp=True)),
    "qwen3.8-27B-PARO": (checkpoint("qwen3.8-27B-paro"), _qwen),
    "qwen3.8-27B-PARO-dflash": (checkpoint("qwen3.8-27B-paro"), _qwen_paro_dflash),
    "qwen3.8-27B-PARO-int5": (checkpoint("qwen3.8-27B-paro-int5"), _qwen),
    "qwen3.8-27B-PARO-int5-dflash": (checkpoint("qwen3.8-27B-paro-int5"), _qwen_paro_dflash),
    "gemma-E4B-Q4_0": (gemma_gguf("Q4_0"), _gemma),
    "gemma-E4B-PARO": (checkpoint("gemma-4-E4B-paro"), _gemma),
    "qwen-9B-Q4_K_M": (qwen_gguf("Q4_K_M", "9B"), _qwen),
    "qwen-9B-Q4_K_M-np8": (qwen_gguf("Q4_K_M", "9B"), _qwen_lanes),
    "moss-image-text-encoder": (os.path.join(moss_image_dir(), "text_encoder"), _qwen_readout),
    "qwen-4B-Q4_K_M": (qwen_gguf("Q4_K_M", "4B"), _qwen),
    "qwen-0.8B-IQ4_NL": (qwen_gguf("IQ4_NL", "0.8B", org="unsloth"), _qwen),
    "d3-lite-Q8_0": (decision_gguf("d3-lite"), _qwen_readout),
    "kev-4B-Q4_K_M": (decision_gguf("kev"), _qwen_readout),
    "qwen-27B-Q4_K_M": (qwen_gguf("Q4_K_M", "27B"), _qwen),
    "qwen-27B-Q4_K_M-np8": (qwen_gguf("Q4_K_M", "27B"), _qwen_lanes),
    "qwen-3.8-27B-Q4_K_M-mtp": (qwen_gguf("Q4_K_M", "3.8-27B"), lambda path: _qwen_drafts(path, dflash=False)),
    "qwen-3.8-27B-Q4_K_M-dflash": (qwen_gguf("Q4_K_M", "3.8-27B"), lambda path: _qwen_drafts(path, dflash=True)),
    "qwen-3.8-27B-Q4_K_M-dspine": (qwen_gguf("Q4_K_M", "3.8-27B"), lambda path: _qwen_drafts(path, dflash=True, spine=True)),
    "qwen-3.8-27B-UD-IQ4_XS-dflash": (unsloth_qwen_gguf("UD-IQ4_XS"), lambda path: _qwen_drafts(path, dflash=True)),
    "qwen-1B-Q4_K_M": (qwen_gguf("Q4_K_M", "1B"), _qwen),
    "qwen-1B-Q4_K_M-np8": (qwen_gguf("Q4_K_M", "1B"), _qwen_lanes),
    "qwen-35B-A3B-Q4_K_M": (qwen_gguf("Q4_K_M", "35B-A3B"), _qwen),
    "qwen-35B-A3B-Q4_K_M-mtp": (qwen_gguf("Q4_K_M", "35B-A3B"), lambda path: _qwen(path, mtp=True)),
    "qwen4-35B-A3B-UD-IQ4_XS": (qwen4_gguf(), _qwen4),
    "qwen4-35B-A3B-UD-IQ4_XS-none": (qwen4_gguf(), lambda path: _qwen4(path, mtp=False)),
    "qwen4-35B-A3B-UD-IQ4_XS-dflash": (qwen4_gguf(), _qwen4_dflash),
    "qwen4-35B-A3B-UD-Q4_K_XL-dflash": (qwen4_gguf("UD-Q4_K_XL"), _qwen4_dflash),
    **{f"qwen4-35B-A3B-GSQ-{q}": (qwen4_gsq_gguf(q), _qwen4) for q in ("IQ2_S", "IQ3_S", "Q3_K_XXS", "Q3_K")},
    "occamy-1.0-APEX": (occamy_gguf(), _qwen),
    "swift-1.5-APEX": (swift_gguf(), _qwen),
    "swift-1.5-APEX-mtp": (swift_gguf(), lambda path: _qwen_drafts(path, dflash=False)),
    "lfm3-QAD-Q4_0": (lfm3_gguf("QAD-Q4_0"), _lfm),
    "lfm3-Q4_K_M": (lfm3_gguf("Q4_K_M"), _lfm),
    "d1-2B-Q4_0": (decision_gguf("d1-2b"), lambda path: _lfm(path, readout=True)),
    "spark-4B-Q4_K_M": (spark_gguf("4B", "Q4_K_M"), _spark),
    "flint-int4": (flint_gguf(), _flint),
    "flint-int4-dflash": (flint_gguf(), lambda path: _flint(path, dflash=True)),
    "inkling2-UD-Q4_K_XL": (inkling_gguf(), _inkling),
    "inkling2-UD-Q4_K_XL-np8": (inkling_gguf(), lambda path: _inkling(path, sequences=8)),
    "inkling2-UD-Q4_K_M": (inkling_gguf("UD-Q4_K_M"), _inkling),
    "inkling2-Q5_K_S": (inkling_gguf("Q5_K_S", "bartowski"), _inkling),
    "gpt-oss-Q4_K_M": (gpt_oss_gguf(), _gpt_oss),
    "gpt-oss-Q4_1": (gpt_oss_gguf("Q4_1"), _gpt_oss),
    "minicpm5-Q4_K_M": (minicpm5_gguf(), _minicpm5),
    "minicpm5-1B-Q4_K_M": _llama(minicpm5_gguf(size="1B"), "single"),
    "minicpm5-2B-Q4_K_M": _llama(minicpm5_gguf(size="2B"), "single"),
    "sd15": ("", _sd15),
    "moss-image": ("", _moss_image),
}
