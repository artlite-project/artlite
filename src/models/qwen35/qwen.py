"""Qwen3.5 / Qwen3.6 (GGUF architectures ``qwen35``: Gated DeltaNet and full-attention layers, and ``qwen35moe``: the
same with a mixture of experts as the FFN) on the NPU.

A dispatch runs up to 4 tokens (the 27B models: 8, ``overlay.slots_of``; an MoE model with a DFlash2 drafter: 8, its
rounds' blocks of 7 drafts) through every layer and the LM head on one
stream of the weights (``models.qwen35.overlay.QwenOverlay``): the projections on the main cores and their helpers
(the MMUL against exact-integer weight panels), the Gated DeltaNet steps (conv states and fp32 states in DDR) on the GDN cores,
the full attention and its KV cache on the attention cores. The host reads the tokens' embedding rows from the mapped
file and samples from the logits.

A prompt is token ids or a ``sequence.Sequence`` (token ids and embedding rows with M-RoPE positions: MiniCPM-V's
images, Qwen3-VL's images and videos): each cache slot's position (``QwenOverlay.rope``) comes from it, the text after it
from its ``next`` on.

With a DFlash2 drafter (``dflash``, a separate file, ``model_config.qwen_dflash_of``), a round's drafts come from one
dispatch of a dedicated design: the drafter runs its block of 8 positions over its cache of the model's last 2048 positions
and produces up to 7 drafts (an MTP chain: a dispatch per draft). Wherever the drafter's file exists (``Qwen``) and no
mmproj is loaded, it replaces the file's MTP block, whose regions the image then leaves out. Its rates by text:
docs/models/qwen35.md, docs/models/qwen4.md.

A prompt runs in chunks of up to 2048 tokens through the prefill (``models.qwen35.prefill.QwenPrefill``:
layer-major, control code assembled per chunk from one library ELF; the GEMMs read the same weight image, the chunk's K /
V, GDN states and conv states land in the decode's buffers), each chunk in pieces of a few layers (dispatches of one HW
context); its last token's logits come from the LM head alone (``QwenOverlay.logits_of``). Tokens where a chunk cannot
start (a position inside a 32-position cache group, after a generated reply), and a prompt's last 4 or fewer, run as
decode steps of up to 4 tokens. An MoE model's chunk routes its tokens on the host between the router and the experts
(``artlite.moe.prefill``).

Multi-token steps (``OverlayModel.generate``): the sampled token's step takes up to SLOTS - 1 draft tokens along - the
context's (``models.drafts``), or with an MTP drafter (``models.qwen35.draft.QwenDraft``: a Qwen3.8 file's own block,
the MTP file of a qwen35moe model or of a dense file without a block, ``model_config.qwen_mtp_of``: ggml-org's for the
35B-A3B and Qwen3.6-27B) its guesses of what follows, a dispatch of the same design each, while their chain's
probability pays for the step's slot and the drafter's step (``OverlayModel._worth``) - and a draft is kept where the
token sampled from the model's logits at its position is that draft. A step of drafts leaves the GDN states uncommitted:
the next one replays the accepted tokens.

Several sequences (``NpuQwen(sequences=N)``; a dense model without hyper-connections on the design of 8 slots,
``overlay.runs_eight``: MiniCPM-V's, the 9B, the 27B models; the first two's own design is of 4, ``overlay.slots_of``): the
device holds the KV caches and the GDN states, objects and conv states of each, and the model has a lane for each
(``OverlayModel.lanes``); the lanes that generate share their decode steps, a step's 8 slots dealt to them
(``models.lanes``: one stream of the weights for all of them, an attention pass and a GDN chain per sequence), the LM
head screened as for one (its plane's kernels a code page, as every format's past two: ``overlay``). The file's own MTP
block drafts for every lane (``drafting.MtpDrafting``: a cache of each sequence, its steps for a lane ahead of the
lanes' joint step, for that lane's share of the step's slots); a DFlash2 drafter's records follow one sequence: none
then.

Memory: the weights the NPU streams (the layers and the LM head) are re-laid-out into a device buffer at load, at
their quantization's size; nothing is written to disk. The load allocates the buffer and packs the image (C++) in a
thread while the tokenizer, the designs (found through the render manifest) and the overlay's other buffers load.
"""

import dataclasses
import functools
import hashlib
import itertools
import logging
import os
import time
from collections import abc
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import numpy as np

from artlite import portable
from artlite.decode.dflash.core import MAX_CHUNK, MAX_PADDING
from artlite.decode.dflash.overlay import DFlashOverlay, DSpineOverlay
from artlite.decode.model import build_ahead
from artlite.decode.screen import Screened
from artlite.engram import Engram
from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_mmproj, open_weights
from artlite.model_config import ClipConfig, DFlashConfig, DSpineConfig, QwenConfig, qwen_dflash_of, qwen_mtp_of
from artlite.moe.pool import GROUP_CHUNKS, fit_slots
from artlite.overlay import WeightBuffer

from .. import video
from ..dflash import DFlashDrafting
from ..lanes import alone
from ..minicpmv import host as minicpmv_host
from ..minicpmv import npu as minicpmv_npu
from ..model import QWEN_MARKERS, Capabilities, Model, message_parts
from ..npu_model import Checkpoint
from ..overlay_model import OverlayModel, Readout
from ..qwen3vl import host as qwen3vl_host
from ..qwen3vl import npu as qwen3vl_npu
from ..readouts import READOUT_VOCAB, readout_model
from ..sampling import Penalties, Sampling
from ..sequence import MEDIA, Sequence, splice_media, token_ids
from ..spec_options import drafter_type
from ..templating import TEMPLATE_KEY, closes_thought, switches
from ..tokenizer import BpeTokenizer, chat_prompt
from ..video_plan import Videos, video_sequence
from .draft import HeadTable, QwenDraft, draft_formats, draft_gate_up, draft_image
from .drafting import MtpDrafting
from .image import QwenImage
from .overlay import QwenOverlay, beyond_sixteen, runs_eight, slots_of
from .prefill import MOE_SIZES, SIZES, QwenPrefill
from .prefill_hc import HcPrefill

# the model card's sampling (thinking / instruct) when the file names none (general.sampling.*); MiniCPM-V 4.7's (one
# set): the language model of openbmb's files, marked by the M-RoPE order of its vision
# (``QwenConfig.rope_section_order`` "zyxt": llama.cpp's mark of MiniCPM-V 4.7; its general.name is generic)
THINK_SAMPLING = {"temp": 1.0, "top_k": 20, "top_p": 0.95}
PLAIN_SAMPLING = {"temp": 0.7, "top_k": 20, "top_p": 0.8}
MINICPMV_SAMPLING = {"temp": 0.7, "top_k": 100, "top_p": 0.95, "penalty_repeat": 1.03}
log = logging.getLogger("artlite")
# --moe-slots not given (``Qwen``'s moe_slots None, llama.cpp's --fit): what a session holds besides its weight image,
# measured on Qwen4 35B-A3B (Strix Halo, Linux): the prefill's buffers for chunks of 4096 (1.33 GB), the host's own
# memory (1.53), the GDN states and the decode's other buffers (0.19), the instruction buffers (0.07); per position of
# the capacity its KV cache (11.6 KB) and QSA's chunk scores (2 KB); the free memory left (llama.cpp's --fit-target)
FIT_REST, FIT_POSITION, FIT_MARGIN = 3.2e9, 14.4e3, 1 << 30
FIT_CONTEXT = 65536  # (the capacity a resident image is fitted at when the model opens: its packing starts there)
# what a drafter holds besides its weights (an MTP block's image, ``Qwen._draft_image``; a DFlash2 drafter's file): its
# buffers and host memory, and per position of the capacity what its caches and the prompt's records touch, measured on
# Qwen4 35B-A3B at 116 slots (prompts of 8K and 64K tokens filling the capacity: a short prompt touches few pages)
FIT_DRAFTER = {"draft-mtp": (0.19e9, 1.0e3), "draft-dflash": (0.55e9, 4.4e3)}


def drafter_file(path: str, cfg: QwenConfig, image: QwenImage | None) -> str | None:
    """The file whose MTP block drafts in a buffer of its own (``draft.QwenDraft``) for a model whose drafter is its
    default (``NpuQwen``'s ``drafter`` ""), its weight image ``image``: a qwen35moe model's MTP file
    (``model_config.qwen_mtp_of``; its image never lays out a block), a dense file's without a block (lmstudio's
    Qwen3.6-27B: ggml-org's ``mtp-Qwen3.6-27B-Q4_0.gguf``), the model's own file where its image leaves its block out (a
    column-major image: unsloth's Qwen3.5-9B with its block, ``image.QwenImage``; a model of hyper-connections, Qwen4);
    None: none, or the block drafts in the model's image (``QwenImage.mtp_layer``: Qwen3.8-27B's)."""
    if cfg.hc:
        return path if cfg.nextn_layers else None
    if cfg.moe or not cfg.nextn_layers:
        return qwen_mtp_of(path)
    return path if image is not None and image.mtp_layer < 0 and not image.paro else None


def drafts_eight(gguf: GGUFFile, cfg: QwenConfig) -> bool:
    """Whether a model's design runs steps of 8 tokens with a drafter (its image's tile formats: ``overlay.slots_of``)."""
    return slots_of(cfg, QwenImage(gguf, cfg, mtp=False).formats(), True) == 8


def wide_tiles(gguf: GGUFFile, cfg: QwenConfig) -> list[str]:
    """An MoE model's tile formats of more than 16 rows outside its LM head (formats under 4 bits per weight: 20-32 rows),
    which a design of 8 slots, a DFlash2 drafter's, does not take (``decode.design``'s row groups): it drafts with its MTP
    block on the design of 4."""
    if not cfg.moe:
        return []
    img = QwenImage(gguf, cfg, mtp=False)
    big = {f for f in img.formats() if img.R[f] > 16}
    return sorted({f for r in img.regions + img.slabs if r.name != "lm" for b in r.blocks for f in (b.fmt, b.fmt2)
                   if f in big})


def dflash_taps(path: str | None) -> tuple[int, ...] | None:
    """A block drafter's taps (DFlash2's, DSpine's; None: no drafter): a PARO checkpoint's image and overlay copy those
    layers' inputs plain (``image.QwenImage``'s ``dflash``)."""
    if path is None:
        return None
    g = GGUFFile(path)
    return (DSpineConfig if DSpineConfig.of(g) else DFlashConfig).from_gguf(g).taps


def spine16(gguf: GGUFFile, cfg: QwenConfig, dflash: str | None) -> bool:
    """Whether a model with the block drafter of file ``dflash`` runs the design of 16 slots: a DSpine drafter of a dense
    model (rounds of up to 15 drafts, the drafter on that design too: ``DSpineOverlay``; with a PARO checkpoint, of a
    design of 4 slots, an MoE model or several sequences it refuses the model)."""
    return bool(dflash) and bool(DSpineConfig.of(GGUFFile(dflash))) and not cfg.moe and not gguf.paro_bits


def app_image(gguf: GGUFFile, cfg: QwenConfig, *, mtp: bool, dflash: str | None, eight: bool, pool: int = 0,
              generates: bool = True) -> QwenImage:
    """The weight image the app lays out for the model with the block drafter of file ``dflash`` (None: none): under a
    DSpine drafter (``spine16``) that of the design of 16 slots, which takes none of the other options (ValueError: a
    file that this design does not run, ``overlay.beyond_sixteen``); else
    ``QwenImage``'s with ``mtp``, ``eight`` and ``pool``, a readout model's (``generates`` False) without an LM head."""
    taps = dflash_taps(dflash)
    if spine16(gguf, cfg, dflash):
        image = QwenImage(gguf, cfg, mtp=False, dflash=taps, sixteen=True)
        if beyond := beyond_sixteen(image):
            raise ValueError(f"{gguf.path}: a DSpine drafter's design of 16 slots does not take this file's "
                             f"{' and '.join(beyond)}: use a DFlash2 drafter "
                             f"(-md {qwen_dflash_of(gguf.path) or 'FILE'})")
        return image
    return QwenImage(gguf, cfg, mtp=mtp, vocab=None if generates else READOUT_VOCAB, pairs=generates, dflash=taps,
                     eight=eight, pool=pool)


def block_drafter(target: QwenOverlay, path: str) -> DFlashOverlay:
    """The block drafter of a file on the model's overlay: DSpine's (a code bridge in the file) or DFlash2's, its ring
    sized for the prefill's chunks (``QwenPrefill``'s; an MoE model's of up to 4096)."""
    g = GGUFFile(path)
    if DSpineConfig.of(g):
        return DSpineOverlay(target, g)
    chunks = MOE_SIZES if target.cfg.moe else SIZES
    gap = max(b - a for a, b in itertools.pairwise((0, *chunks)))
    return DFlashOverlay(target, g, max_chunk=max(chunks[-1], MAX_CHUNK), max_padding=max(gap, MAX_PADDING))


class NpuQwen(OverlayModel):
    """The model on the NPU. ``capacity``: the positions the full-attention layers' caches hold; ``prefill``: prompts
    in chunks through the prefill ELFs (else as decode steps; ``QwenPrefill``, Qwen4: ``prefill_hc.HcPrefill``);
    ``drafter``: the multi-token-prediction drafter's file ("": the model file's own MTP block, else its ``drafter_file``,
    when there is one; None: none, and an image without the block); ``dflash``: a
    DFlash2 drafter's file, in the place of any of those (``dflash.DFlashOverlay``); ``sequences``: the sequences the
    device holds (module docstring: no DFlash2 drafter then; ``lanes``: the model of each)."""

    recurrent = True  # (the GDN layers' states hold the whole sequence)
    LANE_SHARED = (*OverlayModel.LANE_SHARED, "gguf", "causal", "STEP_COST", "engram", "dflash", "flash", "_mask")
    LANE_OWN = (*OverlayModel.LANE_OWN, "rope_next", "_prompting", "_x", "mtp", "_hid", "_etail", "_etail_ahead",
                "_etail_step")
    rope_next = 0  # (the M-RoPE position of the next text token)
    engram: Engram | None = None  # (a model's n-gram embeddings, ``artlite.engram``)
    _etail: tuple[int, ...] = ()  # (the Engram's window: the sequence's last ngram - 1 tokens)
    _etail_ahead: tuple[int, ...] = ()  # (its window after the last chunk whose inputs were prepared: ``_chunk_inputs``)
    _etail_step: tuple[int, ...] = ()  # (its window before the last step: ``_kept`` keeps the kept tokens')
    _prompting = False
    _x: np.ndarray | None = None  # (the last step's rows)
    mtp: MtpDrafting | None = None  # (the MTP drafter's bookkeeping of the lane's sequence: ``drafting``)
    # (several lanes, a drafter: the residuals before the LM head of the lane's rows of its last step, ``QwenOverlay.hiddens``)
    _hid: np.ndarray | None = None
    fitted = False  # (an expert pool whose slots the free memory chose: ``Qwen``'s moe_slots None)

    def __init__(self, gguf: GGUFFile, *, capacity: int = 4096, prefill: bool = True, weights: WeightBuffer,
                 drafter: str | None = "", dflash: str | None = None, readout: bool = False, sequences: int = 1):
        """weights: the weight image's buffer, allocated ahead (``WeightBuffer``: its image laid out by ``Qwen``, an
        MoE model's expert pool its own); readout: a readout model (``models.readouts.readout_model``): the prefill's
        precise variants and packed chunks (``QwenPrefill``'s ``precise``, ``pack``), no text generation
        (``generates``: its image holds no LM head)."""
        if sequences > 1 and dflash:
            raise ValueError("several sequences: without a DFlash2 drafter (its records follow one sequence)")
        self.gguf = gguf
        cfg = QwenConfig.from_gguf(gguf)
        if cfg.hc and sequences > 1:  # (hyper-connections: its MTP block drafts from a buffer of its own, ``drafter_file``)
            raise ValueError(f"{gguf.path}: a model of hyper-connections runs one sequence")
        own = drafter == "" and not dflash  # (the file's own MTP block may draft: the image lays it out)
        taps = dflash_taps(dflash)
        path = None if dflash else drafter_file(gguf.path, cfg, weights.image) if drafter == "" else drafter
        # (a DSpine drafter of a dense model of one sequence: the design of 16 slots, ``spine16``; the image laid out
        # for it, ``Qwen``'s)
        assert isinstance(weights.image, QwenImage)
        sixteen = spine16(gguf, cfg, dflash) and sequences == 1 and weights.image.slots_k == 16
        mtp = (gguf if path == gguf.path else GGUFFile(path)) if path else None  # (the model's own file: its mapping)
        self.overlay = QwenOverlay(gguf, max_positions=capacity, weights=weights,
                                   formats=draft_formats(mtp) if mtp is not None else (),
                                   gate_up=draft_gate_up(mtp) if mtp is not None else (),
                                   drafts=mtp is not None or bool(dflash) or (own and bool(cfg.nextn_layers)),
                                   sequences=sequences, taps=taps or (),
                                   slots=16 if sixteen else 8 if dflash and cfg.moe else None)
        self.cfg = self.overlay.cfg
        self.engram = Engram(gguf, cfg.engram) if cfg.engram is not None else None
        self.causal = self.cfg.causal
        self.generates = not readout
        self.eos_token_ids = self.cfg.eos_token_ids
        own = own and self.overlay.image.mtp_layer >= 0
        self.drafter = QwenDraft(self.overlay, mtp) if mtp is not None else QwenDraft(self.overlay) if own else None
        self.DRAFTS = self.step_slots - 1
        if cfg.hc and self.overlay.SLOTS == 8:  # (Qwen4 at 1K on the DFlash2 drafter's design: 55.9 ms for one slot)
            self.STEP_COST = (1.0, 1.19, 1.31, 1.41, 1.59, 1.66, 1.80, 1.87)
        elif cfg.hc:
            self.STEP_COST = (1.0, 1.28, 1.51, 1.71)  # (Qwen4 at 1K: 47.9 ms for one slot)
        elif cfg.moe:
            self.STEP_COST = (1.0, 1.33, 1.60, 1.86)  # (35B-A3B at 1K: the slots route to different experts)
        elif self.overlay.SLOTS == 16:  # (27B's design of 16 slots: past 8 its GEMVs run both lanes, its GDN and attention
            # cores two parts)
            self.STEP_COST = (1.0, 1.003, 1.006, 1.009, 1.012, 1.015, 1.018, 1.021) + (1.207,) * 8
        else:  # (27B at 1K: the weights stream once)
            self.STEP_COST = (1.0, 1.002, 1.006, 1.008, 1.014, 1.018, 1.02, 1.02)[:self.overlay.SLOTS]
        self.dflash = block_drafter(self.overlay, dflash) if dflash else None
        self.mtp = MtpDrafting(self) if self.drafter is not None else None  # (the drafters' bookkeeping: ``drafting``)
        self.flash = DFlashDrafting(self) if self.dflash is not None else None
        self.prefill = (None if not prefill else HcPrefill(self.overlay, draft=self.drafter, dflash=self.dflash) if cfg.hc
                        else QwenPrefill(self.overlay, draft=None if self.dflash is not None else self.drafter,
                                         dflash=self.dflash, precise=readout, pack=readout))
        self._open()
        gguf.release()
        self._w_out = None if cfg.hc else self.overlay.f32("output_norm.weight")  # (hyper-connections: in head_mix)
        self.position = 0
        self._open_lanes()

    def _load_drafters(self) -> None:
        """(a drafter in a separate file gives its pages back once its image is packed)"""
        if self.drafter is not None:
            self.drafter.load()
            self.drafter.gguf.release()
        if self.dflash is not None:
            self.dflash.load()
            self._mask = self._embed([self.dflash.cfg.mask_token])[0]

    def _open_lanes(self) -> None:
        """(the MTP drafter's bookkeeping: a lane's own)"""
        super()._open_lanes()
        for lane in self.lanes[1:]:
            assert isinstance(lane, NpuQwen)  # (copies of this one)
            lane.mtp = MtpDrafting(lane) if self.mtp is not None else None

    @property
    def _follows(self) -> bool:
        """Whether a drafter's records follow the model's steps."""
        return (self.drafter is not None or self.dflash is not None) and self.DRAFTS > 0

    @property
    def _drafting(self) -> bool:
        """(several lanes: not while another lane has the device alone, a prompt: the drafter's steps wait for none)"""
        return self._follows and (self._rounds is None or not self._rounds.held())

    @property
    def _table(self) -> HeadTable:
        """The drafter's head."""
        return (self.drafter if self.dflash is None else self.dflash).table

    @property
    def siblings(self) -> int:
        """Sibling branches the DFlash2 drafter's rounds ran."""
        return self.flash.siblings if self.flash is not None else 0

    def _prepare_steps(self, position: int, later: list[Callable[[], None]] | None) -> None:
        """(the generation's alone: a block drafter's, the model's of 1 token with logits, or with drafts the rounds' of
        1 .. DRAFTS + 1 tokens and an MTP drafter's; several sequences: those they share)"""
        most = self.DRAFTS + 1 if self.lookup or self._follows else 1
        if self.dflash is not None:
            self.dflash.dev.open()
            for S in range(most + 1):
                build_ahead(functools.partial(self.dflash.prepare, S), later)
        for S in range(1, most + 1):
            self.overlay.prepare(S, position=position, later=later)
            for logits in (True, False) if self.drafter is not None and self.DRAFTS else ():
                self.drafter.prepare(S, logits=logits, position=position, later=later)
        if self.overlay.sequences > 1:
            self.overlay.prepare_joint(later)

    def stats(self) -> str:
        """(and the rounds' siblings, an expert pool's counters, its MTP drafter's)"""
        out = super().stats()
        out += f"; {self.siblings} siblings, {self.flash.siblings_won} kept" if self.siblings else ""
        pool = self.overlay.expert_pool
        out = out + ("; " if out else "") + pool.stats() if pool is not None else out
        pool = self.drafter.expert_pool if self.drafter is not None else None
        return out + "; the MTP block's " + pool.stats(prefill=False) if pool is not None else out

    def describe(self) -> str:
        ov, f = self.overlay, self.dflash
        d = "" if self.drafter is None else ", its MTP block as the drafter" if self.drafter.w_of is not None else \
            f", drafter {os.path.basename(self.drafter.gguf.path)}"
        if f is not None:
            d = f", {'DSpine' if isinstance(f.cfg, DSpineConfig) else 'DFlash2'} drafter {os.path.basename(f.gguf.path)} ({f.image.nbytes / 1e9:.2f} GB, {f.sizes['KV'] / 1e6:.0f} MB of records)"
        each = "" if ov.sequences == 1 else f"{ov.sequences} sequences, each "
        pool = "" if not ov.image.pool else f" ({ov.image.pool} of {self.cfg.n_experts} experts a layer" + \
            (", fitted to the free memory)" if self.fitted else ")")
        return (f"{ov.image.nbytes / 1e9:.2f} GB of weights{pool}, {each}{ov.sizes['KV'] / 1e6:.0f} MB of KV cache "
                f"({self.capacity} positions), {ov.sizes['GSTATE'] / 1e6:.0f} MB of GDN states{d}")

    @alone
    def reset(self) -> None:
        """A new sequence: no cached positions, the GDN states zeroed."""
        self._abandon()
        self.overlay.reset()
        if self.drafter is not None:
            self.drafter.reset()
        if self.dflash is not None:
            self.dflash.reset()
            self.flash.reset()
        self.position = self.rope_next = 0
        self._etail = ()
        if self.mtp is not None:
            self.mtp.reset()

    def _overlays(self) -> list[QwenOverlay | DFlashOverlay]:
        d = self.dflash if self.dflash is not None else self.drafter
        return [self.overlay] + ([d] if d is not None else [])

    @alone
    def checkpoint(self) -> Checkpoint:
        """(the drafter's rows of the last step in first: their taps do not outlive the model's next step)"""
        self._abandon()
        self._inject()
        return super().checkpoint()

    def _state(self) -> dict[str, object]:
        """(the text's next M-RoPE position, the Engram's window; with the drafter its rows and the prefill's carry)"""
        out: dict[str, object] = {"rope_next": self.rope_next, "etail": self._etail}
        if self.mtp is not None:
            out |= self.mtp.state()
        return out

    def _set_state(self, state: dict[str, Any]) -> None:
        self.rope_next, self._etail = state["rope_next"], state["etail"]
        if self.flash is not None:
            self.flash.reset()
        if self.mtp is not None:
            self.mtp.set_state(state)

    def _chunk_inputs(self, tokens: list[int] | Sequence, *, first: bool) -> tuple:
        """(and the Engram's: the chunk's rows and ids (``_engram``), after the sequence's window or, ``first`` False,
        the one after the chunk prepared before it; a first chunk's rows a Future: gathered while its first layer
        runs, ``HcPrefill.run``)"""
        if self.engram is None:
            return super()._chunk_inputs(tokens, first=first)
        before = self._etail if first else self._etail_ahead
        ids = self._engram_ids(tokens)
        self._etail_ahead = self.engram.window(before, ids)
        rows = self._pool.submit(self.engram.embed, ids, before) if first else self.engram.embed(ids, before)
        return self._embed(tokens), rows, ids

    @alone
    def prompt(self, tokens: list[int] | Sequence, *, logits: bool = False,
               progress: Callable[[int], None] | None = None, readout: Readout | None = None,
               sets: abc.Sequence[int] | None = None) -> np.ndarray | None:
        """(a sequence's positions from ``rope_next``)"""
        p, n = self.position, len(tokens)
        if p + n > self.capacity:
            raise ValueError(f"the KV cache holds {self.capacity} positions")
        seq = tokens if isinstance(tokens, Sequence) else Sequence.text(tokens)
        self.overlay.rope[p:p + n] = self.rope_next + seq.pos
        self._prompting = True
        try:
            return super().prompt(tokens, logits=logits, progress=progress, readout=readout, sets=sets)
        finally:
            self._prompting = False
            done = self.position - p  # (a prompt that ``progress`` stopped: where the rest of it, ``seq[done:]``, begins)
            self.rope_next += seq.next if done == n else int(seq.pos[done, 0])

    @alone
    def steps(  # ty: ignore[incompatible-method-override]  # (the step's keywords by name: no others)
            self, tokens: list[int], *, logits: bool = True, commit: bool = True,
            branch: tuple[int, int] | None = None) -> np.ndarray | Screened | None:
        """(tokens after a prompt: text from ``rope_next``; ``commit``, ``branch``: ``QwenOverlay.step``'s, else the caller
        ``accept``s)"""
        p, n = self.position, len(tokens)
        self._inject()
        ids, eng = self._engram(tokens)
        if self._prompting:
            out = super().steps(tokens, logits=logits, **eng)
        else:
            if p + n <= self.capacity:
                self.overlay.rope[p:p + n] = self.rope_next + np.arange(n)[:, None]
            out = super().steps(tokens, logits=logits, commit=commit, branch=branch, **eng)
            self.rope_next += n
        if eng:  # (the window after the step's tokens; a round's step: after its kept ones, ``_kept``)
            self._etail_step = self._etail
            self._etail = self.engram.window(self._etail, ids)
        if self._rounds is not None and self.mtp is not None:  # (while the device is the lane's)
            self._hid = self.overlay.hiddens(n)
        if commit and self._follows:
            if self.flash is not None:
                self.flash.after_step(n, p)
            else:
                self.mtp.follow(n, self._x)
        return out

    def _engram(self, tokens: list[int] | Sequence) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
        """The tokens' ids for the Engram's window (an image position: its image token) and the step's keyword of the
        Engram (its gathered n-gram rows after the sequence's last tokens, ``_etail``), or (None, {}) without it."""
        if self.engram is None:
            return None, {}
        t0 = time.perf_counter()
        ids = self._engram_ids(tokens)
        rows = self.engram.embed(ids, self._etail)
        self.t_host += time.perf_counter() - t0
        return ids, {"engram": rows}

    def _engram_ids(self, tokens: list[int] | Sequence) -> np.ndarray:
        """The tokens' ids for the Engram's window (an image position: its image token)."""
        ids = np.asarray(token_ids(tokens), np.int64)
        return np.where(ids == MEDIA, self.engram.cfg.image, ids)

    def _inject(self) -> None:
        """The drafter's rows of the model's last step, while its taps are in place."""
        if self.flash is not None:
            self.flash.inject()

    def _dflash_ahead(self, S: int, p: int) -> None:
        """(``models.dflash``: the step's M-RoPE rows first, text positions from ``rope_next``)"""
        self.overlay.rope[p:p + S] = self.rope_next + np.arange(S)[:, None]
        self.overlay.patch_ahead(S, p)

    def _drop_carry(self) -> None:
        """(the pending injection without the sibling branch's rows)"""
        if self.flash is not None:
            self.flash.drop_carry()

    def _chunk(self, left: int, position: int | None = None, *, steps: bool = True) -> int:
        """(after a generation's step: a decode step first, which replays its accepted tokens into the GDN states)"""
        if self.overlay.cur.nrep and position in (None, self.position):
            return 0
        return super()._chunk(left, position, steps=steps)

    # ------------------------------------------------------------------
    # Drafts (``drafting``)
    # ------------------------------------------------------------------

    def _step_inputs(self, tokens: list[int] | Sequence) -> tuple:
        self._x = self._embed(tokens)
        return (self._x,)

    def _prefill_run(self, args: tuple, T: int, n: int, sets: abc.Sequence[int] | None = None) -> None:
        """(the drafter's records of the rows before the chunk first; the chunk's carry after decode steps; the Engram's
        rows a keyword of the run, its window after the chunk)"""
        self._inject()
        mtp = self.mtp if self._follows else None
        if mtp is not None:
            mtp.before_prefill()
        if self.engram is not None:
            x, rows, ids = args
            self.prefill.run(x, self.position, T, engram=rows)
            self.stale()
            self._etail = self.engram.window(self._etail, ids)
        else:
            super()._prefill_run(args, T, n, sets)
        if mtp is not None:
            mtp.after_prefill(n)

    def _prefill_group(self, args: list[tuple | Future], group: list[tuple[int, int]]) -> None:
        """(the drafter's records of the rows before the chunks first, as ``_prefill_run``'s; the Engram's rows of each
        chunk; its window after the chunks)"""
        self._inject()
        mtp = self.mtp if self._follows else None
        if mtp is not None:
            mtp.before_prefill()

        def part(a: tuple | Future, k: int) -> object:  # (a chunk's input k, or its Future)
            if not isinstance(a, Future):
                return a[k]
            out: Future = Future()
            a.add_done_callback(lambda f: out.set_exception(f.exception()) if f.exception() is not None else
                                out.set_result(f.result()[k]))
            return out

        chunks = [(part(a, 0), n, T) for a, (T, n) in zip(args, group, strict=True)]
        if self.engram is None:
            self.prefill.run_group(chunks, self.position)
        else:
            self.prefill.run_group(chunks, self.position, engram=[part(a, 1) for a in args])
        self.stale()
        if mtp is not None:
            mtp.after_prefill(group[-1][1], sum(n for _, n in group))
        if self.engram is not None:
            for a in args:
                ids = (a.result() if isinstance(a, Future) else a)[2]
                self._etail = self.engram.window(self._etail, ids)

    def draft(self, token: int, n: int) -> list[int]:
        """The MTP drafter's guesses of up to n tokens after ``token`` (``MtpDrafting.draft``)."""
        return self.mtp.draft(token, n)

    def _mtp(self, token: int, k: int, penalties: Penalties) -> list[int]:
        return self.draft(token, k) if self.flash is None else self.flash.block(token, k)

    def _mtp_offer(self, n: int) -> tuple[float, ...] | None:
        """(the MTP drafter's guesses: a shared step runs those it has room for - the rows of the others are written
        again as a rejected draft's -, each kept as often as its chain's probability says, ``_kappa``)"""
        return None if self.flash is not None else tuple(c * self._kappa(d) for d, c in enumerate(self._chains[:n]))

    def _sibling(self) -> list[int] | None:
        return self.flash.sibling if self.flash is not None else None

    def _verify(self, tokens: list[int], mtp: bool) -> np.ndarray | Screened:
        """(a step of drafts, or a drafter's round, commits no GDN state: ``_kept`` accepts its kept tokens, which the
        next step replays, ``QwenOverlay.accept``; a sibling in the last slot, after the round's token: ``QwenOverlay.step``'s
        branch)"""
        sibling = self._sibling()
        if sibling is not None:
            return self.steps(  # ty: ignore[invalid-explicit-return]  # (with logits: not None)
                [*tokens, *sibling], commit=False, branch=(len(self.carry), len(sibling)))
        if self._rounds is not None and not self._rounds.mine():
            return self._shared(tokens)
        self._round = None
        return self.steps(  # ty: ignore[invalid-explicit-return]  # (with logits: not None)
            tokens, commit=len(tokens) == 1 and not mtp)

    def _shared(self, tokens: list[int]) -> np.ndarray | Screened:
        """(several lanes) A round's step in a dispatch with the other lanes' (``OverlayModel._joined``): the tokens'
        M-RoPE rows first (text from ``rope_next``); it commits no GDN state (``_kept`` accepts its kept tokens)."""
        p, n = self.position, len(tokens)
        if p + n <= self.capacity:
            self.overlay.ropes[self.seq][p:p + n] = self.rope_next + np.arange(n)[:, None]
        out = self._joined(tokens)
        self.rope_next += self._round.n
        return out

    def _tapped(self, S: int) -> tuple:
        """(a drafter: the residuals before the LM head of the step's rows, which its rows continue from)"""
        return (self.overlay.hiddens(S),) if self.mtp is not None else ()

    def _took(self, tokens: list[int], taken: tuple) -> None:
        if taken:
            self._hid = taken[0]

    def _kept(self, p: int, tokens: list[int], m: int, mtp: bool, won: int = 0) -> None:
        """(a drafter's round: its kept drafts' rows pending, the token's ran with the drafts, a kept sibling branch's from its
        slots, the carry's not: injected after the step that kept it; another lazy step: its kept tokens' rows pending)"""
        if self._round is not None:  # (several lanes: a shared step, which committed nothing)
            self.overlay.accept(m, self.seq)
            self.position = p + m
            self.rope_next -= len(tokens) - m
            if self.mtp is not None and self._follows:  # (a round whose drafter step did not run: as one without)
                if mtp and self.mtp.ran:
                    self.mtp.kept(p, tokens, m)
                else:
                    self.mtp.follow(m, self._x)
            return
        if len(tokens) == 1 and not mtp:  # (a committed step: its row pending, ``steps``)
            return
        fd = self.flash
        L = len(self._sibling() or ())
        S = len(tokens) + L
        if fd is not None:
            fd.sibling = None
            fd.siblings_won += won > 0
        self.overlay.accept(m)
        self.position = p + m
        self.rope_next -= S - m
        if self.engram is not None:  # (the Engram's window after the kept tokens)
            self._etail = self.engram.window(self._etail_step, tokens[:m])
        if fd is not None:
            fd.kept(p, m, won, S, L)
        elif mtp:
            self.mtp.kept(p, tokens, m)
        elif self._follows:
            self.mtp.follow(m, self._x)


class Qwen(Model):
    """A qwen35 model from a GGUF file (Qwen3.5 / 3.6 / 3.8, MiniCPM-V 4.7's language model; Qwen4, ``qwen4exp``: one
    sequence, its DFlash2 drafter or its MTP block, ``NpuQwen``): the architecture,
    tokenizer and chat template from its metadata. Opening the file allocates the weight image's buffer and packs it in
    a thread (``WeightBuffer``) while the tokenizer and the designs load. ``mmproj``: the vision encoder's file (images
    in prompts), by its projector: Qwen3-VL's for Qwen3.5 / 3.6 / 3.8 (``models.qwen3vl.npu.NpuVision``;
    ``image_min_tokens`` / ``image_max_tokens``: an image's merged tokens, default 8 .. 4096), MiniCPM-V's for its
    language model (``models.minicpmv.npu.NpuVision``; ``max_slices``: an image's slices at most, default the file's);
    ``spec_type``, ``draft_model``: the drafter (``spec_options.drafter_type``): auto, the model's DFlash2 drafter
    (``model_config.qwen_dflash_of``; not with images) where its file exists, a dense model's has an MTP block (the
    drafter's head) and its design runs steps of 8 tokens (every tile format's GEMV at 8 slots: ``overlay.slots_of``) or
    it is Qwen4 (its design of 8 slots for the drafter's block: ``NpuQwen``; on prose its MTP block is faster), or it is
    a dense model's PARO checkpoint (its design of 4 slots, the drafter's head on the screened head's plane, its taps as
    plain copies: ``image.QwenImage``'s ``dflash``), else its MTP block, else its MTP file (``drafter_file``); none (the
    image leaves the MTP block out); draft-mtp, draft-dflash: that one, which must exist (DFlash2: a dense model's or
    Qwen4's, the other MoE models' images have no drafter head); ``draft_model``: that file. ``readout``: open
    any file as a readout model (``readouts.readout_model``: its prompts' rows alone, no LM head on the NPU; MOSS-Image's
    text encoder from a chat model's file). ``moe_slots``: an MoE model's experts per layer in the weight image
    (``artlite.moe.pool``; 0 or the layers' count: all), the others packed from the file when a token routes to them;
    one sequence (a drafter's steps read the union of their tokens' experts, an MTP block's in a pool of its own:
    ``draft``). None, as llama.cpp's ``--fit``: all of them where the free memory holds them with the session's other
    memory (``FIT_*``, its drafter's among it) at ``FIT_CONTEXT`` positions (the image packed from the opening on, as
    any model's), else the most that it holds at the capacity of the ``load`` (the image packed from there)."""

    name = "Qwen3.5"
    reasoning = QWEN_MARKERS[:2]
    thought_first = True
    markers = QWEN_MARKERS  # (Qwen3.5 / 3.6 / 3.8's user-defined tokens, Qwen4's control tokens: the text keeps them)
    turn, user_turn = "<|im_start|>", "<|im_start|>user"
    projectors = minicpmv_npu.PROJECTORS + qwen3vl_npu.PROJECTORS
    _image_prompt: Callable[..., Sequence] | None = None  # (``vision``'s: how its images go into a prompt)

    @property
    def thinks(self) -> bool:
        """Whether the chat template (``chat_template``, else the file's) has a thinking mode (``closes_thought``)."""
        template = self.chat_template or self.gguf.meta.get(TEMPLATE_KEY)
        return template is None or not closes_thought(str(template))

    def _eight(self) -> bool:
        """Whether the model's design runs steps of 8 tokens with a drafter (``drafts_eight``)."""
        if self._eight_ is None:
            self._eight_ = drafts_eight(self.gguf, self.cfg)
        return self._eight_

    _eight_: bool | None = None

    def __init__(self, path: str, *, mmproj: str | None = None, max_slices: int | None = None,
                 image_min_tokens: int | None = None, image_max_tokens: int | None = None, spec_type: str = "auto",
                 draft_model: str | None = None, readout: bool = False, moe_slots: int | None = None):
        self.gguf = open_weights(path)
        self.cfg = QwenConfig.from_gguf(self.gguf)
        self.generates = not (readout or readout_model(self.gguf.meta, self.gguf.arch))
        # (a readout model drafts nothing: its prompts only)
        self.minicpmv = self.cfg.rope_section_order == "zyxt"
        if self.cfg.hc:
            self.name = "Qwen4"
        elif self.minicpmv:
            self.name = "MiniCPM-V 4.7"
        E = self.cfg.n_experts
        fit = moe_slots is None and self.cfg.moe and self.generates  # (--moe-slots not given: fitted to the free
        # memory, where a pool may run)
        moe_slots = 0 if moe_slots is None or (E and moe_slots == E) else moe_slots
        if moe_slots and not 0 < moe_slots < E:
            raise ValueError(f"{path}: --moe-slots of 1 .. {E} (its MoE layers' experts)"
                             if E else f"{path}: --moe-slots is an MoE model's (no experts)")
        kind = (drafter_type(spec_type, draft_model, ("draft-mtp", "draft-dflash"), self.name) if self.generates
                else "none")
        if kind == "draft-dflash" and mmproj is not None:
            raise ValueError(f"{mmproj}: images in prompts go without a DFlash2 drafter (its taps have no M-RoPE positions)")
        if kind == "draft-dflash" and self.cfg.moe and not self.cfg.hc:
            raise ValueError(f"{path}: a DFlash2 drafter drafts for a dense model or Qwen4, not for this MoE model "
                             "(its image has no drafter head): --spec-type draft-mtp drafts with its MTP drafter")
        self.paro = bool(self.gguf.paro_bits)  # (a PARO checkpoint: no MTP tensors)
        wide = wide_tiles(self.gguf, self.cfg) if kind == "draft-dflash" or kind == "auto" and qwen_dflash_of(path) \
            else []
        if kind == "draft-dflash" and wide:
            raise ValueError(f"{path}: tiles of more than 16 rows ({', '.join(wide)}), which the DFlash2 drafter's "
                             "design of 8 slots does not take: --spec-type draft-mtp drafts with its MTP block")
        self.dflash = (draft_model or qwen_dflash_of(path) if kind == "draft-dflash" else
                       qwen_dflash_of(path) if kind == "auto" and mmproj is None and not wide
                       and (self.cfg.hc or not self.cfg.moe and (self.paro or self.cfg.nextn_layers and self._eight()))
                       else None)
        if kind == "draft-dflash" and self.dflash is None:
            raise ValueError(f"{path}: no DFlash2 drafter (a <repository>-DFlash2-GGUF of Q4_K_M, or the model's "
                             "MTP/dflash-*-Q4_K_M.gguf) in the models directory")
        # (the MTP drafter, ``NpuQwen``'s: "" the file's own block, else its ``drafter_file``; a file; None)
        self.mtp = None if self.dflash is not None or kind == "none" else draft_model or ""
        # (a readout model's image: no LM head, its half regions unpaired; ``qwen35.image``; a drafter's design of 8
        # slots pages every format, the head screened whatever the file's count of them: ``eight``)

        def lay_out(eight: bool, pool: int = moe_slots) -> QwenImage:
            return app_image(self.gguf, self.cfg, mtp=self.mtp == "", dflash=self.dflash, eight=eight, pool=pool,
                             generates=self.generates)

        eight = (self.mtp is not None or self.dflash is not None) and self._eight()
        image = lay_out(eight)
        if self.mtp == "" and image.mtp_layer < 0 and not drafter_file(path, self.cfg, image):
            if kind == "draft-mtp":
                raise ValueError(f"{path}: no MTP drafter (no MTP block in the file, no mtp-*.gguf beside it)")
            self.mtp = None
            if eight and self.dflash is None:  # (no drafter: the design its formats choose)
                image = lay_out(False)
        if self.generates and not image.screen and not image.eight and self._eight():
            # (a head that screens on a design of 8 slots alone, which then runs without a drafter too: a file of more
            # formats than a design of 4 screens, unsloth's dense Qwen3.5 / 3.6 with their GDN alpha and beta F32; its
            # S 1 a few percent slower there, the head 60% fewer bytes)
            wide = lay_out(True)
            image = wide if wide.screen else image
        self.fitted = False  # (the experts' slots chosen by the free memory: ``load``)
        # (a resident image that ``load`` fits to its capacity, and its layout of C slots)
        self._fit: tuple[QwenImage, Callable[[int], QwenImage]] | None = None
        free = portable.available_memory() if fit else None
        draft = self._draft_image() if free is not None else None
        if free is not None and image.nbytes + (draft.nbytes if draft else 0) + self._need(FIT_CONTEXT) > free:
            self._fit = image, functools.partial(lay_out, image.eight)
        self.weights: WeightBuffer | None = WeightBuffer(image) if self._fit is None else None
        self.tokenizer = BpeTokenizer(self.gguf, preserved=self.markers)
        self.eos_token_ids = self.cfg.eos_token_ids
        self._videos = Videos()  # (``video_sequence``'s last videos)
        if mmproj is not None:
            clip = ClipConfig.from_gguf(open_mmproj(mmproj))
            if clip.projection_dim != self.cfg.hidden_size:
                raise ValueError(f"{mmproj}: embeddings of {clip.projection_dim}, the language model's "
                                 f"{self.cfg.hidden_size}")
            if clip.projector in minicpmv_npu.PROJECTORS:
                if not self.minicpmv:
                    raise ValueError(f"{path}: MiniCPM-V's mmproj file goes with MiniCPM-V 4.7's language model")
                self.vision = minicpmv_npu.NpuVision(mmproj, max_slices=max_slices)
                self._image_prompt = minicpmv_host.image_prompt
            elif clip.projector in qwen3vl_npu.PROJECTORS:
                if self.minicpmv:
                    raise ValueError(f"{path}: Qwen3-VL's mmproj file goes with Qwen3.5 / 3.6 / 3.8, not MiniCPM-V")
                self.vision = qwen3vl_npu.NpuVision(mmproj, min_tokens=image_min_tokens, max_tokens=image_max_tokens)
                self._image_prompt = qwen3vl_host.image_prompt
            else:
                raise NotImplementedError(f"{mmproj}: projector {clip.projector!r} (supported: "
                                          f"{', '.join(self.projectors)})")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def chat_text(self, messages: list[dict[str, object]], *, think: bool = False,
                  tools: list[dict[str, object]] | None = None, preserve: bool = False,
                  variables: dict[str, object] | None = None) -> str:
        think, preserve, variables = switches(variables, think=think, preserve=preserve)
        return chat_prompt(self.gguf, messages, enable_thinking=think, tools=tools, preserve_thinking=preserve,
                           template=self.chat_template, **variables)

    @property
    def capabilities(self) -> Capabilities:
        """(Qwen3-VL's towers take videos)"""
        return dataclasses.replace(super().capabilities, video=isinstance(self.vision, qwen3vl_npu.NpuVision))

    def chat_ids(self, text: str, messages: list[dict[str, object]]) -> list[int] | Sequence:
        parts = message_parts(messages)
        videos = [p["video"] for p in parts if p.get("type") == "video"]
        if not videos:
            return self.image_ids(text, messages, self._image_prompt)
        if not self.capabilities.video:
            raise ValueError(f"{self.name}: videos need Qwen3-VL's vision encoder (an mmproj file)")
        images = [p["image"] for p in parts if p.get("type") == "image"]
        try:
            return splice_media(text, {qwen3vl_host.IMAGE_PAD: [self.vision.sequence(im) for im in images],
                                       qwen3vl_host.VIDEO: [self.video_sequence(v) for v in videos]},
                                self.tokenizer.encode)
        finally:
            self.vision_ran()

    def media_tokens(self, data: bytes, kind: str) -> Sequence:
        """A media file as a decision prompt reads it where its text has ``MEDIA_MARKER`` (llama.cpp's mtmd): an image
        (``image_tokens``) or a video (``video_sequence``: no markers around it)."""
        if kind == "image":
            return self.image_tokens(data)
        if kind != "video" or not self.capabilities.video:
            raise ValueError(f"{self.name}: {kind} needs an mmproj with its encoder")
        try:
            return self.video_sequence(data)
        finally:
            self.vision_ran()

    def video_sequence(self, src: str | bytes) -> Sequence:
        """A video (a file or its bytes) as the language model's tokens (``models.qwen3vl.host``: its frames' pairs
        through the vision encoder); the last ones are kept (``Videos``)."""
        data = video.read(src)
        return self._videos.get(hashlib.sha256(data).digest(), lambda: self._read_video(data))

    def _read_video(self, data: bytes) -> Sequence:
        """(``video_sequence`` of a file's bytes, not kept)"""
        info = video.probe(data)
        # (vllm-d3's frames as stored, its runner's; a chat's as shown: llama-server's)
        d3 = self.gguf.meta.get(f"{self.gguf.arch}.decision.type") == "vllm-d3"
        w, h = (info.width, info.height) if d3 else info.shown
        plan = qwen3vl_host.video_plan(info.n_frames, info.fps, w, h, d3=d3)
        grid = qwen3vl_host.Grid(plan.grid.gh, plan.grid.gw)  # (each pair at an image's M-RoPE positions)
        with video.Frames(data, info, plan.indices, (plan.width, plan.height)) as frames:
            pairs = [grid.sequence(e) for e in self.vision.pairs(frames)]
        return video_sequence(pairs, plan.stamps()[:len(pairs)], self.tokenizer.encode)

    def sampling(self, *, think: bool = False) -> Sampling:
        """The file's sampling (general.sampling.*), else the model card's."""
        card = MINICPMV_SAMPLING if self.minicpmv else THINK_SAMPLING if think else PLAIN_SAMPLING
        return Sampling.of_file(self.cfg.sampling, **card)

    def _own(self) -> bool:
        """Whether the file's own MTP block drafts for a model of several sequences (where a drafter is asked for: a
        DFlash2 drafter's place too)."""
        return bool(self.cfg.nextn_layers) and (self.mtp == "" or self.dflash is not None)

    @property
    def parallel(self) -> bool:
        """(a dense chat model without hyper-connections: ``overlay.runs_eight``)"""
        return self.generates and self.cfg.causal and runs_eight(self.cfg)

    def _need(self, capacity: int) -> int:
        """Bytes a session of ``capacity`` positions holds besides the weight image (``FIT_*``), its drafter's among
        them (``FIT_DRAFTER``, a DFlash2 drafter's file; an MTP block's image apart: ``_draft_image``)."""
        fixed, per = FIT_DRAFTER["draft-dflash" if self.dflash else "draft-mtp"] if self.dflash or self.mtp is not None \
            else (0.0, 0.0)
        out = int(FIT_REST + (FIT_POSITION + per) * capacity + FIT_MARGIN + fixed)
        return out + (os.path.getsize(self.dflash) if self.dflash else 0)

    def _draft_image(self) -> QwenImage | None:
        """The MTP drafter's weight image where it drafts from a buffer of its own (``draft.DraftImage``: every expert
        resident, its head's rows, not their plane: ``QwenDraft``'s at most), else None."""
        path = None if self.mtp is None else self.mtp or drafter_file(self.gguf.path, self.cfg, None)
        if path is None:
            return None
        return draft_image(self.gguf if path == self.gguf.path else GGUFFile(path))

    def _fit_weights(self, capacity: int) -> None:
        """The weight image of a model whose resident image did not fit at ``FIT_CONTEXT`` (``_fit``): all experts where
        the free memory holds them with the session's ``capacity``, its drafter's (an MTP block's image of as many
        slots) and a pool's prefill groups' copies of their carried buffers (``QwenPrefill.together``), else the most
        that it holds (``moe.pool``'s ``fit_slots``: at least a step's experts, each in a slot of its own)."""
        assert self._fit is not None  # (``load``'s)
        (image, lay_out), self._fit = self._fit, None
        free = portable.available_memory()
        taps = dflash_taps(self.dflash)
        groups = (GROUP_CHUNKS - 1) * (HcPrefill if self.cfg.hc else QwenPrefill).carried_bytes(
            self.cfg, taps=len(taps or ()), mtp=self.mtp is not None)
        draft = self._draft_image()
        slots = 8 if self.dflash or image.eight else 4  # (the design's: ``NpuQwen``'s)
        C = self.cfg.n_experts if free is None else \
            fit_slots(image, self._need(capacity) + groups, free, slots * self.cfg.n_experts_used,
                      others=(draft,) if draft is not None else ())
        if C < self.cfg.n_experts:
            image = lay_out(C)
            self.fitted = True
        self.weights = WeightBuffer(image)

    def load(self, *, capacity: int, prefill: bool = True, sequences: int = 1) -> NpuQwen:
        """(``sequences``: ``NpuQwen``'s; several: the file's MTP block as the drafter where it has one and a drafter is
        asked for, a DFlash2 drafter's place too, else the MTP drafter asked for: an MTP file's, ``drafter_file``)"""
        if self._fit is not None:
            self._fit_weights(capacity)
        if sequences == 1:
            npu = self._npu = NpuQwen(self.gguf, capacity=capacity, prefill=prefill, weights=self.weights,
                                      drafter=self.mtp, dflash=self.dflash, readout=not self.generates)
            npu.fitted = self.fitted
            return npu
        if self.weights.image.pool:
            raise ValueError("--moe-slots runs one sequence (artlite-server -np 1)" if not self.fitted else
                             f"{self.weights.image.pool} of {self.cfg.n_experts} experts a layer fit the free memory, "
                             "which runs one sequence (artlite-server -np 1)")
        own = self._own()
        if self.dflash is not None:
            log.warning("%s with %d sequences %s (the DFlash2 drafter's records follow one sequence)", self.name,
                        sequences, "drafts with its MTP layer" if own else "runs without a drafter")
        weights = self.weights
        assert isinstance(weights.image, QwenImage)
        want = QwenImage(self.gguf, self.cfg, mtp=own, pairs=self.generates, eight=True)
        if (weights.image.mtp_layer, weights.image.screen, bool(weights.image.taps)) != (want.mtp_layer, want.screen, False):
            # (the image packed again: the MTP block where it drafts in the image, the head screened as the design of 8
            # slots pages every format, no DFlash2 drafter's taps)
            weights.wait()
            self.weights = weights = WeightBuffer(want)
        npu = self._npu = NpuQwen(self.gguf, capacity=capacity, prefill=prefill, weights=weights,
                                  drafter="" if own else self.mtp, readout=not self.generates, sequences=sequences)
        return npu
