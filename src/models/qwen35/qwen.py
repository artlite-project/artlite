"""Qwen3.5 / Qwen3.6 (GGUF architectures ``qwen35``: Gated DeltaNet and full-attention layers, and ``qwen35moe``: the
same with a mixture of experts as the FFN) on the NPU.

A dispatch runs up to 4 tokens (the 27B models: 8, ``overlay.slots_of``; an MoE model with a DFlash2 drafter: 8, its
rounds' blocks of 7 drafts) through every layer and the LM head on one
stream of the weights (``models.qwen35.overlay.QwenOverlay``): the projections on the main cores and their helpers
(the MMUL against exact-integer weight panels), the Gated DeltaNet steps (conv states and fp32 states in DDR) on the GDN cores,
the full attention and its KV cache on the attention cores. The host reads the tokens' embedding rows from the mapped
file and samples from the logits.

A prompt is token ids or a ``sequence.Sequence`` (token ids and embedding rows with M-RoPE positions: images, MiniCPM-V's
or Qwen3-VL's): each cache slot's position (``QwenOverlay.rope``) comes from it, the text after it from its ``next`` on.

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

Several sequences (``NpuQwen(sequences=N)``; a dense model whose formats run on the design of 8 slots,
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

import functools
import itertools
import logging
import os
import time
from collections import abc
from collections.abc import Callable, Iterator
from concurrent.futures import Future

import numpy as np

from artlite import portable
from artlite.decode.dflash.core import MAX_CHUNK, MAX_PADDING
from artlite.decode.dflash.overlay import DFlashOverlay, DSpineOverlay
from artlite.engram import Engram
from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_mmproj, open_weights
from artlite.model_config import ClipConfig, DFlashConfig, DSpineConfig, QwenConfig, qwen_dflash_of, qwen_mtp_of
from artlite.moe.pool import GROUP_CHUNKS, fit_slots
from artlite.overlay import WeightBuffer

from ..dflash import DFlashDrafting
from ..lanes import alone
from ..minicpmv import host as minicpmv_host
from ..minicpmv import npu as minicpmv_npu
from ..model import QWEN_MARKERS, Model
from ..npu_model import Checkpoint
from ..overlay_model import OverlayModel, Readout
from ..qwen3vl import host as qwen3vl_host
from ..qwen3vl import npu as qwen3vl_npu
from ..readouts import READOUT_VOCAB, readout_model
from ..sampling import Mask, Penalties, Probs, Sampling
from ..sequence import MEDIA, Sequence, embedding_rows, token_ids
from ..spec_options import drafter_type
from ..tokenizer import BpeTokenizer, chat_prompt
from .draft import HeadTable, QwenDraft, draft_formats, draft_gate_up, draft_image
from .drafting import MtpDrafting
from .image import QwenImage
from .overlay import QwenOverlay, runs_eight, slots_of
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
    return bool(dflash) and bool(DSpineConfig.of(GGUFFile(dflash))) and not cfg.moe and not getattr(gguf, "paro_bits", 0)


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
    LANE_SHARED = (*OverlayModel.LANE_SHARED, "gguf", "causal", "STEP_COST", "dflash", "flash")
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
                 drafter: str | None = "", dflash: str | None = None, readout: bool = False, sequences: int = 1,
                 prefetch: int = 0, io_threads: int = 0, prewarm: str | None = None, route_trace: str | None = None,
                 willneed: bool = False):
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
        sixteen = spine16(gguf, cfg, dflash) and sequences == 1 and weights.image.slots_k == 16
        mtp = (gguf if path == gguf.path else GGUFFile(path)) if path else None  # (the model's own file: its mapping)
        self.overlay = QwenOverlay(gguf, max_positions=capacity, weights=weights,
                                   formats=draft_formats(mtp) if mtp is not None else (),
                                   gu=draft_gate_up(mtp) if mtp is not None else frozenset(),
                                   drafts=mtp is not None or bool(dflash) or (own and bool(cfg.nextn_layers)),
                                   sequences=sequences, taps=taps or (),
                                   slots=16 if sixteen else 8 if dflash and cfg.moe else None,
                                   prefetch=prefetch, io_threads=io_threads, prewarm=prewarm,
                                   route_trace=route_trace, willneed=willneed)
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
        elif cfg.moe and self.overlay.SLOTS == 8:  # (35B-A3B's transactions at 1K on the design of 8 slots)
            self.STEP_COST = (1.0, 1.24, 1.50, 1.76, 2.0, 2.18, 2.37, 2.49)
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
        self._w_out = None if cfg.hc else self.overlay._f32("output_norm.weight")  # (hyper-connections: the head's mixer)
        self.position = 0
        self._open_lanes()

    def _load_drafters(self) -> None:
        """(a drafter in a separate file gives its pages back once its image is packed)"""
        if self.drafter is not None:
            self.drafter.load()
            self.drafter.gguf.release()
        if self.dflash is not None:
            self.dflash.load()
            self._mask = self._rows([self.dflash.cfg.mask_token])[0]

    def _prepare_steps(self) -> None:
        """(``prepare`` builds the steps' transactions; several sequences: their shared steps' now)"""
        if self.overlay.sequences > 1:
            self.overlay.prepare_joint()

    def _open_lanes(self) -> None:
        """(the MTP drafter's bookkeeping: a lane's own)"""
        super()._open_lanes()
        for lane in self.lanes[1:]:
            lane.mtp = MtpDrafting(lane) if self.mtp is not None else None

    @property
    def capacity(self) -> int:
        return self.overlay.max_positions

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

    def prepare(self, prompt_len: int) -> None:
        """(also the generation's step transactions at the positions after the prompt: the model's of 1 token with
        logits, and with drafts the rounds' of 1 .. DRAFTS + 1 tokens and the drafter's, 1.3 s on the 35B-A3B (a step
        of one: 0.5 s on Qwen4, which its first generated token would wait for); without ``prepare``, each is built at
        its first use)"""
        super().prepare(prompt_len)
        at = self.position + prompt_len
        for S in range(1, self.DRAFTS + 2 if self.lookup or self._follows else 2):
            self.overlay.prepare(S, position=at)
            for logits in (True, False) if self.drafter is not None and self.DRAFTS else ():
                self.drafter.prepare(S, logits=logits, position=at)
            if self.dflash is not None:
                self.dflash.prepare(S)
        if self.dflash is not None:
            self.dflash.dev.open()  # (its hardware context took the array: the model's code pages load again)
            self.dflash.prepare(0)
            self.stale()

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

    def _set_state(self, state: dict[str, object]) -> None:
        self.rope_next, self._etail = state["rope_next"], state["etail"]
        if self.flash is not None:
            self.flash.reset()
        if self.mtp is not None:
            self.mtp.set_state(state)

    def _rows(self, tokens: list[int] | Sequence) -> np.ndarray:
        """The tokens' embeddings (n, hidden) fp32 (``sequence.embedding_rows``)."""
        return embedding_rows(self.gguf, tokens, self.cfg.hidden_size)

    def _chunk_inputs(self, tokens: list[int] | Sequence, *, first: bool) -> tuple:
        """(and the Engram's: the chunk's rows and ids (``_engram``), after the sequence's window or, ``first`` False,
        the one after the chunk prepared before it; a first chunk's rows a Future: gathered while its first layer
        runs, ``HcPrefill.run``)"""
        if self.engram is None:
            return (self._rows(tokens),)
        before = self._etail if first else self._etail_ahead
        ids = self._engram_ids(tokens)
        k = self.engram.cfg.ngram - 1
        self._etail_ahead = (*before, *map(int, ids))[-k:] if k else ()
        rows = self._pool.submit(self.engram.embed, ids, before) if first else self.engram.embed(ids, before)
        return self._rows(tokens), rows, ids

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
            done = self.position - p  # (a prompt that ``progress`` stopped: the text after its last cached token)
            self.rope_next = (self.rope_next + seq.next if done == n else
                              int(self.overlay.rope[self.position - 1].max()) + 1 if done else self.rope_next)

    @alone
    def steps(self, tokens: list[int], *, logits: bool = True, commit: bool = True,
              branch: tuple[int, int] | None = None) -> np.ndarray | None:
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
            k = self.engram.cfg.ngram - 1
            self._etail_step = self._etail
            self._etail = (*self._etail, *map(int, ids))[-k:] if k else ()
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

    def _chunk_logits(self, token: int, n: int) -> np.ndarray:
        """(the LM head alone on the chunk's last output row)"""
        x = self.prefill.hidden(n - 1)
        return self._dispatch(lambda: self.overlay.logits_of(x))

    # ------------------------------------------------------------------
    # Drafts (``drafting``)
    # ------------------------------------------------------------------

    def _step_inputs(self, tokens: list[int] | Sequence) -> tuple:
        self._x = self._rows(tokens)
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
            k = self.engram.cfg.ngram - 1
            self._etail = (*self._etail, *map(int, ids))[-k:] if k else ()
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
            k = self.engram.cfg.ngram - 1
            for a in args:
                ids = (a.result() if isinstance(a, Future) else a)[2]
                self._etail = (*self._etail, *map(int, ids))[-k:] if k else ()

    def draft(self, token: int, n: int) -> list[int]:
        """The MTP drafter's guesses of up to n tokens after ``token`` (``MtpDrafting.draft``)."""
        return self.mtp.draft(token, n)

    def generate(self, logits: np.ndarray, max_tokens: int, sampling: Sampling, prompt: abc.Sequence[int] = (),
                 mask: Mask | None = None, probs: Probs | None = None, *, drafts: int | None = None) -> Iterator[int]:
        """(the drafter's table follows the prompt and each token: ``HeadTable.see``)"""
        see = self._table.see if self._follows else None
        if see is not None:
            see(token_ids(prompt))
        for token in super().generate(logits, max_tokens, sampling, prompt, mask, probs, drafts=drafts):
            if see is not None:
                see((token,))
            yield token

    def _mtp(self, token: int, k: int, penalties: Penalties) -> list[int]:
        return self.draft(token, k) if self.flash is None else self.flash.block(token, k)

    def _mtp_offer(self, n: int) -> tuple[float, ...] | None:
        """(the MTP drafter's guesses: a shared step runs those it has room for - the rows of the others are written
        again as a rejected draft's -, each kept as often as its chain's probability says, ``_kappa``)"""
        return None if self.flash is not None else tuple(c * self._kappa(d) for d, c in enumerate(self._chains[:n]))

    def _sibling(self) -> list[int] | None:
        return self.flash.sibling if self.flash is not None else None

    def _verify(self, tokens: list[int], mtp: bool) -> np.ndarray:
        """(a step of drafts, or a drafter's round, commits no GDN state: ``_kept`` accepts its kept tokens, which the
        next step replays, ``QwenOverlay.accept``; a sibling in the last slot, after the round's token: ``QwenOverlay.step``'s
        branch)"""
        sibling = self._sibling()
        if sibling is not None:
            return self.steps([*tokens, *sibling], commit=False, branch=(len(self.carry), len(sibling)))
        if self._rounds is not None and not self._rounds.mine():
            return self._shared(tokens)
        self._round = None
        return self.steps(tokens, commit=len(tokens) == 1 and not mtp)

    def _shared(self, tokens: list[int]) -> np.ndarray:
        """(several lanes) A round's step in a dispatch with the other lanes' (``OverlayModel._joined``): the tokens'
        M-RoPE rows first (text from ``rope_next``); it commits no GDN state (``_kept`` accepts its kept tokens)."""
        p, n = self.position, len(tokens)
        if p + n <= self.capacity:
            self.overlay._ropes[self.seq][p:p + n] = self.rope_next + np.arange(n)[:, None]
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
            k = self.engram.cfg.ngram - 1
            self._etail = (*self._etail_step, *tokens[:m])[-k:] if k else ()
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
    (``model_config.qwen_dflash_of``; not with images) where its file exists, the model's has an MTP block (the drafter's
    head) and its design runs steps of 8 tokens (every tile format's GEMV at 8 slots: ``overlay.slots_of``) or it is
    Qwen4 (its design of 8 slots for the drafter's block: ``NpuQwen``; on prose its MTP block is faster), or it is a PARO
    checkpoint (its design of 4 slots, the drafter's head on the screened head's plane, its taps as plain copies:
    ``image.QwenImage``'s ``dflash``), else its MTP block, else its MTP file (``drafter_file``); none (the image leaves the
    MTP block out); draft-mtp, draft-dflash: that one, which must exist; ``draft_model``: that file. ``readout``: open
    any file as a readout model (``readouts.readout_model``: its prompts' rows alone, no LM head on the NPU; MOSS-Image's
    text encoder from a chat model's file). ``moe_slots``: an MoE model's experts per layer in the weight image
    (``artlite.moe.pool``; 0 or the layers' count: all), the others packed from the file when a token routes to them;
    one sequence (a drafter's steps read the union of their tokens' experts, an MTP block's in a pool of its own:
    ``draft``). None, as llama.cpp's ``--fit``: all of them where the free memory holds them with the session's other
    memory (``FIT_*``, its drafter's among it) at ``FIT_CONTEXT`` positions (the image packed from the opening on, as
    any model's), else the most that it holds at the capacity of the ``load`` (the image packed from there)."""

    name = "Qwen3.5"
    thinks = True
    reasoning = QWEN_MARKERS[:2]
    thought_first = True
    markers = QWEN_MARKERS  # (Qwen3.5 / 3.6 / 3.8's user-defined tokens, Qwen4's control tokens: the text keeps them)
    turn, user_turn = "<|im_start|>", "<|im_start|>user"
    projectors = minicpmv_npu.PROJECTORS + qwen3vl_npu.PROJECTORS

    def _eight(self) -> bool:
        """Whether the model's design runs steps of 8 tokens with a drafter (``drafts_eight``)."""
        if self._eight_ is None:
            self._eight_ = drafts_eight(self.gguf, self.cfg)
        return self._eight_

    _eight_: bool | None = None

    def __init__(self, path: str, *, mmproj: str | None = None, max_slices: int | None = None,
                 image_min_tokens: int | None = None, image_max_tokens: int | None = None, spec_type: str = "auto",
                 draft_model: str | None = None, readout: bool = False, moe_slots: int | None = None,
                 moe_prefetch: int = 0, moe_io_threads: int = 0, moe_prewarm: str | None = None,
                 moe_route_trace: str | None = None, moe_willneed: bool = False):
        self.gguf = open_weights(path)
        self.cfg = QwenConfig.from_gguf(self.gguf)
        self.generates = not (readout or readout_model(self.gguf.meta, self.gguf.arch))
        # (a readout model drafts nothing: its prompts only)
        if self.cfg.hc:
            self.name = "Qwen4"
        E = self.cfg.n_experts
        fit = moe_slots is None and self.cfg.moe and self.generates  # (--moe-slots not given: fitted to the free
        # memory, where a pool may run)
        moe_slots = 0 if moe_slots is None or (E and moe_slots == E) else moe_slots
        if moe_slots and not 0 < moe_slots < E:
            raise ValueError(f"{path}: --moe-slots of 1 .. {E} (its MoE layers' experts)"
                             if E else f"{path}: --moe-slots is an MoE model's (no experts)")
        if moe_prefetch and not moe_slots:
            raise ValueError("--moe-prefetch runs with an expert pool (--moe-slots)")
        if moe_prefetch and not self.cfg.hc:
            raise ValueError("--moe-prefetch runs Qwen4's MoE layers (its router weights on the step's input x)")
        if moe_prefetch and fit:
            raise ValueError("--moe-prefetch runs with an explicit --moe-slots (the fitted pool has no prefetch slots)")
        if moe_prefetch and moe_slots + moe_prefetch >= E:
            raise ValueError(f"{path}: --moe-slots {moe_slots} + --moe-prefetch {moe_prefetch} must stay below "
                             f"the {E} experts")
        if moe_prewarm and not moe_slots:
            raise ValueError("--moe-prewarm runs with an expert pool (--moe-slots)")
        if moe_route_trace and not moe_slots:
            raise ValueError("--moe-route-trace runs with an expert pool (--moe-slots)")
        if moe_willneed and not moe_prefetch:
            raise ValueError("--moe-willneed runs with --moe-prefetch (the predicted experts)")
        self.moe_prefetch = moe_prefetch
        self.moe_io_threads = moe_io_threads
        self.moe_prewarm = moe_prewarm
        self.moe_route_trace = moe_route_trace
        self.moe_willneed = moe_willneed
        kind = (drafter_type(spec_type, draft_model, ("draft-mtp", "draft-dflash"), self.name) if self.generates
                else "none")
        if kind == "draft-dflash" and mmproj is not None:
            raise ValueError(f"{mmproj}: images in prompts go without a DFlash2 drafter (its taps have no M-RoPE positions)")
        self.paro = bool(getattr(self.gguf, "paro_bits", 0))  # (a PARO checkpoint, no MTP tensors: a DFlash2 drafter)
        wide = wide_tiles(self.gguf, self.cfg) if kind == "draft-dflash" or kind == "auto" and qwen_dflash_of(path) \
            else []
        if kind == "draft-dflash" and wide:
            raise ValueError(f"{path}: tiles of more than 16 rows ({', '.join(wide)}), which the DFlash2 drafter's "
                             "design of 8 slots does not take: --spec-type draft-mtp drafts with its MTP block")
        self.dflash = (draft_model or qwen_dflash_of(path) if kind == "draft-dflash" else
                       qwen_dflash_of(path) if kind == "auto" and mmproj is None and not wide
                       and (self.paro or self.cfg.hc or self.cfg.nextn_layers and self._eight()) else None)
        if kind == "draft-dflash" and self.dflash is None:
            raise ValueError(f"{path}: no DFlash2 drafter (a <repository>-DFlash2-GGUF of Q4_K_M, or the model's "
                             "MTP/dflash-*-Q4_K_M.gguf) in the models directory")
        # (the MTP drafter, ``NpuQwen``'s: "" the file's own block, else its ``drafter_file``; a file; None)
        self.mtp = None if self.dflash is not None or kind == "none" else draft_model or ""
        # (a readout model's image: no LM head, its half regions unpaired; ``qwen35.image``; a drafter's design of 8
        # slots pages every format, the head screened whatever the file's count of them: ``eight``)
        sixteen = spine16(self.gguf, self.cfg, self.dflash)  # (the design of 16 slots: ``NpuQwen``'s)

        def lay_out(eight: bool, pool: int = moe_slots + moe_prefetch if moe_slots else 0) -> QwenImage:
            if sixteen:
                return QwenImage(self.gguf, self.cfg, mtp=False, dflash=dflash_taps(self.dflash), sixteen=True)
            return QwenImage(self.gguf, self.cfg, mtp=self.mtp == "", vocab=None if self.generates else READOUT_VOCAB,
                             pairs=self.generates, dflash=dflash_taps(self.dflash), eight=eight, pool=pool)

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
        self.minicpmv = self.cfg.rope_section_order == "zyxt"
        if self.minicpmv:
            self.name = "MiniCPM-V 4.7"
        self._npu: NpuQwen | None = None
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

    def chat(self, messages: list[dict[str, object]], *, think: bool = False,
             tools: list[dict[str, object]] | None = None, preserve: bool = False,
             variables: dict[str, object] | None = None) -> list[int] | Sequence:
        text = chat_prompt(self.gguf, messages, enable_thinking=think, tools=tools, preserve_thinking=preserve,
                           template=self.chat_template, **(variables or {}))
        images = [p["image"] for m in messages if isinstance(m.get("content"), list) for p in m["content"]
                  if isinstance(p, dict) and p.get("type") == "image"]
        if not images:
            return self.tokenizer.encode(text)
        if self.vision is None:
            raise ValueError(f"{self.name}: images need its vision encoder (an mmproj file)")
        seq = self._image_prompt(text, images, self.tokenizer.encode, self.vision.sequence)
        self.vision_ran()
        return seq

    def sampling(self, *, think: bool = False) -> Sampling:
        """The file's sampling (general.sampling.*), else the model card's."""
        s = (MINICPMV_SAMPLING if self.minicpmv else THINK_SAMPLING if think else PLAIN_SAMPLING) | self.cfg.sampling
        return Sampling(temp=s["temp"], top_k=int(s["top_k"]), top_p=s["top_p"],
                        repeat_penalty=s.get("penalty_repeat", 1.0), repeat_last_n=int(s.get("penalty_last_n", 64)))

    def _own(self) -> bool:
        """Whether the file's own MTP block drafts for a model of several sequences (where a drafter is asked for: a
        DFlash2 drafter's place too)."""
        return bool(self.cfg.nextn_layers) and (self.mtp == "" or self.dflash is not None)

    @property
    def parallel(self) -> bool:  # type: ignore[override]
        """(a dense chat model whose tile formats, a screened LM head's plane among them, run on the design of 8 slots:
        ``overlay.runs_eight``)"""
        if not (self.generates and self.cfg.causal):
            return False
        return runs_eight(self.cfg, QwenImage(self.gguf, self.cfg, mtp=self._own()).formats())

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
            self._npu = NpuQwen(self.gguf, capacity=capacity, prefill=prefill, weights=self.weights, drafter=self.mtp,
                                dflash=self.dflash, readout=not self.generates, prefetch=self.moe_prefetch,
                                io_threads=self.moe_io_threads, prewarm=self.moe_prewarm,
                                route_trace=self.moe_route_trace, willneed=self.moe_willneed)
            self._npu.fitted = self.fitted
            return self._npu
        if self.weights.image.pool:
            raise ValueError("--moe-slots runs one sequence (artlite-server -np 1)" if not self.fitted else
                             f"{self.weights.image.pool} of {self.cfg.n_experts} experts a layer fit the free memory, "
                             "which runs one sequence (artlite-server -np 1)")
        own = self._own()
        if self.dflash is not None:
            log.warning("%s with %d sequences %s (the DFlash2 drafter's records follow one sequence)", self.name,
                        sequences, "drafts with its MTP layer" if own else "runs without a drafter")
        weights = self.weights
        want = QwenImage(self.gguf, self.cfg, mtp=own, pairs=self.generates, eight=True)
        if (weights.image.mtp_layer, weights.image.screen, bool(weights.image.taps)) != (want.mtp_layer, want.screen, False):
            # (the image packed again: the MTP block where it drafts in the image, the head screened as the design of 8
            # slots pages every format, no DFlash2 drafter's taps)
            weights.wait()
            self.weights = weights = WeightBuffer(want)
        self._npu = NpuQwen(self.gguf, capacity=capacity, prefill=prefill, weights=weights,
                            drafter="" if own else self.mtp, readout=not self.generates, sequences=sequences)
        return self._npu
