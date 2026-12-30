"""MOSS-Image's DiT on the NPU (``NpuDit``: the backend's ``transformer``): the DiT overlay (``artlite.dit``) runs a
step's whole forward, every branch's; the host lays out the tokens, writes the step's modulation into the weight
images' headers and reads the velocities.

Tokens (``Layout``): a sequence per branch and sample, [image h w | text L | padding to 64 tokens], the branches in the
order [negative, positive, the rest] (the call's [positive, negative, ...]), so that a block the negative branch skips
(its ``uncond_skip_layers``) runs on one range that ends at the layout's end (the call's second branch, whichever it is:
skip-layer guidance's in a step that reuses the guidance, ``cfg_reuse``). A GEMM writes whole strips (bands of 128
or 256 tokens) past its range's end, so where a range ends before the layout does (skip-layer guidance's third branch,
a qkv GEMM split for V^T's rows) every sequence takes a multiple of 256. The GEMMs run on all of a block's tokens at
once (each weight streamed once a step: D5), the attention per sequence, the qkv GEMM per range of at most
``VK_MAX`` tokens (the attention's B stream steps over V^T's heads by at most 2^20 words).

A block (``_block_ops``, the epilogues: ``artlite.dit.core``): qkv (the norm as C := r C + v, v = shift W^T; the heads'
norms, RoPE from the panels' rope k-tiles, K smoothing, Q / K panels, V^T, K's sums) -> the attention per sequence -> o
(x' = x + gate C into the residual rows in place, the next norm's statistics and panels x' (w (1 + scale))) -> up / gate
(the norm, SiTU into the down projection's panels) -> down in two K parts (fp32 C: the first into the residual's partial
plane, the second's residual epilogue with the next block's panels). A branch that skips a block keeps its rows; before
the next block it runs, a residual GEMM of zero weights and gate rewrites its panels with that block's factors
(``repanel``). Its strips past the branch's end rewrite the next branch's rows and panels as they are (that branch ran
the block before: the same factors).

Before the blocks the patch embedding (an fp32 residual GEMM of the latents' bf16 values as hi + lo panels and a bias
column, its residual the text refiner's rows: the joint sequences' start), after them the head (the final norm with the
head's modulation through the last panels' factors and v, fp32 C). The text refiner (``_refine``) runs once per prompt,
its rows kept by content: the projection (hi + lo panels of the text encoder's rows, K in two parts), two blocks with
biases (the norms' v, the residual GEMMs' bias), the attention per prompt.

A step's numbers (``_write_items``): the timestep's modulation in every block's headers (v = shift W^T from an M =
timesteps GEMM per block on the NPU, a run's timesteps at once: ``prepare``), the K smoothing's c per block and head
(the previous forward's mean key from the qkv epilogue's sums: exact for any c; zero at a run's start: ``begin``). A
forward's dispatches run while the host writes the headers the next one reads, and (the run's next timestep known)
the next step's headers of the dispatch before it, whose K sums it has read: only a single dispatch's headers wait.

The limits (``check_layout``; ``check_forward`` before a request runs): images of at most the largest preset's pixels
(``MAX_PIXELS``, 1680 x 2512: no larger image has run), forwards of at most ``T_MAX`` tokens (the largest that has run).
The official pipeline has neither; a forward split into several would lift the second.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import itertools
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import numpy as np

from artlite.dit import attn as A
from artlite.dit import design as D
from artlite.dit import gemm as G
from artlite.dit.device import DitDevice
from artlite.hf_model import HfModel
from artlite.lora import apply, merge
from artlite.operators import bfp16
from artlite.operators.design import ROWS
from artlite.overlay import Streamed, Transaction, Transactions, streamed
from artlite.vision.weights import Source, Wt, cat, computed, gguf_matrix, memory, pad_index

from .branch import Branch
from .lora import changes
from .modulation import Modulation, bf16
from .sizes import LATENT as LATENT_PX
from .sizes import PIXELS, RATIOS, fit_size

DIM, FFN, HEADS, LATENT, TEXT = 3072, 8192, 24, 128, 4096  # (MOSS-Image's: SFT and Base)
HD = A.HD
K1 = 4608  # (the down projection's and the text projection's first K part: 72 k-tiles)
XP = (DIM // D.KT + G.RK) * 1152  # (a band of the block's panels: its k-tiles, then the qkv GEMM's rope k-tiles)
OP = DIM // 8 * 144  # (a band of panels of DIM channels: O, the up / gate GEMM's A)
HP = FFN // 8 * 144  # (a band of the down projection's A)
PQ = 2 * HEADS * D.OCH  # (a band of the qkv GEMM's Q and K panels)
KE = 2 * LATENT + D.KT  # (the patch embedding's K: hi, lo, the bias k-tile)
NH = 4 * D.PASS  # (the head's N: its 128 channels padded to the core rows' passes)
VK_MAX = ((1 << 20) * 32 // (HD * 9) - 128) // 256 * 256  # (a qkv GEMM's tokens at most: ``Layout``)
BUDGET = 1.0  # (s: a dispatch's NPU work at most; the driver's hang detection takes 2 s)
SEQ, ALIGN = 64, 256
MAX_PIXELS = max(w * h for p in PIXELS for r in RATIOS for w, h in [fit_size(p, r)])  # (an image's: 1680 x 2512)
T_MAX = 49920  # (tokens of a forward: 2048² with skip-layer guidance's three branches; its longest dispatch 0.73 s)


@dataclass(frozen=True)
class Seq:
    """A sequence: its first token in the layout, image and text tokens, its tokens with the padding, its branch (the
    call's index; -1: a text refiner prompt) and sample."""

    t0: int
    hw: int
    text: int
    n: int
    branch: int = -1
    sample: int = 0

    @property
    def s(self) -> int:
        return self.hw + self.text

    @property
    def t1(self) -> int:
        return self.t0 + self.n


@dataclass(frozen=True)
class Layout:
    """A forward's tokens (module docstring): its sequences in order, per branch (the call's index) its tokens [t0,
    t1) and the blocks it skips; h x w image tokens a sequence (0: the text refiner's)."""

    seqs: tuple[Seq, ...]
    groups: tuple[tuple[int, int], ...]
    skips: tuple[frozenset[int], ...]
    h: int = 0
    w: int = 0

    @property
    def M(self) -> int:
        return self.seqs[-1].t1

    @staticmethod
    def make(h: int, w: int, lengths: Sequence[Sequence[int]], skips: Sequence[frozenset[int]], depth: int) -> Layout:
        """The layout of branches with text lengths ``lengths`` (per branch, per sample) skipping ``skips``."""
        nb = len(lengths)
        order = [1, 0, *range(2, nb)] if nb > 1 else [0]

        def build(align: int) -> Layout:
            seqs, groups, t = [], [(0, 0)] * nb, 0
            for b in order:
                t0 = t
                for k, L in enumerate(lengths[b]):
                    n = -(-(h * w + L) // align) * align
                    seqs.append(Seq(t, h * w, L, n, b, k))
                    t += n
                groups[b] = (t0, t)
            return Layout(tuple(seqs), tuple(groups), tuple(skips), h, w)
        lay = build(SEQ)
        if any(t1 != lay.M or t1 - t0 > VK_MAX for i in range(depth) for t0, t1 in lay.runs(i)):
            lay = build(ALIGN)
        return lay

    @staticmethod
    def text_layout(lengths: Sequence[int]) -> Layout:
        """The text refiner's: a sequence per prompt."""
        align = ALIGN if sum(-(-L // SEQ) * SEQ for L in lengths) > VK_MAX else SEQ
        seqs, t = [], 0
        for i, L in enumerate(lengths):
            seqs.append(Seq(t, 0, L, -(-L // align) * align, -1, i))
            t += seqs[-1].n
        return Layout(tuple(seqs), ((0, t),), (frozenset(),))

    def runs(self, layer: int) -> list[tuple[int, int]]:
        """The token ranges of the branches that run block ``layer`` (adjacent ones joined), in order."""
        out: list[tuple[int, int]] = []
        for b in sorted(range(len(self.groups)), key=lambda b: self.groups[b][0]):
            if layer in self.skips[b]:
                continue
            t0, t1 = self.groups[b]
            if out and out[-1][1] == t0:
                out[-1] = (out[-1][0], t1)
            else:
                out.append((t0, t1))
        return out

    def segments(self, t0: int, t1: int) -> list[tuple[int, int]]:
        """[t0, t1) in ranges of whole sequences of at most ``VK_MAX`` tokens (the qkv GEMMs')."""
        out: list[tuple[int, int]] = []
        for s in self.seqs:
            if t0 <= s.t0 < t1:
                if out and s.t1 - out[-1][0] <= VK_MAX:
                    out[-1] = (out[-1][0], s.t1)
                else:
                    out.append((s.t0, s.t1))
        return out

    def tokens(self) -> int:
        """The tokens the DDR images hold: the GEMMs' strips (at most 255 past a range) and the attention's queries
        (whole passes) past the last sequence."""
        return self.M + A.PASS_Q + ALIGN


@functools.lru_cache(maxsize=4)
def rope_rows(h: int, w: int, text: int, base: float = 10000.0) -> np.ndarray:
    """The official RoPE rows of a sequence (h w image tokens, then text): (h w + text, 128) [sin 64 | cos 64] as
    bf16 values (fp32), the official's fp32 phases (axes: 0, the text index or the text length, h and w centred)."""
    bands = np.float32(1) / np.power(np.float32(base), np.arange(HD // 8, dtype=np.float32) / np.float32(HD // 8))
    hh, ww = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    image = np.stack([np.zeros_like(hh), np.full_like(hh, text), hh - np.float32((h - 1) / 2),
                      ww - np.float32((w - 1) / 2)], -1).reshape(-1, 4)
    words = np.zeros((text, 4), np.float32)
    words[:, 1] = np.arange(text)
    phase = (np.concatenate([image, words])[:, :, None] * bands).astype(np.float32).astype(np.float64)
    out = bf16(np.concatenate([np.sin(phase), np.cos(phase)], 1).reshape(len(phase), -1).astype(np.float32))
    out.setflags(write=False)  # (kept)
    return out


def check_layout(lay: Layout) -> None:
    """ValueError for a forward the NPU does not run (module docstring): an image of more than ``MAX_PIXELS`` pixels,
    a forward of more than ``T_MAX`` tokens (then: how many images per forward fit)."""
    width, height = lay.w * LATENT_PX, lay.h * LATENT_PX
    if width * height > MAX_PIXELS:
        raise ValueError(f"{width}x{height}: at most {MAX_PIXELS} pixels (1680x2512, the largest preset) on the NPU")
    if lay.M <= T_MAX:
        return
    samples = 1 + max(s.sample for s in lay.seqs)
    per = max(sum(s.n for s in lay.seqs if s.sample == k) for k in range(samples))
    branches = f"{len(lay.groups)} branch{'es' * (len(lay.groups) > 1)}"
    fit = T_MAX // per
    raise ValueError(f"{width}x{height}, {samples} image{'s' * (samples > 1)} x {branches}: {lay.M} tokens in a step's "
                     f"forward, more than the {T_MAX} the NPU runs at once: " +
                     (f"at most {fit} image{'s' * (fit > 1)} at a time" if fit else
                      "too many even for one image (skip-layer guidance adds a third branch)"))


def check_forward(width: int, height: int, lengths: Sequence[Sequence[int]], skips: Sequence[frozenset[int]],
                  depth: int) -> None:
    """``check_layout`` of a forward of branches with text lengths ``lengths`` (per branch, per sample) skipping
    ``skips`` at ``width`` x ``height`` pixels."""
    check_layout(Layout.make(height // LATENT_PX, width // LATENT_PX, lengths, skips, depth))


@dataclass
class Prog:
    """A dispatch of a layout's program: its transaction, the K sums it writes (block, image, GEMM), the header items it
    reads (``NpuDit._write_items``: ("emb",), ("blk", i), ("rp", target), ("head",))."""

    tr: Transaction | Streamed
    reads: list[tuple[int, str, G.Gemm]]
    items: tuple[tuple, ...]


def _gemm_key(g: G.Gemm) -> str:
    return "c" + "_".join(str(getattr(g, f.name)) for f in fields(g))


class NpuDit:
    """MOSS-Image's DiT (a ``transformer/`` directory, or the pipeline's directory) on the NPU's DiT overlay
    (``npu``: a ``DitDevice``, default a new one): ``self(latents, timestep, branches)`` the velocities
    (``pipeline.Transformer``); ``begin(timesteps)`` a run's start (K smoothing from zero, the steps' v tables at
    once). ``loras``: LoRA files with their strengths, merged into the weights (``artlite.lora``)."""

    def __init__(self, path: str, *, loras: Sequence[tuple[str, float]] = ()) -> None:
        sub = os.path.join(path, "transformer")
        self.hf = hf = HfModel(sub if os.path.isdir(sub) else path)
        m, a = hf.meta, "moss_image."
        dims = tuple(int(m[a + k]) for k in ("embedding_length", "feed_forward_length", "attention.head_count",
                                            "latent_channels", "text_embedding_length"))
        if dims != (DIM, FFN, HEADS, LATENT, TEXT):
            raise NotImplementedError(f"{path}: a MOSS-Image DiT of (dim, ffn, heads, latent, text) {dims}: the NPU "
                                      f"runs {(DIM, FFN, HEADS, LATENT, TEXT)}")
        self.depth = int(m[a + "block_count"])
        self.base = float(m[a + "rope.freq_base"])
        self._loras = changes(hf, loras)
        self.mod = Modulation(hf, self._loras)
        self.npu = DitDevice()
        self._cmds: dict[str, dict] = {}
        self._acmds: dict[int, dict] = {}
        self._addr: dict[str, int] = {}
        self._shared: set[str] = set()  # (its images in the device's shared buffer, ``_bufs``)
        self._progs = Transactions()  # (layouts' programs, the text refiner's: given up where the device heap is full)
        self._vprogs: dict[int, list] = {}
        self._v: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._texts: collections.OrderedDict[bytes, np.ndarray] = collections.OrderedDict()
        self._inputs_key: tuple | None = None
        self._text_rows: list[tuple[int, int]] = []  # (xr0's bytes [a, b) that hold text rows; the others are zeros)
        self._rope_key: Layout | None = None
        self._lat_key: Layout | None = None
        self.c = np.zeros((self.depth, HEADS, HD), np.float32)  # (K smoothing: per block and head)
        self._cver = np.zeros(self.depth, np.int64)  # (c's version per block: its headers' freshness)
        self._hdr: dict[tuple, tuple] = {}  # (header item -> the (timestep, c version) its images hold)
        self._tsl: dict[float, dict] = {}  # (the header slots of the last timesteps that depend on them alone)
        self._run: list[float] = []  # (the run's timesteps: ``begin``)
        self._ctx: list[tuple[np.ndarray, bytes]] = []  # (the last contexts and their keys: ``texts``)
        self._load()

    # -- weights
    def _host(self, name: str) -> np.ndarray:
        """A tensor's fp32 values, the LoRAs' changes included."""
        w = self.hf.tensor(name).dequantize().astype(np.float32)
        return apply(w, self._loras[name]) if name in self._loras else w

    def vec(self, name: str) -> np.ndarray:
        return self._host(name).reshape(-1)

    def _mat(self, name: str) -> Wt:
        if name not in self._loras:
            return gguf_matrix(self.hf, name)
        t = self.hf.tensor(name)
        if t.qtype != "BF16":
            raise NotImplementedError(f"{name}: a LoRA on {t.qtype} weights (BF16 ones only)")
        w = merge(t.raw, self._loras[name], name)
        self.hf.release(name)
        return Wt.of(Source(f"lora:{name}", "BF16", *w.shape, w.view(np.uint8)))

    @staticmethod
    def gemms(m: int, *, text: bool = False) -> dict[str, G.Gemm]:
        """A block's GEMMs over m tokens (``text``: the refiner's, with biases)."""
        return {"qkv": G.Gemm(M=m, K=DIM, N=3 * DIM, out="qkv", hdr=True, norm=True),
                "o": G.Gemm(M=m, K=DIM, N=DIM, out="res", hdr=True, bias=text, planes=True),
                "ug": G.Gemm(M=m, K=DIM, N=2 * FFN, out="situ", hdr=True, norm=True),
                "d1": G.Gemm(M=m, K=K1, N=DIM, f32=True, planes=True, xpitch=HP),
                "d2": G.Gemm(M=m, K=FFN - K1, N=DIM, out="res", f32=True, hdr=True, bias=text, planes=True,
                             part=True, xpitch=HP, ypitch=XP)}

    @staticmethod
    def ends(m: int) -> dict[str, G.Gemm]:
        """The GEMMs before and after the blocks over m tokens: the patch embedding, a repanel, the head, the text
        projection's K parts."""
        return {"emb": G.Gemm(M=m, K=KE, N=DIM, out="res", f32=True, hdr=True, planes=True, ypitch=XP),
                "rp": G.Gemm(M=m, K=D.KT, N=DIM, out="res", hdr=True, planes=True, ypitch=XP),
                "head": G.Gemm(M=m, K=DIM, N=NH, f32=True, hdr=True, norm=True, xpitch=XP),
                "tp1": G.Gemm(M=m, K=K1, N=DIM, f32=True, planes=True, xpitch=HP),
                "tp2": G.Gemm(M=m, K=2 * TEXT - K1, N=DIM, out="res", f32=True, hdr=True, bias=True, planes=True,
                              part=True, xpitch=HP, ypitch=XP)}

    def _load(self) -> None:
        npu, vec = self.npu, self.vec
        sh, tsh, ends = self.gemms(128), self.gemms(128, text=True), self.ends(128)
        self.w: list[dict[str, list[int]]] = []
        self.norm1, self.norm2, self.qn, self.kn = [], [], [], []
        # (the blocks' weight images in one buffer: a dispatch of several blocks reads one, where an XRT command lists
        # at most 5 buffers, ``artlite.backend``)
        npu.alloc_group({f"b{i}.{k}_{r}": g.w_bytes() for i in range(self.depth) for k, g in sh.items()
                         for r in range(ROWS)})
        for i in range(self.depth):
            for name in self._loras:  # (read ahead: the merge reads through the mapping)
                if name.startswith(f"blk.{i + 1}."):
                    self.hf.willneed(name)
            self.w.append({k: npu.weights(f"b{i}.{k}", sh[k], x)
                           for k, x in self.block_mats(f"blk.{i}").items()})
            for lst, n in ((self.norm1, "norm1"), (self.norm2, "norm2"), (self.qn, "q_norm"), (self.kn, "k_norm")):
                lst.append(vec(f"blk.{i}.{n}.weight"))
        self.norm1, self.norm2, self.qn, self.kn = (np.stack(x) for x in (self.norm1, self.norm2, self.qn, self.kn))
        em = self.end_mats()
        self.we = npu.weights("emb", ends["emb"], em["emb"])
        npu.headers("emb", ends["emb"], gate=np.ones(DIM, np.float32))
        self.wh_host = self._host("final_linear_video.weight")  # (LATENT, DIM: the head's v on the host)
        self.wh = npu.weights("head", ends["head"], em["head"])
        self.final = vec("final_norm_video.weight")
        self.wrp: dict[int, list[int]] = {}
        # (the text refiner: its headers are constants)
        self.wt = {"tp1": npu.weights("tproj1", ends["tp1"], em["tp1"]),
                   "tp2": npu.weights("tproj2", ends["tp2"], em["tp2"])}
        self.tblocks: list[dict[str, list[int]]] = []
        nblk = sum(1 for n in self.hf.tensor_info if n.startswith("text_embedder.blocks.") and n.endswith("qkv.weight"))
        for j in range(nblk):
            self.tblocks.append({k: npu.weights(f"t{j}.{k}", tsh[k], x)
                                 for k, x in self.block_mats(f"text_embedder.blocks.{j}").items()})
        for j in range(nblk):
            p = f"text_embedder.blocks.{j}"
            npu.qkv_headers(f"t{j}.qkv", tsh["qkv"], q_norm=vec(f"{p}.q_norm.weight"), k_norm=vec(f"{p}.k_norm.weight"),
                            v=vec(f"{p}.qkv.bias"))
            ones = np.ones(DIM, np.float32)
            npu.headers(f"t{j}.o", tsh["o"], bias=vec(f"{p}.proj.bias"), gate=ones, fac=vec(f"{p}.norm2.weight"))
            npu.headers(f"t{j}.ug", tsh["ug"], v=np.concatenate([vec(f"{p}.ffn_up.bias"), vec(f"{p}.ffn_gate.bias")]))
            nxt = vec(f"text_embedder.blocks.{j + 1}.norm1.weight") if j + 1 < nblk else ones
            npu.headers(f"t{j}.d2", tsh["d2"], bias=vec(f"{p}.ffn_down.bias"), gate=ones, fac=nxt)
        npu.headers("tproj2", ends["tp2"], bias=vec("text_embedder.proj.bias"), gate=np.ones(DIM, np.float32),
                    fac=vec("text_embedder.blocks.0.norm1.weight"))
        self._loras = {}  # (merged; the time conditioning keeps its own)

    def block_mats(self, p: str) -> dict[str, Wt]:
        """A block's GEMMs' weights (``gemms``: W's rows their output channels) of its tensors ``p``.* (``blk.<i>``,
        or a refiner block's ``text_embedder.blocks.<j>``)."""
        mat = self._mat
        if p.startswith("blk."):
            down = mat(f"{p}.proj.ffn_down.weight")
            return {"qkv": cat([mat(f"{p}.proj.{x}.weight") for x in "qkv"]), "o": mat(f"{p}.proj.o.weight"),
                    "ug": mat(f"{p}.proj.ffn_up_gate.weight"), "d1": down[:, :K1], "d2": down[:, K1:]}
        down = mat(f"{p}.ffn_down.weight")
        return {"qkv": mat(f"{p}.qkv.weight"), "o": mat(f"{p}.proj.weight"),
                "ug": cat([mat(f"{p}.ffn_up.weight"), mat(f"{p}.ffn_gate.weight")]), "d1": down[:, :K1],
                "d2": down[:, K1:]}

    def end_mats(self) -> dict[str, Wt]:
        """The weights of ``ends``' GEMMs: the patch embedding [W | W | the bias's hi and lo, each first in a block of
        8], the head's rows padded, the text projection's [W | W] (hi + lo) in its K parts."""
        mat = self._mat
        b = self.vec("video_embedder.bias")
        bc = np.zeros((DIM, D.KT), np.float32)
        bc[:, 0] = b  # (packed as its bfp16 hi)
        bc[:, 8] = b - bfp16.values(np.pad(b[:, None], ((0, 0), (0, 7))))[:, 0]
        we, tp = mat("video_embedder.weight"), mat("text_embedder.proj.weight")
        tpw = cat([tp, tp], 1)
        return {"emb": cat([we, we, computed("moss_image.video_embedder.bias", bc)], 1),
                "head": mat("final_linear_video.weight").take_rows(pad_index(NH, LATENT)),
                "tp1": tpw[:, :K1], "tp2": tpw[:, K1:]}

    def _repanel(self, target: int) -> list[int]:
        """The weight image of a repanel before block ``target`` (``depth``: the head): zeros, its headers per step."""
        if target not in self.wrp:
            g = self.ends(128)["rp"]
            self.wrp[target] = self.npu.weights(f"rp{target}", g, memory(np.zeros((DIM, D.KT), np.float32),
                                                                         "moss_image.zeros"))
        return self.wrp[target]

    # -- DDR images
    def _buf(self, name: str, nbytes: int, *, shared: bool = False) -> int:
        """An image of at least nbytes, its own (a larger one frees the old) or (``shared``) in the device's shared
        buffer (``_bufs``); a moved image drops the transactions built on it and the inputs written in the images."""
        if shared:
            self.npu.shared("dit", {name: nbytes})
            self._shared.add(name)
        else:
            self.npu.alloc(name, nbytes, own=True)
        a = self.npu.address(name)
        if self._addr.get(name, a) != a:
            self._progs.clear()
            self._vprogs.clear()
            self._inputs_key = self._rope_key = self._lat_key = None
        self._addr[name] = a
        return a

    def _bufs(self, lay: Layout, p: str = "") -> dict[str, int]:
        """A layout's activations (``p``: the text refiner's prefix): in the device's shared buffer (the VAE decoder's
        tensors use it between runs: ``ImageStore.shared``, ``__call__``'s claim), but for the zeros, asked for at once
        (a buffer that grows moves them all), and V^T: the k-th qkv GEMM of a block writes image ``vt<k>``, of its own,
        as large as any block's k-th needs (all taken here, before an op addresses one: an image that grows moves)."""
        T = lay.tokens()
        rbs = DIM // D.PASS * D.OCH * 2
        tail = D.BANDS * 1152
        sizes = {"xr": (T // 8 + 2) * rbs, "p1": T // 16 * XP + tail, "p2": T // 16 * OP + tail,
                 "h": T // 16 * HP + tail, "qk": T // 16 * PQ, "o": T // 16 * OP + tail}
        if p:
            sizes["x"] = T // 16 * HP + tail
        else:
            sizes.update(xr0=(T // 8 + 2) * rbs, emb=T // 16 * KE * 18 + tail, vel=(T // 8 + 2) * NH // D.PASS * D.OCH)
        names = {k: "emb_x" if k == "emb" else p + k for k in sizes}
        self.npu.shared("dit", {names[k]: n for k, n in sizes.items()})
        out = {k: self._buf(names[k], n, shared=True) for k, n in sizes.items()}
        if not p:
            out["zero"] = self._buf("zero", T // 16 * 1152 + tail)
        vt: list[int] = []  # (V^T's bytes by the GEMM's place in its block)
        for runs in {((0, lay.M),)} if p else {tuple(lay.runs(i)) for i in range(self.depth)}:
            gemms = [self.gemms(s1 - s0)["qkv"] for t0, t1 in runs for s0, s1 in lay.segments(t0, t1)]
            vt = [max(a, b) for a, b in itertools.zip_longest(vt, [g.vt_bytes(g.vt_keys()) for g in gemms],
                                                              fillvalue=0)]
        for k, n in enumerate(vt):
            out[f"vt{k}"] = self._buf(f"{p}vt{k}", n)
        return out

    def _cmd(self, g: G.Gemm) -> dict:
        k = _gemm_key(g)
        if k not in self._cmds:
            self._cmds[k] = self.npu.commands(k, g)
        return self._cmds[k]

    def _acmd(self, a: A.Attn) -> dict:
        if a.S not in self._acmds:
            self._acmds[a.S] = self.npu.attn_commands(f"a{a.S}", a)
        return self._acmds[a.S]

    # -- programs
    def _block_ops(self, lay: Layout, b: dict[str, int], w: dict[str, list[int]], *, layer: int = 0,
                   text: bool = False) -> list[tuple]:
        """Block ``layer``'s ops on the layout's runs (``text``: the refiner's, on all tokens; ``b``: ``_bufs``'):
        (kind, GEMM or attention, addresses; the qkv GEMMs' K sums ``ks`` None: the program assigns them)."""
        rbs = DIM // D.PASS * D.OCH * 2
        ops = []
        k = 0  # (the block's qkv GEMMs so far)
        for t0, t1 in (lay.runs(layer) if not text else [(0, lay.M)]):
            for s0, s1 in lay.segments(t0, t1):
                g = self.gemms(s1 - s0, text=text)["qkv"]
                vt, k = b[f"vt{k}"], k + 1
                ops.append(self._op(g, x=b["p1"] + s0 // 16 * XP, w=w["qkv"], y=b["qk"] + s0 // 16 * PQ, vt=vt,
                                    vk=g.vt_keys(), ks=None, st=b["xr"] + s0 // 8 * rbs, st_rbs=rbs, fence=True))
                for s in lay.seqs:
                    if s0 <= s.t0 < s1:
                        a = A.Attn(S=s.s, H=HEADS, pitch=PQ, vk=g.vt_keys())
                        q = b["qk"] + s.t0 // 16 * PQ
                        ops.append(("attn", a, {"q": q, "k": q + HEADS * D.OCH, "vt": vt + (s.t0 - s0) // 8 * 144,
                                                "o": b["o"] + s.t0 // 16 * OP, "cmd": self._acmd(a)}))
            gs = self.gemms(t1 - t0, text=text)
            xr, bd = b["xr"] + t0 // 8 * rbs, t0 // 16
            ops += [self._op(gs["o"], x=b["o"] + bd * OP, w=w["o"], y=xr, res=xr, yp=b["p2"] + bd * OP, fence=True),
                    self._op(gs["ug"], x=b["p2"] + bd * OP, w=w["ug"], y=b["h"] + bd * HP, st=xr, st_rbs=rbs,
                             fence=True),
                    self._op(gs["d1"], x=b["h"] + bd * HP, w=w["d1"], y=xr + DIM // D.PASS * D.OCH, fence=True),
                    self._op(gs["d2"], x=b["h"] + bd * HP + K1 * 18, w=w["d2"], y=xr, res=xr, yp=b["p1"] + bd * XP,
                             fence_res=True)]
        return ops

    def _op(self, g: G.Gemm, **kw: int | list[int] | None) -> tuple:
        """A GEMM's op: ("gemm", the GEMM, its ``issue`` addresses with its commands')."""
        return "gemm", g, kw | {"cmd": self._cmd(g)}

    @staticmethod
    def estimate(op: tuple) -> float:
        """An op's NPU seconds (S2's and S3's rates at the DiT's shapes, a GEMM's ramp)."""
        kind, obj, _ = op
        if kind == "attn":
            return 6e-10 * obj.S * obj.S * obj.H / HEADS + 2e-4
        per = {(DIM, 3 * DIM): 1.2e-6, (DIM, DIM): 0.6e-6, (DIM, 2 * FFN): 2.1e-6, (K1, DIM): 1.0e-6,
               (FFN - K1, DIM): 0.7e-6}.get((obj.K, obj.N), 0.5e-6)
        return per * obj.tokens + 5e-4

    def _program(self, lay: Layout) -> list[Prog]:
        """The layout's dispatches (``Prog``), built at their first use and kept (``overlay.Transactions``)."""
        b = self._bufs(lay)  # (the shared buffer may have moved since: then every program is built again)
        if lay in self._progs:
            return self._progs[lay]
        M, rbs = lay.M, DIM // D.PASS * D.OCH * 2
        e = self.ends(M)
        units: list[tuple[int | None, list[tuple], list[tuple]]] = [
            (None, [self._op(e["emb"], x=b["emb"], w=self.we, y=b["xr"], res=b["xr0"], yp=b["p1"], fence=True)],
             [("emb",)])]
        state = [0] * len(lay.groups)  # (per branch: the block whose factors its panels hold)
        for i in range(self.depth + 1):
            run = [g for g in range(len(lay.groups)) if i == self.depth or i not in lay.skips[g]]
            if not run:
                continue
            ops, items = [], []
            for g in sorted(run, key=lambda g: -lay.groups[g][0]):  # (the later ranges first: ``repanel``)
                if state[g] != i:
                    t0, t1 = lay.groups[g]
                    xr = b["xr"] + t0 // 8 * rbs
                    ops.append(self._op(self.ends(t1 - t0)["rp"], x=b["zero"], w=self._repanel(i), y=xr, res=xr,
                                        yp=b["p1"] + t0 // 16 * XP, fence=True))
                    if ("rp", i) not in items:
                        items.append(("rp", i))
                state[g] = i + 1
            if i < self.depth:
                ops += self._block_ops(lay, b, self.w[i], layer=i)
                items.append(("blk", i))
            else:
                ops.append(self._op(e["head"], x=b["p1"], w=self.wh, y=b["vel"], st=b["xr"], st_rbs=rbs, fence=True))
                items.append(("head",))
            units.append((i if i < self.depth else None, ops, items))
        # (dispatches of whole units, as many as the budget needs and at least two (each one's headers written while
        # the other runs: ``__call__``), of about equal time; the K sums of a dispatch's blocks in slots read after it,
        # the dispatches' slots alternating between two banks: the next dispatch runs while the host reads them)
        ut = [sum(self.estimate(op) for op in unit[1]) for unit in units]
        n = max(2, math.ceil(sum(ut) / BUDGET))
        while True:
            out, cur, t, done = [], [], 0.0, 0.0
            for unit, u in zip(units, ut, strict=True):
                if cur and (t + u > BUDGET or done + t + u / 2 > sum(ut) * (len(out) + 1) / n):
                    out.append(cur)
                    done += t
                    cur, t = [], 0.0
                cur.append(unit)
                t += u
            out.append(cur)
            if len(out) <= n:
                break
            n += 1
        ksb = max((op[1].ks_bytes() for _, ops, _ in units for op in ops if op[0] == "gemm" and op[1].out == G.Out.QKV),
                  default=0)
        progs = []
        for n, units_ in enumerate(out):
            gemms = [op[1] for _, ops, _ in units_ for op in ops if op[0] == "gemm"]
            d = self.npu.seq(nr=min((g.max_nr() for g in gemms), default=2))
            reads, slot = [], 0
            for layer, ops, _ in units_:
                for kind, obj, kw in ops:
                    if kind == "gemm" and obj.out == G.Out.QKV:
                        name = f"ks{n % 2}_{slot}"
                        kw["ks"] = self._buf(name, ksb)
                        reads.append((layer, name, obj))
                        slot += 1
                    if kind == "gemm":
                        d.gemm(obj, **kw)
                    else:
                        d.attn(obj, **kw)
            progs.append(Prog(d.transaction(), reads, tuple(it for _, _, items in units_ for it in items)))
        trs, heap = streamed([p.tr for p in progs])  # (a fixed heap without room for them: their words streamed)
        progs = [replace(p, tr=tr) for p, tr in zip(progs, trs, strict=True)]
        self._progs.keep(lay, progs, heap=heap)
        return progs

    # -- inputs
    def _write_inputs(self, lay: Layout, rows: list[list[np.ndarray]], key: tuple) -> None:
        """The layout's residual start (zeros, each sequence's text rows) and its RoPE k-tiles in the block's panels. Of
        the start only the row blocks of text are converted and written: with ``cfg_reuse`` the layout changes at every
        step, and all of its rows take 0.1-0.2 s at 1024 x 1024."""
        T = lay.tokens()
        if self._rope_key != lay:
            sc = np.zeros((T, HD), np.float32)
            for s in lay.seqs:
                sc[s.t0:s.t0 + s.s] = rope_rows(lay.h, lay.w, s.text, self.base)
            self._write_rope("p1", sc)
            self._rope_key = lay
        if self._inputs_key != key:
            v = self.npu.view("xr0")
            old = self._text_rows if self._inputs_key is not None else [(0, v.size)]
            self._inputs_key = None  # (until all is written: an exception between leaves no key of half the rows)
            for a, b in old:
                v[a:b] = 0
                self.npu.flush("xr0", a, b - a)
            self._text_rows = []
            rb = DIM // D.PASS * D.OCH * 2  # (the bytes of 8 tokens)
            for s in lay.seqs:
                r0 = (s.t0 + s.hw) // 8
                x = np.zeros((-(-(s.t0 + s.s) // 8) * 8 - 8 * r0, DIM), np.float32)
                x[s.t0 + s.hw - 8 * r0:][:s.text] = rows[s.branch][s.sample]
                self.npu.write("xr0", G.xplanes(x), r0 * rb)
                self._text_rows.append((r0 * rb, r0 * rb + len(x) // 8 * rb))
            self._inputs_key = key

    def _write_rope(self, name: str, sc: np.ndarray) -> None:
        """The rope k-tiles (``gemm.rope_pieces`` of the tokens' rows sc) after each band's K in ``name``'s panels."""
        v = self.npu.view(name)
        n = sc.shape[0] // 16
        v[:n * XP].reshape(n, XP)[:, DIM // D.KT * 1152:] = G.rope_pieces(sc).reshape(n, -1)
        self.npu.flush(name)

    def _write_latents(self, lay: Layout, lat: np.ndarray) -> None:
        """The patch embedding's A: each sequence's image tokens' latents (bf16) as [hi | lo] with 1 in the bias
        columns (written once per layout with the zeros of the other tokens: text, padding)."""
        v, band, hw = self.npu.view("emb_x"), KE * 18, lay.h * lay.w
        if self._lat_key != lay:
            v[:] = 0
            one = np.zeros((hw, D.KT), np.float32)
            one[:, [0, 8]] = 1
            for s in lay.seqs:
                G.pack_panels(one, v[s.t0 // 16 * band + 2 * LATENT // 8 * 144:], pitch=band)
            self.npu.flush("emb_x")
            self._lat_key = lay
        for s in lay.seqs:
            o = s.t0 // 16 * band
            G.pack_panels(lat[s.sample].reshape(LATENT, hw), v[o:], pitch=band, lo=True, channels_first=True, bf16=True)
            self.npu.flush("emb_x", o, -(-hw // 16) * band)

    # -- the step's numbers
    def begin(self, timesteps: Sequence[float]) -> None:
        """A run's start: K smoothing from c = 0 (each forward then moves c to its keys' mean) and the timesteps'
        numbers prepared. The numbers of a run with other timesteps are given up whole (~4 MB each), not only its other
        timesteps': the host's matrix products round a timestep's last bits by the batch it is in, and a run's image
        depends on its options alone."""
        self.c[:] = 0
        self._cver += 1
        run = [float(np.float32(t)) for t in timesteps]
        if run != self._run:
            for held in (self._v, self._tsl, self._hdr):
                held.clear()
        self._run = run
        self.prepare(timesteps)

    def prepare(self, timesteps: Sequence[float]) -> None:
        """The modulation and the norms' v = shift W^T (per block: qkv's of shift_a, up / gate's of shift_f) of the
        timesteps, for the steps' headers: an M = timesteps GEMM per block (bf16 C, the shifts as hi + lo rows)."""
        ts = [np.float32(t) for t in dict.fromkeys(np.asarray(timesteps, np.float32).tolist())
              if np.float32(t) not in self._v]
        for i in range(0, len(ts), 64):
            self._prepare(ts[i:i + 64])

    def _prepare(self, ts: list[np.float32]) -> None:
        n = len(ts)
        blocks, head = self.mod(np.asarray(ts, np.float32))
        gq = G.Gemm(M=2 * n, K=DIM, N=3 * DIM, hdr=True)
        gu = G.Gemm(M=2 * n, K=DIM, N=2 * FFN, hdr=True)
        for name, row in (("vx_a", 0), ("vx_f", 3)):
            sh = blocks[:, row]
            x = np.zeros((gq.tokens, DIM), np.float32)
            x[:2 * n] = np.concatenate([sh, sh - bfp16.values(sh)])  # (the panels' values: hi, lo)
            self._buf(name, gq.x_bytes())
            self.npu.write(name, G.panels(x))
        if n not in self._vprogs:
            per = 8
            progs = []
            for l0 in range(0, self.depth, per):
                d = self.npu.seq(nr=min(gq.max_nr(), gu.max_nr()))
                outs = []
                for j, layer in enumerate(range(l0, min(l0 + per, self.depth))):
                    for kind, g, x in (("qkv", gq, "vx_a"), ("ug", gu, "vx_f")):
                        y = self._buf(f"vy{j}{kind}", g.y_bytes())
                        d.gemm(g, x=self.npu.address(x), w=self.w[layer][kind], y=y, cmd=self._cmd(g))
                        outs.append((layer, kind, f"vy{j}{kind}", g))
                progs.append((d.transaction(), outs))
            self._vprogs[n] = progs
        sq, su = self.gemms(128)["qkv"], self.gemms(128)["ug"]
        perm = {"qkv": np.concatenate([sq.weight_rows(r) for r in range(ROWS)]),
                "ug": np.concatenate([su.weight_rows(r) for r in range(ROWS)])}
        vq = np.zeros((n, self.depth, 3 * DIM), np.float32)
        vu = np.zeros((n, self.depth, 2 * FFN), np.float32)
        for tr, outs in self._vprogs[n]:
            self.npu.run(tr)
            for layer, kind, name, g in outs:
                y = G.from_xrows(self.npu.read(name, g.tokens // 8 * g.rbs), g.tokens, g.N)
                v = y[:n] + y[n:2 * n]
                (vq if kind == "qkv" else vu)[:, layer, perm[kind]] = v
        for k, t in enumerate(ts):  # (copies: a view would keep the whole batch's arrays)
            self._v[float(t)] = (blocks[k].copy(), head[k].copy(), vq[k].copy(), vu[k].copy())

    def _tslots(self, t: float) -> dict:
        """The header slots of timestep t that depend on it alone (every block's at once; the last two kept)."""
        if t not in self._tsl:
            blk, head, vq, vu = self._v[t]
            _, ca, ga, _, cf, gf = blk
            sh, ends = self.gemms(128), self.ends(128)
            fac = np.concatenate([self.norm1 * (1 + ca), (self.final * (1 + head[1]))[None]])  # (the norms after each
            vh = np.zeros(NH, np.float32)  # block, the head's last)
            vh[:LATENT] = self.wh_host @ head[0]
            while len(self._tsl) >= 2:
                del self._tsl[next(iter(self._tsl))]
            self._tsl[t] = {"o": G.header_slots(sh["o"], gate=ga, fac=self.norm2 * (1 + cf)),
                            "ug": G.header_slots(sh["ug"], v=vu), "d2": G.header_slots(sh["d2"], gate=gf, fac=fac[1:]),
                            "emb": G.header_slots(ends["emb"], gate=np.ones(DIM, np.float32), fac=fac[0]),
                            "head": G.header_slots(ends["head"], v=vh), "fac": fac, "vq": vq}
        return self._tsl[t]

    def _version(self, item: tuple, t: float) -> tuple:
        return (t, int(self._cver[item[1]])) if item[0] == "blk" else (t,)

    def _write_items(self, items: Sequence[tuple], t: float) -> None:
        """The headers of timestep t of the items whose images hold another's (``Prog.items``): a block's modulation
        (v, gates, the next norms' factors) and K smoothing's c, the patch embedding's and a repanel's factors, the
        head's v."""
        items = [it for it in items if self._hdr.get(it) != self._version(it, t)]
        if not items:
            return
        npu, sh, ends, sl = self.npu, self.gemms(128), self.ends(128), self._tslots(t)
        blocks = [it[1] for it in items if it[0] == "blk"]
        if blocks:
            qkv = G.qkv_slots(sh["qkv"], q_norm=self.qn[blocks], k_norm=self.kn[blocks], c=self.c[blocks],
                              v=sl["vq"][blocks])
        for it in items:
            if it[0] == "blk":
                i = it[1]
                npu.write_headers(f"b{i}.qkv", sh["qkv"], qkv[blocks.index(i)])
                for k in ("o", "ug", "d2"):
                    npu.write_headers(f"b{i}.{k}", sh[k], sl[k][i])
            elif it[0] == "rp":
                npu.write_headers(f"rp{it[1]}", ends["rp"], G.header_slots(ends["rp"], fac=sl["fac"][it[1]]))
            else:
                npu.write_headers(it[0], ends[it[0]], sl[it[0]])
            self._hdr[it] = self._version(it, t)

    def _following(self, t: float) -> float | None:
        """The run's timestep after t (``begin``), if its numbers are prepared."""
        try:
            nxt = self._run[self._run.index(t) + 1]
        except (ValueError, IndexError):
            return None
        return nxt if nxt in self._v else None

    def _sums(self, reads: list[tuple[int, str, G.Gemm]]) -> None:
        """K smoothing's c of the blocks of a dispatch's K sums: c += their keys' mean (``begin``: 0)."""
        sums: dict[int, list] = {}
        for layer, name, g in reads:
            self.npu.fetch_lines(name, g.ks_lines())
            acc = sums.setdefault(layer, [0.0, 0])
            acc[0] = acc[0] + g.ksums(self.npu.view(name))
            acc[1] += g.tokens
        for layer, (s, n) in sums.items():
            self.c[layer] = (s / n + self.c[layer]).astype(np.float32)
            self._cver[layer] += 1

    # -- the text refiner
    def _refine(self, contexts: list[np.ndarray]) -> list[np.ndarray]:
        """The text refiner's rows (L, DIM) (bf16 values) of each prompt's text encoder rows (L, TEXT)."""
        lay = Layout.text_layout([len(c) for c in contexts])
        key = ("text", lay)
        b = self._bufs(lay, "t")
        if key not in self._progs:
            e = self.ends(lay.M)
            ops = [self._op(e["tp1"], x=b["x"], w=self.wt["tp1"], y=b["xr"] + DIM // D.PASS * D.OCH, fence=True),
                   self._op(e["tp2"], x=b["x"] + K1 * 18, w=self.wt["tp2"], y=b["xr"], res=b["xr"], yp=b["p1"],
                            fence_res=True)]
            for w in self.tblocks:
                ops += self._block_ops(lay, b, w, text=True)
            gemms = [op[1] for op in ops if op[0] == "gemm"]
            d = self.npu.seq(nr=min(g.max_nr() for g in gemms))
            for kind, obj, kw in ops:
                if kind == "gemm" and obj.out == G.Out.QKV:  # (K sums no one reads)
                    kw["ks"] = self._buf("tks", max(o.ks_bytes() for o in gemms if o.out == G.Out.QKV))
                (d.gemm if kind == "gemm" else d.attn)(obj, **kw)
            tr = d.transaction()
            self._progs.keep(key, tr, heap=isinstance(tr, Transaction))
        T = lay.tokens()
        sc = np.zeros((T, HD), np.float32)
        tx = self.npu.view("tx")
        tx[:T // 16 * HP] = 0
        for s, c in zip(lay.seqs, contexts, strict=True):
            G.pack_panels(c, tx[s.t0 // 16 * HP:], pitch=HP, lo=True, bf16=True)
            sc[s.t0:s.t0 + s.text] = rope_rows(0, 0, s.text, self.base)
        self.npu.flush("tx", 0, T // 16 * HP)
        self._write_rope("tp1", sc)
        self.npu.view("txr")[:] = 0
        self.npu.flush("txr")
        self.npu.run(self._progs[key])
        rows = G.from_xrows(G.plane(self.npu.read("txr", lay.M // 8 * DIM // D.PASS * D.OCH * 2), DIM, 0), lay.M,
                            DIM)
        return [rows[s.t0:s.t0 + s.text].copy() for s in lay.seqs]

    def texts(self, branches: Sequence[Branch]) -> tuple[list[list[np.ndarray]], tuple]:
        """Each branch's samples' refined text rows (cached by the text encoder rows' bytes; arrays of the run's calls
        before: by identity), and their keys."""
        ctx = [c for br in branches for c in br.contexts]
        held = {id(c): k for c, k in self._ctx}
        if any(id(c) not in held for c in ctx):
            self._ctx = [(c, hashlib.blake2b(np.ascontiguousarray(c, np.float32).data, digest_size=16).digest())
                         for c in ctx]
            held = {id(c): k for c, k in self._ctx}
        flat = [held[id(c)] for c in ctx]
        keys, i = [], 0
        for br in branches:
            keys.append(list(flat[i:i + len(br.contexts)]))
            i += len(br.contexts)
        todo = {}
        for br, ks in zip(branches, keys, strict=True):
            for c, k in zip(br.contexts, ks, strict=True):
                if k not in self._texts:
                    todo[k] = np.asarray(c, np.float32)
        if todo:
            for k, r in zip(todo, self._refine(list(todo.values())), strict=True):
                self._texts[k] = r
        for ks in keys:
            for k in ks:
                self._texts.move_to_end(k)
        while len(self._texts) > 32:
            self._texts.popitem(last=False)
        return [[self._texts[k] for k in ks] for ks in keys], tuple(tuple(ks) for ks in keys)

    # -- the forward
    def __call__(self, latents: np.ndarray, timestep: np.float32, branches: Sequence[Branch]) -> list[np.ndarray]:
        if self.npu.claim("dit"):  # (another owner's bytes in the shared buffer: its images zeros again, as allocated:
            # a range's GEMM reads rows past every row the forward writes, its K sums count them; the inputs written)
            for name in self._shared:
                self.npu.view(name)[:] = 0
                self.npu.flush(name)
            self._inputs_key = self._rope_key = self._lat_key = None
        lat = np.asarray(latents, np.float32)
        nb, _, h, w = lat.shape
        t = float(np.float32(timestep))
        if t not in self._v:
            self.prepare([t])
        rows, keys = self.texts(branches)
        lay = Layout.make(h, w, [[len(r) for r in rs] for rs in rows], [br.skip for br in branches], self.depth)
        check_layout(lay)
        progs = self._program(lay)
        self._write_inputs(lay, rows, (lay, keys))
        self._write_latents(lay, lat)
        # (each dispatch's headers written while the one before it runs, the next step's while the one after it runs:
        # only the next step's headers of the last dispatch wait for the next forward)
        nxt = self._following(t)
        self._write_items(progs[0].items, t)
        self.npu.submit(progs[0].tr)
        try:
            for d, pr in enumerate(progs):
                if d + 1 < len(progs):
                    self._write_items(progs[d + 1].items, t)
                if d and nxt is not None:
                    self._write_items(progs[d - 1].items, nxt)
                self.npu.wait()
                if d + 1 < len(progs):
                    self.npu.submit(progs[d + 1].tr)
                self._sums(pr.reads)
        except BaseException:
            self.npu.settle()
            raise
        # (the head's 128 channels: the first of each row block's chunks)
        rb = lay.M // 8
        nc = NH // D.PASS
        self.npu.fetch_lines("vel", (np.arange(rb, dtype=np.int64)[:, None] * nc * D.OCH
                                     + np.arange(0, D.OCH, 64)).ravel())
        raw = np.ascontiguousarray(self.npu.view("vel")[:rb * nc * D.OCH].reshape(rb, nc, D.OCH)[:, 0])
        vel = G.from_xrows(raw, lay.M, LATENT)
        out = [np.zeros((nb, LATENT, h, w), np.float32) for _ in branches]
        for s in lay.seqs:
            out[s.branch][s.sample] = vel[s.t0:s.t0 + s.hw].T.reshape(LATENT, h, w)
        return out


__all__ = ["Layout", "NpuDit", "Prog", "Seq", "check_forward", "check_layout", "rope_rows"]
