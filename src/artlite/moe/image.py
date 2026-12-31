"""An MoE layer's regions in a weight image (``decode.image.TileImage``), as a mixin of the model's image class
(``MoeImage``), and the image of an attention model with such layers (``AttentionMoeImage``: Flint, MiniCPM5). Per MoE
layer:

- "moe_in" (normed by the layer's FFN norm): "sgu", the shared expert's gate / up rows (``decode.image.gate_up_rows``);
  "router", the router's rows of the column's experts (``decode.route.column_experts``; the F32 or BF16 ``ffn_gate_inp``
  as BFP16 planes, ``decode.image.Block``: per expert its hi and lo rows, whose outputs the decode adds: the logits'
  order of llama.cpp's fp32 up to ~3e-5 of a weight); with a gated shared expert "sgate", its gate row
  (``ffn_gate_inp_shexp``: its hi and lo planes) in every column. The router's tensors are packed times w / bf16(w), w
  the FFN norm's weights (``scaled_planes``): the decode's norm multiplies x by bf16 weights
  (``decode.protocol.norm_objects``), the logits need w's fp32 (with the bf16 weights alone they are 8e-4 of their
  largest off, against 1.3e-5);
- "sdown": the shared expert's down, rows hidden / 8 c .., its K (Fs) as row groups of kc / Fs per tile row
  (``decode.image.group_rows``; one chunk at Fs = kc: plain tiles);
- the experts as slab regions (``TileImage.slabs``; half k = 2 e + h of expert e: its outputs h F / 2 .. of the expert's
  F = ``expert_ffn``): "exp_gu", the half's gate / up rows (``gate_up_rows`` over the 3-D ``ffn_gate_exps`` /
  ``ffn_up_exps``: expert e's rows e F ..), then "exp_down", the down's rows (all hidden of them) over the half's K
  (F / 2 columns, h F / 2 .., of ``ffn_down_exps``' rows e hidden ..) as row groups of kc / (F / 2) (4 for F 512).
  Expert e's two halves are one run of the image (``Region.col_stride`` apart: half 2 e + 1 right after half 2 e):
  a decode column streams a whole expert, or one half of one. PARO experts (``decode.rotated``): between them
  "exp_rot", the half's rotation object (groups 2 h, 2 h + 1 of the downs' shared rotation: the half's h rotated in
  the core before its down).
"""

from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
from ml_dtypes import bfloat16

from ..decode import phases as mp
from ..decode.image import NormedImage, TileImage, column_rows, f32_planes, gate_up_rows, group_rows
from ..decode.route import column_experts, quads
from ..formats import GU_WINDOW
from ..gguf_model import QTensor
from ..operators.design import COLS

if TYPE_CHECKING:  # (what the mixin is mixed into, for the type checker alone)
    _Image = TileImage
else:
    _Image = object


class MoeImage(_Image):
    """An image's MoE layers (``_moe``) and their router planes at pack time (``scaled_planes``); a mixin of
    ``TileImage`` whose ``cfg`` has ``hidden_size``, ``n_experts``, ``expert_ffn`` and ``shared_ffn``."""

    if TYPE_CHECKING:  # (a ``decode.rotated.RotatedImage``'s, which a PARO image is)
        def rot_slab(self, L: int, tensor: str, halves: int) -> None: ...

    @cached_property
    def _planes(self) -> set[str]:
        """The tensors that blocks read as BFP16 planes, whatever their type (``scaled_planes`` at pack time)."""
        return set()

    def qtype(self, name: str) -> str:
        """(a tensor of ``_planes``: F32, as ``scaled_planes`` packs it)"""
        return "F32" if name in self._planes else super().qtype(name)

    def _moe(self, layer: int, *, gated: bool) -> None:
        """An MoE layer's regions (module docstring); gated: the shared expert's sigmoid gate row ("sgate")."""
        cfg, b = self.cfg, f"blk.{layer}."
        H, E, F, Fs, KC = cfg.hidden_size, cfg.n_experts, cfg.expert_ffn, cfg.shared_ffn, self.kc
        if E % 32 or E > 256 or not F or F % 128 or KC % (F // 2) or not Fs or Fs % (64 * COLS) or KC % Fs:
            raise NotImplementedError(f"{self.gguf.path}: {E} experts of {F} and a shared expert of {Fs}: this code takes "
                                      f"experts in multiples of 32 up to 256, their FFN in multiples of 128 with half of "
                                      f"it dividing {KC}, and a shared FFN in multiples of {64 * COLS} that divides {KC}")
        if quads(E) and b + "exp_probs_b.bias" not in self.gguf:
            raise NotImplementedError(f"{self.gguf.path}: {E} experts without a selection bias: this code takes 256 of them")
        planes = (b + "ffn_gate_inp.weight", *((b + "ffn_gate_inp_shexp.weight",) if gated else ()))  # (rows 0 .. E)
        self._planes.update(planes)
        self._add(layer, "moe_in", [self._gate_up(b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight", name="sgu"),
                                    ("router", planes, f32_planes(column_experts(E))),
                                    *([("sgate", planes, f32_planes(np.full((COLS, 1), E)))] if gated else [])], H)
        R = self.R[self.fmt(b + "ffn_down_shexp.weight")]
        self._add(layer, "sdown", [("sdown", (b + "ffn_down_shexp.weight",), group_rows(column_rows(H), R, KC // Fs))],
                  Fs, G=KC // Fs)
        gu, down = (b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight"), b + "ffn_down_exps.weight"
        rows = self._slab_rows("gu", *(self.R[f] for f in dict.fromkeys(map(self.fmt, gu))))
        self._add_slab(layer, "exp_gu", [("gu", gu, rows)], H)
        if self.__dict__.get("paro"):  # (PARO experts: a half's groups of the downs' rotation before its down tiles; a
            # rotated image's plain experts: the identity, ``qwen35.image``'s ``rotated``)
            self.rot_slab(layer, "" if self.__dict__.get("identity") else down, 2 * E)
        self.view(down, F // 512)  # (a row of the view: a half's K)
        self._add_slab(layer, "exp_down", [("down", (down,), self._slab_rows("down", self.R[self.fmt(down)]))], F // 2,
                       G=2 * KC // F)

    def _slab_rows(self, name: str, R: int, R2: int = 0) -> np.ndarray:
        """(2 E, n) the rows of the expert halves' "gu" or "down" block of R-row tiles (module docstring; R2: the up's, of
        another format: a half's outputs one group)."""
        cache = self.__dict__.setdefault("_expert_rows", {})  # (every layer's slab blocks share them)
        if (name, R, R2) not in cache:
            cfg = self.cfg
            H, E, F = cfg.hidden_size, cfg.n_experts, cfg.expert_ffn
            if name == "gu":
                rows = gate_up_rows(E * F, R, R2, cols=2 * E, run=F // 2 // GU_WINDOW)
            else:  # (rows of the view: half h of the file's row e H + o at 2 (e H + o) + h)
                k = np.arange(2 * E)[:, None]
                rows = group_rows(2 * (H * (k // 2) + np.arange(H)[None]) + k % 2, R, 2 * self.kc // F)
            cache[(name, R, R2)] = rows
        return cache[(name, R, R2)]

    def router_planes(self, layer: int) -> tuple[str, ...]:
        """An MoE layer's router tensors (``scaled_planes``)."""
        b = f"blk.{layer}."
        return tuple(t for t in (b + "ffn_gate_inp.weight", b + "ffn_gate_inp_shexp.weight") if t in self._planes)

    def scaled_planes(self, norm: str, tensors: tuple[str, ...]) -> list[str]:
        """Substitute F32 copies of ``tensors`` (matrices read as BFP16 planes, ``_planes``) times w / bf16(w), w the
        norm ``norm``'s weights ("": an input without a norm, only copies of those of another type) (``_own``, until the
        caller drops them): the names substituted."""
        ratio: Any = np.float32(1)
        if not norm:
            tensors = tuple(t for t in tensors if self.gguf.tensor_info[t][1] != "F32")
        elif tensors:
            w = self.gguf.tensor(norm).dequantize().reshape(-1)
            bw = w.astype(bfloat16).astype(np.float32)
            ratio = np.where(bw != 0, w / np.where(bw != 0, bw, 1), 1).astype(np.float32)
        for name in tensors:
            t = self.gguf.tensor(name)
            raw = (np.asarray(t.dequantize(), np.float32).reshape(t.rows, t.cols) * ratio).astype(np.float32)
            if pad := -t.cols % 256:  # (rows of no whole super-blocks: zeros past them)
                raw = np.pad(raw, ((0, 0), (0, pad)))
            self._own[name] = QTensor(name=name, qtype="F32", rows=t.rows, cols=t.cols + pad, raw=raw)
        return list(tensors)


NORMS = {"qkv": "attn_norm", "gate_up": "ffn_norm", "moe_in": "ffn_norm"}  # a layer's normed phases: their RMSNorm


class AttentionMoeImage(MoeImage, NormedImage):
    """The column-major image of a pre-norm attention model with MoE layers, its regions in the order of a decode step
    (``moe.overlay``): per layer "qkv" (its blocks: ``qkv_blocks``, the model's), "o" (rows hidden / 8 c .. of
    ``attn_output``), then a dense layer's "gate_up" and "down", or an MoE layer's "moe_in" and "sdown" (its shared expert
    ungated: ``MoeImage``); the experts' slabs after them. A normed phase's norm-weight objects (data region "<name>_norm")
    before its tiles: a decode step streams a column's weights between two attentions as one run. The model's
    ``__init__`` lays out the layers (``_layer``) and the LM head."""

    def qkv_blocks(self, L: int) -> list[tuple]:
        """The blocks of layer L's qkv phase (``TileImage._add``'s parts)."""
        raise NotImplementedError

    def norms(self, L: int, name: str) -> tuple[str, None]:
        """(w1, None) tensor names of a normed phase: plain inputs (pre-norm residual updates)."""
        return "output_norm.weight" if L < 0 else f"blk.{L}.{NORMS[name]}.weight", None

    def _layer(self, L: int) -> None:
        cfg, b = self.cfg, f"blk.{L}."
        H, I = cfg.hidden_size, cfg.intermediate_size
        self._norm(L, "qkv")
        self._add(L, "qkv", self.qkv_blocks(L), H)
        self._add(L, "o", [("o", (b + "attn_output.weight",), column_rows(H))], cfg.num_attention_heads * cfg.head_dim)
        if cfg.moe_layer(L):
            self._norm(L, "moe_in")
            self._moe(L, gated=False)
            return
        self._norm(L, "gate_up")
        self._add(L, "gate_up", [self._gate_up(b + "ffn_gate.weight", b + "ffn_up.weight")], H)
        self._add(L, "down", [("down", (b + "ffn_down.weight",), column_rows(H))], I)

    def pack(self, out: np.ndarray, *, threads: int = 0) -> None:
        """(the router's tensors as their copies times w / bf16(w), ``scaled_planes``; dropped after)"""
        names = []
        for L in self.layers:
            if self.cfg.moe_layer(L):
                names += self.scaled_planes(self.norms(L, "moe_in")[0], self.router_planes(L))
        try:
            super().pack(out, threads=threads)
        finally:
            for name in names:
                del self._own[name]


def tall_formats(img: TileImage) -> tuple[str, ...]:
    """The formats of more than 16 rows a tile that only an MoE image's LM head takes (a screened head's plane): the narrow
    frame reads such tiles as two blocks (``decode.design``'s ``tall``); (): another region has one, or none is there."""
    big = {f for f in img.formats() if img.R[f] > 16}
    rest = {f for r in img.regions + img.slabs if r.name != "lm" for b in r.blocks for f in b.formats}
    return () if big & rest else tuple(sorted(big))


def expert_downs(img: TileImage) -> tuple[tuple[str, bool], ...]:
    """``decode.design``'s ``downs`` of an image's experts: the formats of their downs, and whether all of a format's
    sub-phases hold one block of rows in multiples of 16."""
    downs: dict[str, bool] = {}
    for r in img.regions + img.slabs:
        if r.name == "exp_down":
            for b, nv in zip(r.blocks, mp.valid_rows(r)):
                for f in b.formats:
                    downs[f] = downs.get(f, True) and len(r.blocks) == 1 and not b.fmt2 and not b.pairs and nv % 16 == 0
    return tuple(sorted(downs.items()))
