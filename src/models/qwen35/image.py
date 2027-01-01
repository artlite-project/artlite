"""The weight image of a qwen35 model (``decode.image.TileImage``): Q4_K, Q5_K, Q6_K tiles of 1024 columns.

Per-column rows (the columns' work is independent up to each output projection):

- GDN layers ("gdn_in"): column c holds q / k heads {2c, 2c + 1} (``QwenConfig.ssm_k_heads`` / 8 per column) and
  the v heads j with j % k_heads in that set (27B: 6 heads, 9B: 4), in increasing j: its rows of ``attn_qkv``
  ([q heads | k heads | v heads] of the column), of ``attn_gate`` (z of its v heads) and one tile of
  ``ssm_alpha`` | ``ssm_beta`` (its v heads' rows: block "ab"; where one of them is F32 or their types differ, both
  as BFP16 planes, ``_ab_planes``: per head its hi and lo rows, ``decode.image.Block``, whose outputs the decode and
  the prefill add, packed as the router's below with the layer's ``attn_norm``). The conv channels, the delta-rule
  state and the gated norm of a v head stay in its column; the column's GDN output (its v heads, 128 each) lands at the
  heads' places of the ``ssm_out`` input (pairs of consecutive heads: whole Q4_K super-blocks).
- attention layers ("attn_in"): column c holds q heads 3c .. (27B; 9B: 2 per column) with their gate rows
  (``attn_q``: per head [q 256 | gate 256]), and rows 128 c .. of ``attn_k`` and of ``attn_v`` (half a KV head); with
  QSA (Qwen4) rows 16 c .. of ``indexer.k_proj`` (block "ik", ``decode.qsa``) and the region "attn_iq" of
  ``indexer.q_proj``'s rows 64 c .., which the decode does not stream (every key attended).
- "gate_up": ``decode.image.gate_up_rows``; "down", "gdn_out" (``ssm_out``), "attn_out" (``attn_output``): rows
  hidden / 8 c ..; "lm": rows vocab / 8 c .. of ``output``, the vocabulary padded to whole C objects per column
  (MiniCPM-V's 248094 -> 248320; padding rows -1: zero tiles).

An MoE layer (``qwen35moe``: ``QwenConfig.moe``) has instead of gate_up and down the regions of ``moe.image``: "moe_in"
(normed by ``post_attention_norm``: the shared expert's gate / up, the router's BFP16 planes, the shared expert's gate
row "sgate"), "sdown" (its K 512 as row groups of 2 per tile row) and the expert slabs "exp_gu", "exp_down".

A file that holds its own multi-token-prediction block (Qwen3.8: ``QwenConfig.nextn_layers``, the block at layer
``num_hidden_layers``) drafts with it from a buffer of its own, as an MTP file's (``qwen.drafter_file``), where the
LM head is screened; else (``LM_SCREEN`` off) it holds it after the LM head in a region-major image (the 27B's): "eh" (``nextn.eh_proj``, rows
hidden / 8 c .. over K 2 hidden), then the block's attention layer and its FFN as a layer's regions; only its drafter's
steps stream them (``draft.QwenDraft``). Its drafter's head is the first ``draft_cols`` rows of each column of the
model's "lm" region (``mtp_view``): the head's fixed tokens (``head_tokens``: the special tokens and the first ids),
then ``TABLE_ROWS`` / 8 rows of a table of the sequence's own tokens (the drafter's alone: they repeat other rows), then
the column's other tokens; ``order``: the LM row of each token id (the model's logits, ``QwenOverlay._logits``). A
column-major image (unsloth's Qwen3.5-9B with its block) never holds the block. A DFlash2 drafter's head (``dflash``)
is such rows of the screened head's plane (its logits estimates: the drafter's top candidates), the exact rows where the
head is not screened.

Column-major (``decode.image``: a column's regions in step order, each normed phase's norm-weight objects before its
tiles, data region "<name>_norm") when every region's decode K groups are whole chunk groups of the image
(``contiguous``: the 9B, MiniCPM-V), so that a decode step streams a column's weights between two attentions as one run;
else region-major (the 27B: its output projections' 6 chunks run as 3 + 3, its down's 17 chunk-major in groups of 5).

PARO: a checkpoint whose linears are PARO tensors (``artlite.paro``; the decode's ``paro_steps``) takes each
projection's input as a separate rotated copy: the GDN layers' gdn_in in two regions, "gin_q" (attn_qkv's rows) and "gin_z"
(attn_gate's, then block "ab": ssm_alpha's and ssm_beta's rows folded into attn_gate's rotation, F32 substitutes as
BFP16 planes, ``_ab_folded``), the attention layers' attn_in in "attn_q", "attn_k", "attn_v", gate_up in "gate", "up"; the rotation
objects of each column in data regions (``decode.rotated.RotatedImage``): "rot_in" (the first layer's copies), "rot_g" (the
GDN outputs of the column's v heads, ssm_out's rotation), "rot_o" (the column's attention heads, attn_output's),
"<mixer out>_rot" (gate's and up's copies of the residual slice), "rot_down" (down's, the ffn in whole groups a column:
``down_slice``, padding groups of zeros), "down_rot" (the next layer's copies; the last layer's: the LM head's, the output
norm's weights without a rotation). An MoE layer's (``qwen35moe``): "<mixer out>_rot" moe_in's copy (the experts' gate
/ up rotation), moe_in's blocks folded into it (``moe_folded``), "exp_rot" between the expert slabs (``moe.image``). A
PARO image is region-major. With a DFlash2 drafter (``dflash``: its taps) its head's rows lead each column of the
screened head's plane (``draft_cols``: the drafter's logits from the plane's rows), and a tap layer's input copies one
more, the identity (``taps``: the residual itself, ``paro_steps``).

An input half a chunk short of whole chunks in one K group (``decode.image.Region.half`` regions, ``TAILS``; a dense
model's but on the design of 16 slots) is the hidden size where it is so (Kev-4B's 2560: gdn_in, attn_in, gate_up, the
LM head) and down's ffn (MiniCPM-V's and d3-lite's 3584 in 4 chunks): those phases' inputs are of that K, the prefill's
GEMMs read 2.5 of 3 (3.5 of 4) of a row tile's tiles; a model that decodes (``pairs``) holds gate / up's 16-row Q4_K /
Q4_0 blocks (the prefill reads them in pass pairs: ``prefill.gemm.pair_tails``) and the LM head's (no prefill reads it)
in pairs of row tiles that share the tile of the last 512 columns, a readout model's (its prompts only) and the other
blocks' tiles keep that tile's second half as zero super-blocks. A down of another K of part of a chunk is padded to
whole K chunks with zero super-blocks (``decode.image``). The activation objects' payload (``payload``: the K groups) is
the hidden state rounded up to whole 4 KB state panels of the GDN cores, at least 4096 elements (27B 6144, 9B and
MiniCPM-V 4096): down takes its K chunks in groups (27B 1 of 17, 9B 4 of 12, MiniCPM-V 4 of 4); an MoE model's is the
hidden state's (Qwen3.6-35B-A3B 2048: gdn_out and attn_out in groups of 2 chunks), so that the helper cores' x panels
have room for the MoE's side chunk next to its experts' partials (``decode.design``'s "MoE").
"""

import numpy as np

from artlite.decode.attn256 import OBJ_BYTES
from artlite.decode.design import ROT_GROUP as ROT
from artlite.decode.hc import HcImage
from artlite.decode.head import (
    DFLASH_HEAD_ROWS,
    HEAD_ROWS,
    TABLE_ROWS,
    draft_cols,
    head_region,
    head_rows,
    head_tokens,
    lm_order,
)
from artlite.decode.image import Block, Region, TileImage, column_rows, f32_planes
from artlite.decode.phases import group_chunks
from artlite.decode.protocol import C_LEN, NX_PER_NORM, OBJ_K, SLOTS, norm_objects
from artlite.decode.rotated import RotatedImage, column_groups, copy_inverse, folded
from artlite.decode.screen import FILE_FORMATS, plane, screened
from artlite.gguf_model import GGUFFile, QTensor
from artlite.model_config import QwenConfig
from artlite.moe.image import MoeImage
from artlite.operators.design import COLS
from artlite.paro import ParoTensor, Rotation
from artlite.prefill.gemm import pair_tails

KC = 1024  # K chunk of a tile (5120 = 5 chunks, 4096 = 4)
NORMS = {"gdn_in": "attn_norm", "attn_in": "attn_norm", "gate_up": "post_attention_norm", "moe_in": "post_attention_norm",
         "lm": "output_norm"}
# (``tails``: a dense model's regions of the hidden's input, and down's: the ffn half a chunk short in one K group)
TAILS = frozenset({"gdn_in", "attn_in", "gate_up", "down", "lm"})


def payload(hidden: int, moe: bool = False) -> int:
    """bf16 elements of an activation object's payload: the hidden state, rounded up to whole 4 KB panels (the
    GDN state objects carry whole panels), at least 4096 (an MoE model's: the hidden state's, module docstring)."""
    return -(-hidden // 2048) * 2048 if moe else max(-(-hidden // 2048) * 2048, 4096)


def gdn_v_heads(cfg: QwenConfig, c: int) -> list[int]:
    """The v heads of column c (increasing): those whose q / k head (j % k_heads) is one of the column's."""
    kpc = cfg.ssm_k_heads // COLS
    return [j for j in range(cfg.ssm_v_heads) if j % cfg.ssm_k_heads // kpc == c]


def contiguous(region: Region, slots: int = SLOTS) -> bool:
    """Whether the decode's K groups of a region (``phases.group_chunks``, a design of ``slots``) are whole chunk groups
    of the image: the tiles stream in the image's order."""
    return all(g == region.kc_group for _, g in group_chunks(region, slots))


class QwenImage(HcImage, RotatedImage, MoeImage, TileImage):
    """The weight image of a qwen35 GGUF file. ``draft_cols``: its MTP block's drafter's head rows per column (0: no
    block laid out; module docstring)."""

    draft_cols = 0
    mtp_layer = -1
    SCREEN = True  # (the model's own LM head may be screened: ``screen``)
    head_plane = False  # (an MTP drafter's own head as its plane, its logits estimates: ``draft.DraftImage``)
    ROT_IN = True  # (PARO: the first layer's copies from the loaded residual, "rot_in"; a drafter's from its eh phase)
    identity = False

    def __init__(self, gguf: GGUFFile, cfg: QwenConfig | None = None, *, layers: list[int] | None = None,
                 vocab: int | None = None, mtp: bool = True, pairs: bool = True, dflash: tuple[int, ...] | None = None,
                 rotated: bool = False, eight: bool = False, sixteen: bool = False, pool: int = 0):
        """layers: the layers to lay out (default: all); vocab: LM rows (default: the padded vocabulary; tests take
        fewer: the ids below it, ``n_ids``, and with an MTP block the drafter's table besides); mtp: the MTP block's
        regions (False: the drafter head's rows alone, a DFlash2 drafter reads them and not the block); pairs: a dense
        model's half regions' pairs of row tiles (its regions of the hidden's input half regions where it is half a
        chunk short, ``TAILS``, but on the design of 16 slots: module docstring); dflash: a DFlash2 drafter's taps (its
        head's rows without an MTP block, on the screened head's plane; a PARO checkpoint's tap layers' inputs a plain
        copy more each: ``taps``); rotated: plain linears laid out as a PARO checkpoint's, every rotation the identity
        (the norms' weights in the copies: a PARO checkpoint's MTP drafter, ``draft.DraftImage``); eight: its design
        runs steps of 8 slots (``overlay.slots_of``), whose code pages every format past two: the head screened whatever
        its file's count of formats (``decode.screen.screened``; unsloth's Qwen3.5-9B: its F32 GDN alpha and beta a
        fourth, BFP16); sixteen: its design runs steps of 16 slots (K groups of ``max_k_of(16)``); pool: an MoE layer's
        expert slots (``decode.image``'s ``pool``: ``moe.pool``; 0: every expert resident)."""
        self.cfg = cfg = cfg or QwenConfig.from_gguf(gguf)
        self.layers = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)
        H, I = cfg.hidden_size, cfg.intermediate_size
        self.n_ids = cfg.vocab_size if vocab is None else vocab  # (the token ids of the LM rows: 0 .. ids - 1)
        if vocab is None:
            vocab = -(-cfg.vocab_size // (COLS * C_LEN)) * COLS * C_LEN
        self.paired, self.eight = pairs, eight
        L0 = self.layers[0]
        first = f"blk.{L0}.{'attn_q' if cfg.attention[L0] else 'attn_qkv'}.weight"  # (module docstring)
        self.paro = first in gguf.tensor_info and isinstance(gguf.tensor(first), ParoTensor)
        self.identity = rotated and not self.paro  # (every rotation the identity: ``_rn``)
        self.paro = self.paro or rotated
        self.taps = tuple(dflash) if self.paro and dflash else ()
        self._rot_init()
        if self.paro:
            mtp = False  # (a PARO checkpoint's drafters are separate GGUF files)
        # (the overlay's objects: ``OBJ_BYTES`` whatever the file's formats; a file of Q8_0 alone would choose 9792)
        self.slots_k = 16 if sixteen else SLOTS  # (the design whose K groups the chunk groups follow: ``contiguous``)
        super().__init__(gguf, kc=KC, payload=payload(H, cfg.moe),
                         tile_bytes=OBJ_BYTES, vocab=vocab,
                         tails=TAILS if not (sixteen or cfg.moe) else frozenset(), pool=pool)
        assert H % (64 * COLS) == 0 and I % (64 * COLS) == 0
        assert cfg.ssm_k_heads % COLS == 0 and cfg.num_attention_heads % COLS == 0
        assert cfg.num_key_value_heads * cfg.head_dim % (COLS * 64) == 0
        assert self.vocab % COLS == 0
        for layer in self.layers:
            if self.paro:
                self._paro_layer(layer)
            else:
                self._layer(layer)
        trunk = all(contiguous(r, self.slots_k) for r in self.regions)
        lm = "output.weight" if "output.weight" in gguf else "token_embd.weight"
        # (the LM head as its high plane, the logits that matter exactly on the host: ``decode.screen``)
        # (a design of 8 slots or of hyper-connections pages every format: its link checks the plane's page)
        screens = self.SCREEN and screened(self.qtype(lm), self.formats(),
                                           max_formats=None if eight or cfg.hc else FILE_FORMATS)
        if dflash is not None and (self.paro or cfg.hc or screens and not trunk and not cfg.moe):  # (a DFlash2 drafter's
            # head: the first rows of each column of the LM head (the screened head's plane), the logits of its drafts
            # only; of a dense model's region-major image, which a PARO image always is, or of Qwen4's column-major one)
            self.draft_cols = self._draft_cols(self.R[plane(self.qtype(lm)) if screens else self.fmt(lm)], DFLASH_HEAD_ROWS)
        elif cfg.nextn_layers == 1 and not cfg.moe and not trunk and not self.paro and not screens:  # (an unscreened
            # head: a drafter's head a view of its rows, its MTP block's or its DFlash2 drafter's; else the block drafts
            # from a buffer of its own, ``qwen.drafter_file``)
            self.draft_cols = self._draft_cols(self.R[self.fmt(lm)], HEAD_ROWS if mtp else DFLASH_HEAD_ROWS)
        if self.draft_cols:
            F = COLS * self.draft_cols - TABLE_ROWS
            self.fixed, self.table = (head_tokens(gguf, F) if self.n_ids == cfg.vocab_size else
                                      (np.arange(F), np.arange(F, F + TABLE_ROWS)))
            self.vocab = self.n_ids + TABLE_ROWS
        self.lm = lm
        self.screen = screens
        assert not (self.paro and self.draft_cols) or self.screen, "a PARO checkpoint's drafter head: the screened plane"
        if cfg.hc:  # (the head's mixer: the LM head's input, no output norm)
            self.hc_mixer(-1, "h")
        self._add(-1, "lm", [("lm", (lm,), self.head_rows(),
                              *((plane(self.qtype(lm)),) if self.screen or self.head_plane else ()))], H)
        if self.draft_cols:
            self.order = self._order()
        if self.draft_cols and mtp:
            self.mtp_layer = L = cfg.num_hidden_layers
            self._add(L, "eh", [("eh", (f"blk.{L}.nextn.eh_proj.weight",), column_rows(H))], 2 * H)
            self._layer(L, attention=True)
        self.n_norm = -(-H // (NX_PER_NORM * OBJ_K))  # norm-weight objects of a normed phase
        self.column_major = all(contiguous(r, self.slots_k) for r in self.regions) and not self.paro
        if self.column_major:  # (each normed phase's norm-weight objects before its tiles)
            regions, self.regions = self.regions, []
            for r in regions:
                if r.name in NORMS and not cfg.hc:
                    self._add_data(r.layer, r.name + "_norm", self.n_norm * self.tile_bytes)
                self.regions.append(r)
        self._place()

    def pairs(self, region: str, block: str, fmt: str, R: int) -> bool:
        """(``paired``) The LM head's (the prefill reads none), the regions' the prefill reads in pairs
        (``pair_tails``)."""
        return self.paired and (region == "lm" or pair_tails(region, fmt, R))

    def _draft_cols(self, R: int, rows: int) -> int:
        """The drafter head's rows per column (``head.draft_cols``)."""
        return draft_cols(self.n_ids, R, rows)

    def head_rows(self) -> np.ndarray:
        """The LM rows' tokens (COLS, vocab / COLS): column c's are vocab / 8 c .. (-1: a padding row); with an MTP
        block (``draft_cols``) its share of the drafter head's fixed tokens, of the table's, then of the other ids."""
        if not self.draft_cols:
            rows = column_rows(self.vocab)
            return np.where(rows < self.cfg.vocab_size, rows, -1)
        return head_rows(self.n_ids, self.fixed, self.table)

    def _order(self) -> np.ndarray:
        """The LM row of each token id (``n_ids``,): its fixed or other row (the table's repeat them)."""
        return lm_order(self.head_rows(), self.draft_cols)

    def mtp_view(self, cfg: QwenConfig) -> "MtpView":
        """The image of the MTP block's drafter (``cfg``: its config, the block as a layer): ``MtpView``; a DFlash2
        drafter's head (its rows alone)."""
        assert self.draft_cols, "an image with a drafter head's rows (``draft_cols``)"
        return MtpView(self, cfg)

    def pack(self, out: np.ndarray, *, threads: int = 0) -> None:
        """(an MoE model's router tensors and the GDN layers' alpha and beta read as planes as their F32 copies, times
        w / bf16(w) where a norm's weights w scale their input, module docstring; dropped after)"""
        names = []
        for L in self.layers:
            b = f"blk.{L}."
            if self.cfg.moe and self.paro:
                names += self.moe_folded(L)
            elif self.cfg.moe:  # (HC: the mixers' inputs, no norms)
                names += self.scaled_planes("" if self.cfg.hc else b + "post_attention_norm.weight", self.router_planes(L))
            if not self.cfg.attention[L] and not self.paro:
                names += self.scaled_planes("" if self.cfg.hc else b + "attn_norm.weight", self._ab_planes(L))
        try:
            super().pack(out, threads=threads)
        finally:
            for name in names:
                del self._own[name]

    def norm_objects(self, layer: int, name: str) -> np.ndarray:
        """(n_norm, tile_bytes) uint8: the phase's RMSNorm weights (bf16)."""
        w = self.gguf.tensor("output_norm.weight" if layer < 0 else f"blk.{layer}.{NORMS[name]}.weight").dequantize()
        return norm_objects(w.reshape(-1), self.tile_bytes).view(np.uint8)

    def data_objects(self, layer: int, name: str) -> np.ndarray:
        if self.rot_region(layer, name):
            return self._rot_objs[(layer, name)]
        hc = self.hc_objects(layer, name)
        return super().data_objects(layer, name) if hc is None else hc

    def _paro_layer(self, layer: int) -> None:
        """A PARO checkpoint's layer (module docstring's "PARO")."""
        cfg, b = self.cfg, f"blk.{layer}."
        H, I, h8 = cfg.hidden_size, cfg.intermediate_size, cfg.hidden_size // COLS
        if layer == self.layers[0] and self.ROT_IN:
            self.rot_data(layer, "rot_in", self._in_rot(layer))
        if cfg.attention[layer]:
            qh, hd = cfg.num_attention_heads // COLS, cfg.head_dim
            q, kv = self._attn_rows(cfg)
            self._add(layer, "attn_q", [("q", (b + "attn_q.weight",), q)], H)
            self._add(layer, "attn_k", [("k", (b + "attn_k.weight",), kv)], H)
            self._add(layer, "attn_v", [("v", (b + "attn_v.weight",), kv)], H)
            self.rot_data(layer, "rot_o", [(self._rn(b + "attn_output.weight"), None, column_groups(qh * hd))])
            self._add(layer, "attn_out", [("out", (b + "attn_output.weight",), column_rows(H))],
                      cfg.num_attention_heads * hd)
            out = "attn_out"
        else:
            qkv, z, ab = self._gdn_rows(cfg)
            d = cfg.ssm_state
            alpha, beta = self._ab_folded(layer)  # (F32: BFP16 planes, B_PAIR; one block: one prefill GEMM)
            self._add(layer, "gin_q", [("qkv", (b + "attn_qkv.weight",), qkv)], H)
            self._add(layer, "gin_z", [("z", (b + "attn_gate.weight",), z), ("ab", (alpha, beta), f32_planes(ab))], H)
            groups = [np.concatenate([d * j // ROT + np.arange(d // ROT) for j in gdn_v_heads(cfg, c)])
                      for c in range(COLS)]
            self.rot_data(layer, "rot_g", [(self._rn(b + "ssm_out.weight"), None, groups)])
            self._add(layer, "gdn_out", [("out", (b + "ssm_out.weight",), column_rows(H))], cfg.ssm_v_heads * d)
            out = "gdn_out"
        g = self._vec(b + "post_attention_norm.weight")
        if cfg.moe:  # (moe_in's copy: the experts' gate / up rotation; moe_in's other blocks read it, ``moe_folded``)
            self.rot_data(layer, out + "_rot", [(self._rn(b + "ffn_gate_exps.weight"), g, column_groups(h8))])
            self._moe(layer, gated=True)
        else:
            self.rot_data(layer, out + "_rot", [(self._rn(b + "ffn_gate.weight"), g, column_groups(h8)),
                                                (self._rn(b + "ffn_up.weight"), g, column_groups(h8))])
            self._add(layer, "gate", [("gate", (b + "ffn_gate.weight",), column_rows(I))], H)
            self._add(layer, "up", [("up", (b + "ffn_up.weight",), column_rows(I))], H)
            n = self.down_slice(cfg)  # (a column's slice of down's input: whole groups, the last ones padding past the ffn)
            self.rot_data(layer, "rot_down", [(self._rn(b + "ffn_down.weight"), None,
                                               [np.where(gs < I // ROT, gs, -1) for gs in column_groups(n)])])
            self._add(layer, "down", [("down", (b + "ffn_down.weight",), column_rows(H))], I)
        i = self.layers.index(layer)
        if i + 1 < len(self.layers):
            self.rot_data(layer, "down_rot", self._in_rot(self.layers[i + 1]))
        else:  # (the LM head's copy: the output norm's weights, no rotation)
            self.rot_data(layer, "down_rot", [("", self._vec("output_norm.weight"), column_groups(h8))])

    @staticmethod
    def down_slice(cfg: QwenConfig) -> int:
        """(PARO) A column's slice of down's input in rot_down: the ffn over the columns in whole rotation groups."""
        return -(-cfg.intermediate_size // (COLS * ROT)) * ROT

    def _in_rot(self, layer: int) -> list[tuple[str, np.ndarray, list[np.ndarray]]]:
        """(PARO) The copies of layer ``layer``'s input (the residual: its norm's weight folded into each rotation): a
        GDN layer's for gin_q and gin_z, an attention layer's for attn_q, attn_k, attn_v; a DFlash2 drafter's tap layer's
        a plain one after them (``taps``)."""
        b = f"blk.{layer}."
        g, cg = self._vec(b + "attn_norm.weight"), column_groups(self.cfg.hidden_size // COLS)
        names = ("attn_q", "attn_k", "attn_v") if self.cfg.attention[layer] else ("attn_qkv", "attn_gate")
        tap = [("", np.ones(self.cfg.hidden_size, np.float32), cg)] if layer in self.taps else []  # (the residual itself)
        return [(self._rn(f"{b}{n}.weight"), g, cg) for n in names] + tap

    def _rn(self, name: str) -> str:
        """(PARO) The tensor whose rotation a copy takes: ``name``, or "" (the identity: a ``rotated`` image's plain
        linears)."""
        return "" if self.identity else name

    def _vec(self, name: str) -> np.ndarray:
        return np.asarray(self.gguf.tensor(name).dequantize(), np.float32).reshape(-1)

    def tensor_name(self, layer: int, name: str) -> str:
        """(PARO) The tensor of a layer's region (whose rotation its input takes)."""
        return f"blk.{layer}." + {"attn_q": "attn_q", "attn_k": "attn_k", "attn_v": "attn_v", "attn_out": "attn_output",
                                  "gin_q": "attn_qkv", "gin_z": "attn_gate", "gdn_out": "ssm_out", "gate": "ffn_gate",
                                  "up": "ffn_up", "down": "ffn_down"}[name] + ".weight"

    def _rotation(self, name: str) -> Rotation:
        """(PARO) The input rotation of the file's linear ``name``."""
        t = self.gguf.tensor(name)
        assert isinstance(t, ParoTensor), name
        return t.rot()

    def moe_folded(self, layer: int) -> list[str]:
        """(PARO) An MoE layer's blocks of moe_in that read its copy x' (the experts' gate / up rotation, the FFN norm's
        weight folded in) as substitutes (``_own``, until the caller drops them): the router's and the shared expert's
        gate rows W A^-1 (``decode.rotated.folded``: A the copy's transform as the NPU computes it; F32: their BFP16
        planes, as the GGUF path's), the shared expert's gate and up (F16 as the file's: one BFP16 plane). A ``rotated``
        image's (the identity: W diag(gamma / bf16(gamma))): the router's and gate's alone, the shared expert's tiles as
        the file holds them (quantized: the fold is within bf16's rounding of the norm's weights)."""
        b = f"blk.{layer}."
        g = self._vec(b + "post_attention_norm.weight")
        rot = Rotation.identity(g.size) if self.identity else self._rotation(b + "ffn_gate_exps.weight")
        inverse = copy_inverse(rot, g)
        names = []
        for n in ("ffn_gate_inp", "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp"):
            name = f"{b}{n}.weight"
            t = self.gguf.tensor(name)
            if self.identity and t.qtype not in ("F32", "F16", "BF16"):
                continue
            raw = folded(np.asarray(t.dequantize(), np.float64).reshape(t.rows, t.cols), inverse)
            half = n.endswith("_shexp") and n != "ffn_gate_inp_shexp"
            if half:
                assert np.abs(raw).max() < 6e4, f"{name}: folded beyond F16"
            self._own[name] = QTensor(name=name, qtype="F16" if half else "F32", rows=t.rows, cols=t.cols,
                                      raw=raw.astype(np.float16 if half else np.float32))
            names.append(name)
        return names

    def _ab_folded(self, layer: int) -> list[str]:
        """(PARO) ssm_alpha and ssm_beta (F16) as substitutes that read gin_z's input, its rotated copy of the normed
        residual (``decode.rotated.folded``: exact against the copy the NPU computes; ``_own``, kept: 2 x 16 rows a
        layer), F32: BFP16 planes [hi, lo] (``decode.image.Block.pairs``, B_PAIR: their sums the rows, exact to ~2^-16; one
        plane of bfp16 is 1-4% off on the folded rows, whose channels the rotation mixes: a slice of 34 tokens up to the
        first attention layer 2.5% off at most with a beta of one plane, 0.7% on average)."""
        b = f"blk.{layer}."
        inverse = copy_inverse(self._rotation(b + "attn_gate.weight"), self._vec(b + "attn_norm.weight"))
        names = []
        for n in ("ssm_alpha", "ssm_beta"):
            name = f"{b}{n}.weight"
            t = self.gguf.tensor(name)
            raw = folded(np.asarray(t.dequantize(), np.float64).reshape(t.rows, t.cols), inverse).astype(np.float32)
            self._own[name] = QTensor(name=name, qtype="F32", rows=t.rows, cols=t.cols, raw=raw)
            names.append(name)
        return names

    def _ab_planes(self, layer: int) -> tuple[str, ...]:
        """ssm_alpha and ssm_beta where the "ab" block reads them as BFP16 planes [hi, lo] (B_PAIR: their sums the rows, exact
        to ~2^-16; one block, so one prefill GEMM): unless both are of one type other than F32, whose tiles hold them."""
        names = tuple(f"blk.{layer}.{n}.weight" for n in ("ssm_alpha", "ssm_beta"))
        types = {self.gguf.tensor_info[n][1] for n in names}
        return names if len(types) > 1 or "F32" in types else ()

    def _attn_rows(self, cfg: QwenConfig) -> tuple[np.ndarray, np.ndarray]:
        """An attention layer's rows of column c: q heads with their gate rows ([q | gate] per head), half a KV head of
        K and V."""
        cols = np.arange(COLS)[:, None]
        qh, hd = cfg.num_attention_heads // COLS, cfg.head_dim
        q = 2 * qh * hd * cols + np.arange(2 * qh * hd)[None]
        kv = (cfg.num_key_value_heads * hd // COLS) * cols + np.arange(cfg.num_key_value_heads * hd // COLS)[None]
        return q, kv

    def _gdn_rows(self, cfg: QwenConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A GDN layer's rows of column c: of attn_qkv, attn_gate (z) and ssm_alpha | ssm_beta (module docstring)."""
        d, hk = cfg.ssm_state, cfg.ssm_k_heads
        kpc = hk // COLS
        qkv, z, ab = [], [], []
        for c in range(COLS):
            vh = gdn_v_heads(cfg, c)
            qk = np.arange(kpc * d) + kpc * d * c
            v = np.concatenate([2 * hk * d + j * d + np.arange(d) for j in vh])
            qkv.append(np.concatenate([qk, hk * d + qk, v]))
            z.append(np.concatenate([j * d + np.arange(d) for j in vh]))
            ab.append(np.concatenate([vh, cfg.ssm_v_heads + np.asarray(vh)]))  # (alpha | beta stacked)
        return np.stack(qkv), np.stack(z), np.stack(ab)

    def _layer(self, layer: int, attention: bool | None = None) -> None:
        """(``attention``: whether it is a full-attention layer, default ``cfg.attention``'s: an MTP block's is)"""
        cfg, b = self.cfg, f"blk.{layer}."
        H, I = cfg.hidden_size, cfg.intermediate_size
        hc = cfg.hc and attention is None  # (the HC mixers; not for an MTP block in the model's image, which a model of
        # hyper-connections never lays out: its block drafts from an image of its own, ``draft.DraftImage``)
        if hc:
            if layer == self.layers[0]:  # (the step's first combine: its gamma)
                self.hc_combine(layer, "i")
            if cfg.engram is not None and cfg.engram.layer == layer:  # (the Engram before the layer's mixer)
                self.hc_engram(layer)
            self.hc_mixer(layer, "a")
        if cfg.attention[layer] if attention is None else attention:
            hd = cfg.head_dim
            q, kv = self._attn_rows(cfg)  # (per head [q | gate])
            # (QSA: the indexer's key rows, ``decode.qsa``)
            ik = [("ik", (b + "indexer.k_proj.weight",), column_rows(cfg.indexer_dim))] if cfg.indexer_heads and hc else []
            self._add(layer, "attn_in", [("q", (b + "attn_q.weight",), q), ("k", (b + "attn_k.weight",), kv),
                                         ("v", (b + "attn_v.weight",), kv), *ik], H)
            if ik:  # (its query rows: between two runs of a column-major step, which no step streams)
                self._add(layer, "attn_iq", [("iq", (b + "indexer.q_proj.weight",),
                                              column_rows(cfg.indexer_heads * cfg.indexer_dim))], H)
            self._add(layer, "attn_out", [("out", (b + "attn_output.weight",), column_rows(H))],
                      cfg.num_attention_heads * hd)
        else:
            d = cfg.ssm_state
            qkv, z, ab = self._gdn_rows(cfg)
            planes = self._ab_planes(layer)
            self._planes.update(planes)
            self._add(layer, "gdn_in", [("qkv", (b + "attn_qkv.weight",), qkv), ("z", (b + "attn_gate.weight",), z),
                                        ("ab", (b + "ssm_alpha.weight", b + "ssm_beta.weight"),
                                         f32_planes(ab) if planes else ab)], H)
            self._add(layer, "gdn_out", [("out", (b + "ssm_out.weight",), column_rows(H))], cfg.ssm_v_heads * d)
        if hc:
            self.hc_combine(layer, "a")
            self.hc_mixer(layer, "f")
        if cfg.moe:
            self._moe(layer, gated=True)
            if hc:
                self.hc_combine(layer, "f")
            return
        self._add(layer, "gate_up", [self._gate_up(b + "ffn_gate.weight", b + "ffn_up.weight")], H)
        self._add(layer, "down", [("down", (b + "ffn_down.weight",), column_rows(H))], I)


class MtpView:
    """The image an MTP block's drafter runs on (``QwenImage.mtp_view``): the block's regions in the model's image (its
    eh, attention layer and FFN) and the drafter's head, the first ``draft_cols`` rows of each column of the model's
    "lm" region (its fixed tokens, then its table's: ``head_rows``); in the model's buffer (``draft.QwenDraft``)."""

    order = None
    eight = False  # (QwenImage's: the drafter's design takes its target's slots)
    column_major = False
    screen = False  # (the drafter reads its head's rows as they are: a PARO checkpoint's DFlash2 drafter its plane's)
    paro = False  # (a PARO checkpoint's drafters are separate GGUF files)
    pool = 0  # (a dense model's: an MoE model's image leaves its block out, ``qwen.drafter_file``)
    taps: tuple[int, ...] = ()

    def __init__(self, image: QwenImage, cfg: QwenConfig):
        self.model, self.cfg, self.gguf = image, cfg, image.gguf
        self.slabs: list[Region] = []
        self.layers = [image.mtp_layer]
        self.tile_bytes, self.R, self.kc, self.n_norm = image.tile_bytes, image.R, image.kc, image.n_norm
        self.fixed, self.table = image.fixed, image.table
        P = image.draft_cols
        head = head_region(image.region(-1, "lm"), P)
        self.regions = [r for r in image.regions if r.layer == image.mtp_layer]
        self.vocab = COLS * P
        self._index = {(r.layer, r.name): r for r in self.regions} | {(-1, "lm"): head}

    def region(self, layer: int, name: str) -> Region:
        return self._index[(layer, name)]

    has_region = TileImage.has_region
    gate_up_tiles = TileImage.gate_up_tiles
    formats = TileImage.formats

    def head_rows(self) -> np.ndarray:
        """The head's tokens (COLS, draft_cols): per column its fixed tokens, then its table's (the model's LM rows)."""
        return self.region(-1, "lm").block("lm").rows

    def repack(self, out: np.ndarray, r: Region, b: Block, col: int, rt: int) -> None:
        self.model.repack(out, r, b, col, rt)
