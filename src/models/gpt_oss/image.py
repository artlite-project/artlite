"""The weight image of a gpt-oss model (``moe.image.AttentionMoeImage``): tiles over K chunks of 1024 columns (``KC``),
objects of 9216 B (16 rows of MXFP4 or Q4_K, 14 of Q4_0 or Q4_1, 13 of Q5_0, 11 of Q5_1, 8 of BFP16 and Q8_0: q's, k's
and v's types leave room for biases, ``gemv.tile_rows_of``).

The hidden size (2880) is no whole number of K chunks or of the columns' C objects: the decode runs on ``VK`` = 3072
channels whose last 192 are zeros, 384 a column. The tensors' rows of 2880 columns are padded with zeros at load (whole
GGUF blocks: ``Block.kslice``), the output rows past 2880 are padding rows. Every matmul but the head's has a bias per
output row: fp32 values in the room that a tile's rows leave in the object, the row tile's last one's (``Block.bias``,
``decode.design``'s ``row_bias``); ``attn_output``'s Q4_K tiles have no such room: its biases lie after the norm weights in
the qkv phase's object of each column (``norm_objects``), whose core holds the residual slice they are added to.
The prefill's GEMMs add the biases by themselves: their inputs are ones in the padding columns, where a row's weights add
up to its bias (``Block.digits``: 6 blocks of 32 columns; an expert's down: one in each of its parts, of its second half's
rows); the decode's inputs are zeros there.

Column-major, per layer L and column c (= KV head c) in a step's order:

- "qkv" (normed: ``attn_norm``): blocks "q" (query heads 8 c .. 8 c + 7: 512 rows), "k" and "v" (64 rows each); the rows are
  the file's (NeoX pairs: dims i, i + 32);
- "o" (``attn_output``): rows 384 c .., K 4096;
- "moe_in" (normed: ``post_attention_norm``): "router", the rows of the column's 4 experts as BFP16 planes (``moe.image``);
  no shared expert;

and "lm": rows vocab / 8 c .. of ``output``, the vocabulary padded to whole C objects per column (201088 -> 201216), a
Q8_0 or Q6_K head as its high plane (``decode.screen``).

The experts' slabs: a half h of an expert holds outputs 1440 h .. of its FFN's 2880 in ``PARTS`` = 3 parts of 480, each a
gate / up region ("exp_gu", "exp_gu1", "exp_gu2": 15 windows of [32 gate | 32 up], 960 rows) and a down region
("exp_down", ..: all 2880 rows over the part's 480 columns, row groups of 512: two rows a tile row). A half's parts lie back to
back, an expert's halves too: a decode column streams a half or a whole expert as one run. The down's biases are in the
expert's first part alone (its parts' outputs are summed), zeros in the others.
"""

from dataclasses import replace

import numpy as np

from artlite.decode.gemv import BIASED, tile_rows_of
from artlite.decode.image import TileImage, column_rows, f32_planes, group_rows
from artlite.decode.protocol import C_LEN
from artlite.decode.route import column_experts
from artlite.decode.screen import plane, screened
from artlite.formats import FORMATS
from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig
from artlite.moe.image import AttentionMoeImage
from artlite.operators.design import COLS

KC = 1024  # K chunk of a tile
VK = 3 * KC  # the decode's channels: the hidden size padded to whole K chunks, 384 a column
PARTS = 3  # the parts of an expert half's FFN outputs (480 each: a row group's 512 with zeros)
EXPERT_PARTS = tuple((f"exp_gu{p or ''}", f"exp_down{p or ''}") for p in range(PARTS))  # their regions
NORMS = {"qkv": "attn_norm", "moe_in": "post_attention_norm"}  # a layer's normed phases: their RMSNorm


def qkv_rows(cfg: GptOssConfig) -> dict[str, np.ndarray]:
    """(COLS, n) rows of the qkv phase's blocks: "q" of ``attn_q``, "k" / "v" of ``attn_k`` / ``attn_v`` (column c: KV head
    c)."""
    hd, nq = cfg.head_dim, cfg.q_per_kv
    c = np.arange(COLS)[:, None]
    return {"q": hd * nq * c + np.arange(hd * nq), "k": hd * c + np.arange(hd), "v": hd * c + np.arange(hd)}


def part_gu_rows(experts: int, ffn: int, part: int) -> np.ndarray:
    """(2 experts, 2 n) the rows of every expert half's gate / up part of n = ffn / 2 / ``PARTS`` outputs: windows of [32
    gate | 32 up] of the stack of the gate's and the up's rows."""
    n = ffn // 2 // PARTS
    half = np.arange(2 * experts)[:, None, None]
    gate = ffn // 2 * half + n * part + np.arange(n).reshape(-1, 32)[None]  # (halves, windows, 32)
    return np.stack([gate, gate + experts * ffn], 2).reshape(2 * experts, -1)


class GptOssImage(AttentionMoeImage):
    """The weight image of a gpt-oss GGUF file (layers: the layers to lay out, default all; vocab: LM rows, default the
    padded vocabulary). ``screen``: the LM head is its high plane (``decode.screen``)."""

    order: np.ndarray | None = None

    def __init__(self, gguf: GGUFFile, cfg: GptOssConfig | None = None, *, layers: list[int] | None = None,
                 vocab: int | None = None):
        cfg = cfg or GptOssConfig.from_gguf(gguf)
        E, F = cfg.n_experts, cfg.expert_ffn
        if (cfg.num_key_value_heads != COLS or not VK - KC < cfg.hidden_size <= VK or cfg.hidden_size % 32 or E % 32 or
                E > 256 or F % (64 * PARTS) or not F // (2 * PARTS) <= KC // 2):
            raise NotImplementedError(f"{gguf.path}: hidden size {cfg.hidden_size}, {cfg.num_key_value_heads} KV heads, "
                                      f"{E} experts of {F}: this code takes gpt-oss-20b's shape")
        if vocab is None:
            vocab = -(-cfg.vocab_size // (COLS * C_LEN)) * COLS * C_LEN
        S = FORMATS["BFP16"].tile_bytes(KC // 256)
        super().__init__(gguf, cfg, layers=layers, kc=KC, payload=VK, tile_bytes=S, vocab=vocab,
                         max_rows={f: tile_rows_of(f, S, KC // 256, bias=True) for f in BIASED})
        self._down_rows: dict[int, np.ndarray] = {}  # (R -> the slabs' down rows: every layer's)
        self._gu_rows = [part_gu_rows(E, F, p) for p in range(PARTS)]
        for L in self.layers:
            self._layer(L)
        self.lm = lm = "output.weight" if "output.weight" in gguf else "token_embd.weight"
        # (the logits that matter exactly on the host: ``decode.screen``; every format of the design a code page)
        self.screen = screened(self.qtype(lm), self.formats(), opt_in=True, max_formats=None)
        rows = column_rows(self.vocab)
        self._norm(-1, "lm")
        self._add(-1, "lm", [("lm", (lm,), np.where(rows < cfg.vocab_size, rows, -1),
                              *((plane(self.qtype(lm)),) if self.screen else ()))], cfg.hidden_size)
        self._place()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def norms(self, L: int, name: str) -> tuple[str, None]:
        return "output_norm.weight" if L < 0 else f"blk.{L}.{NORMS[name]}.weight", None

    def qkv_blocks(self, L: int) -> list[tuple]:
        rows = qkv_rows(self.cfg)
        return [(n, (f"blk.{L}.attn_{n}.weight",), rows[n]) for n in ("q", "k", "v")]

    def _layer(self, L: int) -> None:
        cfg, b = self.cfg, f"blk.{L}."
        H, E, F = cfg.hidden_size, cfg.n_experts, cfg.expert_ffn
        for n in ("q", "k", "v", "output"):
            name = f"{b}attn_{n}.weight"
            # (q's, k's and v's biases lie in their tiles twice, ``biases`` and ``digits``; tiles of 16 rows at most)
            if self.R[self.fmt(name)] > 16 or n != "output" and self.fmt(name) not in BIASED:
                raise NotImplementedError(f"{self.gguf.path}: {name}: no tiles of type {self.qtype(name)} for gpt-oss's "
                                          f"attention, which has biases ({', '.join(BIASED)}; its output also K-quants "
                                          "from Q4_K on)")
        self._norm(L, "qkv")
        self._add(L, "qkv", self.qkv_blocks(L), H)
        o = column_rows(VK)
        self._add(L, "o", [("o", (b + "attn_output.weight",), np.where(o < H, o, -1))],
                  cfg.num_attention_heads * cfg.head_dim)
        self._norm(L, "moe_in")
        planes = (b + "ffn_gate_inp.weight",)
        self._planes.update(planes)
        self._add(L, "moe_in", [("router", planes, f32_planes(column_experts(E)))], H)
        gu, down = (b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight"), b + "ffn_down_exps.weight"
        for name in (*gu, down):  # (the prefill's expert GEMMs are planned for MXFP4's tiles of 16 rows)
            if self.fmt(name) != "MXFP4":
                raise NotImplementedError(f"{self.gguf.path}: {name}: experts of type {self.qtype(name)}: gpt-oss's are "
                                          "MXFP4 (as in OpenAI's checkpoint and the published files)")
        n, K = F // 2 // PARTS, KC // 2
        self.view(down, 0, cols=F // 2)  # (a row of the view: a half's columns, 2 (e H + o) + h of the file's row e H + o)
        R = self.R[self.fmt(down)]
        if R not in self._down_rows:
            k = np.arange(2 * E)[:, None]
            self._down_rows[R] = group_rows(2 * (H * (k // 2) + np.arange(H)[None]) + k % 2, R, KC // K)
        for p, (gn, dn) in enumerate(EXPERT_PARTS):
            self._add_slab(L, gn, [("gu", gu, self._gu_rows[p])], H)
            self._add_slab(L, dn, [("down", (down,), self._down_rows[R])], K, G=KC // K)
            r = self.slabs[-1]
            bias = (down[:-len("weight")] + "bias",)
            r.blocks[0] = replace(r.blocks[0], kslice=(n * p, n), bias=bias if p == 0 else (), digits=bias, digit0=p)

    # ------------------------------------------------------------------
    # The biases
    # ------------------------------------------------------------------

    def biases(self, tensors: tuple[str, ...]) -> tuple[str, ...]:
        """(q, k, v, the experts' gate and up; the down's: ``_layer``; o's: ``norm_objects``)"""
        names = tuple(t[:-len("weight")] + "bias" for t in tensors)
        return names if tensors[0].split(".")[-2] in ("attn_q", "attn_k", "attn_v", "ffn_gate_exps") else ()

    digits = biases

    def bias_vector(self, name: str) -> np.ndarray:
        """(the down's: per row of the view, the second half's zero)"""
        b = super().bias_vector(name)
        return np.stack([b, np.zeros_like(b)], 1).reshape(-1) if name.endswith("ffn_down_exps.bias") else b

    def digit_vector(self, name: str) -> np.ndarray:
        """(the down's: per row of the view, the first half's zero)"""
        b = TileImage.bias_vector(self, name)
        return np.stack([np.zeros_like(b), b], 1).reshape(-1) if name.endswith("ffn_down_exps.bias") else b

    def norm_objects(self, layer: int, name: str) -> np.ndarray:
        """(the qkv phase's: per column, o's biases of its 384 rows after the norm's weights, fp32)"""
        objs = super().norm_objects(layer, name)
        if name != "qkv":
            return objs
        assert objs.shape[0] == 1, objs.shape
        out = np.repeat(objs[None], COLS, 0)  # (COLS, 1, T)
        b = np.zeros(VK, np.float32)
        b[:self.cfg.hidden_size] = self.bias_vector(f"blk.{layer}.attn_output.bias")
        out[:, 0, 2 * VK:2 * VK + 4 * VK // COLS] = b.reshape(COLS, -1).view(np.uint8)
        return out


__all__ = ["EXPERT_PARTS", "KC", "PARTS", "VK", "GptOssImage", "part_gu_rows", "qkv_rows"]
