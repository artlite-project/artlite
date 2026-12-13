"""The DFlash2 and DSpine drafters' weights (``decode.dflash.overlay``): their matrices' tile regions in a ``TileImage``."""

import numpy as np

from artlite.decode.image import Region, TileImage, column_rows, gate_up_rows
from artlite.gguf_model import GGUFFile
from artlite.model_config import DFlashConfig, DSpineConfig
from artlite.operators.design import COLS


def qkv_rows(heads: int, kv_heads: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    """The attention's rows of each column (COLS, n): its heads / COLS query heads' q, and of its KV head (columns c / g of g =
    COLS / kv_heads per KV head) its share of K or V rows: d / g of them from (c % g) d / g on."""
    qc, g = heads // COLS, COLS // kv_heads
    q = np.stack([qc * d * c + np.arange(qc * d) for c in range(COLS)])
    kv = np.stack([d * (c // g) + d // g * (c % g) + np.arange(d // g) for c in range(COLS)])
    return q, kv


def conv_rows(c: int, groups: int) -> np.ndarray:
    """A conv projection's rows of column c: [side 2][tap 2] the column's ``groups`` conv groups."""
    return np.concatenate([q * COLS * groups + groups * c + np.arange(groups) for q in range(4)])


class DFlashImage(TileImage):
    """The drafter's weights, its matrices' tiles (the selector's tables stay in the file, read by row): fc, per layer ain,
    aqkv ([q | K | V] of the column's query heads and its share of its KV head's rows: ``qkv_rows``), aout, fin, gu, down, then gate
    (``selector_hidden``). An injection's K and V are aqkv's rows (``ikv``: a view of its tiles). ``kc``, ``payload``, ``tile_bytes``: the model's image's (its K groups,
    its objects: the drafter's head reads the model's LM tiles)."""

    def __init__(self, gguf: GGUFFile, cfg: DFlashConfig, *, kc: int, payload: int, tile_bytes: int):
        self.cfg = cfg
        H, I, d = cfg.hidden, cfg.ffn, cfg.head_dim
        super().__init__(gguf, kc=kc, payload=payload, tile_bytes=tile_bytes, vocab=0)
        self._add(-2, "fc", [("fc", ("fc.weight",), column_rows(H))], len(cfg.taps) * H)
        q, kv = qkv_rows(cfg.heads, cfg.kv_heads, d)
        conv = np.stack([conv_rows(c, H // COLS // 16) for c in range(COLS)])
        for L in range(cfg.layers):
            b = f"blk.{L}."
            self._add(L, "ain", [("dyn", (b + "attn_conv_proj.weight",), conv)], H)
            self._add(L, "aqkv", [("q", (b + "attn_q.weight",), q), ("k", (b + "attn_k.weight",), kv), ("v", (b + "attn_v.weight",), kv)], H)
            self._add(L, "aout", [("out", (b + "attn_output.weight",), column_rows(H))], cfg.heads * d)
            self._add(L, "fin", [("dyn", (b + "ffn_conv_proj.weight",), conv)], H)
            R = self.R[self.fmt(b + "ffn_gate.weight")]
            self._add(L, "gu", [("gu", (b + "ffn_gate.weight", b + "ffn_up.weight"), gate_up_rows(I, R))], H)
            self._add(L, "down", [("down", (b + "ffn_down.weight",), column_rows(H))], I)
        self._add(-1, "gate", [("gate", ("selector_hidden.weight",), column_rows(cfg.rank))], H)
        self._place()
        self.ikv: dict[int, Region] = {}
        for L in range(cfg.layers):
            r = self.region(L, "aqkv")
            blocks = r.blocks[1:]
            rt = r.blocks[0].tiles
            self.ikv[L] = Region(L, "ikv", blocks, r.n_kc, r.kc_group, r.tile_bytes, r.kc,
                                 offset=r.offset + rt * r.n_kc * r.tile_bytes, col_stride=r.col_stride)


def rank_rows(rank: int, parts: int = 3) -> list[np.ndarray]:
    """The pack phase's rows of each of its ``parts`` matrices (G_q, G_p, A: rank rows each): (COLS, rank / COLS) column c's
    rank dims rank / COLS c .. of each, so that a column's outputs are [q | s | v] of its own dims."""
    return [column_rows(rank) for _ in range(parts)]


class DSpineImage(TileImage):
    """A DSpine drafter's weights (``DSpineConfig``; the codebook stays in the file, read by row): fc, per layer aqkv ([q | K |
    V] of the column's 4 query heads and KV head), aout, gu, down, read (the code's read of the layer's output), write (the
    message's write, its K of ``rank`` in a zero-padded chunk), then pack ([G_q | G_p | A] of the code, the layers' shared:
    ``rank_rows``). An injection's K and V are aqkv's rows (``ikv``). ``kc``, ``payload``, ``tile_bytes``: the model's
    image's (``DFlashImage``)."""

    def __init__(self, gguf: GGUFFile, cfg: DSpineConfig, *, kc: int, payload: int, tile_bytes: int):
        self.cfg = cfg
        H, I, d = cfg.hidden, cfg.ffn, cfg.head_dim
        super().__init__(gguf, kc=kc, payload=payload, tile_bytes=tile_bytes, vocab=0)
        self._add(-2, "fc", [("fc", ("fc.weight",), column_rows(H))], len(cfg.taps) * H)
        q, kv = qkv_rows(cfg.heads, cfg.kv_heads, d)
        for L in range(cfg.layers):
            b = f"blk.{L}."
            self._add(L, "aqkv", [("q", (b + "attn_q.weight",), q), ("k", (b + "attn_k.weight",), kv), ("v", (b + "attn_v.weight",), kv)], H)
            self._add(L, "aout", [("out", (b + "attn_output.weight",), column_rows(H))], cfg.heads * d)
            R = self.R[self.fmt(b + "ffn_gate.weight")]
            self._add(L, "gu", [("gu", (b + "ffn_gate.weight", b + "ffn_up.weight"), gate_up_rows(I, R))], H)
            self._add(L, "down", [("down", (b + "ffn_down.weight",), column_rows(H))], I)
            self._add(L, "read", [("read", (b + "dspine_read.weight",), column_rows(cfg.code))], H)
            self._add(L, "write", [("write", (b + "dspine_write.weight",), column_rows(H))], cfg.rank)
        q, s, v = rank_rows(cfg.rank)
        self._add(-1, "pack", [("q", ("dspine_gate.weight",), q), ("s", ("dspine_pred_gate.weight",), s),
                               ("v", ("dspine_prev.weight",), v)], cfg.code)
        self._place()
        self.ikv: dict[int, Region] = {}
        for L in range(cfg.layers):
            r = self.region(L, "aqkv")
            blocks = r.blocks[1:]
            rt = r.blocks[0].tiles
            self.ikv[L] = Region(L, "ikv", blocks, r.n_kc, r.kc_group, r.tile_bytes, r.kc,
                                 offset=r.offset + rt * r.n_kc * r.tile_bytes, col_stride=r.col_stride)
