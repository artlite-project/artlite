"""The weight image of a MiniCPM5 model (``moe.image.AttentionMoeImage``): the file's tile formats over K chunks of 1024
columns (``KC``), the router's F32 rows as BFP16 planes, which fix the object size: 9216 B (16 rows of Q4_K, 10 of Q6_K, 8
of BFP16, 27 of the screened head's plane).

Per-column rows (layer L, column c; KV head h = c / 4, j = c % 4: a KV head's attention on four columns):

- "qkv": block "q" = the rows of query heads 16 h + 4 j .. + 3, "gate" the same rows of ``attn_gate`` (the output gate's
  logits: a row per value of o), "k" and "v" the quarter j of K_h's rows and of V_h's (dims 32 j ..; the two make one C
  object); the rows of Q and K are the file's (NeoX pairs: dims i, i + head_dim / 2);
- "o", the dense layer 0, the MoE layers ("moe_in" with the router's rows as quads of experts, ``decode.route``; "sdown"
  [h | h]: K 512, half a chunk): ``moe.image``;
- "lm": rows vocab / 8 c .. of ``output``, a Q6_K head as its high plane (``decode.screen``)."""

import numpy as np

from artlite.decode.image import column_rows
from artlite.decode.protocol import C_LEN
from artlite.decode.screen import plane, screened
from artlite.formats import FORMATS
from artlite.gguf_model import GGUFFile
from artlite.model_config import MiniCPM5Config
from artlite.moe.image import AttentionMoeImage
from artlite.operators.design import COLS

KC = 1024  # K chunk of a tile


def qkv_rows(cfg: MiniCPM5Config) -> dict[str, np.ndarray]:
    """(COLS, n) rows of the qkv phase's blocks: "q" of ``attn_q`` and ``attn_gate``, "kv" of ``attn_k`` and ``attn_v``."""
    hd, per = cfg.head_dim, COLS // cfg.num_key_value_heads  # (per: columns per KV head)
    h, j = np.arange(COLS) // per, np.arange(COLS) % per
    nq, nkv = hd * cfg.q_per_kv // per, hd // per  # (a column's rows)
    return {"q": (hd * cfg.q_per_kv * h + nq * j)[:, None] + np.arange(nq), "kv": (hd * h + nkv * j)[:, None] + np.arange(nkv)}


class MiniCPM5Image(AttentionMoeImage):
    """The weight image of a minicpm5_moe GGUF file (layers: the layers to lay out, default all; vocab: LM rows, default the
    vocabulary padded to whole C objects per column). ``screen``: the LM head is its high plane (``decode.screen``)."""

    def __init__(self, gguf: GGUFFile, cfg: MiniCPM5Config | None = None, *, layers: list[int] | None = None,
                 vocab: int | None = None):
        cfg = cfg or MiniCPM5Config.from_gguf(gguf)
        H = cfg.hidden_size
        if vocab is None:
            vocab = -(-cfg.vocab_size // (COLS * C_LEN)) * COLS * C_LEN
        super().__init__(gguf, cfg, layers=layers, kc=KC, payload=H, tile_bytes=FORMATS["BFP16"].tile_bytes(KC // 256),
                         vocab=vocab)
        per = COLS // cfg.num_key_value_heads
        assert H == 2 * KC and COLS % cfg.num_key_value_heads == 0 and cfg.q_per_kv % per == 0, cfg
        assert 2 * cfg.head_dim // per == C_LEN and self.vocab % COLS == 0, cfg
        for L in self.layers:
            self._layer(L)
        self.lm = lm = "output.weight"
        self.screen = screened(self.qtype(lm), self.formats())
        rows = column_rows(self.vocab)
        self._norm(-1, "lm")
        self._add(-1, "lm", [("lm", (lm,), np.where(rows < cfg.vocab_size, rows, -1),
                              *((plane(self.qtype(lm)),) if self.screen else ()))], H)
        self._place()

    def qkv_blocks(self, L: int) -> list[tuple]:
        rows = qkv_rows(self.cfg)
        return [(n, (f"blk.{L}.attn_{n}.weight",), rows["q" if n in ("q", "gate") else "kv"]) for n in ("q", "gate", "k", "v")]
