"""The weight image of a MiniCPM5 model (``moe.image.AttentionMoeImage``): the file's tile formats over K chunks of 1024
columns (``KC``), the router's F32 rows as BFP16 planes, which fix the object size: 9216 B (16 rows of Q4_K, 10 of Q6_K,
8 of BFP16, 27 of the screened head's plane).

Per-column rows (layer L, column c; KV head h = c / 4, j = c % 4: a KV head's attention on four columns):

- "qkv": block "q" = the rows of query heads 16 h + 4 j .. + 3, "g" the same rows of ``attn_gate`` (the output gate's
  logits: a row per value of o), "k" and "v" the quarter j of K_h's rows and of V_h's (dims 32 j ..; the two make one C
  object); the rows of Q and K are the file's (NeoX pairs: dims i, i + head_dim / 2);
- "o", the dense layer 0, the MoE layers ("moe_in" with the router's rows as quads of experts, ``decode.route``; "sdown"
  [h | h]: K 512, half a chunk): ``moe.image``;
- "lm": rows vocab / 8 c .. of ``output``, a Q6_K head as its high plane (``decode.screen``)."""

import numpy as np

from artlite.decode import gemv
from artlite.decode.image import column_rows
from artlite.decode.protocol import C_LEN
from artlite.decode.screen import plane, screened
from artlite.formats import FORMATS
from artlite.gguf_model import GGUFFile
from artlite.model_config import MiniCPM5Config
from artlite.moe.image import AttentionMoeImage
from artlite.operators.design import COLS

from .decode import CHAIN

KC = 1024  # K chunk of a tile


def qkv_rows(cfg: MiniCPM5Config) -> dict[str, np.ndarray]:
    """(COLS, n) rows of the qkv phase's blocks: "q" of ``attn_q`` and ``attn_gate``, "kv" of ``attn_k`` and
    ``attn_v``."""
    hd, per = cfg.head_dim, COLS // cfg.num_key_value_heads  # (per: columns per KV head)
    h, j = np.arange(COLS) // per, np.arange(COLS) % per
    nq, nkv = hd * cfg.q_per_kv // per, hd // per  # (a column's rows)
    return {"q": (hd * cfg.q_per_kv * h + nq * j)[:, None] + np.arange(nq),
            "kv": (hd * h + nkv * j)[:, None] + np.arange(nkv)}


def check_file(gguf: GGUFFile, cfg: MiniCPM5Config, layers: list[int]) -> None:
    """What the image and its overlay need of the file for the layers ``layers``, before the layout.
    NotImplementedError: shapes, a tensor type or a tensor layout this code does not take; ValueError: a tensor the file
    lacks."""
    H, I, hd = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
    q, kv, heads = cfg.num_attention_heads, cfg.num_key_value_heads, COLS // CHAIN  # (heads: the KV heads it takes)
    if H != 2 * KC or kv != heads or 2 * hd != CHAIN * C_LEN or q not in (8 * heads, 16 * heads) or I % (64 * COLS):
        raise NotImplementedError(
            f"{gguf.path}: hidden size {H}, {q} query heads over {kv} KV heads of {hd}, a dense FFN of {I}: this code "
            f"takes a hidden size of {2 * KC}, {heads} KV heads of {CHAIN * C_LEN // 2} with 8 or 16 query heads each, "
            f"and a dense FFN in multiples of {64 * COLS}")
    E, top = cfg.n_experts, cfg.n_experts_used
    if E % 32 or not 0 < E < 256 or not 0 < top <= min(E, 16):  # (``decode.route`` with a bias)
        raise NotImplementedError(f"{gguf.path}: {top} of {E} experts per token: this code takes up to 16 of a multiple "
                                  f"of 32 below 256")
    if any(name.endswith(".moe_exps_packed.weight") for name in gguf.tensor_info):
        raise NotImplementedError(f"{gguf.path}: its experts are packed into one moe_exps_packed.weight tensor per "
                                  f"layer (the expert_major_packed layout of its les.moe.* metadata), which this code "
                                  f"does not read")
    if "output.weight" not in gguf:
        raise NotImplementedError(f"{gguf.path}: no output.weight (an LM head tied to token_embd is not supported)")
    names = ["token_embd.weight", "output_norm.weight", "output.weight"]
    for L in layers:
        parts = ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_norm"]
        if cfg.moe_layer(L):
            parts += ["ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_exps",
                      "ffn_up_exps", "ffn_down_exps"]
            names.append(f"blk.{L}.exp_probs_b.bias")
        else:
            parts += ["ffn_gate", "ffn_up", "ffn_down"]
        names += [f"blk.{L}.{part}.weight" for part in parts]
    for name in names:
        if name not in gguf:
            raise ValueError(f"{gguf.path}: no tensor {name}")
        _, qtype, _, nbytes = gguf.tensor_info[name]
        if nbytes is None:
            raise NotImplementedError(f"{gguf.path}: {name}: GGUF tensor type {qtype} is not supported")


class MiniCPM5Image(AttentionMoeImage):
    """The weight image of a minicpm5_moe GGUF file (layers: the layers to lay out, default all; vocab: LM rows, default
    the vocabulary padded to whole C objects per column). ``screen``: the LM head is its high plane (``decode.screen``).
    A file it cannot take: ``check_file``'s errors, NotImplementedError for a tile format without a decode kernel."""

    def __init__(self, gguf: GGUFFile, cfg: MiniCPM5Config | None = None, *, layers: list[int] | None = None,
                 vocab: int | None = None):
        cfg = cfg or MiniCPM5Config.from_gguf(gguf)
        H = cfg.hidden_size
        check_file(gguf, cfg, list(range(cfg.num_hidden_layers)) if layers is None else layers)
        if vocab is None:
            vocab = -(-cfg.vocab_size // (COLS * C_LEN)) * COLS * C_LEN
        super().__init__(gguf, cfg, layers=layers, kc=KC, payload=H, tile_bytes=FORMATS["BFP16"].tile_bytes(KC // 256),
                         vocab=vocab)
        assert self.vocab % COLS == 0, self.vocab
        for L in self.layers:
            self._layer(L)
        self.lm = lm = "output.weight"
        self.screen = screened(self.qtype(lm), self.formats())
        rows = column_rows(self.vocab)
        self._norm(-1, "lm")
        self._add(-1, "lm", [("lm", (lm,), np.where(rows < cfg.vocab_size, rows, -1),
                              *((plane(self.qtype(lm)),) if self.screen else ()))], H)
        self._place()
        missing = sorted(f for f in self.formats() if not gemv.supported(f, self.nsb))
        if missing:
            raise NotImplementedError(f"{gguf.path}: {', '.join(missing)} tiles: the decode GEMV has no kernels "
                                      f"for them")

    def qkv_blocks(self, L: int) -> list[tuple]:
        rows = qkv_rows(self.cfg)
        return [(n, (f"blk.{L}.attn_{t}.weight",), rows["q" if n in ("q", "g") else "kv"])
                for n, t in (("q", "q"), ("g", "gate"), ("k", "k"), ("v", "v"))]
