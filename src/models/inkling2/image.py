"""The weight image of an Inkling 2 model (``decode.image.NormedImage``): the file's tile formats over K chunks of 1024
columns (``KC``), objects of 9216 B (Q8_0's 8 rows, NVFP4's and Q4_0's 16, Q5_K's and Q5_0's 13, Q5_1's 12, BFP16's
8); an input of the hidden 2304 (2 chunks and a quarter) is a ``Region.qt`` region (the row tiles in groups of 4 sharing
a tail tile: no zero super-blocks but in a block's last group of fewer row tiles).

Column-major: a column's regions of a physical layer in a visit's order (the loop core's 3 passes stream the same
regions), each normed phase's norm-weight objects before its tiles, the experts' slabs after the layers. Column c
holds KV head c's attention (its query heads 3 c .. 3 c + 2) and the residual's channels 288 c .. (``H8``). Per layer
L:

- "inkq" (L > 0; and the LM head's): the residual stream's queries object (``ink_queries``): the column's slices of the
  layer's depth-mix queries of its attention input (1, or 3 on a full layer), then of its 4 message queries (loop layers),
  fp32 [query][288]: the visit before reads it for the partial sums of this visit's mixes;
- loop layers, per stream s of q, k, v: "d<s>a", "d<s>b" (the halves of the controller's down, 64 rows of K 4608: the
  mix's columns, the message's; rows 8 c .. of each column as two BFP16 planes, B_PAIR; normed without weights: their
  norm-weight objects ones); then, per stream again, "ctl_<s>" (the blend's: the column's rows of the forget and gain
  matrices, bf16 [288][64] each, 4 objects each: ``ctl_objects``);
- "q" (normed: ``attn_norm``, a full layer's ``attn_q_inp_norm``): blocks "q" (``attn_q`` rows 384 c ..), "gate"
  (``attn_gate`` rows 384 c ..), "r" (``attn_rel`` rows 48 c ..), "sink" (``attn_sink_proj`` rows 3 c .., two planes);
- "k" (``attn_norm`` / ``attn_k_inp_norm``): "k" (``attn_k`` rows 128 c ..), a full layer's "kd" (``attn_k_conv_proj``
  rows 4 c .., two planes); "v" likewise;
- "o" (``attn_output`` rows 288 c .., K 3072);
- "inkf", "inkfq": the residual stream's objects of the o phase (``decode.protocol.F_INK``): the attention's post-conv
  taps (bf16 [4][288]), the FFN mix's query (fp32 [288]) (``ink_objects``);
- loop layers: "dffna", "dffnb", "ctl_ffn" (the FFN stream's controller);
- "router" (``ffn_norm``): the router's rows of the column's experts 16 c .., two planes (fp32 logits: B_PAIR);
- "inkc": the residual stream's object of the combine: the FFN's post-conv taps.

The BF16 tensors read as two planes (sink, the tap deltas) are substituted by F32 copies of theirs (exact: ``_own``).

The experts (``EXPERT_UNITS``): an expert's h (``expert_ffn`` 1152) in units of 512, 512 and 128 channels; unit u of
expert e has its gate / up rows ("exp_gu<u>": [8 gate | 8 up] windows over K 2304, whole windows in a tail group,
``unit_gu_rows``) and its down's rows over the unit's K slice ("exp_dn<u>": every hidden row of the expert, then padding
rows up to a whole tile of the last unit, ``Block.kslice``, as row groups of kc / 512 = 2 or kc / 128 = 8 rows: the last
unit's of half a super-block each). The six slab regions back to back per expert: expert e's units are one run of the
image.

"lm": rows vocab / 8 c .. of ``output`` (the vocabulary padded to whole C objects per column; rows past the file's
vocabulary zero), screened (``decode.screen``: the Q8_0 head's high plane, Q8_0H). With a drafter (``listed``: the
tokens whose logits it takes) their rows are first in every column, the other tokens' after them (``decode.head``), so
that the drafter's block reads a prefix of each column (``head_region``); the model's logits come back in id order
(``order``).
"""

from dataclasses import replace

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode.head import head_rows, lm_order
from artlite.decode.image import NormedImage, column_rows, f32_planes, group_rows
from artlite.decode.protocol import C_LEN, MAX_K
from artlite.decode.screen import plane, screened
from artlite.formats import FORMATS
from artlite.gguf_model import GGUFFile, QTensor
from artlite.model_config import InklingConfig
from artlite.operators.design import COLS

KC = 1024  # K chunk of a tile
EXPERT_UNITS = ((0, 512), (512, 512), (1024, 128))  # an expert's units: (first channel of h, channels)
CTL_RANK = 64  # (the controllers' gate_rank: ``InklingConfig.gate_rank``)
PLANES = ("sink", "kd", "vd")  # the blocks of BF16 tensors read as two planes


def unit_gu_rows(E: int, F: int, h0: int, n: int, R: int, qg: int = KC // 256) -> np.ndarray:
    """(E, rows) of ``ffn_gate_up_exps`` (expert e's rows e 2 F .., gate then up) of a unit: its outputs h0 .. h0 + n as
    [8 gate | 8 up] windows of 16 rows in order, in tail groups of qg row tiles of R rows (``Region.qt``) of qg R / 16
    windows each (NVFP4's and Q4_0's 16-row tiles 4, Q8_0's 8-row ones 2, Q5_K's 13-row ones 3: its group's last 4 rows
    padding, -1); a unit's last group of fewer windows (Q5_K's) ends in padding rows."""
    W, nw = n // 8, qg * R // 16
    p = np.arange(qg * R)  # (a group's rows)
    w = np.arange(-(-W // nw))[:, None] * nw + p // 16  # (groups, qg R): a row's window
    rows = 2 * F * np.arange(E)[:, None, None] + h0 + 8 * w + p % 8 + F * (p % 16 // 8)
    return np.where((p < 16 * nw) & (w < W), rows, -1).reshape(E, -1)


def unit_k(n: int) -> int:
    """The K of a unit's down tiles' row groups: its n columns (512: groups of 2 rows a tile row; 128: 8, half
    super-blocks each)."""
    assert KC % n == 0 and n % 128 == 0, n
    return n


class InklingImage(NormedImage):
    """The weight image of an Inkling 2 GGUF file (module docstring; layers: the physical layers to lay out, default
    all; vocab: LM rows, default the padded vocabulary; listed: the tokens, ascending, a multiple of 8 of them, whose
    LM rows are first in every column, default none)."""

    def __init__(self, gguf: GGUFFile, cfg: InklingConfig | None = None, *, layers: list[int] | None = None,
                 vocab: int | None = None, listed: np.ndarray | None = None):
        cfg = cfg or InklingConfig.from_gguf(gguf)
        H = cfg.hidden_size
        if vocab is None:
            vocab = -(-cfg.vocab_padded // (COLS * C_LEN)) * COLS * C_LEN
        super().__init__(gguf, cfg, layers=layers, kc=KC, payload=MAX_K,
                         tile_bytes=FORMATS["BFP16"].tile_bytes(KC // 256), vocab=vocab, qtails=True)
        assert cfg.num_key_value_heads == COLS and H % (8 * COLS) == 0 and cfg.gate_rank == CTL_RANK, cfg
        assert sum(n for _, n in EXPERT_UNITS) == cfg.expert_ffn, cfg.expert_ffn
        self.h8 = H // COLS
        for L in self.layers:
            self._layer(L)
        self._ink(-1, "inkq", 1)
        for L in self.layers:
            self._experts(L)
        self.lm = lm = "output.weight"
        self._norm(-1, "lm")
        # (the Q8_0 head as its high plane, the logits that matter exactly on the host: ``decode.screen``; every format
        # of the design a code page: UD-Q4_K_M's five fit their slot)
        self.screen = screened(self.qtype(lm), self.formats(), opt_in=True, max_formats=None)
        rows = column_rows(self.vocab)
        self.listed = listed
        if listed is not None:
            rows = head_rows(self.vocab, listed, np.empty(0, np.int64))
            self.order = lm_order(rows, len(listed) // COLS, 0)[:min(self.vocab, cfg.vocab_size)]
        self._add(-1, "lm", [("lm", (lm,), np.where(rows < cfg.vocab_size, rows, -1),
                              *((plane(self.qtype(lm)),) if self.screen else ()))], H)
        self._place()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def loop_layer(self, L: int) -> bool:
        """Whether layer L is the loop core's (its visits of passes 2, 3 have controllers)."""
        return self.cfg.core_start <= L < self.cfg.core_end

    def queries(self, L: int) -> int:
        """The depth-mix queries of layer L's attention input (0: layer 0's, the normed embedding; L = -1: the output's)."""
        if L < 0:
            return 1
        return 0 if L == 0 else (1 if self.cfg.kinds[L] == "swa" else 3)

    def _ink(self, L: int, name: str, n: int) -> None:
        """A data region of n objects of the residual stream's (``ink_objects``)."""
        self._add_data(L, name, n * self.tile_bytes)

    def _layer(self, L: int) -> None:
        cfg, b = self.cfg, f"blk.{L}."
        H, hd, swa = cfg.hidden_size, cfg.head_dim, cfg.kinds[L] == "swa"
        nq, rl = cfg.q_per_kv, cfg.rel_length
        cols = np.arange(COLS)[:, None]
        if L > 0:
            self._ink(L, "inkq", 1)
        loop = self.loop_layer(L)
        if loop:  # (all downs, then all blends' rows: ``overlay.InklingOverlay.phases``)
            for s in "qkv":
                self._ctl_down(L, s)
            for s in "qkv":
                self._ctl_blend(L, s)
        heads = (nq * cols + np.arange(nq)[None])  # (COLS, 3)
        q_rows = (hd * heads[..., None] + np.arange(hd)).reshape(COLS, -1)
        self._norm(L, "q")
        self._add(L, "q", [("q", (b + "attn_q.weight",), q_rows), ("gate", (b + "attn_gate.weight",), q_rows),
                           ("r", (b + "attn_rel.weight",), rl * nq * cols + np.arange(rl * nq)[None]),
                           ("sink", (self._f32(b + "attn_sink_proj.weight"),), f32_planes(heads))], H)
        for s in "kv":
            parts = [(s, (b + f"attn_{s}.weight",), hd * cols + np.arange(hd)[None])]
            if not swa:  # (the taps' per-token deltas: conv_taps per KV head)
                taps = cfg.conv_taps
                parts.append((s + "d", (self._f32(b + f"attn_{s}_conv_proj.weight"),),
                              f32_planes(taps * cols + np.arange(taps)[None])))
            self._norm(L, s)
            self._add(L, s, parts, H)
        self._add(L, "o", [("o", (b + "attn_output.weight",), column_rows(H))], cfg.num_attention_heads * hd)
        self._ink(L, "inkf", 1)
        self._ink(L, "inkfq", 1)
        if loop:
            self._ctl_down(L, "ffn")
            self._ctl_blend(L, "ffn")
        E = cfg.n_experts
        mine = E // COLS * cols + np.arange(E // COLS)[None]  # (the column's experts)
        self._norm(L, "router")
        self._add(L, "router", [("router", (b + "ffn_gate_inp.weight",), f32_planes(mine))], H)
        self._ink(L, "inkc", 1)

    def _ctl_down(self, L: int, s: str) -> None:
        """A loop layer's controller of stream s (module docstring): its down's halves (the mix's columns, the message's:
        rows CTL_RANK / 8 c .. as planes, normed without weights)."""
        r, H = CTL_RANK // COLS, self.cfg.hidden_size
        name = self.cfg.ctrl_tensor(L, s, "down")
        rows = f32_planes(r * np.arange(COLS)[:, None] + np.arange(r)[None])
        for h, part in enumerate("ab"):
            self._norm(L, f"d{s}{part}")
            self._add(L, f"d{s}{part}", [(f"d{s}{part}", (self._f32_cols(name, H * h, H),), rows)], H)

    def _ctl_blend(self, L: int, s: str) -> None:
        """A loop layer's controller of stream s: its blend's rows."""
        self._ink(L, f"ctl_{s}", 2 * self.ctl_objects())

    def _experts(self, L: int) -> None:
        """Layer L's expert slabs (module docstring)."""
        cfg, b = self.cfg, f"blk.{L}."
        E, F, H = cfg.n_experts, cfg.expert_ffn, cfg.hidden_size
        gu, dn = b + "ffn_gate_up_exps.weight", b + "ffn_down_exps.weight"
        down = H * np.arange(E)[:, None] + np.arange(H)[None]  # (E, H): expert e's rows of the down
        R = self.R[self.fmt(dn)]
        # (every unit's tiles hold as many rows, those of the smallest's: its tile is the prefill's pass of the others')
        per = KC // min(n for _, n in EXPERT_UNITS) * R
        down = np.pad(down, ((0, 0), (0, -H % per)), constant_values=-1)
        for u, (h0, n) in enumerate(EXPERT_UNITS):
            self._add_slab(L, f"exp_gu{u}", [("gu", (gu,), unit_gu_rows(E, F, h0, n, self.R[self.fmt(gu)]))], H)
            K = unit_k(n)
            self._add_slab(L, f"exp_dn{u}", [("down", (dn,), group_rows(down, R, KC // K))], K, G=KC // K)
            r = self.slabs[-1]
            r.blocks[0] = replace(r.blocks[0], kslice=(h0, n))

    def _f32(self, name: str) -> str:
        """A BF16 tensor read as two planes: its F32 copy (exact; ``_own``)."""
        if name not in self._own:
            t = self.gguf.tensor(name)
            raw = np.ascontiguousarray(np.asarray(t.dequantize(), np.float32).reshape(t.rows, t.cols))
            self._own[name] = QTensor(name=name, qtype="F32", rows=t.rows, cols=t.cols, raw=raw)
        return name

    def _f32_cols(self, name: str, c0: int, n: int) -> str:
        """Columns c0 .. c0 + n of an F32 tensor as a separate tensor (``_own``)."""
        key = f"{name}[{c0}:{c0 + n}]"
        if key not in self._own:
            t = self.gguf.tensor(name)
            raw = np.asarray(t.dequantize(), np.float32).reshape(t.rows, t.cols)[:, c0:c0 + n]
            self._own[key] = QTensor(name=key, qtype="F32", rows=t.rows, cols=n, raw=np.ascontiguousarray(raw))
        return key

    def norms(self, L: int, name: str) -> tuple[str | None, None]:
        """(w1, None): the RMSNorm of a normed phase's input (module docstring; a controller's down halves: none, ones)."""
        if L < 0:
            return "output_norm.weight", None
        if name.startswith("d") and name[-1] in "ab":
            return None, None
        if name == "router":
            return f"blk.{L}.ffn_norm.weight", None
        if self.cfg.kinds[L] == "swa":
            return f"blk.{L}.attn_norm.weight", None
        return f"blk.{L}.attn_{name}_inp_norm.weight", None

    # ------------------------------------------------------------------
    # The residual stream's objects
    # ------------------------------------------------------------------

    def ctl_objects(self) -> int:
        """Objects of a controller matrix's column rows (bf16 [288][64])."""
        return -(-self.h8 * CTL_RANK * 2 // self.tile_bytes)

    def _slices(self, v: np.ndarray, dtype: type) -> np.ndarray:
        """(COLS, n, h8): each column's slices of the vectors v (n, hidden)."""
        v = np.asarray(v, np.float32).reshape(-1, self.cfg.hidden_size)
        return v.reshape(v.shape[0], COLS, self.h8).transpose(1, 0, 2).astype(dtype)

    def ink_queries(self, L: int) -> np.ndarray:
        """(COLS, n, h8) fp32: the column slices of the queries of layer L's "inkq" (the attention mix's, then the
        messages'; L = -1: the output's)."""
        g, b = self.gguf, f"blk.{L}."
        if L < 0:
            return self._slices(g.tensor("output_res_query.weight").dequantize(), np.float32)
        qs = [np.asarray(g.tensor(b + "attn_res_query.weight").dequantize(), np.float32).reshape(-1, self.cfg.hidden_size)]
        if self.loop_layer(L):
            qs.append(self.cfg.msg_queries(g, L))
        return self._slices(np.concatenate(qs), np.float32)

    def _taps(self, name: str) -> np.ndarray:
        """A conv's taps (taps, hidden) fp32 (the file's rows: a channel's taps)."""
        return np.asarray(self.gguf.tensor(name).dequantize(), np.float32).reshape(self.cfg.hidden_size, -1).T

    def ink_objects(self, L: int, name: str) -> np.ndarray:
        """(COLS, objects, tile_bytes) uint8: each column's data of an ink region (module docstring)."""
        g, b, T = self.gguf, f"blk.{L}.", self.tile_bytes
        if name == "inkq":
            parts = [self.ink_queries(L).reshape(COLS, -1).view(np.uint8)]
        elif name == "inkf":
            parts = [self._slices(self._taps(b + "attn_post_conv.weight"), bfloat16).reshape(COLS, -1).view(np.uint8)]
        elif name == "inkfq":
            parts = [self._slices(g.tensor(b + "ffn_res_query.weight").dequantize(), np.float32).reshape(COLS, -1).view(np.uint8)]
        elif name == "inkc":
            parts = [self._slices(self._taps(b + "ffn_post_conv.weight"), bfloat16).reshape(COLS, -1).view(np.uint8)]
        else:  # (ctl_<stream>: the forget rows, then the gain rows)
            s = name.removeprefix("ctl_")
            n = self.ctl_objects()
            out = np.zeros((COLS, 2, n * T), np.uint8)
            for i, part in enumerate(("forget", "gain")):
                w = np.asarray(g.tensor(self.cfg.ctrl_tensor(L, s, part)).dequantize(), np.float32)
                w = w.reshape(self.cfg.hidden_size, CTL_RANK).astype(bfloat16).view(np.uint8)
                out[:, i, :self.h8 * CTL_RANK * 2] = w.reshape(COLS, -1)
            return out.reshape(COLS, -1, T)
        data = np.concatenate(parts, 1)
        out = np.zeros((COLS, -(-data.shape[1] // T) * T), np.uint8)
        out[:, :data.shape[1]] = data
        return out.reshape(COLS, -1, T)

    def data_objects(self, layer: int, name: str) -> np.ndarray:
        if name.startswith(("ink", "ctl_")):
            return self.ink_objects(layer, name)
        return super().data_objects(layer, name)

    def unit_offsets(self, L: int) -> list[int]:
        """Byte offsets of an expert's units in its run of layer L (and the run's bytes last)."""
        rs = [r for r in self.slabs if r.layer == L]
        out = [0]
        for u in range(len(EXPERT_UNITS)):
            out.append(out[-1] + sum(r.col_bytes for r in rs if r.name in (f"exp_gu{u}", f"exp_dn{u}")))
        return out


__all__ = ["EXPERT_UNITS", "KC", "InklingImage", "unit_gu_rows", "unit_k"]
