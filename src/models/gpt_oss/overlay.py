"""A gpt-oss model on its decode overlay (``gpt_oss/decode.py``): buffers, the transaction of a step of S <= 4 token slots,
the step.

The phases and their transfers are ``artlite.moe.overlay``'s; here: the attention's a column per KV head with its 8 query
heads (one sub-step of up to 4 slots), every layer an MoE without a shared expert; the hidden state padded from 2880 to 3072
channels (``gpt_oss.image``); the router's biases in the route objects as they are.

Scores: q and k carry YaRN's attention factor m (``GptOssConfig.rope_scale``) in the model; here the scores' constant
holds m^2 (``_attention_scale``), and the cached K are the rotated ones without it, as the prefill writes them.

The KV caches (KV): per layer and KV head linear groups of kp + 1 objects of the tile size T (``decode.kv``: 128 positions
per group at head_dim 64), a sliding-window layer's (128 keys) after a guard of the window's groups; then per layer and KV
head a ring of two slots of T bytes with the exact V values of the open records (``decode.vring``). Past ``WRAP`` groups of
capacity a sliding-window layer's cache is a ring of ``WRAP`` groups (``CacheKind.wrap``).

Several sequences (``sequences``: each one's caches and rings in a separate KV buffer, ``ModelOverlay.select``): a
step's slots may belong to several of them (``step``'s parts), with each sequence's slots in a separate sub-step.
"""

import math
from typing import Any

import numpy as np

from artlite.decode import gemv
from artlite.decode.attn import Attn, rope_tables, score_bits
from artlite.decode.attn_overlay import CacheKind, CacheUse
from artlite.decode.model import paged_formats
from artlite.decode.protocol import F_BIAS, F_RBIAS, SLOTS
from artlite.decode.screen import Screen, Screened
from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig
from artlite.moe.image import expert_downs, tall_formats
from artlite.moe.overlay import FLAGS, AttentionMoeOverlay
from artlite.overlay import WeightBuffer

from .decode import GptOssDecodeOperator
from .image import VK, GptOssImage

KV_PAD = 8192  # positions past the caches (the last layer's): the prefill's slices of a cache
WRAP = 128  # groups of a sliding-window cache's ring (16384 positions: two of the prefill's largest chunks), past which
# capacity it is one
KINDS = ("swa", "full")  # the cache kinds: token object t = SLOTS kind + a, of the sub-step from slot a on


class GptOssOverlay(AttentionMoeOverlay):
    """A gpt-oss GGUF model on its decode overlay. ``layers``: the layers to run (default: all; tests run slices; the first
    one reads x), ``vocab``: LM rows (default: the padded vocabulary), ``max_positions``: the caches' capacity, ``kv_k``:
    the caches' K precision ("single": one bfp16 block per 8 dims, "hilo": hi + lo blocks), ``weights``: the image's
    buffer allocated ahead; ``wrap``: the sliding-window caches' ring (groups; 0: linear; default: ``WRAP`` past that
    capacity); ``sequences``: the sequences whose caches the device holds (``ModelOverlay.select``)."""

    CONFIG, IMAGE = GptOssConfig, GptOssImage
    KV_PAD = KV_PAD
    image: GptOssImage

    def __init__(self, gguf: GGUFFile, *, layers: list[int] | None = None, vocab: int | None = None,
                 max_positions: int = 4096, kv_k: str = "hilo", weights: WeightBuffer | None = None,
                 wrap: int | None = None, sequences: int = 1):
        super().__init__(gguf, layers=layers, vocab=vocab, kv_k=kv_k, weights=weights, sequences=sequences)
        cfg, img = self.cfg, self.image
        self.H = VK  # (the hidden state padded: ``step``)
        fmts = img.formats()
        missing = sorted(f for f in fmts if not gemv.supported(f, img.nsb))
        if missing:
            raise NotImplementedError(f"{', '.join(missing)} tiles: the decode GEMV has no kernels for them")
        self.hd, self.q_heads = cfg.head_dim, cfg.q_per_kv
        self.at = at = Attn(hds=(self.hd,), rot=(self.hd // 2, self.hd // 2), chain=self.CHAIN, heads=self.q_heads,
                            kp=self.kp, eps=cfg.rms_norm_eps, a_bytes=self.T, sinks=True, moe=True,
                            acc=4 * (SLOTS * cfg.hidden_size + 32))
        self.op = GptOssDecodeOperator(width=cfg.hidden_size, rows={f: img.R[f] for f in sorted(fmts)}, tile_bytes=self.T,
                                       eps=cfg.rms_norm_eps, attn=at, moe=(cfg.n_experts, cfg.n_experts_used),
                                       gate_up=img.gate_up_tiles(), paged=paged_formats(gguf, fmts), tall=tall_formats(img),
                                       downs=expert_downs(img))
        if img.screen:
            self.screen = Screen(gguf, img.lm, self.f32("output_norm.weight"), cfg.rms_norm_eps,
                                 min(self.vocab, cfg.vocab_size))
        self.pg = at.pg[self.hd]  # positions per cache group
        self.guard = -(-(cfg.sliding_window - 1) // self.pg)  # (groups before a sliding-window cache's first one)
        full = -(-max_positions // self.pg)
        self.max_positions = full * self.pg
        wrap = (WRAP if full > WRAP else 0) if wrap is None else wrap
        assert not wrap or self.guard < wrap < full, (wrap, full)
        self.kinds = (CacheKind(hd=self.hd, pg=self.pg, groups=self.guard + (wrap or full), guard=self.guard,
                                window=cfg.sliding_window, wrap=wrap),
                      CacheKind(hd=self.hd, pg=self.pg, groups=full))
        self.uses = {L: CacheUse(kind=KINDS.index(cfg.kinds[L]), source=L, ring=L) for L in self.layers}
        self.period = self.pg  # (the steps' sub-steps repeat with the groups)
        self.inv_freq = cfg.rope_inv_freq()
        self._plan()

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """(the route objects' biases: ``moe.steps``)"""
        super()._load()
        act = self.dev.view("ACT")
        for L in self.xch:
            off, b = self.moe_steps.bias_write(L, self.f32(f"blk.{L}.ffn_gate_inp.bias"), centred=False)
            act[off:off + b.size] = b

    def _flags(self, L: int, name: str) -> int:
        """(the qkv phase's biases: its tiles', the attention output's)"""
        return FLAGS[name] | (F_BIAS | F_RBIAS if name == "qkv" else 0)

    def _attention_scale(self, L: int) -> tuple[int, int]:
        """(YaRN's attention factor on q and k: module docstring)"""
        return score_bits(self.cfg.rope_scale ** 2 / math.sqrt(self.hd))

    def _sinks(self, L: int, h: int) -> np.ndarray:
        """(KV head h's query heads 8 h .. 8 h + 7: their sinks times log2 e)"""
        sk = np.asarray(self.gguf.tensor(f"blk.{L}.attn_sinks.weight").dequantize(), np.float64).reshape(-1)
        return (sk[self.q_heads * h:self.q_heads * (h + 1)] / math.log(2)).astype(np.float32)

    # ------------------------------------------------------------------
    # The per-step words, x
    # ------------------------------------------------------------------

    def _rope(self, kind: int, positions: list[int]) -> np.ndarray:
        return rope_tables(self.inv_freq, positions, self.hd // 2)

    def _lm_x(self, S: int) -> np.ndarray:
        """(without the padding channels)"""
        return np.ascontiguousarray(super()._lm_x(S)[:, :self.cfg.hidden_size])

    def step(self, x: np.ndarray, *args: Any, **kw: Any) -> np.ndarray | Screened | None:
        """(x: (S, hidden), padded with zeros here, or (S, VK))"""
        x = np.atleast_2d(np.asarray(x, np.float32))
        return super().step(np.pad(x, ((0, 0), (0, VK - x.shape[1]))), *args, **kw)


__all__ = ["KV_PAD", "WRAP", "GptOssOverlay"]
