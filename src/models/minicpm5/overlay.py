"""A MiniCPM5 model on its decode overlay (``minicpm5/decode.py``): buffers, the transaction of a step of up to 2 token
slots, the step.

The phases and their transfers are ``artlite.moe.overlay``'s; here: the attention's a chain of 4 columns per KV head with
its 16 query heads, four at a column, a quarter of K_h and V_h each, and the gate objects, which the chains' ends take
after the caches' objects (``decode.attn``'s ``ogate``); layer 0 dense; the experts' biases in the route objects.

A design of 4 slots runs steps of at most 2 (``step_slots``): each slot routes to 16 experts, and a column's control packets
hold 5 runs of them, enough for 32 different experts, not for 48 (``decode.route.step_items``).

The KV caches (KV): per layer and KV head linear groups of kp + 1 objects of the tile size T (``decode.kv``: 64 positions per
group), then per layer and KV head a ring of two slots of T bytes with the exact V values of the open records
(``decode.vring``): 24.2 KB a position with hi + lo K.

Several sequences (``sequences``: each one's caches and rings in a separate KV buffer, ``ModelOverlay.select``): a
step's slots may belong to several of them (``step``'s parts), with each sequence's slots in a separate sub-step.
"""

import numpy as np

from artlite.decode import gemv
from artlite.decode.attn import Attn, rope_tables
from artlite.decode.attn_overlay import CacheKind, CacheUse
from artlite.decode.model import paged_formats
from artlite.decode.screen import Screen
from artlite.decode.vring import PAIR
from artlite.gguf_model import GGUFFile
from artlite.model_config import MiniCPM5Config
from artlite.moe.image import expert_formats, tall_formats
from artlite.moe.overlay import AttentionMoeOverlay
from artlite.operators.design import COLS
from artlite.overlay import WeightBuffer

from .decode import CHAIN, MiniCPM5DecodeOperator
from .image import MiniCPM5Image

KV_PAD = 8192  # positions past the caches (the last layer's): the prefill's slices of a cache


class MiniCPM5Overlay(AttentionMoeOverlay):
    """A minicpm5_moe GGUF model on its decode overlay. ``layers``: the layers to run (default: all; tests run slices; the
    first one reads x), ``vocab``: LM rows (default: the padded vocabulary), ``max_positions``: the caches' capacity,
    ``kv_k``: the caches' K precision ("single": one bfp16 block per 8 dims, "hilo": hi + lo blocks), ``weights``: the
    image's buffer allocated ahead; ``sequences``: the sequences whose caches the device holds (``ModelOverlay.select``)."""

    CONFIG, IMAGE = MiniCPM5Config, MiniCPM5Image
    KV_PAD = KV_PAD
    CHAIN = CHAIN

    def __init__(self, gguf: GGUFFile, *, layers: list[int] | None = None, vocab: int | None = None,
                 max_positions: int = 4096, kv_k: str = "hilo", weights: WeightBuffer | None = None, sequences: int = 1):
        super().__init__(gguf, layers=layers, vocab=vocab, kv_k=kv_k, weights=weights, sequences=sequences)
        cfg, img = self.cfg, self.image
        assert cfg.num_key_value_heads * CHAIN == COLS
        fmts = img.formats()
        missing = sorted(f for f in fmts if not gemv.supported(f, img.nsb))
        if missing:
            raise NotImplementedError(f"{', '.join(missing)} tiles: the decode GEMV has no kernels for them")
        self.hd, self.q_heads = cfg.head_dim, cfg.q_per_kv
        self.at = at = Attn(hds=(self.hd,), rot=(self.hd // 2,), chain=CHAIN, heads=self.q_heads, kp=self.kp,
                            eps=cfg.rms_norm_eps, a_bytes=self.T, moe=True, ogate=True, pairs=True, wide=True)
        experts, downs = expert_formats(img)
        self.op = MiniCPM5DecodeOperator(hidden=self.H, rows={f: img.R[f] for f in sorted(fmts)}, tile_bytes=self.T,
                                         eps=cfg.rms_norm_eps, attn=at, moe=(cfg.n_experts, cfg.n_experts_used),
                                         scale=cfg.expert_scale, gu_win=not img.gu_rows() <= {16}, split=img.split,
                                         paged=paged_formats(gguf, fmts, wide=max(img.R[f] for f in fmts) > 16),
                                         tall=tall_formats(img), experts=experts, downs=downs)
        if img.screen:
            self.screen = Screen(gguf, img.lm, self.f32("output_norm.weight"), cfg.rms_norm_eps,
                                 min(self.vocab, cfg.vocab_size))
        self.pg = at.pg[self.hd]  # positions per cache group
        self.max_positions = -(-max_positions // self.pg) * self.pg
        self.kinds = (CacheKind(hd=self.hd, pg=self.pg, groups=self.max_positions // self.pg),)
        self.uses = {L: CacheUse(kind=0, source=L, ring=L) for L in self.layers}
        self.period = PAIR
        self.inv_freq = cfg.rope_inv_freq()
        self._plan()

    def _load(self) -> None:
        """(the route objects' biases: ``moe.steps``)"""
        super()._load()
        act = self.dev.view("ACT")
        for L in self.xch:
            off, b = self.moe_steps.bias_write(L, self.f32(f"blk.{L}.exp_probs_b.bias"))
            act[off:off + b.size] = b

    def _rope(self, kind: int, positions: list[int]) -> np.ndarray:
        return rope_tables(self.inv_freq, positions, self.hd // 2)


__all__ = ["KV_PAD", "MiniCPM5Overlay"]
