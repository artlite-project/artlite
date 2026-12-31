"""The prefill of a gpt-oss model (``prefill.flash_moe``: the loop) on its decode overlay (``overlay.GptOssOverlay``), in
chunks of ``SIZES``: 128 tokens (a cache group's), multiples of 256 up to 2048, then multiples of 2048 up to 8192 (the
attention in parts of 2048). What is gpt-oss's:

- the hidden size 2880 padded to the decode's 3072 channels. The GEMMs' inputs are ones in the padding columns, where the
  weights of q, k, v and of the experts hold their biases (``gpt_oss.image``); the attention output's are added with it to
  the residual (``FlashMoePrefill.O_BIAS``), the router's to its logits on the host;
- two kinds of attention layer, a sliding-window one's cache (128 keys) after its guard; both on ``prefill.attn.AttnOperator``
  with the heads' sinks, a column per KV head with its 8 query heads. YaRN's attention factor m of q and k as m^2 in the
  scores (``Shape.logit_scale``): the cached K are rotated without it, as the decode's;
- every layer an MoE without a shared expert, the top 4 of 32 experts by logit + bias, weighted by their softmax; an
  expert half in three parts (``moe.prefill.Experts``) in chunks of 128 pairs: the memtile holds two strips of 64 rows of
  3072 columns beside the weights.
"""

from typing import Any

import numpy as np

from artlite.moe.prefill import Experts, MoEPrefill
from artlite.prefill import attn as PA
from artlite.prefill.flash_moe import FlashMoePrefill, LayerKind

from .decode import CLIP
from .image import EXPERT_PARTS, KC, PARTS
from .overlay import KV_PAD, GptOssOverlay

SIZES = (128, *range(FlashMoePrefill.SUB, FlashMoePrefill.ATTN_T + 1, FlashMoePrefill.SUB), 4096, 6144, 8192)  # chunk sizes
STEP_S = (0.0417, 0.0576, 0.0658, 0.0743)  # the decode steps of 1 .. 4 tokens (at position 1024)


class GptOssPrefill(FlashMoePrefill):
    """The prefill of an overlay (its layers) in chunks of the sizes ``CHUNKS`` (those within the overlay's caches);
    ``run`` runs one. The attention's Q are hi + lo panels (gpt-oss has no q / k norm: single ones alone put the next
    tokens three times as far from fp32's as the prefill's other roundings do), its P single ones, K follow the caches'
    ``kv_k``."""

    MAX_T, NAME, KV_PAD, CHUNKS = SIZES[-1], "gpt_oss_prefill", KV_PAD, SIZES
    MOE, FFN_NORM, O_BIAS = MoEPrefill, "post_attention_norm", True
    # the time model's constants (``layer_seconds``; chunks of 128 .. 8192 tokens at positions 0 .. 19200, within 4%): a
    # ConfigureOp, per sub-chunk a byte of a layer's weights, a cache record an attention pass streams; the experts per byte
    # of their weights and of their rows
    CFG_S, WEIGHT_S, RECORD_S = 0.111e-3, 3.69e-11, 0.462e-6
    MOE_WEIGHT_S, MOE_ROW_S = 1.41e-11, 3.24e-11

    def step_seconds(self, n: int, p0: int) -> float:
        """(steps of ``SLOTS`` tokens, then one of the rest: a prompt's last dozen tokens run in less than a chunk)"""
        full, rest = divmod(n, len(STEP_S))
        return full * STEP_S[-1] + (STEP_S[rest - 1] if rest else 0)

    def _shape(self, overlay: GptOssOverlay) -> PA.Shape:
        ov = overlay
        return PA.Shape(ov.hd, ov.q_heads, ov.kp, ov.T, 2, 1, per=1, sink=True, logit_scale=ov.cfg.rope_scale ** 2)

    def _layer_kinds(self) -> dict[str, LayerKind]:
        ov, cfg = self.ov, self.cfg
        inv = cfg.rope_inv_freq()
        return {"swa": LayerKind(cs="CS", inv_freq=inv, window=cfg.sliding_window, guard=ov.guard * self.shape.group,
                                 wrap=ov.kinds[0].wrap),
                "full": LayerKind(cs="CS", inv_freq=inv)}

    def _kind(self, L: int) -> str:
        return self.cfg.kinds[L]

    def _moe_options(self) -> dict[str, Any]:
        n = self.cfg.expert_ffn // 2 // PARTS  # (a half's outputs in a part)
        return {"experts": Experts(parts=EXPERT_PARTS, act="gelu_quick", clip=CLIP, mac_rows=2, a_half=n, width=KC),
                "logit_bias": {L: np.asarray(self.ov.gguf.tensor(f"blk.{L}.ffn_gate_inp.bias").dequantize(),
                                             np.float32).reshape(-1) for L in self.layers}}


__all__ = ["SIZES", "GptOssPrefill"]
