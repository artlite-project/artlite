"""The prefill of a MiniCPM5 model (``prefill.flash_moe``: the loop) on its decode overlay
(``overlay.MiniCPM5Overlay``), in chunks of ``SIZES``: ``SMALL``, multiples of 256 up to 2048, then 4096. What is
MiniCPM5's:

- one kind of attention layer: NeoX RoPE on all 64 pairs, 16 query heads a KV head and an output gate per value, whose
  sigmoids the prep writes behind the Q units (``prefill.attn.GroupAttnOperator``);
- the dense layer 0, then MoE layers: an ungated shared expert, the 16 of 160 experts with the largest sigmoid + a bias
  per expert, weighted by their sigmoids over the sum, times the file's scale (``moe.plan.route``)."""

from typing import Any

from artlite.moe.prefill import MoEPrefill
from artlite.prefill import attn as PA
from artlite.prefill.flash_moe import FlashMoePrefill

from .overlay import KV_PAD, MiniCPM5Overlay

SIZES = FlashMoePrefill.SMALL + tuple(range(FlashMoePrefill.SUB, 2049, FlashMoePrefill.SUB)) + (4096,)  # chunk sizes


class MiniCPM5Prefill(FlashMoePrefill):
    """The prefill of an overlay (its layers) in chunks of the sizes ``CHUNKS`` (those within the overlay's caches);
    ``run`` runs one (module docstring)."""

    MAX_T, NAME, KV_PAD, CHUNKS, ATTN_T = SIZES[-1], "minicpm5_prefill", KV_PAD, SIZES, SIZES[-1]
    MOE = MoEPrefill
    # the time model's constants (``layer_seconds``): a ConfigureOp, per sub-chunk a byte of a layer's weights; an MoE
    # layer's experts per byte of their weights and of their rows
    CFG_S, WEIGHT_S = 0.111e-3, 4.7e-11
    MOE_WEIGHT_S, MOE_ROW_S = 1.61e-11, 1.12e-11

    def _shape(self, overlay: MiniCPM5Overlay) -> PA.Shape:
        ov = overlay
        return PA.Shape(ov.hd, ov.q_heads // ov.CHAIN, ov.kp, ov.T, 1, 1, per=ov.CHAIN, gp=1)

    def _moe_options(self) -> dict[str, Any]:
        layers = [L for L in self.layers if self.cfg.moe_layer(L)]
        return {"gating": "sigmoid", "scale": self.cfg.expert_scale,
                "bias": {L: self.ov.f32(f"blk.{L}.exp_probs_b.bias") for L in layers}}


__all__ = ["SIZES", "MiniCPM5Prefill"]
