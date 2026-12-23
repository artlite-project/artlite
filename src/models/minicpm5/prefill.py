"""The prefill of a MiniCPM5 model (``prefill.flash_moe``: the loop) on its decode overlay
(``overlay.MiniCPM5Overlay``), in chunks of ``SIZES``: ``SMALL``, multiples of 256 up to 2048, then 4096 (the attention
in two parts of 2048: 64 passes of 32 queries each). What is MiniCPM5's:

- one kind of attention layer: NeoX RoPE on all 64 pairs, the 16 query heads of a KV head on four columns
  (``prefill.attn.GroupAttnOperator``), an output gate per value, whose sigmoids the prep writes beside the Q units;
- the dense layer 0, then MoE layers: an ungated shared expert, the 16 of 160 experts with the largest sigmoid + a bias
  per expert, weighted by their sigmoids over the sum, times the file's scale (``moe.plan.route``).

The prep's and the attention's designs hold for every chunk size: their cores read their item's tokens from ``PREP_T``
and ``FLASH_T``, so a chunk size adds only runtime sequences to the library."""

from typing import Any

from artlite.moe.prefill import MoEPrefill
from artlite.prefill import attn as PA
from artlite.prefill import gemm as PG
from artlite.prefill.flash_moe import FlashMoePrefill

from .overlay import KV_PAD, MiniCPM5Overlay

SIZES = FlashMoePrefill.SMALL + tuple(range(FlashMoePrefill.SUB, FlashMoePrefill.ATTN_T + 1, FlashMoePrefill.SUB)) \
    + (4096,)  # chunk sizes
PREP_T, FLASH_T = "pp_t", "pa_t"  # the scratchpad parameters of a prep's and a flash attention's tokens


class MiniCPM5Prefill(FlashMoePrefill):
    """The prefill of an overlay (its layers) in chunks of the sizes ``CHUNKS`` (those within the overlay's caches);
    ``run`` runs one (module docstring)."""

    MAX_T, NAME, KV_PAD, CHUNKS = SIZES[-1], "minicpm5_prefill", KV_PAD, SIZES
    MOE = MoEPrefill
    # the time model's constants (``layer_seconds``): a ConfigureOp, per sub-chunk a byte of a layer's weights, a cache
    # record a flash attention pass streams and the rest of a pass; an MoE layer's experts per byte of their weights and
    # of their rows
    CFG_S, WEIGHT_S, RECORD_S, PASS_S = 0.111e-3, 4.7e-11, 0.131e-6, 20e-6
    MOE_WEIGHT_S, MOE_ROW_S = 1.61e-11, 1.12e-11

    def _shape(self, overlay: MiniCPM5Overlay) -> PA.Shape:
        ov = overlay
        return PA.Shape(ov.hd, ov.q_heads // ov.CHAIN, ov.kp, ov.T, 1, 1, per=ov.CHAIN, gp=1)

    def _prep(self, kind: str, layout: PG.Layout, T: int) -> PA.PrepOperator:
        return super()._prep(kind, layout, T, t_param=PREP_T)

    def _attn(self, kind: str, T: int, part: int = 0) -> PA.GroupAttnOperator:
        return PA.GroupAttnOperator(T=T, shape=self.shape, kv_bytes=self.kv_bytes[kind], kv_pad=self.pad, part=part,
                                    t_param=FLASH_T, periodic=True)

    def _moe_options(self) -> dict[str, Any]:
        layers = [L for L in self.layers if self.cfg.moe_layer(L)]
        return {"gating": "sigmoid", "scale": self.cfg.expert_scale,
                "bias": {L: self.ov.f32(f"blk.{L}.exp_probs_b.bias") for L in layers}}


__all__ = ["SIZES", "MiniCPM5Prefill"]
