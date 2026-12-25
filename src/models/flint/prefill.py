"""The prefill of a Flint model (``prefill.flash_moe``: the loop) on its decode overlay (``overlay.FlintOverlay``), in
chunks of ``SIZES``: ``SMALL``, multiples of 256 up to 2048, then multiples of 2048 up to 8192 (the attention in parts
of 2048: a sliding-window layer's 64 passes of 32 queries). What is Flint's:

- two kinds of attention layer, each with its cos / sin table: a sliding-window layer's NeoX RoPE on all 64 pairs (its
  window of 513 positions, its cache a ring after its guard; ``prefill.attn.AttnOperator``) and a full layer's none (cos
  1, sin 0; ``GroupAttnOperator``);
- q / k RMS-normed with their weights per dim; 8 query heads a KV head, with the layer's learned sinks;
- the dense layers 0 and 1, then MoE layers: an ungated shared expert, the top 6 experts by sigmoid, renormalized.
"""

from typing import Any

from artlite.decode.dflash.overlay import DFlashOverlay
from artlite.moe.prefill import MoEPrefill
from artlite.prefill import attn as PA
from artlite.prefill import gemm as PG
from artlite.prefill.dflash import DFlashPrefill
from artlite.prefill.drafter import DrafterPrefill
from artlite.prefill.flash_moe import FlashMoePrefill, LayerKind

from .overlay import KV_PAD, FlintOverlay

SIZES = FlashMoePrefill.SMALL + tuple(range(FlashMoePrefill.SUB, FlashMoePrefill.ATTN_T + 1, FlashMoePrefill.SUB)) \
    + (4096, 6144, 8192)  # chunk sizes


class FlintPrefill(FlashMoePrefill):
    """The prefill of an overlay (its layers) in chunks of the sizes ``CHUNKS`` (those within the overlay's caches);
    ``run`` runs one; ``dflash``: a DFlash2 drafter whose rows of the prompt a chunk writes (``prefill.dflash``). The
    attention's Q and P are single panels (``prefill.attn.Shape``'s ``qp``, ``pp``): their hi + lo changed the
    next-token NLL after the prompt by nothing measurable (six 1K prompts, two of 32K: within an MoE model's noise;
    Flint's q / k norm weights reach 7.5, Qwen3's ~100) and cost the full layers' attention 1.2x at 30K; K follows the
    caches' ``kv_k``."""

    MAX_T, NAME, KV_PAD, CHUNKS = SIZES[-1], "flint_prefill", KV_PAD, SIZES
    MOE = MoEPrefill
    # the time model's constants (``layer_seconds``): a ConfigureOp, per sub-chunk a byte of a layer's weights, a cache
    # record a sliding-window attention pass streams; an MoE layer's experts per byte of their weights and of their rows
    CFG_S, WEIGHT_S, RECORD_S = 0.111e-3, 3.69e-11, 0.346e-6
    MOE_WEIGHT_S, MOE_ROW_S = 1 / 38e9, 1 / 38e9

    def __init__(self, overlay: FlintOverlay, *, dflash: DFlashOverlay | None = None):
        self.dflash = dflash
        super().__init__(overlay)

    def _shape(self, overlay: FlintOverlay) -> PA.Shape:
        ov = overlay
        return PA.Shape(ov.hd, ov.nh // 2, ov.kp, ov.T, 1, 1, per=2, sink=True)

    def _layer_kinds(self) -> dict[str, LayerKind]:
        ov, cfg = self.ov, self.cfg
        return {"swa": LayerKind(cs="CSS", inv_freq=cfg.rope_inv_freq("swa"), window=cfg.sliding_window,
                                 guard=ov.guard * self.shape.group, wrap=ov.kinds[0].wrap),
                "full": LayerKind(cs="CSF", inv_freq=cfg.rope_inv_freq("full"))}

    def _kind(self, L: int) -> str:
        return self.cfg.kinds[L]

    def _prep(self, kind: str, layout: PG.Layout,  # ty: ignore[incompatible-method-override]  # (no options here)
              T: int) -> PA.PrepOperator:
        return super()._prep(kind, layout, T, norm=True, eps=self.cfg.rms_norm_eps)

    def _moe_options(self) -> dict[str, Any]:
        return {"gating": "sigmoid"}

    def _drafters(self) -> list[DrafterPrefill]:
        return [DFlashPrefill(self.dflash, self)] if self.dflash is not None else []


__all__ = ["SIZES", "FlintPrefill"]
