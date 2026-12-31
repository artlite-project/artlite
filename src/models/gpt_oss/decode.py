"""The gpt-oss decode overlay: the shared decode overlay (``decode.design``: per column the main and helper cores and their
GEMV phases on the image's tiles, ``gpt_oss.image``) with the attention cores and the MoE layers:

- the model's 2880 hidden channels in 3072 (``width``: zeros past them), 384 a column; packed inputs (``packed_slots``) and
  token objects (``tok``); pre-norm residual updates (``F_RESID``, ``F_EMITR``);
- the matmuls' biases, which end their tiles (``row_bias``); the attention output's in the qkv phase's norm-weight object;
- the attention cores (c, 5) (``decode.attn``): a column per KV head with its 8 query heads of 64 dims (32 query rows: a
  step of 4 slots in one sub-step), all pairs rotated, no norms, the heads' sinks; o and the KV records out on D (shim
  S2MM 1); their program as code pages (``AttentionDecodeOperator.PAGES``);
- the MoE layers (``decode.design``'s "MoE", ``moe.steps``): the routing's top 4 of 32 by logit + bias, weighted by their
  softmax (``decode.route``), no shared expert; an expert half in three parts of 480 channels (``parts``); an expert's
  unit h = g sigmoid(1.702 g) (u + 1) of the clamped g, u (``act`` "gelu_quick", ``clip``); acc in the attention
  workspace (``AttentionDecodeOperator.ACC_AT``), K groups of 3072 (the side chunk next to them);
- the tile formats' kernels as code pages beside the attention's (``paged``).

Phases and buffers: ``gpt_oss/overlay.py``.
"""

from artlite.decode import gemv
from artlite.decode.attn import Attn
from artlite.decode.attn_operator import AttentionDecodeOperator

from .image import PARTS, VK

CLIP = 7.0  # the bound of an expert's gate and up outputs


class GptOssDecodeOperator(AttentionDecodeOperator):
    """The gpt-oss decode overlay design (module docstring): ``width``: the hidden size, ``rows``: {format: rows per tile} of
    tiles of 1024 columns (``tile_bytes``); ``attn``: the attention cores' shapes; ``moe``: the MoE layers' experts and
    experts per token; ``options``: the formats' (``paged``, ``tall``, ``downs``, ``gate_up``:
    ``DecodeOverlayOperator``)."""

    PREFIX = "god"
    CHAIN = 1
    ATTN_A_DEPTH = 1  # (32 query rows: the attention core's L1 holds one cache object)
    PAGES = True  # (the attention cores' kernels: 32 rows, the sinks)

    def __init__(self, *, width: int, rows: dict[str, int], tile_bytes: int, eps: float, attn: Attn,
                 moe: tuple[int, int], **options: tuple):
        assert all(gemv.supported(f, 4) for f in rows), rows
        super().__init__(attn=attn, hidden=VK, width=width, rows=rows, tile_bytes=tile_bytes, eps=eps, nsb=4,
                         act="gelu_quick", clip=CLIP, parts=PARTS, row_bias=True, packed=True, tok=True, moe=moe, max_k=VK,
                         gating="softmax", shared_gate=False, bias=True, **options)


__all__ = ["CLIP", "GptOssDecodeOperator"]
