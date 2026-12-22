"""The MiniCPM5 decode overlay: the shared decode overlay (``decode.design``: per column the main and helper cores and
their GEMV phases on the image's tiles, ``minicpm5.image``) with the attention cores and the MoE layers:

- gate / up: silu(bf16(gate)) up; pre-norm residual updates (``F_RESID``, ``F_EMITR``); packed inputs (``packed_slots``)
  and token objects (``tok``);
- the attention cores (c, 5) (``decode.attn``): a chain of 4 columns per KV head with its 16 query heads (32 query rows:
  a step of 2 slots in one sub-step), all 64 pairs rotated, no norms; the chain's end multiplies o by the sigmoids of
  the gate objects (``Attn(ogate=)``); o and the KV records out on D (shim S2MM 1); their program as code pages
  (``AttentionDecodeOperator.PAGES``);
- the MoE layers (``decode.design``'s "MoE", ``moe.steps``): the routing's top 16 of 160 by sigmoid(l) + a bias per
  expert, their weights sigmoid(l) over their sum times the model's scale (``decode.route``), an ungated shared expert,
  acc in the attention workspace (``AttentionDecodeOperator.ACC_AT``), K groups of 2048 (the side chunk next to them);
- the tile formats' kernels as code pages beside the attention's (``paged``: every format of a file of four, the
  screened LM head's plane among them).

Phases and buffers: ``minicpm5/overlay.py``.
"""

from artlite.decode import gemv
from artlite.decode.attn import Attn
from artlite.decode.attn_operator import AttentionDecodeOperator

CHAIN = 4  # columns per KV head
MAX_K = 2048  # (the MoE design's K groups: the hidden size's, ``minicpm5.image``)


class MiniCPM5DecodeOperator(AttentionDecodeOperator):
    """The MiniCPM5 decode overlay design (module docstring): ``hidden``, ``rows``: {format: rows per tile} of tiles of
    1024 columns (``tile_bytes``); ``attn``: the attention cores' shapes; ``experts``, ``used``: the MoE layers' experts
    and experts per token; ``scale``: their weights' scale; ``options``: the formats' (``paged``, ``tall``, ``experts``,
    ``downs``, ``gu_win``: ``DecodeOverlayOperator``)."""

    PREFIX = "mcd"
    CHAIN = CHAIN
    ATTN_A_DEPTH = 1  # (32 query rows: the attention core's L1 holds one cache object)
    PAGES = True  # (the attention cores' kernels: 32 rows, the chain's merge, the gate)

    def __init__(self, *, hidden: int, rows: dict[str, int], tile_bytes: int, eps: float, attn: Attn, moe: tuple[int, int],
                 scale: float, **options: object):
        assert all(gemv.supported(f, 4) for f in rows), rows
        super().__init__(attn=attn, hidden=hidden, rows=rows, tile_bytes=tile_bytes, eps=eps, nsb=4, act="silu",
                         packed=True, tok=True, moe=moe, max_k=MAX_K, gating="sigmoid", shared_gate=False, bias=True,
                         scale=scale, **options)
