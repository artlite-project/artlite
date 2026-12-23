"""The Llama decode overlay: the shared decode overlay (``decode.design``: per column the main and helper cores and
their GEMV phases on the image's tiles, ``llama.image``) with Llama's options and the attention cores:

- gate / up: silu(bf16(gate)) up (the gather-LUT SiLU);
- pre-norm residual updates: each column keeps its slice of the residual stream in fp32 (``F_RESID``), the output
  projections' phases send its bf16 copy on (``F_EMITR``);
- packed inputs (``packed_slots``: the step's slots only) and token objects (``tok``: the main cores skip an
  attention's cache objects by the count of its token);
- the attention cores (c, 5) (``decode.attn``): one column per KV head (a chain of 1) with its 3 or 4 query heads, or
  with 2 KV heads (MiniCPM5 1B, 2B) a chain of 4 with 8 (32 query rows: 4 slots of one pair of records in one sub-step;
  their program as code pages), the cache's K as one or two bfp16 blocks per 8 dims (``Attn.kp``:
  ``LlamaOverlay(kv_k=)``), o and the KV records out on D (shim S2MM 1). Row 2 is free.

Phases and buffers: ``llama/overlay.py``.
"""

from artlite.decode import gemv
from artlite.decode.attn import Attn
from artlite.decode.attn_operator import AttentionDecodeOperator


class LlamaDecodeOperator(AttentionDecodeOperator):
    """The Llama decode overlay design (module docstring): ``hidden``, ``rows``: {format: rows per tile} of tiles of 1024
    columns (``tile_bytes``); ``attn``: the attention cores' shapes; ``gu_win``: the gate / up
    tiles hold fewer than 16 rows (Q5_K, Q6_K: ``DecodeOverlayOperator``); ``paged``: formats whose kernels are code
    pages; ``split``: gate / up blocks of two formats; ``tails``, ``tail_pairs``: half regions' inputs and their pairs
    of row tiles; ``rot``: rotated inputs (a PARO checkpoint's: ``DecodeOverlayOperator``)."""

    PREFIX = "l3d"

    def __init__(self, *, hidden: int, rows: dict[str, int], tile_bytes: int, eps: float, attn: Attn, gu_win: bool,
                 paged: tuple[str, ...], split: bool, tails: bool, tail_pairs: bool, rot: bool = False):
        assert all(gemv.supported(f, 4) for f in rows), rows
        self.CHAIN = attn.chain
        # (the attention cores' cache objects in L1: one arrives while the core works on the other, where the query rows
        # leave room for two)
        self.ATTN_A_DEPTH = 2 if attn.chain == 1 else 1
        self.PAGES = attn.chain > 1  # (the attention cores' kernels with 32 rows and the chain's merge)
        super().__init__(attn=attn, hidden=hidden, rows=rows, tile_bytes=tile_bytes, eps=eps, nsb=4, act="silu",
                         packed=True, tok=True, gu_win=gu_win, paged=paged, split=split, tails=tails,
                         tail_pairs=tail_pairs, rot=rot)
