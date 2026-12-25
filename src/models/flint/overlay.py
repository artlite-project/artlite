"""A Flint model on its decode overlay (``flint/decode.py``): buffers, the transaction of a step of S <= 4 token slots,
the step.

The phases and their transfers are ``artlite.moe.overlay``'s; here: the attention's a chain of 2 columns per KV head with its
8 query heads (one sub-step of up to 4 slots: ``Attn`` of 32 query rows), four at a column, a half of K_h and V_h each;
layers 0, 1 dense; the RoPE tables of the sliding-window layers only.

The KV caches (KV): per layer and KV head linear groups of kp + 1 objects of the tile size T (``decode.kv``: 64 positions per
group at head_dim 128), a sliding-window layer's after a guard of the window's groups (8: keys p - 512 .. p are in the 8
groups before p's at most); then per layer and KV head a ring of two slots of T bytes with the exact V values of the open
records (``decode.vring``). The full layers have no positional encoding (their kind's rotated pairs: none). Past ``WRAP``
groups of capacity a sliding-window layer's cache is a ring of ``WRAP`` groups (``CacheKind.wrap``: its window read in
two fills, the prefill's chunks never across its wrap, its guard a copy of the ring's last groups when a chunk's window
reaches back over the wrap): 1.0 GB for any context instead of 15.8 GB at 256K.

Several sequences (``sequences``: each one's caches and rings in a separate KV buffer, ``ModelOverlay.select``): a
step's slots may belong to several of them (``step``'s parts), with each sequence's slots in a separate sub-step.
Every slot's logits are those of a step of one of its sequence, bit for bit; an MoE layer runs the union of the slots'
experts, whoever's they are.
"""

import math

import numpy as np

from artlite.decode import gemv
from artlite.decode.attn import Attn, rope_tables
from artlite.decode.attn_overlay import CacheKind, CacheUse
from artlite.decode.head import HeadView
from artlite.gguf_model import GGUFFile
from artlite.model_config import FlintConfig
from artlite.moe.overlay import AttentionMoeOverlay
from artlite.operators.design import COLS
from artlite.overlay import WeightBuffer

from .decode import FlintDecodeOperator
from .image import FlintImage

CHAIN = 2  # columns per KV head
KV_PAD = 8192  # positions past the caches (the last layer's): the prefill's slices of a cache
WRAP = 256  # groups of a sliding-window cache's ring (16384 positions: two of the prefill's largest chunks, so a prompt from
# position 0 runs its chunks whole), past which capacity it is one
KINDS = ("swa", "full")  # the cache kinds: token object t = SLOTS kind + a, of the sub-step from slot a on
FORMATS = frozenset({"Q4_1_64", "BFP16"})  # the tile formats the overlay runs (the official file's and its router's)


class FlintOverlay(AttentionMoeOverlay):
    """A Flint GGUF model on its decode overlay. ``layers``: the layers to run (default: all; tests run slices; the first
    one reads x), ``vocab``: LM rows (default: the padded vocabulary), ``max_positions``: the caches' capacity, ``kv_k``:
    the caches' K precision ("single": one bfp16 block per 8 dims, "hilo": hi + lo blocks), ``weights``: the image's
    buffer allocated ahead; ``head``: the LM rows laid out with a DFlash2 drafter's head (``FlintImage``; a
    ``decode.dflash.overlay.DFlashTarget``); ``wrap``: the sliding-window caches' ring (groups; 0: linear; default: ``WRAP``
    past that capacity); ``sequences``: the sequences whose caches the device holds (``ModelOverlay.select``)."""

    CONFIG, IMAGE = FlintConfig, FlintImage
    KV_PAD = KV_PAD
    CHAIN = CHAIN
    image: FlintImage

    def __init__(self, gguf: GGUFFile, *, layers: list[int] | None = None, vocab: int | None = None,
                 max_positions: int = 4096, kv_k: str = "hilo", weights: WeightBuffer | None = None, head: bool = False,
                 wrap: int | None = None, sequences: int = 1):
        image = FlintImage(gguf, layers=layers, vocab=vocab, head=True) if head and weights is None else None
        super().__init__(gguf, layers=layers, vocab=vocab, kv_k=kv_k, weights=weights, image=image, sequences=sequences)
        cfg, img = self.cfg, self.image
        assert cfg.num_key_value_heads * CHAIN == COLS
        fmts = img.formats()
        missing = sorted(f for f in fmts if not gemv.supported(f, img.nsb))
        if missing:
            raise NotImplementedError(f"{', '.join(missing)} tiles: the decode GEMV has no kernels for them")
        other = sorted(fmts - FORMATS)
        if other:  # (unsloth's UD-Q4_K_XL: its 6 formats need the main cores' kernels as pages beside the attention
            # cores' own)
            raise NotImplementedError(f"{gguf.path}: {', '.join(other)} tiles: Flint runs the official int4 file "
                                      f"(model_config.flint_gguf(); its Q4_1 pairs as Q4_1_64), not yet other files")
        self.hd, self.nh = cfg.head_dim, cfg.q_per_kv
        self.q_heads = self.nh
        self.at = at = Attn(hds=(self.hd,), rot=(cfg.rot("swa"), cfg.rot("full")), chain=CHAIN, heads=self.nh,
                            kp=self.kp, qk_norm=True, qk_weights=True, eps=cfg.rms_norm_eps, a_bytes=self.T, sinks=True,
                            moe=True)
        assert img.gu_rows() <= {16}, "the official file's gate / up tiles: 16 rows (no gate / up windows)"
        self.op = FlintDecodeOperator(hidden=self.H, rows={f: img.R[f] for f in sorted(fmts)}, tile_bytes=self.T,
                                      eps=cfg.rms_norm_eps, attn=at, experts=cfg.n_experts, used=cfg.n_experts_used)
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
        self.inv_freq = {k: cfg.rope_inv_freq(k) for k in KINDS}
        self._plan()

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def drafter_view(self) -> HeadView | None:
        """(a DFlash2 drafter's head: the first ``draft_cols`` rows of each column of the LM region)"""
        return HeadView(self.image, self.image.draft_cols) if self.image.draft_cols else None

    def _qk_weights(self, L: int) -> dict[str, np.ndarray]:
        """(the q / k norms' weights per dim)"""
        return self._qk_norms(L)

    def _sinks(self, L: int, h: int) -> np.ndarray:
        """(KV head h's query heads 8 h .. 8 h + 7: their sinks times log2 e)"""
        sk = np.asarray(self.gguf.tensor(f"blk.{L}.attn_sinks.weight").dequantize(), np.float64).reshape(-1)
        return (sk[self.nh * h:self.nh * (h + 1)] / math.log(2)).astype(np.float32)

    # ------------------------------------------------------------------
    # The per-step words
    # ------------------------------------------------------------------

    def _rope(self, kind: int, positions: list[int]) -> np.ndarray:
        kn = KINDS[kind]
        return rope_tables(self.inv_freq[kn], positions, self.cfg.rot(kn))


__all__ = ["KV_PAD", "WRAP", "FlintOverlay"]
