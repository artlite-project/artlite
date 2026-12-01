"""The DiT's projections as the prefill overlay's GEMMs: the placement math, and what it demands of the shapes.

The prefill GEMMs (`gemm_q` / `gemm_qd`) stream the columns' weight tiles: 16-row BFP16 tiles, 8 columns, a pass of
64 rows a column, K chunks of `kc` columns (`gemm_q`: "tiles of 1024 columns", the Llama / Qwen images), at most
`MAX_CHAIN_BDS` chained shim BDs of fill (a run of blocks), at most `MAX_PASSES` passes a GEMM (the array's BD
iteration limit). This module is the DiT's side of that contract — a pure plan (no weights, no image): the projections
and the derived numbers a `MossImage` has to meet.
"""

from dataclasses import dataclass

COLS = 8  # (the array's columns)
KC = 1024  # (a K chunk: the Llama / Qwen images' kc)
ROWT = 8  # (a BFP16 row tile: the format's fixed_rows)
PASS = 64  # (a row tile's passes: 64 rows a column a pass)
MAX_CHAIN_BDS = 16  # (a GEMM's chained fill: one shim BD per K chunk and block)
MAX_PASSES = 64  # (a GEMM's BD iterations)

LAYERS = 42  # (the DiT's single-stream blocks)
D_MODEL, D_PAD = 3072, 3200
DP = 3200  # (the padded width: the 80-channel block granularity of the streams)
F_MODEL, F_PAD = 8192, 8240


def _pad(v: int, m: int) -> int:
    return -(-v // m) * m


@dataclass(frozen=True)
class Projection:
    """One of the DiT's linears as a prefill GEMM: its K and N (the model's), and what the overlay's tiling makes of
    them. `N` and `K` are the *padded* numbers the image has to carry (a column's rows a pass, a K chunk's columns)."""

    name: str
    K: int
    N: int

    def __post_init__(self) -> None:
        assert self.K > 0 and self.N > 0

    @property
    def k_chunks(self) -> int:
        return -(-self.K // KC)

    @property
    def k_padded(self) -> int:
        """The K the image carries: whole `kc` chunks (the patch embed's 128 pads to one)."""
        return self.k_chunks * KC

    @property
    def n_per_col(self) -> int:
        return -(-self.N // COLS)

    @property
    def n_padded(self) -> int:
        """The N the image carries: whole passes of 64 rows a column (`COLS * PASS` = 512 rows a projection)."""
        return _pad(self.n_per_col, PASS) * COLS

    @property
    def row_tiles(self) -> int:
        return self.n_per_col // ROWT

    @property
    def passes_per_col(self) -> int:
        return self.n_per_col // PASS

    @property
    def chain_bds(self) -> int:
        """A chained fill's shim BDs: one per K chunk and block (a projection of more runs than MAX_CHAIN_BDS splits
        over `k_part`s)."""
        return self.k_chunks

    @property
    def fits_one_gemm(self) -> bool:
        return self.chain_bds <= MAX_CHAIN_BDS and self.passes_per_col <= MAX_PASSES

    @property
    def weight_bytes(self) -> int:
        """The bf16 bytes the image carries (the padding's zeros included)."""
        return self.k_padded * self.n_padded * 2


# (the DiT's projections: the minimum slice's two, then the block's others)
PATCH_EMBED = Projection("patch_embed", 128, D_MODEL)
QKV = Projection("qkv", D_MODEL, 3 * D_MODEL)
O_PROJ = Projection("o", D_MODEL, D_MODEL)
GATE_UP = Projection("gate_up", D_MODEL, 2 * F_MODEL)
DOWN = Projection("down", F_MODEL, D_MODEL)
PROJECTIONS = (PATCH_EMBED, QKV, O_PROJ, GATE_UP, DOWN)


# ---- the block's two runtime pieces: the per-step modulation and the per-channel gate ------------------------------

import numpy as np
from ml_dtypes import bfloat16 as _mlbf

MOD_SLOTS = 6  # (a step's modulation: norm 1's scale and shift, its gate, norm 2's, its gate)
GATE_ALIGN = 64  # (a B-slot's byte alignment: the vision gate's 160-byte command word)


def gate_slot(gate: np.ndarray) -> bytes:
    """The per-channel gate as the B-slot's bf16 bytes (the model's ``DP`` channels, padded to ``GATE_ALIGN``)."""
    g = np.asarray(gate, np.float32).ravel()
    assert g.size <= DP, (g.size, DP)
    out = np.zeros(DP, np.float32)
    out[:g.size] = g
    return np.asarray(out).astype(_mlbf).tobytes()


def mod_pack(mod6: np.ndarray) -> bytes:
    """A step's modulation as the side buffer's bytes: ``MOD_SLOTS`` rows of ``DP`` bf16 (the model's 3072 channels,
    the pads zero) — the fold the norms and the gates read, one buffer for every block of a step."""
    m = np.asarray(mod6, np.float32)
    assert m.shape == (MOD_SLOTS, D_MODEL), m.shape
    out = np.zeros((MOD_SLOTS, DP), np.float32)
    out[:, :D_MODEL] = m
    return np.asarray(out).astype(_mlbf).tobytes()


def fold_from_mod(mod6: np.ndarray, gamma: np.ndarray, *, which: int) -> tuple[np.ndarray, np.ndarray]:
    """The fold a step applies to one norm's static weights: ``gamma * (1 + scale)`` and ``shift``, the modulation's
    slots ``which`` (0: norm 1's, 3: norm 2's) — the runtime path the side buffer feeds."""
    assert which in (0, 3), which
    scale, shift = mod6[which + 1], mod6[which]
    return (np.asarray(gamma, np.float32) * (1 + scale)).astype(np.float32), np.asarray(shift, np.float32)
