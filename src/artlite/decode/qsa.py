"""QSA on the decode overlay (Qwen4's indexer, ``QwenConfig.indexer_heads``; llama.cpp's ``src/models/qwen4exp.cpp``): a
query at position q attends the blocks of ``qsa_block`` positions whose pooled keys score best against its index query,
``indexer_top`` / ``qsa_block`` of its complete blocks ((q + 1) / 4 of them; all of them up to 2051 positions), and its
open block. The attention reads the whole cache and masks the other blocks' scores (``attn256``'s ``SPLIT_QSA``).

The indexer's key rows are a block of attn_in ("ik": ``indexer_dim`` / 8 rows a column, BFP16 tiles, fp32 out), its query
rows the region "attn_iq" after attn_in (``models.qwen35.image``), which a step that selects streams after attn_in's
tiles. Per attention layer L, in GOBJ (a snapshot keeps them):

- IDX[L][h], an X object per block parity h: the ring of a block's raw keys ([position % 4][dim] fp32: column c's rows
  at dim / 8 c of its position's, the rest of its C object past the object's payload, ``raw_drain``), the key norm's
  weights and the rotation of the block's first position [cos 32 | sin 32] fp32 (``rotation``: the host writes it at the
  block's steps; a step's positions span two blocks: the one that completes in it and the next);
- KEYS[L]: the pooled keys, records of 8 blocks' keys ([d-block dim / 8][key 8] bfp16 panels, ``decode.kv``'s K panels:
  a key's d-block 9 bytes, ``operators.bfp16``) one after another.

A step of S slots at positions p .. p + S - 1 drains each slot's raw keys into the ring of its block (b % ``nring``:
the blocks of its positions take distinct rings, the positions distinct ring slots) and, where a block completes in it
(4 b + 3 among its positions: the overlay's transaction variant ``pools``), runs after its attention (a step that
selects: before its scores) one phase of one slot on column ``COL`` (``pool``) for block b = max(0, (p + S - 4) // 4)
(``pooled``; at another step that block would be the last complete one, whose ring is untouched since: the same bytes
into its lane again). On a design of 4 slots (2 rings) the phase takes its metadata object (``META``'s b % 8:
``hinjc``'s K_HEPS commands from M_HE ``E0`` + 2 (b % 8) on), IDX[L][b % 2], then KEYS' window from record b // 8 on.
The helper (``hidx``, on QSA's first page) sums the ring's keys, norms and rotates the sum and puts it as bfp16 blocks
into lane b % 8 of the record, which goes out into its place. A step of up to 8 slots completes two blocks: on a design
of 8 slots (4 rings: the positions of a step and those a rejected step before it drained past them span 4 blocks at
most) the phase pools blocks b0, b (``pair``: b0 = b - 1 where that block completes in the step too, else b) from
their IDX objects, then KEYS' window from b0's record on (two records: lane 7's block and the next record's lane 0),
and the two records go out (META's q, M_HE ``E0`` + 4 q: q < 8 the lanes q, q + 1, q >= 8 lane q - 8 twice).

A step that selects (``selects``: a slot past 2051 positions; ``attn256.SPLIT_QSA`` in its sub-steps) runs before each
attention layer's attention, after attn_in and attn_iq (the slots' index queries into QI, [slot][heads dim] bf16) and
the pooled key, two combine-kind phases on the helpers (``protocol``'s M_HCOMB 4: each X object a K_HEPS command), each
after a sync (``select_phases``):

- the scores, on every column (``score``): its metadata object (META_S's j and QI objects), the step's CSW[L] object
  (the q norm's weights, the slots' rotations, the step's words: ``csw_words``), QI (an object per 4 slots), then 8 j
  windows of KEYS of 3 records each (column c's records 24 j c ..: the blocks 192 j c .. of every slot; j = ``chunks``).
  The helper (``hscore``) norms and rotates the slots' heads' queries into Q panels (bfp16, the rows 4 s + h, 4 slots'
  a half), scores each record against them on the MMUL (bfp16 x bfp16, fp32 accumulation; relu per head, the heads
  summed) and keeps a 16-bit key per block and slot (the score's fp32 bits' top 20 less those of 2^-12, then less 32767,
  within +-32767); after each chunk's 8 objects the slots' 192 keys out into K16 ([slot][block] int16);
- the selection, slot s on column s (``select``): META_SEL's (s, m), CSW[L] (its words), then m windows of the slot's
  K16 row of 2048 keys. The helper (``hsel``) finds the largest key t that the top keys reach (16 counting passes), takes the keys above it,
  those equal to it from the first block on (ties: the first ones) and every block from the slot's complete ones
  (n_s = (p + s + 1) // 4) on, a bit each, out into BM ([slot][bmrow] bytes: a byte a group of 32 positions). A row
  longer than the helper holds (``long_m``: past 64K positions) streams ``PASSES`` times (``hlong``): four passes
  count the keys against 15 candidates each, the threshold's next 4 bits, and the fifth puts out each window's bits,
  the same selection.

The attention's sub-steps then take after their F_ATT object a QSA object of BM's rows of their slots from the core's
first group on (``attn_object``), whose unselected blocks' scores the cores mask. In a step whose sub-steps all split
along the chains (``gathers``), a gather phase after the selection (``gather``, ``decode.qsa_gather``) has each core read
only the groups of its range with a selected block: its F_ATT words, its QSA object's compacted rows (CM)
and its cache reads' control stream (CTL) come from the helpers. The pooled key, the scores, the selection, the
gather's outputs and its units are five pages of the helper (``design``'s ``pgr_idx``, ``pgr_score``, ``pgr_sel``,
``pgr_gth``, ``pgr_gun``: their K_HEPS commands in ranges of ``E_RANGE``). Past ``attn256.SEG`` + NPH - 1 groups (64K
positions) a sub-step's chain core reads its range in pieces, a segment of SEG groups each (``AttnShape.pieces``): the
gather phase takes and puts out each piece's objects in turn, and the attention's cores go on from piece to piece
(``qsa_gather``'s module docstring).

Numerics (the other engines': bf16 queries and keys, fp32 scores, the query's own complete block among the others,
ties in any order): bfp16 queries and keys, fp32 accumulation, 1 / sqrt(dim) left out (the order of the scores is
the same), keys of 11 mantissa bits (2^-11 relative: within the bfp16 scores' own error)."""

import dataclasses
from typing import Any

import numpy as np

from .. import txn
from ..operators.bfp16 import block_values
from ..operators.design import COLS
from ..operators.util import rup
from ..overlay import PatchRows, Sequence, bd_lines
from . import attn256 as attn
from . import qsa_gather as QG
from .attn256_steps import NO_END
from .protocol import (
    AB_ID,
    C_LEN,
    DIMS_OBJ,
    F_MAIN,
    M_FLAGS,
    M_HCOMB,
    M_HE,
    M_HNA,
    M_HNC,
    M_HNI,
    M_HS,
    M_NASKIP,
    M_NS,
    M_NT,
    M_NX,
    META,
    XB,
    XPAY,
    input_fill,
)

COL = 1  # (the pooled key's column: a chain's second, which emits no records, ``decode.attn256``)
# (the K_HEPS commands of a phase's object i, ``hinjc``'s M_HE + i - 8: the pool's 16 + 2 j + h, ``hidx``; the score's
# from 16 + E_RANGE on; the select's of slot s from 16 + 2 E_RANGE + 2^SEL_SHIFT s on; the gather's: a page's range
# each)
E_SHIFT, SEL_SHIFT = 14, 11
E_RANGE = 1 << E_SHIFT
E0, E_SCORE, E_SEL = 24, 24 + E_RANGE, 24 + 2 * E_RANGE
E_GTH = E_SEL + E_RANGE  # (the gather's outputs, ``decode.qsa_gather``: a page of its own, ``pgr_gth``)
E_GUN = E_GTH + E_RANGE  # (the gather's units: a page of its own, ``pgr_gun``)
GTH_OBJS = 13  # (a gather phase's objects at most without pieces: per sub-step 1 - 2 F_ATT objects, 1 - 2 QSA objects,
# the last one; 8 slots across a group: sub-steps of 3, 4 and 1 slots)
STASH_ROW = XB // 2  # (the gather's QSA objects: 2 slots' selections each, from group 0)
RING, KEYS = 4, 8  # (the ring's positions: a block's; the keys of a record)
OBJ_RECS, CHUNK = 3, 8  # (records of a score object; a column's objects per j)
BLOCKS_J = COLS * CHUNK * OBJ_RECS * KEYS  # (blocks scored per j: 1536)
SEL_KEYS = XPAY // 2  # (keys of a select object)
TOP = 0  # (tests: the selection's top blocks instead of ``indexer_top`` / ``qsa_block``, 0: the model's)
LONG_M = 0  # (tests: the K16 objects past which the select streams its row, ``long_m``; 0: what the helper holds)
PASSES = 5  # (the long form's passes over a slot's K16 row: 4 of the threshold's bits, then the bits out)
GATHER = True  # (tests, False: the attention reads every group, its unselected blocks masked: the gather's reference;
# a step of pieces gathers in any case)
# the CSW object's words (int32 after the q norm's weights and the slots' rotations): the step's slots, first position,
# pooled block, top blocks, chunks j of the score phase, K16 objects m of the select phase, its long form (``Shape``)
W_S, W_P, W_B, W_TOP, W_J, W_M, W_L = range(7)
KEY_BASE = (115 << 23) + (32767 << 12)  # (a block's key: the bits of 2^-12, then -32767 in the top 20 bits)
KEY_CLAMP = 32767 << 12
XP_BYTES, HS_BYTES = 27648, 8192  # (the helper's x panels and scratch, which QSA's phases use whole)
GS_KEEP = 192  # (the scratch's first bytes, which a page load writes: the GEMV's ``keep``; the gather's state past them)
RING_K, META_K, IDX_K, REC_IN, REC_OUT = range(5)  # (the pool's transfers that a position patches)
SC_META, SC_KEYS, SC_OUT, SEL_META, SEL_K16, SEL_OUT = range(5, 11)  # (the score's, the select's)
CSW_K, ATT_K = 12, 13  # (the CSW fills: the step's buffer; the attention's QSA objects: its cores' first groups)
IDX2_K = 14  # (8 slots: the pool's second IDX object, block b's)
SUB = 4  # (the attention's sub-steps' slots at most: the gather's rows, ``attn256``)


def kernel_consts(dim: int, slots: int, seg: int) -> dict[str, object]:
    """``design.qsa.cc.jinja``'s ``QSA``: the layouts and constants of ``layout_consts``, and as ``G`` the builder's
    (``qsa_gather.kernel_consts``) with its stream's bytes."""
    return layout_consts(dim, slots, seg) | {"G": QG.kernel_consts() | {"STREAM": QG.STREAM_BYTES}}


def layout_consts(dim: int, slots: int, seg: int) -> dict[str, int]:
    """The helper's layouts of QSA's objects and its memory (``design.qsa.cc.jinja``'s ``hidx``, ``hscore``, ``hsel``)
    on a design of ``slots`` slots: the IDX object's weights and rotation (byte offsets in its payload), the CSW
    object's rotations, words and bytes, the scratch's Q panels, the x panels' rows (past a chunk's keys), words and K16
    objects, the commands' ranges, the keys' constants."""
    assert slots in (4, 8), slots
    idx_w = RING * 4 * dim
    csw_cs = 4 * dim
    csw_w = csw_cs + 4 * 64 * slots
    scr_q = rup(csw_w + 64, 64)
    xp_rows = rup(2 * slots * 192, 64)  # (past a chunk's keys, [slot][192] int16)
    out = {"SLOTS": slots, "PAIR": int(slots == 8), "CHUNK": CHUNK, "IDX_W": idx_w, "IDX_ROT": idx_w + 4 * dim,
           "CSW_CS": csw_cs, "CSW_W": csw_w, "CSW_BYTES": csw_w + 64, "SCR_Q": scr_q, "XP_ROWS": xp_rows,
           "XP_W": XP_BYTES - 64, "XP_OBJS": (XP_BYTES - 64) // (2 * SEL_KEYS),
           "W_S": W_S, "W_P": W_P, "W_B": W_B, "W_TOP": W_TOP, "W_J": W_J, "W_M": W_M, "W_L": W_L,
           "KEY_BASE": KEY_BASE, "KEY_CLAMP": KEY_CLAMP, "E_SCORE": E_SCORE, "E_SEL": E_SEL, "E_RANGE": E_RANGE,
           "E_SHIFT": E_SHIFT, "SEL_SHIFT": SEL_SHIFT}
    out |= gather_consts(seg)
    # (the Q panels of the design's slots; 4 slots' rows of fp32 at a time)
    assert scr_q + slots // 2 * dim // 8 * 72 <= HS_BYTES and xp_rows + 16 * 4 * dim <= out["XP_W"] and dim % 64 == 0, out
    assert out["CSW_BYTES"] % 64 == 0 and slots << SEL_SHIFT <= E_RANGE
    assert 4 * 16 <= E_SCORE - E0 and CHUNK & (CHUNK - 1) == 0  # (the pool's commands of 8 slots: 4 q + r, q < 16)
    # (the select's bits past the x panels' keys, then its search's state words: ``hsel``)
    out["SEL_BITS"] = rup(max_blocks() // 8, 64)
    assert 2 * SEL_KEYS * out["XP_OBJS"] + out["SEL_BITS"] + 128 <= out["XP_W"]
    return out


def gather_consts(seg: int) -> dict[str, int]:
    """The gather's (``hgth``): its commands, the F_ATT and attention words it reads, its compacted rows' bytes, its
    scratch (state, selection words, runs) and its outputs per sub-step in the x panels."""
    groups = seg + 3  # (a sub-step's groups at most, or its last piece's: ``AttnShape.pieces``, chains of 4)
    run = max(np.diff(attn.chain_bounds(groups, 4)))  # (a chain core's range at most, ``AttnShape.bounds``)
    assert seg % 32 == 0  # (a segment's first group: a word of the selection's bits)
    row = QG.row_bytes(run)
    out_b = rup(2 * 4 * QG.HDR_WORDS + SUB * row + QG.STREAM_BYTES, 64)
    assert row <= attn.QSA_ROW and run + 3 <= attn.QRUN and 2 * out_b <= XP_BYTES
    # (the F_ATT words hgth reads from an object's first words, ``qsa_gather.HDR_WORDS``; M_NTAIL past them)
    assert max(M_NS, M_NASKIP, attn.M_POS, attn.M_SPLIT, attn.M_G0, attn.M_GATT, attn.M_GJ, attn.M_PE,
               attn.M_PZ) < QG.HDR_WORDS <= attn.M_NTAIL
    assert 4 * QG.HDR_WORDS <= attn.PIECE_ROWS and attn.PIECE_ROWS + 4 * attn.QSA_ROW <= attn.OBJ_BYTES
    assert 16 + 16 * -(-QG.GW_WORDS // 16) <= 96 and 4 * (96 + 2 * QG.HDR_WORDS) <= 640  # (hgth's scratch: GS_*)
    assert 2 * 4 * QG.HDR_WORDS + SUB * row + QG.STREAM_BYTES <= out_b  # (a piece's outputs: an F_ATT and its object)
    runs = 640 + 4 * -(-groups // 32)  # (past the selection's words: the runs, (first, count) int16 each)
    assert GS_KEEP + runs + 4 * -(-groups // 2) <= HS_BYTES
    assert 2 * STASH_ROW == XB and STASH_ROW >= groups and 2 * out_b + 4 * STASH_ROW <= XP_BYTES
    assert GTH_OBJS <= E_RANGE and (E_GUN - 8 - 16) % E_RANGE == 0 and E_GUN - 8 + GTH_OBJS <= E_GUN - 8 + E_RANGE
    return {"E_GTH": E_GTH, "E_GUN": E_GUN, "M_NS": M_NS, "M_NASKIP": M_NASKIP, "M_POS": attn.M_POS, "M_SPLIT": attn.M_SPLIT,
            "M_G0": attn.M_G0, "M_GATT": attn.M_GATT, "M_GJ": attn.M_GJ, "M_PE": attn.M_PE, "M_PZ": attn.M_PZ,
            "M_NTAIL": attn.M_NTAIL, "NO_END": NO_END, "SEG": seg,
            "SPLIT_ROUND": attn.SPLIT_ROUND, "QSA_ROW": attn.QSA_ROW, "ROW_BYTES": row, "T": attn.OBJ_BYTES,
            "GS_KEEP": GS_KEEP, "GS_GW": 16, "GS_HD": 96, "GS_SEL": 640, "GS_RUNS": runs, "GS_OUT": out_b,
            "GS_STASH": 2 * out_b, "STASH_ROW": STASH_ROW}


def max_blocks() -> int:
    """The blocks whose keys the select holds at once (the helper's x panels and scratch, 64K positions): a longer row
    streams (``long_m``)."""
    return SEL_KEYS * ((XP_BYTES - 64) // (2 * SEL_KEYS) + HS_BYTES // (2 * SEL_KEYS))


def long_m() -> int:
    """The K16 objects of a slot's row past which the select streams it (``hlong``: ``PASSES`` passes over the row):
    those of ``max_blocks`` (tests: ``LONG_M``)."""
    return LONG_M or max_blocks() // SEL_KEYS


@dataclasses.dataclass(eq=False)
class QsaRows:
    """The transfers of a step's transaction that its position patches (``QsaTransfers.bds``): their BD word indices
    ``at``, what each one's address takes from its layer (``home``), its combination of column, kind and slot (``part``:
    a row of ``keys``) and the transaction's cache lines that hold their words."""

    at: np.ndarray
    home: np.ndarray
    keys: np.ndarray
    part: np.ndarray
    lines: np.ndarray


@dataclasses.dataclass(frozen=True)
class Shape:
    """A step's QSA sizes at p .. p + S - 1: its slots' complete blocks at most (``nb``), the score phase's chunks
    ``j`` (blocks 1536 j), the select's K16 objects ``m`` (keys 2048 m: through the groups of 32 positions the
    attention reads), the pooled block ``b`` and whether the select streams the rows (``long``, past ``long_m``)."""

    nb: int
    j: int
    m: int
    b: int
    long: bool

    @classmethod
    def of(cls, p: int, S: int) -> "Shape":
        nb = (p + S) // RING
        groups = (p + S - 1) // 32 + 1
        m = max(1, -(-8 * groups // SEL_KEYS))
        return cls(nb, max(1, -(-nb // BLOCKS_J)), m, QsaTransfers.pooled(p, S), m > long_m())


def records(positions: int) -> int:
    """A layer's KEYS records at a capacity of ``positions`` (whole score chunks: ``BLOCKS_J`` blocks each)."""
    return BLOCKS_J * Shape.of(positions - 1, 1).j // KEYS


class QsaTransfers:
    """A model overlay's QSA (module docstring): its buffers, the phases' metadata objects, the raw keys' drains
    (``raw_drain``: attn_in's, after K and V), the index query rows (``iq_phase``), the score and select phases
    (``score``, ``select``), the attention's QSA objects (``attn_object``), the pooled key's phase (``pool``) and what a
    step's position patches (``patch``, ``rotation``, ``write_csw``); ``keys`` reads a layer's keys back. ``ov``: the
    overlay (``models.qwen35``'s, of hyper-connections)."""

    def __init__(self, ov: Any):
        self.ov = ov
        cfg = ov.cfg
        self.dim = cfg.indexer_dim
        self.heads = cfg.indexer_heads
        assert cfg.qsa_block == RING and self.dim // COLS * 4 == C_LEN and self.heads * self.dim * 2 <= XPAY, \
            "QSA: blocks of 4 positions, a column's raw key rows half a C object, the slots' queries an X object"
        assert self.heads == 4, "QSA: the heads of a slot an MMUL row set"
        self.top = TOP or cfg.indexer_top // cfg.qsa_block
        self.dense = cfg.indexer_top + cfg.qsa_block - 1  # (positions up to which every query attends every key)
        self.layers = [L for L in ov.layers if cfg.attention[L]]
        self.rec = 9 * self.dim  # (a record's bytes: 8 keys of dim / 8 blocks of 9 bytes)
        self.ring = RING * 4 * self.dim  # (IDX's ring bytes)
        self.slots = ov.SLOTS
        self.k = layout_consts(self.dim, self.slots, ov.ash.seg)
        self.nring = 2 if self.slots == 4 else 4  # (IDX's rings per layer, module docstring)
        self.junk = self.k["IDX_ROT"] + 256  # (the raw drains' rest: past the object's rotation)
        assert self.rec + 256 <= XPAY and self.junk <= XPAY
        self.rows = PatchRows(5)  # (a build's transfers that the position patches, ``bds``)

    @staticmethod
    def nqi_of(slots: int) -> int:
        """QI's objects of a design of ``slots`` slots at most."""
        return slots // 4

    def selects(self, p: int, S: int) -> bool:
        """Whether a step at p .. p + S - 1 selects blocks (a slot past ``indexer_top`` + 3 positions, ``TOP``'s)."""
        return (p + S) // RING > self.top

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def plan(self) -> None:
        """The buffers' offsets (the overlay's ``take``)."""
        take, mp = self.ov.take, self.ov.max_positions
        self.jmax, self.mmax = Shape.of(mp - 1, 1).j, Shape.of(mp - 1, 1).m
        assert 1 + self.nqi_of(self.slots) + CHUNK * self.jmax <= E_RANGE and 1 + PASSES * self.mmax < 1 << SEL_SHIFT, \
            f"QSA: {mp} positions, past the commands of a phase"
        self.meta = [take("ACT", XB) for _ in range(KEYS if self.slots == 4 else 2 * KEYS)]
        self.nqi = self.nqi_of(self.slots)  # (QI's objects at most: 4 slots' rows each)
        self.meta_s = {(j, nq): take("ACT", XB) for j in range(1, self.jmax + 1) for nq in range(1, self.nqi + 1)}
        self.meta_sel = {(s, m): take("ACT", XB) for s in range(self.slots) for m in range(1, self.mmax + 1)}
        self.nrec = records(mp)
        self.idx = {(L, h): take("GOBJ", 256 + self.junk + self.ring) + 256 for L in self.layers
                    for h in range(self.nring)}
        self.ipitch = self.idx[self.layers[0], 1] - self.idx[self.layers[0], 0]
        assert all(o == self.idx[L, 0] + h * self.ipitch for (L, h), o in self.idx.items()), "QSA: IDX's rings"
        self.recs = {L: take("GOBJ", 256 + self.nrec * self.rec + XB) + 256 for L in self.layers}  # (KEYS[L])
        # (past the last KEYS: the prefill's pooled-key slices, ``prefill.qsa.QsaPoolOperator``'s ``pad``)
        take("GOBJ", self.ov.KV_PAD // (RING * KEYS) * self.rec)
        self.csw = {(L, b): take("ACT", XB) + 256 for L in self.layers for b in (0, 1)}  # (payloads; per step buffer)
        self.cpitch = self.csw[self.layers[0], 1] - self.csw[self.layers[0], 0]
        assert all(o == self.csw[L, 0] + b * self.cpitch for (L, b), o in self.csw.items()), "QSA: CSW's buffers"
        self.qi = take("ACT", 256 + self.nqi * XPAY) + 256  # (the slots' queries: [slot][heads dim] bf16)
        self.krow = rup(max(2 * BLOCKS_J * self.jmax, 2 * SEL_KEYS * self.mmax), 64)
        self.k16 = take("ACT", 256 + self.slots * self.krow) + 256
        self.bmrow = SEL_KEYS * self.mmax // 8
        self.bm = take("ACT", 8 * self.bmrow + XB)  # (a QSA object reads 4 rows from a slot's row and a group on)
        # (the gather, ``decode.qsa_gather``: its phase's metadata objects per number of objects; per column and sub-step
        # the attention's compacted QSA object, the control stream)
        ash = self.ov.ash
        nu, self.zmax = ash.u, ash.pieces((mp - 1) // attn.POS_PER_GROUP)  # (a sub-step's pieces at most)
        self.gth_objs = max(GTH_OBJS, nu * (1 + 2 * self.zmax))  # (pieces: sub-steps of 2 slots, a QSA object a piece)
        assert self.gth_objs <= E_RANGE
        self.meta_gth = {n: take("ACT", XB) for n in range(3, self.gth_objs + 1)}
        self.cm = {(c, u): take("ACT", XB) for c in range(COLS) for u in range(nu)}
        self.ctl = {(c, u): take("ACT", QG.ctl_bytes(self.zmax)) for c in range(COLS) for u in range(nu)}
        # (pieces past the first: their objects, ``qsa_gather``)
        self.po = {(c, u): take("ACT", (self.zmax - 1) * attn.OBJ_BYTES) for c in range(COLS) for u in range(nu)} \
            if self.zmax > 1 else {}

    def load(self) -> None:
        """The rings and keys zero, the key norm's weights; the CSW objects' q norm weights (flushed)."""
        dev, ov = self.ov.dev, self.ov
        v = dev.view("GOBJ")
        for L in self.layers:
            w = ov.f32(f"blk.{L}.indexer.k_norm.weight").view(np.uint8)
            for h in range(self.nring):
                o = self.idx[L, h]
                v[o - 256:o + self.junk + self.ring] = 0
                v[o + self.k["IDX_W"]:o + self.k["IDX_ROT"]] = w
                dev.flush("GOBJ", o - 256, 256 + self.junk + self.ring)
            p = self.recs[L]
            v[p - 256:p + self.nrec * self.rec + XB - 256] = 0
            dev.flush("GOBJ", p - 256, self.nrec * self.rec + XB)
        a = dev.view("ACT")
        for (L, _), o in self.csw.items():
            a[o:o + XPAY] = 0
            a[o:o + 4 * self.dim] = ov.f32(f"blk.{L}.indexer.q_norm.weight").view(np.uint8)
            dev.flush("ACT", o, XPAY)
        for o in self.ctl.values():  # (the streams' block 0, ``qsa_gather.block0``)
            a[o:o + 4 * QG.BLOCK0_LEN] = np.array(QG.block0(dev.address("ACT", o)), np.uint32).view(np.uint8)
            dev.flush("ACT", o, 4 * QG.BLOCK0_LEN)
        for L in self.layers:  # (the gather's words in each F_ATT object)
            for b in range(len(ov.fobj)):
                for c in range(COLS):
                    for u in range(ov.ash.u):
                        o = ov.fatt_object(L, c, u, b) + 4 * META + QG.GW
                        a[o:o + 4 * QG.GW_WORDS] = self.gather_words(L, c, u).view(np.uint8)
                        dev.flush("ACT", o, 4 * QG.GW_WORDS)

    def gather_words(self, L: int, c: int, u: int) -> np.ndarray:
        """Layer L's column c's F_ATT object u's gather words (``qsa_gather``'s GW_*): its KV heads' caches and rings,
        its sub-step's control stream, the A packet headers of a chain and of a round, its chain's KV head, its
        sub-step's pieces' objects and its core's range in a segment, the stream's constant words."""
        ov = self.ov
        dev, ash = ov.dev, ov.ash
        assert ash.kvh == 2 and ash.rounds, "the gather: 2 KV heads, sub-steps of 3 and 4 slots in rounds"
        w = np.zeros(QG.GW_WORDS, np.int64)
        for h in range(2):
            w[QG.GW_HEAD + 2 * h:QG.GW_HEAD + 2 * h + 2] = _split(dev.address("KV", ov.kv_off[L] + h * ash.head_bytes))
            w[QG.GW_RING + 2 * h:QG.GW_RING + 2 * h + 2] = _split(dev.address("KV", ov.ring(L, h)))
        w[QG.GW_CTL:QG.GW_CTL + 2] = _split(dev.address("ACT", self.ctl[c, u]))
        pid = ov.op.PACKET.get("A")
        k = c % ash.nph
        w[QG.GW_PKT] = 0 if pid is None else txn.bd_packet_bits(pid)
        w[QG.GW_PKT + 1] = txn.bd_packet_bits(AB_ID + ash.a_bcast.index((k, k + ash.nph)))
        w[QG.GW_KH] = c // ash.nph
        if self.po:
            w[QG.GW_PO:QG.GW_PO + 2] = _split(dev.address("ACT", self.po[c, u]))
        w[QG.GW_BL:QG.GW_BH + 1] = attn.chain_bounds(ash.seg, ash.nph)[k:k + 2]
        w[QG.GW_ENTRY:] = QG.const_words()
        return w.astype(np.uint32).view(np.int32)

    def meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """The phases' metadata objects (combine-kind phases, ``protocol``'s M_HCOMB 4: the pool's lane j, the score's
        of j chunks, the select's of slot s and m objects): (ACT offset, bytes) each."""
        out = []

        def meta(off: int, n: int, e: int) -> None:
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS], m[M_NX], m[M_NT], m[M_HCOMB] = F_MAIN, 1, n, 0, 4  # (one slot's work at any S)
            m[M_HNI], m[M_HE], m[M_HNA], m[M_HNC], m[M_HS] = n, e, 0, 0, 0
            out.append((off, m.view(np.uint8)))

        for j, off in enumerate(self.meta):
            if self.slots == 4:
                meta(off, 2, E0 + 2 * j)
            else:
                meta(off, 3, E0 + 4 * j)  # (j: q, module docstring)
        for (j, nq), off in self.meta_s.items():
            meta(off, 1 + nq + CHUNK * j, E_SCORE)
        for (s, m), off in self.meta_sel.items():  # (CSW, then m K16 windows; the long form: PASSES times)
            meta(off, 1 + (PASSES * m if m > long_m() else m), E_SEL + (s << SEL_SHIFT))
        for n, off in self.meta_gth.items():
            meta(off, n, E_GUN)  # (per sub-step its F_ATT objects, its QSA objects, its last object)
        return out

    def begin(self) -> None:
        """A step's build starts: its transfers that the position patches, from none."""
        self.rows = PatchRows(5)

    # ------------------------------------------------------------------
    # Transfers
    # ------------------------------------------------------------------

    def raw_drain(self, seq: Sequence, L: int, S: int, c: int) -> None:
        """Column c's raw key rows of S slots (attn_in's last C object of each slot: its dim / 8 rows, then what the
        staging held) -> slot s's into the ring of its position's block parity at the position's slot (``patch``), the
        rest past the object's rotation. A drain per slot: two blocks' rings are no affine walk, and the tasks cost
        ~0.5 us each."""
        n0 = self.dim // COLS
        for s in range(S):  # (a drain per slot: its block's ring, ``patch``)
            at = seq.drain("C", c, self.ov.dev.address("GOBJ", self.idx[L, 0] + 4 * n0 * c), 2 * C_LEN,
                           (n0, 2, self.junk // 4, self.dim))[0]
            self.rows.append((at, L, c, RING_K, s))

    def iq_phase(self, seq: Sequence, L: int, S: int) -> None:
        """The index queries (attn_iq, its tiles after attn_in's in the weight run): its metadata object, attn_in's
        x; column c's rows (heads dim / 8, bf16) of S slots -> QI's [slot][heads dim] at c heads dim / 8."""
        ov = self.ov
        dev = ov.dev
        (iq,), (xin,) = ov.inp[(L, "attn_iq")], ov.inp[(L, "attn_in")]
        nbytes, dims = input_fill(xin.K, ov.sp(S, (L, "attn_in")), ov.SLOTS)
        assert dims == DIMS_OBJ and not xin.staged
        for c in range(COLS):
            seq.fill("X", c, dev.address("ACT", iq.off), XB)
            seq.fill("X", c, dev.address("ACT", xin.off + XPAY), nbytes - XB, DIMS_OBJ)
        n = self.heads * self.dim // COLS
        assert n == C_LEN
        for c in range(COLS):
            seq.drain("C", c, dev.address("ACT", self.qi + 2 * n * c), S * 2 * n,
                      (n // 2, S, self.heads * self.dim // 2, n // 2))

    @staticmethod
    def qi_objects(S: int) -> int:
        """QI's objects of a step of S slots (4 slots' rows each)."""
        return 1 if S <= 4 else 2

    def score_in(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's score phase's first objects (module docstring; j: ``patch``), which no earlier phase of the layer
        writes: issued before the pool's sync, so that the helpers prepare the queries meanwhile."""
        dev = self.ov.dev
        for c in range(COLS):
            self.rows.append((seq.fill("X", c, dev.address("ACT", self.meta_s[1, 1]), XB), L, c, SC_META, 0))
            self.rows.append((seq.fill("X", c, dev.address("ACT", self.csw[L, 0] - 256), XB), L, c, CSW_K, 0))
            nq = self.qi_objects(S)
            seq.fill("X", c, dev.address("ACT", self.qi - 256), nq * XB, DIMS_OBJ if nq > 1 else None)

    def score(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's score phase after ``score_in``: per column its keys' objects, then its keys out (a chunk's 192 per
        slot at a time: [chunk][slot][192] -> K16's rows at the column's blocks)."""
        dev = self.ov.dev
        for c in range(COLS):
            self.rows.append((seq.fill("X", c, dev.address("GOBJ", self.recs[L] - 256), CHUNK * XB,
                                       (XB // 8, 2, XB // 8, OBJ_RECS * self.rec // 4)), L, c, SC_KEYS, 0))
        for c in range(COLS):
            self.rows.append((seq.drain("C", c, dev.address("ACT", self.k16), S * 384,
                                        (96, S, self.krow // 4, 96))[0], L, c, SC_OUT, 0))

    def select_in(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's selection's first objects (module docstring; m, b: ``patch``), slot s's on column s: issued
        before the score's sync."""
        dev = self.ov.dev
        for s in range(S):
            self.rows.append((seq.fill("X", s, dev.address("ACT", self.meta_sel[s, 1]), XB), L, s, SEL_META, s))
            self.rows.append((seq.fill("X", s, dev.address("ACT", self.csw[L, 0] - 256), XB), L, s, CSW_K, s))

    def select(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's selection after ``select_in``: slot s on column s, its keys' objects (the long form, the
        overlay's ``longsel``: ``PASSES`` times), then its bits out."""
        dev = self.ov.dev
        for s in range(S):
            self.rows.append((seq.fill("X", s, dev.address("ACT", self.k16 + s * self.krow - 256), XB,
                                       (XB // 8, 2, XB // 8, SEL_KEYS // 2), repeat=PASSES if self.ov.longsel else 1),
                              L, s, SEL_K16, s))
        for s in range(S):
            self.rows.append((seq.drain("C", s, dev.address("ACT", self.bm + s * self.bmrow), 2 * 2 * C_LEN)[0],
                              L, s, SEL_OUT, s))

    def select_phases(self, seq: Sequence, L: int, S: int, st: Any) -> None:
        """Layer L's pooled key (after attn_in's raw keys and QI's rows are in DDR; a step that completes no block:
        none, ``pools``), its scores, its selection, each after a sync, then a sync (BM's bits); with ``GATHER`` the
        gather phase (``gather``) of the step's sub-steps (st: ``models.qwen35.steps.Step``), then a sync. Each phase's
        first objects, which the phase before does not write, are issued before that phase's sync (``score_in``,
        ``select_in``, ``gather_in``)."""
        gather = self.gathers(st.subs)
        if self.ov.pools:
            self.pool(seq, L, S)
            self.score_in(seq, L, S)
            seq.sync()
        else:
            self.score_in(seq, L, S)
        self.score(seq, L, S)
        self.select_in(seq, L, S)
        seq.sync()
        self.select(seq, L, S)
        if gather:
            self.gather_in(seq, L, st)
        seq.sync()
        if gather:
            self.gather(seq, L, st)
            seq.sync()

    @staticmethod
    def gathers(subs: tuple[tuple[int, int, int], ...]) -> bool:
        """Whether a selecting step of sub-steps ``subs`` reads only the selected groups (``decode.qsa_gather``;
        ``GATHER``): where each splits along the chains (the model's: from 2052 positions on; the tests' small tops
        select before). A step of pieces (``attn256.AttnShape.pieces``) gathers in any case."""
        return all(split & 3 for *_, split in subs) and (GATHER or any(attn.AttnShape.pz(sp) for *_, sp in subs))

    @staticmethod
    def sub_steps(subs: tuple[tuple[int, int, int], ...]) -> list[tuple[int, int, int, int, int]]:
        """A step's sub-steps (``subs``: a round each) as (first entry, entries, first slot, slots, pieces): a round's
        sub-step two entries."""
        out = []
        for u, (a, n, split) in enumerate(subs):
            if not split & attn.SPLIT_KV:
                out.append((u, 2 if split & 3 == attn.SPLIT_ROUND else 1, a, n, attn.AttnShape.pz(split) + 1))
        return out

    def _gather_meta(self, subs: list[tuple[int, int, int, int, int]]) -> int:
        """The gather phase's metadata object (address) of sub-steps ``subs``."""
        return self.ov.dev.address("ACT", self.meta_gth[sum(e + Z * ((n + 1) // 2 + 1) for _, e, _, n, Z in subs)])

    def gather_in(self, seq: Sequence, L: int, st: Any) -> None:
        """Layer L's gather phase's first objects (``gather``), which the selection does not write: per column its
        metadata object and its first sub-step's F_ATT objects, issued before the selection's sync."""
        ov = self.ov
        subs = self.sub_steps(st.subs)
        meta = self._gather_meta(subs)
        u, e = subs[0][:2]  # (the first piece's)
        for c in range(COLS):
            seq.fill("X", c, meta, XB)
            for r in range(e):
                at = seq.fill("X", c, ov.dev.address("ACT", ov.fatt_object(L, c, u + r, st.b)), XB)
                st.fatt.append((at, L, c, u + r))

    def gather(self, seq: Sequence, L: int, st: Any) -> None:
        """Layer L's gather phase (``decode.qsa_gather``) on every column, per sub-step and piece (``sub_steps``) its
        F_ATT objects (the first piece's), its QSA objects (BM's rows of 2 slots from the piece's segment on each) and a
        last object in, then out: the F_ATT objects' words (the last piece's), a later piece's object's words, the
        compacted rows (piece 0's into CM, a later one's into its object) and the control stream's blocks (into CTL past
        block 0, piece z's ``STREAM_BYTES`` z further): a piece's objects on every column, then its outputs (the F_ATT
        objects' transfers recorded in st's ``fatt`` and ``fatt_hdr``: the second buffer's copy)."""
        ov = self.ov
        dev = ov.dev
        subs = self.sub_steps(st.subs)
        meta = self._gather_meta(subs)
        row, T = self.k["ROW_BYTES"], attn.OBJ_BYTES
        for c in range(COLS):
            QG.control_route(seq.txn, c)
        for i, (u, e, a, n, Z) in enumerate(subs):
            for z in range(Z):
                s0 = z * ov.ash.seg
                for c in range(COLS):
                    if i and not z:
                        for r in range(e):
                            at = seq.fill("X", c, dev.address("ACT", ov.fatt_object(L, c, u + r, st.b)), XB)
                            st.fatt.append((at, L, c, u + r))
                    for s in range(a, a + n, 2):  # (2 slots' selections an object, from the segment's first group)
                        seq.fill("X", c, dev.address("ACT", self.bm + s * self.bmrow + s0), XB,
                                 (STASH_ROW // 4, 2, self.bmrow // 4, STASH_ROW // 4))
                    seq.fill("X", c, meta, XB)  # (the piece's last object: ``hgth``'s, whatever its bytes)
                for c in range(COLS):
                    if z == Z - 1:
                        for r in range(e):
                            at = seq.drain("C", c, dev.address("ACT", ov.fatt_object(L, c, u + r, st.b)),
                                           4 * QG.HDR_WORDS)[0]
                            st.fatt_hdr.append((at, L, c, u + r))
                    rows = self.cm[c, u]
                    if z:
                        rows = self.po[c, u] + (z - 1) * T
                        seq.drain("C", c, dev.address("ACT", rows), 4 * QG.HDR_WORDS)
                        rows += attn.PIECE_ROWS
                    seq.drain("C", c, dev.address("ACT", rows), n * row, (row // 4, n, attn.QSA_ROW // 4, n * row))
                    seq.drain("C", c, dev.address("ACT", self.ctl[c, u] + QG.block_at(1, z)), QG.STREAM_BYTES)

    def chain(self, seq: Sequence, st: Any, u: int) -> None:
        """Sub-step u's control streams (its first entry's): each reading column's block 0 on A (a round's: the first
        chain's columns, for the columns 4 away too), the array's tasks after it (3 queued at most, once block 0 is
        done: the queue keeps 2 slots past it, and the host pushes nothing on A before ``chain_done``)."""
        rnd = st.subs[u][2] & 3 == attn.SPLIT_ROUND
        for c in range(self.ov.ash.nph if rnd else COLS):
            seq.fill("A", c, self.ov.dev.address("ACT", self.ctl[c, u]), 4 * QG.BLOCK0_LEN, packet=False)
            seq.device_task(c)
            seq.device_task(c)

    def chain_done(self, seq: Sequence, st: Any, u: int) -> None:
        """Wait for sub-step u's control streams' last reads (their LOCK_DONE, then 0 again): later host pushes on A
        queue after them."""
        rnd = st.subs[u][2] & 3 == attn.SPLIT_ROUND
        for c in range(self.ov.ash.nph if rnd else COLS):
            lock = txn.tile_address(c, 0, txn.SHIM_LOCK0 + 16 * QG.LOCK_DONE)
            seq.txn.maskpoll32(lock, QG.DONE, 0x3F)
            seq.txn.write32(lock, 0)
            seq.device_done(c)

    def cm_object(self, seq: Sequence, c: int, u: int) -> None:
        """The attention's QSA object of column c's sub-step u (its first entry's): the gather's compacted rows."""
        seq.fill("X", c, self.ov.dev.address("ACT", self.cm[c, u]), XB)

    def attn_object(self, seq: Sequence, L: int, c: int, a: int) -> None:
        """Layer L's sub-step's QSA object on column c (its first slot a): BM's 4 rows from a's (``attn256.QSA_ROW``
        bytes each), from the column's core's first group on (``patch``)."""
        assert attn.QSA_ROW * 4 == XB
        self.rows.append((seq.fill("X", c, self.ov.dev.address("ACT", self.bm + a * self.bmrow), XB,
                                   (attn.QSA_ROW // 4, 4, self.bmrow // 4, attn.QSA_ROW // 4)), L, c, ATT_K, a))

    def pool(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's pooled key (module docstring: the block ``pooled``): column COL's metadata
        object, IDX[L][b % 2], KEYS' window of the key's record in; the record out. 8 slots: the blocks b0, b
        (``pair``): IDX[L][b0 % 4], IDX[L][b % 4], KEYS' window of b0's record; its two records out."""
        dev = self.ov.dev
        self.rows.append((seq.fill("X", COL, dev.address("ACT", self.meta[0]), XB), L, COL, META_K, 0))
        self.rows.append((seq.fill("X", COL, dev.address("GOBJ", self.idx[L, 0] - 256), XB), L, COL, IDX_K, 0))
        if self.slots == 8:
            self.rows.append((seq.fill("X", COL, dev.address("GOBJ", self.idx[L, 0] - 256), XB), L, COL, IDX2_K, 0))
        self.rows.append((seq.fill("X", COL, dev.address("GOBJ", self.recs[L] - 256), XB), L, COL, REC_IN, 0))
        self.rows.append((seq.drain("C", COL, dev.address("GOBJ", self.recs[L]), self.rec * self.slots // 4)[0],
                          L, COL, REC_OUT, 0))

    @staticmethod
    def pooled(p: int, S: int) -> int:
        """The block a step of S slots at position p pools (module docstring)."""
        return max(0, (p + S - 4) // RING)

    def pair(self, p: int, S: int) -> tuple[int, int]:
        """The blocks (b0, b) a step of S slots at position p pools (module docstring; 4 slots: b0 = b)."""
        b = self.pooled(p, S)
        return (b - 1 if self.slots == 8 and b and RING * b - 1 >= p else b), b

    def bds(self) -> QsaRows:
        """The step's transfers that the position patches (``begin`` on)."""
        at, L, c, kind, s = self.rows.array().T
        # (an address: the layer's object plus an offset that every layer has: ``patch`` computes those once)
        home = np.zeros(len(at), np.int64)
        for of, kinds in (({x: self.idx[x, 0] for x in self.layers}, (RING_K, IDX_K, IDX2_K)),
                          (self.recs, (REC_IN, REC_OUT, SC_KEYS)), ({x: self.csw[x, 0] for x in self.layers}, (CSW_K,))):
            sel = np.isin(kind, kinds)
            home[sel] = [of[x] for x in L[sel].tolist()]
        keys, part = np.unique(np.stack([c, kind, s], 1), axis=0, return_inverse=True)
        return QsaRows(at, home, keys, part.reshape(-1), bd_lines(at))

    # ------------------------------------------------------------------
    # A step's position
    # ------------------------------------------------------------------

    def patch(self, words: np.ndarray, rows: QsaRows, p: int, S: int, buf: int = 0) -> None:
        """The transfers ``rows`` (``bds``) of a step of S slots at position p in its transaction's words (their lines,
        ``QsaRows.lines``, still to flush; ``buf``: its transaction buffer, whose CSW objects it reads: a step's two
        transactions share ``rows``): slot s's raw keys into ring slot q % 4 of ring q // 4 % ``nring`` (q = p + s);
        the pooled blocks' (``pair``: b0, b) metadata object (4 slots: lane b % 8; 8 slots: module docstring's q), their
        rings IDX[L][b0 % nring] (and IDX[L][b % nring]) and KEYS' window from record b0 // 8 in, the record (two)
        out; the score's metadata of j chunks, its windows and keys out, the select's metadata of m objects, its K16
        windows and bits out (``Shape``); the attention's QSA objects from their cores' first groups
        (``attn256_steps.att_words``' g0)."""
        c, kind, s = rows.keys.T
        sh = Shape.of(p, S)
        b0, b = self.pair(p, S)
        q = p + s
        dev, ash = self.ov.dev, self.ov.ash
        bnd = np.zeros((S, ash.nph), np.int64)  # (an attention object's slot's group's bounds, ``bounds``)
        for i in range(S):
            if ash.splits(g := (p + i) // attn.POS_PER_GROUP):
                bnd[i] = ash.bounds(g)[:ash.nph]
        g0 = bnd[s, c % ash.nph]
        ring = np.select([kind == RING_K, kind == IDX2_K], [q // RING, b], b0) % self.nring * self.ipitch
        a = dev.address("ACT")
        j, m = sh.j, sh.m
        meta_sel = np.array([self.meta_sel[min(int(x), self.slots - 1), m] for x in s.tolist()], np.int64)
        lanes = b % KEYS if self.slots == 4 else b0 % KEYS + KEYS * (b0 == b)  # (META's object, ``meta_writes``)
        go = dev.address("GOBJ")
        addr = np.select(
            [kind == RING_K, kind == META_K, (kind == IDX_K) | (kind == IDX2_K), kind == REC_IN, kind == REC_OUT,
             kind == SC_META, kind == SC_KEYS, kind == SC_OUT, kind == SEL_META, kind == SEL_K16, kind == SEL_OUT,
             kind == CSW_K],
            [go + ring + 4 * (self.dim // COLS) * c + 4 * self.dim * (q % RING), a + self.meta[lanes], go + ring - 256,
             go + b0 // KEYS * self.rec - 256, go + b0 // KEYS * self.rec, a + self.meta_s[j, self.qi_objects(S)],
             go - 256 + OBJ_RECS * self.rec * CHUNK * j * c, a + self.k16 + 384 * j * c, a + meta_sel,
             a + self.k16 + s * self.krow - 256, a + self.bm + s * self.bmrow,
             a + buf * self.cpitch - 256],
            a + self.bm + s * self.bmrow + (g0 & ~3))
        n = np.select([kind == RING_K, kind == REC_OUT, kind == SC_KEYS, kind == SC_OUT, kind == SEL_K16,
                       kind == SEL_OUT],
                      [2 * C_LEN, self.rec * self.slots // 4, CHUNK * j * XB, S * 384 * j, m * XB,
                       2 * 2 * C_LEN * m], XB)
        self.ov.bd_words(words, rows.at, rows.home + addr[rows.part], n[rows.part])

    def rotation(self, b: int, cs: np.ndarray) -> None:
        """The rotation [cos 32 | sin 32] (fp32, ``decode.attn256.rope_cs``) of block b's first position into its
        IDX object, in every layer (flushed)."""
        v = self.ov.dev.view("GOBJ")
        for L in self.layers:
            o = self.idx[L, b % self.nring] + self.k["IDX_ROT"]
            v[o:o + 256] = np.asarray(cs, np.float32).view(np.uint8)
            self.ov.dev.flush("GOBJ", o, 256)

    def csw_words(self, p: int, S: int) -> np.ndarray:
        """A step's CSW words (int32, ``W_*``)."""
        sh = Shape.of(p, S)
        w = np.zeros(16, np.int32)
        w[[W_S, W_P, W_B, W_TOP, W_J, W_M, W_L]] = S, p, sh.b, self.top, sh.j, sh.m, sh.long
        return w

    def write_csw(self, buf: int, p: int, S: int, cs: np.ndarray) -> None:
        """Buffer ``buf``'s CSW objects of a step at p (cs: its slots' rotations (S, 64) fp32), flushed."""
        dev = self.ov.dev
        v = dev.view("ACT")
        rot = np.zeros((self.slots, 64), np.float32)
        rot[:S] = cs
        body = np.concatenate([rot.reshape(-1).view(np.uint8), self.csw_words(p, S).view(np.uint8)])
        for L in self.layers:
            o = self.csw[L, buf] + self.k["CSW_CS"]
            v[o:o + body.size] = body
            dev.flush("ACT", o, body.size)

    # ------------------------------------------------------------------
    # Reads (tests)
    # ------------------------------------------------------------------

    def keys(self, L: int, n: int) -> np.ndarray:
        """(n, dim) fp32: layer L's keys of blocks 0 .. n - 1 (fetched)."""
        dev = self.ov.dev
        dev.fetch("GOBJ")
        v = dev.view("GOBJ")
        out = np.empty((n, self.dim), np.float32)
        for b in range(n):
            o = self.recs[L] + b // KEYS * self.rec
            out[b] = block_values(v[o:o + self.rec].reshape(-1, KEYS, 9)[:, b % KEYS]).reshape(-1)
        return out

    def queries(self, S: int) -> np.ndarray:
        """(S, heads, dim) fp32: the last layer's index query rows of the step's slots (QI, fetched)."""
        from ml_dtypes import bfloat16
        self.ov.dev.fetch("ACT")
        v = self.ov.dev.view("ACT")[self.qi:self.qi + 2 * self.slots * self.heads * self.dim]
        return v.view(bfloat16).astype(np.float32).reshape(self.slots, self.heads, self.dim)[:S]

    def block_keys(self, S: int, n: int) -> np.ndarray:
        """(S, n) int16: the last score phase's keys of blocks 0 .. n - 1 per slot (K16, fetched)."""
        self.ov.dev.fetch("ACT")
        v = self.ov.dev.view("ACT")
        return np.stack([v[self.k16 + s * self.krow:self.k16 + s * self.krow + 2 * n].view(np.int16) for s in range(S)])

    def selection(self, S: int, n: int) -> np.ndarray:
        """(S, n) bool: the last select phase's bits of blocks 0 .. n - 1 per slot (BM, fetched)."""
        self.ov.dev.fetch("ACT")
        v = self.ov.dev.view("ACT")
        rows = np.stack([v[self.bm + s * self.bmrow:self.bm + (s + 1) * self.bmrow] for s in range(S)])
        return np.unpackbits(rows, axis=1, bitorder="little")[:, :n].astype(bool)


def _split(address: int) -> tuple[int, int]:
    """A device address's low and high words."""
    return address & 0xFFFFFFFF, address >> 32
