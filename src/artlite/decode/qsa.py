"""QSA's pooled index keys on the decode overlay (Qwen4's indexer, ``QwenConfig.indexer_heads``; llama.cpp's
``src/models/qwen4exp.cpp``). Up to ``indexer_top + qsa_block - 1`` positions every query attends every key
(``models.qwen35.qwen``): a step writes the keys of the blocks of ``qsa_block`` positions, which the selection reads
past them.

The indexer's key rows are a block of attn_in ("ik": ``indexer_dim`` / 8 rows a column, BFP16 tiles, fp32 out), its query
rows a region after attn_in that no step streams ("attn_iq", ``models.qwen35.image``). Per attention layer L, in GOBJ (a
snapshot keeps them):

- IDX[L][h], an X object per block parity h: the ring of a block's raw keys ([position % 4][dim] fp32: column c's rows
  at dim / 8 c of its position's, the rest of its C object past the key norm's weights, ``raw_drain``), then the key
  norm's weights (a step's positions span two blocks: the one that completes in it and the next);
- REC[L], an X object per record of 8 blocks' keys: the record ([d-block dim / 8][key 8] bfp16 panels, ``decode.kv``'s
  K panels: a key's d-block 9 bytes, ``operators.bfp16``), then per key the rotation of its block's first position
  [cos 32 | sin 32] fp32 (``rotation``: the host writes it at the block's steps).

A step of S <= 4 slots at positions p .. p + S - 1 drains each slot's raw keys into the ring of its block's parity (the
positions take distinct ring slots) and runs after its attention one phase of one slot on column ``COL`` (``pool``) for
block b = max(0, (p + S - 4) // 4) (``pooled``): the block that completes in the step (4 b + 3 among its positions)
where one does, else the last complete block again (its ring is untouched since: the same bytes into its lane) or block
0 before it completes (which no query reads: QSA scores the complete blocks up to a query's), so that every position
patches the same phase. The phase takes its metadata object (``META``'s b % 8: ``hinjc``'s K_HEPS commands from M_HE
``E0`` + 2 (b % 8) on), IDX[L][b % 2], then record b // 8. The helper (``hidx``, a page of its own) normalizes the sum of
the ring's keys with the first, rotates it and puts it as bfp16 blocks into lane b % 8 of the second, which goes out into
its place."""

from typing import Any

import numpy as np

from ..operators.bfp16 import block_values
from ..operators.design import COLS
from ..overlay import Sequence
from .protocol import (
    C_LEN,
    F_MAIN,
    M_FLAGS,
    M_HCOMB,
    M_HE,
    M_HNA,
    M_HNC,
    M_HNI,
    M_HS,
    M_NS,
    M_NT,
    M_NX,
    META,
    XB,
    XPAY,
)

COL = 1  # (the pooled key's column: a chain's second, which emits no records, ``decode.attn256``)
E0 = 24  # (the phase's first command, M_HE: ``hinjc``'s K_HEPS of object 16 + 2 j + h, ``hidx``)
RING, KEYS = 4, 8  # (the ring's positions: a block's; the keys of a record)
RING_K, META_K, IDX_K, REC_IN, REC_OUT = range(5)  # (the kinds of the transfers a position patches)


class QsaTransfers:
    """A model overlay's pooled index keys (module docstring): its buffers, the phase's metadata objects, the raw keys'
    drains (``raw_drain``: attn_in's, after K and V), the pooled key's phase (``pool``) and what a step's position
    patches (``patch``, ``rotation``); ``keys`` reads a layer's keys back. ``ov``: the overlay (``models.qwen35``'s, of
    hyper-connections)."""

    def __init__(self, ov: Any):
        self.ov = ov
        cfg = ov.cfg
        self.dim = cfg.indexer_dim
        assert cfg.qsa_block == RING and self.dim // COLS * 4 == C_LEN, \
            "QSA: blocks of 4 positions, a column's raw key rows half a C object"
        self.layers = [L for L in ov.layers if cfg.attention[L]]
        self.rec = 9 * self.dim  # (a record's bytes: 8 keys of dim / 8 blocks of 9 bytes)
        self.ring = RING * 4 * self.dim  # (IDX's ring bytes, then the weights'; the drains' rest past them)
        self.junk = self.ring + 4 * self.dim
        assert self.rec + KEYS * 256 <= XPAY and self.junk <= XPAY
        self._bds: list[tuple[int, int, int, int, int]] = []

    def plan(self) -> None:
        """The buffers' offsets (the overlay's ``_take``)."""
        take = self.ov._take
        self.meta = [take("ACT", XB) for _ in range(KEYS)]
        self.nrec = -(-self.ov.max_positions // (RING * KEYS))
        self.idx = {(L, h): take("GOBJ", 256 + self.junk + self.ring) + 256 for L in self.layers for h in (0, 1)}
        self.recs = {L: take("GOBJ", self.nrec * XB) + 256 for L in self.layers}  # (REC[L]: its records' payloads)

    def load(self) -> None:
        """The rings and records zero, the key norm's weights (flushed)."""
        dev = self.ov.dev
        v = dev.view("GOBJ")
        for L in self.layers:
            w = self.ov._f32(f"blk.{L}.indexer.k_norm.weight").view(np.uint8)
            for h in (0, 1):
                o = self.idx[L, h]
                v[o - 256:o + self.junk + self.ring] = 0
                v[o + self.ring:o + self.junk] = w
                dev.flush("GOBJ", o - 256, 256 + self.junk + self.ring)
            p = self.recs[L]
            v[p - 256:p - 256 + self.nrec * XB] = 0
            dev.flush("GOBJ", p - 256, self.nrec * XB)

    def meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """The phase's metadata objects (``META``'s j: lane j's commands, a combine's kind of the Engram's sums,
        ``protocol``'s M_HCOMB 4): (ACT offset, bytes) each."""
        out = []
        for j, off in enumerate(self.meta):
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS], m[M_NX], m[M_NT], m[M_HCOMB] = F_MAIN, 1, 2, 0, 4  # (one slot's work at any S)
            m[M_HNI], m[M_HE], m[M_HNA], m[M_HNC], m[M_HS] = 2, E0 + 2 * j, 0, 0, 0
            out.append((off, m.view(np.uint8)))
        return out

    def begin(self) -> None:
        """A step's build starts: its transfers that the position patches, from none."""
        self._bds = []

    def raw_drain(self, seq: Sequence, L: int, S: int, c: int) -> None:
        """Column c's raw key rows of S slots (attn_in's last C object of each slot: its dim / 8 rows, then what the
        staging held) -> slot s's into the ring of its position's block parity at the position's slot (``patch``), the
        rest past the weights. A drain per slot: two blocks' rings are no affine walk (each ring has the weights after
        it), and the tasks cost ~0.5 us each."""
        n0 = self.dim // COLS
        for s in range(S):
            at = seq.drain("C", c, self.ov.dev.address("GOBJ", self.idx[L, 0] + 4 * n0 * c), 2 * C_LEN,
                           (n0, 2, self.junk // 4, self.dim))[0]
            self._bds.append((at, L, c, RING_K, s))

    def pool(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's pooled key after its attention (module docstring: the block ``pooled``): column COL's metadata
        object, IDX[L][b % 2], the key's record in; the record out."""
        dev = self.ov.dev
        self._bds.append((seq.fill("X", COL, dev.address("ACT", self.meta[0]), XB), L, COL, META_K, 0))
        self._bds.append((seq.fill("X", COL, dev.address("GOBJ", self.idx[L, 0] - 256), XB), L, COL, IDX_K, 0))
        self._bds.append((seq.fill("X", COL, dev.address("GOBJ", self.recs[L] - 256), XB), L, COL, REC_IN, 0))
        self._bds.append((seq.drain("C", COL, dev.address("GOBJ", self.recs[L]), self.rec)[0], L, COL, REC_OUT, 0))

    @staticmethod
    def pooled(p: int, S: int) -> int:
        """The block a step of S slots at position p pools (module docstring)."""
        return max(0, (p + S - 4) // RING)

    def bds(self) -> np.ndarray:
        """The step's transfers that the position patches (``begin`` on): (BD word index, layer, column, kind, slot)
        each."""
        return np.array(self._bds, np.int64).reshape(-1, 5)

    def patch(self, words: np.ndarray, bds: np.ndarray, p: int, S: int) -> np.ndarray:
        """The transfers ``bds`` (``bds``) of a step of S slots at position p in its transaction's words: slot s's raw
        keys into ring slot q % 4 of block parity q // 4 % 2 (q = p + s); the pooled block b's (``pooled``) metadata
        object of lane b % 8, its ring IDX[L][b % 2] and record b // 8 in and out. Returns the words' byte offsets (to
        flush)."""
        at, L, c, kind, s = bds.T
        q, b = p + s, self.pooled(p, S)
        dev = self.ov.dev
        idx = np.array([self.idx[x, h] for x, h in zip(L.tolist(), np.where(kind == RING_K, q // RING % 2, b % 2).tolist(),
                                                        strict=True)], np.int64)
        rec = np.array([self.recs[x] for x in L.tolist()], np.int64) + b // KEYS * XB
        g = dev.address("GOBJ")
        addr = np.select([kind == RING_K, kind == META_K, kind == IDX_K, kind == REC_IN],
                         [g + idx + 4 * (self.dim // COLS) * c + 4 * self.dim * (q % RING),
                          np.full(len(at), dev.address("ACT", self.meta[b % KEYS])), g + idx - 256, g + rec - 256],
                         g + rec)
        self.ov._bd_words(words, at, addr, np.select([kind == RING_K, kind == REC_OUT], [2 * C_LEN, self.rec], XB))
        return np.concatenate([4 * at, 4 * at + 8])

    def rotation(self, b: int, cs: np.ndarray) -> None:
        """The rotation [cos 32 | sin 32] (fp32, ``decode.attn256.rope_cs``) of block b's first position into its
        slot of the block's record, in every layer (flushed)."""
        v = self.ov.dev.view("GOBJ")
        for L in self.layers:
            o = self.recs[L] + b // KEYS * XB + self.rec + 256 * (b % KEYS)
            v[o:o + 256] = np.asarray(cs, np.float32).view(np.uint8)
            self.ov.dev.flush("GOBJ", o, 256)

    def keys(self, L: int, n: int) -> np.ndarray:
        """(n, dim) fp32: layer L's keys of blocks 0 .. n - 1 (fetched)."""
        dev = self.ov.dev
        dev.fetch("GOBJ")
        v = dev.view("GOBJ")
        out = np.empty((n, self.dim), np.float32)
        for b in range(n):
            o = self.recs[L] + b // KEYS * XB
            out[b] = block_values(v[o:o + self.rec].reshape(-1, KEYS, 9)[:, b % KEYS]).reshape(-1)
        return out
