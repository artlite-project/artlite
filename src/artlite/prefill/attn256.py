"""The prefill of the gated attention of head_dim 256 (``decode.attn256``: the qwen35 models' full-attention layers,
Spark-X's full and sliding-window layers): a T-token chunk at position p0 (a multiple of 32) from the attn_in GEMMs'
output G (``prefill.gemm``: per column [q + gate of its QC heads | K part | V part]: KV head h's dims in the NPH = 8 / KV
heads columns NPH h ..) to the attn_out GEMM's A.

Spark-X (``AttnSpec``: no norms, a gate per head, ``window``): the prep rotates q (times log2(e) / 16) and k without
norms, by the layer kind's pairs; a Q slot holds single Q panels and, in d-block 0's lo panel, the head's sigmoid(gate)
of its 8 tokens (no gate slots: half the slots the attention streams); a sliding-window layer's records go to a
staging the attention reads at static offsets, its ring of the decode filled from there (``PrefillAttnOperator``).

``AttnPrepOperator``: per column c, cores 2 .. 1 + QC one per q head (the column's heads QC c ..), core 2 + QC the
column's KV role. Per 8 tokens a Q core turns its head's rows into the attention's operands: q / rms(q) q_norm, the
NeoX rotation of dims 0 .. 63, x log2(e) / 16 (scores in log2 units), as bfp16 panels of 8 queries x 8 dims, per d-block
hi then lo (4608 B), then sigmoid(gate) (256 bf16 per query, padded to 4608 B: per d-block 144 B as a Q panel pair).
QS holds per column and token group [the column's heads' Q panels | their sigmoid(gate)] (``SLOT`` bytes per head each).
The 2 x KV heads jobs of the KV cores (``AttnPrepOperator.kv_job``: one every 8 / (2 KV heads) columns; 9B / 27B every
column, MiniCPM-V every other): K head h (rms(k) k_norm, rotated) as records of blocks of 8 dims, then V head h as records of
blocks over the 8 positions, in the decode's cache layout (``decode.kv``, d-block major: two K records [d-block][record 2],
two V records [d-block][record 2]): the chunk's groups from p0 / 32 on (scratchpad
parameter ``QA_KV``), so the decode continues from them. cos / sin of the
tokens' positions from a table (``cs_table``; parameter ``QA_CS``: the row of the chunk's first token): the static rows
of every text position, or rows the host writes past them for a chunk of image tokens (M-RoPE: ``cs_rows``).

``PrefillAttnOperator``: per column 4 cores, passes of 32 QG queries (QG = 2 when a column holds one q head, the L1 of
the 9B's two heads: half the history's re-streams, else 1); core r takes the QG token groups QG r .. of the pass for
each of the column's heads (QC QG row panels: an O of QC QG x 8 KB) and streams the cache groups up to the pass's (the
KV head's stream broadcast to the 4 NPH cores of its columns; with two row panels per core and 4 columns per KV head on
two streams, ``two_streams``: one stream's memtile channel bound the history's re-streams): per K record the scores on
the MMUL (Q hi + lo against K, two products: one loop over a pair of records' panels [d-block][record 2], the Q slots'
[d-block][hi | lo]; P V over the V object's pairs of records [d-block][record 2]), per group of 32 positions the softmax (a
row's maximum is raised, rescaling o and l, only when the group's exceeds it by 2^16: the per-dimension norm weights
leave scores unbounded), P = 2^(s - m) by the vexp2 exp2 (vexp2 builds an exact 2^n; 0.59 ULP) as bfp16 panels (hi + lo
with ``pp`` 2: the readout models'), o += P V; at the pass's end o / l sigmoid(gate) as the attn_out GEMM's bfp16 A
panels. Within 0.7% of the exact attention on the same operands (with hi + lo P the error equals the output's own rounding,
vs. 1.5-3x of it with single P), ~1% rms of llama.cpp's attn_gated.

Two streams: a row panel's o in a dedicated 16 KB region (P V loads and stores each o in place: in one region they
conflicted, 532 cycles per group against 305 scheduled), the softmax in two passes over both row panels' 512 scores
(pass 1's P and f in a separate buffer), and the row sums l on the MMUL: P V adds P E^T (E a panel of 1 / 8), the
sum of the bfp16 P that o takes.

Time (T = 512, per layer alone, at p0 = 0 / 4K / 16K): the 27B 1.38 / 6.89 / 22.1 ms (its compute compiled out at
16K: 20.6, the KV re-streams of the 32-query passes at the DDR ceiling). The 1B (T = 2048 at p0 = 64K / 123K) 50.5 / 93.1
ms (44.2 / 80.6 with every kernel compiled out: the DDR's 55-57 GB/s), per 32-key group and core ~1370 cycles: QK 590,
the softmax 308, P V 354.
"""

import math
from collections.abc import Iterable

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode import attn256 as AT
from artlite.decode.attn256 import AttnConfig
from artlite.npu_regs import window_counter_writes
from artlite.operators import kmath, templating
from artlite.operators.base import ArgSpec, ArtcOperator
from artlite.operators.bfp16 import PANEL_BYTES, PANEL_ELEMS, panel_elems
from artlite.operators.chain import ChainPart, chained_fill
from artlite.operators.design import (
    COLS,
    MAX_BD_ITER,
    MAX_INNER_WORDS,
    SHIM_QUEUE,
    check_bd_iterations,
    steps,
    stream_walk,
)
from artlite.operators.fused import repeat
from artlite.operators.kernel_source import kernel_prefix
from artlite.operators.l1_layout import REGION, pin_l1_buffers
from artlite.operators.util import Attr, arg_elems, bf16_hilo, cos_sin_rows, mask64, regions
from artlite.prefill.gemm import Layout

from ..array.model import Module
from ..iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    ObjectFifoHandle,
    Program,
    Runtime,
    RuntimeData,
    ScratchpadParameter,
    TaskGroup,
    Worker,
    sync_parameters,
)
from ..iron.controlflow import forever_, range_
from ..iron.device import Tile
from ..iron.recorder import Val
from ..iron.registers import npu_write32
from ..iron.taplib import TensorAccessPattern
from ..iron.types import array

HD = AT.HD
ND = AT.ND
SLOT = 2 * AT.REC_K  # bytes per head of a token group's Q panels (and of its sigmoid(gate): 4096 B used); of a pair of records
GROUP = AT.OBJS * AT.OBJ_BYTES  # bytes of a cache group (32 positions: a K object, a V object)
OBJ_ELEMS = AT.OBJ_BYTES // 2  # bf16 of a cache object
A_SET = ND * PANEL_ELEMS  # bf16 of a set of 32 A panels (ND panels of 72 B)
PREP_ROW = 576  # bf16 of a row of the prep's QS and KV taps (a BD's inner dimension: at most ``MAX_INNER_WORDS`` words)
PASSES_IN_FLIGHT = 2  # a pass queues one task per shim channel: its fills wait for the pass before the last
assert PREP_ROW // 2 <= MAX_INNER_WORDS and PASSES_IN_FLIGHT <= SHIM_QUEUE
# Scratchpad parameters, one name for every operator size (a library's runtime sequence reads at most 32): a parameter's
# range is the tightest of the operators that read it, so the KV arguments extend past the caches by the largest chunk
# less the smallest (the operators' ``kv_pad``; ``ChunkPrefill.SHARED_KV_RANGE``): without it a smaller chunk could not
# start where a larger one would overrun the caches.
QA_CS = "qa_cs"  # bf16 offset of the chunk's rows in the cos / sin table (128 p0)
QA_KV = "qa_kv"  # bf16 offset of the chunk's first cache group (GROUP / 2 * p0 / 32)
QA_N = "qa_n"  # p0 / 32 + 1 (cache groups every attention pass streams first; the cores' count); non-causal: the
# prompt's groups
QA_NK = "qa_nk"  # (non-causal) the prompt's keys in its last group (1 .. 32)
QA_OFF = "qa_off"  # bf16 offset of the chunk's second cache group
QA_CS_SWA = "qa_cs_swa"  # (a sliding-window layer's prep) bf16 offset of the chunk's rows in its cos / sin table
# (a sliding-window layer's attention) the ring's two pieces (first slot as a bf16 offset, groups: ``ring_pieces``) of
# the window's history before the chunk (into the staging's head) and of the chunk's groups (from the staging): one name
# for every size (only the ring's transfers read them, of one shape; a library reads at most 32 parameters)
QA_HA, QA_HAN, QA_HB, QA_HBN = "qa_ha", "qa_han", "qa_hb", "qa_hbn"
QA_CA, QA_CAN, QA_CB, QA_CBN = "qa_ca", "qa_can", "qa_cb", "qa_cbn"
# (QSA, a chunk in window 1 or later: ``PrefillAttnOperator(qsa=2)``) the full windows before the chunk's (the cores'
# count) and those of its last band less 1 (their task's repeats: a repeat parameter has no other use), the bf16
# offsets of its window's masks in BM and of its window's first cache group, the groups of its window before the
# chunk's second, the bf16 offsets of the last band's first window in BM and in the cache
QA_KN, QA_KW, QA_MW, QA_KO, QA_NL, QA_BM, QA_BK = "qa_kn", "qa_kw", "qa_mw", "qa_ko", "qa_nl", "qa_bm", "qa_bk"
QSA_WINDOW = 128  # (QSA) cache groups of a window: a query's bytes of BM per window (a byte a group: its 8 blocks' bits)
QSA_PITCH = 32 * QSA_WINDOW  # (QSA) BM's tokens per window (a window's positions, every QSA chunk's at most: one QA_MW
# for every size)
QSA_BAND = MAX_BD_ITER  # (QSA) full windows a task streams at most (its BDs' iteration): ``PrefillAttnOperator``'s bands
QSA_POS = 32 * QSA_WINDOW  # (QSA) positions of a window
PW = 2 * 512  # bytes of the attention softmax's scratch (P and f)
PW_TWO = 4 * 320  # (two streams) the scratch's bytes: the row panels' P panels, hi + lo P's lo from 640
PF_TWO = 2 * 2 * 512 * 2  # (two streams) the softmax's pass 1 output: P, f of both row panels' 512 scores, bf16
GATE_AT = PANEL_BYTES // 2  # (a gate per head) bf16 index in a Q slot of its 8 tokens' sigmoid(gate): d-block 0's lo panel


def pass_groups(cfg: AttnConfig, T: int) -> int:
    """QG: the token groups per core and head in a 32 QG-token attention pass (2 when a column holds one q head and T
    allows, the L1 of the 9B's two heads: half the history's re-streams); QS holds the slots pass by pass."""
    return 2 if cfg.num_attention_heads == COLS and T % 64 == 0 else 1


def two_streams(cfg: AttnConfig, T: int) -> bool:
    """Whether the prefill attention of a T-token chunk takes each KV head's cache on two streams (two row panels per
    core: one q head per column and QG = 2, or two q heads; a KV head's 4 columns at least, each stream from two
    shims)."""
    qc = cfg.num_attention_heads // COLS
    return COLS // cfg.num_key_value_heads >= 4 and qc * pass_groups(cfg, T) == 2


def part_walk() -> TensorAccessPattern:
    """The two-stream attention's (``two_streams``) memtile walk of one shim channel's part of a stream object (the two
    parts make the object): d-blocks 8 i .. of a stream's half of a K or V object's two pairs of records or of two slots
    ([piece 2][d-block 8][144 B]) -> [d-block][piece][144 B]. (One stream's objects are a K pair, a V pair or a slot: as
    they lie in DDR.)"""
    return stream_walk(SLOT // 4, [(ND // 4, 72), (2, SLOT // 8), (72, 1)])


def cs_rows(cfg: AttnConfig, positions: np.ndarray | range, kind: str = "full") -> np.ndarray:
    """(n, 2 rot) fp32: per position (text, or M-RoPE (T, H, W)) [cos rot | sin rot] of the rotated pairs
    (``cfg.rope_theta``; a windowed spec's sliding-window layer, ``kind`` "swa": its 128 pairs)."""
    return cos_sin_rows(cfg.rope_theta(positions) if kind == "full"
                        else cfg.rope_theta(positions, kind))  # ty: ignore[too-many-positional-arguments]  # (windowed)


def cs_table(cfg: AttnConfig, n: int, kind: str = "full") -> np.ndarray:
    """(n, 2 rot): ``cs_rows`` of the text positions 0 .. n - 1, fp32 (a sliding-window layer's 128 pairs: bf16, as the
    decode's: their rows in the prep's L1 at half the bytes)."""
    rows = cs_rows(cfg, range(n), kind)
    return rows if kind == "full" else rows.astype(bfloat16)


def rot_pairs(kind: str) -> int:
    """The rotated pairs of a layer kind: a full layer's first 32 (``AT.ROT``), a sliding-window layer's 128."""
    return AT.ROT if kind == "full" else HD // 2


def ring_pieces(g0: int, n: int, nr: int) -> tuple[int, int, int, int]:
    """Groups g0 .. g0 + n - 1 of a ring of nr groups (group g at slot g % nr; n >= 2) as two pieces (first slot,
    groups): split where they wrap the ring, else before the last group (the transfers' tasks the same at every
    position)."""
    a = g0 % nr
    assert 2 <= n <= nr, (n, nr)
    if a + n <= nr:
        return a, n - 1, a + n - 1, 1
    return a, nr - a, 0, n - (nr - a)


_PREP = templating.load("artlite/prefill/attn256.prep.cc.jinja")


class AttnPrepOperator(ArtcOperator):
    """The attention prep of a chunk (module docstring). Runtime sequence: G (attn_in's output, ``layout``), CS (the
    cos / sin table of ``cs_positions`` rows, as bf16 pairs), NRM (q_norm | k_norm fp32; none without norms), QS (per
    column, token group and head a ``SLOT``, pass-major: [32 QG-token pass][column][token group 4 QG][Q | gate][head],
    ``pass_groups``; a sub-chunk's part of a chunk's QS contiguous),
    KV (one layer's cache: the KV heads' of ``attn.AttnShape.head_bytes``, ``kv_pad`` bytes past them). Parameters:
    ``QA_CS`` = 128 x the table row of the first token (default p0), ``QA_KV`` = GROUP / 2 * p0 / 32 (``params``).

    ``qg``: QS's passes of 32 qg queries (default ``pass_groups``; the split attention's ``attn256_split.QG``).
    ``spec`` (``decode.attn256.AttnSpec``) and ``kind``: Spark-X's attention: no norms (q times log2(e) / 16 by hi / lo
    products, k as it is), the rotation of the kind (a full layer's 32 pairs, a sliding-window layer's 128: CS rows of
    [cos 128 | sin 128] bf16, ``cs_table(kind=)``), a gate per head (``spec.gate`` "head": a Q core's object [its head's
    8 q rows | 8 rows of ``GW`` values from the gate block, the column's QC gates first]; its slot holds the single Q
    panel per d-block and, in d-block 0's lo panel, the 8 tokens' sigmoid(g) as bf16 (``GATE_AT``): one slot per head
    and token group, no gate slot: ``tg_slots``). ``hist`` (a sliding-window layer): KV is the
    attention's staging (``PrefillAttnOperator``'s S: per KV head ``hist`` groups of the window's history, then the
    chunk's), the chunk's records after the history at a static offset (no ``QA_KV``). ``q`` False: K and V alone
    (``layout`` of their blocks, no QS: a drafter's records, ``models.spark.dspark``); ``staged``: KV a staging whose
    records start at the static offset ``hist`` groups (0 too). ``t_param``: the scratchpad parameter holding T
    (``prefill.chunks``), which the cores' loops read: one device for every T (``item_params``)."""

    STACK = 3072
    GW = 16  # (a gate per head) gate values a Q core reads per row from the column's gate block (32 bytes: aligned rows)

    @property
    def tg_slots(self) -> int:
        """Slots per head and token group in QS: [Q | sigmoid(gate)], or (a gate per head) Q alone."""
        return 1 if self.gh else 2
    pfx = kernel_prefix("qap")

    def __init__(self, *, T: int, cfg: AttnConfig, layout: Layout, head_bytes: int, cs_positions: int,
                 spec: AT.AttnSpec = AT.QWEN, kind: str = "full", hist: int = 0, q: bool = True, staged: bool = False,
                 qg: int = 0, kv_pad: int = 0, t_param: str = ""):
        self.kvh = cfg.num_key_value_heads
        assert cfg.head_dim == HD and cfg.rope_dims == 2 * AT.ROT and COLS % (2 * self.kvh) == 0
        assert T % 32 == 0, "whole cache groups"
        check_bd_iterations(T // 8, "AttnPrep")
        assert ({"q"} if q else set()) | {"k", "v"} <= set(layout.off)
        self.staged = staged or hist > 0
        assert kind in ("full", "swa") and (kind == "full" or not spec.norms) and (not self.staged or kind == "swa"), \
            (kind, hist)
        self.spec, self.kind, self.hist, self.q = spec, kind, hist, q
        self.norms, self.gh = spec.norms, spec.gate == "head"
        assert not (q and self.gh) or "g" in layout.off
        self.rot = rot_pairs(kind)
        self.T, self.cfg, self.layout = T, cfg, layout
        self.nph, self.per = COLS // self.kvh, self.kvh * HD // COLS  # (a KV head's columns, its dims in one)
        self.qc = cfg.num_attention_heads // COLS
        assert 1 <= self.qc <= 3, "a core per q head and the KV core in a column"
        self.head_bytes, self.cs_positions, self.kv_pad = head_bytes, cs_positions, kv_pad
        self.qg = qg or pass_groups(cfg, T)  # (QS's passes: ``qg`` the attention's, e.g. ``attn256_split.QG``)
        assert T % (32 * self.qg) == 0
        self.t_param = t_param
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    def workspace(self) -> dict[str, int]:
        return {"nrm": 0, "row": 8 * HD, "stage": 12 * HD, "kf": 44 * HD, "size": 44 * HD + AT.REC_K}

    def get_kernel_src(self) -> str:
        p = self.pfx
        qs = bf16_hilo(math.log2(math.e) / 16)
        return _PREP.render(p=p, HD=HD, ND=ND, w=Attr(self.workspace()), eps=repr(self.cfg.rms_norm_eps), qs=qs,
                            tmax=repr(kmath.SIGMOID.t_max), NORMS=self.norms, GH=self.gh, ROT=self.rot, GW=self.GW,
                            GATE_AT=GATE_AT)

    def kv_job(self, c: int) -> tuple[str, int] | None:
        """Column c's KV core's job: ("k" or "v", the KV head), or None (one every COLS / (2 KV heads) columns)."""
        step = COLS // (2 * self.kvh)
        if c % step:
            return None
        j = c // step
        return ("k" if j < self.kvh else "v"), j % self.kvh

    @property
    def cs_row(self) -> int:
        """bf16 of a position's cos / sin row ([cos rot | sin rot]: fp32, a sliding-window layer's bf16, ``cs_table``)."""
        return 4 * self.rot if self.kind == "full" else 2 * self.rot

    def get_arg_spec(self) -> list[ArgSpec]:
        T = self.T
        return [ArgSpec("in", (T * self.layout.N,), bfloat16),
                ArgSpec("in", (self.cs_positions * self.cs_row,), bfloat16, bound=True),
                *([ArgSpec("in", (2 * HD * 2,), bfloat16)] if self.norms else []),
                *([ArgSpec("out", (self.n_qs,), bfloat16)] if self.q else []),
                ArgSpec("out", ((self.kvh * self.head_bytes + self.kv_pad) // 2,), bfloat16, heads=self.kvh,
                        pitch=self.head_bytes, bound=True)]

    @property
    def n_qs(self) -> int:
        """bf16 of the QS argument."""
        return COLS * self.T // 8 * self.qc * SLOT // 2 * self.tg_slots

    def params(self, p0: int, cs_row: int | None = None) -> dict[str, int]:
        """The scratchpad parameters of a chunk at position p0 whose tokens' cos / sin start at table row ``cs_row``
        (default p0)."""
        r = p0 if cs_row is None else cs_row
        assert p0 % 32 == 0 and 0 <= r and r + self.T <= self.cs_positions
        if self.staged:  # (the staging's static offsets; the kind's own CS parameter)
            return {QA_CS_SWA: self.cs_row * r}
        return {QA_CS: 128 * r, QA_KV: GROUP // 2 * (p0 // 32)}

    def get_design(self) -> Module:
        p, T, qc, lay, gh, norms, GW = self.pfx, self.T, self.qc, self.layout, self.gh, self.norms, self.GW
        N, pitch = lay.N, lay.pitch
        bf = bfloat16
        rq = 8 * (HD + GW) if gh else 8 * 2 * HD  # (a Q core's object: 8 rows of [q | gate], or [q] then the gates)
        row_ty = array((rq,), bf)
        kv_ty = array((8 * HD,), bf)  # 8 rows of a KV head
        in_ty = array((qc * rq + 8 * HD,), bf)
        inq_ty = array((qc * rq,), bf)  # (a column without a KV job)
        jobs: dict[int, tuple[str, int]] = {  # ty: ignore[invalid-assignment]  # (the Nones are filtered out)
            c: self.kv_job(c) for c in range(COLS) if self.kv_job(c) is not None}
        cs_ty = array((8 * self.cs_row,), bf)  # 8 positions x 2 rot fp32 (the norms: 512 fp32)
        slot_ty = array((SLOT // 2,), bf)
        qs_ty = array((qc * SLOT // 2,), bf)
        vr_ty = array((AT.REC_V,), bf)  # (a pair of K or V records)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        nrm_ty = array((2 * HD * 2,), bf)
        k_prm = Kernel(f"{p}_prm", [nrm_ty, ws_ty]) if norms else None
        k_q = Kernel(f"{p}_q", [row_ty, cs_ty, ws_ty, slot_ty, *([np.int32] if gh else [])])
        k_sg = None if gh else Kernel(f"{p}_sg", [row_ty, ws_ty, slot_ty])
        k_k = Kernel(f"{p}_k", [kv_ty, cs_ty, ws_ty, vr_ty, np.int32])
        k_v = Kernel(f"{p}_v", [kv_ty, cs_ty, ws_ty, vr_ty, np.int32])
        p_cs = ScratchpadParameter(QA_CS_SWA if self.kind == "swa" else QA_CS, np.int32)
        p_kv = None if self.staged else ScratchpadParameter(QA_KV, np.int32)
        n_tg = T // 8
        q, cols = self.q, list(range(COLS)) if self.q else sorted(jobs)  # (K and V alone: the KV jobs' columns)
        nq = qc if q else 0  # (Q cores of a column)

        a3 = {c: ObjectFifo((in_ty if c in jobs else inq_ty) if q else kv_ty, name=f"qp_a{c}", depth=2) for c in cols}
        a1 = {c: a3[c].cons().split([rq * h for h in range(qc + (c in jobs))], tile=Tile(c, 1),
                                    depths=[2] * (qc + (c in jobs)), obj_types=[row_ty] * qc + [kv_ty] * (c in jobs),
                                    names=[f"qp_ah{c}_{h}" for h in range(qc + (c in jobs))]) if q else [a3[c]]
              for c in cols}
        b = {c: ObjectFifo(cs_ty, name=f"qp_b{c}", depth=2) for c in cols}
        o3 = {c: ObjectFifo(qs_ty, name=f"qp_o{c}", depth=2) for c in cols} if q else {}
        o1 = {c: o3[c].prod().join([SLOT // 2 * h for h in range(qc)], tile=Tile(c, 1), depths=[2] * qc,
                                   obj_types=[slot_ty] * qc, names=[f"qp_oh{c}_{h}" for h in range(qc)])
              for c in o3}
        k = {c: ObjectFifo(vr_ty, name=f"qp_k{c}", depth=2) for c in jobs}

        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None

        def core(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, prm: Kernel | None, fn: Kernel,
                 ws: Buffer, t_p: ScratchpadParameter | None, sg: Kernel | None = None,
                 head: int | None = None) -> None:
            for _ in forever_():
                if prm is not None:  # (the norms: the first object)
                    n = b_h.acquire(1)
                    prm(n, ws)
                    b_h.release(1)
                for _ in steps(n_tg, t_p, 8):
                    x = a_h.acquire(1)
                    cs = b_h.acquire(1)
                    o = o_h.acquire(1)
                    fn(x, cs, ws, o, *([head] if gh and head is not None else []))
                    o_h.release(1)
                    if sg is not None:  # (a Q core: then the token group's sigmoid(gate))
                        o = o_h.acquire(1)
                        sg(x, ws, o)
                        o_h.release(1)
                    b_h.release(1)
                    a_h.release(1)

        def core_q(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, prm: Kernel | None, fn: Kernel,
                   sg: Kernel | None, ws: Buffer, head: int, t_p: ScratchpadParameter | None) -> None:
            core(a_h, b_h, o_h, prm, fn, ws, t_p, sg, head)

        def core_v(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, prm: Kernel | None, fn: Kernel,
                   ws: Buffer, t_p: ScratchpadParameter | None) -> None:
            # (a KV job: two token groups' records per object)
            for _ in forever_():
                if prm is not None:
                    n = b_h.acquire(1)
                    prm(n, ws)
                    b_h.release(1)
                for _ in steps(n_tg // 2, t_p, 16):
                    o = o_h.acquire(1)
                    for half in range(2):
                        x = a_h.acquire(1)
                        cs = b_h.acquire(1)
                        fn(x, cs, ws, o, half)
                        b_h.release(1)
                        a_h.release(1)
                    o_h.release(1)

        workers = []
        for c in cols:
            for h in range(nq + (c in jobs)):
                ws = Buffer(ws_ty, name=f"qp_ws{c}_{h}")
                if h < nq:
                    fn, args = core_q, [a1[c][h].cons(), b[c].cons(), o1[c][h].prod(), k_prm, k_q, k_sg, ws, h, p_t]
                else:
                    args = [a1[c][h].cons(), b[c].cons(), k[c].prod(), k_prm, k_k if jobs[c][0] == "k" else k_v, ws,
                            p_t]
                    fn = core_v
                workers.append(Worker(fn, args, tile=Tile(c, 2 + h), stack_size=self.STACK, while_true=False))
        n_cs = arg_elems(self, 1)
        n_qs = arg_elems(self, 3 if norms else 2) if q else 0
        n_kv = arg_elems(self, len(self.get_arg_spec()) - 1)
        nph, per = self.nph, self.per
        blk = 4 * self.qg * qc * SLOT // 2 * self.tg_slots  # (bf16 of a column's slots in a pass)
        hb, g2, o2 = self.head_bytes // 2, GROUP // 2, AT.OBJ_BYTES // 2

        def seq(G: RuntimeData, CS: RuntimeData, *rest: RuntimeData | list[ObjectFifoHandle]) -> None:
            left = list(rest)
            NRM = left.pop(0) if norms else None
            QS = left.pop(0) if q else None
            KV, ahs, bhs, *more = left
            ohs, khs = more if q else ([], more[0])
            ah, bh, oh, kh = dict(zip(cols, ahs)), dict(zip(cols, bhs)), dict(zip(o3, ohs)), dict(zip(k, khs))
            sync_parameters()
            tg = TaskGroup()
            for c in cols:
                if not q:
                    taps = []
                elif gh:  # (per head its q rows, then GW values of the gate block per row: the column's gates first)
                    taps = [TensorAccessPattern((T * N,), c * pitch + lay.off[part] + (HD * h if part == "q" else 0),
                                                [n_tg, 1, 8, HD if part == "q" else GW], [8 * N, 0, N, 1])
                            for h in range(qc) for part in ("q", "g")]
                else:
                    taps = [TensorAccessPattern((T * N,), c * pitch + lay.off["q"], [n_tg, qc, 8, 2 * HD],
                                                [8 * N, 2 * HD, N, 1])]
                if c in jobs:  # (the KV head's rows: its dims in its NPH columns)
                    kind, h = jobs[c]
                    taps.append(TensorAccessPattern((T * N,), nph * h * pitch + lay.off[kind], [n_tg, 8, nph, per],
                                                    [8 * N, N, pitch, 1]))
                chained_fill(ah[c], G, taps, tg)
                if norms:
                    bh[c].fill(NRM, TensorAccessPattern((2 * HD * 2,), 0, [1, 1, 1, 2 * HD * 2], [0, 0, 0, 1]),
                               group=tg)
                bh[c].fill(CS, TensorAccessPattern((n_cs,), 0, [1, 1, 1, T * self.cs_row], [0, 0, 0, 1]),
                           offset_parameter=p_cs, group=tg)
                if q:
                    oh[c].drain(QS, TensorAccessPattern((n_qs,), c * blk,
                                                        [1, n_tg // (4 * self.qg), blk // PREP_ROW, PREP_ROW],
                                                        [0, COLS * blk, PREP_ROW, 1]), group=tg, wait=True)
                if c not in jobs:
                    continue
                kind, h = jobs[c]
                # (the K or V object of group g + i: its 4 records)
                tap = TensorAccessPattern((n_kv,), h * hb + (kind == "v") * o2, [1, T // 32, 8, PREP_ROW],
                                          [0, g2, PREP_ROW, 1])
                if self.staged:  # (the staging: after the window's history, static)
                    tap = TensorAccessPattern((n_kv,), h * hb + (kind == "v") * o2 + self.hist * g2,
                                              [1, T // 32, 8, PREP_ROW], [0, g2, PREP_ROW, 1])
                    kh[c].drain(KV, tap, group=tg, wait=True)
                    continue
                kh[c].drain(KV, tap, offset_parameter=p_kv, group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((T * N,), bf), array((n_cs,), bf),
                           *([array((2 * HD * 2,), bf)] if norms else []),
                           *([array((n_qs,), bf)] if q else []), array((n_kv,), bf),
                           [a3[c].prod(tile=Tile(c, 0)) for c in cols],
                           [b[c].prod(tile=Tile(c, 0)) for c in cols],
                           *([[o3[c].cons(tile=Tile(c, 0)) for c in cols]] if q else []),
                           [f.cons(tile=Tile(c, 0)) for c, f in k.items()]])
        return Program(rt, workers=workers).resolve_program()


_ATTN = templating.load("artlite/prefill/attn256.cc.jinja")


def qsa_kind(kw: int) -> int:
    """(QSA) ``PrefillAttnOperator``'s ``qsa`` of a chunk in window kw: 1 in window 0, else 2."""
    return 2 if kw else 1


def qsa_mask_bytes(windows: int) -> int:
    """(QSA) Bytes of the masks (BM) of ``windows`` windows: [window][token ``QSA_PITCH``][``QSA_WINDOW`` bytes], a
    window's first T tokens a chunk's (``prefill.qsa.QsaSelectOperator``'s), then the bytes past the last token
    group's that a part's transfer of them reads (a part: SLOT / 2 bytes)."""
    return windows * QSA_PITCH * QSA_WINDOW + SLOT // 2


def _pass_bounds(n_p: ScratchpadParameter, b: Val | int, qg: int, *, causal: bool, window: int, nw: int,
                 parameterized: bool) -> tuple[Val | int, tuple[Val | int, ...]]:
    """Pass b's cache groups and, in a sliding-window layer, its last one (``ghi``), from ``n_p``: the groups before
    the chunk (non-causal: the prompt's). ``parameterized``: b is ``steps``' i32 loop value."""
    if parameterized:
        bg = b * qg if qg > 1 else b
        if not causal:
            return n_p.read(), ()
        n = nw if window else (n_p.read() + bg + (qg - 1) if qg > 1 else n_p.read() + bg)
        ghi = (n_p.read() + bg + (qg - 2),) if window else ()
        return n, ghi
    n = (nw if window else n_p.read() + b * qg + (qg - 1)) if causal else n_p.read()
    ghi = (n_p.read() + b * qg + (qg - 2),) if window else ()
    return n, ghi


class PrefillAttnOperator(ArtcOperator):
    """Causal attention of a T-token chunk at p0 (module docstring) on the cache that already holds the chunk's K and V
    (``AttnPrepOperator``). Column c (q heads QC c .., KV head c // NPH), core row r; passes of 32 QG queries (``qg``):
    in pass b the core takes the QG token groups 4 QG b + QG r .. of each of the column's heads (QC QG row panels),
    streams the cache groups 0 .. p0 / 32 + QG (b + 1) - 1 (the KV head's stream broadcast to the 4 NPH cores of its
    columns) and writes their outputs as the attn_out GEMM's A panels. Runtime sequence: QS (the prep's), KV (one layer's
    cache, ``kv_pad`` bytes past it), A (T x heads x 256 as bfp16 panels [T / 8][heads x 32]). Parameters ``QA_N`` =
    p0 / 32 + 1 (the history groups every pass streams first, and the cores' trip count), ``QA_OFF``: the bf16 offset of
    the chunk's second group (``params``).

    Non-causal (``causal`` False: a non-causal model's, vllm-d3's decision models): a prompt of n tokens in one chunk
    at position 0, every pass streams the prompt's groups (``QA_N`` of them) and each query sees all of its keys, those
    after the prompt's in its last group masked (``QA_NK``: the prompt's keys there).

    Sliding-window (``window``: Spark-X's; its caches a ring of ``ring`` groups, group g at slot g % ring): the passes
    read a linear staging S (per KV head WG = window / 32 groups of the window's history, then the chunk's, which the
    prep writes there: ``AttnPrepOperator(hist=)``); first the history's groups are copied from the ring into S's head
    (each KV head's column: shim -> memtile -> shim, its free channels; the ring's two pieces ``QA_HA`` ..), last the
    chunk's groups from S into the ring (``QA_CA`` ..): a runtime sequence reads at most 32 parameters, so the
    passes' windows (a ring's pieces per pass) read S at static offsets. Every pass streams NW = WG + QG groups ending at
    its last (its first query's window plus its own groups); the keys before each row's window masked (in the group WG
    before its diagonal one the complement of the causal triangle, before it whole) and the groups before position 0
    (junk from the ring's end) whole.

    Packed (``pack``: several inputs, segments, in a chunk): each row sees the history (the positions before p0: a
    prefix every segment continues; causal only) and its segment's keys from its first up to itself (causal) or to its
    last (non-causal, at position 0), the others masked (-16384 gives P 0 vs. any of the row's own scores; a row's groups before
    its segment are fully masked and rescaled to 0 by the segment's first group); the SEG argument (``seg``) per pass, an object after the Q
    slots (two streams: a pair), holds the rows' first and last keys and the history's groups.

    QSA (``qsa``, Qwen4: two streams, one token group per core): each query attends the keys of its selected blocks (BM,
    ``prefill.qsa.QsaSelectOperator``'s: a byte per query and cache group, bit 2 k + h for keys 4 h .. 4 h + 3 of
    record k). Per pass the streams carry windows of ``QSA_WINDOW`` groups, each after an object pair of its masks (the
    core's token group's 8 queries' bytes, [group][query] in L1, ``mcopy``); a chunk's valid tokens lie in one window
    (its padding's groups past it: all keys attended). In a group
    the core's queries do not attend the core skips its K and V objects; where some keys are attended, the others' scores
    are -16384 (as the causal mask's). ``qsa`` 1: a chunk in window 0; 2: in a later one, the full windows before it in
    bands of ``band`` (a task each: its BDs' iteration counts the windows), the last one's repeats a parameter
    (``QA_KW``), the bands before it a repeat region (``fused.repeat``: ``copies`` of it per chunk), and the rest as the
    window-0 design's (``_qsa_pass``)."""

    STACK = 3072
    pfx = kernel_prefix("qaa")

    def __init__(self, *, T: int, cfg: AttnConfig, head_bytes: int, ablate: tuple[str, ...] = (), causal: bool = True,
                 pp: int = 1, pack: bool = False, window: int = 0, ring: int = 0, spec: AT.AttnSpec = AT.QWEN,
                 stage: int = 0, qsa: int = 0, windows: int = 0, band: int = QSA_BAND, kv_pad: int = 0,
                 t_param: str = "", periodic: bool = False):
        """``ablate`` (timing experiments): kernel bodies compiled out ("qk", "soft", "pv", packed: "mask": wrong
        results); "ev_qk", "ev_soft", "ev_pv": an event window around each call of the kernel, the cores' counters
        programmed (``npu_regs.window_counter_writes``; two streams only). ``pp``: P as single bfp16 panels (1) or
        hi + lo (2: P V's error gone; one stream: the lo pair in the same loop, two streams: P V once per part); a
        non-causal prompt's (a readout model's, ``QwenPrefill``'s precise one) 2. ``qsa`` (QSA's selection, two streams):
        1 a chunk in window 0, 2 one in a later window (``qsa_kind``), its full windows in bands of ``band`` (at most
        ``QSA_BAND``); ``windows``: BM's (bound: the most a library's chunks reach). ``t_param``: the scratchpad
        parameter of the chunk's T (``prefill.chunks.CHUNK_T``), which the cores' pass loop reads: one device for every
        T (``item_params``). ``periodic`` (a library's attention): the pass loop's middle as a periodic region of the
        runtime sequence (``_passes``)."""
        self.kvh = cfg.num_key_value_heads
        assert cfg.head_dim == HD and COLS % self.kvh == 0
        assert T % 32 == 0
        self.T, self.cfg, self.head_bytes, self.causal, self.pp, self.pack = T, cfg, head_bytes, causal, pp, pack
        self.kv_pad = kv_pad
        assert (window == 0) == (ring == 0) and window % 32 == 0 and (not window or (causal and not pack)), (window, ring)
        assert causal or pp == 2, "a non-causal prompt's P is hi + lo"
        self.window, self.ring = window, ring
        self._stage = stage  # (a sliding-window layer: the staging's groups per KV head, at least the history's and T's)
        assert not stage or stage >= window // 32 + T // 32
        # (a gate per head, Spark-X's: QS holds the Q slots alone, single Q panels, the gates in d-block 0's lo panel:
        # ``AttnPrepOperator.tg_slots``)
        self.gh = spec.gate == "head"
        assert not self.gh or (not spec.norms and not pack), spec
        self.nph = COLS // self.kvh
        self.ablate = tuple(ablate)
        self.qc = cfg.num_attention_heads // COLS
        self.qg = pass_groups(cfg, T)  # (query groups per core and head)
        self.R = self.qc * self.qg  # (row panels)
        self.H = cfg.num_attention_heads
        # (two row panels per core, a KV head's 4 columns: each KV head's cache on two streams, half of every object
        # each, so a core takes it on both input channels; its Q and gates ride ahead and behind on them; else one
        # stream, Q apart)
        self.two = two_streams(cfg, T)
        self.ob = self.R <= 2 and not self.two  # (o's second copy fits: regions 2 and 3)
        self.nw = window // 32 + self.qg  # (a sliding-window layer: groups every pass streams)
        assert not ring or self.nw <= ring
        self.qsa, self.windows, self.band, self.t_param = qsa, windows, band, t_param
        self.periodic = periodic
        assert not qsa or (self.two and self.qg == 1 and causal and not pack and not window and pp == 1
                           and 1 <= qsa <= qsa_kind(windows - 1) and 1 <= band <= QSA_BAND), (qsa, windows, T)
        super().__init__()

    def _passes(self, n: int) -> Iterable[int]:
        """The passes of the runtime sequence's pass loop; with ``periodic``, their middle a periodic region
        (``fused.repeat.periodic``) after the ``PASSES_IN_FLIGHT`` passes in which the builder's queue model of the
        RunOp is not yet steady, and before QSA's last 2 passes in a later window (the last has no next pass's Q
        slots)."""
        if not self.periodic:
            return range(n)
        return repeat.periodic(n, head=PASSES_IN_FLIGHT, tail=2 if self.qsa == 2 else 0)

    def workspace(self) -> dict[str, int]:
        R = self.R
        pk = [("lh", 96 * self.qg), ("lv", 256 * self.qg), ("jl", 128)] if self.pack else []
        if self.two:  # (regions 2 and 3, ``l1_layout``: o of row panel 0, the Q slots, the scores ..., o of row panel 1
            # in the last 8 KB: PV loads and stores each panel's o in a separate region)
            qs = [("bm", 16 * QSA_WINDOW), ("st", 64), ("mc", 128), ("mk", 32)] if self.qsa else []
            w = regions([("o", 8192), ("q", R * SLOT), ("sc", R * 1024), ("m", R * 256), ("b", R * 256),
                         ("l", R * 256), *pk, *qs])
            assert R == 2 and w["size"] <= 3 * REGION // 2, w
            return {**w, "o1": 3 * REGION // 2, "size": 2 * REGION}
        sizes = [("sc", R * 1024), ("m", R * 256), ("b", R * 256), ("l", R * 256)] + pk + [("o", R * 8192)]
        return regions(sizes + [("ob", R * 8192)] if self.ob else sizes)

    @property
    def o_stride(self) -> int:
        """fp32 from one row panel's o to the next's in the workspace."""
        w = self.workspace()
        return (w["o1"] - w["o"]) // 4 if self.two else 2048

    def get_kernel_src(self) -> str:
        p = self.pfx
        tri = mask64(lambda q, k: k > q)
        keys = [f"{mask64(lambda q, k, v=v: k >= v):016X}" for v in range(8)]
        return _ATTN.render(p=p, w=Attr(self.workspace()), R=self.R, QG=self.qg, HD=HD, ND=ND, SLOT=SLOT, OPS=self.o_stride,
                            tri=f"{tri:016X}", keys=keys, ablate=self.ablate, TWO=self.two, OB=self.ob,
                            CAUSAL=self.causal, PP=self.pp, PACK=self.pack, WG=self.window // 32, GH=self.gh,
                            GATE_AT=GATE_AT, QSA=self.qsa, QW=QSA_WINDOW)

    @property
    def n_seg(self) -> int:
        """bf16 of the SEG argument (packed): per pass two slots (an object per stream)."""
        return self.T // (32 * self.qg) * SLOT

    @property
    def stage_groups(self) -> int:
        """(a sliding-window layer) groups of a KV head's staging: the window's history, then the chunk's (``stage``: a
        prefill's chunk sizes share one staging layout, its preps' per sub-chunk)."""
        return self._stage or self.window // 32 + self.T // 32

    def get_arg_spec(self) -> list[ArgSpec]:
        T = self.T
        seg = [ArgSpec("in", (self.n_seg,), bfloat16)] if self.pack else []
        stage = [ArgSpec("in", (self.kvh * self.stage_groups * GROUP // 2,), bfloat16)] if self.window else []
        bm = [ArgSpec("in", (self.bm_elems,), bfloat16, bound=True)] if self.qsa else []
        return [ArgSpec("in", (COLS * T // 8 * (1 if self.gh else 2) * self.qc * SLOT // 2,), bfloat16),
                ArgSpec("in", ((self.kvh * self.head_bytes + self.kv_pad) // 2,), bfloat16, heads=self.kvh,
                        pitch=self.head_bytes, bound=True),
                ArgSpec("out", (panel_elems(T * self.H * HD),), bfloat16), *seg, *stage, *bm]

    @property
    def bm_elems(self) -> int:
        """(QSA) bf16 of the BM argument (``qsa_mask_bytes``)."""
        return qsa_mask_bytes(self.windows) // 2

    def seg(self, lo: np.ndarray, hi: np.ndarray, p0: int = 0) -> np.ndarray:
        """The SEG argument's bytes (uint8) of a packed chunk at p0: per token (T,) its segment's first and last key
        (chunk positions; a padding token's: itself) -> per pass [its rows' lo | their hi] int16 in the first stream's
        object (two streams: lo in the first's, hi in the second's), at the start of the part its first shim fills; the
        first's value 64 the history's groups (p0 / 32)."""
        assert self.pack and lo.shape == hi.shape == (self.T,) and (lo <= np.arange(self.T)).all()
        assert p0 % 32 == 0 and p0 // 32 < 1 << 15 and (self.causal or not p0)
        pq = 32 * self.qg
        assert 2 * pq <= 64 or (self.two and pq <= 64), "value 64 free"
        out = np.zeros((self.T // pq, 2, SLOT // 2), np.int16)
        out[:, 0, :pq] = lo.reshape(-1, pq)
        if self.two:
            out[:, 1, :pq] = hi.reshape(-1, pq)
        else:
            out[:, 0, pq:2 * pq] = hi.reshape(-1, pq)
        out[:, 0, 64] = p0 // 32
        return out.view(np.uint8).reshape(-1)

    def params(self, p0: int, n: int = 0) -> dict[str, int]:
        """(n: the valid tokens of a non-causal chunk, the prompt's)"""
        assert p0 % 32 == 0 and not (self.pack and p0 and not self.causal), "a non-causal packed chunk at position 0"
        if not self.causal:
            assert p0 == 0 and 0 < n <= self.T, (p0, n)
            return {QA_N: -(-n // 32)} | ({} if self.pack else {QA_NK: n - 32 * (-(-n // 32) - 1)})
        if self.window:  # (the ring's pieces of the window's history and of the chunk's groups)
            wg = self.window // 32
            h, c = ring_pieces(p0 // 32 - wg, wg, self.ring), ring_pieces(p0 // 32, self.T // 32, self.ring)
            return {QA_N: p0 // 32 + 1, QA_HA: GROUP // 2 * h[0], QA_HAN: h[1], QA_HB: GROUP // 2 * h[2], QA_HBN: h[3],
                    QA_CA: GROUP // 2 * c[0], QA_CAN: c[1], QA_CB: GROUP // 2 * c[2], QA_CBN: c[3]}
        out = {QA_OFF: GROUP // 2 * (p0 // 32 + 1)}
        if self.qsa:  # (the chunk's window: its full windows before it, its groups before the chunk's second; its
            # valid tokens in it, the padding's past it attend all of their groups past it)
            W, h = QSA_WINDOW, p0 // 32 + 1
            kw = p0 // (32 * W)
            assert (p0 + max(n, 1) - 1) // (32 * W) == kw and kw < self.windows, "a QSA chunk's tokens in one window"
            assert self.qsa == qsa_kind(kw), (p0, self.qsa)
            if kw:
                w0 = self.band * self.copies(p0)  # (the last band's first window)
                return out | {QA_KN: kw, QA_KW: kw - 1 - w0, QA_MW: kw * QSA_PITCH * W // 2, QA_KO: kw * W * GROUP // 2,
                              QA_NL: h - kw * W, QA_BM: w0 * QSA_PITCH * W // 2, QA_BK: w0 * W * GROUP // 2}
        return out | {QA_N: p0 // 32 + 1}

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    def copies(self, p0: int) -> int:
        """(QSA) The copies of the bands' repeat region in a chunk at p0 (``Library.items(repeats=)``): its full windows'
        bands before the last."""
        return max(0, p0 // QSA_POS - 1) // self.band

    def repeat_strides(self) -> dict[int, int]:
        """(QSA, a later window's) a band's windows in BM and in the cache (``copies``)."""
        return {3: self.band * QSA_PITCH * QSA_WINDOW, 1: self.band * QSA_WINDOW * GROUP} if self.qsa == 2 else {}

    def _copy_fifos(self) -> tuple[list[ObjectFifo], list[ObjectFifo]]:
        """(a sliding-window layer) Per KV head the copy path between the ring and the staging at column NPH h + 1 (its
        memtile's free input channels: the KV head's join is at NPH h; ``copy_column``): a cache object at a time, shim
        -> memtile -> shim (the fifos the sequence fills, and their forwards it drains)."""
        obj = array((OBJ_ELEMS,), bfloat16)
        cp = [ObjectFifo(obj, name=f"pa_cp{h}", depth=2) for h in range(self.kvh)]
        co = [cp[h].cons().forward(obj_type=obj, name=f"pa_co{h}", depth=2, tile=Tile(self.copy_column(h), 1))
              for h in range(self.kvh)]
        return cp, co

    def copy_column(self, h: int) -> int:
        """(a sliding-window layer) The column of KV head h's copy path."""
        return self.nph * h + 1

    def _copy(self, KV: RuntimeData, S: RuntimeData, cph: list[ObjectFifoHandle], coh: list[ObjectFifoHandle], *,
              into_stage: bool) -> None:
        """(a sliding-window layer, in the runtime sequence) The window's history from the ring into the staging's head
        (``into_stage``), or the chunk's groups from the staging into the ring; awaited."""
        T, wg, kvh = self.T, self.window // 32, self.kvh
        n_kv, n_s = arg_elems(self, 1), arg_elems(self, 3)
        hb, hs, row = self.head_bytes // 2, self.stage_groups * GROUP // 2, OBJ_ELEMS // 8
        names = (QA_HA, QA_HAN, QA_HB, QA_HBN) if into_stage else (QA_CA, QA_CAN, QA_CB, QA_CBN)
        prm = [ScratchpadParameter(n, np.int32) for n in names]
        tg = TaskGroup()
        for h in range(kvh):
            ring = TensorAccessPattern((n_kv,), h * hb, [1, AT.OBJS, 8, row], [0, OBJ_ELEMS, row, 1])  # (a group)
            parts = [ChainPart(KV, ring, offset_parameter=prm[0], length_parameter=prm[1]),
                     ChainPart(KV, ring, offset_parameter=prm[2], length_parameter=prm[3])]
            n_g, g0 = (wg, 0) if into_stage else (T // 32, wg)
            stage = TensorAccessPattern((n_s,), h * hs + g0 * GROUP // 2, [1, n_g, AT.OBJS * 8, row],
                                        [0, GROUP // 2, row, 1])
            if into_stage:
                chained_fill(cph[h], KV, parts, tg)
                coh[h].drain(S, stage, group=tg, wait=True)
            else:
                cph[h].fill(S, stage, group=tg)
                chained_fill(coh[h], KV, parts, tg, wait=True)
        tg.finish()

    def get_design(self) -> Module:
        if self.two:
            return self._two_artifact()
        p, T, qc, H, qg, R = self.pfx, self.T, self.qc, self.H, self.qg, self.R
        bf = bfloat16
        q_ty = array((R * SLOT // 2,), bf)
        kv_ty = array((SLOT // 2,), bf)  # a pair of K or V records, or a slot
        o_ty = array((A_SET,), bf)  # 32 A panels
        om_ty = array((4 * A_SET,), bf)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        pw_ty = array((PW // 4,), np.float32)
        k_init = Kernel(f"{p}_init", [ws_ty])
        k_qsel = Kernel(f"{p}_qsel", [kv_ty, q_ty, np.int32, np.int32])
        k_qk = Kernel(f"{p}_qk", [q_ty, kv_ty, ws_ty, np.int32])
        k_soft = Kernel(f"{p}_soft", [ws_ty, pw_ty, np.int32, np.int32, np.int32,
                                                   *([np.int32] if self.window else [])])
        k_pv = Kernel(f"{p}_pv", [kv_ty, ws_ty, np.int32])
        k_fin = Kernel(f"{p}_fin", [ws_ty, q_ty, np.int32, o_ty])
        k_seg = Kernel(f"{p}_seg", [kv_ty, ws_ty, np.int32]) if self.pack else None
        p_n, p_off = ScratchpadParameter(QA_N, np.int32), ScratchpadParameter(QA_OFF, np.int32)
        causal, pack = self.causal, self.pack
        p_nk = None if causal or pack else ScratchpadParameter(QA_NK, np.int32)
        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None
        n_pass, nph, n_kvh = T // (32 * qg), self.nph, self.kvh
        assert nph >= 2, "a KV head's stream from two shims of its columns"
        n_q = nph * 4 * qg * qc  # (a pass's slots of a KV head's cores, one object each)

        # the KV head's stream from the shims of columns NPH h and NPH h + 1 (d-blocks 16 i .. of every piece from part
        # i: a K record, a V pair, a slot), joined by its memtile: one panel stream in the kernels' loops
        kv = [ObjectFifo(kv_ty, name=f"pa_kv{h}", depth=2) for h in range(n_kvh)]
        kv3 = [kv[h].prod().join([0, SLOT // 4], tile=Tile(nph * h, 1), depths=[2, 2],
                                 obj_types=[array((SLOT // 4,), bf)] * 2, names=[f"pa_ks{h}_{i}" for i in range(2)])
               for h in range(n_kvh)]
        o3 = [ObjectFifo(om_ty, name=f"pa_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([A_SET * r for r in range(4)], tile=Tile(c, 1), depths=[2] * 4,
                                obj_types=[o_ty] * 4, names=[f"pa_or{c}_{r}" for r in range(4)]) for c in range(COLS)]
        cp, co = self._copy_fifos() if self.window else ([], [])

        def core(kv_h: ObjectFifoHandle, o_h: ObjectFifoHandle, init: Kernel, qsel: Kernel, qk: Kernel, soft: Kernel,
                 pv: Kernel, fin: Kernel, ws: Buffer, pw: Buffer, qb: Buffer, n_p: ScratchpadParameter,
                 row: int | ScratchpadParameter | None, me: int, t_p: ScratchpadParameter | None, *seg: Kernel) -> None:
            for _ in forever_():
                for b in steps(n_pass, t_p, 32 * qg):
                    for i in range_(n_q):
                        a = kv_h.acquire(1)
                        qsel(a, qb, i, me)
                        kv_h.release(1)
                    if seg:  # (packed: the pass's SEG object)
                        a = kv_h.acquire(1)
                        seg[0](a, ws, row)
                        kv_h.release(1)
                    init(ws)
                    # read after this dispatch's first object: the host wrote it before the fills (non-causal: the
                    # prompt's groups; row: the prompt's keys in the last; packed: the core's row)
                    n, ghi = _pass_bounds(n_p, b, qg, causal=causal, window=self.window, nw=self.nw,
                                          parameterized=t_p is not None)
                    last = row if causal or seg else row.read()
                    for g in range_(n):
                        for k in range(2):
                            kr = kv_h.acquire(1)
                            qk(qb, kr, ws, k)
                            kv_h.release(1)
                        soft(ws, pw, n - 1 - g, last, g, *ghi)
                        for half in range(2):
                            v = kv_h.acquire(1)
                            pv(v, ws, half)
                            kv_h.release(1)
                    for i in range_(0 if self.gh else n_q):  # (the gates into the Q slots' buffer; GH: in them)
                        a = kv_h.acquire(1)
                        qsel(a, qb, i, me)
                        kv_h.release(1)
                    for h in range(R):
                        o = o_h.acquire(1)
                        fin(ws, qb, h, o)
                        o_h.release(1)

        workers = [Worker(core, [kv[c // nph].cons(), o1[c][r].prod(), k_init, k_qsel, k_qk, k_soft, k_pv, k_fin,
                                 Buffer(ws_ty, name=f"pa_ws{c}_{r}"), Buffer(pw_ty, name=f"pa_pw{c}_{r}"),
                                 Buffer(q_ty, name=f"pa_qb{c}_{r}"), p_n, r if causal or pack else p_nk,
                                 (c % nph * 4 * qg + qg * r) * qc, p_t, *([k_seg] if pack else [])],
                          tile=Tile(c, 2 + r), stack_size=self.STACK, while_true=False)
                   for c in range(COLS) for r in range(4)]
        n_qs, n_kv, n_a = (arg_elems(self, i) for i in range(3))
        ts = 1 if self.gh else 2  # (slots per head and token group: [Q | sigmoid(gate)], or Q alone)
        hb, sl, blk = self.head_bytes // 2, SLOT // 2, 4 * qg * qc * SLOT // 2 * ts  # (blk: a column's slots in a pass)

        n_seg = self.n_seg

        def seq(QS: RuntimeData, KV: RuntimeData, A: RuntimeData, *rest: RuntimeData | list[ObjectFifoHandle]) -> None:
            if self.window:  # (the staging S, the copy paths' handles)
                S, kvh, oh, cph, coh = rest
                seg = []
            else:
                *seg, kvh, oh = rest  # (packed: SEG)
            assert isinstance(kvh, list) and isinstance(oh, list)
            sync_parameters()
            if any(a.startswith("ev_") for a in self.ablate):  # (the cores' counters: window cycles, lock stall)
                for c in range(COLS):
                    for r in range(4):
                        for reg, val in window_counter_writes():
                            npu_write32(reg, val, column=c, row=r + 2)
            tg = TaskGroup()
            for c in range(COLS):
                # (a joined object: the 4 rows' panel i; QG > 1 (one head): token groups i, QG + i, .. of the pass)
                # (passes in runs of at most MAX_BD_ITER: a BD repeats at most that many times)
                g_st = A_SET if qg == 1 else H * A_SET
                for b0 in range(0, n_pass, MAX_BD_ITER):
                    oh[c].drain(A, TensorAccessPattern((n_a,), c * qc * A_SET + b0 * 4 * qg * H * A_SET,
                                                       [min(MAX_BD_ITER, n_pass - b0), R, 4, A_SET],
                                                       [4 * qg * H * A_SET, g_st, qg * H * A_SET, 1]), group=tg,
                                wait=True)
            if self.window:  # (the window's history into the staging's head first)
                self._copy(KV, S, cph, coh, into_stage=True)
            inflight = []  # (a pass: one task of up to four BDs per part, ``PASSES_IN_FLIGHT`` passes in flight)
            for b in self._passes(n_pass):
                tp = TaskGroup()
                more = qg * b + qg - 1 if causal else 0  # (the chunk's groups after its first through the pass's)
                for (h, i), f in zip(((h, i) for h in range(n_kvh) for i in range(2)), kvh, strict=True):
                    # (part i: d-blocks 16 i .. of every piece (a cache object's two pairs of records); the pass's slots of the head's
                    # columns [column NPH][token group 4 QG][head] one after the other in QS, a token group [Q |
                    # sigmoid(gate)][head])
                    q0, k0 = (b * COLS + nph * h) * blk + i * SLOT // 4, h * hb + i * SLOT // 4
                    q_dims, q_str = [1, nph * 4 * qg, qc, SLOT // 4], [0, qc * sl * ts, sl, 1]
                    parts = [ChainPart(QS, TensorAccessPattern((n_qs,), q0, q_dims, q_str))]
                    if seg:  # (its half of the pass's SEG object)
                        parts.append(ChainPart(seg[0], TensorAccessPattern((n_seg,), b * SLOT + i * SLOT // 4,
                                                                           [1, 1, 2, SLOT // 8], [0, 0, SLOT // 8, 1])))
                    if self.window:  # (the pass's NW groups from the staging)
                        s0 = h * self.stage_groups * GROUP // 2 + i * SLOT // 4 + qg * b * GROUP // 2
                        parts.append(ChainPart(S, TensorAccessPattern((arg_elems(self, 3),), s0,
                                                                      [1, AT.OBJS * self.nw, 2, SLOT // 4],
                                                                      [0, OBJ_ELEMS, SLOT // 2, 1])))
                    else:
                        parts += [ChainPart(KV, TensorAccessPattern((n_kv,), k0, [1, AT.OBJS, 2, SLOT // 4],
                                                                    [0, OBJ_ELEMS, SLOT // 2, 1]), length_parameter=p_n)]
                    if more and not self.window:
                        parts.append(ChainPart(KV, TensorAccessPattern((n_kv,), k0, [1, AT.OBJS * more, 2, SLOT // 4],
                                                                       [0, OBJ_ELEMS, SLOT // 2, 1]),
                                               offset_parameter=p_off))
                    if not self.gh:  # (then the gate slots)
                        parts.append(ChainPart(QS, TensorAccessPattern((n_qs,), q0 + qc * sl, q_dims, q_str)))
                    chained_fill(f, QS, parts, tp, wait=True)
                inflight.append(tp)
                if len(inflight) >= PASSES_IN_FLIGHT:
                    inflight.pop(0).finish()
            for tp in inflight:
                tp.finish()
            if self.window:  # (then the chunk's groups into the ring)
                self._copy(KV, S, cph, coh, into_stage=False)
            tg.finish()

        rt = Runtime(seq, [array((n_qs,), bf), array((n_kv,), bf), array((n_a,), bf),
                           *([array((n_seg,), bf)] if pack else []),
                           *([array((arg_elems(self, 3),), bf)] if self.window else []),
                           [kv3[h][i].prod(tile=Tile(nph * h + i, 0)) for h in range(n_kvh) for i in range(2)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)],
                           *([[f.prod(tile=Tile(self.copy_column(h), 0)) for h, f in enumerate(cp)],
                              [f.cons(tile=Tile(self.copy_column(h), 0)) for h, f in enumerate(co)]] if self.window else [])])
        module = Program(rt, workers=workers).resolve_program()
        lay = self.l1_layout()
        pin_l1_buffers(module, fifo=lambda name, depth: next((v for k, v in lay.items() if name.startswith(k)), None),
                       buffer=lambda name: next((v[0] for k, v in lay.items() if name.startswith(k)), None))
        return module

    def _two_artifact(self) -> Module:
        """Two row panels per core (``two_streams``: QG token groups of one q head, or a token group of QC = 2
        heads): stream s of KV head h carries d-blocks 16 s .. 16 s + 15 of every cache object (a K or V object's two
        pairs of records) from two shims (columns NPH h + 2 s and the next:
        d-blocks 8 i .. of each from part i) through its memtile (column NPH h + 2 s: the pieces interleaved per
        d-block, ``part_walk``), broadcast to the head's 4 NPH cores, which take the two on their two input channels:
        with one stream the shim channel and each core's input bound the history's re-streams (the 1B at 16K: 24.5
        GB/s for its 2 KV heads), with one shim channel per stream ~40 GB/s for the 4.
        Per pass each stream carries first the halves of the pass's Q slots of the head's cores ([column NPH][token
        group 4 QG][head QC], from the pass-major QS), two slots an object, then the history and the chunk's groups
        before the pass's, then the halves of their sigmoid(gate) slots: each core copies its own pair (``qsel``)."""
        p, T, H, qc, qg, R = self.pfx, self.T, self.H, self.qc, self.qg, self.R
        bf = bfloat16
        h_ty = array((SLOT // 2,), bf)  # (half a K or V object, the halves of two slots)
        o_ty = array((A_SET,), bf)  # 32 A panels
        om_ty = array((4 * A_SET,), bf)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        pw_ty = array((PW_TWO // 4,), np.float32)
        pf_ty = array((PF_TWO // 2,), bf)
        k_init = Kernel(f"{p}_init", [ws_ty])
        k_qsel = Kernel(f"{p}_qsel", [h_ty, ws_ty, np.int32, np.int32])  # (the Q slots: in the workspace)
        k_qk = Kernel(f"{p}_qk", [h_ty, ws_ty])
        k_soft = Kernel(f"{p}_soft", [ws_ty, pw_ty, pf_ty, np.int32, np.int32, np.int32,
                                                   *([np.int32] if self.window else [])])
        k_pv = Kernel(f"{p}_pv", [h_ty, ws_ty, pw_ty])  # (P: in the softmax's scratch)
        k_fin = Kernel(f"{p}_fin", [ws_ty, np.int32, o_ty])
        k_seg = Kernel(f"{p}_seg", [h_ty, h_ty, ws_ty, np.int32]) if self.pack else None
        k_mcopy = Kernel(f"{p}_mcopy", [h_ty, ws_ty, np.int32]) if self.qsa else None
        p_n, p_off = ScratchpadParameter(QA_N, np.int32), ScratchpadParameter(QA_OFF, np.int32)
        causal, pack, far = self.causal, self.pack, self.qsa >= 2
        p_nk = None if causal or pack else ScratchpadParameter(QA_NK, np.int32)
        if far:  # (QSA, a chunk in window 1 or later: the full windows' count, the chunk's window's masks and groups)
            p_kn, p_kw, p_mw, p_ko, p_nl, p_bm, p_bk = (ScratchpadParameter(n, np.int32)
                                                        for n in (QA_KN, QA_KW, QA_MW, QA_KO, QA_NL, QA_BM, QA_BK))
        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None
        n_pass, nph, n_kvh = T // (32 * qg), self.nph, self.kvh
        n_q = nph * 4 * qg * qc  # (a pass's slots of a KV head's cores)

        streams = {(h, s): nph * h + 2 * s for h in range(n_kvh) for s in range(2)}
        # (each stream from the shims of columns NPH h + 2 s and the next, d-blocks 8 i .. of every piece from part i,
        # joined by its memtile: one shim channel each paced the history's re-streams)
        kv = {hs: ObjectFifo(h_ty, name=f"pa_k{'ab'[hs[1]]}{hs[0]}", depth=2, to_stream=part_walk()) for hs in streams}
        kv3 = {hs: kv[hs].prod().join([0, SLOT // 4], tile=Tile(c, 1), depths=[2, 2],
                                      obj_types=[array((SLOT // 4,), bf)] * 2,
                                      names=[f"pa_ks{hs[0]}_{hs[1]}_{i}" for i in range(2)])
               for hs, c in streams.items()}
        o3 = [ObjectFifo(om_ty, name=f"pa_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([A_SET * r for r in range(4)], tile=Tile(c, 1), depths=[2] * 4,
                                obj_types=[o_ty] * 4, names=[f"pa_or{c}_{r}" for r in range(4)]) for c in range(COLS)]
        cp, co = self._copy_fifos() if self.window else ([], [])

        def group(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, qk: Kernel, soft: Kernel, pv: Kernel, ws: Buffer,
                  pw: Buffer, pf: Buffer, diag: Val | int, last: Val | int, g: Val | int, *ghi: Val | int) -> None:
            """One cache group: its K object's scores, the softmax, its V object's P V."""
            ka = a_h.acquire(1)
            b_h.acquire(1)
            qk(ka, ws)
            a_h.release(1)
            b_h.release(1)
            soft(ws, pw, pf, diag, last, g, *ghi)
            va = a_h.acquire(1)
            b_h.acquire(1)
            pv(va, ws, pw)
            a_h.release(1)
            b_h.release(1)

        def masks(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, mcopy: Kernel, ws: Buffer,
                  row: int | ScratchpadParameter | None) -> None:
            """(QSA) A window's masks: the core's token group's from its object of the pair."""
            a = a_h.acquire(1)
            b_h.acquire(1)
            mcopy(a, ws, row)
            a_h.release(1)
            b_h.release(1)

        def core(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, init: Kernel, qsel: Kernel,
                 qk: Kernel, soft: Kernel, pv: Kernel, fin: Kernel, ws: Buffer, pw: Buffer, pf: Buffer,
                 n_p: ScratchpadParameter, row: int | ScratchpadParameter | None, me: int,
                 t_p: ScratchpadParameter | None, *ext: Kernel | ScratchpadParameter) -> None:
            seg = ext if pack else ()
            for _ in forever_():
                for b in steps(n_pass, t_p, 32 * qg):
                    for i in range_(n_q // 2):
                        a = a_h.acquire(1)
                        b_h.acquire(1)  # (b's object follows a's: l1_layout)
                        qsel(a, ws, i, me)
                        a_h.release(1)
                        b_h.release(1)
                    if seg:  # (packed: the pass's SEG objects)
                        a = a_h.acquire(1)
                        bb = b_h.acquire(1)
                        assert isinstance(seg[0], Kernel)
                        seg[0](a, bb, ws, row)
                        a_h.release(1)
                        b_h.release(1)
                    init(ws)
                    # read after this dispatch's first object: the host wrote it before the fills (non-causal: the
                    # prompt's groups; row: the prompt's keys in the last; packed: the core's row)
                    n, ghi = _pass_bounds(n_p, b, qg, causal=causal, window=self.window, nw=self.nw,
                                          parameterized=t_p is not None)
                    last = row if causal or seg else row.read()
                    if self.qsa:  # (each window: its masks object pair, then its groups; the chunk's window last)
                        if far:  # (the full windows: no diagonal group)
                            for _ in range_(ext[1].read()):
                                masks(a_h, b_h, ext[0], ws, row)
                                for g in range_(QSA_WINDOW, unroll=False):
                                    group(a_h, b_h, qk, soft, pv, ws, pw, pf, 1 << 20, last, g)
                        masks(a_h, b_h, ext[0], ws, row)
                    for g in range_(n):
                        group(a_h, b_h, qk, soft, pv, ws, pw, pf, n - 1 - g, last, g, *ghi)
                    for i in range_(0 if self.gh else n_q // 2):  # (the gates into the Q slots' buffer; GH: in them)
                        a = a_h.acquire(1)
                        b_h.acquire(1)
                        qsel(a, ws, i, me)
                        a_h.release(1)
                        b_h.release(1)
                    for h in range(R):
                        o = o_h.acquire(1)
                        fin(ws, h, o)
                        o_h.release(1)

        workers = []
        for c in range(COLS):
            h = c // nph
            for r in range(4):
                workers.append(Worker(core, [kv[h, 0].cons(), kv[h, 1].cons(), o1[c][r].prod(), k_init, k_qsel, k_qk,
                                             k_soft, k_pv, k_fin, Buffer(ws_ty, name=f"pa_ws{c}_{r}"),
                                             Buffer(pw_ty, name=f"pa_pw{c}_{r}"), Buffer(pf_ty, name=f"pa_pf{c}_{r}"),
                                             p_nl if far else p_n, r if causal or pack else p_nk,
                                             (c % nph) * 4 + r, p_t, *([k_seg] if pack else []),
                                             *([k_mcopy] if self.qsa else []), *([p_kn] if far else [])],
                                      tile=Tile(c, 2 + r), stack_size=self.STACK,
                                      while_true=False))
        n_qs, n_kv, n_a = (arg_elems(self, i) for i in range(3))
        hb, sl = self.head_bytes // 2, SLOT // 2
        ts = 1 if self.gh else 2  # (slots per head and token group: [Q | sigmoid(gate)], or Q alone)
        blk = 4 * qg * qc * SLOT // 2 * ts  # (a column's slots in a pass: per token group [its heads' Q | their sigmoid(gate)])
        n_seg = self.n_seg

        def seq(QS: RuntimeData, KV: RuntimeData, A: RuntimeData, *rest: RuntimeData | list[ObjectFifoHandle]) -> None:
            if self.window:  # (the staging S, the copy paths' handles)
                S, kvh, oh, cph, coh = rest
                seg = []
            elif self.qsa:  # (the selection's masks BM)
                BM, kvh, oh = rest
                seg = []
            else:
                *seg, kvh, oh = rest  # (packed: SEG)
            assert isinstance(kvh, list) and isinstance(oh, list)
            sync_parameters()
            if any(a.startswith("ev_") for a in self.ablate):  # (the cores' counters: window cycles, lock stall)
                for c in range(COLS):
                    for r in range(4):
                        for reg, val in window_counter_writes():
                            npu_write32(reg, val, column=c, row=r + 2)
            tg = TaskGroup()
            for c in range(COLS):
                g_st = A_SET if qg == 1 else H * A_SET  # (the row panels: heads, or token groups)
                for b0 in range(0, n_pass, MAX_BD_ITER):  # (runs of at most MAX_BD_ITER passes)
                    oh[c].drain(A, TensorAccessPattern((n_a,), c * qc * A_SET + b0 * 4 * qg * H * A_SET,
                                                       [min(MAX_BD_ITER, n_pass - b0), R, 4, A_SET],
                                                       [4 * qg * H * A_SET, g_st, qg * H * A_SET, 1]),
                                group=tg, wait=True)
            if self.window:  # (the window's history into the staging's head first)
                self._copy(KV, S, cph, coh, into_stage=True)
            inflight = []  # (a pass: one task of up to four BDs per stream, ``PASSES_IN_FLIGHT`` passes in flight)
            for b in self._passes(n_pass):
                tp = TaskGroup()
                if self.qsa:
                    self._qsa_pass(b, QS, KV, BM, kvh, tp, streams=streams, blk=blk, ts=ts, p_n=p_n, p_off=p_off,
                                   far=(p_kw, p_mw, p_ko, p_nl, p_bm, p_bk) if far else None)
                    inflight.append(tp)
                    if len(inflight) >= PASSES_IN_FLIGHT:
                        inflight.pop(0).finish()
                    continue
                more = qg * b + qg - 1 if causal else 0  # (the chunk's groups after its first through the pass's)
                for ((h, s), i), f in zip(((hs, i) for hs in streams for i in range(2)), kvh, strict=True):
                    # (part i: d-blocks 16 s + 8 i .. of every piece (a cache object's two); QS pass-major: the pass's
                    # slots of the head's columns [column NPH][token group 4 QG] one after the other, a token group's [Q
                    # | sigmoid(gate)] of its QC heads)
                    q0 = (b * COLS + nph * h) * blk + (2 * s + i) * SLOT // 8  # (its quarter of the slots)
                    k0, run = h * hb + s * SLOT // 4 + i * SLOT // 8, SLOT // 8
                    q_dims, q_str = [1, nph * 4 * qg, qc, SLOT // 8], [0, qc * SLOT // 2 * ts, SLOT // 2, 1]
                    parts = [ChainPart(QS, TensorAccessPattern((n_qs,), q0, q_dims, q_str))]
                    if seg:  # (its part of the pass's SEG object of the stream)
                        parts.append(ChainPart(seg[0], TensorAccessPattern((n_seg,), b * SLOT + s * SLOT // 2
                                                                           + i * SLOT // 4, [1, 1, 2, SLOT // 8],
                                                                           [0, 0, SLOT // 8, 1])))
                    if self.window:  # (the pass's NW groups from the staging)
                        s0 = h * self.stage_groups * GROUP // 2 + s * SLOT // 4 + i * SLOT // 8 + qg * b * GROUP // 2
                        parts.append(ChainPart(S, TensorAccessPattern((arg_elems(self, 3),), s0,
                                                                      [1, AT.OBJS * self.nw, 2, run],
                                                                      [0, OBJ_ELEMS, SLOT // 2, 1])))
                    else:
                        parts += [ChainPart(KV, TensorAccessPattern((n_kv,), k0, [1, AT.OBJS, 2, run],
                                                                    [0, OBJ_ELEMS, SLOT // 2, 1]), length_parameter=p_n)]
                    if more and not self.window:
                        parts.append(ChainPart(KV, TensorAccessPattern((n_kv,), k0, [1, AT.OBJS * more, 2, run],
                                                                       [0, OBJ_ELEMS, SLOT // 2, 1]),
                                               offset_parameter=p_off))
                    if not self.gh:  # (then the gate slots)
                        parts.append(ChainPart(QS, TensorAccessPattern((n_qs,), q0 + qc * sl, q_dims, q_str)))
                    chained_fill(f, QS, parts, tp, wait=True)
                inflight.append(tp)
                if len(inflight) >= PASSES_IN_FLIGHT:
                    inflight.pop(0).finish()
            for tp in inflight:
                tp.finish()
            if self.window:  # (then the chunk's groups into the ring)
                self._copy(KV, S, cph, coh, into_stage=False)
            tg.finish()

        rt = Runtime(seq, [array((n_qs,), bf), array((n_kv,), bf), array((n_a,), bf),
                           *([array((n_seg,), bf)] if pack else []),
                           *([array((arg_elems(self, 3),), bf)] if self.window else []),
                           *([array((self.bm_elems,), bf)] if self.qsa else []),
                           [kv3[hs][i].prod(tile=Tile(c + i, 0)) for hs, c in streams.items() for i in range(2)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)],
                           *([[f.prod(tile=Tile(self.copy_column(h), 0)) for h, f in enumerate(cp)],
                              [f.cons(tile=Tile(self.copy_column(h), 0)) for h, f in enumerate(co)]] if self.window else [])])
        module = Program(rt, workers=workers).resolve_program()
        lay = self.l1_layout()
        pin_l1_buffers(module, fifo=lambda name, depth: next((v for k, v in lay.items() if name.startswith(k)), None),
                       buffer=lambda name: next((v[0] for k, v in lay.items() if name.startswith(k)), None))
        return module

    def _qsa_pass(self, b: int, QS: RuntimeData, KV: RuntimeData, BM: RuntimeData, kvh: list[ObjectFifoHandle],
                  tp: TaskGroup, *, streams: dict[tuple[int, int], int], blk: int, ts: int, p_n: ScratchpadParameter,
                  p_off: ScratchpadParameter, far: tuple[ScratchpadParameter, ...] | None) -> None:
        """(QSA, in the two-stream runtime sequence) Pass b's fills of each stream part: its Q slots, per window its
        masks and its groups, the gate slots. A window's masks: an object of each stream, part i of stream s the
        [query 8][``QSA_WINDOW``] bytes of the pass's token group 2 s + i in BM, then junk (the shim reads each part in
        the order that ``part_walk`` undoes: the core sees BM's bytes). In window 0 (``qsa`` 1) one task: [Q | masks,
        the history (QA_N groups), the chunk's groups up to the pass's | gates]. Later (2 + b) two: the full windows'
        [masks, 128 groups] repeated QA_KW + 1 times from QA_BM / QA_BK's window, then the chunk's window's [masks, its
        groups | gates | the next pass's Q]; pass 0's Q slots a task of their own before them (the BDs of two passes in
        flight, 7 a part, and the output's fill the shim tile's 16). Before the last band, its full windows' bands of
        ``band`` windows: a repeat region (``fused.repeat``, copy j from window ``band`` j) of a task per part without a
        token, its channels polled idle (a wait would take the token of a pass in flight: a channel's wait takes its
        next token, whichever task issued it), so the next copy takes the same BDs."""
        qg, qc, nph, W, n_pass = self.qg, self.qc, self.nph, QSA_WINDOW, self.T // (32 * self.qg)
        n_qs, n_kv, n_bm = (arg_elems(self, j) for j in (0, 1, 3))
        hb, sl, run, more = self.head_bytes // 2, SLOT // 2, SLOT // 8, qg * b + qg - 1
        p_kw, p_mw, p_ko, p_nl, p_bm, p_bk = far or (None,) * 6
        pre = TaskGroup() if far and b == 0 else None
        def q_part(h: int, j: int, bb: int, gates: bool) -> ChainPart:
            """Part j = 2 s + i's quarter of pass bb's Q (or gate) slots of KV head h's cores (as ``_two_artifact``)."""
            q0 = (bb * COLS + nph * h) * blk + j * SLOT // 8 + (qc * sl if gates else 0)
            return ChainPart(QS, TensorAccessPattern((n_qs,), q0, [1, nph * 4 * qg, qc, SLOT // 8],
                                                     [0, qc * SLOT // 2 * ts, SLOT // 2, 1]))

        def masks(j: int, reps: int, prm: ScratchpadParameter | None = None) -> ChainPart:
            """Part j's masks: token group j of the pass in window 0 (or ``prm``'s window), then the next windows'."""
            return ChainPart(BM, TensorAccessPattern((n_bm,), (32 * b + 8 * j) * W // 2, [reps, 2, ND // 4, 72],
                                                     [QSA_PITCH * W // 2, 72, 144, 1]), offset_parameter=prm)

        def windows(part: tuple[tuple[tuple[int, int], int], ObjectFifoHandle], tg: TaskGroup, *, reps: int,
                    prm: ScratchpadParameter | None = None,
                    at: tuple[ScratchpadParameter | None, ScratchpadParameter | None] = (None, None)) -> None:
            """A part's (((h, s), i), f) full windows from window 0 (``at``: the parameters of the first's offsets in BM
            and in the cache), ``reps`` of them (``prm``: its repeats less 1)."""
            ((h, s), i), f = part
            k0 = h * hb + s * SLOT // 4 + i * SLOT // 8
            chained_fill(f, BM, [masks(2 * s + i, reps, at[0]),
                                 ChainPart(KV, TensorAccessPattern((n_kv,), k0, [reps, AT.OBJS * W, 2, run],
                                                                   [W * GROUP // 2, OBJ_ELEMS, SLOT // 2, 1]),
                                           offset_parameter=at[1])],
                         tg, repeat_parameter=prm)

        parts = list(zip(((hs, i) for hs in streams for i in range(2)), kvh, strict=True))
        if pre is not None:
            for ((h, s), i), f in parts:
                chained_fill(f, QS, [q_part(h, 2 * s + i, 0, False)], pre, wait=True)
        if far:  # (the bands before the last: a repeat region, ``band`` windows each)
            repeat.begin()
            tb = TaskGroup()
            for part in parts:
                windows(part, tb, reps=self.band)
            repeat.poll_idle(sorted({streams[hs] + i for (hs, i), _ in parts}))
            tb.finish()
            repeat.end()
        for ((h, s), i), f in parts:
            j = 2 * s + i
            k0 = h * hb + s * SLOT // 4 + i * SLOT // 8
            hist = ChainPart(KV, TensorAccessPattern((n_kv,), k0, [1, AT.OBJS, 2, run], [0, OBJ_ELEMS, SLOT // 2, 1]),
                             offset_parameter=p_ko, length_parameter=p_nl if far else p_n)
            chunk = [ChainPart(KV, TensorAccessPattern((n_kv,), k0, [1, AT.OBJS * more, 2, run],
                                                       [0, OBJ_ELEMS, SLOT // 2, 1]), offset_parameter=p_off)] if more else []
            if not far:
                chained_fill(f, QS, [q_part(h, j, b, False), masks(j, 1), hist, *chunk, q_part(h, j, b, True)], tp,
                             wait=True)
                continue
            windows((((h, s), i), f), tp, reps=min(self.band, self.windows - 1), prm=p_kw, at=(p_bm, p_bk))
            nxt = [q_part(h, j, b + 1, False)] if b + 1 < n_pass else []
            chained_fill(f, QS, [masks(j, 1, p_mw), hist, *chunk, q_part(h, j, b, True), *nxt], tp, wait=True)
        if pre is not None:
            pre.finish()

    def l1_layout(self) -> dict[str, list[int]]:
        """Core byte addresses by 16 KB region (``array.alloc`` puts the stack at 0): 0 the K / V records, an output
        buffer and the softmax's scratch, 1 the Q panels held through a pass, the other output buffer (and with o's
        second copy the scores, m, l), 2 and 3 o (its two copies, else the workspace): QK streams Q (1) against K (0),
        PV V (0) from one o copy into the other (two streams: their objects in regions 0 and 1). The 9B: all 64 KB, the
        27B 61. The pinned buffers' bounds and overlaps are checked where they are pinned (``pin_l1_buffers``)."""
        kv, o, q, w = SLOT, ND * PANEL_BYTES, self.R * SLOT, self.workspace()
        pw = self.STACK + 2 * kv + o
        if self.two:  # (the two streams' objects i in region i, b's after a's: the kernels read both from a's pointer, K in
            # region 0 and V in 1; pass 1's output in 1; the workspace in regions 2 and 3: row panel 0's o in 2, 1's in 3)
            return {"pa_ka": [self.STACK, REGION], "pa_kb": [self.STACK + kv, REGION + kv],
                    "pa_or": [self.STACK + 2 * kv, REGION + 2 * kv], "pa_pw": [pw], "pa_pf": [REGION + 2 * kv + o],
                    "pa_ws": [2 * REGION]}
        ws = (2 * REGION - w["o"] if self.ob else 2 * REGION)
        return {"pa_kv": [self.STACK, self.STACK + kv], "pa_or": [self.STACK + 2 * kv, REGION + q], "pa_qb": [REGION],
                "pa_pw": [pw], "pa_ws": [ws]}
