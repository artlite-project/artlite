"""The attention cores of the decode overlays on host-built transactions (Gemma 4: ``gemma4/decode.py``, Llama, Qwen3
and the dense MiniCPM5: ``llama/decode.py``, LFM3: ``lfm/decode.py``, Flint, MiniCPM5: their ``decode.py``): per step
S <= 4 token slots at positions p .. p + S - 1, one or two kinds of layer (Gemma's sliding-window head_dim 256 / full 512,
Llama's one of 64 or 128, LFM3's and Flint's sliding-window and full of one head_dim 128, told apart by their rotated
pairs: the F_ATT object's kind), RoPE on the dim pairs (i, i + hd / 2) of i < rot (per kind), scores in log2 units: q k
times a constant per layer (the F_ATT object's: Gemma q_norm k_norm log2(e) with q and k RMS-normed per head,
``Attn(qk_norm=True)``; Llama log2(e) / sqrt(hd), Qwen3 too, with q and k RMS-normed per head and times their weights
per dim before RoPE, ``qk_weights``), v as it is or RMS-normed without a weight (``v_norm``); learned sinks (``sinks``,
Flint's): per query head an extra logit with no value, its 2^(sink log2 e - m) added into l at the chain's end (the
F_ATT object's heads' sinks after its heads and q norm weights, fp32 times log2 e).

The KV cache of a (layer, KV head) is groups of objects of ``a_bytes`` (``decode.kv``): ``kp`` K objects (records of 8
positions: [K panels ND] per record, kp = 2: [hi panels ND | lo panels ND], kp = 1: one bfp16 block per 8 dims) and the
V object of their records ([record][ND panels]), linear in the positions (Gemma's sliding-window caches after a guard of
the window's groups: the prefill's attention reads a window from 16 groups before a position, ``gemma4.overlay.GUARD``).

A V block spans 8 positions: what position q sees of a record is its V panels encoded from the exact values (bf16) of
its positions up to q (all 8 when q is past it), so no position's V depends on later positions, on the step's other
slots or on an earlier, rolled-back step (rounding a record again whenever a position joins does all three). The open
records - those of the step's positions p .. p + S - 1 - need their exact values: each (layer, KV head) keeps a ring of
two slots next to the cache (record r in slot r & 1: its 8 positions' values [d-block][position 8][8] bf16,
``decode.vring``), and the chain's end gets the slots of records p >> 3 and (p + S - 1) >> 3 after its range (the tail
objects, ``tails``; after a prefill, which writes no values, the first one is the record's V panels instead, whose
values are exact: ``M_ATREC``); per slot it encodes the open record up to the slot's position and adds its P V there,
with the final running maxima.

The ``chain`` columns of a KV head (Gemma 4 and MiniCPM5 4: columns 4 h .. 4 h + 3; Llama 1: column h) attend together,
with all query heads of the KV head (``M_ANH``: Gemma 4, its drafter 2, Llama 3 or 4, Flint 8, MiniCPM5 16, dense 8; a
set of 4 query rows holds row nh s + h of slot s, head h). A layer's attention runs in sub-steps
(``decode.vring.substeps``): the slots of one cache group (``Attn.span``; of several head dims, Gemma 4's, of one pair of
records), at most as many as L1 holds query rows for (``Attn.rows``: 16 up to head_dim 256, 8 at 512, 32 with 8 or 16
query heads per KV head); the columns' ranges of the cache's groups follow from the slots' group alone
(``decode.kv.ranges``: even shares, a sliding-window cache from the window's guard on). The records before the sub-step's
first one are added for all its slots at once, two at a time (P V of records 2 k, 2 k + 1; an odd count's last one with a
partner of P 0), the open ones after them per slot. With one head dim a record added with its pair or alone takes the
same roundings (each record after the other); with several a closed pair is one sum, so there no sub-step crosses a pair
(a slot would find its pair closed in one step and open in another). So a slot's attention - which column reads which
groups, which partials merge, in which order the records add - is the same in every step it can be part of, and its
numbers too: a step of S slots gives each the logits of a step of one. The softmax keeps a running maximum per row:
masked positions add exactly nothing, and a row's numbers depend only on that row's scores. At the end, each column
merges its west neighbour's partial (m, l, y) into its own partial (through shared memory, ordered by token
ObjectFifos), so the chain's last column holds the complete result and emits o = y / l on D into the sub-step's slots of
the O projection's packed input ([k block][slot SP][8] bf16, heads in a row: ``decode.protocol.packed_slots``).
The last column holds the newest group: in a layer that owns its cache, it inserts the sub-step's K (rotated, normed if
``qk_norm``; bfp16 blocks, kp per 8 dims) into their records as they pass and its V rows into the open records' rows at
the tail objects, and emits the K records of the sub-step's first and last positions as the K objects come, then per
open record its V panels and its ring slot (``decode.kv.emit_order``) on D before o; the next sub-step reads them from
DDR. D objects: ``d_len`` bf16 (min(256, head_dim) bytes: every record, ring slot and o is a whole number of them).

MiniCPM5's gate (``Attn(ogate=)``) is per value: o = y sigmoid(g) / l with a logit per head and dim, as many as q's
values. The chain's end takes them on X after the cache's objects, a gate object per slot ([metadata | head][hd] bf16; the
main core drops it as another core's object), turns them into the gates in place and packs the slot's o (``agate``).

LFM3's gate (``Attn(gate=)``): per head a sigmoid of the q object's gate logit times o, folded into l (l (1 + 2^(-g
log2 e)), the softmax's exp2). Its operator cores also run the conv layers' step between attention layers (``Attn(conv=)``,
``models.lfm.conv``), and their program is code pages (``Attn.pages``, ``page_entries``: the worker's kernels resident
stubs of three pages, the memtile transport of ``operators.paging``).

With one head dim (Llama) the softmax and P V run per octet (two sets' 8 rows): P of a group's records by kmath's
bias-192 exp2 (masked scores -16384, ``wide`` -2^21; P 0 below m - 63.5 and past the sub-step's rows) as [P hi | P lo]
panels of the 8 rows, and P V of a record pair as P hi and P lo two MMULs per record into one 8-row accumulator, each V
panel popped once for both octets (a tail object's record with its partner's P 0: the same roundings). A group's softmax
runs once its last K object's scores are there: in cores whose L1 holds one cache object while the V object arrives
(``ahead``), in the others before P V.

Per step the core gets on X (broadcast with the main core's; it skips the main core's objects and the main core its):
the token objects (``F_TOK``, t = SLOTS kind + a per layer kind and slot a: of the sub-step from a on its first
position and slot, its slots, the columns' ranges and A objects, and the step's cos / sin of the rotated pairs per
slot, fp32; for the main cores the A objects of the sub-step that ends at a, ``M_TOK_NG``), then per attention layer
and sub-step the KV head's q objects of its slots ([head nh][hd] bf16; the first one's metadata words: the ``F_ATT``
object - head_dim, kind, own cache, the score constant, its token) and, for a layer that owns its cache, their raw K / V
objects ([K hd | V hd] bf16): the main cores skip them one at a time and after the last the cache's objects (its
M_NASKIP: the token of its slot). On A (broadcast with the main core's) its range of the cache (and the chain's end
its tail objects).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np
from ml_dtypes import bfloat16

from ..iron import Buffer, Kernel, ObjectFifo, ObjectFifoHandle, Worker
from ..iron.controlflow import forever_, range_
from ..iron.device import Tile
from ..iron.types import array
from ..operators import paging, templating
from ..operators.design import COLS
from ..operators.util import Attr, bf16_bits, bf16_hilo, regions, rup
from ..operators.words import Kind, WordMap
from . import counts
from .cores import named_worker
from .kv import Records
from .protocol import INK, M_MODEL, META, PHASE, SLOTS, TOKEN, XMETA

if TYPE_CHECKING:
    from .design import _Streams

U = 3  # sub-steps of a layer kind per step at most (``substeps``: slots of 2 at head_dim 512)

# metadata words (the protocol's ``M_MODEL`` = 24 on): an F_TOK object's last cached position before the step (the
# masks: a slot s attends to positions <= M_POS + s); an F_ATT object's head_dim, kind (its index in the head dims), own
# cache (the layer computes K / V), the score constant (bf16 hi, lo bits), the window (0: none), the query heads per KV
# head
ATT = XMETA.kind("attention")
M_POS, M_AHD, M_AKIND, M_AOWN, M_QC_HI, M_QC_LO, M_AWIN, M_ANH = ATT.words(
    "M_POS M_AHD M_AKIND M_AOWN M_QC_HI M_QC_LO M_AWIN M_ANH", at=M_MODEL)
# the first tail object is the open record's V panels (the cache's last writer was the prefill), not its ring slot
M_ATREC = ATT.word("M_ATREC")
M_ATOK = ATT.word("M_ATOK")  # the token (its sub-step's: the protocol's M_NASKIP = -1 - M_ATOK)
F_ATT = ATT.flag("F_ATT", 17)  # M_FLAGS of a sub-step's first q object (the main cores skip it, the cache by its token)
# a token object's per-column first positions (M_TOK_G0 + c) and attended cache objects | its A objects << 16 (M_TOK_NA + c),
# next to the protocol's M_TOK_NG + c (the columns' cache A objects); its first slot of the step (its slots: a .. a + M_NS - 1)
TOKEN_ATT = XMETA.kind("attention token", extends=(TOKEN,))
M_TOK_NA = TOKEN_ATT.block("M_TOK_NA", COLS, at=32)
M_TOK_A = TOKEN_ATT.word("M_TOK_A", at=44)
M_TOK_G0 = TOKEN_ATT.block("M_TOK_G0", COLS, at=56)

# state words of the attention core (the first ones are trip counts of its program); A_TOK: per token t the column's range's
# first position, its cache objects, its attended ones, p << 8 | a << 4 | S (a token of no sub-step: S = 0, no cache objects;
# two kinds of layer at most)
A_TOK_AT = 40
A_WORDS = A_TOK_AT + 4 * 2 * SLOTS
STATE = WordMap("attention core state", A_WORDS + 10)  # (ink, states, a job: their words past A_WORDS)
(A_NNO, A_NXN, A_NXSKIP, A_NASKIP, A_NQ, A_NQP, A_NKV, A_NOBJ, A_NE, A_NO, A_NPS, A_XL, A_P, A_S, A_I, A_EIDX,
 A_HD, A_KIND, A_OWN, A_WIN, A_QC, A_NH, A_SA, A_POS, A_MERGE, A_CEND, A_INS, A_QS, A_KS, A_EOFF0, A_EN0, A_EOFF1,
 A_EN1, A_EREC) = STATE.common.words(
    "A_NNO A_NXN A_NXSKIP A_NASKIP A_NQ A_NQP A_NKV A_NOBJ A_NE A_NO A_NPS A_XL A_P A_S A_I A_EIDX A_HD A_KIND A_OWN A_WIN "
    "A_QC A_NH A_SA A_POS A_MERGE A_CEND A_INS A_QS A_KS A_EOFF0 A_EN0 A_EOFF1 A_EN1 A_EREC", at=0)
A_NHM = STATE.common.word("A_NHM")  # (query heads per KV head not a power of 2) 64 / nh rounded up: a row's slot (r nhm) >> 6 for r < 16
A_LPER = STATE.common.word("A_LPER")  # log2 of the strips of a main core phase's input object (``decode.protocol.packed_slots``)
A_NATT = STATE.common.word("A_NATT")  # the attended cache objects (the others after them are skipped)
A_YNZ = STATE.common.word("A_YNZ")  # y holds P V terms (else zero: a rise of the running maxima needs no rescale)
A_TREC = STATE.common.word("A_TREC")  # (M_ATREC)
A_NSF = STATE.common.word("A_NSF")  # (``Attn.ahead``) the softmax's runs before the next cache object (0, 1)
A_TOK = STATE.common.block("A_TOK", 4 * 2 * SLOTS, at=A_TOK_AT)
# (``ink``: Inkling's attention, ``Attn(ink=True)``) state words past A_WORDS: the raw ring's loop (1), the raw K / V objects
# under it, the ring's D objects to emit, the E objects before the next cache object (0, 1), the current group's first
# position (its bias table's), the layer's kind (1: full: tau, the taps' deltas, the conv's scale 1 / 3), the first
# position whose group has a bias (keys within the relative extent of some row)
INK_STATE = STATE.kind("ink")
A_NRING, A_NKVR, A_NRE, A_NEX, A_GP0, A_FULL, A_EP0 = INK_STATE.words(
    "A_NRING A_NKVR A_NRE A_NEX A_GP0 A_FULL A_EP0", at=A_WORDS)
# (``states``: a states design's attention, ``Attn(states=True)``; ink's too) the step's parts (``protocol.M_TOK_PARTS``; at
# least 1); an F_INK phase's objects past its tiles and taps, skipped in the main core's order: the history objects (X,
# one per part), then the queries object (A): else the main core's X FIFO holds them back from the broadcast while it
# waits for the tiles
STATES_STATE = STATE.kind("states")
A_NPARTS = STATES_STATE.word("A_NPARTS", at=A_WORDS + 7)
A_NXSKIP2, A_NASKIP2 = STATES_STATE.words("A_NXSKIP2 A_NASKIP2", at=A_WORDS + 8)
# (``conv``: a second job of the cores, ``AttnJob``) state words past A_WORDS: the job's steps that follow the X object
# (abegin zeroes it, the job's begin_src sets it), a step's X objects after its first; the job's own words after them (its
# ``state``: a kind that extends this one)
JOB_STATE = STATE.kind("job", exclusive_with=(INK_STATE, STATES_STATE))
A_NJOB, A_NJX = JOB_STATE.words("A_NJOB A_NJX", at=A_WORDS)
# (``ogate``) state words past A_WORDS: an attention step's gate objects (abegin: the chain's end's, one per slot), the
# next one's slot
OGATE_STATE = STATE.kind("ogate", exclusive_with=(INK_STATE, STATES_STATE, JOB_STATE))
A_NOG, A_OGS = OGATE_STATE.words("A_NOG A_OGS", at=A_WORDS)
# (ink) an F_ATT object's words: the layer is a full one (M_AFULL), the relative extent (M_AEXT)
ATT_INK = XMETA.kind("ink attention", extends=(ATT,))
M_AFULL, M_AEXT = ATT_INK.words("M_AFULL M_AEXT", at=34)
# (ink) a q object's payload (bf16 elements): q of the 3 heads, their gates, r (16 per head), the sinks (3 fp32 as bf16
# pairs); the F_ATT object's static constants after them: the q clip scales [head][128], the r clip scales [head][16]
INK_Q, INK_G, INK_R, INK_SK, INK_QC, INK_RC = 0, 384, 768, 816, 832, 1216
# (ink) a raw K / V object's payload (fp32): K, its taps' deltas (full layers only, in a separate C object), V, and its
# deltas. These are the k and v phases' outputs, one drain each; the layer's static taps after them (bf16 [tap 4][128]
# of K, then of V, at byte INK_TAPS)
INK_K, INK_KD, INK_V, INK_VD, INK_TAPS = 0, 128, 160, 288, 1280


def ink_payloads(p: str) -> str:
    """(ink) The C++ types of the q object's payload ``{p}_iq`` and the raw K / V object's ``{p}_ikv`` (the X object's
    members ``iq`` and ``ikv``), laid out by INK_*."""
    # (flat arrays of the heads' 128 q, g, qc and 16 r, rc: Peano scales an index into [3][128] once per access,
    # which costs aq 4 more spills)
    iq = [("bfloat16", "q", f"[{INK_G - INK_Q}]", INK_Q), ("bfloat16", "g", f"[{INK_R - INK_G}]", INK_G),
          ("bfloat16", "r", f"[{INK_SK - INK_R}]", INK_R), ("float", "sk", f"[{(INK_QC - INK_SK) // 2}]", INK_SK),
          ("bfloat16", "qc", f"[{INK_RC - INK_QC}]", INK_QC), ("bfloat16", "rc", "[64]", INK_RC)]
    ikv = [("float", "k", f"[{INK_KD - INK_K}]", INK_K), ("float", "kd", f"[{INK_V - INK_KD}]", INK_KD),
           ("float", "v", f"[{INK_VD - INK_V}]", INK_V), ("float", "vd", f"[{INK_TAPS // 4 - INK_VD}]", INK_VD),
           ("bfloat16", "taps", "[2][4][128]", INK_TAPS // 4)]
    out = []
    for name, unit, members, doc in (
            (f"{p}_iq", 2, iq, ["(ink) A q object's payload: q of the 3 heads, their gates, r, the sinks (3 fp32); an",
                                "F_ATT object's static constants after them: the q, r clip scales"]),
            (f"{p}_ikv", 4, ikv, ["(ink) A raw K / V object's payload: K, its taps' deltas, V, its deltas; the layer's",
                                  "static taps after them (K's, V's)"])):
        out += [*(f"// {d}" for d in doc), f"struct {name} {{", *(f"    {t} {n}{dims};" for t, n, dims, _ in members), "};"]
        out += [f"static_assert(offsetof({name}, {n}) == {unit * at});" for _, n, _, at in members]
    return "\n".join(out) + "\n"
INK_EW = 128  # (ink) an E object's window: [rel 16][128] bf16 of E's reversed rows (``ink_rel``)
INK_ED0 = 1151  # (ink) E_rev[r][j] = E[r][INK_ED0 - j] (zero past E's distances: ``ink_rel``)
INK_EL = 1280  # (ink) E_rev's row length
INK_EG = 17  # (ink) the E objects of a sub-step: its range's last groups, at most this many (all of a window's)



def consts(ink: bool = False, states: bool = False) -> dict[str, int]:
    """The words, flags and ids that the attention cores' kernels take: the cores' own constants, plus the protocol's
    constants for the phase objects they skip (``PHASE``) and for the token objects (``TOKEN``); ``ink``: Inkling's
    (``Attn(ink=True)``); ``states``: a states design's (``Attn(states=True)``, the phases' fp32 state objects and F_INK
    steps to skip)."""
    states = states or ink
    return XMETA.consts(PHASE, ATT, TOKEN_ATT, *([ATT_INK] if ink else []), *([INK] if states else [])) | \
        STATE.consts(*([INK_STATE] if ink else []), *([STATES_STATE] if states else []))


def ink_rel(E: np.ndarray) -> np.ndarray:
    """(ink) A layer's relative-bias table E (rel, extent) fp32 as E_rev (rel + 1, INK_EL) bf16 bits: row r + 1 holds
    E[r][INK_ED0 - j] at j (zero where that is no distance of E), row 0 zero (the E objects' fill reads XB bytes from a
    row before their window: ``Attn(ink=True)``)."""
    rel, ext = E.shape
    out = np.zeros((rel + 1, INK_EL), np.float32)
    j = np.arange(INK_EL)
    d = INK_ED0 - j
    ok = (d >= 0) & (d < ext)
    out[1:, ok] = E[:, d[ok]]
    return out.astype(bfloat16).view(np.uint16)


_SRC = templating.load("artlite/decode/attn.cc.jinja")


class AttnJob(Protocol):
    """A second job of the attention cores (``Attn(conv=)``: LFM3's short convolution, ``models.lfm.conv.ConvJob``): the
    M_FLAGS ``flag`` of its regions' first object, its state words (``state``: a kind of ``STATE`` that extends
    ``JOB_STATE``), the bytes of a D object it emits (``d_bytes``), its workspace (``need`` bytes), its kernels
    (``render``) and the lines it adds to abegin (``begin_src``: a region's first object, ``token_src``: a token object of
    the first kind, t < SLOTS)."""

    flag: int
    state: Kind
    d_bytes: int

    @property
    def need(self) -> int: ...

    def render(self, p: str, *, X: str, consts: dict[str, int]) -> str: ...

    def begin_src(self, p: str) -> str: ...

    def token_src(self) -> str: ...


class Attn:
    """The attention cores' shapes: the kinds of layer (at most two) by their rotated pairs ``rot`` and head dims ``hds``
    (one per kind, or one for both: the F_ATT object's M_AKIND tells a layer's kind), ``chain`` columns per KV head
    (COLS / chain KV heads), at most ``heads`` query heads per KV head (a layer's: the F_ATT object's M_ANH), ``kp`` K
    panels per record (2: hi + lo, 1: single), RMS norms of q / k (``qk_norm``: the weight folded into the score
    constant; ``qk_weights``: a weight per dim, Qwen3's, hd fp32 after the q heads of every q object and after [K | V] of
    every raw K / V object, one head dim) and of v (``v_norm``), a sigmoid output gate per head (``gate``: its logits in
    the q objects, ``goff``; the chain's end emits o = y sigmoid(g) / l) or per value (``ogate``: module docstring), the
    cache objects of ``a_bytes`` (the A stream's). ``conv``: a second job of the cores between attention layers (LFM3's
    short convolution, ``models.lfm.conv.ConvJob``: its kernels, its state words past A_WORDS, its workspace over the
    attention's scratch, its X objects from one with its ``flag``, its outputs on D). ``pages`` (an attribute the operator
    sets): the cores' code as pages (a program beyond 16 KB: ``PAGES``), the memtile transport's words
    (``paging.PageSpec``: one core half). ``sinks``: a learned sink per query head (module docstring); ``moe``: the
    design's MoE layers pass (their combine's objects are skipped whole, not as an input's strips); ``acc``: (moe) the
    bytes from y on in which the design's main core holds its acc (``AttentionDecodeOperator.ACC_AT``: the workspace is at
    least that long; what persists over a step lies before y).
    ``states``: the cores of a states design (``decode.design``'s ``states``: they skip its phases' fp32 state objects and
    F_INK steps; ``ink`` implies it). ``block``: every step is a block (a DSpark drafter's): each row sees all of the
    step's positions and the window's (``M_AWIN``) positions before the step's first one, rather than a causal window
    per row (one head dim). ``pairs``: P V runs per pair of the sub-step's octets, not once over the octets a column can
    hold (more than two): the same values, no passes over octets without a slot, no spills. ``wide``: larger scores
    (log2 units; without it below 2^14, where bf16's steps reach P's range): the rows' running maxima are fp32
    (``rise``), for a model that norms neither q nor k (one head dim). The maxima start at -2^20: a row whose visible
    scores are all below it has l = 0 and NaN outputs."""

    def __init__(self, *, hds: tuple[int, ...], rot: tuple[int, ...], chain: int, heads: int, a_bytes: int, kp: int = 2,
                 qk_norm: bool = False, qk_weights: bool = False, v_norm: bool = False, eps: float = 1e-6,
                 gate: bool = False, conv: AttnJob | None = None,
                 sinks: bool = False, moe: bool = False, ink: bool = False, acc: int = 0, states: bool = False,
                 block: bool = False, ogate: bool = False, pairs: bool = False, wide: bool = False):
        assert 1 <= len(hds) <= len(rot) <= 2 and all(hd % 64 == 0 and hd <= 512 for hd in hds), (hds, rot)
        assert all(r % 32 == 0 and r <= hds[min(i, len(hds) - 1)] // 2 for i, r in enumerate(rot)) and kp in (1, 2)
        assert chain in (1, 2, 4) and (1 <= heads <= 4 or (heads in (8, 16) and max(hds) <= 128)), (chain, heads, hds)
        assert not qk_weights or (qk_norm and not v_norm and len(hds) == 1), "per-dim weights: q / k norms, one head dim"
        assert not gate or (len(hds) == 1 and heads % chain == 0), "gates: one head dim, a chain column's heads alike"
        assert not sinks or (len(hds) == 1 and qk_weights == qk_norm and not gate), \
            "sinks: one head dim, q / k norms with per-dim weights or none, no gate"
        assert len(hds) == 1 or heads != 3, "several head dims: a power of 2 of query heads per KV head"
        assert not ink or (hds == (128,) and rot == (0,) and chain == 1 and heads == 3 and v_norm and not
                           (qk_norm or gate or sinks or conv)), "ink: Inkling's attention (module docstring)"
        assert not block or (len(hds) == 1 and not ink), "block: one head dim, not Inkling's"
        assert not ogate or (hds == (128,) and heads % 4 == 0 and not (gate or sinks or states or ink or conv or block)), \
            "ogate: head dim 128, whole sets of rows per slot"
        assert not pairs or (len(hds) == 1 and heads > 4), "pairs: one head dim, more than two octets"
        assert not wide or (len(hds) == 1 and not (sinks or ink)), "wide: one head dim, no sinks (a term beside the scores)"
        self.ink, self.states, self.block, self.ogate, self.pairs = ink, states or ink, block, ogate, pairs
        self.wide = wide
        self.hds, self.rot, self.chain, self.heads, self.kp = tuple(hds), tuple(rot), chain, heads, kp
        self.qk_norm, self.v_norm, self.eps, self.a_bytes = qk_norm, v_norm, eps, a_bytes
        self.qk_weights, self.gate, self.conv, self.sinks, self.moe = qk_weights, gate, conv, sinks, moe
        self.pages: paging.PageSpec | None = None  # (set by an operator whose attention cores page: ``PAGES``)
        self.a_depth = 1  # (set by the operator: its attention cores' A objects in L1, ``ATTN_A_DEPTH``)
        self.acc = acc
        self.kv_heads = COLS // chain
        self.d_len = min(256, min(hds)) // 2  # (bf16 of a D object: every record, ring slot and o in whole objects)
        self.kper = {hd: Records(hd, kp).kper(a_bytes) for hd in hds}  # K records per K object
        self.rg = {hd: Records(hd, kp).rg(a_bytes) for hd in hds}  # records per group
        self.pg = {hd: Records(hd, kp).pg(a_bytes) for hd in hds}  # positions per group
        assert all(k > 0 and self.rg[hd] % 2 == 0 for hd, k in self.kper.items()), self.kper

    @property
    def goff(self) -> int:
        """(``gate``) Where a q object's gate logits start (bf16 elements of its payload): after its heads (and the q
        norm's weights); chain column c's heads' at goff + 64 c (a C object each: the qkv phase's last of the column)."""
        return self.heads * self.hds[0] + (2 * self.hds[0] if self.qk_weights else 0)

    def rows(self, hd: int) -> int:
        """Query rows a column holds per sub-step (L1): 16 up to head_dim 256, 8 at 512; 32 for 8 or 16 query heads per KV
        head (head_dim 128 at most: 4 or 2 slots in one sub-step, its cache read once)."""
        return 32 if self.heads > 4 else (16 if hd <= 256 else 8)

    def slots(self, hd: int) -> int:
        """Slots of a sub-step at most (its query rows: ``rows``)."""
        return min(SLOTS, self.rows(hd) // self.heads)

    def span(self, hd: int) -> int:
        """The positions whose slots one sub-step can hold (module docstring): a cache group's; of several head dims a pair
        of records' (their kernels add a closed pair as one sum, a record of the tail objects alone)."""
        return self.pg[hd] if len(self.hds) == 1 else 16

    def y_floats(self) -> int:
        """fp32 of an attention core's y: per set of 4 query rows its blocks [d-block][32], then l [32]; at least the
        query rows a column holds (``rows``: before the panels)."""
        y = max(self.rows(hd) // 4 * (hd // 8 + 1) * 32 for hd in self.hds)
        assert y >= max(self.rows(hd) * hd for hd in self.hds)
        return y

    def x_payloads(self, p: str) -> tuple[str, tuple[str, ...]]:
        """The X object's payloads of this attention's own layout: their types' source and the members
        (``DecodeOverlayOperator._x_payloads``)."""
        return (ink_payloads(p), (f"{p}_iq iq", f"{p}_ikv ikv")) if self.ink else ("", ())

    def workspace(self) -> dict[str, int]:
        """Byte offsets of an attention core's workspace regions (and "size"). y: per set of 4 rows its blocks [d-block]
        [32] fp32, then l [32] (merged and rescaled together; before the panels the q rows); qa: the Q panels; m: per set
        the rows' running maxima. At the tail objects (``tobj``): an open record's rows decoded from its V panels in qa
        (the Q panels are done with, o not there yet), its panels in kb (the step's K blocks are in)."""
        hm = max(self.hds)
        qa = max(self.rows(hd) // 4 * 72 * hd // 8 for hd in self.hds)
        rg = max(self.rg.values())
        sets = max(self.rows(hd) // 4 for hd in self.hds)
        kb = max(self.kb_slot * SLOTS, 72 * hm // 8)  # (the slots' new K blocks; a record's V panels)
        sizes = [("st", 4 * self.st_words), ("cs", 4 * 2 * SLOTS * sum(self.rot)), *([("itau", 64)] if self.ink else []),
                 ("y", 4 * self.y_floats()), ("qa", qa),
                 ("kf", 4 * hm), ("kb", kb), ("vn", 2 * hm * SLOTS), ("sc", 4 * 32 * rg * sets),
                 ("pp", self.ppo * sets // 2 if len(self.hds) == 1 else 72 * rg), ("m", 4 * 32 * sets)]
        if self.gate:
            sizes.append(("gt", 4 * 4 * sets))  # (1 + e^-g per query row)
        if self.sinks:  # (the heads' sinks log2 e; the rows' sink terms, 64-byte aligned for their 16-lane loads)
            sizes += [("sk", 4 * self.heads), ("tz", 4 * 4 * sets)]
        if self.ink:  # (the layer's constants: q clip [3][128], r clip [3][16] (in 64), K / V taps [4][128] bf16; per query
            # row its r [16] fp32 (times log2 e), sink (log2 units), gates [128] bf16; per slot tau; a group's bias table
            # [row][96] fp32, log2 units)
            nr = self.heads * SLOTS
            sizes += [("ic", 2 * (3 * 128 + 64 + 8 * 128)), ("ir", 4 * 16 * nr), ("isk", 4 * 16), ("ig", 2 * 128 * nr),
                      ("ib", 4 * 96 * nr)]
        if self.pages is not None:
            sizes.append(("keep", 192))  # (the pager's slow path: the pages' constant data read into it)
        out = regions(sizes)
        if self.acc and out["size"] < out["y"] + self.acc:  # (an MoE design's acc from y on)
            out = regions(sizes + [("accpad", out["y"] + self.acc - out["size"])])
        assert 16 * hm <= qa and 2 * self.heads * hm <= qa  # (a record's rows; the first q object's heads)
        assert not self.gate or 2 * (self.goff + 64 * self.chain) <= qa  # (and its gates)
        assert self.conv is None or out["size"] - out["y"] >= self.conv.need, (out, self.conv.need)  # (the conv's)
        return out

    @property
    def state_kinds(self) -> tuple[Kind, ...]:
        """The kinds of the state words past A_WORDS (``STATE``) the cores use: Inkling's, a states design's, the job's
        (``AttnJob.state``), or the gate objects'."""
        if self.ogate:
            return (OGATE_STATE,)
        if self.conv is not None:
            assert not self.states, "states: no conv job (both take the words past A_WORDS)"
            return (JOB_STATE, self.conv.state)
        return (*([INK_STATE] if self.ink else []), *([STATES_STATE] if self.states else []))

    @property
    def st_words(self) -> int:
        """The state words: the common ones and those of ``state_kinds``."""
        return max([A_WORDS] + [s + n for k in self.state_kinds for s, n in k.spans().values()])

    @property
    def room(self) -> bool:
        """(one head dim) The cores' program holds the longer forms of its loops (``split``, ``unroll``): with K as hi + lo
        panels (~540 B more code) that takes pages, and not beside a conv job's nor Inkling's (whose pages' streams would
        leave their store 128 B)."""
        return self.kp == 1 or (self.pages is not None and self.conv is None and not self.ink)

    @property
    def split(self) -> bool:
        """(one head dim) The softmax in two pipelined loops, not one that spills (``psoft``: ~370 cycles for ~770 per
        octet of a group of 8 records, the same bits; ~530 B more code): the cores whose program holds it."""
        return self.room and len(self.hds) == 1 and max(self.rg.values()) >= 8  # (``tobj``: four records' place beside)

    @property
    def unroll(self) -> bool:
        """(one head dim) The scores' loop runs over the records with all of a record's products unrolled (``scores``);
        with more than 16 of them (K hi + lo of head dim 128: 189 cycles an object and set for 273, ~370 B more code)
        only where the cores' program holds it."""
        return self.kp * self.hds[0] <= 128 or self.room

    @property
    def ahead(self) -> bool:
        """(one head dim) A group's softmax runs between its last K object and its V object (``asoft``), which arrives
        meanwhile: the cores whose L1 holds one cache object (with two of them it comes while the core works on K)."""
        return self.a_depth == 1 and len(self.hds) == 1 and self.conv is None and self.room

    @property
    def ppo(self) -> int:
        """(one head dim) Bytes of an octet's P panels in pp: per record of a group [P hi | P lo] of its 8 rows."""
        return 144 * max(self.rg.values())

    @property
    def kb_slot(self) -> int:
        """Bytes of a slot's new K blocks (kp nd blocks of 9 B, mantissas and exponents apart; from a multiple of 64 B
        on: the mantissas' vector stores)."""
        return rup(9 * self.kp * max(self.hds) // 8)

    def render(self, p: str, *, skip: counts.PhaseSkip) -> str:
        """skip: how the core takes the main core's phases (``DecodeOverlayOperator.phase_skip``)."""
        assert skip.states == self.states, (skip, self.states)
        nd_min = min(32, min(self.hds) // 8)
        hds = self.hds
        ws = self.workspace()
        conv = self.conv
        pg = self.pages
        X = "_x" if pg is not None else ""
        conv_src = "" if conv is None else conv.render(p, X=X, consts=STATE.consts())

        def by(var: str, vals: dict[int, object], key: Callable[[int], int] = lambda hd: hd) -> str:  # (per head dim)
            if len(hds) == 1:
                return str(vals[hds[0]])
            return f"{var} == {key(hds[0])} ? {vals[hds[0]]} : {vals[hds[1]]}"

        return _SRC.render(p=p, a=Attr(ws), ST=STATE.struct(f"{p}_ast", *self.state_kinds, words=self.st_words, prefix="A_"),
                           SKIP_BEGIN=counts.c(skip.begin(), " " * 12), SKIP_ANB=counts.c(skip.anb(), " " * 4),
                           eps=repr(self.eps), SMAX=SLOTS, ROT=self.rot, HDS=hds,
                           KPER=self.kper, RG=self.rg, RG_MAX=max(self.rg.values()), D_LEN=self.d_len,
                           D_SHIFT=int(math.log2(2 * self.d_len)), Y_FLOATS=self.y_floats(),
                           KB_SLOT=self.kb_slot, KP=self.kp, DB=nd_min, ND_MIN=nd_min, ONE_HD=len(hds) == 1,
                           NO=max(self.rows(hd) for hd in hds) // 8, PPO=self.ppo,
                           ND=hds[0] // 8,
                           MINT="" if nd_min >= 32 else f"<{nd_min}>", VPUT="" if nd_min >= 32 else f"<0, {nd_min}>",
                           QK_NORM=self.qk_norm, QK_W=self.qk_weights, V_NORM=self.v_norm, CHAIN=self.chain,
                           QCOPY=self.heads * max(hds), GATE=self.gate, GOFF=self.goff if self.gate else 0,
                           GPER=self.heads // self.chain,
                           K0=f"hd == {hds[0]}" if len(hds) == 2 else "st->kind == 0",
                           CONV=conv is not None, CONV_SRC=conv_src, CONV_FLAG=conv.flag if conv else 0, X=X, PAGED=pg is not None, PG=pg,
                           PAGER=paging.source(p, wake=pg.wake, request=True) if pg is not None else "",
                           CONV_BEGIN=conv.begin_src(p) if conv else "", CONV_TOK=conv.token_src() if conv else "",
                           NH_POW2=self.heads in (1, 2, 4, 8, 16), OGATE=self.ogate, PAIRS=self.pairs, SPLIT=self.split,
                           UNROLL=self.unroll, AHEAD=self.ahead, WIDE=self.wide,
                           FLOOR="-1048576.0f" if self.wide else "-8192.0f",
                           MASKED="-2097152.0f" if self.wide else "-16384.0f",
                           lnh=lambda nh: {8: f"{nh} == 8 ? 3 : ({nh} == 4 ? 2 : 1)", 16: f"31 - __builtin_clz({nh})"}.get(
                               self.heads, f"{nh} == 4 ? 2 : 1"),
                           SINKS=self.sinks, MOE=self.moe, HEADS=self.heads, ROWS=max(self.rows(hd) for hd in hds),
                           by_hd=lambda vals: by("hd", vals), by_nd=lambda vals: by("nd", vals, lambda hd: hd // 8),
                           INK=self.ink, INK_QC=INK_QC, INK_EW=INK_EW,
                           INK_ED0=INK_ED0, INK_EG=INK_EG, STATES=self.states, BLOCK=self.block,
                           META=META, COLS=COLS, **consts(self.ink, self.states))

    def workers(self, s: _Streams, *, prefix: str, row: int, stack: int, extra: dict[int, list[Buffer]] | None,
                aws: list[Buffer] | None) -> tuple[list[Worker], list[tuple[int, ObjectFifo]]]:
        """The attention cores' workers on row ``row`` and their D streams (column, ObjectFifo) on the decode design's
        shared streams ``s`` (``decode.design._Streams``; kernel prefix s.p, object names from ``prefix``); ``extra``: per
        column buffers of the core that its kernels reach through their addresses (the pager's state words); ``aws``: the
        columns' workspaces (None: separate buffers; an MoE design's main cores hold acc in them)."""
        p, P, chain = s.p, prefix, self.chain
        bf, i32 = bfloat16, np.int32
        x_ty, a_ty = s.x_ty, s.a_ty
        AW = self.workspace()
        aws_ty = array((AW["size"] // 4,), i32)
        d_ty = array((self.d_len,), bf)
        tok_ty = array((16,), i32)
        i_a = AW["st"] // 4
        k_abegin = Kernel(f"{p}_abegin", [x_ty, aws_ty, np.int32])
        k_anb = Kernel(f"{p}_anb", [aws_ty])
        k_aq = Kernel(f"{p}_aq", [x_ty, aws_ty])
        k_aq0 = Kernel(f"{p}_aq0", [aws_ty])
        k_aqpan = Kernel(f"{p}_aqpan", [aws_ty])
        k_akv = {} if self.ink else {"akv": Kernel(f"{p}_akv", [x_ty, aws_ty, np.int32])}
        k_aobj = Kernel(f"{p}_aobj", [a_ty, aws_ty])
        k_arec = Kernel(f"{p}_arec", [a_ty, aws_ty, d_ty])
        k_aend = Kernel(f"{p}_aend", [aws_ty, aws_ty])
        # (ink: the raw K / V objects into the ring object, its D objects, a cache group's E object)
        k_ink = {"akvr": Kernel(f"{p}_akvr", [x_ty, aws_ty, a_ty]), "aring": Kernel(f"{p}_aring", [a_ty, aws_ty, d_ty]),
                 "aebias": Kernel(f"{p}_aebias", [x_ty, aws_ty])} if self.ink else {}
        k_aemit = Kernel(f"{p}_aemit", [aws_ty, d_ty])
        k_agate = {"agate": Kernel(f"{p}_agate", [x_ty, aws_ty])} if self.ogate else {}
        k_asoft = {"asoft": Kernel(f"{p}_asoft", [aws_ty])} if self.ahead else {}
        conv = self.conv
        k_conv = {"cobj": Kernel(f"{p}_cobj", [x_ty, aws_ty]), "cemit": Kernel(f"{p}_cemit", [aws_ty, d_ty])} \
            if conv is not None else {}
        if conv is not None:
            assert conv.d_bytes == 2 * self.d_len, (conv.d_bytes, self.d_len)

        def attn_fn(*, a_f: ObjectFifoHandle, x_f: ObjectFifoHandle, d_f: ObjectFifoHandle,
                    tl: ObjectFifoHandle | None = None, tr: ObjectFifoHandle | None = None, abegin: Kernel, anb: Kernel,
                    aq: Kernel, aq0: Kernel, aqpan: Kernel, akv: Kernel | None = None, aobj: Kernel, arec: Kernel,
                    aend: Kernel, aemit: Kernel, cobj: Kernel | None = None, cemit: Kernel | None = None,
                    akvr: Kernel | None = None, aring: Kernel | None = None, aebias: Kernel | None = None,
                    agate: Kernel | None = None, asoft: Kernel | None = None, ws: Buffer, pw: Buffer, col: int,
                    **placed: Buffer) -> None:
            # tl / tr: the chain's tokens from the west neighbour / to the east one (columns chain h .. chain h + chain
            # - 1): a column produces tr around its attention step (its partial stays in its workspace until the east
            # one merged it), consumes tl around its end (the merge of the west partial, pw). placed: buffers reached
            # through their addresses (``extra``)
            for _ in forever_():
                x = x_f.acquire(1)
                abegin(x, ws, col)
                x_f.release(1)
                for _ in range_(ws[i_a + A_NPS]):  # (a header's partial sums object)
                    x_f.acquire(1)
                    x_f.release(1)
                for _ in range_(ws[i_a + A_NNO]):  # (a main core's normed phase: as it consumes them)
                    a_f.acquire(1)
                    anb(ws)
                    for _ in range_(ws[i_a + A_NXN]):
                        x_f.acquire(1)
                        x_f.release(1)
                    a_f.release(1)
                for _ in range_(ws[i_a + A_NXSKIP]):
                    x_f.acquire(1)
                    x_f.release(1)
                for _ in range_(ws[i_a + A_NASKIP]):
                    a_f.acquire(1)
                    a_f.release(1)
                if self.states:
                    for _ in range_(ws[i_a + A_NXSKIP2]):
                        x_f.acquire(1)
                        x_f.release(1)
                    for _ in range_(ws[i_a + A_NASKIP2]):
                        a_f.acquire(1)
                        a_f.release(1)
                for _ in range_(ws[i_a + A_NQP]):  # (an attention step)
                    if tr is not None:
                        tr.acquire(1)
                    aq0(ws)  # (its first q object, from abegin)
                    for _ in range_(ws[i_a + A_NQ]):
                        x = x_f.acquire(1)
                        aq(x, ws)
                        x_f.release(1)
                    aqpan(ws)
                    if akv is not None:
                        for _ in range_(ws[i_a + A_NKV]):
                            x = x_f.acquire(1)
                            akv(x, ws, col // chain)
                            x_f.release(1)
                    if akvr is not None:
                        assert aring is not None
                        for _ in range_(ws[i_a + A_NRING]):  # (ink: the raw ring object, the raw K / V objects into it)
                            r = a_f.acquire(1)
                            for _ in range_(ws[i_a + A_NKVR]):
                                x = x_f.acquire(1)
                                akvr(x, ws, r)
                                x_f.release(1)
                            for _ in range_(ws[i_a + A_NRE]):  # (the step's raw rows out)
                                d = d_f.acquire(1)
                                aring(r, ws, d)
                                d_f.release(1)
                            a_f.release(1)
                    for _ in range_(ws[i_a + A_NOBJ]):
                        if aebias is not None:
                            for _ in range_(ws[i_a + A_NEX]):  # (ink: a cache group's E object, its bias table)
                                x = x_f.acquire(1)
                                aebias(x, ws)
                                x_f.release(1)
                        a = a_f.acquire(1)
                        aobj(a, ws)
                        for _ in range_(ws[i_a + A_NE]):  # (records to emit from it)
                            d = d_f.acquire(1)
                            arec(a, ws, d)
                            d_f.release(1)
                        a_f.release(1)
                        if asoft is not None:
                            for _ in range_(ws[i_a + A_NSF]):  # (a group's softmax: its V object arrives meanwhile)
                                asoft(ws)
                    if tl is not None:
                        tl.acquire(1)
                    aend(ws, pw)
                    if tl is not None:
                        tl.release(1)
                    if tr is not None:
                        tr.release(1)
                    if agate is not None:
                        for _ in range_(ws[i_a + A_NOG]):  # (a slot's gate object: its o)
                            x = x_f.acquire(1)
                            agate(x, ws)
                            x_f.release(1)
                    for _ in range_(ws[i_a + A_NE]):  # (o)
                        d = d_f.acquire(1)
                        aemit(ws, d)
                        d_f.release(1)
                if conv is not None:
                    assert cobj is not None and cemit is not None
                    for _ in range_(ws[i_a + A_NJOB]):  # (a conv step: the region's other objects, then its D objects)
                        for _ in range_(ws[i_a + A_NJX]):
                            x = x_f.acquire(1)
                            cobj(x, ws)
                            x_f.release(1)
                        for _ in range_(ws[i_a + A_NE]):
                            d = d_f.acquire(1)
                            cemit(ws, d)
                            d_f.release(1)

        aws = aws or [Buffer(aws_ty, name=f"{P}_aws{c}", initial_value=np.zeros(AW["size"] // 4, np.int32),
                             tile=Tile(c, row)) for c in range(COLS)]
        toks = {c: ObjectFifo(tok_ty, name=f"{P}_T{c}", depth=1) for c in range(COLS) if c % chain < chain - 1}
        workers, d_fifos = [], []
        for c in range(COLS):
            d = ObjectFifo(d_ty, name=f"{P}_D{c}", depth=2)
            d_fifos.append((c, d))
            j = c % chain
            west = {"tl": toks[c - 1].cons()} if j > 0 else {}
            east = {"tr": toks[c].prod()} if j < chain - 1 else {}
            # (by name, in this order: the order places the buffers)
            args: dict[str, object]
            args = {"a_f": s.a_l1[c].cons(depth=self.a_depth), "x_f": s.x_l1[c].cons(depth=1), "d_f": d.prod(), **west,
                    **east, "abegin": k_abegin, "anb": k_anb, "aq": k_aq, "aq0": k_aq0, "aqpan": k_aqpan, **k_akv,
                    "aobj": k_aobj, "arec": k_arec, "aend": k_aend, "aemit": k_aemit, **k_conv, **k_ink, **k_agate,
                    **k_asoft, "ws": aws[c], "pw": aws[c - 1] if j > 0 else aws[c]}
            args |= {f"placed{i}": b for i, b in enumerate((extra or {}).get(c, []))}
            args["col"] = c
            workers.append(named_worker(attn_fn, args, tile=Tile(c, row), stack_size=stack, while_true=False))
        return workers, d_fifos


def page_entries(p: str, conv: bool) -> dict[str, tuple[str, ...]]:
    """The attention cores' pages (``paging.link``'s ``pages``, page ids from 1 in this order): the query's preparation
    (without a conv job: and the chain's end), the attention over the cache, the conv job's."""
    return {"prep": (f"{p}_pgprep",), "main": (f"{p}_pgmain",), **({"conv": (f"{p}_pgconv",)} if conv else {})}


def page_calls(p: str, at: Attn) -> dict[str, tuple[str, ...]]:
    """The resident stubs' calls of the pages' entries (``paging.link``'s ``calls``): the chain's end (aend, aemit) in the
    page the core needs next, the main page's with a conv job, else the next layer's preparation's; Inkling's header (a
    long one: read in the page that the chain's end left) and raw ring's kernels in the preparation's, its E objects' in
    the main page; the gate objects' in the preparation's (they come after the chain's end)."""
    conv, ink = at.conv is not None, at.ink
    out: dict[str, tuple[str, ...]]
    out = {f"{p}_{k}": (f"{p}_pgprep",) for k in ("aq0", "aq", "aqpan", *(("abegin", "akvr", "aring") if ink else ("akv",)),
                                                   *(() if conv else ("aend", "aemit")), *(("agate",) if at.ogate else ()))}
    out |= {f"{p}_{k}": (f"{p}_pgmain",) for k in ("aobj", "arec", *(("aend", "aemit") if conv else ()),
                                                    *(("aebias",) if ink else ()), *(("asoft",) if at.ahead else ()))}
    return out | ({f"{p}_{k}": (f"{p}_pgconv",) for k in ("cobj", "cemit")} if conv else {})


# ----------------------------------------------------------------------
# Host side: the RoPE tables, the score constant
# ----------------------------------------------------------------------


def rope_tables(inv_freq: np.ndarray, positions: list[int] | range, rot: int) -> np.ndarray:
    """(SLOTS, 2 rot) fp32: per slot [cos | sin] of the rotated pairs' angles position inv_freq[i], i < rot (unused slots
    zero)."""
    out = np.zeros((SLOTS, 2 * rot), np.float32)
    for s, pos in enumerate(positions):
        th = pos * np.asarray(inv_freq)[:rot]
        out[s, :rot], out[s, rot:] = np.cos(th), np.sin(th)
    return out


def score_bits(c: float) -> tuple[int, int]:
    """The bf16 hi, lo bits of the score constant c log2(e) (scores q k c in log2 units)."""
    hi, lo = bf16_hilo(c / math.log(2))
    return bf16_bits(hi), bf16_bits(lo)
