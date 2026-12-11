"""QSA's gather (``decode.qsa``): in a step that selects, each attention core streams only the groups of 32 positions of
its range that hold a block one of the sub-step's slots selected, instead of the whole range with the other blocks
masked. The attention core and the main core do not change: the selection's units become consecutive virtual groups.

The sub-step's units: the groups 0 .. g with a selected block in a slot of the sub-step, and its group g (its causal
masks, its new records). Chain core k takes a quarter of them, from unit n k / 4 on (n units): its range lo .. hi - 1
holds them. Where a quarter would have more than ``R`` runs of consecutive units a round (``runs_cap``: what a stream
holds), or n < 4, each core takes its range of the masked form instead (``attn256.AttnShape.bounds``): the groups of it
with a selected block, g where it holds it, at least one (a range without any: its first group, fully masked); past R
runs the smallest gaps merge (all gaps of the smallest size at once, until at most R runs remain: the merged groups'
masks are zero; a range of the masked form bounds what they add). The quarters' time is the cores' longest stream: on
llama.cpp's selections at 32K the largest core's units are 64 against 89 in the masked form's ranges (the early
groups' many selected blocks fall to core 0). Unit i is virtual group G0 + i, G0 = the last unit's - (n - 1): the last
unit sits at its own group (the causal masks), the others below it (never "late"); a fully masked group adds exactly
nothing to the softmax (its scores -16384 against maxima from -8192 on), so the outputs are bit-identical to the masked
form's over the same ranges (balanced ranges merge the cores' partials at other groups: within rounding of it).

A gather phase after the select, on the helper of every column, takes per sub-step its F_ATT objects (a chain: one;
rounds: both) and its QSA objects (BM's rows of 2 slots from group 0 each), whose bits ``hgun`` (on the pooled key's
page) turns into the core's range of units, then a last object (``hgth``, the gather's page: its command moved there by
``hgun``, and back for the next sub-step), and puts out per sub-step, in this order:

- the F_ATT objects' first 32 words (``HDR_WORDS``) with M_NASKIP += 2 (n - (hi - lo)), M_G0 = G0, and (k = 0) M_GATT =
  G0 + n, drained over them in place (the host rewrites the words that change at every step);
- the compacted QSA rows: row s's byte (G0 & 3) + i is unit i's, ``ROW_BYTES`` a row of the sub-step's slots, drained
  into the attention's QSA object CM (rows ``attn256.QSA_ROW`` apart);
- the A control stream's blocks 1 .. (``STREAM_BYTES``) of the column's cache reads, into CTL past block 0.

The control stream runs on the A channel itself. Block 0 (``BLOCK0_WORDS``, the host's: written at load, pushed as a
fill without a packet header) writes the data BDs ``D_BDS`` whole (chained D0 -> D1 -> D2) and the block BDs ``B_BDS``
whole (B1: block 1, ``BLOCK_WORDS``), and pushes B1. Block j >= 1 (the builder's, at ``block_at(j)``, ``BLOCK_WORDS``
each, on B[j % 2]) writes the first 4 words (length, address, packet header) of the 3 data BDs (past its entries: zero),
then, not the last, pushes D0 (the chain of its 3 entries), writes the next block's BD's first 4 words and pushes it;
the last cuts the chain at its last entry, whose BD's words 4 .. 7 release shim lock ``LOCK_DONE`` when its read is
done, writes LOCK_DONE 0 (the block's length) and pushes D0. The channel's queue runs each block after the tasks the one
before it queued, so a BD is rewritten only after its task; the host polls LOCK_DONE before its own later A pushes.
Each control packet carries its stream header (``CID``), routed from the shim's South 3 slot ``CTL_SLOT`` to its
TileControl (``control_route``: the MoE route's arbiter and msel, ``moe.route``).

A round's entries: its runs (head + 2 T x0, 2 T n bytes: a group's K and V objects), then (k = 0) group g's objects,
then (the chain's last core) its tails (the ring's records of the sub-step's first and last positions); one chain over
both rounds of a sub-step (column c < 4 reads for c + 4 too). F_ATT's payload words from ``GW`` (bytes) hold what the
builder needs beyond the step's words (the host's, written at load): the layer's KV heads' and rings' addresses, the
sub-step's CTL address, the A packet words of a chain and of a round, the stream's constant words (``const_words``:
copied, smaller code than the builder's own immediates on the helper's page)."""

from .. import txn
from ..moe import route as MR
from ..operators.fused.ctrlpkt import parity, slot

D_BDS, B_BDS = (3, 12, 13), (14, 15)  # the shim BDs of the data and of the blocks (idle in an attention layer)
LOCK_DONE = MR.LOCK_DONE  # shim lock: the chain's last entry is read
CID = MR.CID
CTL_SLOT = 2  # South 3's slot of the control packets (slots 0, 1: the A stream's AB_ID and AID packets)
SW_SOUTH3_SLOT0 = 0x3F250
BLOCK0_WORDS = 64  # (block 0: 63 words used; the builder's blocks from its end)
BLOCK_WORDS = 30  # (a block: 3 entries of 6 words, 12 words of its end)
BLOCKS = 32  # blocks after block 0 a stream holds
ENTRIES = 3 * BLOCKS  # data entries of a stream at most
STREAM_BYTES = 4 * BLOCK_WORDS * BLOCKS  # (the builder's: whole C objects)
CTL_BYTES = 4 * BLOCK0_WORDS + STREAM_BYTES  # (a stream with its block 0)
HDR_WORDS = 32
BALANCE = True  # (tests, False: each chain core its range of the masked form, the gather bit-identical to that form)
GW = 3072  # (bytes of F_ATT's payload: the gather's words, past the norms' weights and the slots' rotations)
# the gather's words (int32: 2 per address; packets: of a chain, of a round), then the stream's constant words
# (``const_words``: a control packet's stream header, the data BDs' first and last 4 words' control headers, a block's
# end: not the last (its next block on B0, on B1), the last)
GW_HEAD, GW_RING, GW_CTL, GW_PKT, GW_KH, GW_K = 0, 4, 8, 10, 12, 13
GW_SH, GW_CD, GW_CDHI, GW_NEXT, GW_LAST = 14, 15, 18, 21, 45
GW_WORDS = 57
assert STREAM_BYTES % 128 == 0


def block_at(j: int) -> int:
    """Byte offset of block j in a stream (with its block 0)."""
    return 0 if j == 0 else 4 * BLOCK0_WORDS + 4 * BLOCK_WORDS * (j - 1)


def runs_cap(rounds: int) -> int:
    """Runs a round at most (its entries past the runs: group g's, two tails)."""
    return ENTRIES // rounds - 2


def row_bytes(max_groups: int) -> int:
    """Bytes of a compacted QSA row the gather puts out: a chain core's range of ``max_groups`` groups at most, from
    its first group's 4-aligned byte on, in whole C objects."""
    return -(-(max_groups + 3) // 128) * 128


def _ctl(reg: int, n: int) -> int:
    """The control header of a write of n words at a shim register."""
    return parity(((n - 1) << 20) | (reg & 0xFFFFF))


def bd_reg(bd: int, word: int = 0) -> int:
    return txn.SHIM_BD0 + txn.BD_BYTES * bd + 4 * word


def const_words() -> list[int]:
    """The stream's constant words the builder copies (``GW_SH`` ..: the module docstring's blocks; a block's end: its
    next block's address, the last's BD control header zero)."""
    sh, push = parity(CID), _ctl(txn.QUEUE[txn.MM2S][0], 1)
    nxt = [[sh, push, D_BDS[0], sh, _ctl(bd_reg(b), 4), BLOCK_WORDS, 0, 0, 0, sh, push, b] for b in B_BDS]
    last = [sh, 0, txn.BD_BURST_512B, txn.BD_AXCACHE, 0, txn.BD_VALID | txn.shim_lock_bits(release=(LOCK_DONE, 1)),
            sh, _ctl(txn.SHIM_LOCK0 + 16 * LOCK_DONE, 1), 0, sh, push, D_BDS[0]]
    out = [sh, *(_ctl(bd_reg(b), 4) for b in D_BDS), *(_ctl(bd_reg(b, 4), 4) for b in D_BDS), *nxt[0], *nxt[1], *last]
    assert len(out) == GW_WORDS - GW_SH and len(nxt[0]) == BLOCK_WORDS - 18
    return out


def kernel_consts() -> dict[str, object]:
    """The builder's constants (``design.cc.jinja``'s ``hgth``): the stream's sizes, the gather's words' places."""
    return {"BLOCK0": BLOCK0_WORDS, "BLOCK": BLOCK_WORDS, "BLOCKS": BLOCKS, "ENTRIES": ENTRIES, "HDR": HDR_WORDS,
            "GW": GW // 4, "GW_UNITS": -(-GW_WORDS // 16), "HEAD": GW_HEAD, "RING": GW_RING, "CTL": GW_CTL,
            "PKT": GW_PKT, "KH": GW_KH, "K": GW_K, "SH": GW_SH, "CD": GW_CD, "CDHI": GW_CDHI, "NEXT": GW_NEXT, "LAST": GW_LAST}


def block0(base: int) -> list[int]:
    """Block 0 (``BLOCK0_WORDS`` - 1 words) of a stream at device address base (module docstring)."""
    sh, w4, w5 = parity(CID), txn.BD_BURST_512B, txn.BD_AXCACHE

    def whole(bd: int, w: list[int]) -> list[int]:
        return [sh, _ctl(bd_reg(bd), 4), *w[:4], sh, _ctl(bd_reg(bd, 4), 4), *w[4:]]

    out: list[int] = []
    for i, bd in enumerate(D_BDS):
        out += whole(bd, [0, 0, 0, 0, w4, w5, 0, txn.BD_VALID | (txn.BD_USE_NEXT | D_BDS[i + 1] << 27 if i < 2 else 0)])
    a1 = base + block_at(1)
    out += whole(B_BDS[0], [0, 0, 0, 0, w4, w5, 0, txn.BD_VALID])
    out += whole(B_BDS[1], [BLOCK_WORDS, a1 & 0xFFFFFFFF, a1 >> 32, 0, w4, w5, 0, txn.BD_VALID])
    out += [sh, _ctl(txn.QUEUE[txn.MM2S][0], 1), B_BDS[1]]
    assert len(out) == BLOCK0_WORDS - 1
    return out


def control_route(t: txn.Txn, col: int) -> None:
    """Route column col's control packets on its shim's MM2S0 (A) to its TileControl (``moe.route.control_route``'s
    arbiter and msel; that function's master write is the same)."""
    t.write32(txn.tile_address(col, 0, SW_SOUTH3_SLOT0 + 4 * CTL_SLOT), slot(CID, MR.CTL_ARB) | MR.CTL_MSEL << 4)
    t.write32(txn.tile_address(col, 0, MR.SW_MASTER_TILE_CTRL), 1 << 31 | 1 << 30 | 1 << (3 + MR.CTL_MSEL) | MR.CTL_ARB)


def check_route(values: dict[int, int], cols: range) -> None:
    """The configuration (``cdo.values``) leaves South 3's slot ``CTL_SLOT`` to ``control_route``."""
    for c in cols:
        reg = SW_SOUTH3_SLOT0 + 4 * CTL_SLOT
        assert txn.tile_address(c, 0, reg) not in values, f"column {c}: the configuration writes {reg:#x}"
