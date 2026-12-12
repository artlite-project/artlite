"""QSA's gather (``decode.qsa``): in a step that selects, each attention core streams only the groups of 32 positions of
its range that hold a block one of the sub-step's slots selected, instead of the whole range with the other blocks
masked. The attention core and the main core do not change: the selection's units become consecutive virtual groups.

The sub-step's units: the groups 0 .. g with a selected block in a slot of the sub-step, and its group g (its causal
masks, its new records), read by pairs (``PAIRS``): a group's K and V objects hold two pairs of 16 positions each
(``attn256``: [pair 2][d-block][record 2][8][9 B]), and a group whose selected blocks all sit in one pair (a half group)
is read by that pair only: two half groups at most ``PAIR_GROUPS`` apart make one unit (the first's pair, then the
second's; its byte of a slot's row their nibbles), consecutive or not (a unit's place among the others changes no mask);
a half group left over is a unit of its own (both its pairs). Chain core k takes a quarter of the pairs, from pair
n k / 4 on (n pairs: a whole group's 2, a half group's 1; group g whole, the last unit of the last core): its range
lo .. hi - 1 of groups holds them. Where a quarter's entries would be more than ``R`` a round (``runs_cap``: what a
stream holds; counted as its runs of whole groups and half its half groups), or n < 8, each core takes its range of the
masked form instead (``attn256.AttnShape.bounds``). A core whose units by pairs would be more than R entries a round
reads its range's groups whole: the groups of it with a selected block, g where it holds it, at least one (a range
without any: its first group, fully masked); past R runs the smallest gaps merge (all gaps of the smallest size at once,
until at most R runs remain: the merged groups' masks are zero; a range of the masked form bounds what they add). The
quarters' time is the cores' longest stream: on llama.cpp's selections at 32K the largest core's units are 41.7 by pairs
against 64 groups whole and 89 in the masked form's ranges (the early groups' many selected blocks fall to core 0). Unit
i is virtual group G0 + i, G0 = the core's last selected group - (n - 1) (n units): the last unit sits at its own group
(the causal masks), the others below theirs (never "late"); a fully masked group adds exactly nothing to the softmax
(its scores -16384 against maxima from -8192 on), so whole groups give outputs bit-identical to the masked form's over
the same ranges (pairs regroup the positions and balanced ranges merge the cores' partials at other groups: within
rounding of it).

A gather phase after the select, on the helper of every column, takes per sub-step its F_ATT objects (a chain: one;
rounds: both) and its QSA objects (BM's rows of 2 slots from group 0 each), whose bits ``hgun`` (the units' page) turns
into the core's range and entries, then a last object (``hgth``, the gather's page: its command moved there by ``hgun``,
and back for the next sub-step), and puts out per sub-step, in this order:

- the F_ATT objects' first 32 words (``HDR_WORDS``) with M_NASKIP += 2 (n - (hi - lo)), M_G0 = G0, and (k = 0) M_GATT =
  G0 + n, drained over them in place (the host rewrites the words that change at every step);
- the compacted QSA rows: row s's byte (G0 & 3) + i is unit i's, ``ROW_BYTES`` a row of the sub-step's slots, drained
  into the attention's QSA object CM (rows ``attn256.QSA_ROW`` apart);
- the A control stream's blocks 1 .. (``STREAM_BYTES``) of the column's cache reads, into CTL past block 0.

The control stream runs on the A channel itself, each data entry a task of its own (``ENTRY_WORDS``): it writes data
BD D_i's words 0 .. 3 (length, address, packet header, its walk's d0) and 5 .. 7 (d2, the iteration, VALID: the last
entry releases shim lock ``LOCK_DONE`` by ``DONE`` in all), then pushes it. A run of whole groups (and group g, a tail)
is one linear task; a unit of two pairs a task of 2 repeats (K, then V, ``T`` on), each a walk of 576 words twice (a
pair) and then the second pair's ``D`` past the first (``walk``: its last 64 bytes, the object's pad, at 2 D on: within
the KV buffer's pad, ``PAIR_GROUPS``). Block 0 (``BLOCK0_WORDS``, the host's: written at load, pushed as a fill without
a packet header) writes the data BDs' word 4 (the walk's d1) and the block BDs ``B_BDS`` whole (B1: block 1,
``BLOCK_WORDS``), sets LOCK_DONE to 0 and pushes B1. Block j >= 1 (the builder's, at ``block_at(j)``, ``BLOCK_WORDS``
each, on B[j % 2]) holds 2 entries (the last block's second, where it has none: words that push nothing), then, not the
last, writes the next block's BD's first 3 words and pushes it: a block's tasks are at most 3 queued while it runs. The
channel's queue runs each block after the tasks the one before it queued, so a BD is rewritten only after its task;
the host polls LOCK_DONE (``DONE``) before its own later A pushes. Each control packet carries its stream header
(``CID``), routed from the shim's South 3 slot ``CTL_SLOT`` to its TileControl (``control_route``: the MoE route's
arbiter and msel, ``moe.route``).

A round's entries: its units' (a run of whole groups: head + 2 T x0, 2 T n bytes, a group's K and V objects; a unit of
two pairs: its first pair's K object's half on, ``walk``), then (k = 0) group g's objects,
then (the chain's last core) its tails (the ring's records of the sub-step's first and last positions); one chain over
both rounds of a sub-step (column c < 4 reads for c + 4 too). F_ATT's payload words from ``GW`` (bytes) hold what the
builder needs beyond the step's words (the host's, written at load): the layer's KV heads' and rings' addresses, the
sub-step's CTL address, the A packet words of a chain and of a round, the stream's constant words (``const_words``:
copied, smaller code than the builder's own immediates on the helper's page)."""

from .. import txn
from ..moe import route as MR
from ..operators.fused.ctrlpkt import parity, slot

D_BDS, B_BDS = (3, 12), (14, 15)  # the shim BDs of the data and of the blocks (idle in an attention layer)
LOCK_DONE = MR.LOCK_DONE  # shim lock: the chain's last entry is read (``DONE``: by each of its repeats)
DONE = 2
CID = MR.CID
CTL_SLOT = 2  # South 3's slot of the control packets (slots 0, 1: the A stream's AB_ID and AID packets)
SW_SOUTH3_SLOT0 = 0x3F250
PAIRS = True  # (tests, False: whole groups only, the gather bit-identical to the masked form over the same ranges)
PAIR_GROUPS = 127  # (the most groups from a unit's first pair to its second: its pad read 2 D on, within the KV pad)
PAIR_BYTES = 4608  # (a pair of a K or V object: [d-block 32][record 2][8 positions][9 B])
WALK = 576  # (a walk's d0 in words: half a pair)
ENTRY_WORDS = 14  # (an entry: BD words 0 .. 3, 5 .. 7, its push)
PER_BLOCK = 2
BLOCK0_WORDS, BLOCK0_LEN = 64, 36  # (block 0: its words; the builder's blocks from its end)
BLOCK_WORDS = PER_BLOCK * ENTRY_WORDS + 8  # (a block: its entries, then its end: the next block's BD and push)
BLOCKS = 40  # blocks after block 0 a stream holds
ENTRIES = PER_BLOCK * BLOCKS  # data entries of a stream at most
STREAM_BYTES = 4 * BLOCK_WORDS * BLOCKS  # (the builder's: whole C objects)
CTL_BYTES = 4 * BLOCK0_WORDS + STREAM_BYTES  # (a stream with its block 0)
HDR_WORDS = 32
BALANCE = True  # (tests, False: each chain core its range of the masked form, the gather bit-identical to that form)
GW = 3072  # (bytes of F_ATT's payload: the gather's words, past the norms' weights and the slots' rotations)
# the gather's words (int32: 2 per address; packets: of a chain, of a round; ``PAIRS``), then the stream's constant
# words
# (``const_words``: per data BD an entry's words, the second's where a last block has none, a block's end: its next
# block on B0, on B1)
GW_HEAD, GW_RING, GW_CTL, GW_PKT, GW_KH, GW_K, GW_PAIRS = 0, 4, 8, 10, 12, 13, 14
GW_ENTRY = 15
GW_NULL = GW_ENTRY + PER_BLOCK * ENTRY_WORDS
GW_NEXT = GW_NULL + ENTRY_WORDS
GW_WORDS = GW_NEXT + 2 * 8
W3_WALK, W6_KV = WALK << 20, 1 << 20  # (a unit of two pairs: its walk's d0; its iteration: 2 of T bytes (+ T / 4 - 1))
REL_DONE = txn.shim_lock_bits(release=(LOCK_DONE, 1)) & ~(0x7F << 18)  # (word 7: LOCK_DONE, the value from bit 18)
ONE = 2 << 20 | 1 << 31  # (a control header of 3 words ^ ONE: of 1, its parity kept)
assert STREAM_BYTES % 128 == 0 and len(D_BDS) == PER_BLOCK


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


def walk(d: int, T: int) -> tuple[int, int]:
    """A unit of two pairs' BD words 5 and 6 (its first pair at its address, its second d bytes on, objects of T
    bytes): d2 = d, the iteration's step T (the V objects')."""
    return txn.BD_AXCACHE | (d // 4 - 1), W6_KV | (T // 4 - 1)


def const_words() -> list[int]:
    """The stream's constant words the builder copies (``GW_ENTRY`` ..: the module docstring's blocks; an entry's,
    linear: length, address and packet bits to come, its push repeat 1; a block's end: the next block's address to
    come; the last block's, ``last_end``)."""
    sh, push = parity(CID), _ctl(txn.QUEUE[txn.MM2S][0], 1)
    out = []
    for b in D_BDS:
        out += [sh, _ctl(bd_reg(b), 4), 0, 0, 0, 0, sh, _ctl(bd_reg(b, 5), 3), txn.BD_AXCACHE, 0, txn.BD_VALID,
                sh, push, b]
    b = D_BDS[-1]
    out += [sh, _ctl(bd_reg(b), 4), 0, 0, 0, 0, sh, _ctl(bd_reg(b, 5), 3), 0, 0, 0, sh, _ctl(bd_reg(b), 1), 0]
    out += [w for b in B_BDS for w in (sh, _ctl(bd_reg(b), 3), BLOCK_WORDS, 0, 0, sh, push, b)]
    assert len(out) == GW_WORDS - GW_ENTRY
    return out


def last_end(end: list[int]) -> list[int]:
    """The last block's end from a block's end (``const_words``: its next block's BD, done since the block before
    this one): that BD's words 0 .. 2 and then 0 zero, nothing pushed."""
    return [*end[:2], 0, 0, 0, end[5], end[1] ^ ONE, 0]


def kernel_consts() -> dict[str, object]:
    """The builder's constants (``design.qsa.cc.jinja``'s ``hgun``, ``hgth``): the stream's sizes, the gather's words'
    places, the pairs' walk."""
    return {"BLOCK0": BLOCK0_WORDS, "BLOCK": BLOCK_WORDS, "BLOCKS": BLOCKS, "ENTRIES": ENTRIES, "HDR": HDR_WORDS,
            "GW": GW // 4, "GW_UNITS": -(-GW_WORDS // 16), "HEAD": GW_HEAD, "RING": GW_RING, "CTL": GW_CTL,
            "PKT": GW_PKT, "KH": GW_KH, "K": GW_K, "PAIRS": GW_PAIRS, "ENTRY": GW_ENTRY, "NULL": GW_NULL,
            "NEXT": GW_NEXT, "EW": ENTRY_WORDS, "PAIR_GROUPS": PAIR_GROUPS, "PAIR": PAIR_BYTES, "W3": W3_WALK,
            "W6": W6_KV, "REL": REL_DONE, "DONE": DONE, "ONE": ONE}


def block0(base: int) -> list[int]:
    """Block 0 (``BLOCK0_LEN`` words) of a stream at device address base (module docstring)."""
    sh, w4, w5 = parity(CID), txn.BD_BURST_512B, txn.BD_AXCACHE

    def whole(bd: int, w: list[int]) -> list[int]:
        return [sh, _ctl(bd_reg(bd), 4), *w[:4], sh, _ctl(bd_reg(bd, 4), 4), *w[4:]]

    out: list[int] = []
    for bd in D_BDS:  # (the walk's d1: 2 halves of a pair)
        out += [sh, _ctl(bd_reg(bd, 4), 1), w4 | 2 << 20 | (WALK - 1)]
    a1 = base + block_at(1)
    out += whole(B_BDS[0], [0, 0, 0, 0, w4, w5, 0, txn.BD_VALID])
    out += whole(B_BDS[1], [BLOCK_WORDS, a1 & 0xFFFFFFFF, a1 >> 32, 0, w4, w5, 0, txn.BD_VALID])
    out += [sh, _ctl(txn.SHIM_LOCK0 + 16 * LOCK_DONE, 1), 0]
    out += [sh, _ctl(txn.QUEUE[txn.MM2S][0], 1), B_BDS[1]]
    assert len(out) == BLOCK0_LEN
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
