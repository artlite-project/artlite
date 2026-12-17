"""QSA's gather (``decode.qsa``): in a step that selects, each attention core streams only the groups of 32 positions of
its range that hold a block one of the sub-step's slots selected, instead of the whole range with the other blocks
masked. The attention core and the main core do not change: the selection's units become consecutive virtual groups.

A chain core's range is the masked form's (``attn256.AttnShape.bounds``); its units are the groups of the range with a
selected block in a slot of the sub-step and the sub-step's group g where the range holds it, at least one (a range
without any: its first group, fully masked). A run of consecutive units is one entry of its stream; past ``R`` runs a
round (``runs_cap``: what a stream holds) the smallest gaps merge (all gaps of the smallest size at once, until at most
R runs remain: the merged groups' masks are zero). On llama.cpp's selections at 32K the largest core streams 89 groups
of its 256 (the early groups' many selected blocks fall to core 0). Unit i is virtual group G0 + i, G0 = the core's
last selected group - (n - 1) (n units): the last unit sits at its own group (the causal masks), the others below
theirs (never "late"). A fully masked group adds exactly nothing to the softmax (its scores -16384 against maxima from
-8192 on), so the outputs are bit-identical to the masked form's, and a step of S slots gives the numbers of S steps of
one: a group that another slot of the sub-step selected is fully masked for this one. (Units that depended on the
other slots' selections beyond that would change the numbers: two half groups in one virtual group regroup the softmax's
positions, chain ranges balanced over the sub-step's selected groups merge the cores' partials at other groups.)

A gather phase after the select, on the helper of every column, takes per sub-step its F_ATT objects (a chain: one;
rounds: both) and its QSA objects (BM's rows of 2 slots from group 0 each), whose bits ``hgun`` (the units' page) turns
into the core's runs, then a last object (``hgth``, the gather's page: its command moved there by ``hgun``,
and back for the next sub-step), and puts out per sub-step, in this order:

- the F_ATT objects' first 32 words (``HDR_WORDS``) with M_NASKIP += 2 (n - (hi - lo)), M_G0 = G0, and (k = 0) M_GATT =
  G0 + n, drained over them in place (the host rewrites the words that change at every step);
- the compacted QSA rows: row s's byte (G0 & 3) + i is unit i's, ``ROW_BYTES`` a row of the sub-step's slots, drained
  into the attention's QSA object CM (rows ``attn256.QSA_ROW`` apart);
- the A control stream's blocks 1 .. (``STREAM_BYTES``) of the column's cache reads, into CTL past block 0.

The control stream runs on the A channel itself, each data entry a linear task of its own (``ENTRY_WORDS``): it writes
data BD D_i's words 0 .. 3 (length, address, packet header, a linear walk) and 5 .. 7 (VALID: the last entry releases
shim lock ``LOCK_DONE`` by ``DONE``), then pushes it. Block 0 (``BLOCK0_WORDS``, the host's: written at load, pushed as
a fill without a packet header) writes the data BDs' word 4 (the burst length) and the block BDs ``B_BDS`` whole (B1:
block 1, ``BLOCK_WORDS``), sets LOCK_DONE to 0 and pushes B1. Block j >= 1 (the builder's, at ``block_at(j)``,
``BLOCK_WORDS`` each, on B[j % 2]) holds 2 entries (the last block's second, where it has none: words that push
nothing), then, not the last, writes the next block's BD's first 3 words and pushes it: a block's tasks are at most 3
queued while it runs. The channel's queue runs each block after the tasks the one before it queued, so a BD is
rewritten only after its task; the host polls LOCK_DONE (``DONE``) before its own later A pushes. Each control packet
carries its stream header (``CID``), routed from the shim's South 3 slot ``CTL_SLOT`` to its TileControl
(``control_route``: the MoE route's arbiter and msel, ``moe.route``).

A round's entries: its runs' (head + 2 T x0, 2 T n bytes: the groups' K and V objects), then (k = 0) group g's objects,
then (the chain's last core) its tails (the ring's records of the sub-step's first and last positions); one chain over
both rounds of a sub-step (column c < 4 reads for c + 4 too). F_ATT's payload words from ``GW`` (bytes) hold what the
builder needs beyond the step's words (the host's, written at load): the layer's KV heads' and rings' addresses, the
sub-step's CTL address, the A packet words of a chain and of a round, the chain's KV head, the stream's constant words
(``const_words``: copied, smaller code than the builder's own immediates on the helper's page).

A sub-step past ``attn256.SEG`` + NPH - 1 groups comes in pieces (``attn256.AttnShape.pieces``: one per segment of SEG
groups, a chain core's range in each, the last one's from its F_ATT words, the others' from the gather's words ``BL``,
``BH`` past the segment's first group s0), each with units, rows and entries of its own, and the gather phase takes
per piece its QSA objects (BM's rows from group s0 on) and a last object. Its outputs, per piece: the F_ATT objects'
words at the last (M_NASKIP the total of the A objects, the pieces' objects among them; M_G0 piece 0's, M_GATT NO_END,
M_PE piece 0's A objects); a piece past the first its object's words (M_PE its A objects, NO_END for the last; M_G0,
M_GATT, M_GJ) into its object PO (``GW_PO`` + (z - 1) T, the attention's ``aobj`` reads it on A); its rows, piece 0's
into CM, the others' into their objects from ``attn256.PIECE_ROWS`` on; its stream's blocks from ``block_at(1, z)``. One
stream runs the sub-step's pieces in order: a piece's last block pushes the next piece's first, a piece's entries end
with the next piece's object, and only the last piece's last entry releases LOCK_DONE. ``GW_DENSE`` (the tests' masked
form of a sub-step of pieces, ``qsa.GATHER`` off): every group of a core's range a unit."""

from .. import txn
from ..moe import route as MR
from ..operators.fused.ctrlpkt import parity, slot

D_BDS, B_BDS = (3, 12), (14, 15)  # the shim BDs of the data and of the blocks (idle in an attention layer)
LOCK_DONE = MR.LOCK_DONE  # shim lock: the chain's last entry is read (by ``DONE``)
DONE = 2
CID = MR.CID
CTL_SLOT = 2  # South 3's slot of the control packets (slots 0, 1: the A stream's AB_ID and AID packets)
SW_SOUTH3_SLOT0 = 0x3F250
ENTRY_WORDS = 14  # (an entry: BD words 0 .. 3, 5 .. 7, its push)
PER_BLOCK = 2
BLOCK0_WORDS, BLOCK0_LEN = 64, 36  # (block 0: its words; the builder's blocks from its end)
BLOCK_WORDS = PER_BLOCK * ENTRY_WORDS + 8  # (a block: its entries, then its end: the next block's BD and push)
BLOCKS = 40  # blocks after block 0 a stream holds
ENTRIES = PER_BLOCK * BLOCKS  # data entries of a stream at most
STREAM_BYTES = 4 * BLOCK_WORDS * BLOCKS  # (the builder's: whole C objects)
HDR_WORDS = 32
GW = 3072  # (bytes of F_ATT's payload: the gather's words, past the norms' weights and the slots' rotations)
# the gather's words (int32: 2 per address; packets: of a chain, of a round; the chain's KV head; pieces: the sub-step's
# pieces' objects, the chain core's range in a segment ``BL`` .. ``BH``; the dense flag), then the stream's constant
# words (``const_words``: per data BD an entry's words, the second's where a last block has none, a block's end: its
# next block on B0, on B1)
GW_HEAD, GW_RING, GW_CTL, GW_PKT, GW_KH, GW_PO, GW_BL, GW_BH, GW_DENSE = 0, 4, 8, 10, 12, 13, 15, 16, 17
GW_ENTRY = 18
GW_NULL = GW_ENTRY + PER_BLOCK * ENTRY_WORDS
GW_NEXT = GW_NULL + ENTRY_WORDS
GW_WORDS = GW_NEXT + 2 * 8
REL_DONE = txn.shim_lock_bits(release=(LOCK_DONE, DONE))  # (the last entry's word 7)
ONE = 2 << 20 | 1 << 31  # (a control header of 3 words ^ ONE: of 1, its parity kept)
assert STREAM_BYTES % 128 == 0 and len(D_BDS) == PER_BLOCK


def block_at(j: int, z: int = 0) -> int:
    """Byte offset of block j of piece z in a stream (with its block 0)."""
    return 0 if j == 0 else 4 * BLOCK0_WORDS + STREAM_BYTES * z + 4 * BLOCK_WORDS * (j - 1)


def ctl_bytes(pieces: int) -> int:
    """A stream's bytes with its block 0, of a sub-step of ``pieces`` pieces at most."""
    return 4 * BLOCK0_WORDS + STREAM_BYTES * pieces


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
    places."""
    return {"BLOCK0": BLOCK0_WORDS, "BLOCK": BLOCK_WORDS, "BLOCKS": BLOCKS, "ENTRIES": ENTRIES, "HDR": HDR_WORDS,
            "GW": GW // 4, "GW_UNITS": -(-GW_WORDS // 16), "HEAD": GW_HEAD, "RING": GW_RING, "CTL": GW_CTL,
            "PKT": GW_PKT, "KH": GW_KH, "PO": GW_PO, "BL": GW_BL, "BH": GW_BH, "DENSE": GW_DENSE, "ENTRY": GW_ENTRY,
            "NULL": GW_NULL, "NEXT": GW_NEXT, "EW": ENTRY_WORDS, "REL": REL_DONE, "ONE": ONE}


def block0(base: int) -> list[int]:
    """Block 0 (``BLOCK0_LEN`` words) of a stream at device address base (module docstring)."""
    sh, w4, w5 = parity(CID), txn.BD_BURST_512B, txn.BD_AXCACHE

    def whole(bd: int, w: list[int]) -> list[int]:
        return [sh, _ctl(bd_reg(bd), 4), *w[:4], sh, _ctl(bd_reg(bd, 4), 4), *w[4:]]

    out: list[int] = []
    for bd in D_BDS:  # (word 4: the burst length)
        out += [sh, _ctl(bd_reg(bd, 4), 1), w4]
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
