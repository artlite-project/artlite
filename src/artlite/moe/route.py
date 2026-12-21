"""An MoE layer's routing on the decode overlay's cores (``decode.design``'s "MoE": the helper core of every column runs
it on the route object), model-independent: E experts, the top K of each token slot, their weights renormalized over the
K (llama.cpp's ``build_moe_ffn``: the tests' ``moe/ref.py``) by the model's gating: softmax (qwen35moe), or sigmoid
(flint: llama.cpp's ``expert_gating_func`` 2, the weights' sum clamped at 2^-14).

Per slot the core takes the K largest logits (fp32, compared as ordered integer keys of their bits: ties go to the
lower id; sigmoid is monotonic, so the K are the same) and their weights w = e^(l - l_max) / sum over the K, or
sigmoid(l) / sum over the K (fp32 to ~2^-16: ``kmath.exp2``, ``kmath.recip``). The union U of the slots' experts (by id) is dealt over the COLS columns (``deal``): U[i] whole to
column i % COLS for i < COLS nw (nw = |U| // COLS), the remaining r experts' 2 r halves j = 2 t + h to column j % COLS;
so every column gets ceil(2 |U| / COLS) halves at most, in at most nw + 2 runs (items: ``max_items``), the same deal on
every core. An item's weight in a slot: its expert's weight in the slot's top K, else 0.

Column c's items become control packets (``packet_words``): each writes a whole shim BD (``EXPERT_BDS`` in turn: the
item's halves as one run of the image, half k at M_RBASE + k M_RSTR, chained to the next item's BD), then one push on
MM2S0 (the A stream) and a last write of shim lock ``LOCK_DONE`` (the transaction waits for it before its own later A
pushes, which would otherwise overtake the array's). Only the length and address words are computed; the other words
are constants of this source. The core emits the packets, then the expert object's metadata (``decode.design``
M_NITEM, M_ITEM: the items and their weights; M_NT their A objects, M_NTH those of its chain head's: ``render``'s
a_chain), as ``RBUF_OBJECTS`` C objects: the transaction drains them (the drain releases ``LOCK_CP``), streams the
packets back into the shim's own TileControl (the control task acquires ``LOCK_CP``) and later the expert object from
DDR into the X stream.

A design of 8 slots: the slots' logits come as two route objects (slots 0 .. 3, then 4 .. 7: ``M_RHALF``; the second
one, or a step's only one, routes) and a column has up to ``max_items`` 10 items (|U| <= 64: nw <= 8 whole experts and
2 halves), the items past the expert object's metadata (the payload's first words, then the templates). They run as two
chains on the same BDs, items 0 .. 4 and 5 .. 9: two control tasks (``TASK2_AT``), the first after the routing's drain,
the second after the expert object. The first chain's last BD releases shim lock ``LOCK_CH``, which the second task
acquires: it rewrites the BDs once the first chain has read its last item. ``LOCK_DONE`` goes with the last push (the
first task's where the column has one chain); the packets that a column of one chain does not need write ``LOCK_CP`` (0
then: its task took it).
"""

import numpy as np

from .. import _native, txn
from ..operators import templating
from ..operators.fused.ctrlpkt import parity, slot

EXPERT_BDS = (3, 12, 13, 14, 15)  # the shim BDs of a column's items (A: 0 .. 2, the GDN cores' D stream: 12 .. 15, idle
# during the FFN)
MAX_ITEMS = len(EXPERT_BDS)  # a chain's items (a design of 4 slots: a column's)
# shim locks: the packets are in DDR; the array's last packet is through; (8 slots) the first chain is read
LOCK_CP, LOCK_DONE, LOCK_CH = 0, 1, 2
CID = 9  # the control packets' stream id (on the X stream's packet-switched channel, routed to the shim's TileControl)
PACKET_WORDS = 12 * MAX_ITEMS + 3 + 3  # a control task (per BD two 4-word writes, the push, the lock write; each with 2
# header words)
TASK2_AT = 80  # (8 slots) the second control task's first word
RBUF_OBJECTS = 5  # C objects of the routing: the packets (3 of 32 words), the expert object's metadata (2)
RBUF_META = 96  # the metadata's first word in them
# the expert object's plan (the main core's workspace): its metadata, the gate / up and down templates, the
# sub-phases, a sub-phase's metadata
PLAN_SUBS, PLAN_META, PLAN_WORDS = 192, 208, 272
UNIT_KINDS = 2  # (``units``) the templates' kinds (an expert's units of two shapes: Inkling's 512 and 128 channels)


def max_items(slots: int) -> int:
    """A column's items at most in a design of ``slots`` (module docstring)."""
    return 2 * MAX_ITEMS if slots == 8 else MAX_ITEMS


def rbuf_objects(slots: int) -> int:
    """The routing's C objects: the packets (8 slots: two control tasks, 5 objects), the expert object's metadata (8
    slots: and its items, 5 objects)."""
    return 2 * RBUF_OBJECTS if slots == 8 else RBUF_OBJECTS


def rbuf_meta(slots: int) -> int:
    """The expert object's first word in the routing's objects (the packets' end)."""
    return 160 if slots == 8 else RBUF_META


def item_words(slots: int) -> int:
    """An item's words: e | h0 << 8 | h1 << 9, its weight in each slot."""
    return 1 + slots


def plan_layout(units: int, slots: int = 4) -> tuple[int, int, int]:
    """(PLAN_SUBS, PLAN_META, PLAN_WORDS) of an expert object's plan: halves (units 0), or units (``render``): its
    metadata, a gate / up and a down template per kind, the units' kinds (16 words), then up to 32 sub-phases; a design
    of 8 slots: its metadata, its items (96 words), the templates, up to 48 sub-phases."""
    if slots == 8:
        assert not units
        return 288, 336, 400
    if not units:
        return PLAN_SUBS, PLAN_META, PLAN_WORDS
    subs = 64 * (1 + 2 * UNIT_KINDS) + 16
    return subs, subs + 32, subs + 32 + 64


# (LES) The expert object's metadata word M_LES (``protocol.M_LES``: at word 63) is the pass: 0 the whole layer's
# experts (the single-pass path), 1 the resident pass, 2 the missing pass (``moe.steps``: the host splits the routing's
# items into the two passes and writes each pass's metadata and packets into its own region, ``moe.pool``). The two
# passes' metadata objects are the same layout as the routing's expert object: metadata (64 words), items (96 words, a
# design of 8 slots: 25 of a design of 4, inside the metadata), templates (2 META words). The missing pass's object is
# its own region (``moe.steps``' ``les``: XB bytes a column), its metadata at its start and its packets past its
# templates.
LES_OFF = 63  # (M_LES's word in an expert object's metadata)
META_WORDS = 64  # (protocol.META)


def item_at(slots: int) -> int:
    """The items' first word in an expert object's metadata: the payload's first for a design of 8 slots, M_ITEM
    (25) inside the metadata for one of 4."""
    return META_WORDS if slots == 8 else 25


def tpl_at(slots: int) -> int:
    """The gate / up and down templates' first word: after the items (a design of 8 slots), else after the metadata."""
    return META_WORDS + 96 if slots == 8 else META_WORDS


def les_meta_words(slots: int) -> int:
    """A LES pass's metadata and items: the words from an expert object's start up to its templates."""
    return tpl_at(slots)


def les_pk_word(slots: int) -> int:
    """The missing pass's packets' first word in its column's LES region: past the metadata, items and templates."""
    return tpl_at(slots) + 2 * META_WORDS


def les_pk_len(slots: int) -> int:
    """A pass's packets' words (``packet_words``): a design of 8 slots' two tasks, else one."""
    return TASK2_AT + PACKET_WORDS if slots == 8 else PACKET_WORDS


def les_mark(slots: int) -> int:
    """The resident pass's marker drain's byte offset in a column's LES region: past its packets."""
    return -(-(4 * (les_pk_word(slots) + les_pk_len(slots) + 8)) // 64) * 64


# the control packets' route on a shim's MM2S1 (stream-switch slave South 7; aiecc: slot 0, the X objects' id -> a low
# arbiter -> North, the packet flows through the shim's switch on arbiters from 0 up, msels from 0 up; its control-packet
# overlay: arbiter 5): slot 1 (CID) -> arbiter 4, msel 3 -> master Tile_Ctrl, packet mode, the header kept (AM029 PL_MODULE
# Stream_Switch_*). A flow may share the arbiter (the shared A streams of a decode design's rounds take up to 5 arbiters in a
# switch they pass), not its msel: the arbiter sends a packet of msel m to every master that enables m.
SW_SOUTH7_SLOT1, SW_MASTER_TILE_CTRL, CTL_ARB, CTL_MSEL = 0x3F294, 0x3F000, 4, 3
SW_SLOTS = range(0x3F200, 0x3F400, 4)  # (the slave ports' slots)


def control_route(t: txn.Txn, col: int) -> None:
    """Route column col's control packets on its shim's MM2S1 to its TileControl (two writes; ``check_route``)."""
    t.write32(txn.tile_address(col, 0, SW_SOUTH7_SLOT1), slot(CID, CTL_ARB) | CTL_MSEL << 4)
    t.write32(txn.tile_address(col, 0, SW_MASTER_TILE_CTRL), 1 << 31 | 1 << 30 | 1 << (3 + CTL_MSEL) | CTL_ARB)


def check_route(values: dict[int, int], cols: range) -> None:
    """The configuration (``cdo.values``) leaves the control route's registers to ``control_route`` and no stream
    on its arbiter and msel: the words of such a stream would reach TileControl."""
    for c in cols:
        for reg in (SW_SOUTH7_SLOT1, SW_MASTER_TILE_CTRL):
            assert txn.tile_address(c, 0, reg) not in values, f"column {c}: the configuration writes {reg:#x}"
        for reg in SW_SLOTS:
            v = values.get(txn.tile_address(c, 0, reg), 0)
            assert not (v >> 8 & 1 and v & 7 == CTL_ARB and v >> 4 & 3 == CTL_MSEL), \
                f"column {c}: {reg:#x} = {v:#x} on the control route's arbiter and msel"


def top_k(logits: np.ndarray, k: int, gating: str = "softmax") -> tuple[np.ndarray, np.ndarray]:
    """The cores' top k of each slot's fp32 logits (S, E): (ids (S, k) in decreasing logit order, ties to the lower id;
    weights (S, k), float64: the softmax over the k, or (gating "sigmoid") their sigmoids over their sum, at least 2^-14)."""
    lg = np.asarray(logits, np.float32)
    order = np.argsort(-lg.astype(np.float64), axis=1, kind="stable")[:, :k]
    top = np.take_along_axis(lg, order, 1).astype(np.float64)
    if gating == "sigmoid":
        sg = 1 / (1 + np.exp(-top))
        return order, sg / np.maximum(sg.sum(1, keepdims=True), 2.0 ** -14)
    assert gating == "softmax", gating
    e = np.exp(top - top[:, :1])
    return order, e / e.sum(1, keepdims=True)


def deal(union: list[int], cols: int, items: int = MAX_ITEMS) -> list[list[tuple[int, int, int]]]:
    """The columns' items (expert, first half, last half) of the union's experts (increasing ids), ``items`` a column at
    most: module docstring."""
    nw, r = divmod(len(union), cols)
    out: list[list[tuple[int, int, int]]] = [[] for _ in range(cols)]
    for i in range(cols * nw):
        out[i % cols].append((union[i], 0, 1))
    for j in range(2 * r):
        out[j % cols].append((union[cols * nw + j // 2], j % 2, j % 2))
    assert all(len(col) <= items for col in out)
    return out


def route(logits: np.ndarray, k: int, cols: int, gating: str = "softmax", slots: int = 4
          ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, int, int]]]]:
    """The routing of S slots' logits (S, E): (ids, weights: ``top_k``; the columns' items: ``deal`` of the union, in a
    design of ``slots``)."""
    ids, w = top_k(logits, k, gating)
    return ids, w, deal(sorted({int(e) for e in ids.reshape(-1)}), cols, max_items(slots))


def top_k_bias(logits: np.ndarray, k: int, bias: np.ndarray, dscale: np.ndarray, *, lo: np.ndarray | None = None,
               E: int = 0, per_col: int = 0, pitch: int = 0, col0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``render(units=)``'s top k of each token's fp32 logits: (T, E), or rows of the router GEMM's layout (expert e at
    col0 + (e / per_col) pitch + e % per_col of its row; ``lo``: rows of the same layout added to them, Inkling's router
    against x hi and x lo). (ids (T, k): the k largest float(sigmoid(l)) + bias, ties to the lower id; weights (T, k),
    float64: sigmoid(l) / (their sum + 1e-20) times dscale of the expert) (``_native.moe_route_bias``: the prefill's
    routing per visit; a NaN logit raises)."""
    lg = np.ascontiguousarray(logits, np.float32)
    T, row = lg.shape
    E = E or row
    flat = [None if x is None else np.ascontiguousarray(x, np.float32).reshape(-1)[col0:] for x in (lg, lo)]
    ids, w = np.empty((T, k), np.int32), np.empty((T, k), np.float64)
    _native.moe_route_bias(*flat, T, row, per_col or E, pitch, E, np.ascontiguousarray(bias, np.float32),
                           np.ascontiguousarray(dscale, np.float64), ids, w)
    return ids, w


def deal_units(union: list[int], cols: int, work: list[int]) -> list[list[tuple[int, int, int]]]:
    """``render(units=)``'s deal: the columns' items (expert, first unit, last unit) of the union's experts (increasing
    ids): whole experts U[i] to column i % cols for i < cols nw, then the rest's units by decreasing work (each unit,
    a stable order of ``work``, over the rest's experts in order) to the least loaded column (ties: the lower one) that
    has an item left (a unit after the last unit of the column's last item, of its expert, extends that item)."""
    nw = len(union) // cols
    out: list[list[tuple[int, int, int]]] = [[] for _ in range(cols)]
    for i in range(cols * nw):
        out[i % cols].append((union[i], 0, len(work) - 1))
    load = [nw * sum(work)] * cols
    for u in sorted(range(len(work)), key=lambda x: -work[x]):
        for e in union[cols * nw:]:
            ext = [len(col) > nw and col[-1][0] == e and col[-1][2] == u - 1 for col in out]  # (extends the last item)
            c = min((c for c in range(cols) if ext[c] or len(out[c]) < MAX_ITEMS), key=lambda c: (load[c], c))
            out[c][-1:] = [(e, out[c][-1][1], u)] if ext[c] else [*out[c][-1:], (e, u, u)]
            load[c] += work[u]
    assert all(len(items) <= MAX_ITEMS for items in out)
    return out


def item_weights(ids: np.ndarray, w: np.ndarray, e: int) -> np.ndarray:
    """An item's weights per slot (S,): expert e's weight in each slot's top k, else 0."""
    hit = ids == e
    return np.where(hit.any(1), (w * hit).sum(1), 0.0)


def _ctl(addr: int, n: int) -> int:
    """The control header of a write of n words at a shim's register addr (odd parity)."""
    return parity(((n - 1) << 20) | (addr & 0xFFFFF))


def packet_words(items: list[tuple[int, int, int]], *, base: int, stride: int, a_packet: int | None = None,
                 slots: int = 4) -> np.ndarray:
    """The control packets of a column's items (uint32, as the core writes them: ``PACKET_WORDS``; a design of 8 slots:
    its two tasks, the second at ``TASK2_AT``, ``TASK2_AT + PACKET_WORDS`` words): the halves of item i (k = 2 e + h0 ..
    2 e + h1) at base + k stride, in BD EXPERT_BDS[i % MAX_ITEMS] chained to the next item's of its chain; the unused
    BDs' words zero (never pushed). a_packet: the A stream's packet id, where it is packet-switched."""
    sh = parity(CID)
    n, chains = len(items), (2 if slots == 8 else 1)
    assert 1 <= n <= max_items(slots)
    out: list[int] = []
    for k in range(chains):
        task = []
        part = items[MAX_ITEMS * k:MAX_ITEMS * (k + 1)]
        for i, bd in enumerate(EXPERT_BDS):
            w = [0] * 8
            if i < len(part):
                e, h0, h1 = part[i]
                a = base + (2 * e + h0) * stride
                w2 = 0 if a_packet is None else txn.bd_packet_bits(a_packet)
                last = i + 1 == len(part)
                w = [(h1 - h0 + 1) * stride // 4, a & 0xFFFFFFFF, (a >> 32) & 0xFFFF | w2, 0, txn.BD_BURST_512B,
                     txn.BD_AXCACHE, 0, txn.BD_VALID | (txn.BD_USE_NEXT | EXPERT_BDS[i + 1] << 27 if not last else 0)
                     | (txn.shim_lock_bits(release=(LOCK_CH, 1)) if chains == 2 and k == 0 and last else 0)]
            reg = txn.SHIM_BD0 + txn.BD_BYTES * bd
            task += [sh, _ctl(reg, 4), *w[:4], sh, _ctl(reg + 16, 4), *w[4:]]
        lk = txn.SHIM_LOCK0 + 16 * LOCK_CP  # (a packet the column does not need: LOCK_CP, 0 then)
        push, done = bool(part), k + 1 == chains or n <= MAX_ITEMS * (k + 1)
        task += [sh, _ctl(txn.QUEUE[txn.MM2S][0], 1), EXPERT_BDS[0]] if push else [sh, _ctl(lk, 1), 0]
        task += [sh, _ctl(txn.SHIM_LOCK0 + 16 * LOCK_DONE, 1), 1] if push and done else [sh, _ctl(lk, 1), 0]
        assert len(task) == PACKET_WORDS
        out += task + [0] * ((TASK2_AT - PACKET_WORDS) if k + 1 < chains else 0)
    return np.array(out, np.uint32)


def les_templates(slots: int) -> tuple[np.ndarray, np.ndarray]:
    """(the static template of a pass's packets (``les_pk_len`` words: the headers, the BDs' constant words, the
    chains' links zero; ``moe.pool``'s native cut patches the dynamic words), the empty pass's packets (``les_empty``))."""
    return _les_pos(slots)[2], les_empty(slots)


_LES_POS: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _les_pos(slots: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the positions of the BDs' dynamic words w0, w1, w2, w7 and of w4, w5 (per item index), the tail's positions, the
    template) of a pass's packets: (mi,), ... and (chains, 4) for the tails)."""
    if slots not in _LES_POS:
        chains, mi = (2 if slots == 8 else 1), max_items(slots)
        t = np.zeros(les_pk_len(slots), np.uint32)
        sh = parity(CID)
        pos = np.array([12 * (i % MAX_ITEMS) + ((i // MAX_ITEMS) * TASK2_AT if chains == 2 else 0)
                        for i in range(mi)], np.int64)  # (mi,): the BD blocks' first words
        for i in range(mi):
            b = int(pos[i])
            reg = txn.SHIM_BD0 + txn.BD_BYTES * EXPERT_BDS[i % MAX_ITEMS]
            t[b], t[b + 1], t[b + 5] = sh, _ctl(reg, 4), 0
            t[b + 6], t[b + 7] = sh, _ctl(reg + 16, 4)
            t[b + 10] = 0
        tails = np.array([[((k * TASK2_AT) if chains == 2 else 0) + 12 * MAX_ITEMS for k in range(chains)]], np.int64).reshape(-1)
        for tt in tails:
            t[tt], t[tt + 3] = sh, sh
        _LES_POS[slots] = (pos, tails, t)
    return _LES_POS[slots]


def les_empty(slots: int) -> np.ndarray:
    """A LES pass's packets of no items: the tasks that pass the shim locks on (a design of 8 slots: the first task
    writes LOCK_CH and LOCK_DONE (1), the second's fill acquires LOCK_CH), writing LOCK_CP (0) in place of the pushes:
    no BD is written and none pushed (``packet_words``' words of such a task: the LOCK_CP, 0 pairs)."""
    sh = parity(CID)
    w = [sh, _ctl(txn.SHIM_LOCK0 + 16 * LOCK_CP, 1), 0]
    lkcp = list(w)

    def ctl(lock: int) -> list[int]:
        return [sh, _ctl(txn.SHIM_LOCK0 + 16 * lock, 1), 1]

    out: list[int] = []
    if slots == 8:
        out += ctl(LOCK_CH) + ctl(LOCK_DONE)
        out += lkcp * (22 - 2)  # (a task's 66 words: 22 3-word writes)
        out += [0] * (TASK2_AT - PACKET_WORDS)
        out += lkcp * 22
    else:
        out += ctl(LOCK_DONE) + lkcp * 21
    assert len(out) == les_pk_len(slots)
    return np.array(out, np.uint32)


_SRC = templating.load("artlite/moe/route.cc.jinja")
_TYPES = templating.load("artlite/moe/route.types.cc.jinja")


def types(p: str, *, experts: int, top: int, slots: int, units: int = 0, xpay: int) -> str:
    """The types ``render``'s kernel works on: a route object's payload ``{p}_rp`` and the routing's scratch ``{p}_rs``.
    The overlay's kernel source declares them before its X object (whose payload holds a ``{p}_rp``: ``x->route``)
    and the main core's workspace (whose hold region holds a ``{p}_rs``: ``ws->hold.route``)."""
    return _TYPES.render(p=p, E=experts, K=top, SLOTS=slots, MAX_ITEMS=max_items(slots), units=units, XPAY=xpay)


def render(p: str, consts: dict[str, object], *, experts: int, top: int, cols: int, a_packet: int | None = None,
           gating: str = "softmax", shared_gate: bool = True, units: int = 0, shared_exp: bool = False,
           a_chain: int = 1) -> str:
    """The routing kernel ``{p}_route`` (in the helper's anonymous namespace; the X object ``{p}_xo``, the main core's
    workspace ``{p}_mw``, the routing's types (``types``) and ``{p}_zv`` from the overlay's kernel source; ``consts``:
    its M_ / F_ / S_ words, META, SLOTS; a_packet: the A stream's packet id where it is packet-switched: the items' BDs
    carry its header; gating: the K's weights, "softmax" or "sigmoid" (``top_k``); shared_gate: the shared expert's
    sigmoid gate of S_SG into wsc; units: an expert's units (Inkling's: its h in parts of unequal sizes,
    ``route_units``) instead of halves: the route object's payload adds per expert its key's bias and its scales, and
    the units' table (``{p}_rp``), the K chosen by sigmoid(l) + bias, weighted sigmoid(l) / (sum + 1e-20) times
    dscale; the items units u0 .. u1 of an expert, the expert object's M_IGS the items' gscale); shared_exp: e^x and
    sigmoid(x) through kmath's out-of-line fp32 functions of 32 lanes, which the core holds resident
    (``kmath.sigmoid(32)`` and its exp2: an hc design's helper), instead of the routing page's own; a_chain: the
    columns of a chain whose cores take its first column's A stream (a one-pass attention's: ``decode.attn256``; 1: none,
    M_NTH not written), whose expert object's A objects the expert object's M_NTH counts."""
    assert gating in ("softmax", "sigmoid"), gating
    assert a_chain in (1, 2, 4, 8) and (a_chain == 1 or not units), (a_chain, units)
    assert not units or (gating == "sigmoid" and 4 * (7 * experts + 4 * units) <= 4096), (units, gating)
    assert experts % 32 == 0 and experts <= 256 and top <= 8 and cols == 8
    S = consts["SLOTS"]
    item_at = consts["META"] if S == 8 else consts["M_ITEM"]  # (8 slots: the items past the metadata)
    assert not units or S == 4, (units, S)
    assert rbuf_meta(S) + item_at + consts["ITEM_WORDS"] * max_items(S) <= 32 * rbuf_objects(S)
    assert (TASK2_AT if S == 8 else 0) + PACKET_WORDS <= rbuf_meta(S) and consts["ITEM_WORDS"] == item_words(S)
    regs = [txn.SHIM_BD0 + txn.BD_BYTES * bd for bd in EXPERT_BDS]
    ch = [h for r in regs for h in (_ctl(r, 4), _ctl(r + 16, 4))]
    return _SRC.render(p=p, E=experts, K=top, COLS=cols, MAX_ITEMS=max_items(S), CHAIN=MAX_ITEMS,
                       CHAINS=2 if S == 8 else 1, TASK_AT=TASK2_AT, ITEM_AT=item_at, bds=EXPERT_BDS, ch=ch,
                       sh=parity(CID), ch_push=_ctl(txn.QUEUE[txn.MM2S][0], 1),
                       ch_lock=_ctl(txn.SHIM_LOCK0 + 16 * LOCK_DONE, 1), ch_lkcp=_ctl(txn.SHIM_LOCK0 + 16 * LOCK_CP, 1),
                       rel_ch=txn.shim_lock_bits(release=(LOCK_CH, 1)), RBUF_OBJECTS=rbuf_objects(S),
                       RBUF_META=rbuf_meta(S), BD_W4=txn.BD_BURST_512B, BD_W5=txn.BD_AXCACHE, BD_VALID=txn.BD_VALID,
                       BD_USE_NEXT=txn.BD_USE_NEXT, bd_w2=0 if a_packet is None else txn.bd_packet_bits(a_packet),
                       sigmoid=gating == "sigmoid", shared_gate=shared_gate, units=units, shared_exp=shared_exp,
                       A_CHAIN=a_chain, **consts)
