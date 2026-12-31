"""An MoE layer's routing on the decode overlay's cores (``decode.design``'s "MoE": the helper core of every column runs
it on the route object), model-independent: E experts, the top K of each token slot, their weights renormalized over the
K (llama.cpp's ``build_moe_ffn``: the tests' ``moe/ref.py``) by the model's gating: softmax (qwen35moe), or sigmoid
(flint: llama.cpp's ``expert_gating_func`` 2, the weights' sum clamped at 2^-14; minicpm5_moe: the K chosen by sigmoid(l) +
a bias per expert, the weights times a scale: ``render``'s ``bias``; gpt-oss: the softmax of l + a bias per expert, the
router's).

Per slot the core takes the K largest logits (fp32, compared as ordered integer keys of their bits: ties go to the
lower id; sigmoid is monotonic, so the K are the same) and their weights w = e^(l - l_max) / sum over the K, or
sigmoid(l) / sum over the K (fp32 to ~2^-16: ``kmath.exp2``, ``kmath.recip``). The union U of the slots' experts (by id) is dealt over the COLS columns: U[i] whole to
column i % COLS for i < COLS nw (nw = |U| // COLS), the remaining r experts' 2 r halves j = 2 t + h to column j % COLS;
so every column gets ceil(2 |U| / COLS) halves at most, in at most nw + 2 runs (items: ``max_items``), the same deal on
every core. An item's weight in a slot: its expert's weight in the slot's top K, else 0. Experts cut into units of
unequal work (``render``'s units: Inkling's of 512, 512 and 128 channels) are dealt by a table in the route object, the
best deal for every |U| (``deal_table``): least work in the busiest column, which the step waits for.

Column c's items become control packets: each writes a whole shim BD (``EXPERT_BDS`` in turn: the item's halves as
one run of the image, expert e's half h at M_RBASE + e M_RSTEP + h M_RSTR, chained to the next item's BD), then one push on
MM2S0 (the A stream) and a last write of shim lock ``LOCK_DONE`` (the transaction waits for it before its own later A
pushes, which would otherwise overtake the array's). Only the length and address words are computed; the other words
are constants of this source. The core emits the packets, then the expert object's metadata (``decode.design``
M_NITEM, M_ITEM: the items and their weights; M_NT their A objects, M_NTH those of its chain head's: ``render``'s
a_chain), as ``RBUF_OBJECTS`` C objects: the transaction drains them (the drain releases ``LOCK_CP``), streams the
packets back into the shim's own TileControl (the control task acquires ``LOCK_CP``) and later the expert object from
DDR into the X stream.

Two chains (``chains``: a design whose steps may route to more than 32 experts, 8 slots of 8 or 4 slots of MiniCPM5's
16): a column has up to ``max_items`` 10 items (|U| <= 64: nw <= 8 whole experts and 2 halves), the items past the
expert object's metadata (the payload's first words, then the templates). They run as two chains on the same BDs, items
0 .. 4 and 5 .. 9: two control tasks (``TASK2_AT``), the first after the routing's drain, the second after the expert
object. The first chain's last BD releases shim lock ``LOCK_CH``, which the second task acquires: it rewrites the BDs
once the first chain has read its last item. ``LOCK_DONE`` goes with the last push (the first task's where the column
has one chain); the packets that a column of one chain does not need write ``LOCK_CP`` (0 then: its task took it). Steps
of few slots have one chain whatever they route to (``step_chains``): no second task, no ``LOCK_CH``.

A design of 8 slots: the slots' logits come as two route objects (slots 0 .. 3, then 4 .. 7: ``M_RHALF``; the second
one, or a step's only one, routes).
"""

import functools
import itertools

import numpy as np

from .. import _native, txn
from ..operators import templating
from ..operators.design import COLS
from ..operators.fused.ctrlpkt import parity, slot

EXPERT_BDS = (3, 12, 13, 14, 15)  # the shim BDs of a column's items (A: 0 .. 2, the GDN cores' D stream: 12 .. 15, idle
# during the FFN)
MAX_ITEMS = len(EXPERT_BDS)  # a chain's items
# shim locks: the packets are in DDR; the array's last packet is through; (two chains) the first one is read
LOCK_CP, LOCK_DONE, LOCK_CH = 0, 1, 2
CID = 9  # the control packets' stream id (on the X stream's packet-switched channel, routed to the shim's TileControl)
PACKET_WORDS = 12 * MAX_ITEMS + 3 + 3  # a control task (per BD two 4-word writes, the push, the lock write; each with 2
# header words)
TASK2_AT = 80  # (two chains) the second control task's first word
RBUF_OBJECTS = 5  # C objects of the routing (one chain): the packets (3 of 32 words), the expert object's metadata (2)
RBUF_META = 96  # the metadata's first word in them
# the expert object's plan (the main core's workspace): its metadata, the gate / up and down templates, the
# sub-phases, a sub-phase's metadata
PLAN_SUBS, PLAN_META, PLAN_WORDS = 192, 208, 272
UNIT_KINDS = 2  # (``units``) the templates' kinds (an expert's units of two shapes: Inkling's 512 and 128 channels)
DEAL_ROWS, DEAL_BYTES = 32, 448  # (``units``, ``deal_table``) its first row's byte, its size


def quads(experts: int) -> bool:
    """Whether a column's router rows are fewer than a C object's 32 (E < 256, the routing with a bias; Inkling's ``units``
    have rows and drains of their own): they are quads of experts then (``column_experts``), which the drains put in id
    order (``moe.steps``)."""
    return experts % (32 * COLS) != 0


def column_experts(experts: int) -> np.ndarray:
    """(COLS, E / COLS) the experts of each column's router rows, in the rows' order: runs of E / COLS, or experts 32 q +
    4 c .. + 3 of column c (``quads``)."""
    ids = np.arange(experts)
    return ids.reshape(-1, COLS, 4).swapaxes(0, 1).reshape(COLS, -1) if quads(experts) else ids.reshape(COLS, -1)


def centred_bias(bias: np.ndarray) -> np.ndarray:
    """The experts' biases (fp32) less their smallest: the order of sigmoid(l) + bias on a grid fine enough for the
    sigmoids (MiniCPM5's biases, 168 .. 280, leave a sum of them 1.5e-5 .. 3e-5: ties among the K), and keys of at least 0
    (``render``). Exact for biases within a factor of two of each other, as those; others round by half an ulp, as their
    sums with a sigmoid do."""
    b = np.asarray(bias, np.float32).reshape(-1)
    return b - b.min()


def step_items(experts: int, top: int, S: int) -> int:
    """A column's items at most in a step of S slots (module docstring's deal of the slots' union, halves)."""
    return max(u // COLS + -(-2 * (u % COLS) // COLS) for u in range(top, min(experts, top * S) + 1))


def chains(slots: int, top: int) -> int:
    """The chains of a column's items (module docstring) in a design of ``slots`` that route to ``top`` experts each:
    one where they are 32 at most (a column's 4 whole experts, or 3 and 2 halves), else two."""
    return 1 if slots * top <= 4 * COLS else 2


def step_chains(experts: int, top: int, S: int) -> int:
    """The chains, so the control tasks, of a step of S slots in a design of two: one where its items fit one whatever
    the slots route to (a control task costs a layer ~2 us of the transaction's time, needed or not)."""
    return 1 if step_items(experts, top, S) <= MAX_ITEMS else 2


def max_items(nc: int) -> int:
    """A column's items at most in ``nc`` chains."""
    return nc * MAX_ITEMS


def rbuf_objects(nc: int) -> int:
    """The routing's C objects: the packets (two chains: two control tasks, 5 objects), the expert object's metadata
    (two chains: and its items, 5 objects)."""
    return nc * RBUF_OBJECTS


def rbuf_meta(nc: int) -> int:
    """The expert object's first word in the routing's objects (the packets' end)."""
    return 160 if nc == 2 else RBUF_META


def address_word(item: int) -> int:
    """The low address word of an item's BD in the packets, the high one after it: an item's two writes are 12 words."""
    return TASK2_AT * (item // MAX_ITEMS) + 12 * (item % MAX_ITEMS) + 3


def item_words(slots: int) -> int:
    """An item's words: e | h0 << 8 | h1 << 9, its weight in each slot."""
    return 1 + slots


def plan_layout(units: int, nc: int, parts: int = 1) -> tuple[int, int, int]:
    """(PLAN_SUBS, PLAN_META, PLAN_WORDS) of an expert object's plan: halves (units 0; of ``parts`` parts: up to 32
    sub-phases), or units (``render``): its metadata, a gate / up and a down template per kind, the units' kinds (16
    words), then up to 32 sub-phases; two chains: its metadata, its items (96 words), the templates, up to 48
    sub-phases."""
    if parts > 1:  # (4 halves a column at most: 2 parts parts sub-phases each)
        assert not units and nc == 1 and 8 * parts <= 32, (units, nc, parts)
        return PLAN_SUBS, PLAN_SUBS + 32, PLAN_SUBS + 32 + 64
    if nc == 2:
        assert not units
        return 288, 336, 400
    if not units:
        return PLAN_SUBS, PLAN_META, PLAN_WORDS
    subs = 64 * (1 + 2 * UNIT_KINDS) + 16
    return subs, subs + 32, subs + 32 + 64


def unit_runs(units: int) -> list[tuple[int, int]]:
    """The runs u0 .. u1 of an expert's units, by their codes in ``deal_table``."""
    return [(a, b) for a in range(units) for b in range(a, units)]


@functools.cache
def unit_deal(n: int, work: tuple[int, ...], items: int) -> tuple[int, tuple[tuple[tuple[int, int, int], ...], ...]]:
    """The best deal of n experts' units (unit v: work[v]) to the columns, at most ``items`` runs of an expert's units
    each: (the busiest column's work, the smallest there is; per column its items (expert, u0, u1)). Runs that hold every
    unit n times always join up to n experts, so the search (depth first over the columns, the fullest ones first) counts
    units only."""
    assert n <= COLS * items, (n, items)
    runs = unit_runs(len(work))
    fillings = [(sum(sum(work[a:b + 1]) for a, b in c), c, [sum(a <= v <= b for a, b in c) for v in range(len(work))])
                for k in range(items + 1) for c in itertools.combinations_with_replacement(runs, k)]
    fillings.sort(key=lambda x: -x[0])  # (stable: of the same work the fewest runs first)

    Columns = tuple[tuple[tuple[int, int], ...], ...]  # (per column its runs)

    def search(top: int) -> Columns | None:
        @functools.cache
        def fill(left: tuple[int, ...], cols: int, spare: int) -> Columns | None:
            if not cols:
                return None if any(left) else ()
            for w, c, k in fillings:
                if top - w > spare:  # (more idle than the columns can be in all)
                    return None
                # (the columns' order is free: the next one takes a unit 0 while there are any)
                if w <= top and (k[0] or not left[0]) and all(x <= y for x, y in zip(k, left, strict=True)):
                    rest = fill(tuple(y - x for x, y in zip(k, left, strict=True)), cols - 1, spare - top + w)
                    if rest is not None:
                        return c, *rest
            return None
        return fill((n,) * len(work), COLS, COLS * top - n * sum(work))

    top, cols = next((t, c) for t in itertools.count(-(-n * sum(work) // COLS)) if (c := search(t)) is not None)
    ready = [list(range(n))] + [[] for _ in work]  # (per unit the experts whose next one it is)
    out: list[list[tuple[int, int, int]]] = [[] for _ in range(COLS)]
    for (a, b), c in sorted((r, c) for c, rs in enumerate(cols) for r in rs):
        e = ready[a].pop(0)
        ready[b + 1].append(e)
        out[c].append((e, a, b))
    return top, tuple(tuple(sorted(c)) for c in out)


@functools.cache
def deal_table(work: tuple[int, ...]) -> np.ndarray:
    """The deals of 8 .. 32 experts (a union of 4 slots' 8) cut into units of ``work``, as ``render``'s kernel reads them
    (uint8, DEAL_BYTES). The union of u = 8 nw + r experts: nw whole ones a column for r = 0; else nw - 2 whole ones
    (none below 3), then the best deal of the other experts to the items that are left of MAX_ITEMS. Byte u - 8: the
    deal's first row | (its rows - 2) << 6. Rows of a byte per column from DEAL_ROWS on, row i the columns' item i: its
    expert's place among the experts dealt | its run's code (``unit_runs``) << 5; 255: none."""
    code = {r: i for i, r in enumerate(unit_runs(len(work)))}
    assert len(code) < 8, work
    index, rows, at = np.zeros(DEAL_ROWS, np.uint8), [], {}
    for u in range(COLS, 4 * COLS + 1):
        nw, r = divmod(u, COLS)
        if not r:
            continue
        whole = max(nw - 2, 0)
        n, left = u - COLS * whole, MAX_ITEMS - whole
        top = unit_deal(n, work, left)[0]
        deal = next(d for k in range(-(-n // COLS), left + 1) for t, d in [unit_deal(n, work, k)] if t == top)
        if deal not in at:
            t = np.full((max(max(map(len, deal)), 2), COLS), 255, np.uint8)
            for c, items in enumerate(deal):
                for i, (e, a, b) in enumerate(items):
                    t[i, c] = e | code[a, b] << 5
            at[deal] = len(rows), len(t)
            rows += list(t)
        first, k = at[deal]
        index[u - COLS] = first | (k - 2) << 6
    assert len(rows) < 64
    out = np.concatenate([index, *rows])
    assert out.size <= DEAL_BYTES, out.size
    return np.pad(out, (0, DEAL_BYTES - out.size), constant_values=255)


# the control packets' route on a shim's MM2S1 (stream-switch slave South 7; the design's own: slot 0, the X objects'
# id -> a low arbiter -> North; ``array.route`` gives the packet flows that start or end at the shim arbiters from 0 up,
# its prioritized ones arbiter 5, those that pass none): slot 1 (CID) -> arbiter 4, msel 3 -> master Tile_Ctrl, packet
# mode, the header kept (AM029 PL_MODULE Stream_Switch_*). No other stream may take the arbiter: a packet that waits
# holds it, and where it waits for data that the control packets behind it push, both wait forever (a pair's shared x
# waits for its cores, which wait for the next column's partials).
SW_SOUTH7_SLOT1, SW_MASTER_TILE_CTRL, CTL_ARB, CTL_MSEL = 0x3F294, 0x3F000, 4, 3
SW_SLOTS = range(0x3F200, 0x3F400, 4)  # (the slave ports' slots)


def control_route(t: txn.Txn, col: int) -> None:
    """Route column col's control packets on its shim's MM2S1 to its TileControl (two writes; ``check_route``)."""
    t.write32(txn.tile_address(col, 0, SW_SOUTH7_SLOT1), slot(CID, CTL_ARB) | CTL_MSEL << 4)
    t.write32(txn.tile_address(col, 0, SW_MASTER_TILE_CTRL), 1 << 31 | 1 << 30 | 1 << (3 + CTL_MSEL) | CTL_ARB)


def check_route(values: dict[int, int], cols: range) -> None:
    """The configuration (``cdo.values``) leaves the control route's registers to ``control_route`` and no stream on its
    arbiter."""
    for c in cols:
        for reg in (SW_SOUTH7_SLOT1, SW_MASTER_TILE_CTRL):
            assert txn.tile_address(c, 0, reg) not in values, f"column {c}: the configuration writes {reg:#x}"
        for reg in SW_SLOTS:
            v = values.get(txn.tile_address(c, 0, reg), 0)
            assert not (v >> 8 & 1 and v & 7 == CTL_ARB), f"column {c}: {reg:#x} = {v:#x} on the control route's arbiter"


def top_k_bias(logits: np.ndarray, k: int, bias: np.ndarray, dscale: np.ndarray, *, E: int = 0,
               per_col: int = 0, pitch: int = 0, col0: int = 0, offsets: np.ndarray | None = None, clamp: bool = False,
               out: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The biased routing of each token's fp32 logits (a MoE layer's prefill: ``render(units=)``'s top k, and
    ``render(bias=True)``'s with ``clamp``): (T, E), or rows of the router GEMM's layout, expert e at col0 +
    (e / per_col) pitch + e % per_col of its row, or (``offsets``: (E,) int32) at col0 + offsets[e]. (ids (T, k): the k
    largest float(sigmoid(l)) + bias, ties to the lower id; weights (T, k), float64: sigmoid(l) / s times dscale of the
    expert, s the chosen sigmoids' sum + 1e-20, or (``clamp``) their sum, at least 2^-14) (``_native.moe_route_bias``; a
    NaN logit raises). ``out``: the arrays they go into (at least T rows; the weights fp64 or fp32, rounded once)."""
    lg = np.ascontiguousarray(logits, np.float32)
    T, row = lg.shape
    E = E or (row if offsets is None else len(offsets))
    at = None if offsets is None else np.ascontiguousarray(offsets, np.int32)
    ids, w = (np.empty((T, k), np.int32), np.empty((T, k), np.float64)) if out is None else (a[:T] for a in out)
    _native.moe_route_bias(lg.reshape(-1)[col0:], T, row, per_col or E, pitch, E, np.ascontiguousarray(bias, np.float32),
                           np.ascontiguousarray(dscale, np.float64), ids, w, at, clamp)
    return ids, w


def _lanes(top: int) -> int:
    """The lanes of a slot's top K ids (a vector)."""
    return 8 if top <= 8 else 16


def _ctl(addr: int, n: int) -> int:
    """The control header of a write of n words at a shim's register addr (odd parity)."""
    return parity(((n - 1) << 20) | (addr & 0xFFFFF))


_SRC = templating.load("artlite/decode/route.cc.jinja")
_TYPES = templating.load("artlite/decode/route.types.cc.jinja")


def types(p: str, *, experts: int, top: int, slots: int, units: int = 0, bias: bool = False, xpay: int,
          gating: str = "softmax") -> str:
    """The types ``render``'s kernel works on: a route object's payload ``{p}_rp`` and the routing's scratch ``{p}_rs``.
    The overlay's kernel source declares them before its X object (whose payload holds a ``{p}_rp``: ``x->route``)
    and the main core's workspace (whose hold region holds a ``{p}_rs``: ``ws->hold.route``)."""
    return _TYPES.render(p=p, E=experts, K=top, SLOTS=slots, MAX_ITEMS=max_items(chains(slots, top)), units=units,
                         DEAL=DEAL_BYTES, bias=bias, KL=_lanes(top), XPAY=xpay, sigmoid=gating == "sigmoid")


def render(p: str, consts: dict[str, int], *, experts: int, top: int, cols: int, a_packet: int | None = None,
           gating: str = "softmax", shared_gate: bool = True, units: int = 0, shared_exp: bool = False,
           a_chain: int = 1, bias: bool = False, scale: float = 1.0) -> str:
    """The routing kernel ``{p}_route`` (in the helper's anonymous namespace; the X object ``{p}_xo``, the main core's
    workspace ``{p}_mw``, the routing's types (``types``) and ``{p}_zv`` from the overlay's kernel source; ``consts``:
    its M_ / F_ / S_ words, META, SLOTS; a_packet: the A stream's packet id where it is packet-switched: the items' BDs
    carry its header; gating: the K's weights, "softmax" or "sigmoid" (module docstring); shared_gate: the shared expert's
    sigmoid gate of S_SG into wsc; units: an expert's units (Inkling's: its h in parts of unequal sizes)
    instead of halves: the route object's payload adds per expert its key's bias and its scales, and
    the units' table and their deals (``{p}_rp``: ``deal_table``), the K chosen by sigmoid(l) + bias, weighted
    sigmoid(l) / (sum + 1e-20) times dscale; the items units u0 .. u1 of an expert, the expert object's M_IGS the items' gscale); shared_exp: e^x and
    sigmoid(x) through kmath's out-of-line fp32 functions of 32 lanes, which the core holds resident
    (``kmath.sigmoid(32)`` and its exp2: an hc design's helper), instead of the routing page's own; a_chain: the
    columns of a chain whose cores take its first column's A stream (a one-pass attention's: ``decode.attn256``; 1: none,
    M_NTH not written), whose expert object's A objects the expert object's M_NTH counts; bias: the K chosen by sigmoid(l) +
    the bias per expert of the route object's payload (``centred_bias``), their weights, of l alone, times ``scale``, or
    (softmax) the bias part of the logits, for the order and the weights; the payload's logits as a column's quads of router
    rows leave them (``quads``, ``{p}_rp``). A step whose slots' union needs
    more than ``max_items`` items a column is the caller's to refuse (``step_items``)."""
    assert gating in ("softmax", "sigmoid"), gating
    assert a_chain in (1, 2, 4, 8) and (a_chain == 1 or not units), (a_chain, units)
    assert not units or (gating == "sigmoid" and top == COLS), (units, gating, top)
    assert experts % 32 == 0 and experts <= 256 and top <= (16 if bias else 8) and cols == COLS
    assert units or bias == quads(experts), (experts, bias)
    assert bias or scale == 1.0, scale
    assert not bias or (not units and consts["SLOTS"] == 4), (units, consts["SLOTS"])
    assert gating == "sigmoid" or scale == 1.0, (gating, scale)
    S = consts["SLOTS"]
    nc = chains(S, top)
    item_at = consts["META"] if nc == 2 else consts["M_ITEM"]  # (two chains: the items past the metadata)
    assert not units or (S == 4 and nc == 1), (units, S, nc)
    assert rbuf_meta(nc) + item_at + consts["ITEM_WORDS"] * max_items(nc) <= 32 * rbuf_objects(nc)
    assert (TASK2_AT if nc == 2 else 0) + PACKET_WORDS <= rbuf_meta(nc) and consts["ITEM_WORDS"] == item_words(S)
    two_from = min((s for s in range(1, S + 1) if step_chains(experts, top, s) == 2), default=S + 1)
    regs = [txn.SHIM_BD0 + txn.BD_BYTES * bd for bd in EXPERT_BDS]
    ch = [h for r in regs for h in (_ctl(r, 4), _ctl(r + 16, 4))]
    return _SRC.render(p=p, E=experts, K=top, COLS=cols, MAX_ITEMS=max_items(nc), CHAIN=MAX_ITEMS,
                       CHAINS=nc, TWO_FROM=two_from, TASK_AT=TASK2_AT, ITEM_AT=item_at, bds=EXPERT_BDS, ch=ch,
                       sh=parity(CID), ch_push=_ctl(txn.QUEUE[txn.MM2S][0], 1),
                       ch_lock=_ctl(txn.SHIM_LOCK0 + 16 * LOCK_DONE, 1), ch_lkcp=_ctl(txn.SHIM_LOCK0 + 16 * LOCK_CP, 1),
                       rel_ch=txn.shim_lock_bits(release=(LOCK_CH, 1)), RBUF_OBJECTS=rbuf_objects(nc),
                       RBUF_META=rbuf_meta(nc), BD_W4=txn.BD_BURST_512B, BD_W5=txn.BD_AXCACHE, BD_VALID=txn.BD_VALID,
                       BD_USE_NEXT=txn.BD_USE_NEXT, DEAL_ROWS=DEAL_ROWS,
                       u0s=sum(a << 4 * i for i, (a, _) in enumerate(unit_runs(units))),
                       u1s=sum(b << 4 * i for i, (_, b) in enumerate(unit_runs(units))),
                       bd_w2=0 if a_packet is None else txn.bd_packet_bits(a_packet),
                       sigmoid=gating == "sigmoid", shared_gate=shared_gate, units=units, shared_exp=shared_exp,
                       A_CHAIN=a_chain, bias=bias, scale=scale, keyed=bool(units or bias), KL=_lanes(top), **consts)
