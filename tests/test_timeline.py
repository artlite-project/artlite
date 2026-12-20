"""The overlay timeline's host side (``artlite.timeline``, no NPU): segments named by their code, the marks each segment
writes, the bytes read from a transaction's words and from control packets, the instrumentation put back."""

import io
import sys
import types
from collections import Counter
from collections.abc import Callable
from typing import ClassVar

import numpy as np
import pytest

from artlite import coredump, npu_regs, overlay, timeline, txn
from artlite.dit.seq import IDLE, ROOM, DitSeq
from artlite.moe import route as MR
from artlite.operators.design import COLS, ROWS
from artlite.vision import design as VD
from artlite.vision import seq as vseq
from artlite.vision import shell as vshell


class _Op:
    """A design's streams: weights A and inputs X (MM2S), outputs C (S2MM)."""

    ENDPOINTS: ClassVar[dict[str, tuple[int, int]]] = {"A": (txn.MM2S, 0), "X": (txn.MM2S, 1), "C": (txn.S2MM, 0)}
    BD_BASE: ClassVar[dict[str, int]] = {"A": 0, "X": 4, "C": 8}


def _phase(seq: overlay.Sequence, phase: tuple[int, str], n: int) -> None:
    seq.sync()
    seq.fill("X", 0, 0x10_0000, n)
    seq.drain("C", 0, 0x20_0000, n)


def _mixer(seq: overlay.Sequence, L: int, m: str) -> None:
    for _ in range(2):
        seq.sync()
        seq.fill("X", 1, 0x30_0000, 64)


def _step(op: _Op, S: int, *, subs: tuple[int, ...] = ()) -> np.ndarray:
    seq = overlay.Sequence(op, inputs=("X",))
    seq.fill("A", 0, 0x100_0000, 4096, repeat=2)
    for L in range(2):
        _mixer(seq, L, "a")
        _phase(seq, (L, "gate"), 256)
        for n in subs:  # (sub-steps: more operations, the same segments)
            seq.fill("X", 0, 0x40_0000, n)
        _phase(seq, (L, "down"), 128)
    seq.sync(fills=True)
    return seq.words()


def _either(op: _Op, S: int, *, order: str) -> np.ndarray:
    """One builder's transactions of other segments (its kinds' variants): the phases in either order."""
    seq = overlay.Sequence(op, inputs=("X",))
    for name in order.split(","):
        _phase(seq, (0, name), 64)
    seq.sync(fills=True)
    return seq.words()


def _timeline(*argv: str) -> timeline.Timeline:
    return timeline.Timeline(timeline.parser().parse_args(list(argv)))


def test_names() -> None:
    """A segment's name: its function and phase argument, a lambda's (a deferred op's) maker."""
    def conv(key: str) -> Callable[[object], types.FrameType]:
        return lambda q: sys._getframe()

    def phase(seq: object, phase: tuple[int, str]) -> types.FrameType:
        return sys._getframe()

    f = conv("dec.conv")(None)
    assert timeline._name(f, short=True) == "conv"
    assert timeline._name(f) == "test_names.<locals>.conv"
    assert timeline._name(phase(None, (3, "gate")), short=True) == "phase(gate)"


def test_shapes() -> None:
    """A DiT op's class carries its shape: a GEMM's K x N, a convolution's channels, kernel and level."""
    from artlite.dit import conv as C
    from artlite.dit import gemm as G
    lv = C.Level.of(256, 256, 1)
    assert timeline._shape(G.Gemm(M=64, K=3072, N=9216, out="qkv", hdr=True, norm=True)) == "3072x9216"
    assert timeline._shape(C.Conv(lv=lv, cin=384, cout=192, s_in=384 // C.SLICE)) == "384>192 k3 64x64"
    assert timeline._shape(C.Conv(lv=C.Level.of(256, 256, 0), lvo=lv, cin=384, cout=384, s_in=384 // C.SLICE, up=0,
                                  stats=1)) == "384>384 k3 up 32x32"
    gn = C.GnApply(lv=lv, cin=384, cout=384, k=1, s_in=384 // C.SLICE, silu=True, groups=32, eps=1e-6)
    assert timeline._shape(gn) == "gn 384 64x64"
    assert timeline._shape({}) == ""  # (a vision op: its caller names it)


def test_segments() -> None:
    """A step's segments: one per sync, named by the function that synced (its phase or string argument, its count
    of syncs so far), the start before the first; one kind per builder and its arguments; the bytes each class's
    pushes move; each segment's marks in order (start, issued, end) on its class's slot."""
    tl = _timeline()
    with tl:
        words = _step(_Op(), 1)
        again = _step(_Op(), 1)  # (the same kind again)
    assert overlay.Sequence.sync is not None and "_tl" not in vars(overlay.Sequence)
    (shape,) = tl.shapes.values()
    assert shape.label == "_step(S=1)"
    assert shape.names == ("start", *(("_mixer(a)#0", "_mixer(a)#1", "_phase(gate)#0", "_phase(down)#0") * 2))
    _, _, layout = tl._words[id(words)]
    assert tl._words[id(again)][2] is layout  # (equal transactions share their layout)
    layout.analyze(words, shape.names)
    assert layout.host_bytes(words) == {"start": [8192, 0], "_mixer(a)#0": [128, 0], "_mixer(a)#1": [128, 0],
                                        "_phase(gate)#0": [512, 512], "_phase(down)#0": [256, 256]}
    assert layout.ops["_phase(gate)#0"]["bd"] == 4  # (a fill and a drain a layer: the marks are not counted)
    gen = {txn.tile_address(s.col, s.row, s.module.event_generate): s for s in shape.slots.values()}
    events: list[tuple[str, int]] = []
    for name, f in txn.decode(words):
        if name == "write32" and f["addr"] in gen:
            slot = gen[f["addr"]]
            cls = next(n for n, s in shape.slots.items() if s == slot)
            events.append((cls, slot.module.user_events.index(f["value"])))
    want = []
    for name in shape.names:
        want += [(name, timeline.START), (name, timeline.ISSUED), (name, timeline.END)]
    assert events == want


def test_variants() -> None:
    """A builder's transactions of other segments are kinds of one label, numbered in the order they were built."""
    tl = _timeline()
    with tl:
        a, b = _either(_Op(), 1, order="gate,down"), _either(_Op(), 1, order="down,gate,up")
    shapes = list(tl.shapes.values())
    assert [s.label for s in shapes] == ["_either(S=1)"] * 2
    for shape, cycles in zip(shapes, (100, 50), strict=True):
        n = Counter(shape.names)
        shape.samples.append(timeline.Sample({k: (cycles, -1, n[k]) for k in n}, {}, [], {}, {}, 1e-3 * cycles))
    out = io.StringIO()
    tl.report(out)
    heads = [line for line in out.getvalue().splitlines() if " on " in line]
    assert [h.split(" on ")[0] for h in heads] == ["_either(S=1) [1 of 2: 3 segments]",
                                                   "_either(S=1) [2 of 2: 4 segments]"]
    del a, b


def test_polls() -> None:
    """A DiT poll's wait is the wait of the op that made the push it waits for: a segment of that op's class (no issue
    in it), the open op's issue going on after it; a poll for the open op's own push stays in its issue, and an op's
    class counts it once."""
    tl = _timeline()
    with tl:
        s = DitSeq()
        rec = s._tl = timeline.Recorder(tl, s.t, design=lambda: None, label="x")
        key = (0, 0, txn.S2MM, 0)
        rec.op_start("a", "")
        for _ in range(6):
            s._pushed(key)
        rec.op_start("b", "")
        s._pushed(key)
        s._poll(key, ROOM)  # (until push 2 of 7 completes: a's)
        s._poll(key, IDLE)  # (until push 6: b's own)
        rec.op_start("c", "")
        s.fence()  # (nothing unproven: no poll)
        rec.finish()
    assert [(g.name, g.extra) for g in rec.segs] == [("start", False), ("a", False), ("b", False), ("a", True),
                                                     ("b", True), ("c", False)]
    wait = rec.segs[3]
    assert wait.issued == wait.op + 1 and wait.end == wait.issued + 1  # (the poll after its issued mark)
    assert all(g.issued == g.end for g in rec.segs if g is not wait)
    assert Counter(g.name for g in rec.segs if not g.extra) == {"start": 1, "a": 1, "b": 1, "c": 1}


def _vision_op(i: int) -> tuple[dict[int, vseq.ColOps], dict[int, vseq.RowOps]]:
    """An op of 4 tasks on every core row's channels (a queue's depth: the next op's first push waits for this one)."""
    task = lambda a: vseq.MemTask([{"addr": a, "nwords": 256}])
    cols = {c: vseq.ColOps(sends={r: [task(64 * (16 * i + k + r)) for k in range(4)] for r in range(ROWS)},
                           recvs={r: [task(0x8000 + 64 * (16 * i + k + r)) for k in range(4)] for r in range(ROWS)})
            for c in range(COLS)}
    return cols, {r: vseq.RowOps(runs=[(0x1_0010_0000, 2 * VD.Q)], b_objects=2) for r in range(ROWS)}


def _even(s: vseq.Seq, i: int) -> int:
    return s.op(*_vision_op(i))


def _odd(s: vseq.Seq, i: int) -> int:
    return s.op(*_vision_op(i))


def test_vision_waits() -> None:
    """A vision op's wait for an earlier op's completion (``Seq.complete``) is a segment of that op's class: each op
    of the alternating classes waits for the other's, and each class counts its ops once."""
    tl = _timeline()
    with tl:
        s = vseq.Seq(nop=0x1_0000_0000)
        for i in range(6):
            (_odd if i % 2 else _even)(s, i)
        s.finish()
    rec = s._tl
    ops = [g.name for g in rec.segs if not g.extra]
    assert ops == ["start", *(["_even:op", "_odd:op"] * 3), "test_vision_waits:finish"]
    waits = [(rec.segs[i - 1].name, g.name) for i, g in enumerate(rec.segs) if g.extra and g.issued == g.op + 1]
    assert ("_odd:op", "_even:op") in waits and ("_even:op", "_odd:op") in waits  # (in an op: the other's wait)
    assert all(a != b for a, b in waits)


def test_cut_transaction() -> None:
    """A transaction cut into parts (``Txn.cut``: an MoE step's packs) has a header before each part's operations:
    the timeline reads the operations of every part (not a part's header as an op) and its pushes wherever they are."""
    t = txn.Txn()
    t.shim_bd(2, 3, address=0x8000_0000, nbytes=256)
    t.shim_push(2, txn.MM2S, 0, 3)
    t.write32(0x100, 7)
    t.cut()  # (part 0 ends here; part 1's header sits where an op would be read otherwise)
    t.shim_bd(2, 4, address=0x8000_1000, nbytes=64)
    t.shim_push(2, txn.MM2S, 0, 4)
    t.write32(0x104, 8)
    t.cut()
    t.write32(0x108, 9)
    words = t.words()
    ps = txn.parts(words)
    assert len(ps) == 3
    ops = timeline._ops(words)
    flat = [(at + p, op) for at, n in ps for p, op in txn.op_offsets(words[at + 4:at + n])]
    assert ops == flat  # (the body word of each operation, in the words after the first header)
    assert len(ops) == sum(int(words[at + 2]) for at, _ in ps)
    pushes = list(timeline._pushes(words))
    assert [p.op for p in pushes] == [1, 4] and [int(words[p.bds[0][0]]) for p in pushes] == [64, 16]
    assert {p.op for p in pushes} <= {i for i, _ in enumerate(flat)}
    # a layout over the cut transaction: its operations per class and its bytes, each part read on its own
    layout = timeline.Layout(np.array([0, 2], np.int64), frozenset())
    layout.analyze(words, ("start", "body"))
    assert layout.ops["start"].get("bd", 0) == 1 and layout.ops["body"].get("bd", 0) == 1
    assert layout.host_bytes(words) == {"start": [256, 0], "body": [64, 0]}


def test_layouts() -> None:
    """Transactions of one kind with other operations (a step's sub-steps) keep their own segments' operations, their
    bytes come from their BDs as a step patches them, and the timeline keeps no transaction's words alive."""
    tl = _timeline()
    with tl:
        words = _step(_Op(), 1)
        more = _step(_Op(), 1, subs=(32, 32, 32))
    (shape,) = tl.shapes.values()
    a, b = tl._words[id(words)][2], tl._words[id(more)][2]
    assert a is not b and a.firsts[-1] < b.firsts[-1]
    b.analyze(more, shape.names)
    assert b.host_bytes(more)["_phase(gate)#0"] == [512 + 2 * 3 * 32, 512]
    bd = next(i for i, (name, f) in enumerate(txn.decode(more)) if name == "blockwrite" and f.get("data", [0])[0] == 8)
    at = txn.op_offsets(more[4:])[bd][0] + 4 + 4  # (its length word: 8 words, the first sub-step's fill)
    more[at] = 16
    assert b.host_bytes(more)["_phase(gate)#0"] == [512 + 2 * 3 * 32 + 32, 512]
    del words, more
    assert not tl._words


def test_restored() -> None:
    """Outside its ``with`` block, the instrumented methods (and the vision cache's functions) are their own again."""
    before = {k: vars(overlay.Sequence)[k] for k in ("__init__", "sync")}
    words_before, load_before = txn.Txn.words, vshell.load_state
    with _timeline():
        assert vars(overlay.Sequence)["sync"] is not before["sync"]
        assert vshell.load_state("dir", {}) is None  # (the vision networks built, not restored)
    assert {k: vars(overlay.Sequence)[k] for k in before} == before and txn.Txn.words is words_before
    assert vshell.load_state is load_before
    assert np.array_equal(_step(_Op(), 2), _step(_Op(), 2))


def test_slots_and_gate() -> None:
    """The core rows the options count leave their modules to themselves; a gated run starts with its counters off
    and turns them on in the gated class's segments only."""
    tl = _timeline("--cores", "3", "--cols", "4", "--gate", "_phase(down)*")
    assert all((s.module, s.col, s.row) != (npu_regs.CORE, 4, 3) for s in tl.pool)
    with tl:
        words = _step(_Op(), 1)
    ctrl = txn.tile_address(4, 3, npu_regs.CORE.ctrl[0])
    states = [f["value"] != 0 for name, f in txn.decode(words) if name == "write32" and f["addr"] == ctrl]
    assert states == [False, True, False, True]  # (off at the start; on in each layer's down)


def test_pushes() -> None:
    """A transaction's pushes: their chains' BDs (each one's words in the transaction), their repeats."""
    t = txn.Txn()
    t.shim_bd(2, 3, address=0x8000_0000, nbytes=256, next_bd=4)
    t.shim_bd(2, 4, address=0x8000_1000, nbytes=64)
    t.shim_push(2, txn.MM2S, 0, 3, repeat=3)
    t.shim_bd(2, 5, address=0x8000_2000, nbytes=32, packet=7)
    t.shim_push(2, txn.S2MM, 1, 5)
    words = t.words()
    a, b = timeline._pushes(words)
    assert (a.op, a.col, a.d, a.ch, a.repeat, len(a.bds)) == (2, 2, txn.MM2S, 0, 3, 2)
    assert (b.op, b.col, b.d, b.ch, b.repeat, len(b.bds)) == (4, 2, txn.S2MM, 1, 1, 1)
    assert [4 * int(words[bd[0]]) for bd in a.bds] == [256, 64] and words[b.bds[0][2]] & txn.BD_PACKET
    assert int(words[a.bds[1][1]]) == 0x8000_1000 and int(words[a.bds[0][2]]) & 0xFFFF == 0


@pytest.mark.parametrize("slots", [4, 8])
def test_control_pushes(slots: int) -> None:
    """The MoE routing's control packets (``route.packet_words``): the chains they push, each item's halves at the
    stride; a run that is not control packets: None."""
    stride = 0x1_0000
    items = [(7, 0, 1), (200, 1, 1), (3, 0, 0), (9, 0, 1), (11, 0, 1), (12, 0, 1), (40, 1, 1)][:7 if slots == 8 else 4]
    w = MR.packet_words(items, base=0x8001_0000_0000, stride=stride, slots=slots)
    chains = [items[:MR.MAX_ITEMS], items[MR.MAX_ITEMS:]] if slots == 8 else [items]
    got = timeline.control_pushes(w[:MR.PACKET_WORDS])
    assert got == [(txn.MM2S, 0, sum((h1 - h0 + 1) * stride for _, h0, h1 in chains[0]))]
    if slots == 8:
        assert timeline.control_pushes(w[MR.TASK2_AT:]) == [(txn.MM2S, 0, sum((h1 - h0 + 1) * stride
                                                                              for _, h0, h1 in chains[1]))]
    assert timeline.control_pushes(np.arange(1, 40, dtype=np.uint32)) is None


def test_resolve_range() -> None:
    """A hex range needs no build."""
    assert timeline.resolve(None, 4, 4, "0x1e0-0x590") == (0x1E0, 0x590, "0x1e0-0x590")


def test_resolve_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    """A function by name: the resident code's (a page's ELF lists those too), or a page's where no other page of the
    core has code; one where another page's code lies is refused."""
    resident = [(0x20, 0x400, "core_4_4"), (0x400, 0x800, "mm_q6k")]
    page = lambda fs, end: coredump.Image("p.elf", resident + fs, bytes(end - 0x800), code_at=0x800)
    pages = {"Q4_K": page([(0x800, 0x900, "pg_q4k"), (0x900, 0xA00, "mm_q4k")], 0xA00),
             "Q6_K": page([(0x800, 0x880, "pg_q6k"), (0x880, 0xC00, "mm_q6k_tail")], 0xC00),
             "Q8_0": page([(0x800, 0x810, "pg_q8")], 0x810)}
    monkeypatch.setattr(coredump, "_devices", lambda prj: {(4, 4): ("main",)})
    monkeypatch.setattr(coredump, "_core_elf", lambda prj, dev, c, r: "main.elf")
    monkeypatch.setattr(coredump, "_image", lambda path: coredump.Image(path, resident, bytes(0x800)))
    monkeypatch.setattr(coredump, "_page_image", lambda design, pg, name: pages[name])
    design = coredump.Design("/nonexistent", pages=(coredump.Pages(0x800, 0, ((4, 4),), tuple(pages)),))
    assert timeline.resolve(design, 4, 4, "mm_q6k") == (0x400, 0x800, "mm_q6k")
    with pytest.raises(ValueError, match="pages Q6_K of core"):
        timeline.resolve(design, 4, 4, "mm_q4k")  # (Q6_K's code lies there too; Q8_0's ends before it)
    with pytest.raises(ValueError, match="no function"):
        timeline.resolve(design, 4, 4, "mm_q5k")
