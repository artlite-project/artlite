"""The analyses the library program assembler runs on a configuration (operators/fused/: ``prune``, ``quiet``,
``bdelide``, ``trim``) and the pieces a library keeps (``PieceCache``), on hand-built transactions (no NPU)."""

import numpy as np
import pytest

from artlite import txn
from artlite.npu_regs import CORE_CONTROL_RESET, CORE_TILE, MEM_TILE, SHIM_TILE
from artlite.operators.fused import ctrlpkt, program, quiet, trim
from artlite.operators.fused.library import PieceCache, _Piece
from artlite.operators.fused.prune import prune


def ops(cfg: np.ndarray) -> list[tuple[int, int, int]]:
    """(operation, register, first value) of each operation of a configuration."""
    return [(op, int(cfg[p + 2]), int(cfg[p + 4])) for p, op in txn.op_offsets(cfg)]


def core(reg: int) -> int:
    return txn.tile_address(0, 2, reg)


def test_prune_locks_and_ports() -> None:
    """A lock written the value it holds (0 after the reset) is dropped, the stream switch ports a tile's writes set
    before any DMA starts become one blockwrite per range (the ports between them 0)."""
    t = txn.Txn()
    lock = CORE_TILE.locks[0]
    for value in (0, 3, 3):
        t.write32(core(lock), value)
    north, south = CORE_TILE.north0_master, CORE_TILE.south0_slave
    t.write32(core(north), 0x80000001)
    t.write32(core(north + 8), 0x80000002)
    t.write32(core(south), 0x80000000)
    t.write32(core(CORE_TILE.start_queues[2]), 1)  # (the DMA starts: later port writes stay single writes)
    t.write32(core(north + 4), 0x80000003)
    cfg = t.words()[4:]
    rest, left = prune(cfg)
    got = ops(rest)
    assert left == [] and [r for _, r, _ in got].count(core(lock)) == 1 and (txn.OP_WRITE, core(lock), 3) in got
    merged = [(op, r) for op, r, _ in got if op == txn.OP_BLOCKWRITE]
    assert merged == [(txn.OP_BLOCKWRITE, core(north))]
    p, _ = next(x for x in txn.op_offsets(rest) if int(rest[x[0] + 2]) == core(north))
    assert list(rest[p + 4:p + 7]) == [0x80000001, 0, 0x80000002]
    assert (txn.OP_WRITE, core(south), 0x80000000) in got and (txn.OP_WRITE, core(north + 4), 0x80000003) in got
    assert len(got) < len(ops(cfg))


def test_prune_core_control() -> None:
    """A core control write that leaves its value after the reset (Reset set, Enable clear) is dropped; the enable
    stays."""
    t = txn.Txn()
    t.maskwrite32(core(CORE_TILE.control[0]), 2, 3)
    t.maskwrite32(core(CORE_TILE.control[0]), 1, 1)
    rest, _ = prune(t.words()[4:])
    assert [(op, v) for op, _, v in ops(rest)] == [(txn.OP_MASKWRITE, 1)]


def test_split_core_enable() -> None:
    """A core's control writes go to its packets as the values they leave; its enable stays in the transaction, as
    the write of the value it leaves after them (a masked write without them)."""
    t = txn.Txn()
    for v, m in ((0, 1), (2, 2), (0, 2), (1, 1)):  # (aiecc's: disable, reset, unreset, enable)
        t.maskwrite32(core(CORE_TILE.control[0]), v, m)
    t.maskwrite32(txn.tile_address(0, 3, CORE_TILE.control[0]), 1, 1)  # (an enable alone)
    rest, moved = ctrlpkt.split(t.words()[4:])
    assert [(op, r, v) for op, r, v in ops(rest)] == [(txn.OP_WRITE, core(CORE_TILE.control[0]), 1),
                                                      (txn.OP_MASKWRITE, txn.tile_address(0, 3, CORE_TILE.control[0]), 1)]
    assert [(a, w.tolist()) for a, w in moved[(0, 2)]] == [(CORE_TILE.control[0], [v]) for v in (2, 2, 0)]


def bd(lock: int, *, enable: bool = True, value: int = 1) -> dict[int, int]:
    """A core tile's BD 0 with the acquire of ``lock`` (``value``: the value it needs)."""
    return {CORE_TILE.bd_register(0, 5): 1 << 25 | enable << 12 | (value & 0x7F) << 5 | lock}


def test_quiet_early() -> None:
    """A channel that sends before any lock release: its BD acquires no lock, a lock that is not the tile's own, or one
    whose value grants it already."""
    start = {CORE_TILE.start_queues[2]: 0}  # (the first MM2S channel starts BD 0)
    tile = (0, 2)
    assert not quiet.early({tile: {**start, **bd(3), CORE_TILE.own_lock_register(3): 0}})  # (waits for a release)
    assert quiet.early({tile: {**start, **bd(3), CORE_TILE.own_lock_register(3): 1}})  # (value 1: granted)
    assert quiet.early({tile: {**start, **bd(3, enable=False)}})  # (no acquire)
    assert not quiet.early({tile: bd(3)})  # (no channel starts)
    mem = {MEM_TILE.start_queues[6]: 2, MEM_TILE.bd_register(2, 7): 1 << 31 | 1 << 15 | 1 << 8 | 70}
    assert not quiet.early({(0, 1): mem}) and quiet.early({(0, 1): {**mem, MEM_TILE.own_lock_register(70): 1}})
    west = {**mem, MEM_TILE.bd_register(2, 7): 1 << 31 | 1 << 15 | 1 << 8 | 10}  # (a neighbour's lock)
    assert quiet.early({(0, 1): west})


def test_quiet_far() -> None:
    """A memory tile BD that acquires or releases a neighbour memory tile's lock (ids 0-63, 128-191)."""
    reg = MEM_TILE.bd_register
    own = 1 << 31 | 1 << 15 | 70
    assert not quiet.far({(0, 1): {reg(3, 7): own}})
    assert quiet.far({(0, 1): {reg(3, 7): 1 << 31 | 1 << 15 | 10}})  # (acquire of the west's)
    assert quiet.far({(0, 1): {reg(3, 7): 1 << 31 | 1 << 24 | 130 << 16}})  # (release of the east's)
    assert not quiet.far({(0, 1): {reg(3, 7): 1 << 24 | 130 << 16}})  # (not a valid BD)
    assert not quiet.far({(0, 1): {reg(3, 7): 1 << 31 | 130 << 16 | 70}})  # (no release value: no release)
    assert not quiet.far({(0, 2): {reg(3, 7): 1 << 31 | 1 << 15 | 10}})  # (a core tile's: other registers)
    # the BD of a RunOp's blockwrite
    run = txn.Txn()
    run.blockwrite(txn.tile_address(0, 1, reg(2, 0)), [0] * 7 + [1 << 31 | 1 << 15 | 10])
    words = run.words()[4:]
    assert quiet.far({}, program.Run(words, 1, np.zeros(0, np.int64)))


def test_quiet_dma_locks() -> None:
    w = 1 << 25 | 4 << 13 | 2 << 18 | 1 << 12 | 9  # (valid; acquires 9, releases 4)
    got = quiet.dma_locks({(0, 2): {CORE_TILE.bd_register(1, 5): w, CORE_TILE.bd_register(2, 5): w & ~(1 << 25) | 7},
                           (0, 1): {}})
    assert got == {(0, 2): {9, 4}}


def library(*entries: tuple[txn.Txn, txn.Txn]) -> np.ndarray:
    """A library ELF's control program (``program.Assembler``'s ``code``) of entries (configuration, RunOp)."""
    words = [np.zeros(4, np.uint32)]
    for e, (cfg, run) in enumerate(entries):
        words += [np.array([txn.OP_LOAD_PDI, e % 2, 0, 0], np.uint32), cfg.words()[4:], run.words()[4:]]
    return np.concatenate(words)


def two_cores(code: int, *writes: tuple[int, list[int]]) -> txn.Txn:
    """A configuration: ``writes`` (register, words), ``code`` in the program memory of the cores (0, 2) and (0, 3), and
    their enables."""
    t = txn.Txn()
    for reg, words in writes:
        t.blockwrite(reg, words)
    for r in (2, 3):
        t.blockwrite(txn.tile_address(0, r, CORE_TILE.program[0]), [code] * 8)
        t.maskwrite32(txn.tile_address(0, r, CORE_TILE.control[0]), 1, 1)
    return t


def test_neighbour_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    """After every entry of a design whose cores acquire a neighbour's lock, the cores are held in reset and the lock is
    flushed, though the census has the design under one entry only (the one whose device the others share); the array
    reset stays where that lock's tile has a DMA that takes it too."""
    monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
    run = txn.Txn()
    run.write32(core(CORE_TILE.locks[0]), 1)
    dma = (core(CORE_TILE.bd_register(0, CORE_TILE.lock_word.word)), [1 << 25 | 1 << 12 | 1])  # (acquires lock 1)
    code = library(*((two_cores(c, dma), run) for c in (1, 2, 1, 3)))
    asm = program.Assembler(code, [], [], {0: [((0, 3), (0, 2), 1)]})
    assert [b.design for b in asm.blocks] == [0, 1, 0, 3]
    lock, control = core(CORE_TILE.locks[0] + 16), CORE_TILE.control[0]
    want = [(txn.OP_WRITE, txn.tile_address(0, r, control), CORE_CONTROL_RESET) for r in (2, 3)] + \
        [(txn.OP_WRITE, lock, v) for v in (ctrlpkt.LOCK_FLUSH, 0)]
    assert [ops(asm._before(e, 1)[0]) for e in (0, 2, 3)] == [want, want, []]
    assert [asm._quiet(e, 1, {}) for e in (0, 2, 3)] == [False, False, True]


def test_far_designs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The array reset stays before and after a design with a memory tile BD on a neighbour's lock, in its configuration
    or in the RunOp of any of its entries (one whose own RunOp has none may run last)."""
    monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
    bd = (txn.tile_address(0, 1, MEM_TILE.bds[0]), [0] * 7 + [1 << 31 | 1 << 15 | 10])  # (acquires the west's lock 10)
    near, away = txn.Txn(), txn.Txn()
    near.write32(core(CORE_TILE.locks[0]), 1)
    away.blockwrite(*bd)
    entries = [(two_cores(1), away), (two_cores(1), near), (two_cores(2), near), (two_cores(3), near),
               (two_cores(4, bd), near)]
    asm = program.Assembler(library(*entries), [], [], {})
    assert [b.design for b in asm.blocks] == [0, 0, 2, 3, 4]
    assert [asm._quiet(p, e, {}) for p, e in ((0, 2), (1, 2), (2, 1), (2, 3), (3, 4), (4, 2))] == \
        [False, False, False, True, False, False]


def test_shared_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Entries with one configuration share its arrays, with the array reset and without; every array's packet BDs point
    at its packets in the placed buffer, and a program's PDI loads alternate."""
    monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
    run = txn.Txn()
    run.write32(core(CORE_TILE.locks[0]), 1)
    asm = program.Assembler(library(*((two_cores(c), run) for c in (1, 2, 1))), [], [])
    a, b, c = asm.blocks
    assert a.config is c.config and a.packets is c.packets and a.quiet is c.quiet and a.config is not b.config
    view, address = np.zeros(asm.packet_bytes // 4, np.uint32), 0x1_0000_0000
    asm.place(view, address)
    for held in (x for blk in asm.blocks for x in (blk, blk.quiet)):
        assert held.packets
        for w, p in held.packets:
            at = (int(held.config[w]) | int(held.config[w + 1]) << 32) - address >> 2
            assert np.array_equal(view[at:at + len(p)], p)
    words = asm.assemble([(e, []) for e in range(3)])
    assert [int(words[4 + p + 1]) for p, op in txn.op_offsets(words[4:]) if op == txn.OP_LOAD_PDI] == [0, 1, 0, 1]


def test_piece_cache() -> None:
    cache = PieceCache(100)
    items = [(0, [1])]
    piece = _Piece(items, np.zeros(10, np.uint32), 1, [3])
    assert cache.get(items, 0, 1, 0) is None
    cache.put(0, 1, 0, piece)
    assert cache.get(items, 0, 1, 0) is piece and cache.get(items, 0, 1, 1) is None
    assert cache.get(list(items), 0, 1, 0) is None
    cache.put(0, 1, 1, _Piece(items, np.zeros(20, np.uint32), 0, [3]))  # (40 + 80 B: over the limit: first dropped)
    assert cache.get(items, 0, 1, 0) is None and cache.get(items, 0, 1, 1) is not None
    assert cache.end(items, 0, 1) is None
    cache.note_end(items, 0, 1, 0.5)
    cache.note_end(items, 0, 1, 0.7)
    assert cache.end(items, 0, 1) == 0.5 and cache.end(list(items), 0, 1) is None


def test_host_params() -> None:
    """A core's parameter sync (a write32 of 0 into its word, the firmware's add from the scratchpad) becomes one write32
    whose value the host writes (its word and slot in ``params``; the BD address words after it moved); right after
    itself the RunOp leaves that write out (the lock write stays) and polls the queue before a shim push, and right after
    one of its design that wrote the word from another slot it keeps the write; a memory tile BD left out moves the
    parameter words after it."""
    from artlite.operators.fused.bdelide import Run, host_params

    word, lock = core(0xEE00), core(CORE_TILE.locks[0] + 16 * 8)

    def build(mem_bd: bool, slot: int = 3) -> tuple[Run, int, int]:  # (the RunOp, its shim BD's address word, its
        # operations)
        t = txn.Txn()
        if mem_bd:
            t.blockwrite(txn.tile_address(0, 1, MEM_TILE.bds[0]), [7, 0, 0, 0, 0, 0, 0, 0x8000])
        t.write32(word, 0)
        t._add([txn.OP_UPDATE | slot << 8 | txn.UPDATE_INCR << 16, 0, word])
        t.write32(lock, 1)
        t.blockwrite(txn.tile_address(0, 0, txn.SHIM_BD0), [64, 0, 0, 0, 0, 0, 0, 0])
        t.write32(txn.tile_address(0, 0, txn.QUEUE[txn.MM2S][0]), 0)
        words = t.words()[4:]
        bd = len(words) - 6 - 8 + 1
        return Run(words, t.n_ops, np.array([bd])), bd, t.n_ops

    raw, bd, n = build(False)
    run = host_params(raw)
    assert run.n_ops == n - 1 and run.bd_words[0] == bd - 3
    (v, slot), = run.params
    assert slot == 3 and v == 4 and run.words[v - 2] == word and [op for _, op in run.ops][:2] == [txn.OP_WRITE] * 2
    again = run.again(run)
    assert len(again.params) == 0 and txn.OP_UPDATE not in [op for _, op in again.ops]
    assert next(int(again.words[p + 2]) for p, op in again.ops if op == txn.OP_WRITE) == lock
    assert again.n_ops == run.n_ops - 1 + 1 and again.bd_words[0] == run.bd_words[0] - 6
    other = run.again(host_params(build(False, 4)[0]))  # (the word holds slot 4's value)
    assert other.n_ops == run.n_ops + 1 and other.bd_words[0] == run.bd_words[0]
    assert other.params.tolist() == [[v, 3]] and other.words[v - 2] == word and run.again(run) is again
    first = host_params(build(True)[0])
    state = np.full((64, 384), -1, np.int64)
    assert first.emit(state) is first
    out = first.emit(state)  # (the memory tile BD: held)
    assert out.n_ops == first.n_ops - 1 and out.params[0, 0] == v and out.bd_words[0] == run.bd_words[0]


def test_controller_ids() -> None:
    """A RunOp's maskwrites of its shim channels' controller ids, and the RunOp without them (its BD address words
    moved back); one without any is itself."""
    from artlite.operators.fused.bdelide import Run

    t = txn.Txn()
    t.maskwrite32(txn.tile_address(0, 0, txn.CTRL[txn.S2MM][0]), txn.CONTROLLER_ID << 8, 0x1F00)
    t.blockwrite(txn.tile_address(0, 0, txn.SHIM_BD0), [64, 0, 0, 0, 0, 0, 0, 0])
    t.maskwrite32(txn.tile_address(1, 0, txn.CTRL[txn.MM2S][1]), txn.CONTROLLER_ID << 8, 0x1F00)
    t.write32(txn.tile_address(0, 0, txn.QUEUE[txn.S2MM][0]), 0)
    words = t.words()[4:]
    run = Run(words, t.n_ops, np.array([7 + 4]))  # (the BD's first word)
    ids, bare = run.controller_ids
    assert ids == {(txn.tile_address(0, 0, txn.CTRL[txn.S2MM][0]), 0xF00, 0x1F00),
                   (txn.tile_address(1, 0, txn.CTRL[txn.MM2S][1]), 0xF00, 0x1F00)}
    assert [op for _, op in bare.ops] == [txn.OP_BLOCKWRITE, txn.OP_WRITE] and bare.n_ops == t.n_ops - 2
    assert bare.bd_words[0] == 4 and bare.words[bare.bd_words[0]] == 64
    assert bare.controller_ids == (frozenset(), bare)


def test_trim() -> None:
    """A configuration on known registers: a port blockwrite keeps its words from the first to the last that changes,
    a maskwrite of a known register becomes the write of its value or goes (on an unknown one it stays), a register
    written twice is compared with its first write, a shim BD's iteration word with a wrap is unknown after it,
    untracked operations stay; what it leaves is what the untrimmed configuration leaves; an enabled TileControl master
    port is seen in writes and in values."""
    masters = core(CORE_TILE.masters[0])
    mux, bd = txn.tile_address(0, 0, 0x1F000), txn.tile_address(0, 0, txn.SHIM_BD0)
    t = txn.Txn()
    vals = [0] * 23
    vals[0], vals[1], vals[3], vals[9] = 5, 6, 9, 7  # (known: 5 at 0, 0 elsewhere: words 1 .. 9 written)
    t.blockwrite(masters, vals)
    t.write32(core(CORE_TILE.program[0]), 0x1234)  # (untracked)
    t.write32(mux, 0x400)
    t.maskwrite32(mux, 0x400, 0xC00)  # (holds it: goes)
    t.maskwrite32(mux, 0x4000, 0xC000)  # (becomes a write of 0x4400)
    t.maskwrite32(mux + 4, 0x10, 0x30)  # (the demux: unknown, stays)
    t.blockwrite(bd, [64, 0, 0, 0, 0, 0, 1 << 20, 0])  # (an iteration wrap: word 6 unknown after it)
    t.write32(masters + 4, 6)  # (its first write's value: goes)
    cfg = np.concatenate([np.array([txn.OP_LOAD_PDI, 0, 0, 0], np.uint32), t.words()[4:]])
    known = trim.without(trim.reset(), [])
    known[trim.index(np.array([masters]))] = 5
    parsed = trim.parse(cfg)
    words, n = trim.trim(cfg, parsed, known)
    body = words[4:]
    got = [(op, int(body[p + 2]), body[p + 4:p + (int(body[p + 3]) >> 2 if op == txn.OP_BLOCKWRITE else 5)].tolist())
           for p, op in txn.op_offsets(body)]
    assert got == [(txn.OP_BLOCKWRITE, masters + 4, [6, 0, 9, 0, 0, 0, 0, 0, 7]),
                   (txn.OP_WRITE, core(CORE_TILE.program[0]), [0x1234]),
                   (txn.OP_WRITE, mux, [0x400]),
                   (txn.OP_WRITE, mux, [0x4400]),
                   (txn.OP_MASKWRITE, mux + 4, [0x10]),
                   (txn.OP_BLOCKWRITE, bd, [64, 0, 0, 0, 0, 0, 1 << 20, 0])], got
    assert n == 1 + len(got)
    after = trim.left(cfg, parsed, known)
    ix = lambda r: int(trim.index(np.array([r]))[0])
    assert after[ix(masters)] == 5 and after[ix(masters + 4)] == 6 and after[ix(masters + 36)] == 7
    assert after[ix(mux)] == 0x4400 and after[ix(mux + 4)] == trim.UNKNOWN
    assert after[ix(bd + 24)] == trim.UNKNOWN and after[ix(bd)] == 64 and after[ix(bd + 4)] == 0
    assert (trim.left(words, trim.parse(words), known) == after).all()  # (the trimmed one leaves the same)
    ctl = txn.tile_address(0, 0, SHIM_TILE.tile_ctrl_master)  # (an enabled TileControl master: control packets)
    t = txn.Txn()
    t.write32(ctl, 0xC0000009)
    assert trim.controls(t.words()[4:]) and not trim.controls(body)
    values = after.copy()
    values[ix(ctl)] = 0x80000000
    assert trim.controls(body[:0], values) and not trim.controls(body[:0], after)
