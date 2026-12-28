"""``artlite.coredump``: a hung dispatch's array state decoded from registers and from a dump (synthetic states, no
NPU), resolved against the paging probe's compiled design, and a deliberate hang on the NPU (slow: it costs a hang
detection, ~6 s)."""

import os

import numpy as np
import pytest

from artlite import coredump, npu_regs, txn
from artlite.elf_parser import read_object
from artlite.npu_regs import CORE_TILE, MEM_TILE, SHIM_TILE

_STALL_E, _ENABLE = 1 << 9, 1


def _bd_lock(t: npu_regs.TileMap, *, acq_id: int, acq_value: int) -> int:
    f = t.lock_word
    return 1 << f.valid | 1 << f.acq_enable | acq_id | (acq_value & 0x7F) << f.acq_value


def _rows() -> list[tuple[int, int, int, int]]:
    """A state on two columns: core (0, 2) lock-stalled with its MM2S 0 waiting for lock 5 (0); memtile (0, 1)'s S2MM
    2 starving on a BD that acquires its east neighbour's lock 2 (1); shim (1, 0)'s S2MM 0 with an invalid BD; core
    (1, 2) done."""
    rows = []
    for c in range(2):
        for r in range(6):
            regs = dict.fromkeys(npu_regs.hang_registers()[min(r, 2)], 0)
            if r >= 2:
                regs[npu_regs.CORE_STATUS] = 1 << 20  # (done)
            rows += [(c, r, a, v) for a, v in regs.items()]
    state = {(0, 2, npu_regs.CORE_STATUS): _ENABLE | _STALL_E, (0, 2, npu_regs.CORE_PC): 0x15A,
             (0, 2, npu_regs.CORE_SP): 0x70080, (0, 2, npu_regs.CORE_LR): 0x1E0,
             (0, 2, CORE_TILE.status_registers[2]): 2 | 1 << 2 | 1 << 19 | 3 << 24,
             (0, 2, CORE_TILE.bd_register(3, CORE_TILE.lock_word.word)): _bd_lock(CORE_TILE, acq_id=5, acq_value=-1),
             (0, 1, MEM_TILE.status_registers[2]): 2 | 1 << 4 | 1 << 19 | 40 << 24,
             (0, 1, MEM_TILE.bd_register(40, MEM_TILE.lock_word.word)): _bd_lock(MEM_TILE, acq_id=130, acq_value=-1),
             (1, 1, MEM_TILE.locks[0] + 2 * npu_regs.LOCK_STRIDE): 1,
             (0, 1, MEM_TILE.locks[0] + 3 * npu_regs.LOCK_STRIDE): 2,
             (1, 0, SHIM_TILE.status_registers[0]): 1 << 11 | 1 << 24}
    return [(c, r, a, state.get((c, r, a), v)) for c, r, a, v in rows]


def _dense(rows: list[tuple[int, int, int, int]], columns: int) -> np.ndarray:
    dump = np.zeros(columns * coredump.ROWS * coredump.TILE_BYTES // 4, np.uint32)
    for c, r, a, v in rows:
        dump[((c * coredump.ROWS + r) * coredump.TILE_BYTES + a) // 4] = v
    return dump


def test_decode() -> None:
    state = coredump.State(registers=np.array(_rows(), np.uint32))
    chs = {(ch.col, ch.row, ch.name): ch for ch in coredump.channels(state)}
    assert set(chs) == {(0, 2, "MM2S 0"), (0, 1, "S2MM 2"), (1, 0, "S2MM 0")}
    assert chs[0, 2, "MM2S 0"].lock == (0, 2, 5, -1) and chs[0, 2, "MM2S 0"].value == 0
    assert chs[0, 1, "S2MM 2"].lock == (1, 1, 2, -1) and chs[0, 1, "S2MM 2"].value == 1  # (ids 128-191: east)
    (core,) = [c for c in coredump.cores(state) if c.state != "done"]
    assert (core.col, core.row, core.state, core.flags) == (0, 2, "stalled", ["lock stall on its own tile"])
    text = coredump.report(state, note="test")
    for want in ("core (0, 2): lock stall on its own tile; PC 0x15a",
                 ("core tile (0, 2): DMA MM2S 0: running, BD 3; waits to acquire its BD's lock; its BD acquires lock 5 "
                  ">= 1, holds 0: not granted"),
                 ("memtile (0, 1): DMA S2MM 2: running, BD 40; no data comes (stream starvation); its BD acquires "
                  "lock 2 of (1, 1) >= 1, holds 1"),
                 "shim (1, 0): DMA S2MM 0: idle, BD 1; ERRORS BD invalid", "locks of tile (0, 1): 3:2"):
        assert want in text, (want, text)
    assert "2 columns: cores 7 done, 1 stalled; 3 DMA channels not idle" in text.splitlines()[0]


def test_dump_and_registers_agree() -> None:
    """A dump decodes as the registers read from it do."""
    rows = _rows()
    a = coredump.report(coredump.State(registers=np.array(rows, np.uint32)), note="x")
    b = coredump.report(coredump.State(dump=_dense(rows, 2)), note="x")
    assert a.replace("(registers:", "(dump:") == b


def test_save_load(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from artlite import cache

    monkeypatch.setattr(cache, "toolchain_dir", lambda *p: os.path.join(tmp_path, *p))
    state = coredump.State(registers=np.array(_rows(), np.uint32))
    d = coredump.Design("/x", ("op1_A",), (coredump.Pages(0x260, 0xFFE0, ((0, 2),), ("a", "b")),))
    for _ in range(coredump.KEEP + 2):
        path = coredump.save(state, [d], note="n")
    assert len(os.listdir(os.path.join(tmp_path, "hangs"))) <= coredump.KEEP
    again, designs, note = coredump.load(path)
    assert designs == [d] and note == "n"
    assert coredump.report(again, note=note) == coredump.report(state, note=note)


def test_annotate(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hang's note: the report, or why there is no state; once per error; never raising."""
    from artlite import cache

    monkeypatch.setattr(cache, "toolchain_dir", lambda *p: os.path.join(tmp_path, *p))

    class E(Exception):
        dump = None
        registers = np.array(_rows(), np.uint32)
        dump_note = "registers read"

    e = E()
    coredump.annotate(e, lambda: [coredump.Design("/nonexistent")])
    coredump.annotate(e, lambda: 1 / 0)
    (note,) = e.__notes__
    assert note.startswith("array state (registers: registers read)") and "core (0, 2)" in note
    e = E()
    e.registers, e.dump_note = None, "no array state: ARTLITE_HANG_DUMP is 0"
    coredump.annotate(e, [])
    assert e.__notes__ == ["array state: no array state: ARTLITE_HANG_DUMP is 0"]
    e = E()
    e.dump = np.zeros(5, np.uint32)  # (not a dump: the report fails, the note says so)
    coredump.annotate(e, [])
    assert e.__notes__[0].startswith("(no array state report")


@pytest.fixture(scope="module")
def probe() -> tuple:
    from tests.operators import test_paging as T

    op = T._compiled(T.PagingProbe())
    return op, T._link(op)


def test_resolve(probe: tuple) -> None:
    """The paging probe's cores (compile only): a PC in a function of the page the state word names, the stack, the
    loaded page; a dump's program memory against the ELF, and the buffers of a core that shares the pages."""
    op, pg = probe
    wd = os.path.dirname(op.program.insts_path)
    design = coredump.Design(wd, pages=(coredump.Pages.of(pg),))
    elf = read_object(os.path.join(wd, "design.mlir.prj", "page_0_2_b.elf"))
    entry = next(s for s in elf.symbols if s.is_function and s.value == pg.pages["b"].entries[0])
    resident = read_object(os.path.join(wd, "design.mlir.prj", "elfs_main_core_0_2", "elfs_main_core_0_2.elf"))
    stack = resident.address("_sp_start_value_DM_stack")
    rows = [(c, r, a, {npu_regs.CORE_PC: entry.value + 4, npu_regs.CORE_SP: stack + 0x40}.get(a, v)
             if (c, r) == (0, 2) else v) for c, r, a, v in [*_rows(), (0, 2, pg.state, pg.page_id("b"))]]
    text = coredump.report(coredump.State(registers=np.array(rows, np.uint32)), [design], note="t")
    core = next(ln for ln in text.splitlines() if ln.startswith("core (0, 2)"))
    assert f"PC {entry.value + 4:#x} = " in core and "+0x4" in core and "page b" in core, core
    assert "stack 64 of 1024 B" in core, core
    # SP past the stack: flagged, on a core that is done as well
    rows = [(c, r, a, stack + 0x800 if (c, r, a) == (0, 2, npu_regs.CORE_SP) else v) for c, r, a, v in rows]
    text = coredump.report(coredump.State(registers=np.array(rows, np.uint32)), [design], note="t")
    assert "OUTSIDE its stack" in text
    # a dump: program memory against the resident ELF and the page in the slot
    dump = _dense(rows, 2)
    code = resident.section(".text").data
    at = (2 * coredump.TILE_BYTES + npu_regs.CORE_TILE.program[0]) // 4
    dump[at:at + len(code) // 4] = np.frombuffer(code[:len(code) // 4 * 4], np.uint32)
    page = pg.pages["a"].code
    dump[at + pg.slot // 4:at + pg.slot // 4 + page.size] = page
    text = coredump.report(coredump.State(dump=dump), [design], note="t")
    core = next(ln for ln in text.splitlines() if ln.startswith("core (0, 2)"))
    assert "the slot holds page a, not page b" in core and "program memory differs" not in core, core
    # core (1, 2) runs page a too: its own buffers, not the ones of the core whose link the page is
    base = (coredump.ROWS + 2) * coredump.TILE_BYTES // 4
    dump[base + (npu_regs.CORE_TILE.program[0] + pg.slot) // 4:][:page.size] = page
    dump[base + pg.state // 4] = pg.page_id("a")
    assert pg.cores[0] == (0, 2)
    lines = coredump._buffer_words(coredump.State(dump=dump), [design], "pgt_st1_0", 1)
    assert f"core (1, 2) pgt_st1_0 at {0x70000 + pg.state:#x} (tile (1, 2) {pg.state:#x}): 00000001" in lines, lines


def test_running_core(probe: tuple) -> None:
    """A dump holds zeros for the 8 KB bank of program memory that a running core fetches from: they are no difference
    from the ELF and no other page. A stalled core's zeros are."""
    op, pg = probe
    wd = os.path.dirname(op.program.insts_path)
    design = coredump.Design(wd, pages=(coredump.Pages.of(pg),))
    code = read_object(os.path.join(wd, "design.mlir.prj", "elfs_main_core_0_2", "elfs_main_core_0_2.elf"))
    text = np.frombuffer(code.section(".text").data, np.uint32)
    page = pg.pages["b"].code
    at = (2 * coredump.TILE_BYTES + npu_regs.CORE_TILE.program[0]) // 4
    for status, bank, noted in ((_ENABLE, 0, False), (_ENABLE, 1, False), (_ENABLE | _STALL_E, pg.slot >> 13, True)):
        dump = _dense([*((c, r, a, status if (c, r, a) == (0, 2, npu_regs.CORE_STATUS) else v)
                         for c, r, a, v in _rows()), (0, 2, pg.state, pg.page_id("b"))], 2)
        dump[at:at + text.size] = text
        dump[at + pg.slot // 4:at + pg.slot // 4 + page.size] = page
        dump[at + 2048 * bank:at + 2048 * (bank + 1)] = 0
        lines = coredump.report(coredump.State(dump=dump), [design], note="t").splitlines()
        core = next(ln for ln in lines if ln.startswith("core (0, 2)"))
        assert ("the slot holds" in core or "program memory differs" in core) == noted, (status, bank, core)
        assert noted or "page b" in core, core


@pytest.mark.slow  # (a hang detection: ~6 s, dmesg's "TDR timeout detected")
def test_hang(probe: tuple) -> None:
    """A deliberate hang on the NPU (a shim S2MM task that no stream feeds, after a run that loaded page b): the
    DispatchError's report names the starving shim channel and every core's page; the context runs again after it."""
    from artlite import DispatchError
    from artlite.overlay import Transaction
    from tests.operators import test_paging as T

    op, pg = probe
    bench = T._Bench(op)
    bench.dev.watch_pages([pg])
    ring = {n: pg.slots(n, words=T.SW, n=T.NS) for n in pg.pages}
    bench.run([ring["b"], *T._cmds(10)])
    bench.dev.alloc("sink", 1 << 16)
    t = txn.Txn()
    t.token_controller(0, txn.S2MM, 0)
    t.shim_task(0, txn.S2MM, 0, 2, address=bench.dev.address("sink"), nbytes=4096, token=True)
    t.sync(col=0, direction=txn.S2MM, channel=0)  # (never completes)
    with pytest.raises(DispatchError) as info:
        bench.dev.dispatch(Transaction(bench.dev, t.words()))
    notes = "\n".join(getattr(info.value, "__notes__", ()))
    if "no array state" in notes:
        pytest.skip(notes)
    assert "shim (0, 0): DMA S2MM 0: running" in notes and "stream starvation" in notes, notes
    assert "lock stall on its own tile" in notes and "page b" in notes, notes
    bench.run([ring["a"], *T._cmds(10)])
    assert bench.res(4) == [pg.page_id("a")] * 32
