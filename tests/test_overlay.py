"""Host side of the transaction-run overlays (``artlite.txn``, ``artlite/overlay.py``): transaction encoding,
shim BD iteration, the task sequence. No NPU."""

import types
from pathlib import Path

import numpy as np
import pytest

from artlite import overlay, txn
from artlite.operators.design import COLS
from artlite.overlay import IDLE_S, OverlayDevice, PatchRows, Sequence, Transactions
from artlite.runtime import ContextArray


def test_txn_encoding() -> None:
    """A host-built transaction decodes to the operations that were added; BD words are found where
    shim_task says; a BD's dimensions."""
    t = txn.Txn()
    t.token_controller(3, txn.S2MM, 1)
    at = t.shim_task(3, txn.MM2S, 0, 5, address=0x1_8000_1000, nbytes=4096)
    t.shim_task(3, txn.S2MM, 1, 12, address=0x8000_2000, nbytes=128, token=True)
    t.sync(col=3, direction=txn.S2MM, channel=1)
    t.shim_bd(2, 7, address=0x8000_0000, nbytes=4 * 576 * 4 * 3, dims=(576, 4, 2304, 576))
    words = t.words()
    assert list(words[at:at + 3]) == [1024, 0x8000_1000, 1] == txn.bd_words(0x1_8000_1000, 4096)
    ops = txn.decode(words)
    assert [name for name, _ in ops] == ["maskwrite32", "blockwrite", "write32", "blockwrite", "write32", "sync",
                                         "blockwrite"]
    assert ops[1][1]["addr"] == txn.tile_address(3, 0, txn.SHIM_BD0 + 5 * txn.BD_BYTES)
    assert (ops[1][1]["data"][5] >> 20) & 0xF == 0 and (ops[1][1]["data"][5] >> 24) & 0xF == 2  # AxQoS 0, AxCache 2
    assert ops[1][1]["data"][3] == 0 and ops[1][1]["data"][4] & 0x3FFFFFFF == 0  # a contiguous BD
    assert ops[2][1] == {"addr": txn.tile_address(3, 0, txn.QUEUE[txn.MM2S][0]), "value": 5}
    assert ops[4][1]["value"] == (1 << 31) | 12
    assert ops[5][1] == {"direction": txn.S2MM, "row": 0, "col": 3, "nrow": 1, "ncol": 1, "channel": 1}
    d = ops[6][1]["data"]
    assert d[3] == 576 << 20 and d[4] & 0x3FFFFFFF == (4 << 20) | 2303 and d[5] == (2 << 24) | 575
    assert (d[5] >> 20) & 0xF == 0  # AxQoS stays 0
    # the stream of that BD: strips of 576 words from 4 regions 2304 words apart, then the next strips
    i = np.arange(576 * 4 * 3)  # (the stream's words in order: their word offsets from the BD's address)
    n0, n1, s1, s2 = 576, 4, 2304, 576
    off = i % n0 + i // n0 % n1 * s1 + i // (n0 * n1) * s2
    assert off[0] == 0 and off[575] == 575 and off[576] == 2304 and off[4 * 576] == 576 and off[-1] == 3 * 2304 + 3 * 576 - 1


def test_txn_bd_iteration() -> None:
    """A shim BD with iteration = (step, count): word 6 holds Iteration_Current 0, Iteration_Wrap
    count - 1 and Iteration_Stepsize step - 1 (a repeated task advances its address by step words per
    execution: the prefill's attention-output drain)."""
    t = txn.Txn()
    t.shim_bd(1, 12, address=0x8000_0000, nbytes=4 * 288, iteration=(1728, 12))
    t.shim_bd(1, 13, address=0x8000_0000, nbytes=4 * 288)
    (_, a), (_, b) = txn.decode(t.words())
    assert a["data"][6] == (11 << 20) | 1727 and a["data"][6] >> 26 == 0
    assert b["data"][6] == 0


def test_sequence() -> None:
    """Sequence: a channel never holds more than 4 tasks no wait covered (the 5th waits for its
    oldest: a poll of its status that leaves at most 2 incomplete), a BD is rewritten only after its task completed,
    a task carries a token only where a wait takes it (a wait covers its channel's earlier tasks: in-order
    completion), every token is taken, and sync(fills=True) leaves no task uncovered."""
    op = types.SimpleNamespace(ENDPOINTS={"A": (txn.MM2S, 0), "X0": (txn.MM2S, 1), "C": (txn.S2MM, 0)},
                               BD_BASE={"A": 0, "X0": 4, "C": 8}, BD_COUNT={}, PACKET={})
    seq = Sequence(op)
    for i in range(11):
        seq.fill("A", i % 2, 0x8000_0000 + 4096 * i, 4096)
        if i % 3 == 0:
            seq.fill("X0", 1, 0x9000_0000 + 1024 * i, 1024)
            seq.drain("C", i % 4, 0xA000_0000 + 512 * i, 512)
            seq.drain("C", i % 4, 0xA100_0000 + 512 * i, 512)
    seq.sync()  # (the drains)
    seq.fill("A", 0, 0x8000_0000, 4096, repeat=2)
    seq.sync(fills=True)
    queues = {txn.tile_address(c, 0, txn.QUEUE[d][ch]): (c, d, ch)
              for c in range(COLS) for d, ch in op.ENDPOINTS.values()}
    status = {txn.tile_address(c, 0, txn.QUEUE_STATUS[d][ch]): (c, d, ch)
              for c in range(COLS) for d, ch in op.ENDPOINTS.values()}
    queued: dict[tuple[int, int, int], list[tuple[int, bool]]] = {}  # (BD, token) of the tasks no wait covered
    pushes = tokens = waits = polls = 0
    for name, a in txn.decode(seq.words()):
        if name == "maskpoll32":  # (the channel's status: all but its newest k tasks complete)
            q = queued[status[a["addr"]]]
            assert a["value"] == 0 and len(q) == 4, "a poll of a channel that has room"
            del q[:len(q) - txn.QUEUE_POLL.index(a["mask"])]
            polls += 1
        if name == "write32" and a["addr"] in queues:
            q = queued.setdefault(queues[a["addr"]], [])
            bd, token = a["value"] & 0xF, bool(a["value"] >> 31)
            assert bd not in [b for b, _ in q], "a BD rewritten while its task is queued"
            q.append((bd, token))
            assert len(q) <= 4, "more than 4 queued tasks on a channel"
            pushes += 1
            tokens += token
        elif name == "sync":  # per column of the run: its tasks up to the first with a token complete
            for c in range(a["col"], a["col"] + a["ncol"]):
                q = queued[(c, a["direction"], a["channel"])]
                k = next((i for i, (_, t) in enumerate(q) if t), None)
                assert k is not None, "a wait without a token to take"
                del q[:k + 1]
                waits += 1
    assert pushes == 11 + 4 + 8 + 1 and not any(queued.values())
    assert tokens == waits < pushes and polls == 3, (tokens, waits, pushes, polls)


def test_sequence_inputs() -> None:
    """Sequence(inputs=("X",)): a sync first waits for the X fills (one wait per run of columns), so the
    next phase's X fills follow the drain wait without separate waits; the queue and token rules still hold."""
    op = types.SimpleNamespace(ENDPOINTS={"A": (txn.MM2S, 0), "X": (txn.MM2S, 1), "C": (txn.S2MM, 0)},
                               BD_BASE={"A": 0, "X": 4, "C": 8}, BD_COUNT={}, PACKET={})
    seq = Sequence(op, inputs=("X",))
    for c in range(COLS):
        seq.fill("A", c, 0x8000_0000 + 0x10000 * c, 1 << 20)
    for phase in range(9):
        for c in range(COLS):
            seq.fill("X", c, 0x9000_0000 + 4352 * phase, 4352)
        for c in range(COLS):
            seq.drain("C", c, 0xA000_0000 + 128 * (8 * phase + c), 128)
        seq.sync()
    seq.sync(fills=True)
    ops = txn.decode(seq.words())
    x_queue = {txn.tile_address(c, 0, txn.QUEUE[txn.MM2S][1]) for c in range(COLS)}
    x_waits = [a for name, a in ops if name == "sync" and a["direction"] == txn.MM2S and a["channel"] == 1]
    assert len(x_waits) == 9 and all(a["col"] == 0 and a["ncol"] == COLS for a in x_waits)
    after_drain_wait = False  # (the ops between a drain wait and the next X push: no X wait)
    for name, a in ops:
        if name == "sync":
            after_drain_wait = a["direction"] == txn.S2MM or (after_drain_wait and a["channel"] != 1)
            assert not (after_drain_wait and a["direction"] == txn.MM2S and a["channel"] == 1)
        elif name == "write32" and a["addr"] in x_queue:
            after_drain_wait = False


def _some_part(seq: Sequence, rows: PatchRows, number: int) -> int:
    """Up to 40 operations of a ``Sequence``, the same ones for a number: transfers of every form on shim and memtile
    channels, tasks of the array, waits, streams that take their first BDs again, a BD of the caller's. Returns the
    number."""
    rng = np.random.default_rng(number)
    pools = {(txn.MM2S, 1): range(40, 43), (txn.S2MM, 0): range(16, 18)}

    def fill_a(c: int) -> None:
        rows.append((seq.fill("A", c, 0x1_8000_0000 + 64 * int(rng.integers(1 << 20)), 4096), c, 0))

    for _ in range(rng.integers(40)):
        c, what = int(rng.integers(COLS)), rng.integers(12)
        address, repeat = 0x9000_0000 + 64 * int(rng.integers(1 << 20)), int(rng.integers(1, 4))
        if what < 3:
            fill_a(c)
        elif what < 5:
            rows.append((seq.fill("X", c, address, 4 * 576 * 4 * 3, (576, 4, 2304, 576), repeat, (1728, 12)), c, 1))
        elif what < 7:
            rows.append((seq.drain("C", c, address, 128, release=(3, 1) if repeat > 2 else None)[0], c, 2))
        elif what < 9:
            (direction, channel), pool = list(pools.items())[what - 7]
            seq.mem_task(c, direction, channel, pool, txn.mem_bd_words(addr=64 * repeat, nwords=16))
            if repeat > 2:
                seq.mem_sync(c, direction, channel)
        elif what == 9:  # (a task of the array's, then a host task that a wait can take)
            seq.device_task(c)
            fill_a(c)
        elif what == 10:
            seq.sync()
            seq.txn.shim_task(c, txn.MM2S, 1, 13, address=address, nbytes=64)
        else:
            seq.sync(fills=True)
            seq.restart("X", "C")
            assert seq.complete("X", c, keep=2) == ()
    if number % 2:
        seq.sync(fills=True)
    return number


def test_sequence_part(monkeypatch: pytest.MonkeyPatch) -> None:
    """``Sequence.part``: a transaction whose parts are copied from earlier ones has the words and the records of the same
    parts issued, wherever the channels' BDs are in their turn, whatever is queued before a part, with transfers outside
    the parts between them, and with parts of parts."""
    op = types.SimpleNamespace(ENDPOINTS={"A": (txn.MM2S, 0), "X": (txn.MM2S, 1), "C": (txn.S2MM, 0)},
                               BD_BASE={"A": 0, "X": 4, "C": 8}, BD_COUNT={"A": 3}, PACKET={"A": 1})
    pieces: dict = {}
    parts = issued = 0

    def build(number: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(1000 + number)
        seq, rows = Sequence(op, inputs=("X",)), PatchRows(3)
        if number % 2:
            seq.reserve("C")

        def part(k: int, inner: int | None) -> None:
            nonlocal parts
            parts += 1

            def issue() -> int:
                nonlocal issued
                issued += 1
                if inner is not None:
                    _some_part(seq, rows, 50 + k)
                    part(inner, None)
                return _some_part(seq, rows, k)

            assert seq.part(pieces, (k, inner), issue, rows) == k

        for c in range(COLS):  # (the shim's channels in use, their BDs at any place; the memtiles' too, or from a part on)
            for s in ("A", "X"):
                for _ in range(rng.integers(1, 5)):
                    seq.fill(s, c, 0x8000_0000, 64)
            seq.drain("C", c, 0x8000_0000, 64)
            for d, ch, pool in ((txn.MM2S, 1, range(40, 43)), (txn.S2MM, 0, range(16, 18))) if number % 3 else ():
                seq.mem_task(c, d, ch, pool, txn.mem_bd_words(addr=0, nwords=16))
        seq.sync(fills=True)
        for _ in range(12):
            part(int(rng.integers(6)), int(rng.integers(6)) if rng.integers(4) == 0 else None)
            if rng.integers(3) == 0:
                _some_part(seq, rows, int(rng.integers(100, 200)))
        seq.sync(fills=True)
        return seq.words(), rows.array()

    copied = [build(n) for n in range(60)]
    assert parts - issued > 300, f"{issued} of {parts} parts issued"  # (else copied)
    monkeypatch.setattr(Sequence, "part", lambda self, pieces, key, issue, *records: issue())
    for (words, rows), (words2, rows2) in zip(copied, [build(n) for n in range(60)], strict=True):
        np.testing.assert_array_equal(words, words2)
        np.testing.assert_array_equal(rows, rows2)


def test_overlay_idle_prologue(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OverlayDevice._fresh`` queues the prologue ahead of a dispatch when the device is stale, after another
    process's turn, and when its last dispatch ended ``IDLE_S`` ago (the NPU may have powered down: as often as the
    platform's wake takes, ``portable.WAKE_DISPATCHES``, all but the last blocking); not between dispatches that follow
    each other, unless other programs' contexts may run between them (``portable.FOREIGN_CONTEXTS``). A failed
    dispatch leaves the device stale, its notes on both transactions when the prologue was queued."""
    ran: list[tuple[str, str]] = []
    now, turns = [100.0], [0]
    fail = [False]

    def dispatch(buf: str, bufs: list, **spin: int) -> None:
        ran.append(("run", buf))
        if fail[0]:
            e = overlay.DispatchError("TIMEOUT (state 8)")
            e.health = None  # (no firmware report)
            raise e

    kernel = types.SimpleNamespace(dispatch=dispatch, dispatch_async=lambda buf, bufs, **n: ran.append(("queue", buf)),
                                   dispatch_wait=lambda **spin: ran.append(("wait", "")))
    dev = object.__new__(OverlayDevice)
    dev._prog = types.SimpleNamespace(kernel=lambda: kernel, array=ContextArray(),  # (its hardware context's)
                                      build=types.SimpleNamespace(path="model"))
    dev.buffers = {"W": object()}
    dev._prologue = types.SimpleNamespace(buffer="prologue", words=np.zeros(4, np.uint32))
    dev._submitted = None
    dev.stale, dev._turns, dev._last = True, 0, now[0]
    step = types.SimpleNamespace(buffer="step", durations=[], spin_after_us=lambda: -1, words=np.zeros(4, np.uint32))
    monkeypatch.setattr(overlay.portable, "FOREIGN_CONTEXTS", False)
    monkeypatch.setattr(overlay.portable, "uptime", lambda: now[0])
    monkeypatch.setattr(overlay._native, "turn_foreign", lambda: turns[0])
    monkeypatch.setattr(overlay._native, "turn_enter", lambda: None)
    monkeypatch.setattr(overlay._native, "turn_leave", lambda: None)
    pro, run = [("queue", "prologue")], [("run", "step")]

    def go(after: float) -> list[tuple[str, str]]:
        ran.clear()
        now[0] += after
        dev.dispatch(step)
        return list(ran)

    for wake in (1, 2):
        monkeypatch.setattr(overlay.portable, "WAKE_DISPATCHES", wake)
        dev.stale = True
        assert go(0.1) == pro + run  # (stale)
        assert go(IDLE_S / 2) == run
        turns[0] += 1
        assert go(0.1) == pro + run  # (another process's turn)
        assert go(IDLE_S) == [("run", "prologue")] * (wake - 1) + pro + run  # (idle)
        assert go(0.1) == run
    other = object.__new__(OverlayDevice)  # (another device of the hardware context, a drafter's: stale with it)
    other._prog = dev._prog
    other.stale = True
    assert go(0.1) == pro + run and not other.stale

    # designs that take turns in the context (``beside``): a design's prologue (its swap) after another's dispatch
    other._prog = types.SimpleNamespace(kernel=lambda: kernel, array=dev._prog.array,
                                        build=types.SimpleNamespace(path="drafter"))
    other.buffers, other._submitted, other._turns, other._last = {}, None, turns[0], now[0]
    other._prologue = types.SimpleNamespace(buffer="swap", words=np.zeros(4, np.uint32))
    dev._prog.array.designs = dict.fromkeys(("model", "drafter"))
    dev._turned = other._turned = 2
    assert go(0.1) == run  # (it holds the model's)
    ran.clear()
    other.dispatch(step)
    other.dispatch(step)
    assert ran == [("queue", "swap"), *run, *run]
    assert go(0.1) == pro + run and go(0.1) == run
    dev._prog.array.designs, dev._turned = {}, 0
    monkeypatch.setattr(overlay.portable, "FOREIGN_CONTEXTS", True)  # (Windows)
    assert go(0.1) == pro + run and go(0.1) == pro + run
    ran.clear()
    dev.submit(step)
    dev.wait()
    assert ran == [*pro, ("queue", "step"), ("wait", "")]
    fail[0] = True
    with pytest.raises(overlay.DispatchError) as e:
        go(0.1)
    assert dev.stale and len(e.value.__notes__) == 2 and "queued ahead" in e.value.__notes__[0]
    fail[0] = False
    monkeypatch.setattr(overlay.portable, "FOREIGN_CONTEXTS", False)
    assert go(0.1) == pro + run and go(0.1) == run  # (stale after the failure)
    dev._prologue = None  # (a design that keeps nothing on the array)
    assert go(10 * IDLE_S) == run


def test_kept_transactions_reclaim(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full device heap that cannot grow (``overlay._reclaim``, the shim's hook: one thing freed per call) gets what
    ``heap_spare`` named first, then the kept transactions of all owners, the least recently used first; a read marks
    a key used, a key given up is no longer there."""
    monkeypatch.setattr(Transactions, "all", set())  # (this test's owners alone)
    spared: list[str] = []
    pieces = ["pair"]
    monkeypatch.setattr(overlay, "_SPARE", [lambda: bool(pieces) and bool(spared.append(pieces.pop()) or True)])
    model, drafter = Transactions(), Transactions()
    model["s1"], drafter["d1"], model["s2"], drafter["d2"] = "S1", "D1", "S2", "D2"
    assert model["s1"] == "S1" and list(model) == ["s2", "s1"] and len(model) == 2  # (s1 used: s2 the older)
    assert overlay._reclaim() and spared == ["pair"]  # (the named buffers first)
    order = []
    while overlay._reclaim():
        order.append(sorted(set(model) | set(drafter)))
    assert order == [["d2", "s1", "s2"], ["d2", "s1"], ["s1"], []]  # (d1, s2, d2, s1: by last use)
    assert "s1" not in model and not len(model) and not overlay._reclaim()
    model["s1"] = "again"  # (its owner builds it again)
    assert model["s1"] == "again"


def test_kept_transactions_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """An owner with ``release`` (a decode's steps) keeps its keys when the heap is full: the least recently used one's
    transactions are released (their words kept on the host), never one that its device runs, across owners by last
    use; released keys are kept whatever their number, and a key kept again holds heap again."""
    monkeypatch.setattr(Transactions, "all", set())
    monkeypatch.setattr(overlay, "_SPARE", [])
    monkeypatch.setattr(Transactions, "HOST_KEYS", 1)

    class Tr:
        def __init__(self) -> None:
            self.running, self.released = False, False

        def release(self) -> None:
            self.released = True

    steps, other = Transactions(release=lambda v: [v]), Transactions()
    a, b, c = Tr(), Tr(), Tr()
    steps["a"], other["x"], steps["b"], steps["c"] = a, "X", b, c
    a.running = True
    assert overlay._reclaim() and list(other) == [] and not b.released  # (a runs: the other owner's x is the oldest)
    assert overlay._reclaim() and not a.released and b.released and steps.held() == 2
    assert overlay._reclaim() and c.released
    assert not overlay._reclaim() and list(steps) == ["a", "b", "c"]  # (a runs: nothing more to free)
    a.running = False
    assert overlay._reclaim() and a.released and not steps.held() and len(steps) == 3
    steps["b"] = b
    assert steps.held() == 1 and overlay._reclaim() and not steps.held()


def test_streamed_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys kept with ``heap`` False (their transactions ``Streamed``) are never given up for the heap's room, and an
    owner keeps at most ``HOST_KEYS`` of them, the least recently used going first; ``streamed`` makes a program's
    transactions all streamed once one is (the others' words copied)."""
    monkeypatch.setattr(Transactions, "all", set())
    monkeypatch.setattr(overlay, "_SPARE", [])
    monkeypatch.setattr(Transactions, "HOST_KEYS", 2)
    dit = Transactions()
    dit.keep("a", "A", heap=False)
    dit["r"] = "R"
    dit.keep("b", "B", heap=False)
    assert dit["a"] == "A" and dit.held() == 1  # (a used: b the older host key)
    dit.keep("c", "C", heap=False)
    assert list(dit) == ["r", "a", "c"]  # (b gone: two host keys at most)
    assert overlay._reclaim() and list(dit) == ["a", "c"] and not overlay._reclaim()

    class Resident:
        words = txn.Txn().words()

    trs, heap = overlay.streamed([Resident(), Resident()])
    assert heap and all(isinstance(t, Resident) for t in trs)
    t = txn.Txn()
    t.write32(txn.tile_address(0, 2, 0x1000), 7)
    words = t.words()
    trs, heap = overlay.streamed([Resident(), overlay.Streamed(words)])
    assert not heap and all(isinstance(t, overlay.Streamed) for t in trs)
    assert np.array_equal(trs[0].words, Resident.words) and trs[0].words is not Resident.words
    assert np.array_equal(trs[1].words, words)


def test_process_memory() -> None:
    """``portable.process_memory``: the RAM the process holds and its peak, which memory the process touches raises;
    ``portable.uptime`` goes on."""
    held, peak = overlay.portable.process_memory()
    assert 0 < held <= peak
    block = bytearray(64 << 20)
    block[::4096] = bytes(len(block) // 4096)
    more, peak2 = overlay.portable.process_memory()
    assert peak2 >= peak and peak2 >= held + (32 << 20) and more <= peak2
    t = overlay.portable.uptime()
    assert overlay.portable.uptime() >= t > 0


HALO = ("0x1022", "0x17f0", "0x11")


@pytest.mark.parametrize(("ids", "blocks", "small"), [
    (HALO, (0, 0), True), (HALO, (1023, 3583), True), (HALO, (1024, 3584), False), (HALO, None, True),
    (("0x1022", "0x17f0", "0x10"), (0, 0), False),  # Strix Point
    (("0x1022", "0x17f0", "0x20"), (0, 0), False),  # Krackan Point
    (("0x8086", "0x17f0", "0x11"), (0, 0), False)])
def test_weights_in_small_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ids: tuple[str, str, str],
                                blocks: tuple[int, int] | None, small: bool) -> None:
    """A weight image asks for 4 KB pages on Strix Halo alone, whichever of the machine's accelerators the NPU is, and
    there only where the free blocks of 2 MB and more (``blocks``: of 2 MB, of 4 MB) hold less than it (12 GB) and
    ``HUGE_SPARE``: a ``WeightBuffer``'s and those among an overlay's buffers."""
    other = ("0x8086", "0x643e", "0x04")  # (another accelerator before the NPU and one after it, in either order)
    for name, values in (("accel0", other), ("accel1", ids), ("accel2", other)):
        (tmp_path / name / "device").mkdir(parents=True)
        for key, value in zip(("vendor", "device", "revision"), values, strict=True):
            (tmp_path / name / "device" / key).write_text(value + "\n")
    (tmp_path / "accel3").mkdir()  # (one that tells nothing)
    if blocks is not None:  # (many free blocks of up to 1 MB: they do not count)
        (tmp_path / "buddyinfo").write_text(
            "Node 0, zone      DMA      1      1      1      0      1      0      1      1      0      0      0 \n"
            f"Node 0, zone   Normal {'9999 ' * 9}{blocks[0]} {blocks[1]} \n")
    rule = overlay.weights_in_small_pages(12 << 30, accel=str(tmp_path), buddyinfo=str(tmp_path / "buddyinfo"))
    assert rule == small
    asked = []

    class Host:
        def alloc_user_buffer(self, size: int, small_pages: bool) -> types.SimpleNamespace:
            asked.append((size, small_pages))
            return types.SimpleNamespace(size=size, map=lambda: np.zeros(size, np.uint8))

        def alloc_host_buffers(self, sizes: list[int], small_pages: list[int]) -> list[types.SimpleNamespace]:
            asked.append((sizes, small_pages))
            return [types.SimpleNamespace(size=n) for n in sizes]

    monkeypatch.setattr(overlay, "Device", Host)
    monkeypatch.setattr(overlay, "weights_in_small_pages", lambda nbytes: rule and nbytes == 4096)
    overlay.WeightBuffer(types.SimpleNamespace(nbytes=4096, pack=lambda out, threads: None)).wait()
    assert asked == [(4096, small)]
    sizes = {"KV": 16, "W": 4096, "ACT": 32, "DW": 8192}
    for xrt, want in ((False, [(4096, small), (8192, False), ([16, 32], [1])]), (True, [([16, 4096, 32, 8192], [2])])):
        monkeypatch.setattr(overlay.backend, "XRT", xrt)  # (XRT: one region for all of them)
        asked.clear()
        dev = types.SimpleNamespace(buffers={}, device=Host())
        OverlayDevice.alloc_all(dev, sizes)
        assert asked == want and {name: b.size for name, b in dev.buffers.items()} == sizes
