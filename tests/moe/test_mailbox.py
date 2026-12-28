"""The waits of an expert pool's decode steps (``artlite.moe.mailbox``). Without the NPU: the host's answers to routings
written as the helper cores write them (``routed``), steps given up, and a step's transaction walked as the shim's DMA
runs its waits. On the NPU: the steps of model slices on a pool, the host late in every one of them, bit for bit the
resident image's."""

import threading
import time
from collections.abc import Callable
from typing import ClassVar

import numpy as np
import pytest

from artlite import _native, overlay, txn
from artlite.decode import route as MR
from artlite.decode.protocol import M_ITEM, M_NITEM, XB
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.moe import mailbox as MB
from artlite.operators.design import COLS

from ..model_files import require, size_gguf
from .late import Late
from .routed import ACT, Items, Recorded, Routed, held

E, C = 64, 24


def routing(slots: int) -> Items:
    """Nine experts on the columns: one each, the last one's halves on columns 0 and 1 (8 slots: a second chain on column
    2)."""
    U = [40, 3, 17, 60, 8, 21, 33, 50, 12]
    items = [[(U[c], 0, 1)] for c in range(COLS)]
    items[0].append((U[-1], 0, 0))
    items[1].append((U[-1], 1, 1))
    if slots == 8:
        items[2] += [(e, 0, 1) for e in (1, 2, 4, 5, 6)]
    return items


def used(items: Items) -> list[int]:
    return sorted({e for col in items for e, _, _ in col})


def unused() -> None:
    """(a step that is not to run again)"""
    raise AssertionError("the step runs again")


@pytest.mark.parametrize("slots", [4, 8])
def test_answer(slots: int) -> None:
    """The answer to a layer's wait: the routing's experts resident (the misses packed in id order), every packet's
    address its expert's slot (the packets of ``route_ref.packet_words`` for the slots in place of the experts, the
    stream's packet bits kept), then the go; the layer before it, whose packets the array has read, says wait again."""
    pool = Recorded(C=C, E=E)
    r = Routed(pool, slots=slots)
    items = routing(slots)
    r.mailbox.box.begin(1)
    assert [r.says(L) for L in (0, 3)] == [MB.T, MB.T]
    for k, L in enumerate((0, 3)):
        r.write(L, items)
        assert r.mailbox._answer(k, L)
        slot = {e: s for s, e in enumerate(used(items), k * len(used(items)))}  # (empty ones, of the group's)
        for c, want in enumerate(r.packets(L, [[(slot[e] - k * C, h0, h1) for e, h0, h1 in col] for col in items])):
            assert np.array_equal(r.words(L, c)[:len(want)], want), (L, c)
        assert pool.done[k] == (L, [(e, pool.slot_at(L, slot[e])) for e in used(items)])
        assert r.says(L) == MB.P
    assert r.says(0) == MB.T and all(r.words(0, c)[MR.rbuf_meta(r.chains) + M_NITEM] == 0xFFFFFFFF for c in range(COLS))


@pytest.mark.parametrize(("at", "word", "match"), [("count", 6, "items"), ("item", 64, "item"), ("item", 1 << 10, "item")])
def test_bad_routing(at: str, word: int, match: str) -> None:
    """Words that are no routing's: more items than a column has, an expert past the layer's, other bits in an item."""
    r = Routed(Recorded(C=C, E=E))
    r.mailbox.box.begin(1)
    r.write(0, routing(4))
    r.words(0, 5)[MR.rbuf_meta(1) + (M_NITEM if at == "count" else M_ITEM)] = word
    with pytest.raises(_native.Error, match=match):
        r.mailbox._answer(0, 0)


def test_late(monkeypatch: pytest.MonkeyPatch) -> None:
    """A step whose waits took longer than the bound, summed over its layers, runs again, with ``again`` before each
    further run: the experts packed in the run given up are resident in the next one, which gets further. The array is
    released and waited for each time, its prologue due (``stale``: the system may have slept)."""
    monkeypatch.setattr(MB, "BOUND_US", 300_000)
    pool = Recorded(C=C, E=E, layers=(0, 1, 2))
    r = Routed(pool)
    r.step = dict.fromkeys(pool.layers, routing(4))
    pack = pool.pack

    def slow(*args: object, **kw: object) -> float:
        time.sleep(0.2)  # (a miss: one layer's within the bound, two layers' not)
        return pack(*args, **kw)

    monkeypatch.setattr(pool, "pack", slow)
    again: list[int] = []
    r.mailbox.run(None, 1, lambda: again.append(r.runs))
    assert (r.runs, r.waits, again, pool.void) == (2, 1, [1], 1) and r.dev.stale  # (layers 0 and 1, then 2 alone)
    assert [L for L, _ in pool.done] == [0, 1, 2] and r.says(2) == MB.P
    r.dev.stale = False
    r.mailbox.run(None, 1, unused)
    assert (r.runs, r.waits, pool.void, len(pool.done)) == (3, 1, 1, 3) and not r.dev.stale  # (all resident)


def test_never(monkeypatch: pytest.MonkeyPatch) -> None:
    """A step that is late in every run gives up after a run per layer and ``RUNS`` more."""
    monkeypatch.setattr(MB, "BOUND_US", 0)
    r = Routed(Recorded(C=C, E=E))
    r.step = dict.fromkeys(r.pool.layers, routing(4))
    with pytest.raises(RuntimeError, match=f"in {2 + MB.RUNS} runs"):
        r.mailbox.run(None, 1, lambda: None)
    assert r.runs == r.waits == r.pool.void == 2 + MB.RUNS


def test_hang(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dispatch that writes no routing (it failed or hangs): the host gives up, every line says go, and the wait for
    the dispatch raises its error."""
    monkeypatch.setattr(MB, "TIMEOUT_US", 20_000)
    r = Routed(Recorded(C=C, E=E))
    r.step = {0: routing(4)}  # (layer 3's never comes)

    def failed() -> None:
        raise ConnectionError

    monkeypatch.setattr(r.dev, "wait", failed)
    with pytest.raises(ConnectionError):
        r.mailbox.run(None, 1, unused)
    assert (r.runs, r.pool.void, len(r.pool.done)) == (1, 0, 1) and [r.says(L) for L in (0, 3)] == [MB.P, MB.P]


def test_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """A step waits for the pool's worker (a prefill's last copies into the slots) before its dispatch, and gives a layer's
    file pages back after its go, before the next layer's answer."""
    pool = Recorded(C=C, E=E)
    r = Routed(pool)
    r.step = dict.fromkeys(pool.layers, routing(4))
    log: list[object] = []
    pack, go = pool.pack, r.mailbox._answer
    monkeypatch.setattr(pool, "pack", lambda L, *a, **kw: log.append(("pack", L)) or pack(L, *a, **kw))
    monkeypatch.setattr(pool, "release", lambda: log.append("release"))
    monkeypatch.setattr(r.mailbox, "_answer", lambda k, L: go(k, L) and (log.append(("go", L)) or True))
    gate = threading.Event()
    pool._submit(lambda: gate.wait(10) and 0.0)
    step = threading.Thread(target=r.mailbox.run, args=(None, 1, unused))
    step.start()
    step.join(0.1)
    assert step.is_alive() and not r.runs
    gate.set()
    step.join()
    assert r.runs == 1 and log == ["release", ("pack", 0), ("go", 0), "release", ("pack", 3), ("go", 3)]


def test_naps() -> None:
    """The host naps until shortly before a routing came in the last steps of as many tokens: once 8 steps of 4 tokens
    had theirs after 20 ms, the next one's wait takes little of a CPU, the first step of one token polls all along. A
    routing that comes earlier than in the last steps is answered within a nap, and the next steps' naps end before it."""
    r = Routed(Recorded(C=C, E=E, layers=(0,)))
    items = routing(4)

    def step(S: int, after: float) -> tuple[float, float]:
        """The host's CPU time for a step of S tokens whose routing comes after ``after`` s, and its answer's delay."""
        came: list[float] = []

        def array() -> None:
            time.sleep(after)
            came.append(time.perf_counter())
            r.write(0, items)

        r.mailbox.box.begin(S)
        writer = threading.Thread(target=array)
        writer.start()
        t0 = time.thread_time()
        assert r.mailbox._answer(0, 0)
        cpu, now = time.thread_time() - t0, time.perf_counter()
        writer.join()
        return cpu, now - came[0]

    for _ in range(8):
        step(4, 0.02)
    assert min(step(4, 0.02)[0] for _ in range(3)) < 0.004
    assert step(1, 0.02)[0] > 0.01
    assert min(step(4, 0.005)[1] for _ in range(3)) < 0.002


def test_forget(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception out of a layer's packs (Ctrl+C) releases the array and waits for it; the step's experts of that layer
    whose packs it cut, are in no slot, the others stay. Every line of the next step says wait, also when the
    exception came after the step's last go."""
    pool = Recorded(C=C, E=E)
    r = Routed(pool)
    assert r.serve(3, [3, 9]) == [0, 1]
    r.step = dict.fromkeys(pool.layers, routing(4))
    pack = pool.pack

    def interrupted(L: int, *args: object, **kw: object) -> float:
        if L == 3:
            raise KeyboardInterrupt
        return pack(L, *args, **kw)

    monkeypatch.setattr(pool, "pack", interrupted)
    with pytest.raises(KeyboardInterrupt):
        r.mailbox.run(None, 1, unused)
    assert (r.runs, r.waits, pool.void) == (1, 1, 0) and r.dev.stale and [r.says(L) for L in (0, 3)] == [MB.P, MB.P]
    assert held(pool, 3) == {3: 0, 9: 1} and sorted(held(pool, 0)) == used(routing(4))
    pool.forget(3)  # (again, as after an exception before layer 3's answer: the packs since are another layer's)
    pool.missed[0] = [3, pool.slot[0][3]]
    pool.forget(3)
    assert held(pool, 3) == {3: 0, 9: 1} and sorted(held(pool, 0)) == used(routing(4))
    monkeypatch.setattr(pool, "pack", pack)
    r.mailbox.run(None, 1, unused)
    assert pool.done[-1] == (3, [(e, pool.slot_at(3, int(pool.slot[3][e]))) for e in used(routing(4)) if e != 3])

    def last(L: int, n: int, m: int) -> None:  # (no layer misses: after its go)
        if L == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(pool, "served", last)
    with pytest.raises(KeyboardInterrupt):
        r.mailbox.run(None, 1, unused)
    assert [r.says(L) for L in (0, 3)] == [MB.P, MB.P]
    r.mailbox.box.begin(1)
    assert [r.says(L) for L in (0, 3)] == [MB.T, MB.T]


# ----------------------------------------------------------------------
# A step's waits as the shim runs them
# ----------------------------------------------------------------------


class _Op:
    """A decode design's streams."""

    ENDPOINTS: ClassVar[dict[str, tuple[int, int]]] = {"A": (txn.MM2S, 0), "X": (txn.MM2S, 1), "C": (txn.S2MM, 0)}
    BD_BASE: ClassVar[dict[str, int]] = {"A": 0, "X": 4, "C": 8}
    BD_COUNT: ClassVar[dict[str, int]] = {"A": 3}
    PACKET: ClassVar[dict[str, int]] = {"X": 3}


def _step(r: Routed, tasks: int) -> np.ndarray:
    """A step's transaction, its MoE layers alone: each one's transfers around its wait (its packets ``tasks`` control
    tasks), as ``moe.steps`` orders them."""
    mb, seq = r.mailbox, overlay.Sequence(_Op(), inputs=("X",))
    mb.start(seq)
    for L in r.pool.layers:
        seq.restart("X", "C")
        for c in range(COLS):
            seq.fill("X", c, 0x1000_0000, XB)
            seq.drain("C", c, 0x2000_0000, 1024, release=(MR.LOCK_CP, 1))
        mb.arm(seq, L)
        for c in range(COLS):
            seq.fill("X", c, 0x3000_0000, 2 * XB)
            seq.fill("X", c, 0x3000_1000, XB)
            seq.fill("X", c, 0x4000_0000, XB, acquire=(MR.LOCK_CP, 1))
            mb.hold(seq, c, ACT + r.cp[L] + c * r.pitch, tasks)
        seq.restart("X", "C", done=True)
        for c in range(COLS):
            seq.device_done(c)
    return seq.txn.words()


class _Shim:
    """A column's shim, its MM2S1 tasks run in the order of their pushes: a task's words from ACT that carry control
    packets write its registers (BDs, pushes), as TileControl does. ``read``: called at each read of a layer's line."""

    def __init__(self, r: Routed, read: Callable[["_Shim", int], None]):
        self.r, self.read = r, read
        self.bds: dict[int, list[int]] = {}
        self.loads: dict[int, int] = {}  # (a BD's loads since its last write: its iteration's current step)
        self.ran: list[list[int]] = []  # (per layer the control tasks' addresses)
        self.turns: list[int] = []  # (per layer the reads of its line)

    def write(self, reg: int, data: list[int]) -> None:
        if reg == txn.QUEUE[txn.MM2S][1]:
            self.queue.extend(d & 15 for d in data)
        elif txn.SHIM_BD0 <= reg < txn.SHIM_BD0 + txn.BD_BYTES * txn.SHIM_BDS:
            bd, k = divmod(reg - txn.SHIM_BD0, txn.BD_BYTES)
            self.bds.setdefault(bd, [0] * 8)[k // 4:k // 4 + len(data)] = data
            self.loads[bd] = 0

    def run(self, bd: int) -> None:
        self.queue = [bd]
        while self.queue:
            bd = self.queue.pop(0)
            w = self.bds[bd]
            step, count = (w[6] & 0xFFFFF) + 1, (w[6] >> 20 & 63) + 1
            a = (w[1] | (w[2] & 0xFFFF) << 32) + 4 * step * (self.loads[bd] % count) - ACT
            self.loads[bd] += 1
            if bd in (MB.P, MB.P2) and w[2] & txn.BD_PACKET == 0:  # (the packets: the layer's experts run)
                self.ran[-1].append(a + ACT)
                if w[7] & txn.BD_USE_NEXT:
                    self.queue.insert(0, w[7] >> 27 & 15)
                continue
            if not 0 <= a < self.r.act.size:  # (an X object)
                continue
            if bd == MB.M:
                self.turns[-1] += 1
                assert self.turns[-1] <= MB.INNER * MB.OUTER, "a wait without an end"
                self.read(self, len(self.turns) - 1)
            p = self.r.act[a:a + 4 * w[0]].view(np.uint32).tolist()
            while p:  # (control packets: a stream header, a control header, 1 .. 4 words)
                assert p[0] & 31 == MR.CID and p[0].bit_count() % 2 == p[1].bit_count() % 2 == 1
                n = (p[1] >> 20 & 3) + 1
                self.write(p[1] & 0xFFFFF, p[2:2 + n])
                p = p[2 + n:]


def _walk(r: Routed, words: np.ndarray, *, col: int, read: Callable[[_Shim, int], None]) -> _Shim:
    """The column's MM2S1 tasks of a transaction, each run where it is pushed."""
    sh = _Shim(r, read)
    for name, f in txn.decode(words):
        if name not in ("write32", "blockwrite") or f["addr"] >> 20 != col << 5:
            continue
        data = f["data"] if name == "blockwrite" else [f["value"]]
        reg = f["addr"] & 0xFFFFF
        if reg != txn.QUEUE[txn.MM2S][1]:
            sh.write(reg, data)
            continue
        if data[0] & 15 == MB.M:
            sh.ran.append([])
            sh.turns.append(0)
        sh.run(data[0] & 15)
    return sh


@pytest.mark.parametrize(("slots", "tasks"), [(4, 1), (8, 1), (8, 2)])
def test_waits(slots: int, tasks: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every layer's wait reads its line until the go, then runs the layer's packets (8 slots: both control tasks in a
    step of more than 4), in every column; without a go the step's waits end by themselves after ``INNER`` x ``OUTER``
    reads at most (and ``INNER`` more a layer), the packets run all the same; the next step's waits start over."""
    monkeypatch.setattr(MB, "OUTER", 8)
    r = Routed(Recorded(C=C, E=E, layers=(0, 1, 2, 5)), slots=slots)
    words = _step(r, tasks)
    want = [[ACT + r.cp[L] + 4 * at for at in (0, MR.TASK2_AT)[:tasks]] for L in r.pool.layers]
    for reads in ((1, 1, 1, 1), (5, 64, 65, 200), (1, 300, 3, 1)):  # (the read that finds the go)
        for col in range(COLS):
            r.mailbox.box.begin(1)

            def host(sh: _Shim, k: int, reads: tuple[int, ...] = reads) -> None:
                if sh.turns[k] == reads[k]:
                    r.mailbox.box.go(k)

            sh = _walk(r, words, col=col, read=host)
            assert sh.turns == list(reads) and sh.ran == [[a + col * r.pitch for a in w] for w in want], (reads, col)
    r.mailbox.box.begin(1)
    sh = _walk(r, words, col=3, read=lambda sh, k: None)
    assert sh.turns == [MB.INNER * MB.OUTER, *[MB.INNER] * 3] and [len(x) for x in sh.ran] == [len(w) for w in want]


# ----------------------------------------------------------------------
# On the NPU
# ----------------------------------------------------------------------

# (slots, accepted) of a run's steps; the design of 8 slots: steps of up to 8 after them
STEPS = [(1, 1)] * 6 + [(4, 4), (4, 1), (4, 2), (3, 3), (1, 1), (4, 3), (2, 2), (4, 4), (4, 1)] * 2
STEPS8 = [(8, 8), (8, 1), (8, 3), (5, 5), (8, 6), (1, 1), (8, 2), (7, 7), (8, 8)]


@pytest.mark.parametrize(("model", "slots"), [("35B-A3B", 4), ("qwen4", 4), ("qwen4", 8)],
                         ids=["35B-A3B", "qwen4", "qwen4-s8"])
def test_steps(model: str, slots: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Steps of 1 .. all slots, some of their tokens rejected, on an expert pool of 8 slots a layer per slot of the
    design, most of their experts missed at first and the host late once in each (``Late``), so that every step runs
    again: the logits and the residual streams of every slot bit for bit the resident image's. Qwen3.6-35B-A3B's first
    layers (GDN layers, an attention); Qwen4's layers 0, 1 and 3 (hyper-connections, the Engram, QSA with a top of 4
    blocks) on both designs (steps that gather: ``tests/qwen35/test_qwen4_decode.py``'s ``test_pool_long``)."""
    from artlite.decode import qsa
    from artlite.engram import Engram
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay

    path = qwen4_gguf() if model == "qwen4" else size_gguf(model)
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    layers = [0, 1, 3] if model == "qwen4" else list(range(cfg.attention.index(True) + 1))
    monkeypatch.setattr(qsa, "TOP", 4)
    Late.shorten(monkeypatch)
    steps = STEPS + (STEPS8 if slots == 8 else [])
    n = sum(a for _, a in steps) + slots
    tok = np.random.default_rng(3).integers(0, 50000, (2, n)).tolist()  # (the accepted tokens, the rejected ones)
    inputs = {"x": [g.rows("token_embd.weight", t) for t in tok]}
    if cfg.engram is not None:
        inputs["engram"] = [Engram(g, cfg.engram).embed(t) for t in tok]
    runs = []
    for pool in (0, 8 * slots):
        ov = QwenOverlay(g, layers=layers, vocab=COLS * 64, max_positions=256, slots=slots,
                         image=QwenImage(g, cfg, layers=layers, vocab=COLS * 64, mtp=False, pool=pool))
        ov.load()
        late = Late(ov) if pool else None
        out, p = [], 0
        for S, a in steps:
            if late is not None:
                late.arm()
            rows = {k: np.concatenate([v[0][p:p + a], v[1][p + a:p + S]]) for k, v in inputs.items()}
            lg = ov.step(rows.pop("x"), p, commit=S == a, **rows)
            h = ov.hc.streams(S) if ov.hc is not None else np.stack([ov.hidden(-1, s) for s in range(S)])
            out.append((p, S, np.array(lg), np.array(h)))
            if S != a:
                ov.accept(a)
            p += a
        runs.append(out)
        if late is not None:
            ep = ov.expert_pool
            print(f"{ep.stats(prefill=False)}; {late.late} answers late, the array past {late.expired} of them")
            assert late.late == len(steps) and ep.void >= len(steps) and late.expired > 2
            assert ep.uses > ep.misses > 2 * pool * len(layers)
        ov.dev = None
    bad = [(p, S) for (p, S, la, ha), (_, _, lb, hb) in zip(*runs, strict=True)
           if not (np.array_equal(la, lb) and np.array_equal(ha, hb))]
    assert not bad, f"steps (position, slots) {bad[:8]} differ from the resident image's"
