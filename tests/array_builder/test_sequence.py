"""Runtime sequences as control-program operations (``array.sequence``) on a small hand-made device (no NPU): shim BDs
and their walks, BD ids, task queues, the main program of a fused design."""

import itertools
import math

import pytest

from artlite.array import config, route
from artlite.array import model as M
from artlite.array import ops as O
from artlite.array import sequence as S

SHIM, MEM = (0, 0), (0, 1)
MM2S_CONTROL, S2MM_CONTROL, MM2S_STATUS = 0x1D210, 0x1D200, 0x1D228


def device(*, name: str = "main", chains: list[M.Chain] | None = None) -> M.Device:
    """A shim's two channels and a memory tile's, the shim with a route for its tokens."""
    ends = [M.TaskEnd("in", SHIM, "MM2S", 0), M.TaskEnd("out", SHIM, "S2MM", 0), M.TaskEnd("mem", MEM, "MM2S", 1)]
    tokens = M.PacketFlow(15, (SHIM, "TileControl", 0), [(SHIM, "South", 0)], True, True)
    return M.Device(name, tiles=[SHIM, MEM], task_ends=ends, packet_flows=[tokens], chains=chains or [],
                    buffers=[M.Buffer("m", MEM, M.MemType((256,), "i32"), address=0)])


def bd(*, arg: int = 0, offset: int = 0, sizes: tuple[int, ...] = (1, 1, 1, 64),
       strides: tuple[int, ...] = (0, 0, 0, 1), dtype: str = "i32", next: int | None = None) -> M.SeqBd:
    return M.SeqBd(arg, None, M.MemType((1 << 24,), dtype), offset, math.prod(sizes[-3:]), list(sizes), list(strides),
                   next=next)


def task(n: int, *, end: str = "in", token: bool = False, repeat: int = 0, bds: list[M.SeqBd] | None = None) -> M.Configure:
    return M.Configure(n, end, bds or [bd()], token, repeat)


def lower(body: list[M.Op], *, args: int = 2, params: tuple[M.Param, ...] = (), state: S.QueueState | None = None,
          dev: M.Device | None = None) -> list[O.Op]:
    seq = M.Sequence("sequence", [M.MemType((64,), "i32")] * args, body)
    return S.sequence_ops(dev or device(), seq, params, state=state)


def pushes(ops: list[O.Op], control: int = MM2S_CONTROL) -> list[int]:
    """The words pushed into a channel's start queue (the BD id is in the low bits)."""
    return [op.value for op in ops if isinstance(op, O.Write) and op.address == control + 4]


def ids(ops: list[O.Op], control: int = MM2S_CONTROL) -> list[int]:
    return [word & 0xF for word in pushes(ops, control)]


def test_transfer() -> None:
    """A walked transfer with a token and an await: the BD's registers, the address patch, the controller id before the
    push, the push with BD id, repeat count and token bit, the sync on the channel."""
    walk = bd(arg=1, offset=4, sizes=(1, 1, 8, 8), strides=(0, 0, 16, 1))
    got = lower([task(0, end="out", token=True, repeat=2, bds=[walk]), M.Start(0), M.Await(0), M.Free(0)])
    block, patch, mask, push, sync = got
    assert block.address == 0x1D000
    assert block.words.tolist() == [64, 16, 0, 8 << 20, 3 << 30 | 8 << 20 | 15, 2 << 24, 0, 1 << 25]
    assert patch == O.Patch(0x1D004, 1, 16)
    assert mask == O.Mask(S2MM_CONTROL, 15 << 8, 0x1F00)
    assert push == O.Write(S2MM_CONTROL + 4, 1 << 31 | 2 << 16)
    assert isinstance(sync, O.Sync) and sync == (0, 0, 0, 0)


def test_chain() -> None:
    """The BDs of a task take consecutive free ids, each naming the next one's; the push names the first."""
    got = lower([task(0, bds=[bd()]), M.Start(0), task(1, bds=[bd(next=1), bd(offset=64)]), M.Start(1)])
    blocks = [op for op in got if isinstance(op, O.Block)]
    assert [op.address for op in blocks] == [0x1D000, 0x1D020, 0x1D040]
    assert [(int(op.words[7]) >> 26 & 1, int(op.words[7]) >> 27) for op in blocks] == [(0, 0), (1, 2), (0, 0)]
    assert ids(got) == [0, 1]


def test_arguments() -> None:
    """A sequence on its own offsets the host addresses of the sixth argument on; an entry's arguments are offsets into
    the main program's."""
    body = [task(0, bds=[bd(arg=4, offset=2)]), task(1, bds=[bd(arg=5, offset=2)])]
    assert [(op.argument, op.offset) for op in lower(body, args=6) if isinstance(op, O.Patch)] == [(4, 8), (5, 0x80000008)]
    seq = M.Sequence("sequence", [M.MemType((64,), "i32")] * 2, [task(0, bds=[bd(arg=1, offset=2)])])
    got = S.sequence_ops(device(), seq, (), args=[(0, 0), (0, 4096)])
    assert [(op.argument, op.offset) for op in got if isinstance(op, O.Patch)] == [(0, 4104)]
    with pytest.raises(ValueError, match="takes 2 arguments"):
        S.sequence_ops(device(), seq, (), args=[(0, 0)])


# --- shim walks -------------------------------------------------------------------------------------------------------


def dma(ops: list[O.Op]) -> list[int]:
    """The host words a task moves, in order, from its BD's registers and its push's repeat count."""
    (w,) = [op.words.tolist() for op in ops if isinstance(op, O.Block)]
    length, s0, t0 = w[0], w[3] >> 20 & 1023, (w[3] & 0xFFFFF) + 1
    s1, t1, t2 = w[4] >> 20 & 1023, (w[4] & 0xFFFFF) + 1, (w[5] & 0xFFFFF) + 1
    steps, step = (w[6] >> 20 & 63) + 1, (w[6] & 0xFFFFF) + 1 if w[6] else 0
    run = [i % s0 * t0 + i // s0 % s1 * t1 + i // (s0 * s1) * t2 if s0 else i for i in range(length)]
    (push,) = pushes(ops)
    return [r % steps * step + offset for r in range((push >> 16 & 255) + 1) for offset in run]


@pytest.mark.parametrize(("sizes", "strides", "dtype"), [
    pytest.param((1, 1, 4, 16), (0, 0, 16, 1), "i32", id="one-run"),
    pytest.param((1, 1, 4, 8), (0, 0, 32, 1), "i32", id="rows"),
    pytest.param((1, 1, 4, 16), (0, 0, 64, 1), "i8", id="bytes"),
    pytest.param((1, 1, 3, 8), (0, 0, 32, 1), "bf16", id="halves"),
    pytest.param((1, 1, 4, 8), (0, 0, 1, 16), "i32", id="columns"),
    pytest.param((3, 2, 4, 8), (64, 32, 8, 1), "i32", id="iteration"),
    pytest.param((3, 1, 4, 8), (0, 0, 16, 1), "i32", id="repeat"),
    pytest.param((1, 1, 2048, 4), (0, 0, 8, 1), "i32", id="factored"),
    pytest.param((1, 3, 1, 8), (0, 0, 0, 1), "i32", id="stride-0-inside"),
    pytest.param((100, 1, 1, 8), (16, 0, 0, 1), "i32", id="iterations-over-64"),
    pytest.param((1, 2, 2048, 8), (0, 40000, 16, 1), "i32", id="four-dimensions"),
])
def test_walk(sizes: tuple[int, ...], strides: tuple[int, ...], dtype: str) -> None:
    """The BD moves the words the design's walk names, in its order, also where no BD holds the walk as written."""
    item = M.BITS[dtype] // 8
    elements = (sum(i * t for i, t in zip(at, strides)) for at in itertools.product(*map(range, sizes)))
    want = [e * item // 4 for e in elements if not e * item % 4]
    got = lower([task(0, repeat=sizes[0] - 1, bds=[bd(sizes=sizes, strides=strides, dtype=dtype)]), M.Start(0)])
    assert dma(got) == want


@pytest.mark.parametrize("row", [32, 64], ids=["one-run", "rows"])
def test_length_parameter(row: int) -> None:
    """A length from a parameter goes on where the walk as written ends: along the rows, or along the one run."""
    walk = M.SeqBd(0, None, M.MemType((4096,), "i32"), 0, 0, [1, 1, 4, 32], [0, 0, row, 1], length_param="n",
                   length_unit=128)
    got = lower([task(0, bds=[walk]), M.Start(0)], params=(M.Param("n", kind="addr", index=2),))
    (update,) = [op for op in got if isinstance(op, O.Update)]
    (block,) = [op for op in got if isinstance(op, O.Block)]
    assert (update.address, update.index, update.func) == (block.address, 2, O.UPDATE_MUL)
    n = 3  # (units of 4 rows: past the 4 rows the walk has)
    block.words[0] += n * update.factor
    assert dma(got) == [r * row + i for r in range(4 * n) for i in range(32)]


@pytest.mark.parametrize(("bds", "error", "message"), [
    ([bd(sizes=(1, 1, 1, 6), dtype="i8")], ValueError, "no whole words"),
    ([bd(sizes=(1, 1, 4, 8), strides=(0, 0, 32, 2), dtype="i16")], NotImplementedError, "a step inside a word"),
    ([bd(sizes=(1, 1, 2, 4), strides=(0, 0, (1 << 20) + 8, 1))], NotImplementedError, "the design has to split it"),
    ([bd(sizes=(1, 3, 1, 8), strides=(0, 0, 0, 1), next=1), bd()], NotImplementedError, "of its task as written"),
])
def test_walk_refused(bds: list[M.SeqBd], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        lower([task(0, bds=bds)])


WIDEST = S.ShimWalk(((1, 1 << 20), (1023, 1 << 20), (1023, 1 << 20)), (64, 1 << 20), 64)


@pytest.mark.parametrize(("walk", "packet", "what"), [
    (S.ShimWalk(((1024, 1),), None, 1024), None, "d0 size 1024"),
    (S.ShimWalk(((8, (1 << 20) + 1),), None, 8), None, "d0 step"),
    (S.ShimWalk(((1024, 64), (8, 1)), None, 8), None, "d1 size 1024"),
    (S.ShimWalk(((2, (1 << 20) + 1), (8, 1), (8, 1)), None, 8), None, "d2 step"),
    (S.ShimWalk((), (65, 1), 8), None, "iterations 64"),
    (S.ShimWalk((), (2, 0), 8), None, "iteration step -1"),
    (S.ShimWalk((), None, 8), (0, 32), "packet id 32"),
    (S.ShimWalk((), None, 8), (8, 0), "packet type 8"),
])
def test_shim_bd_fields(walk: S.ShimWalk, packet: tuple[int, int] | None, what: str) -> None:
    """A value without room in its register field raises; the widest that fit do not."""
    assert S.shim_bd_words(WIDEST, offset=0, next_id=15, packet=(7, 31))
    with pytest.raises(NotImplementedError, match=what):
        S.shim_bd_words(walk, offset=0, next_id=None, packet=packet)


# --- BD ids and queues ------------------------------------------------------------------------------------------------


def test_ids_return_after_a_wait() -> None:
    """A started task keeps its ids until an await of it proves it done, or it is freed."""
    body = [task(0, token=True), M.Start(0), task(1), M.Start(1), M.Await(0), task(2), M.Start(2), M.Free(1),
            task(3), M.Start(3)]
    assert ids(lower(body)) == [0, 1, 0, 1]
    with pytest.raises(ValueError, match="started after its BD ids went back"):
        lower([task(0), M.Free(0), M.Start(0)])


@pytest.mark.parametrize("later", ["pushed-twice", "started-after-the-await"])
def test_ids_stay_for_a_task_that_runs(later: str) -> None:
    """One await proves one push: a task pushed twice, or started again later, keeps its ids."""
    before = [M.Start(0), M.Start(0)] if later == "pushed-twice" else [M.Start(0)]
    after = [M.Await(0)] if later == "pushed-twice" else [M.Start(0), M.Await(0)]
    body = [task(0, token=True), *before, M.Await(0), task(1), M.Start(1), *after, task(2), M.Start(2)]
    got = ids(lower(body))
    assert got[len(before)] == 1 and got[-1] == 0


def test_counted_task_takes_a_multiple_of_4() -> None:
    """A task with a repeat count from a parameter starts at a BD id of which the low 2 bits are 0, also after other
    tasks took ids: they take those last. The word the firmware adds the count to is the push."""
    params = (M.Param("k", index=3),)
    body: list[M.Op] = [*(task(i) for i in range(5)), *(task(i, token=True, repeat=3) for i in (5, 6))]
    body += [M.Start(i) for i in range(5)] + [M.Start(5, "k"), M.Start(6, "k")]
    got = lower(body, params=params)
    assert ids(got) == [1, 2, 3, 5, 6]
    assert [op for op in got if isinstance(op, O.Update)] == [
        O.Update(MM2S_CONTROL + 4, 3, O.UPDATE_INCR, 1 << 31 | first) for first in (0, 4)]


def test_counted_task_without_a_multiple_of_4() -> None:
    body = [task(i) for i in range(5)] + [M.Start(i, "k") for i in range(5)]
    with pytest.raises(ValueError, match="no free BD id"):
        lower(body, params=(M.Param("k", index=0),))
    assert ids(lower([task(i) for i in range(16)] + [M.Start(15)])) == [15]
    with pytest.raises(ValueError, match="no free BD id"):
        lower([task(i) for i in range(17)])


def test_memory_tile_task() -> None:
    """A memory tile's task takes ids of its channel's half (24 up on an odd channel) that no static chain holds."""
    chain = M.Chain(MEM, "MM2S", 1, [M.Bd("m", 0, 8, id=24)])
    mbd = M.SeqBd(None, "m", M.MemType((256,), "i32"), 0, 8)
    got = lower([M.Configure(0, "mem", [mbd])], dev=device(chains=[chain]))
    assert [op.address for op in got] == [S.address(*MEM, 0xA0000 + 0x20 * 25)]


@pytest.mark.parametrize(("body", "message"), [
    ([task(0, token=True), task(0)], "configured twice"),
    ([task(0), M.Start(0), M.Await(0)], "issues no token"),
    ([task(0, repeat=256), M.Start(0)], "runs 257 times"),
    ([task(0, bds=[bd(sizes=(1, 3, 1, 8))]), M.Start(0, "k")], "repeat count from a parameter"),  # (a walk of 3 runs)
])
def test_task_errors(body: list[M.Op], message: str) -> None:
    with pytest.raises((ValueError, NotImplementedError), match=message):
        lower(body, params=(M.Param("k", index=0),))


def test_token_needs_a_route() -> None:
    dev = device()
    dev.packet_flows = []
    with pytest.raises(ValueError, match="no route for its task-complete tokens"):
        lower([task(0, token=True), M.Start(0)], dev=dev)


def polls(body: list[M.Op], state: S.QueueState | None = None) -> list[int]:
    """Per poll of the queue, the number of pushes before it."""
    out, n = [], 0
    for op in lower(body, state=state):
        if isinstance(op, O.Poll):
            assert op == O.Poll(MM2S_STATUS, 0, 4 << 20)
            out.append(n)
        n += isinstance(op, O.Write) and op.address == MM2S_CONTROL + 4
    return out


def test_queue() -> None:
    """A channel's queue holds 4 pushes: the fifth polls for a free slot, unless an await proved one. Once a poll has
    dropped a token push, a token proves nothing. The sequences of one program share what is known."""
    five = [task(0), *[M.Start(0)] * 5]
    assert polls(five) == [4]
    awaited = [task(0, token=True), *[M.Start(0)] * 4, M.Await(0), M.Start(0), M.Start(0)]
    assert polls(awaited) == [5]
    lost = [task(0, token=True), *[M.Start(0)] * 5, M.Await(0), M.Start(0)]
    assert polls(lost) == [4, 5]
    state = S.QueueState()
    assert polls([task(0), *[M.Start(0)] * 4], state) == [] and polls([task(0), M.Start(0)], state) == [0]


@pytest.mark.parametrize(("op", "want"), [
    (M.Write32(0x10, -1, 1, 2), O.Write(O.address(1, 2, 0x10), 0xFFFFFFFF)),
    (M.MaskWrite32(O.address(1, 2, 0x10), 1, 3), O.Mask(O.address(1, 2, 0x10), 1, 3)),
    (M.MaskPoll(0x10, 2, 3, 7, 0), O.Poll(O.address(7, 0, 0x10), 2, 3)),
    (M.Sync(MEM, "MM2S", 3), O.Sync(0, 1, 1, 3)),
])
def test_register_ops(op: M.Op, want: O.Op) -> None:
    (got,) = lower([op])
    assert type(got) is type(want) and got == want
    with pytest.raises(ValueError, match="only one of column and row"):
        lower([M.Write32(0, 0, column=1)])


def test_a_sequence_leaves_the_switches_streams_alone() -> None:
    """A sequence may route a stream of its own (``moe.ctl``) by a slot and an arbiter that the configuration leaves; a
    register of the configuration, or packets sent to an arbiter in use, raise."""
    slave, slot = 0x3F290, lambda ident, arbiter: ident << 24 | 31 << 16 | 1 << 8 | arbiter  # (South 7's slots)
    d = M.Device("main", tiles=[SHIM, MEM], packet_flows=[M.PacketFlow(3, (SHIM, "DMA", 1), [(MEM, "DMA", 0)])])
    route.route(d)
    use = config.SwitchUse(d)
    assert use.arbiters[SHIM] == {0}
    use.check(slave + 4, slot(9, 4))
    use.check(slave + 4, 0)  # (a slot off)
    use.check(O.address(1, 0, slave + 4), slot(9, 0))  # (another tile's)
    with pytest.raises(ValueError, match="a switch register"):
        use.check(slave, slot(9, 4))
    with pytest.raises(ValueError, match="arbiter 0"):
        use.check(slave + 4, slot(9, 0))
    for op in (M.Write32(slave, 0, 0, 0), M.MaskWrite32(slave, 0, 1, 0, 0)):
        with pytest.raises(ValueError, match="a switch register"):
            lower([op], dev=d)


# --- the main program -------------------------------------------------------------------------------------------------


def fused(devices: list[str], *, library: bool, expand: bool, starts: int = 1) -> list[O.Op]:
    """The main program of one entry per name of ``devices``; a device's configuration is a write to its number."""
    names = sorted(set(devices))
    out = []
    for name in names:
        d = device(name=name)
        d.sequences = [M.Sequence("s", [M.MemType((64,), "i32")], [M.CreateScratchpad(8), task(0), *[M.Start(0)] * starts])]
        out.append(d)
    main = M.Main([256, 256], [M.Entry(n, "s", [(1, 64 * i)]) for i, n in enumerate(devices)], library, expand)
    return S.main_program(M.Module(out, [], main), lambda name: [O.Write(names.index(name), 0)])


@pytest.mark.parametrize(("devices", "library", "expand", "loads"), [
    (["a", "a"], True, True, [2, 1]),
    (["a", "a", "a"], True, True, [2, 1, 2, 1]),  # (an odd number ends with the other id's)
    (["a", "a", "b"], False, True, [2, 1]),  # (only where the device changes)
    (["b", "a", "a"], False, False, [2, 1]),  # (the devices' own PDIs, no closing load)
])
def test_main_loads(devices: list[str], library: bool, expand: bool, loads: list[int]) -> None:
    got = fused(devices, library=library, expand=expand)
    assert got[0] == O.Scratchpad(8) and sum(isinstance(op, O.Scratchpad) for op in got) == 1
    assert [op.id for op in got if isinstance(op, O.LoadPdi)] == loads
    writes = [op.address for op in got if isinstance(op, O.Write) and op.address < 2]
    configured = [n for i, n in enumerate(devices) if library or i == 0 or n != devices[i - 1]]
    assert writes == ([sorted(set(devices)).index(n) for n in configured] if expand else [])
    assert [(op.argument, op.offset) for op in got if isinstance(op, O.Patch)] == [
        (1, 64 * i) for i in range(len(devices))]


def test_main_shares_queue_state() -> None:
    """The queues are not reset between a library's entries: the second entry's first push polls."""
    got = fused(["a", "a"], library=True, expand=True, starts=4)
    kinds = [type(op) for op in got if isinstance(op, O.Poll) or isinstance(op, O.Write) and op.address == MM2S_CONTROL + 4]
    assert kinds[:5] == [O.Write] * 4 + [O.Poll]
    with pytest.raises(ValueError, match="without a main program"):
        S.main_program(M.Module(), lambda _: [])
