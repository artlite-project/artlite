"""The builder's two serializations (no NPU): the design's text (``model.dumps`` / ``loads`` / ``diff``), which is its
cache key, and the control programs' transaction words (``ops.transaction`` / ``decode``)."""

import json

import numpy as np
import pytest

from artlite.array import model as M
from artlite.array import ops as O

TILE, MEM, SHIM = (0, 2), (0, 1), (0, 0)
T = M.MemType((2, 32), "i32")


def module() -> M.Module:
    """A module with every kind of node, its optional fields set (also to values that are false), pairs as ``loads``
    gives them."""
    body: list[M.Statement] = [
        M.UseLock("go", "acquire_eq", 1),
        M.ReadParam("%p", "n"),
        M.Forever([
            M.For("%i", 0, "%p", 1, [M.Acquire("in", ["%a", "%b"]), M.Call("f", ["%a", 3]), M.Release("in", 2)],
                  unroll=False, hardware=True),
            M.If("%c", [M.Let("%c", "add", ["%i", 1])], [M.Let("%d", "load", ["@b", 0])]),
        ]),
    ]
    device = M.Device(
        "main", tiles=[SHIM, MEM, TILE],
        buffers=[M.Buffer("b", TILE, T, address=0, bank=0, init=0),
                 M.Buffer("c", TILE, T, init=[1, -2], kind="core_data")],
        locks=[M.Lock("go", TILE, 0, 0)],
        pools=[M.Pool("p", MEM, T, 2, "f", [M.Segment("s", 0, 64, "go", "go")], ["b"], True, 3)],
        dma_ends=[M.DmaEnd("d", MEM, "fill", "p", "f", ["s"], [((2, 32), (32, 1))], [((0, 1), (1, 0))], 0)],
        core_ends=[M.CoreEnd("in", TILE, "drain", "p")], route_ends=[M.RouteEnd("r", SHIM, 1)],
        routes=[M.Route("r", ["d"], packet=0)],
        flows=[M.Flow((SHIM, "DMA", 0), (MEM, "DMA", 0))],
        packet_flows=[M.PacketFlow(3, (MEM, "DMA", 0), [(TILE, "DMA", 0), (TILE, "DMA", 1)], True, True)],
        chains=[M.Chain(MEM, "MM2S", 0, [M.Bd("b", 0, 64, [(2, 32), (32, 1)], [(0, 0), (1, 1)], ("go", 1, False),
                                              ("go", 0), 0, (0, 3), (2, 64, 0), 0)], 2),
                M.Chain(SHIM, "S2MM", "r")],
        task_ends=[M.TaskEnd("r", SHIM, "MM2S", 0)],
        functions={"f": [T, "i32"]}, cores=[M.Core(TILE, body, stack=2048, compact=True)],
        ports=[M.Port("in", TILE, ["b"], "go", "go")],
        sequences=[M.Sequence("sequence", [T], [
            M.Configure(0, "r", [M.SeqBd(0, None, T, 0, 64, [1, 1, 2, 32], [0, 0, 32, 1], "o", "n", 32, (0, 1),
                                         (2, 4, 0), ("go", 1, True), ("go", 1), 0)], True, 1),
            M.Start(0, "k"), M.Await(0), M.Free(0), M.Write32(4, 0, 0, 0), M.MaskWrite32(4, 1, 3), M.Sync(SHIM, "S2MM", 0),
            M.MaskPoll(4, 0, 1, 0, 2), M.SyncParams(), M.CreateScratchpad(8), M.WriteBuffer("b", 0, 7),
            M.AddFromScratchpad("b", 0, 0), M.SetLock("go", 1),
        ])],
        shared_receivers=True,
        switchboxes=[M.Switchbox(MEM, False, [("DMA", 0, "North", 1)], [("South", 0, ((0, 1), (0, 2)), True)],
                                 [("DMA", 1, ((31, 3, 0, 1),))])],
    )
    params = [M.Param("n", "i32", "core", 0, 0, 8, 4, [("o", 32, 64)])]
    return M.Module([device], params, M.Main([8192], [M.Entry("main", "sequence", [(0, 0)])], False, False))


def test_round_trip() -> None:
    """Every node survives, false values that are no default included (a buffer's zero initial value, a BD's next 0),
    tuples come back as tuples (tiles are dictionary keys) and the text is the same each time."""
    m = module()
    text = M.dumps(m)
    seen: set[str] = set()
    json.loads(text, object_hook=lambda d: seen.add(d.get("_", "")) or d)
    assert seen | {"MemType"} >= set(M.NODES), "a node the sample module does not hold"
    back = M.loads(text)
    assert back == m and M.equal(back, m)  # (types too: a MemType, no text)
    assert M.dumps(back) == text == M.dumps(module())
    assert M.loads(M.dumps(m, indent=1)) == m
    d = back.devices[0]
    assert d.buffers[0].init == 0 and d.chains[0].bds[0].next == 0 and d.functions["f"] == [T, "i32"]
    assert {d.cores[0].tile: d.flows[0].source[0]} == {TILE: SHIM}


@pytest.mark.parametrize("dtype", list(M.BITS))
def test_types_round_trip(dtype: str) -> None:
    m = M.Module([M.Device("main", buffers=[M.Buffer("b", TILE, M.MemType((4, 8), dtype))])])
    assert M.loads(M.dumps(m)) == m


def test_loads_wants_a_design() -> None:
    with pytest.raises(TypeError, match="not of a design"):
        M.loads(M.dumps(M.Device("main")))


def test_diff() -> None:
    """A difference is named by its path (list members by name), a defaulted field shows the other side's value, lists
    of different lengths are one difference, and ``limit`` caps the report."""
    a, b = module(), module()
    assert M.diff(a, b) == []
    b.devices[0].buffers[1].address = 16
    b.devices[0].locks.append(M.Lock("more", TILE))
    got = M.diff(a, b, where="m")
    assert got[0] == "m.devices[main].buffers[c].address: None | 16"
    assert got[1].startswith("m.devices[main].locks: ") and len(got) == 2
    assert M.diff(a, b, limit=1) == [got[0].removeprefix("m")]


def test_statements_order() -> None:
    """Every statement of every block, a parent before its children, both branches of an ``If``."""
    body = module().devices[0].cores[0].body
    kinds = [type(s).__name__ for s in M.statements(body)]
    assert kinds == ["UseLock", "ReadParam", "Forever", "For", "Acquire", "Call", "Release", "If", "Let", "Let"]


# --- transactions -----------------------------------------------------------------------------------------------------


OPS: list[O.Op] = [
    O.Write(O.address(7, 5, 0x1F000), 0xFFFFFFFF),
    O.Block(O.address(1, 1, 0xA0000), np.arange(8, dtype=np.uint32)),
    O.Block(0x20000, np.empty(0, np.uint32)),
    O.Mask(0x32000, 2, 3),
    O.Poll(0x1D228, 0, 4 << 20),
    O.Sync(7, 1, 1, 5),
    O.Patch(0x1D004, 9, (3 << 32) + 8),
    O.Update(0x1D004, 255, O.UPDATE_INCR, 0x80000004),
    O.Update(0x1D000, 0, O.UPDATE_MUL, 16),
    O.LoadPdi(2),
    O.Scratchpad(128),
]


def plain(ops: list[O.Op]) -> list[tuple[object, ...]]:
    """(an operation's kind, its fields): as tuples, different kinds with equal fields compare equal."""
    return [(type(op), *(v.tolist() if isinstance(v, np.ndarray) else v for v in op)) for op in ops]


def test_ops_round_trip() -> None:
    assert {type(op) for op in OPS} == set(O.Op.__value__.__args__)
    words = O.transaction(OPS)
    assert words.dtype == np.uint32 and words[:4].tolist() == [*O.HEADER, len(OPS), 4 * len(words)]
    assert plain(O.decode(words)) == plain(OPS)
    assert O.decode(O.transaction([])) == []


@pytest.mark.parametrize(("body", "error", "message"), [
    ([0x7F, 0, 0, 0], ValueError, "operation 0x7f at word 4"),
    ([0x80, 0x10, 0, 2 << 16 | 1 << 8], NotImplementedError, "several tiles"),
])
def test_decode_refuses(body: list[int], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        O.decode(np.array([*O.HEADER, 1, 32, *body], np.uint32))
