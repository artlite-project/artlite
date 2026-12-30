"""The files a build writes (no NPU): the CDO and PDI of a configuration (``array.pdi``), the full ELF of a main program
(``array.elf``, read back by ``elf_parser``) and ``params.txt`` with the parameters' bounds (``lower``), read by the
runtime's parser."""

import struct
from pathlib import Path

import numpy as np
import pytest

from artlite import _native, elf_parser
from artlite.array import elf, lower, ops, pdi, sequence
from artlite.array import model as M

# --- CDO and PDI ------------------------------------------------------------------------------------------------------


def block(address: int, n: int) -> ops.Block:
    return ops.Block(address, np.arange(n, dtype=np.uint32) + address)


def plain(out: list[ops.Op]) -> list[tuple[object, ...]]:
    return [(type(op), *(v.tolist() if isinstance(v, np.ndarray) else v for v in op)) for op in out]


@pytest.mark.parametrize("n", [2, 3, 252, 253, 254, 1000])  # (a command of 255 words or more has a length word)
@pytest.mark.parametrize("shift", [0, 4, 8, 12])
def test_cdo_block(n: int, shift: int) -> None:
    """A block write survives, and NOPs put its data at the offset in 16 bytes that its address has."""
    want = [ops.Write(0x10, 1), block(0x20000 + shift, n), ops.Mask(0x20, 1, 3), block(0x30000 + shift, 5)]
    data = pdi.cdo(want)
    assert plain(pdi.decode_cdo(data)) == plain(want)
    for op in (want[1], want[3]):
        at = data.index(op.words.astype("<u4").tobytes())
        assert at % 16 == op.address % 16


def test_cdo_small_blocks() -> None:
    """A block of one word is a plain write, an empty one nothing."""
    got = pdi.decode_cdo(pdi.cdo([block(0x100, 1), block(0x200, 0)]))
    assert plain(got) == plain([ops.Write(0x100, 0x100)])
    with pytest.raises(NotImplementedError, match="CDO"):
        pdi.cdo([ops.LoadPdi(1)])


@pytest.mark.parametrize("damage", ["checksum", "length", "version"])
def test_cdo_refuses(damage: str) -> None:
    data = bytearray(pdi.cdo([ops.Write(0x10, 1)]))
    if damage == "length":
        data += bytes(4)
    else:
        data[16 if damage == "checksum" else 8] ^= 1
    with pytest.raises(ValueError, match="not a CDO"):
        pdi.decode_cdo(bytes(data))


@pytest.mark.parametrize("n", [0, 1, 2, 3])  # (every padding of the partition)
def test_pdi(n: int) -> None:
    """The PDI gives its CDO back without the padding, and each of its headers sums to its checksum."""
    data = pdi.cdo([ops.Write(4 * i, i) for i in range(n)])
    image = pdi.pdi(data)
    assert pdi.pdi_cdo(image) == data and len(image) % 16 == 0
    head = struct.unpack_from("<84I", image)
    for first, size in ((4, 32), (36, 16), (52, 32)):
        assert sum(head[first:first + size]) & 0xFFFFFFFF == 0xFFFFFFFF
    with pytest.raises(NotImplementedError, match="another form"):
        pdi.pdi_cdo(image + bytes(16))


def test_pdi_refuses() -> None:
    assert pdi.decode_cdo(pdi.pdi_cdo(pdi.empty(2))) == []
    with pytest.raises(ValueError, match="whole words"):
        pdi.pdi(b"123")
    with pytest.raises(ValueError, match="15 characters"):
        pdi.pdi(pdi.cdo([]), name="a" * 16)


# --- the full ELF -----------------------------------------------------------------------------------------------------


BD = ops.address(3, 0, 0x1D000 + 2 * 0x20)  # (BD 2 of column 3's shim)
FAR = (1 << 32) + 0x40  # (more than a relocation's addend holds)


def shim_block(length: int) -> ops.Block:
    return ops.Block(BD, np.array([length, 0x998, 1 << 30, 0, 0, 0, 0, 1 << 25], np.uint32))


@pytest.mark.parametrize("offset", [128, FAR])
def test_full_elf(offset: int) -> None:
    """The parser finds the program and its PDIs, and patching it puts the argument's address + offset into the BD, the
    PDI's and the scratchpad's into their operations."""
    main = [ops.Scratchpad(16), ops.LoadPdi(2), shim_block(64), ops.Patch(BD + 4, 1, offset), ops.LoadPdi(1),
            shim_block(32), ops.Patch(BD + 4, 0, 0)]
    pdis = {1: pdi.empty(1), 2: pdi.pdi(pdi.cdo([ops.Write(4, 5)]))}
    parsed = elf_parser.parse_elf(elf.full_elf(main, pdis, n_args=2, columns=4))
    assert parsed.partition_columns == 4
    assert {name: s.data for name, s in elf_parser.pdi_sections(parsed).items()} == {".pdi.1": pdis[1], ".pdi.2": pdis[2]}
    base = {"0": 0x100000, "1": 0x2_0000_0000}
    text, bds = elf_parser.patch_control_code(parsed, address=lambda b: base[b.arg] + b.start,
                                              pdis={".pdi.1": 0xA000, ".pdi.2": 0xB000}, scratchpad=0xC000)
    assert [(b.arg, b.start, b.words) for b in bds] == [("1", offset, 64), ("0", 0, 32)]
    got = ops.decode(np.frombuffer(bytes(text), np.uint32))
    first, second = [op.words.tolist() for op in got if isinstance(op, ops.Block)]
    want = base["1"] + offset
    assert first[:3] == [64, want & 0xFFFFFFFF, 1 << 30 | want >> 32] and second[1:3] == [base["0"], 1 << 30]
    raw = np.frombuffer(bytes(text), np.uint32).tolist()
    at = 4 + 4  # (the header, the scratchpad operation: its address is its third word)
    assert raw[6] == 0xC000 and raw[at + 2] == 0xB000


@pytest.mark.parametrize(("main", "n_args", "error", "message"), [
    ([ops.Patch(BD + 4, 0, 0)], 1, ValueError, "before the block write"),
    ([shim_block(8), ops.Patch(BD + 8, 0, 0)], 1, NotImplementedError, "not a shim BD's address"),
    ([shim_block(8), ops.Patch(BD + 4 + (1 << 20), 0, 0)], 1, NotImplementedError, "not a shim BD's address"),
    ([shim_block(8), ops.Patch(BD + 4, 1, 0)], 1, ValueError, "argument 1 of 1"),
    ([ops.LoadPdi(3)], 1, ValueError, "loads PDI 3"),
    ([], 0, NotImplementedError, "without arguments"),
])
def test_full_elf_refuses(main: list[ops.Op], n_args: int, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        elf.full_elf(main, {}, n_args=n_args)


# --- parameters -------------------------------------------------------------------------------------------------------


BUF = 1024  # (elements of the host buffer)


def bd(*, offset: int = 0, offset_param: str | None = None, length_param: str | None = None,
       dtype: str = "i32") -> M.SeqBd:
    """A transfer of rows of 64 of a buffer of 16 rows; with a length parameter, of 2 rows per unit."""
    return M.SeqBd(0, None, M.MemType((BUF,), dtype), offset, 0 if length_param else 64,
                   [1, 1, 2 if length_param else 1, 64], [0, 0, 64 if length_param else 0, 1], offset_param, length_param,
                   128 if length_param else None)


def module(names: list[str], *sequences: list[M.Op], reads: tuple[str, ...] = ()) -> M.Module:
    """A split-stage design: a shim end with the tasks of ``sequences``, a core that reads ``reads``."""
    body: list[M.Statement] = [M.ReadParam(f"%{i}", name) for i, name in enumerate(reads)]
    seqs = [M.Sequence(f"s{i}" if i else "sequence", [M.MemType((BUF,), "i32")], s) for i, s in enumerate(sequences)]
    device = M.Device("main", tiles=[(0, 0), (0, 2)], route_ends=[M.RouteEnd("in", (0, 0))],
                      cores=[M.Core((0, 2), body)] if body else [], sequences=seqs)
    return M.Module([device], [M.Param(n) for n in names])


def tasks(*bds: M.SeqBd) -> list[M.Op]:
    return [M.Configure(i, "in", [b]) for i, b in enumerate(bds)]


def bounds(m: M.Module) -> dict[str, tuple[object, ...]]:
    """(kind, min, max, multiple) of each parameter of the lowered module."""
    return {p.name: (p.kind, p.min, p.max, p.multiple) for p in lower.lower(m).params}


@pytest.mark.parametrize(("dtype", "multiple"), [("i32", None), ("i16", 2), ("i8", 4)])
def test_offset_bounds(dtype: str, multiple: int | None) -> None:
    """An offset keeps the transfer inside its buffer, the tightest of its BDs', in whole words."""
    m = module(["o"], tasks(bd(offset=16, offset_param="o", dtype=dtype),
                            bd(offset=256, offset_param="o", dtype=dtype)))
    assert bounds(m) == {"o": ("addr", -16, BUF - 256 - 64, multiple)}


def test_length_bounds() -> None:
    """A length keeps the transfer inside its buffer; with an offset parameter both together do (``joint``), and one
    parameter that is both counts twice. A length the cores read is a core parameter."""
    m = lower.lower(module(["o", "n", "k"], tasks(bd(offset=256, offset_param="o", length_param="n"),
                                                  bd(offset_param="k", length_param="k"))))
    o, n, k = m.params
    assert (o.min, o.max) == (-256, BUF - 256) and (n.kind, n.min, n.max) == ("addr", 0, (BUF - 256) // 128)
    assert n.joint == [("o", 128, BUF - 256)] and o.joint == k.joint == []
    assert (k.min, k.max) == (0, BUF // (128 + 1))
    assert bounds(module(["n"], tasks(bd(length_param="n")), reads=("n",))) == {"n": ("core", 0, BUF // 128, None)}


def test_repeat_bounds() -> None:
    """A repeat count says at most the least repeat of the tasks that read it, in any sequence."""
    def seq(repeat: int) -> list[M.Op]:
        return [M.Configure(0, "in", [bd()], False, repeat), M.Start(0, "r")]

    assert bounds(module(["r"], seq(7), seq(3))) == {"r": ("repeat", 0, 3, None)}


@pytest.mark.parametrize(("body", "reads"), [
    (tasks(bd(offset_param="p")), ("p",)),
    ([M.Configure(0, "in", [bd(offset_param="p")], False, 3), M.Start(0, "p")], ()),
    ([M.Configure(0, "in", [bd()], False, 3), M.Start(0, "p")], ("p",)),
])
def test_parameter_clash(body: list[M.Op], reads: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="parameters that are both"):
        lower.lower(module(["p"], body, reads=reads))


def test_parameter_slots() -> None:
    """A parameter nothing reads takes no slot; 32 that are read fill the firmware's table, 33 do not fit."""
    names = [f"p{i}" for i in range(32)]
    got = lower.lower(module(["unread", *names], tasks(*(bd(offset_param=n) for n in names[:16])),
                             tasks(*(bd(offset_param=n) for n in names[16:])))).params
    assert got[0].index is None and [p.index for p in got[1:]] == list(range(32))
    more = [*names, "one_more"]
    with pytest.raises(NotImplementedError, match="33 parameters"):
        lower.lower(module(more, tasks(*(bd(offset_param=n) for n in more[:16])),
                           tasks(*(bd(offset_param=n) for n in more[16:]))))


@pytest.mark.parametrize("core_reads", [False, True])
def test_params_txt(tmp_path: Path, core_reads: bool) -> None:
    """The runtime's parser takes the file, refuses values out of the bounds, and what it stores for a value, times the
    factor of the BD's update, is what the BD's register needs: a length's words, an offset's bytes, a repeat count in
    the queue word's field."""
    body = [M.Configure(0, "in", [bd(offset=256, offset_param="o", length_param="n", dtype="i16")], False, 0),
            M.Configure(1, "in", [bd()], False, 7), M.Start(0), M.Start(1, "r")]
    m = lower.lower(module(["o", "n", "r", "unread"], body, reads=("n",) if core_reads else ()))
    path = tmp_path / "params.txt"
    path.write_text(elf.params_txt(m))
    lines = path.read_text().splitlines()
    assert lines[0] == "4 3" and "main:sequence 3 o n r" in lines and "n o 128 768" in lines
    scratch = np.zeros(3, np.uint32)
    params = _native.ParameterScratchpad(scratch, str(path))
    slot = {p.name: p.index for p in m.params}
    params.write("o", -256 & 0xFFFFFFFF)
    params.write("n", 3)
    params.write("r", 5)
    (d,) = m.devices
    for b in d.buffers:  # (the core's parameter buffer, which the sequence writes)
        b.address = 0x400
    updates = [op for op in sequence.sequence_ops(d, d.sequences[0], m.params) if isinstance(op, ops.Update)]
    by_slot = {(op.index, op.address & 0x1F): op for op in updates}
    length, offset = by_slot[slot["n"], 0x00], by_slot[slot["o"], 0x04]
    assert int(scratch[slot["n"]]) * length.factor == 3 * 128 * 2 // 4
    assert np.int32(scratch[slot["o"]]) * offset.factor == -256 * 2
    assert scratch[slot["r"]] == 5 << 16
    for name, value, message in (("o", 770, "outside"), ("o", 1, "no multiple of 2"), ("r", 8, "outside"),
                                 ("unread", 0, "no slot")):
        with pytest.raises((ValueError, RuntimeError), match=message):
            params.write(name, value)


def test_params_txt_commands() -> None:
    """A fused design's command reads what its entries' sequences read, once; a sequence no entry runs is a command of
    its own."""
    m = lower.lower(module(["a", "b", "c"], tasks(bd(offset_param="b")), tasks(bd(offset_param="a")),
                           tasks(bd(offset_param="c"))))
    m.main = M.Main([4096], [M.Entry("main", s, [(0, 0)]) for s in ("s1", "sequence", "s1")])
    assert elf.params_txt(m).splitlines()[-3:] == ["2", "main:s2 1 c", "main:sequence 2 a b"]
