"""A full ELF of the NPU that holds one program, the main one of a fused design, and the text of a library's
``params.txt``.

The file is a configuration with one kernel, ``main``, in the form of XRT's assembler (aiebu-asm), which both of its
readers take: Artlite's ``elf_parser`` and XRT's runtime.

- ``.pdi.N``: the PDIs the program loads, by their ids, in the order of their names.
- ``.ctrltext.0`` / ``.group.0``: the kernel's instance ``sequence``, the program: its transaction, the address bits of
  every shim BD that a patch operation names cleared.
- ``.dynsym`` / ``.rela.dyn``: what the loader fills in. A symbol per name and size: an argument's index ("0".."n-1";
  size: the bytes of the BD's transfer), type 5 at the BD's first word, addend: the offset in the argument;
  ``.pdi.N``, type 8 at a PDI load's address word; ``scratch-pad-ctrl`` (size: the scratchpad's bytes), type 8 at the
  scratchpad's address word.
- ``.symtab``: the kernel's mangled name (``_Z4main`` and ``Pc`` per argument) and its instances, which each group's
  ``sh_info`` names: XRT finds "main:sequence" there.
- ``.note.xrt.configuration`` (the partition's columns), ``.note.xrt.UID`` (MD5 of the loaded sections).

Program headers (PT_PHDR, then a PT_LOAD per loaded section), the loaded sections, the others, the section headers.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from . import model as M
from . import ops as O
from .ops import Op

_PROGBITS, _SYMTAB, _STRTAB, _RELA, _DYNAMIC, _NOTE, _DYNSYM, _GROUP = 1, 2, 3, 4, 6, 7, 11, 17
_ALLOC_EXEC = 6
_PT_LOAD, _PT_PHDR = 1, 6
_EHSIZE, _PHENT, _SHENT, _SYMENT, _RELAENT = 52, 32, 40, 16, 12
_OSABI_AIE2P, _ABI_VERSION, _MACHINE = 0x45, 0x21, 1
_PATCH_SHIM_48, _PATCH_ADDRESS_64 = 5, 8
_GLOBAL_OBJECT, _WEAK_FUNC, _WEAK_OBJECT = 0x11, 0x22, 0x21
_SCRATCHPAD = "scratch-pad-ctrl"
_SHIM_BD0, _SHIM_BD_BYTES, _SHIM_BDS = 0x1D000, 32, 16
_REGISTER = 0xFFFFF
_ROW = 0x1F << 20
_MAX_ARGUMENT = 512


@dataclass
class _Section:
    name: str
    type: int
    data: bytes
    flags: int = 0
    addr: int = 0
    link: int = 0
    info: int = 0
    align: int = 0
    entsize: int = 0
    offset: int = 0


@dataclass(frozen=True)
class _Reloc:
    offset: int  # (bytes into the control text)
    symbol: str
    size: int
    type: int
    addend: int


def _control(ops: list[Op], pdis: dict[int, bytes], n_args: int) -> tuple[bytearray, list[_Reloc]]:
    """The transaction of ``ops`` as the ELF stores it, and its relocations in the order of the operations."""
    text = bytearray(O.transaction(ops).tobytes())
    bds: dict[int, tuple[int, int]] = {}  # a BD's first register, as block-written last: (byte in the text, bytes)
    relocs: list[_Reloc] = []
    at = 16  # (the header)
    for op in ops:
        if isinstance(op, O.Block):
            address, words = op
            for i in range(0, len(words), _SHIM_BD_BYTES // 4):
                bds[address + 4 * i] = (at + 16 + 4 * i, int(words[i]) * 4)
            at += 16 + 4 * len(words)
            continue
        if isinstance(op, O.Patch):
            address, argument, offset = op
            register = address & ~0xF
            bd = (register & _REGISTER) - _SHIM_BD0
            if (address & (_SHIM_BD_BYTES - 1) != 4 or address & _ROW
                    or not 0 <= bd < _SHIM_BDS * _SHIM_BD_BYTES):
                raise NotImplementedError(f"ELF: a patch of {address:#x}, not a shim BD's address")
            if register not in bds:
                raise ValueError(f"ELF: a patch of {address:#x} before the block write of its BD")
            if not 0 <= argument < min(n_args, _MAX_ARGUMENT + 1):
                raise ValueError(f"ELF: a patch with argument {argument} of {n_args}")
            start, nbytes = bds[register]
            word1, word2 = struct.unpack_from("<II", text, start + 4)
            word1, word2 = word1 & 3, word2 & 0xFFFF0000
            if offset > 0xFFFFFFFF:  # (a relocation's addend has 32 bits: the BD holds the offset itself)
                word1 |= offset & 0xFFFFFFFC
                word2 |= offset >> 32 & 0xFFFF
                offset = 0
            struct.pack_into("<II", text, start + 4, word1, word2)
            relocs.append(_Reloc(start, str(argument), nbytes, _PATCH_SHIM_48, offset))
        elif isinstance(op, O.LoadPdi):
            if op.id not in pdis:
                raise ValueError(f"ELF: the program loads PDI {op.id}, which it is not given")
            relocs.append(_Reloc(at + 8, f".pdi.{op.id}", 0, _PATCH_ADDRESS_64, 0))
        elif isinstance(op, O.Scratchpad):
            relocs.append(_Reloc(at + 8, _SCRATCHPAD, op.nbytes, _PATCH_ADDRESS_64, 0))
        at += 4 * len(O.encode(op))
    assert at == len(text)
    return text, relocs


class _Strings:
    """A string table: every addition appends."""

    def __init__(self) -> None:
        self.data = bytearray(1)

    def add(self, s: str) -> int:
        at = len(self.data)
        self.data += s.encode() + b"\0"
        return at


def _symbol(name: int, *, size: int, info: int, section: int) -> bytes:
    return struct.pack("<IIIBBH", name, 0, size, info, 0, section)


def _note(kind: int, desc: bytes) -> bytes:
    return struct.pack("<3I", 4, len(desc), kind) + b"XRT\0" + desc


def _image(sections: list[_Section]) -> bytes:
    """The ELF file of ``sections`` (without the null section)."""
    names = _Strings()
    name_offsets = [names.add(s.name) for s in sections]
    sections[0].data = bytes(names.data)
    loaded = [s for s in sections if s.type == _PROGBITS]
    others = [s for s in sections if s.type != _PROGBITS]
    phnum = 1 + len(loaded)
    at = _EHSIZE + _PHENT * phnum
    for s in loaded + others:
        if s.align > 1:
            at += -at % s.align
        s.offset = at
        at += len(s.data)
    shoff = at + 16 - at % 16
    head = struct.pack("<4s5B7x2H5I6H", b"\x7fELF", 1, 1, 1, _OSABI_AIE2P, _ABI_VERSION, 2, _MACHINE, 1, 0, _EHSIZE,
                       shoff, 0, _EHSIZE, _PHENT, phnum, _SHENT, len(sections) + 1, 1)
    phdrs = struct.pack("<8I", _PT_PHDR, _EHSIZE, 0, 0, _PHENT * phnum, _PHENT * phnum, 4, 0)
    phdrs += b"".join(struct.pack("<8I", _PT_LOAD, s.offset, s.addr, 0, len(s.data), len(s.data), 5, 16)
                      for s in loaded)
    out = bytearray(shoff + _SHENT * (len(sections) + 1))
    out[:len(head) + len(phdrs)] = head + phdrs
    for i, (s, name) in enumerate(zip(sections, name_offsets), start=1):
        out[s.offset:s.offset + len(s.data)] = s.data
        struct.pack_into("<10I", out, shoff + _SHENT * i, name, s.type, s.flags, s.addr, s.offset, len(s.data),
                         s.link, s.info, s.align, s.entsize)
    return bytes(out)


def full_elf(main_ops: list[Op], pdis: dict[int, bytes], *, n_args: int, columns: int = 8, kernel: str = "main",
             instance: str = "sequence") -> bytes:
    """The full ELF of the program ``main_ops``, a kernel of ``n_args`` buffer arguments on ``columns`` columns, with
    the PDIs it loads (``pdis``: by id)."""
    if n_args < 1:
        raise NotImplementedError("ELF: a kernel without arguments")
    text, relocs = _control(main_ops, pdis, n_args)
    sections = [_Section(".shstrtab", _STRTAB, b"", align=1), _Section(".strtab", _STRTAB, b""),
                _Section(".symtab", _SYMTAB, b"", link=2, info=1, align=4, entsize=_SYMENT)]

    def add(section: _Section) -> int:
        sections.append(section)
        return len(sections)  # (its index: the null section is 0)

    address = 0

    def load(name: str, data: bytes) -> int:
        nonlocal address
        index = add(_Section(name, _PROGBITS, data, _ALLOC_EXEC, address, align=16))
        address += len(data) + -len(data) % 16
        return index

    def group(number: int, member: int, symbol: int) -> None:
        add(_Section(f".group.{number}", _GROUP, struct.pack("<II", 1, member), link=3, info=symbol, align=16,
                     entsize=4))

    for number in sorted(pdis, key=str):  # (in the order of their section names: .pdi.12 before .pdi.3)
        load(f".pdi.{number}", pdis[number])
    strings = _Strings()
    symtab = bytes(_SYMENT)
    symtab += _symbol(strings.add(f"_Z{len(kernel)}{kernel}" + "Pc" * n_args), size=0, info=_WEAK_FUNC, section=0)
    # (an instance's symbol names its kernel's symbol, 1, where a section index would be)
    symtab += _symbol(strings.add(instance), size=0, info=_WEAK_OBJECT, section=1)
    program = load(".ctrltext.0", bytes(text))
    if relocs:
        dynamic_strings = _Strings()
        dynsym = bytearray(_SYMENT)
        indices: dict[tuple[str, int], int] = {}
        rela = bytearray()
        for r in relocs:
            key = (r.symbol, r.size)
            index = indices.get(key)
            if index is None:
                index = indices[key] = len(indices) + 1
                dynsym += _symbol(dynamic_strings.add(r.symbol), size=r.size, info=_GLOBAL_OBJECT, section=program)
            rela += struct.pack("<III", r.offset, index << 8 | r.type, r.addend)
        dynstr_index = add(_Section(".dynstr", _STRTAB, bytes(dynamic_strings.data)))
        dynsym_index = add(_Section(".dynsym", _DYNSYM, bytes(dynsym), link=dynstr_index, info=1, align=8,
                                    entsize=_SYMENT))
        rela_index = add(_Section(".rela.dyn", _RELA, bytes(rela), link=dynsym_index, align=8, entsize=_RELAENT))
        # (DT_RELA holds the relocation section's index, DT_RELASZ its size)
        add(_Section(".dynamic", _DYNAMIC, struct.pack("<4I", 7, rela_index, 8, len(rela)), link=dynstr_index,
                     align=8, entsize=8))
    group(0, program, 2)
    add(_Section(".note.xrt.configuration", _NOTE, _note(6, struct.pack("<I", columns)), align=1))
    uid = hashlib.md5(usedforsecurity=False)
    for s in sections:
        if s.type == _PROGBITS:
            uid.update(s.data)
    add(_Section(".note.xrt.UID", _NOTE, _note(4, uid.digest()), align=1))
    sections[1].data = bytes(strings.data)
    sections[2].data = symtab
    return _image(sections)


# --- params.txt -------------------------------------------------------------------------------------------------------


def _reads(body: list[M.Op], params: dict[int, str], *, by_bd: dict[str, None], by_core: dict[str, None]) -> None:
    """The parameters a runtime sequence reads: its BDs' and starts' (``by_bd``), then those it writes into cores
    (``by_core``), each in the order of first use."""
    for s in body:
        if isinstance(s, M.Configure):
            for bd in s.bds:
                for name in (bd.offset_param, bd.length_param):
                    if name is not None:
                        by_bd[name] = None
        elif isinstance(s, M.Start):
            if s.repeat_param is not None:
                by_bd[s.repeat_param] = None
        elif isinstance(s, M.AddFromScratchpad):
            if s.index not in params:
                raise NotImplementedError(f"params.txt: state-table entry {s.index} is no core parameter's alone")
            by_core[params[s.index]] = None


def params_txt(module: M.Module) -> str:
    """The ``params.txt`` of a module of the addresses stage: each parameter (name, state-table entry, type, kind,
    bounds), the joint bounds of a length and an offset, each command with the parameters it reads, and the offsets'
    multiples.

    A command is a run the host starts: a fused design's main sequence ("main:sequence", which reads what its entries'
    sequences read, in their order), and every sequence no entry runs ("device:sequence")."""
    core: dict[int, list[str]] = {}
    for p in module.params:
        if p.kind == "core" and p.index is not None:
            core.setdefault(p.index, []).append(p.name)
    by_index = {i: names[0] for i, names in core.items() if len(names) == 1}

    slots = 1 + max((p.index for p in module.params if p.index is not None), default=-1)
    lines = [f"{len(module.params)} {slots}"]
    for p in module.params:
        if not p.kind:
            raise ValueError(f"params.txt: parameter {p.name} has no kind (a module of the split stage)")
        bounds = "- -" if p.min is None or p.max is None else f"{p.min} {p.max}"
        lines.append(f"{p.name} {'-' if p.index is None else p.index} {p.type} {p.kind} {bounds}")
    joint = [f"{p.name} {offset} {step} {most}" for p in module.params for offset, step, most in p.joint]
    lines += [str(len(joint)), *joint]

    sequences = {(d.name, s.name): s for d in module.devices for s in d.sequences}

    def reads(keys: list[tuple[str, str]]) -> list[str]:
        out: dict[str, None] = {}
        for key in keys:
            by_bd: dict[str, None] = {}
            by_core: dict[str, None] = {}
            _reads(sequences[key].body, by_index, by_bd=by_bd, by_core=by_core)
            out |= by_bd
            out |= by_core
        return list(out)

    entries = [] if module.main is None else [(e.device, e.sequence) for e in module.main.entries]
    called = set(entries)
    commands = [(f"{d}:{s}", reads([(d, s)])) for d, s in sequences if (d, s) not in called]
    if module.main is not None:
        commands.append(("main:sequence", reads(list(dict.fromkeys(entries)))))
    lines.append(str(len(commands)))
    lines += [" ".join((name, str(len(names)), *names)) for name, names in commands]

    multiples = [f"{p.name} {p.multiple}" for p in module.params if p.multiple is not None]
    if multiples:
        lines += [str(len(multiples)), *multiples]
    return "\n".join(lines) + "\n"
