"""The cores' programs: the control code compiled once, each distinct core linked with the kernels' object.

Peano's clang++ compiles ``cores.source``'s file (one section per function) at -O2 without loop unrolling: -O2 alone
unrolls loops over kernel calls (a prefill library's largest core function grows from 288 B to 2352 B), and control code
gains nothing from it (``cores`` writes out what does). ``-mno-vitis-headers``: without it the driver includes
``aie2pintrin.h`` first, over a second per file. lld links a core's function with crt0, crt1 and ``kernel.o`` under a
linker script, whose text the page linker edits (``operators.paging``: ``MEMORY``, ``*(.text*)`` in ``program``,
``INPUT(kernel.o)``). A script names what differs between cores: the function (``main``), the addresses of its buffers
and the memory regions, so cores with equal scripts share one link.

A core reaches the four data memories around it at 0x40000 (south), 0x50000 (west), 0x60000 (north) and 0x70000 (its
own), so a buffer's address in a script depends on the core that uses it (``buffer_address``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from . import model as M
from .alloc import DataRegion
from .cores import FIRST_CORE_ROW, Program

TARGET = "aie2p-none-unknown-elf"
CORE_MEMORY = 0x10000
SOUTH, WEST, NORTH, OWN = (0x40000 + i * CORE_MEMORY for i in range(4))
# (in a build's directory)
KERNEL_OBJECT, CORE_SOURCE, CORE_OBJECT, PROGRAMS = "kernel.o", "cores.cc", "cores.o", "cores"


class Runner(Protocol):
    """Runs a build tool in the directory ``cwd``, raises where it fails (called from several threads at once)."""

    def __call__(self, cmd: list[str], /, *, cwd: str) -> None: ...


def compile_cores(path: str, *, clang: str, run: Runner) -> None:
    """Compile the cores' C++ file of the build's directory ``path``. ``clang``: Peano's (clang++ or clang)."""
    run([clang, "-c", "-O2", "-fno-unroll-loops", "-std=c++20", "-ffunction-sections", "-fstack-size-section",
         "-mno-vitis-headers", f"--target={TARGET}", CORE_SOURCE, "-o", CORE_OBJECT], cwd=path)


def buffer_address(core: M.Tile, buffer: M.Buffer) -> int:
    """Where the core ``core`` reaches ``buffer``."""
    (col, row), (bcol, brow) = core, buffer.tile
    if buffer.address is None:
        raise ValueError(f"buffer {buffer.name} has no address")
    if (bcol, brow) == (col, row):
        base = OWN
    elif (bcol, brow) == (col, row - 1) and brow >= FIRST_CORE_ROW:
        base = SOUTH
    elif (bcol, brow) == (col - 1, row):
        base = WEST
    elif (bcol, brow) == (col, row + 1):
        base = NORTH
    else:
        raise NotImplementedError(f"buffer {buffer.name} of tile {buffer.tile}: not reachable from the core {core}")
    return base + buffer.address


_HEAD = """ENTRY(__start)
SECTIONS
{
  . = 0x0;
  .text : {
     /* the __start symbol has to come at address zero. */
     *crt0.o(.text*)
     _ctors_start = .;
     _init_array_start = .;
     KEEP(SORT(*.init_array))
     _ctors_end = .;
     _init_array_end = .;
     _dtors_start = .;
     _dtors_end = .;
     *(.text*)
  } > program
  .aie.bank0 : { *(.aie.bank0 .aie.bank0.*) *(*.DM_bankA*) } > bank0
  .aie.bank1 : { *(.aie.bank1 .aie.bank1.*) *(*.DM_bankB*) } > bank1
  .aie.bank2 : { *(.aie.bank2 .aie.bank2.*) *(*.DM_bankC*) } > bank2
  .aie.bank3 : { *(.aie.bank3 .aie.bank3.*) *(*.DM_bankD*) } > bank3
  .data : {
     *(.data*)
     *(.rodata*)
  } > data
  .comment : {
     *(.comment*)
  }
  .symtab : {
     *(.symtab)
  }
  .shstrtab : {
     *(.shstrtab)
  }
  .strtab : {
     *(.strtab)
  }
  .stack_sizes : {
     *(.stack_sizes)
  }
  .tctmemstrtab : {
     *(.tctmemstrtab)
  }
  .tctmemtabl : {
     *(.tctmemtabl)
  }
  .tctmemtab : {
     *(.tctmemtab)
  }
  /DISCARD/ : {
     *(.llvmbc)
     *(.llvmcmd)
  }
"""


def script(region: DataRegion, *, symbols: Mapping[str, tuple[int, int]], turns: Mapping[str, tuple[str, str]],
           kernels: bool, main: str) -> str:
    """The linker script of a core: its memory ``region``, its buffers' ``symbols`` (address: ``buffer_address``, bytes),
    what takes an end of two of them to its other one (``cores.Program.turns``), ``kernel.o`` when the design has
    ``kernels``, and ``main``, its function. A buffer in the core's own memory is written as a run with its size, which
    ``coredump`` reads; the linker finds ``kernel.o`` in its working directory."""
    start, size = region.stack
    runs = [f". = 0x{OWN + start:X};", "_sp_start_value_DM_stack = .;", f". += 0x{size:X}; /* stack */"]
    for name, (address, nbytes) in symbols.items():
        runs += [f". = 0x{address:X};", f"{name} = .;", f". += 0x{nbytes:X};"] if address >= OWN else \
            [f"{name} = 0x{address:X};"]
    runs += [f"{name} = 0x{symbols[a][0] ^ symbols[b][0]:X};" for name, (a, b) in turns.items()]
    tail = ["  .bss : { *(.bss*) } > data", "}", *([f"INPUT({KERNEL_OBJECT})"] if kernels else []),
            f"PROVIDE(main = {main});", ""]
    return region.memory() + _HEAD + "\n".join(["", *runs, *tail])


def core_script(program: Program, device: str, tile: M.Tile, *, region: DataRegion, kernels: bool,
                buffers: Mapping[str, M.Buffer]) -> str:
    """``script`` of the core ``tile`` of ``device``, whose ``buffers`` (by name) have addresses."""
    at = (device, tile)
    symbols = {s: (buffer_address(tile, buffers[b]), buffers[b].type.nbytes) for s, b in program.symbols[at].items()}
    return script(region, symbols=symbols, turns=program.turns[at], kernels=kernels, main=program.function[at])


def link_all(scripts: Mapping[str, str], *, path: str, clang: str, run: Runner,
             threads: int | None = None) -> dict[str, bytes]:
    """The ELF of every program: ``scripts`` maps a program's name to its linker script (``core_script``). In the build's
    directory ``path``, each program's script and ELF go to ``cores/<name>.ld`` and ``.elf``; ``clang``: Peano's clang or
    clang++."""
    os.makedirs(os.path.join(path, PROGRAMS), exist_ok=True)

    def one(name: str) -> bytes:
        file = f"{PROGRAMS}/{name}"
        with open(os.path.join(path, f"{file}.ld"), "w", encoding="utf-8", newline="\n") as f:
            f.write(scripts[name])
        # (as clang whatever the binary: clang++ would link the C++ library)
        run([clang, "--driver-mode=gcc", "-O2", f"--target={TARGET}", "-fuse-ld=lld", CORE_OBJECT, "-Wl,--threads=1",
             "-Wl,--gc-sections", "-Wl,--emit-relocs", "-Wl,--orphan-handling=error", f"-Wl,-T,{file}.ld",
             "-o", f"{file}.elf"], cwd=path)
        with open(os.path.join(path, f"{file}.elf"), "rb") as f:
            return f.read()

    with ThreadPoolExecutor(max_workers=threads or os.cpu_count() or 1) as pool:
        return dict(zip(scripts, pool.map(one, scripts)))
