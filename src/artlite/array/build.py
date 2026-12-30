"""The driver: a design's text and its kernels' object to the files a runtime loads.

Two halves. What needs only the design (lowering, routing, the cores' C++ and its compile) runs in a thread while the
caller compiles the kernels; what needs ``kernel.o`` (its static data's sizes, so the buffers' addresses, so everything
that names an address: links, configuration, sequences) runs after both.

Files, in the build's directory ``path``: ``cores.cc`` / ``cores.o`` (the control code of every core of the design),
``cores/<program>.elf`` and ``.ld`` (each distinct core program and its linker script), ``cores.json`` (which core runs
which: ``_link``), and the outputs: ``main.pdi`` + ``insts.bin`` of one device, or ``<label>.elf`` + ``params.txt`` of a
fused design.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TypedDict, override

from . import alloc, config, cores, elf, link, lower, model, pdi, route, sequence
from .ops import Op, transaction

EMPTY_PDIS = 2  # (a library's loads alternate between two empty PDIs: the firmware skips a load of the one it has)


@dataclass
class Report:
    seconds: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def timed[**P, T](self, name: str, f: Callable[P, T], *a: P.args, **k: P.kwargs) -> T:
        t = time.perf_counter()
        out = f(*a, **k)
        self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t
        return out

    @override
    def __str__(self) -> str:
        return ", ".join([*(f"{n} {what}" for what, n in self.counts.items()),
                          *(f"{name} {s:.2f} s" for name, s in self.seconds.items() if s >= 0.005)])


def build(text: str, *, path: str, clang: str, run: link.Runner, kernels: Callable[[], None], fused: str | None,
          threads: int | None = None) -> Report:
    """Build the design ``text`` (``model.dumps`` of its split stage) into the directory ``path``. ``run`` runs Peano's
    clang ``clang`` for the cores' control code and their links. ``kernels()`` makes ``path``'s ``kernel.o``, if the
    design has kernels (called in this thread while the design is lowered in another); ``fused``: the full ELF's name
    (None: one device, ``main.pdi`` + ``insts.bin``); ``threads``: the links at once."""
    rep = Report()
    start = time.perf_counter()

    def front() -> tuple[dict[tuple[str, model.Tile], set[str]], model.Module, cores.Program]:
        split = rep.timed("load", model.loads, text)
        roots = {(d.name, c.tile): {s.function for s in model.statements(c.body) if isinstance(s, model.Call)}
                 for d in split.devices for c in d.cores}
        m = rep.timed("lower", lower.lower, split)
        for d in m.devices:
            rep.timed("route", route.route, d)
        program = rep.timed("cores.cc", cores.source, m)
        with open(os.path.join(path, link.CORE_SOURCE), "w", encoding="utf-8", newline="\n") as f:
            f.write(program.text)
        rep.timed("cores.o", link.compile_cores, path, clang=clang, run=run)
        return roots, m, program

    with ThreadPoolExecutor(max_workers=1) as pool:
        half = pool.submit(front)
        rep.timed("(kernels)", kernels)
        roots, m, program = half.result()
    rep.seconds["(after both halves' wait)"] = time.perf_counter() - start

    kernel_object = os.path.join(path, link.KERNEL_OBJECT)
    has_kernels = os.path.exists(kernel_object)
    sizes: dict[tuple[str, model.Tile], alloc.StaticData] = {}
    if has_kernels:
        with open(kernel_object, "rb") as f:
            sizes = rep.timed("static data", alloc.static_data, f.read(), roots)
    else:
        nothing = alloc.StaticData((0, 1), ((0, 1),) * alloc.CORE_BANKS)
        sizes = {(d.name, c.tile): nothing for d in m.devices for c in d.cores}
    for d in m.devices:
        rep.timed("addresses", alloc.assign, d, {tile: s for (n, tile), s in sizes.items() if n == d.name})
    images = rep.timed("links", _link, m, program, path=path, clang=clang, run=run, kernels=has_kernels,
                       threads=threads, rep=rep)
    if fused is None:
        (d,) = m.devices
        ops = rep.timed("configuration", config.configure, d, images[d.name])
        with open(os.path.join(path, "main.pdi"), "wb") as f:
            f.write(rep.timed("pdi", lambda: pdi.pdi(pdi.cdo(ops))))
        words = transaction(rep.timed("sequences", sequence.sequence_ops, d, d.sequences[0], m.params))
        words.tofile(os.path.join(path, "insts.bin"))
    elif m.main is None:
        raise ValueError(f"{fused}: the design has no main program")
    else:
        devices = {d.name: d for d in m.devices}
        expanded: dict[str, list[Op]] = {}

        def configuration(name: str) -> list[Op]:
            if name not in expanded:
                expanded[name] = rep.timed("configuration", config.expanded, devices[name], images[name])
            return expanded[name]

        ops = rep.timed("sequences + configuration", sequence.main_program, m, configuration)
        pdis = {i + 1: pdi.empty(i + 1) for i in range(EMPTY_PDIS)} if m.main.expand else {
            i: pdi.pdi(pdi.cdo(config.configure(devices[name], images[name]))) for name, i in sequence.pdi_ids(m).items()}
        with open(os.path.join(path, f"{fused}.elf"), "wb") as f:
            f.write(rep.timed("elf", elf.full_elf, ops, pdis, n_args=len(m.main.args)))
        with open(os.path.join(path, "params.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(elf.params_txt(m))
    rep.seconds["total"] = time.perf_counter() - start
    return rep


class _Core(TypedDict):
    """A core of ``cores.json``."""

    program: str
    function: str
    locks: list[int]
    buffers: dict[str, str]


def _link(m: model.Module, program: cores.Program, *, path: str, clang: str, run: link.Runner, kernels: bool,
          threads: int | None, rep: Report) -> dict[str, dict[model.Tile, bytes]]:
    """{device: {tile: its core's ELF}}: cores with equal linker scripts share one program, named after its function.
    ``cores.json`` says which core runs which program, and what its control code is, acquires and names."""
    names: dict[str, str] = {}  # linker script -> its program's name
    used: Counter[str] = Counter()
    table: dict[str, dict[str, _Core]] = {}
    for d in m.devices:
        buffers, locks = {b.name: b for b in d.buffers}, _acquired(d)
        table[d.name] = {}
        for c in d.cores:
            function = program.function[d.name, c.tile]
            text = link.core_script(program, d.name, c.tile, region=alloc.data_region(d, c.tile), kernels=kernels,
                                    buffers=buffers)
            if text not in names:
                names[text] = f"{function}_{used[function]}"
                used[function] += 1
            table[d.name][f"{c.tile[0]}_{c.tile[1]}"] = {
                "program": names[text], "function": function, "locks": locks[c.tile],
                "buffers": program.symbols[d.name, c.tile]}
    elfs = link.link_all({name: text for text, name in names.items()}, path=path, clang=clang, run=run,
                         threads=threads)
    with open(os.path.join(path, "cores.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(table, f)
    rep.counts |= {"devices": len(m.devices), "cores": sum(map(len, table.values())), "programs": len(names),
                   "core functions": len(set(program.function.values()))}
    return {d.name: {c.tile: elfs[table[d.name][f"{c.tile[0]}_{c.tile[1]}"]["program"]] for c in d.cores}
            for d in m.devices}


def _acquired(d: model.Device) -> dict[model.Tile, list[int]]:
    """Per core the locks its control code acquires, by the id the core uses (0-15 the south neighbour's, 16-31 the
    west's, 32-47 the north's, 48-63 its own)."""
    lock, port = {k.name: k for k in d.locks}, {p.name: p for p in d.ports}

    def taken(body: list[model.Statement]) -> set[str]:
        return ({port[s.end].acquire for s in model.statements(body) if isinstance(s, model.Acquire)}
                | {s.lock for s in model.statements(body) if isinstance(s, model.UseLock) and s.action != "release"})

    return {c.tile: sorted(cores.lock_id(c.tile, lock[n]) for n in taken(c.body)) for c in d.cores}
