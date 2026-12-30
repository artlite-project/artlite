"""docs/paging.md's figures: docs/images/paging/<name>.svg and <name>-dark.svg. The byte counts of cores and pages are the
schedule ledger's (tests/schedule_ledger.jsonl): run this again when it changes.

    python docs/paging_diagrams.py
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from figkit import DOCS, WIDTH, Fig, mono_width

PM = 16384  # a core's program memory in bytes
COLS = 8


@dataclass(frozen=True)
class Core:
    """A paged core's program: its resident bytes and its pages' bytes."""
    resident: int
    pages: dict[str, int]

    @property
    def total(self) -> int:
        return self.resident + sum(self.pages.values())


def paged_core(app: str, row: int) -> Core:
    for line in (DOCS.parent / "tests" / "schedule_ledger.jsonl").open():
        r = json.loads(line)
        if r.get("core") == row and "pages" in r and app in r["apps"]:
            return Core(r["slot"], r["pages"])
    raise SystemExit(f"schedule ledger: no paged core in row {row} of {app}")


def kb(n: int) -> str:
    return f"{n / 1024:.0f} KB"


def slot(fig: Fig, x: float, y: float, w: float, h: float, used: float, name: str = "", cls: str = "buf code") -> None:
    """The slot, a frame around a page of ``used`` px (``x``, ``y``: the page's corner; ``w``: the slot's width)."""
    fig.rect(x - 3.5, y - 3.5, w + 7, h + 7, "slot", 6)
    fig.rect(x, y, used, h, cls, 3)
    if name:
        fig.text(x + used / 2, y + h / 2 + 4, name, "v on-code" if cls == "solid code" else "v", "middle", w=used)


def time_strip(fig: Fig, y: float, ops: list[tuple[str, str, float]]) -> None:
    """What an array does over time, a block per (text, kind, share of the width)."""
    x, scale = 0.0, WIDTH / sum(w for *_, w in ops)
    for name, kind, w in ops:
        fig.buf(x + 1, y, w * scale - 2, 26, name, kind, "v")
        x += w * scale


# ---- the problem


def classic() -> Fig:
    """One operator's design: what configures the tiles, and the data's way through them."""
    fig = Fig(desc="A classic design: the command processor writes the configuration (main.pdi) into the shim, memory and "
              "core tiles, then runs insts.bin: data flows from DDR through the shim and memory tiles into the core's data "
              "memory and back. In time, every change of operator is a new configuration", height=336)
    fig.card(1, 1, 110, 34, "main.pdi", kind="code", tcls="m")
    fig.card(1, 51, 110, 34, "insts.bin", tcls="m")
    fig.card(180, 1, 150, 84, "command processor")
    fig.arrow("code", (111, 18), (178, 18))
    fig.arrow("ctl", (111, 68), (178, 68))

    top, go, back = 116, 206, 246  # the tiles' top, the lanes to the core and back
    ddr, shim, mem, core = (0, 110), (180, 130), (394, 160), (638, 242)  # x, width
    fig.rect(ddr[0], top, ddr[1], 162, "panel", 8)
    fig.text(12, top + 20, "DDR", "h")
    for (x, w), name in ((shim, "Shim tile"), (mem, "Memory tile"), (core, "Core tile")):
        fig.tile(x, top, w, 162, name)
        if name == "Shim tile":
            fig.arrow("code", (x + w - 30, 85), (x + w - 30, top - 2))
        else:
            fig.arrow("code", (330, 43), (x + w - 30, 43), (x + w - 30, top - 2))
    fig.text(427, 36, "configures", "s", "middle")
    fig.arrow("ctl", (218, 85), (218, top - 2))
    fig.label(226, 104, "runs", "start")
    for y, inner, outer in ((go, "in", "input"), (back, "out", "output")):
        fig.buf(ddr[0] + 14, y - 14, 82, 28, outer, "data", "v")
        fig.buf(mem[0] + 40, y - 14, 80, 28, inner, "data", "v")
        fig.buf(core[0] + 40, y - 14, 60, 28, inner, "data", "v")
    right, left = ("MM2S", "S2MM"), ("S2MM", "MM2S")  # a gap's ports: to the core, and back
    fig.arrow("data", (96, go), (shim[0] - 2, go))
    fig.arrow("data", (shim[0], back), (98, back))
    for (x0, w), (x1, _) in ((shim, mem), (mem, core)):
        fig.arrow("data", (x0 + w + 21, go), (x1 - 22, go))
        fig.arrow("data", (x1 - 21, back), (x0 + w + 22, back))
        for y, (a, b) in ((go, right), (back, left)):
            fig.port(x0 + w, y, a, "data")
            fig.port(x1, y, b, "data")
    fig.card(core[0] + 40, 146, 188, 32, "program memory", kind="code")
    fig.card(core[0] + 142, go - 14, 86, 68, "core")
    fig.arrow("code", (core[0] + 185, 178), (core[0] + 185, go - 16))
    fig.arrow("data", (core[0] + 100, go), (core[0] + 140, go))
    fig.arrow("data", (core[0] + 142, back), (core[0] + 102, back))
    time_strip(fig, 308, [("configure A", "code", 1), ("run A", "data", 1.6), ("configure B", "code", 1),
                          ("run B", "data", 1.4), ("configure A", "code", 1), ("run A", "data", 1.6)])
    return fig


def overlay() -> Fig:
    """The vision overlay's streams: a row's broadcast from one shim tile, a column's activations."""
    fig = Fig(desc="The vision overlay: shim tiles 0, 2, 4 and 6 each broadcast commands and weights to the eight cores of a "
              "row; each column's memory tile exchanges activations with its four cores and, through its shim tile, with "
              "DDR. In time, one configuration, then operation after operation", height=394)
    x0, pitch, w, h = 96, 86, 58, 26
    rows = [150, 106, 62, 18]  # the core rows' tops, row 2 first
    mem, shim, ddr = 206, 262, 316
    lane = [x0 + c * pitch for c in range(COLS)]
    for r, y in enumerate(rows):  # a row's broadcast
        x, m = lane[2 * r] + 13, y + h / 2
        fig.wire("wts", (x, ddr), (x, m))
        fig.wire("wts", (lane[0] + 8, m), (lane[-1] + w - 8, m))
        fig.arrow("wts", (x, ddr), (x, shim + h + 2))
    for x in lane:  # a column's activations: through the shim and memory tiles, then each core's from the memory tile
        fig.wire("data", (x + 31, mem), (x + 31, rows[-1] + h))
        fig.wire("data", (x + 45, mem), (x + 45, rows[-1] + h))
        for below, above in pairwise((ddr, shim, mem, rows[0])):
            fig.arrow("data", (x + 31, below), (x + 31, above + h + 2))
            fig.arrow("data", (x + 45, above + h), (x + 45, below - 2))
    for x in lane:
        for y in rows:
            fig.rect(x, y, w, h, "core", 5)
        fig.rect(x, mem, w, h, "mem", 5)
        fig.rect(x, shim, w, h, "mem", 5)
    for y, name in ((rows[2] + h + 13, "cores"), (mem + 17, "memory tiles"), (shim + 17, "shim tiles")):
        fig.text(0, y, name, "v")
    fig.rect(lane[0], ddr, lane[-1] + w - lane[0], h, "card", 5)
    fig.text((lane[0] + lane[-1] + w) / 2, ddr + 17, "DDR", "t", "middle")
    end = lane[-1] + w + 14
    fig.text(end, rows[3] + h / 2 + 4, [("B", "vb"), ("  commands,", "s")], "s")
    fig.text(end, rows[3] + h / 2 + 18, "weights", "s")
    fig.text(end, mem - 11, [("A, O", "vb"), ("  activations", "s")], "s")
    time_strip(fig, 368, [("configure", "code", 1), *((n, "data", s) for n, s in (
        ("norm", 0.7), ("GEMM", 1.3), ("attention", 1.3), ("GEMM", 1.3), ("norm", 0.7), ("GEMM", 1), ("attention", 1.2),
        ("convolution", 1.6)))])
    return fig


# ---- resident code, a slot and pages

ROLES = (("attention", "acvwsg"), ("norms", ("gn", "ln")), ("GEMM epilogues", "rde"))  # the vision overlay's pages


def budget() -> Fig:
    """All the code of a vision overlay core over its program memory, to one scale."""
    core = paged_core("sd15", 2)
    pages = [(group, name, core.pages[name]) for group, names in ROLES for name in names]
    assert len(pages) == len(core.pages)
    fig = Fig(desc=f"The code of a vision overlay core, {core.total} bytes: {core.resident} resident and {len(pages)} pages, "
              f"above its program memory of 16 KB to the same scale: the resident code and a slot, which holds one page at "
              "a time", height=172)
    s = (WIDTH - 60) / core.total
    y, h, start = 28, 38, core.resident * s
    fig.rect(0, y, start - 1, h, "res", 4)
    fig.text(start / 2, y + h / 2 + 4, "resident", "v", "middle", w=start)
    x, spans, shown = start, {}, max(core.pages, key=lambda k: core.pages[k])
    for group, name, n in pages:
        fig.rect(x + 1, y, n * s - 2, h, "solid code" if name == shown else "buf code", 4, f"{n} bytes")
        if name == shown:
            sx, sw = x + 1, n * s - 2
        a, _ = spans.get(group, (x, x))
        spans[group] = (a, x + n * s)
        x += n * s
    for group, (a, b) in spans.items():
        fig.text((a + b) / 2, y - 13, group, "s", "middle", w=b - a)
        fig.path(f"M{a + 1:g},{y - 7}H{b - 1:g}", "axis")
    fig.text(x + 8, y + h / 2 + 4, kb(core.total), "t")
    low = 126
    fig.rect(0, low, start - 6, h, "res", 4)
    fig.text(start / 2, low + h / 2 + 4, "resident", "v", "middle")
    slot(fig, start + 1, low, (PM - core.resident) * s - 2, h, sw, cls="solid code")
    fig.arrow("code", (sx + sw / 2, y + h), (sx + sw / 2, 94), (start + 1 + sw / 2, 94), (start + 1 + sw / 2, low - 6))
    fig.label((sx + start) / 2, 98, "one page at a time")
    fig.text(PM * s + 12, low + h / 2 + 4, [("16 KB", "t"), ("  program memory", "s")], "t")
    return fig


CORES = (("Vision overlay", "", "sd15", 2), ("Qwen4 35B-A3B", "helper core", "qwen4-35B-A3B-UD-IQ4_XS-dflash", 3),
         ("DiT overlay", "", "moss-image", 2), ("Swift 1.5", "main core", "swift-1.5-APEX", 4),
         ("Qwen4 35B-A3B", "main core", "qwen4-35B-A3B-UD-IQ4_XS-dflash", 4), ("LFM3", "attention core", "lfm3-Q4_K_M", 5))


def cores() -> Fig:
    """The paged cores' code against their program memory, to one scale."""
    rows = sorted(((name, role, paged_core(app, row)) for name, role, app, row in CORES), key=lambda r: -r[2].total)
    fig = Fig(desc="The code of six kinds of paged core against their 16 KB of program memory: " + "; ".join(
        f"{name} {role}".strip() + f", {c.resident} bytes resident and {len(c.pages)} pages, {kb(c.total)} in all"
        for name, role, c in rows))
    x0, h = 196, 22
    s = (WIDTH - x0 - 52) / rows[0][2].total
    line, y = x0 + PM * s, 24.0
    fig.text(line, 11, [("16 KB", "t")], "t", "middle")
    for name, role, c in rows:
        fig.text(0, y + 15, [(name, "t"), (f"  {role}", "s")], "t")
        fig.rect(x0, y, c.resident * s - 1, h, "res", 3, f"resident: {c.resident} bytes")
        x = x0 + c.resident * s
        for page, n in c.pages.items():
            fig.rect(x + 0.75, y, n * s - 1.5, h, "buf code", 2.5, f"{page}: {n} bytes")
            x += n * s
        fig.text(x + 8, y + 15, kb(c.total), "v")
        y += h + 9
    fig.path(f"M{line:g},17V{y - 5:g}", "limit")
    fig.y = y - 4
    return fig


def entries() -> Fig:
    """Resident code calls the loaded page through the state words."""
    fig = Fig(desc="Resident code compares state word 0, the loaded page's id, with the page it needs, calls the page's first "
              "function through word 1 and its second through word 2, or resident code where word 2 is 0; the page wrote "
              "the words when it was loaded", height=192)
    fig.panel(0, 0, 330, 192, "Resident code")
    fig.rect(14, 38, 302, 140, "card", 6)
    fig.panel(386, 0, 176, 192, "State words")
    fig.panel(618, 0, 262, 192, "Program memory")
    code = (("if (state[0] != Q4_K) load(Q4_K);", "Q4_K"), ("state[1](tile);", "address"),
            ("if (state[2]) state[2](rows);", "address"), ("", "0"))
    rows = [58 + 33 * i for i in range(4)]
    for i, (y, (line, value)) in enumerate(zip(rows, code, strict=True)):
        if line:
            fig.text(28, y + 4, line, "m")
            fig.arrow("ctl dash", (38 + mono_width(line), y), (398, y))
        fig.text(404, y + 4, str(i), "m2")
        fig.buf(424, y - 12, 122, 24, value, "ctl" if value == "0" else "code", "m")
    fig.text(28, rows[2] + 22, "else collect(rows);", "m")
    fig.rect(632, 38, 234, 26, "res", 4)
    fig.text(749, 55, "resident", "v", "middle")
    fig.rect(632, 72, 234, 106, "slot", 6)
    for y, name in zip(rows[1:3], ("pgf0_q4_k", "pgx_q4_k"), strict=True):
        fig.card(662, y - 12, 190, 26, name, kind="code", tcls="m")
        fig.arrow("code", (546, y), (660, y))
    fig.text(757, 164, "page Q4_K", "t", "middle")
    return fig


# ---- writing program memory at run time


def packets() -> Fig:
    """A page in its two slots, one packet and the last packets enlarged."""
    n = paged_core("sd15", 2).pages["ln"] // 16  # packets of code, 4 words each
    per = 240  # packets a slot holds
    fig = Fig(desc=f"A page of {n} packets of code fills one slot of {per} packets and part of a second. A packet is a stream "
              "header, a control header and four words of code. After the code come the state words, the loop end "
              "register, fillers and, last, the wake lock", height=200)
    w, y, h = 434, 90, 34
    b1 = WIDTH - w
    split = b1 + w * (n - per) / per

    def zoom(a: float, b: float, y0: float, x: float, x1: float, y1: float) -> None:
        fig.path(f"M{a:g},{y0:g}L{x:g},{y1:g}H{x1:g}L{b:g},{y0:g}z", "zoom")

    zoom(120, 124, y, 0, 520, 36)
    zoom(split, WIDTH, y + h, 380, WIDTH, y + h + 40)
    x = 0.0
    for name, cw, kind in (("stream header", 104, "ctl"), ("control header", 112, "ctl"), *(("code", 76, "code"),) * 4):
        fig.buf(x + 0.75, 2, cw - 1.5, 34, name, kind, "v")
        x += cw
    fig.rect(0, y, w, h, "buf code", 4)
    fig.rect(120, y, 4, h, "solid code", 0)
    fig.text(w / 2, y + 21, "code", "v", "middle")
    fig.rect(b1, y, split - b1 - 1, h, "buf code", 4)
    fig.text((b1 + split) / 2, y + 21, "code", "v", "middle")
    fig.rect(split, y, w - (split - b1), h, "still", 4)
    fig.rect(WIDTH - 4, y, 4, h, "solid code", 1)
    fig.text(0, y - 8, "B slot 1", "s")
    fig.text(b1, y - 8, "B slot 2", "s")
    x = 380.0
    for name, cw, cls in (("state words", 100, "buf code"), ("loop end", 84, "buf code"), ("filler", 74, "still"),
                          ("filler", 74, "still"), ("…", 32, ""), ("filler", 58, "still"), ("wake lock", 78, "solid code")):
        if cls:
            fig.rect(x + 0.75, 164, cw - 1.5, 34, cls, 4)
        fig.text(x + cw / 2, 185, name, "v on-code" if cls == "solid code" else "v", "middle", w=cw)
        x += cw
    return fig


def steps() -> Fig:
    """A core loads the page that arrived in its input stream."""
    fig = Fig(desc="A page arrives through S2MM 1 in the core's two B slots; the core releases lock 7 and sleeps; MM2S 1 streams "
              "the slots into the tile's own TileControl, which writes the page into the program memory's slot, then the "
              "state words, then lock 9, which wakes the core", height=240)
    fig.tile(40, 0, 840, 240, "Core tile")
    top, low = 86, 186
    fig.arrow("wts", (0, top), (54, top))
    fig.text(0, top - 12, "B", "vb")
    fig.card(56, top - 22, 70, 44, "S2MM 1", kind="wts", tcls="m")
    fig.card(160, top - 34, 116, 68, kind="")
    for y in (top - 28, top + 2):
        fig.buf(167, y, 102, 26, "page", "code", "v")
    fig.card(326, top - 22, 78, 44, "MM2S 1", kind="code", tcls="m")
    fig.card(486, top - 22, 100, 44, "TileControl", kind="code", tcls="m")
    fig.arrow("wts", (126, top), (158, top))
    fig.arrow("code", (276, top), (324, top))
    fig.arrow("code", (404, top), (484, top))
    fig.card(326, low - 22, 260, 44, "core", "asleep")
    for x, name, up in ((346, "lock 7", True), (384, "lock 8", False), (536, "lock 9", False)):
        a, b = (low - 22, top + 24) if up else (top + 22, low - 24)
        fig.arrow("code" if name == "lock 9" else "ctl", (x, a), (x, b))
        fig.text(x + (-8 if up else 8), (top + low) / 2 + 4, name, "v", "end" if up else "start")
    fig.card(650, 40, 214, 126)
    fig.text(664, 60, "program memory", "t")
    fig.rect(664, 70, 186, 34, "res", 4)
    fig.text(757, 91, "resident", "v", "middle")
    slot(fig, 667.5, 113.5, 179, 36, 160, "page")
    fig.card(650, low - 6, 214, 44, "state words", kind="code")
    fig.arrow("code", (586, top), (618, top), (618, 132), (662, 132))
    fig.arrow("code", (586, top), (618, top), (618, low + 16), (648, low + 16))
    return fig


SPLIT = (("norm", 30, (4, 5)), ("GEMM", 150, (2, 3, 4, 5)), ("", 12, (4, 5)), ("self-attention", 180, (2, 3, 4, 5)),
         ("", 12, (4, 5)), ("GEMM", 150, (2, 3, 4, 5)), ("norm", 30, (4, 5)), ("GEMM", 130, (2, 3, 4, 5)),
         ("cross-attention", 110, (2, 3)))  # what a step runs, how long (px), on which rows; "": a switch by the host


def timeline() -> Fig:
    """The four core rows in time, the code split between them against pages."""
    fig = Fig(desc="Part of a transformer block on the four core rows. With the code split between the rows, the norms run on "
              "two rows and cross-attention on the other two, and the host switches two rows before and after "
              "self-attention. With pages every row runs every operation, after a short load", height=308)
    x0, h, y = 64, 20, 0
    for title, split in (("Code split between the rows", True), ("Pages", False)):
        fig.text(0, y + 14, title, "h")
        top, x, last = y + 44, float(x0), ""
        for i, r in enumerate((5, 4, 3, 2)):
            fig.text(0, top + i * (h + 2) + 14, f"row {r}", "s")
        for name, w, on in SPLIT:
            if not split:
                if not name:
                    continue
                if name != "GEMM" and name != last:
                    fig.rect(x + 0.75, top, 4.5, 4 * h + 6, "solid code", 1.5)
                    if not last:
                        fig.text(x, top + 4 * h + 20, "page load", "s")
                    x += 6
                    last = name
                w, on = w * len(on) / 4, (2, 3, 4, 5)
            for i, r in enumerate((5, 4, 3, 2)):
                cls = ("buf data" if name else "solid ctl") if r in on else "idle"
                fig.rect(x + 0.75, top + i * (h + 2), w - 1.5, h, cls, 3)
            if name:
                fig.text(x + w / 2, top - 8, name, "s", "middle")
            else:
                fig.text(x + w / 2, top + 4 * h + 20, "switch", "s", "middle")
            x += w
        y += 160
    return fig


def memtile() -> Fig:
    """A decode core asks its memory tile for a page."""
    fig = Fig(desc="A decode core sends a request to its memory tile's TileControl, which queues the page on MM2S 5; the page "
              "streams from the memory tile's page store, which holds the main and helper cores' pages of four formats, into "
              "the core's own TileControl, which writes it into the slot and wakes the core. The host writes the store",
              height=290)
    fig.tile(0, 0, 370, 224, "Main core")
    fig.tile(490, 0, 390, 224, "Memory tile")
    ask, send = 64, 160
    fig.card(196, ask - 22, 110, 44, "core", "asleep")
    fig.card(14, 34, 150, 176)
    fig.text(28, 56, "program memory", "t")
    fig.rect(28, 66, 122, 52, "res", 4)
    fig.text(89, 96, "resident", "v", "middle")
    fig.rect(28, 125, 122, 73, "slot", 6)
    fig.rect(31.5, 128.5, 115, 56, "solid code", 3)
    fig.text(89, 164, "Q6_K", "v on-code", "middle")
    fig.port(370, send, "TileControl", "code")
    fig.port(490, send, "MM2S 5", "code")
    fig.port(490, ask, "TileControl", "ctl")
    fig.arrow("ctl", (306, ask), (444, ask))
    fig.label(398, ask - 8, "request")
    fig.arrow("code", (459, send), (420, send))
    fig.arrow("code", (323, send), (152, send))
    fig.arrow("code", (251, send), (251, ask + 24))
    fig.label(259, 122, "wake lock", "start", "tile")
    fig.arrow("ctl", (490, ask + 9), (490, send - 11))
    fig.text(500, 116, "queue", "s")
    fig.card(566, 34, 300, 176)
    fig.text(580, 56, "page store", "t")
    for x, core in ((580, "main"), (752, "helper")):
        fig.text(x + 50, 80, core, "s", "middle")
        for i, name in enumerate(("BFP16", "Q4_K", "Q6_K", "Q6_KH")):
            fig.rect(x, 88 + 30 * i, 100, 24, "solid code" if (core, name) == ("main", "Q6_K") else "buf code", 4)
            if core == "main":
                fig.text(716, 104 + 30 * i, name, "v", "middle")
    fig.arrow("code", (580, send), (523, send))
    fig.card(650, 250, 132, 38, "host")
    fig.arrow("code", (716, 250), (716, 212))
    fig.label(726, 241, "prologue", "start")
    return fig


LOADS = (("Q8_0", 4, True), ("combine", 0, False), ("Q8_0", 3, True), ("Q6_K", 5, True))  # page, tiles, on both cores


def loads() -> Fig:
    """What the two cores of a column hold in their slots over part of a step."""
    fig = Fig(desc="The main and helper cores of a column over part of a decode step: both load the Q8_0 page and run its "
              "tiles; the helper loads the combine page, runs it and loads Q8_0 again, while the main core keeps its page; both "
              "load the Q6_K page for the tiles that follow", height=132)
    x0, tile, h = 90, 52, 34
    lanes = {"main core": 26, "helper core": 86}
    for name, y in lanes.items():
        fig.text(0, y + h / 2 + 4, name, "t")
    x, held = float(x0), ""
    for page, n, both in LOADS:
        width = n * tile if n else 116
        for name, y in lanes.items():
            if name == "main core" and not both:
                fig.rect(x + 8, y, width - 2, h, "idle", 4)
                continue
            if name == "helper core" or held != page:
                fig.rect(x, y, 6, h, "solid code", 2)
            for i in range(n):
                fig.rect(x + 8 + i * tile, y, tile - 2, h, "buf wts", 4)
            if not n:
                fig.rect(x + 8, y, width - 2, h, "buf code", 4)
            if name == "helper core" or held != page:
                fig.text(x, y - 7, [("load ", "s"), (page, "vb")], "s")
        if both:
            held = page
        x += width + 8
    return fig


# ---- keeping the page store


def stale() -> Fig:
    """What makes the page store stale, and the prologue that writes it again."""
    fig = Fig(desc="Dispatches in time over the state of the page store: a prologue writes the store before the first decode "
              "step, after a prefill, after a second without dispatches and after another process ran; between such an event "
              "and the next prologue the store may be gone", height=122)
    x0, h, step = 92, 34, 50
    y, low = 22, 80
    fig.text(0, y + 21, "dispatches", "t")
    fig.text(0, low + 21, "page store", "t")
    events = (("", 0), ("prefill", 104), ("idle, 1 s", 128), ("another process", 112))
    x = float(x0)
    for name, w in events:
        if name:
            fig.rect(x + 1, y, w - 2, h, "free" if name.startswith("idle") else "still", 4)
            fig.text(x + w / 2, y + 21, name, "v", "middle", w=w)
            fig.rect(x + 1, low, w + 6, h, "idle", 4)
            x += w
        fig.rect(x + 1, y, 7, h, "solid code", 2)
        fig.arrow("code", (x + 4.5, y + h), (x + 4.5, low - 2))
        if not name:
            fig.text(x, y - 8, "prologue", "s")
        n = {"": 3, "another process": 1}.get(name, 2)
        for i in range(n):
            fig.buf(x + 10 + i * step, y, step - 2, h, "decode", "data", "v")
        end = x + 8 + n * step
        fig.rect(x + 9 if name else x + 1, low, end - x - (9 if name else 1), h, "buf code", 4)
        x = end
    return fig


# ---- how a page is built


def link() -> Fig:
    """The call graph that separates resident code from pages, and the links it gives."""
    fig = Fig(desc="Left: the core's main loop calls the GEMM, the matrix kernel and the pager directly, so they are resident; it "
              "reaches the attention and the norm only through state words, so each is a page with what it calls. Right: "
              "the build's link has the resident code and the startup code at 16 KB's scale; each page's link has the same "
              "resident code and the page in the place of the startup code", height=276)
    core = paged_core("sd15", 2)
    fig.panel(0, 0, 520, 276)
    fig.rect(12, 12, 212, 252, "respanel", 8)
    fig.text(26, 34, "resident", "h")
    fig.rect(286, 12, 222, 158, "slot", 8)
    fig.text(300, 34, "page: norm", "h")
    fig.rect(286, 184, 222, 80, "slot", 8)
    fig.text(300, 206, "page: attention", "h")
    for name, x, y in (("GEMM", 132, 50), ("main loop", 132, 130), ("pager", 40, 130), ("kernel", 132, 218)):
        fig.card(x, y, 78 if x > 100 else 64, 30, name, tcls="v")
    for name, y in (("GEGLU", 48), ("GELU", 88), ("norm", 128), ("attention", 218)):
        fig.card(364, y, 130, 30, name, kind="code", tcls="v")
    fig.arrow("ctl", (171, 130), (171, 82))
    fig.arrow("ctl", (132, 145), (106, 145))
    fig.arrow("ctl", (132, 65), (26, 65), (26, 233), (130, 233))
    fig.arrow("ctl", (364, 241), (212, 241))
    fig.arrow("ctl dash", (210, 65), (362, 65))
    fig.arrow("ctl dash", (210, 65), (255, 65), (255, 103), (362, 103))
    fig.arrow("ctl dash", (210, 145), (362, 145))
    fig.arrow("ctl dash", (210, 145), (255, 145), (255, 226), (362, 226))

    x0, w, h = 552, WIDTH - 553, 34
    s = w / PM
    start = x0 + core.resident * s
    for y, name, n in ((34, "the build's link", 0), (124, "page: norm", core.pages["ln"]), (214, "page: attention", core.pages["a"])):
        fig.text(x0, y - 9, name, "h")
        fig.rect(x0, y, w, h, "free", 4)
        fig.rect(x0, y, start - x0 - 1, h, "res", 4)
        fig.text((x0 + start) / 2, y + 21, "resident", "v", "middle")
        if n:
            fig.rect(start + 1, y, n * s - 2, h, "buf code", 3)
        else:
            fig.rect(start + 1, y, 10, h, "mem", 3)
            fig.text(start + 18, y + 21, "startup", "v")
    fig.path(f"M{start:g},26V256", "guide")
    fig.text(start, 271, "slot", "s", "middle")
    return fig


FIGURES: tuple[Callable[[], Fig], ...] = (classic, overlay, budget, cores, entries, packets, steps, timeline, memtile, loads,
                                          stale, link)


def main() -> None:
    for draw in FIGURES:
        draw().save(f"paging/{draw.__name__}")


if __name__ == "__main__":
    main()
