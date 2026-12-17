"""The figures of paging.md: docs/images/paging-*.svg and their -dark variants.

    python docs/paging_diagrams.py

One look for every figure, in charts.py's palette and fonts. Hierarchy by role: a panel groups (light grey), a tile
is one step darker (lighter in the dark theme) with a firmer border, both named by an uppercase eyebrow; the memories
and units in a tile are white cards, and a DMA channel or a stream port is a tab on the tile's edge, where its stream
leaves or enters. One color per kind of traffic: activations blue, the B stream
(commands and weights) green, code orange (the configuration, pages), control and locks grey. Fills are these colors
mixed into the surface (opaque: no line shows through), identifiers are monospace, coordinates keep to a 4-pixel grid.
Program-memory sizes are the schedule ledger's (tests/schedule_ledger.jsonl: a paged core's slot and page bytes).
"""

from xml.sax.saxutils import escape

from charts import FONT, IMAGES, THEMES, WIDTH, Theme, text_width

MONO = 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace'
PANEL = {"": "#f6f8fa", "-dark": "#151b23"}
KINDS = {"data": 0, "code": 1, "wts": 2}  # (traffic -> its series color; "ctl": ink2)
PM_BYTES = 16384


def mono_width(s: str, size: float) -> float:
    return len(s) * size * 0.61


def luminance(c: str) -> float:
    """WCAG relative luminance of a #rrggbb color."""
    lin = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in
           (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def mix(a: str, b: str, f: float) -> str:
    """Color a over color b at opacity f, as an opaque color."""
    ca, cb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#" + "".join(f"{round(x * f + y * (1 - f)):02x}" for x, y in zip(ca, cb))


class Fig:
    """A figure's elements, drawn once for both themes (the theme is its stylesheet)."""

    def __init__(self, h: int, title: str, desc: str):
        self.w, self.h, self.title, self.desc = WIDTH, h, title, desc
        self.e: list[str] = []

    def rect(self, x: float, y: float, w: float, h: float, cls: str, rx: float = 6) -> None:
        self.e.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" class="{cls}"/>')

    def text(self, x: float, y: float, s: str, cls: str, anchor: str = "start") -> None:
        a = "" if anchor == "start" else f' text-anchor="{anchor}"'
        self.e.append(f'<text x="{x:g}" y="{y:g}" class="{cls}"{a}>{escape(s)}</text>')

    def path(self, d: str, cls: str) -> None:
        self.e.append(f'<path d="{d}" class="{cls}"/>')

    def panel(self, x: float, y: float, w: float, h: float, name: str = "", note: str = "") -> None:
        """A group (the NPU, DDR, one side of a comparison), named by an eyebrow at its top left."""
        self.rect(x, y, w, h, "panel", 10)
        if name:
            self.eyebrow(x + 14, y + 20, name, note)

    def tile(self, x: float, y: float, w: float, h: float, name: str = "", note: str = "") -> None:
        """A tile of the array, named by an eyebrow at its top left (none: the caller places one)."""
        self.rect(x, y, w, h, "tile", 10)
        if name:
            self.eyebrow(x + 14, y + 20, name, note)

    def eyebrow(self, x: float, y: float, name: str, note: str = "") -> None:
        self.text(x, y, name.upper(), "eb")
        if note:
            self.text(x + text_width(name.upper(), 10, bold=True) * 1.1 + 8, y, note, "en")

    def card(self, x: float, y: float, w: float, h: float, title: str = "", sub: str = "", kind: str = "",
             align: str = "middle", mono: bool = False) -> None:
        """A memory or a unit: white, or tinted by the traffic it holds; a title, a detail under it (monospace: an
        identifier or a size)."""
        self.rect(x, y, w, h, f"card {kind}".strip(), 6)
        tx = x + w / 2 if align == "middle" else x + 12
        if title:
            assert text_width(title, 11.5, True) <= w - 12, f"{title!r} is wider than its card"
            assert (mono_width(sub, 10) if mono else text_width(sub, 10)) <= w - 12, f"{sub!r} is wider than its card"
            self.text(tx, y + h / 2 + (-3 if sub else 4), title, "ti", align)
            if sub:
                self.text(tx, y + h / 2 + 12, sub, "sm" if mono else "sb", align)

    def buf(self, x: float, y: float, w: float, h: float, label: str, kind: str) -> None:
        """A buffer: a tinted block without a border."""
        self.rect(x, y, w, h, f"buf {kind}", 4)
        self.text(x + w / 2, y + h / 2 + 3.5, label, "mo", "middle")

    def port(self, cx: float, cy: float, label: str, kind: str) -> float:
        """A channel's or a port's tab centered at (cx, cy); returns its half width."""
        w = mono_width(label, 9.5) + 14
        self.rect(cx - w / 2, cy - 8, w, 16, f"port {kind}", 4)
        self.text(cx, cy + 3.4, label, "mo", "middle")
        return w / 2

    def arrow(self, kind: str, *pts: tuple[float, float]) -> None:
        """An arrow of kind ``kind`` along ``pts`` (rounded corners), its head at the last point ("ctl dash": dashed)."""
        self.path(route(pts), f"a {kind}")

    def wire(self, kind: str, *pts: tuple[float, float]) -> None:
        self.path(route(pts), f"w {kind}")

    def label(self, x: float, y: float, s: str, anchor: str = "middle", on: str = "") -> None:
        """Text on a line, cut out of it by a halo of what lies behind: the surface, a panel ("p") or a tile ("t")."""
        self.text(x, y, s, f"pl halo{on}", anchor)

    def badge(self, cx: float, cy: float, n: int | str, kind: str = "code") -> None:
        self.e.append(f'<circle cx="{cx:g}" cy="{cy:g}" r="8.5" class="badge {kind}"/>')
        self.text(cx, cy + 3.6, str(n), f"bn {kind}", "middle")

    def steps(self, x: float, y: float, items: list[tuple[str, str, list[str]]], w: float, gap: float = 12) -> float:
        """A numbered list, per item its badge's kind, a bold lead and lines of text; returns where it ends."""
        for i, (kind, lead, lines) in enumerate(items):
            self.badge(x + 9, y, i + 1, kind)
            self.text(x + 26, y + 4, lead, "st")
            for j, s in enumerate(lines):
                assert text_width(s, 10.5) <= w - 26, s
                self.text(x + 26, y + 20 + 15 * j, s, "lb")
            y += 20 + 15 * len(lines) + gap
        return y

    def legend(self, x: float, y: float, kinds: list[tuple[str, str]], step: float = 0) -> None:
        """Arrow kinds and their meanings: in a row from (x, y), or in a column ``step`` apart."""
        for kind, s in kinds:
            self.arrow(kind, (x, y), (x + 24, y))
            self.text(x + 32, y + 3.5, s, "lb")
            if step:
                y += step
            else:
                x += 32 + text_width(s, 10.5) + 20

    def swatches(self, x: float, y: float, items: list[tuple[str, str]], gap: float = 28) -> None:
        """Fill classes and their meanings in a row from (x, y)."""
        for cls, s in items:
            self.rect(x, y - 10, 14, 14, cls, 3)
            self.text(x + 22, y + 1, s, "lb")
            x += 22 + text_width(s, 10.5) + gap

    def svg(self, t: Theme, panel: str) -> str:
        s = t.series
        color = {k: s[i] for k, i in KINDS.items()} | {"ctl": t.ink2}
        css = [
            f"text{{font-family:{FONT}}}",
            f".eb{{font-size:10px;font-weight:700;letter-spacing:.1em;fill:{t.muted}}}",
            f".ti{{font-size:11.5px;font-weight:600;fill:{t.ink}}}",
            f".st{{font-size:11px;font-weight:700;fill:{t.ink}}}",
            f".lb{{font-size:10.5px;fill:{t.ink2}}}",
            f".pl{{font-size:10px;fill:{t.ink2}}}.sb{{font-size:10px;fill:{t.ink2}}}",
            f".en{{font-size:10.5px;fill:{t.muted}}}.c{{font-size:10px;fill:{t.ink}}}",
            ".bn{font-size:10px;font-weight:700}",
            f".mo,.sm,.mm{{font-family:{MONO};font-size:9.5px;fill:{t.ink}}}",
            f".sm{{font-size:10px;fill:{t.ink2}}}.mm{{font-size:10px;fill:{t.muted}}}",
            f".cd{{font-family:{MONO};font-size:10px;fill:{t.ink}}}.cm{{font-family:{MONO};font-size:10px;fill:{t.muted}}}",
            f".halo,.halop,.halot{{paint-order:stroke;stroke:{t.surface};stroke-width:5px;stroke-linejoin:round}}",
            f".halop{{stroke:{panel}}}.halot{{stroke:{mix(t.ink2, panel, .08)}}}",
            f".panel{{fill:{panel};stroke:{t.border}}}",
            f".tile{{fill:{mix(t.ink2, panel, .08)};stroke:{t.axis}}}",
            f".card{{fill:{t.surface};stroke:{t.border}}}",
            ".a,.w{fill:none;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}",
            ".w.ctl,.a.ctl{stroke-width:1.3}.dash{stroke-dasharray:4 3}",
            f".hatch{{fill:url(#hatch);stroke:{t.border}}}",
            f".slot{{fill:{t.surface};stroke:{s[1]};stroke-dasharray:4 3}}",
            f".axis{{fill:none;stroke:{t.axis}}}",
            f".guide{{fill:none;stroke:{t.axis};stroke-dasharray:3 3}}",
            f".resident{{fill:{mix(t.ink2, t.surface, .12)};stroke:{mix(t.ink2, t.surface, .5)}}}",
            f".pbar{{fill:{mix(s[1], t.surface, .55)}}}",
            f".band.data{{fill:{mix(s[0], t.surface, .16)}}}.band.code{{fill:{mix(s[1], t.surface, .2)}}}",
            f".gcore{{fill:{s[0]}}}.gmem{{fill:{mix(s[0], t.surface, .45)}}}.gshim{{fill:{t.surface};stroke:{t.muted}}}",
        ]
        for k, c in color.items():
            css += [f".a.{k},.w.{k}{{stroke:{c}}}", f".a.{k}{{marker-end:url(#h{k})}}",
                    f".card.{k}{{fill:{mix(c, t.surface, .1)};stroke:{mix(c, t.surface, .55)}}}",
                    f".port.{k}{{fill:{mix(c, t.surface, .16)};stroke:{c}}}",
                    f".buf.{k}{{fill:{mix(c, t.surface, .2)}}}",
                    f".solid.{k}{{fill:{c}}}",
                    f".badge.{k}{{fill:{c};stroke:{t.surface};stroke-width:2px}}",
                    f".bn.{k}{{fill:{'#0d1117' if luminance(c) > 0.25 else '#ffffff'}}}"]  # (the better contrast)
        marks = "".join(
            f'<marker id="h{k}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="9" markerHeight="9" '
            f'markerUnits="userSpaceOnUse" orient="auto"><path d="M1,1L9,5L1,9L3.2,5z" fill="{c}"/></marker>'
            for k, c in color.items())
        defs = (f'<defs>{marks}<pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" '
                f'patternTransform="rotate(45)"><rect width="5" height="5" fill="{t.surface}"/>'
                f'<line x1="0" y1="0" x2="0" y2="5" stroke="{t.border}" stroke-width="1.6"/></pattern></defs>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d">\n'
                f'<title id="t">{escape(self.title)}</title>\n<desc id="d">{escape(self.desc)}</desc>\n'
                f'<style>{"".join(css)}</style>\n{defs}\n'
                f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{self.h - 1}" rx="8" fill="{t.surface}" '
                f'stroke="{t.border}"/>\n' + "\n".join(self.e) + "\n</svg>\n")


def route(pts: tuple[tuple[float, float], ...], r: float = 6) -> str:
    """A path through ``pts`` with its corners rounded by up to ``r``."""
    d = f"M{pts[0][0]:g},{pts[0][1]:g}"
    for (x0, y0), (x1, y1), (x2, y2) in zip(pts, pts[1:], pts[2:]):
        a = min(r, (abs(x1 - x0) + abs(y1 - y0)) / 2, (abs(x2 - x1) + abs(y2 - y1)) / 2)
        ux, uy = _unit(x1 - x0, y1 - y0)
        vx, vy = _unit(x2 - x1, y2 - y1)
        d += f"L{x1 - a * ux:g},{y1 - a * uy:g}Q{x1:g},{y1:g} {x1 + a * vx:g},{y1 + a * vy:g}"
    return d + f"L{pts[-1][0]:g},{pts[-1][1]:g}"


def _unit(dx: float, dy: float) -> tuple[float, float]:
    n = (dx * dx + dy * dy) ** 0.5 or 1
    return dx / n, dy / n


# ---------------------------------------------------------------------------------------------------------------------
# 1. a classic design: the code is part of the configuration


def classic() -> Fig:
    f = Fig(660, "A classic mlir-aie design",
            "aiecc compiles a design (C++ kernels and an IRON design) into main.pdi, the configuration of every tile, "
            "and insts.bin, the runtime sequence. The NPU's command processor first writes the configuration into "
            "the tiles: each core's program memory receives its ELF's code, with its data, locks, DMA buffer "
            "descriptors and stream routes. Then each run streams the input from DDR through the shim tile's and the "
            "memory tile's DMA channels into the core's data memory, and the core's output back the same way. "
            "Another operator is another design: a reset and a full configuration between them.")
    # build
    f.panel(24, 24, 232, 256, "Build", "once per design")
    f.card(40, 52, 200, 48, "kernel.cc · design.py", "C++ kernels · IRON design")
    f.card(40, 128, 200, 48, "Peano · aiecc", "compile, place, route, link")
    f.card(40, 204, 96, 48, "main.pdi", "configuration")
    f.card(144, 204, 96, 48, "insts.bin", "runtime sequence")
    f.arrow("ctl", (140, 100), (140, 126))
    f.arrow("ctl", (88, 176), (88, 202))
    f.arrow("ctl", (192, 176), (192, 202))
    f.legend(40, 348, [("code", "code: the configuration"), ("data", "data"), ("ctl", "control")], step=22)

    # the NPU: a column of tiles, the command processor
    f.panel(272, 24, 584, 468, "NPU", "one column of 8, one core of 4")
    tx, tw, xl, xr = 472, 360, 528, 776  # the column's tiles; its input and output lanes
    yc, ym, ys = 52, 252, 400  # the tiles' tops
    f.tile(tx, yc, tw, 160, "Core tile", "(c, 2)")
    f.card(tx + 16, yc + 32, 168, 48, "program memory", "16 KB · the ELF's code", "code")
    f.card(tx + 220, yc + 32, 124, 48, "core", "VLIW, vector unit")
    f.arrow("ctl", (tx + 184, yc + 56), (tx + 218, yc + 56))
    f.label(tx + 201, yc + 50, "fetch", on="t")
    f.card(tx + 16, yc + 96, 328, 40)
    f.text(tx + 180, yc + 120, "data memory · 64 KB", "sb", "middle")
    f.buf(xl - 32, yc + 104, 64, 24, "in ×2", "data")
    f.buf(xr - 32, yc + 104, 64, 24, "out ×2", "data")
    f.arrow("ctl", (tx + 264, yc + 96), (tx + 264, yc + 82))
    f.arrow("ctl", (tx + 292, yc + 82), (tx + 292, yc + 94))
    f.tile(tx, ym, tw, 108)
    f.eyebrow(600, ym + 20, "Memory tile", "(c, 1)")
    f.card(tx + 16, ym + 34, 328, 40)
    f.text(tx + 180, ym + 58, "ObjectFifo buffers · 512 KB", "sb", "middle")
    f.buf(xl - 32, ym + 42, 64, 24, "in ×2", "data")
    f.buf(xr - 32, ym + 42, 64, 24, "out ×2", "data")
    f.tile(tx, ys, tw, 64)
    f.eyebrow(600, ys + 20, "Shim tile", "(c, 0)")
    f.card(600, ys + 28, 148, 24)
    f.text(674, ys + 44, "BDs · task queues", "sb", "middle")
    # the data path: up the input lane, down the output lane, through the tiles' DMA channels
    for pts in (((xl, 520), (xl, ys + 10)), ((xl, ys - 8), (xl, ym + 118)), ((xl, ym + 100), (xl, ym + 68)),
                ((xl, ym + 42), (xl, ym + 10)), ((xl, ym - 8), (xl, yc + 170)), ((xl, yc + 152), (xl, yc + 130)),
                ((xr, yc + 128), (xr, yc + 150)), ((xr, yc + 168), (xr, ym - 10)), ((xr, ym + 8), (xr, ym + 40)),
                ((xr, ym + 66), (xr, ym + 98)), ((xr, ym + 116), (xr, ys - 10)), ((xr, ys + 8), (xr, 518))):
        f.arrow("data", *pts)
    for x, y, s in ((xl, yc + 160, "S2MM 0"), (xr, yc + 160, "MM2S 0"), (xl, ym, "MM2S 0"), (xr, ym, "S2MM 1"),
                    (xl, ym + 108, "S2MM 0"), (xr, ym + 108, "MM2S 1"), (xl, ys, "MM2S 0"), (xr, ys, "S2MM 0")):
        f.port(x, y, s, "data")
    # the command processor: 1 the configuration into every tile, 2 each run's shim tasks
    f.card(288, 270, 132, 52, "command processor", "the NPU's firmware")
    f.arrow("ctl", (192, 252), (192, 284), (286, 284))
    f.arrow("ctl", (88, 252), (88, 308), (286, 308))
    f.label(244, 288, "runs")
    f.label(244, 312, "loads")
    trunk = 444
    f.wire("code", (420, 296), (trunk, 296))
    f.wire("code", (trunk, yc + 56), (trunk, ys + 20))
    for y in (yc + 56, ym + 54, ys + 20):
        f.arrow("code", (trunk, y), (tx - 3, y))
    f.badge(trunk, 196, 1)
    f.arrow("ctl", (300, 322), (300, ys + 46), (tx - 3, ys + 46))
    f.badge(300, 412, 2, "ctl")
    f.badge(322, 356, 1)
    f.text(338, 360, "configure, once", "lb")
    f.badge(322, 382, 2, "ctl")
    f.text(338, 386, "run, every call", "lb")
    # DDR
    f.panel(272, 504, 584, 60, "DDR")
    f.card(xl - 44, 520, 88, 32, "input")
    f.card(xr - 44, 520, 88, 32, "output")
    # time
    f.panel(24, 580, 832, 64, "Time")
    f.text(38, 618, "a design", "lb")
    f.text(38, 632, "per operator", "lb")
    x = 160
    for name, w, kind in (("configure A", 92, "code"), ("run A", 150, "data"), ("configure B", 92, "code"),
                          ("run B", 116, "data"), ("configure A", 92, "code"), ("run A", 150, "data")):
        f.rect(x, 594, w - 4, 26, f"card {kind}", 5)
        f.text(x + (w - 4) / 2, 611, name, "c", "middle")
        x += w
    f.text(160 + 242 + 44, 636, "a reset and a full configuration: ~80-90 µs", "lb", "middle")
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 2. the vision overlay: one design, the operations' commands and weights in the rows' B streams

RY = {5: 108, 4: 168, 3: 228, 2: 288}  # core rows' centers (the array and the column)
MEM_Y, SHIM_Y = 356, 460  # the column's memory and shim tiles' tops


def gx(c: int) -> float:
    return 84 + 34 * c


def overlay() -> Fig:
    f = Fig(600, "The vision overlay's design",
            "One configuration runs every operation of Stable Diffusion's UNet. Each row of 8 cores receives one "
            "broadcast B stream, commands and the weights of its channel slice, from the shim tile of column 0, 2, 4 "
            "or 6. In each column the memory tile holds the activations of that column's tokens: it sends the A "
            "stream to each of its 4 cores and receives each core's outputs, the O stream; the shim tile fills the "
            "memory tile from DDR and drains it to DDR. The cores run a main loop that executes the commands; the "
            "host builds every dispatch's transaction.")
    f.panel(24, 24, 344, 552, "Array", "8 columns × 4 cores")
    f.legend(40, 60, [("wts", "B: commands, weights"), ("data", "activations")])
    mem_cy, shim_cy = MEM_Y + 32, SHIM_Y + 24
    for r, y in RY.items():  # (row r's B stream: up from its shim, along the row; on into the column, right)
        f.wire("wts", (gx(2 * (r - 2)) + 11, shim_cy), (gx(2 * (r - 2)) + 11, y))
        f.wire("wts", (gx(0) + 11, y), (gx(7) + 11, y))
    for c in range(8):
        for y in RY.values():
            f.rect(gx(c), y - 11, 22, 22, "gcore", 4)
        f.rect(gx(c), mem_cy - 11, 22, 22, "gmem", 4)
        f.rect(gx(c), shim_cy - 11, 22, 22, "gshim", 4)
        f.text(gx(c) + 11, shim_cy + 30, str(c), "mm", "middle")
    for r, y in RY.items():
        f.text(40, y + 4, f"row {r}", "en")
    f.text(40, mem_cy + 4, "memory", "en")
    f.text(40, shim_cy + 4, "shim", "en")
    f.text(40, 548, "Row r's B stream: one shim's MM2S 1,", "lb")
    f.text(40, 563, "broadcast to the row's 8 cores.", "lb")

    f.panel(384, 24, 472, 552, "One column", "enlarged")
    x0, w = 408, 232
    for r, y in RY.items():
        f.tile(x0, y - 24, w, 48)
        f.text(x0 + w / 2 + 2, y - 1, f"core (c, {r})", "ti", "middle")
        f.text(x0 + w / 2 + 2, y + 13, "main loop", "sb", "middle")
        xa = 692 + 28 * (r - 2)  # (row r's A and O lanes: nested, so that no two cross)
        f.arrow("wts", (gx(7) + 22, y), (x0 - 26, y))
        f.arrow("data", (xa, MEM_Y), (xa, y + 10), (x0 + w + 26, y + 10))
        f.arrow("data", (x0 + w + 26, y - 10), (xa + 12, y - 10), (xa + 12, MEM_Y - 2))
        f.port(x0, y, "S2MM 1", "wts")
        f.port(x0 + w, y - 10, "MM2S 0", "data")
        f.port(x0 + w, y + 10, "S2MM 0", "data")
    xf, xd, xb = 548, 628, 760  # the fill, drain and B lanes
    f.tile(x0, MEM_Y, 432, 64)
    f.eyebrow(x0 + 14, MEM_Y + 20, "Memory tile", "(c, 1)")
    f.text(x0 + 14, MEM_Y + 42, "the activations of column c's tokens", "sb")
    f.text(826, MEM_Y + 42, "A: MM2S 0-3 · O: S2MM 0-3", "sm", "end")
    f.tile(x0, SHIM_Y, 432, 48)
    f.eyebrow(x0 + 14, SHIM_Y + 28, "Shim tile", "(c, 0)")
    f.text(xb - 12, SHIM_Y + 32, "columns 0, 2, 4, 6", "sb", "end")
    f.tile(x0, 520, 432, 48)
    f.eyebrow(x0 + 14, 548, "DDR")
    f.card(xf - 66, 530, 160, 28, "activations")
    f.card(xb - 72, 530, 144, 28, "weights · commands")
    f.arrow("data", (xf, 530), (xf, SHIM_Y + 10))
    f.arrow("data", (xf, SHIM_Y - 8), (xf, MEM_Y + 74))
    f.arrow("data", (xd, MEM_Y + 72), (xd, SHIM_Y - 10))
    f.arrow("data", (xd, SHIM_Y + 8), (xd, 528))
    f.arrow("wts", (xb, 530), (xb, SHIM_Y + 10))
    f.text(xf - 12, MEM_Y + 92, "fill", "pl", "end")
    f.text(xd + 12, MEM_Y + 92, "drain", "pl")
    for x, y, s, k in ((xf, MEM_Y + 64, "S2MM 4", "data"), (xd, MEM_Y + 64, "MM2S 4", "data"),
                       (xf, SHIM_Y, "MM2S 0", "data"), (xd, SHIM_Y, "S2MM 0", "data"), (xb, SHIM_Y, "MM2S 1", "wts")):
        f.port(x, y, s, k)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 3. a vision overlay core's program memory: the resident code and the slot its roles' pages share

RESIDENT = 9088
ROLES = [  # (name, what, bytes): the vision overlay's roles, grouped by kind
    ("a", "attention, heads of 80", 6112), ("s", "attention, heads of 160", 7056),
    ("c", "attention, heads of 40", 5520), ("v", "VAE attention, a head of 512", 3184),
    ("w", "window attention", 3776), ("g", "masked, gated attention", 6928),
    ("gn", "GroupNorm", 4640), ("ln", "LayerNorm, GEGLU, GELU", 7088),
    ("r", "RoPE and SiLU epilogues", 5232), ("d", "depthwise conv, SwiGLU", 5744),
    ("e", "speech-generator epilogues", 2224),
]
PM_X, PM_W = 232, 512  # 16 KB


def bx(nbytes: float) -> float:
    return PM_X + nbytes * PM_W / PM_BYTES


def budget() -> Fig:
    total = RESIDENT + sum(n for *_, n in ROLES)
    pitch, y_pages = 26, 204
    f = Fig(y_pages + pitch * len(ROLES) + 16, "Program memory of a vision overlay core",
            f"A core has 16 KB of program memory. The vision overlay's cores have {total} bytes of code in all, 4.1 "
            f"times that: {RESIDENT} bytes of resident code (the startup, the main loop, GEMMs and convolutions, the "
            "pager) and eleven roles' code, which together do not fit. As pages, each role is linked at the slot, the "
            f"{PM_BYTES - RESIDENT} bytes after the resident code, and one is loaded at a time. The roles: "
            + ", ".join(f"{n} ({what}, {b} bytes)" for n, what, b in ROLES) + ".")
    f.eyebrow(24, 36, "Program memory of one core", "16 KB: all the code the core can run")
    for kb in range(0, 17, 4):
        x = bx(kb * 1024)
        f.path(f"M{x:g},62V68", "axis")
        f.text(x, 56, f"{kb} KB", "mm", "middle")
    f.path(f"M{bx(0):g},68H{bx(PM_BYTES):g}", "axis")
    # all of it resident
    y = 84
    f.text(PM_X - 14, y + 17, "every role resident", "lb", "end")
    f.rect(bx(0), y, bx(RESIDENT) - bx(0), 26, "resident", 4)
    f.text((bx(0) + bx(RESIDENT)) / 2, y + 17, "resident", "c", "middle")
    cut, acc = bx(PM_BYTES), RESIDENT
    for name, _, n in ROLES:
        a, b = bx(acc), min(bx(acc + n), cut)
        if a < cut:
            f.rect(a + 2, y, b - a - 2, 26, "card code", 4)
            if b - a > 24:
                f.text((a + b) / 2 + 1, y + 17, name, "mo", "middle")
        acc += n
    f.path(f"M{cut:g},{y - 6}l5,9.5l-10,9.5l10,9.5l-5,9.5", "w ctl")
    f.text(cut + 16, y + 11, f"{total} B in all:", "lb")
    f.text(cut + 16, y + 26, f"{total / PM_BYTES:.1f} × the memory", "lb")
    # resident + the slot
    y = 132
    f.text(PM_X - 14, y + 17, "with pages", "lb", "end")
    f.rect(bx(0), y, bx(RESIDENT) - bx(0), 26, "resident", 4)
    f.text((bx(0) + bx(RESIDENT)) / 2, y + 17, f"resident code · {RESIDENT} B", "c", "middle")
    f.rect(bx(RESIDENT) + 2, y, bx(PM_BYTES) - bx(RESIDENT) - 2, 26, "slot", 4)
    f.text((bx(RESIDENT) + bx(PM_BYTES)) / 2, y + 17, f"the slot · {PM_BYTES - RESIDENT} B", "c", "middle")
    f.text(bx(0), y + 44, "startup, main loop, GEMMs, convolutions, the pager", "sb")
    # the pages, each linked at the slot
    y = y_pages
    f.text(bx(RESIDENT) + 4, y - 10, "the pages, each linked at the slot, one loaded at a time", "sb")
    for i, (name, what, n) in enumerate(ROLES):
        yy = y + i * pitch
        f.text(bx(RESIDENT) - 14, yy + 13, what, "lb", "end")
        f.text(bx(RESIDENT) - 14 - max(text_width(w, 10.5) for _, w, _ in ROLES) - 28, yy + 13, name, "mo")
        f.rect(bx(RESIDENT) + 2, yy, bx(RESIDENT + n) - bx(RESIDENT) - 2, 18, "card code", 4)
        f.text(bx(RESIDENT + n) + 8, yy + 13, f"{n} B", "sm")
    for x in (bx(RESIDENT), bx(PM_BYTES)):
        f.path(f"M{x:g},126V{y + len(ROLES) * pitch - 4}", "guide")
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 4. every kind of paged core: its resident code and its pages, against 16 KB

CORES = [  # (transport, core, model, what its pages are, resident bytes, page bytes)
    ("in", "Vision overlay core", "SD 1.5, the encoders", "11 roles", RESIDENT, [n for *_, n in ROLES]),
    ("in", "DiT overlay core", "MOSS-Image", "a page per command kind", 1120,
     [5264, 9040, 8336, 6160, 8176, 6624, 5744, 10688]),
    ("mt", "Decode helper core", "Qwen4 35B-A3B, 8 slots", "7 formats, 11 phases", 9728,
     [672, 2304, 2976, 2912, 3632, 2896, 2160, 5200, 5712, 3904, 1792, 2704, 2656, 2688, 1472, 2576, 2336, 2640]),
    ("mt", "Decode main core", "the same design", "7 formats", 12576, [1264, 3408, 3632, 2896, 2944, 2864, 1504]),
    ("mt", "Decode main core", "Swift 1.5 (Qwen3.8 27B)", "10 formats", 10960,
     [320, 3504, 3184, 2272, 2032, 2528, 1936, 3008, 3024, 1040]),
    ("mt", "Attention core", "LFM3", "prep, main, conv", 4752, [4544, 10720, 1696]),
]
CX, CW = 272, 448  # the cores' 16 KB


def cx(nbytes: float) -> float:
    return CX + nbytes * CW / PM_BYTES


def cores() -> Fig:
    bar, gap, row_gap = 4, 2, 22

    def block(n: int) -> float:
        return max(44, n * (bar + gap) - gap)

    groups = {"in": "The page in the core's input stream", "mt": "The core asks its memory tile"}
    h = 76 + sum(block(len(p)) + row_gap for *_, p in CORES) + 2 * 30 + 36
    f = Fig(round(h / 4) * 4, "Paged cores in Artlite",
            "Each kind of paged core against its 16 KB of program memory: its resident code as a grey block, then "
            "each of its pages as a bar starting at the slot (one is loaded at a time), and the code of all of them "
            "together on the right. " + " ".join(
                f"{c} ({m}, {what}): {res} bytes resident, {len(p)} pages of {min(p)} to {max(p)} bytes, "
                f"{res + sum(p)} bytes in all." for _, c, m, what, res, p in CORES))
    f.eyebrow(24, 36, "Program memory of each kind of paged core", "a bar per page: one is in the slot at a time")
    for kb in range(0, 17, 4):
        x = cx(kb * 1024)
        f.path(f"M{x:g},58V64", "axis")
        f.text(x, 52, f"{kb} KB", "mm", "middle")
    f.path(f"M{cx(0):g},64H{cx(PM_BYTES):g}", "axis")
    f.text(856, 52, "code in all", "en", "end")
    y, group, top = 76, None, 64
    for tr, core, model, what, res, pages in CORES:
        if tr != group:
            group = tr
            y += 10
            f.eyebrow(24, y + 4, groups[tr])
            y += 20
        bh = block(len(pages))
        cy = y + bh / 2
        f.text(24, cy - 10, core, "ti")
        f.text(24, cy + 5, model, "sb")
        f.text(24, cy + 19, what, "sb")
        rh = min(bh, 30)
        f.rect(cx(0), cy - rh / 2, cx(res) - cx(0), rh, "resident", 4)
        if cx(res) - cx(0) > 64:
            f.text((cx(0) + cx(res)) / 2, cy + 3.5, f"{res} B", "c", "middle")
        else:
            f.text(cx(0), cy + bh / 2 + 13, f"resident {res} B", "sb")
        p = sorted(pages, reverse=True)
        y0 = cy - (len(p) * (bar + gap) - gap) / 2
        for i, n in enumerate(p):
            f.rect(cx(res) + 2, y0 + i * (bar + gap), cx(res + n) - cx(res) - 2, bar, "pbar", 1.5)
        f.text(cx(res + p[0]) + 6, y0 + 4.5, f"{p[0]} B", "sm")
        tot = res + sum(pages)
        f.text(856, cy - 1, f"{tot / 1024:.1f} KB", "ti", "end")
        f.text(856, cy + 13, f"{tot / PM_BYTES:.1f} × 16 KB", "sb", "end")
        y += bh + row_gap
    f.path(f"M{cx(PM_BYTES):g},{top}V{y - row_gap + 4}", "guide")
    y += 10
    f.swatches(cx(0), y, [("resident", "resident code"), ("pbar", "a page (sorted by size)")])
    f.text(856, y + 1, "16 KB = 16384 B", "en", "end")
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 5. one page load (self-DMA), step by step inside a core tile

STEPS = [
    ("wts", "Arrive", ["The row's B stream brings the page:", "S2MM 1 writes two B slots, b0 and b1."]),
    ("ctl", "Recognize", ["b0's first word is a page header, not", "a command. The core waits for b1."]),
    ("ctl", "Sleep", ["The pager releases lock 7 by 2 and", "sleeps on lock 9: no fetches now."]),
    ("code", "Stream", ["MM2S 1 sends b0, then b1. The switch", "routes them into the tile's TileControl."]),
    ("code", "Write", ["TileControl writes the code into the slot,", "the state words, and last, lock 9."]),
    ("ctl", "Wake", ["The core waits for lock 8 (both slots", "sent) and frees b0, b1 for commands."]),
    ("ctl", "Call", ["The role's commands call the page", "through its entry in the state words."]),
]


def steps() -> Fig:
    f = Fig(508, "A page load inside a core tile",
            "The page arrives in the row's B stream as two B slots that the core's S2MM 1 channel writes into its data "
            "memory. The core recognizes the page's header in the first slot, releases its MM2S 1 channel and sleeps "
            "on its wake lock. MM2S 1 streams both slots into the stream switch, which routes them, as packets of "
            "stream id 7, back into the tile's own TileControl port. TileControl writes the code into the slot of "
            "program memory, the pager's state words into data memory, and finally the wake lock. The core wakes, "
            "frees the slots, and later calls the page's code through the entry in the state words.")
    f.tile(24, 24, 576, 432, "Core tile", "(c, r)")
    # the stream switch, the tile's DMA channels and TileControl
    f.rect(40, 52, 56, 388, "card", 6)
    f.text(68, 70, "stream", "sb", "middle")
    f.text(68, 83, "switch", "sb", "middle")
    f.card(120, 186, 96, 32, "TileControl", kind="code")
    f.card(120, 286, 96, 32, "MM2S 1", kind="code")
    f.card(120, 382, 96, 32, "S2MM 1", kind="wts")
    # program memory
    f.rect(248, 52, 200, 128, "card", 6)
    f.text(262, 72, "program memory · 16 KB", "ti")
    f.rect(260, 82, 176, 36, "resident", 4)
    f.text(270, 97, f"resident · {RESIDENT} B", "c")
    f.text(270, 111, "main loop, GEMM, conv, pager", "sb")
    f.rect(260, 126, 176, 42, "card code", 4)
    f.text(270, 143, f"the slot · {PM_BYTES - RESIDENT} B", "c")
    f.text(270, 158, "a role's page: a, gn, ln, …", "sb")
    # data memory
    f.rect(248, 228, 200, 212, "card", 6)
    f.text(262, 248, "data memory · 64 KB", "ti")
    f.buf(260, 260, 176, 26, "state words: page id, entries", "code")
    for x, s in ((260, "b0"), (352, "b1")):
        f.rect(x, 316, 84, 36, "buf wts", 4)
        f.text(x + 42, 331, f"B slot {s}", "mo", "middle")
        f.text(x + 42, 345, "5760 B", "sm", "middle")
    # the core and its locks
    f.rect(480, 52, 104, 128, "card", 6)
    f.text(532, 84, "core", "ti", "middle")
    f.text(532, 100, "main loop", "sb", "middle")
    f.text(532, 136, "asleep in", "sb", "middle")
    f.text(532, 149, "the pager", "sb", "middle")
    f.text(532, 162, "(steps 3-5)", "sb", "middle")
    f.rect(480, 228, 104, 212, "card", 6)
    f.text(494, 248, "locks", "ti")
    for y, s in ((260, "9 · wake"), (292, "7 · send"), (324, "8 · done"), (356, "2, 3 · B")):
        f.buf(492, y, 80, 24, s, "ctl")
    # 1: the B stream into the slots
    f.arrow("wts", (68, 492), (68, 398), (118, 398))
    f.text(80, 484, "the row's B stream", "pl")
    f.arrow("wts", (216, 398), (302, 398), (302, 354))
    f.arrow("wts", (302, 398), (394, 398), (394, 354))
    f.badge(240, 398, 1, "wts")
    # 2: the core reads b0's first word; 3, 6: its locks
    f.badge(262, 318, 2, "ctl")
    f.arrow("ctl", (532, 180), (532, 226))
    f.badge(552, 200, 3, "ctl")
    f.badge(572, 200, 6, "ctl")
    # 4: the slots out of MM2S 1, through the switch, into TileControl
    f.wire("code", (302, 316), (302, 302))
    f.arrow("code", (394, 316), (394, 302), (218, 302))
    f.arrow("code", (120, 302), (80, 302), (80, 202), (118, 202))
    f.badge(80, 266, 4)
    f.label(80, 236, "id 7")
    # 5: TileControl's writes
    f.arrow("code", (216, 202), (232, 202), (232, 147), (258, 147))
    f.arrow("code", (216, 202), (232, 202), (232, 273), (258, 273))
    f.arrow("code", (216, 202), (464, 202), (464, 272), (490, 272))
    f.badge(348, 202, 5)
    # 7: the core runs the page
    f.arrow("ctl", (448, 116), (478, 116))
    f.badge(463, 98, 7, "ctl")
    f.steps(624, 44, STEPS, 232, gap=11)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 6. who writes the code: the host (a role switch) or the core itself (a page in its input stream)


def paths() -> Fig:
    f = Fig(456, "Two ways to change a row's code at run time",
            "Left: the host writes the code. It waits until the row's operations are complete, sends the code as "
            "control packets from shim tile 1 to the TileControl port of each of the row's 8 cores, and polls every "
            "core until the code is written; the row is idle meanwhile. Right: the core loads its page. The host puts "
            "the page into the row's B stream ahead of the operation that needs it; each core receives it in its B "
            "slots and streams it into its own TileControl. Nothing waits but the page's own transfer.")
    for k, ox in enumerate((24, 448)):
        own = k == 1
        kind = "wts" if own else "code"
        if own:
            f.panel(ox, 24, 408, 408, "The core loads its page", "nothing waits")
        else:
            f.panel(ox, 24, 408, 408, "The host writes the code", "the row idles from 1 to 3")
        src = 0 if own else 1  # (the sending shim's column: row 2's B stream, or the control packets)
        xs = (ox + 16, ox + 136, ox + 280)
        lane = 36 if own else 56
        f.text(ox + 264, 134, "…", "ti", "middle")
        for c, x in zip((0, 1, 7), xs):
            f.tile(x, 56, 112, 140)
            f.text(x + 12, 74, f"core ({c}, 2)", "mm")
            f.rect(x + 10, 84, 92, 26, "card code", 5)
            f.text(x + 56, 101, "program memory", "c", "middle")
            if own:
                f.rect(x + 10, 124, 92, 24, "card code", 5)
                f.text(x + 56, 140, "TileControl", "mo", "middle")
                f.buf(x + 10, 160, 52, 20, "slots", "wts")
                f.arrow("code", (x + 56, 124), (x + 56, 112))
                f.arrow("code", (x + 36, 160), (x + 36, 150))
                f.wire("wts", (x + lane, 188), (x + lane, 182))
            else:
                f.arrow("code", (x + lane, 188), (x + lane, 112))
            f.arrow(kind, (x + lane, 220), (x + lane, 206))
            f.port(x + lane, 196, "S2MM 1" if own else "TileControl", kind)
            f.tile(x, 244, 112, 40)
            f.text(x + 56, 272, f"shim ({c}, 0)", "mm", "middle")
        f.wire(kind, (xs[0] + lane, 220), (xs[2] + lane, 220))
        sx = xs[src] + 56
        f.wire(kind, (sx, 236), (sx, 220))
        f.label(ox + 264, 223, "B stream" if own else "control packets", on="p")
        f.port(sx, 244, "MM2S 1", kind)
        f.card(xs[src], 308, 112, 40, "DDR", "B run: page first" if own else "the role's code")
        f.arrow(kind, (sx, 308), (sx, 254))
        items = ([("Push", "the B run: the page, then the op's commands")] if own else
                 [("Wait", "until the row's ops are complete"), ("Push", "shim 1 sends the packets"),
                  ("Poll", "every core's marker word")])
        for i, (lead, s) in enumerate(items):
            y = 372 + 20 * i
            f.badge(ox + 25, y, i + 1, "ctl")
            f.text(ox + 42, y + 4, lead, "st")
            f.text(ox + 42 + text_width(lead, 11, True) + 6, y + 4, s, "lb")
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 7. a page as the B stream carries it: whole control packets in two slots, the wake lock last

LN = 7088  # (the largest role's code: 443 packets of 16 B)


def packets() -> Fig:
    n = LN // 16
    f = Fig(312, "A page in two B slots",
            "A page is a stream of control packets: each has a stream header (packet id 7), a control header (write, "
            f"1 to 4 words, the tile address) and up to 4 words. The ln role's {LN} bytes of code are {n} packets. "
            f"Slot b0 holds the first 240; slot b1 the other {n - 240}, the state words, filler packets that rewrite "
            "the state words with the same values, and last the packet that sets the wake lock. A slot's buffer "
            "descriptor ends the stream's packet there, so no packet crosses the slots' boundary.")
    f.eyebrow(24, 36, "One packet", "6 words, 24 B: one write, applied by TileControl")
    cells = [("stream header", "id 7 · parity", 148, "card"), ("control header", "write · 4 words · address", 188, "card")]
    cells += [(f"word {i}", "code", 120, "card code") for i in range(4)]
    x = 24
    for title, sub, w, cls in cells:
        f.rect(x, 52, w - 4, 44, cls, 6)
        f.text(x + (w - 4) / 2, 70, title, "ti", "middle")
        f.text(x + (w - 4) / 2, 86, sub, "sm", "middle")
        x += w
    f.eyebrow(24, 136, "The page", f"ln: {LN} B of code in {n} packets")
    y, x0, w = 152, 24, 408
    code1 = (n - 240) * 24 / 5760  # (the code's share of b1)
    parts = [  # (slot, start and end as fractions of the slot, class, label)
        (0, 0, 1, "card code", "code: packets 1-240"),
        (1, 0, code1, "card code", f"code: packets 241-{n}"),
        (1, code1, code1 + 0.03, "buf ctl", ""),
        (1, code1 + 0.03, 0.975, "hatch", ""),
        (1, 0.975, 1, "solid code", ""),
    ]
    for k, a, b, cls, label in parts:
        sx = x0 + k * (w + 16)
        f.rect(sx + a * w + (2 if a else 0), y, (b - a) * w - (2 if a else 0), 44, cls, 4)
        if label:
            f.text(sx + (a + b) / 2 * w + 1, y + 26, label, "c", "middle")
    for k in range(2):
        sx = x0 + k * (w + 16)
        f.text(sx + w / 2, y + 64, f"B slot b{k} · 5760 B", "sm", "middle")
        f.path(f"M{sx + w:g},{y - 6}V{y + 50}", "w ctl")
    b1 = x0 + w + 16
    f.text(b1 + (code1 + 0.015) * w, y - 10, "state", "sb", "end")
    f.text(b1 + w, y - 10, "wake lock", "sb", "end")
    f.text(b1 + (code1 + 0.03 + 0.975) / 2 * w, y + 60, "fillers", "sb", "middle")
    f.text(x0 + w + 8, y + 90, "a slot's BD ends with TLAST, so the packets are whole in each slot", "sb", "middle")
    f.swatches(24, 284, [("card code", "code → program memory, at the slot"),
                         ("buf ctl", "state words → data memory: page id, entries"),
                         ("solid code", "wake lock := 1, last: the core wakes")], gap=32)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 8. calling page code: the resident caller, the state words the page wrote, the entries in the slot

CALL = [  # (code, comment, whether it reads the state word of its row; the state word: index, name, value)
    ("if (state[0] != page)", "// the page in?", True, (0, "page id", "3")),
    ("    pg_request(page);", "// asleep", False, None),
    ("state[1](tile, x, y);", "// entry 0", True, (1, "entry 0", "&pgf0_q6_k")),
    ("if (state[2])", "// entry 1?", True, (2, "entry 1", "&pgx_q6_k")),
    ("    state[2](tile);", "", False, None),
    ("else collect(tile);", "// resident", False, (3, "entry 2", "0")),
]


def entries() -> Fig:
    f = Fig(384, "Calling page code through the state words",
            "Resident code never calls page code by name. Before a tile of a paged format, the GEMV dispatcher compares "
            "the first state word, the loaded page's id, with the page it needs and requests the page if another one is "
            "in. It then calls entry 0 through the second state word, the address of the page's GEMV function, and "
            "an optional entry through the third if that word is not 0, else it runs its own resident code. The page's "
            "last packets write these words, so the resident code needs no page's addresses when it is linked.")
    y0, pitch = 76, 32
    # resident code
    f.panel(24, 24, 300, 252, "Resident code", "the GEMV dispatcher")
    f.rect(40, y0 - 22, 268, pitch * len(CALL) + 12, "card", 6)
    for i, (code, comment, _, _) in enumerate(CALL):
        y = y0 + i * pitch
        lead = len(code) - len(code.lstrip())
        f.text(52 + mono_width(" ", 10) * lead, y + 4, code.lstrip(), "cd")
        if comment:
            f.text(296, y + 4, comment, "cm", "end")
    # the state words
    f.panel(344, 24, 220, 252, "State words", "data memory")
    for i, (_, _, reads, w) in enumerate(CALL):
        if w is None:
            continue
        k, name, value = w
        y = y0 + i * pitch
        f.rect(360, y - 11, 188, 22, "buf code" if value != "0" else "buf ctl", 4)
        f.text(368, y + 3.5, f"[{k}]", "mo")
        f.text(392, y + 3.5, name, "sb")
        f.text(540, y + 3.5, value, "mo", "end")
        if reads:
            f.arrow("ctl dash", (310, y), (358, y))
    # program memory
    f.panel(584, 24, 272, 252, "Program memory")
    f.rect(600, 52, 240, 28, "resident", 4)
    f.text(612, 70, "resident: control code, dispatcher, pager", "c")
    f.rect(600, 88, 240, 172, "slot", 6)
    f.text(612, 106, "the slot: page 3, Q6_K", "c")
    for i, (name, sub) in ((2, ("pgf0_q6_k", "entry 0: the GEMV")), (3, ("pgx_q6_k", "entry 1: optional"))):
        y = y0 + i * pitch
        f.rect(640, y - 13, 188, 26, "card code", 5)
        f.text(650, y + 3.5, name, "mo")
        f.text(820, y + 3.5, sub, "sb", "end")
        f.arrow("code", (548, y), (638, y))
        f.label(594, y - 6, "calls")
    f.rect(640, y0 + 4 * pitch - 13, 188, 26, "card code", 5)
    f.text(650, y0 + 4 * pitch + 3.5, "the functions they call", "sb")
    f.text(612, y0 + 5 * pitch + 3.5, "the rest of the slot: free", "sb")
    # notes
    y = 304
    notes = (("buf code", "Written by the page:",
              ("its last packets set its id and its entries' addresses, so no resident code knows where a page's "
               "functions lie.")),
             ("buf ctl", "0, no such entry:",
              "an optional entry that did not fit beside the page is left out, and the caller runs its own code."),
             ("card", "ARTLITE_PAGE_CHECK=1:",
              "entries the page lacks point to pg_none, which records the call in a trap word: no jump to address 0."))
    for cls, lead, s in notes:
        f.rect(40, y - 10, 12, 12, cls, 3)
        f.text(62, y, lead, "st")
        f.text(200, y, s, "lb")
        y += 24
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 9. the memtile transport (decode): the core asks its memory tile for a page


MT_STEPS = [
    ("code", "Load the store", ["when stale (a new context, a prefill,", "an idle NPU): the stores and their BDs"]),
    ("ctl", "Request", ["a tile of a paged format whose page is", "not in: 3 words out, then sleep"]),
    ("ctl", "Queue", ["TileControl writes the page's BD id", "into MM2S 5's start queue"]),
    ("code", "Stream", ["MM2S 5 streams the page from the", "store into the core's TileControl"]),
    ("code", "Write, wake", ["the slot, the state words, the wake", "lock: the core runs the page"]),
]
MT_PAGES = ("BFP16", "Q4_K", "Q6_K", "Q6_KH")  # (Qwen3.6 35B-A3B Q4_K_M: every format a page, on both cores)


def memtile() -> Fig:
    f = Fig(412, "A page from the memory tile",
            "In a decode overlay the main core of a column requests a page itself: it sends three words through its "
            "stream port, a control packet to its memory tile's TileControl that writes the page's buffer descriptor "
            "into the start queue of MM2S channel 5, and sleeps on its wake lock. MM2S 5 streams the page from the "
            "memory tile's page store into the core's TileControl, which writes the code into the slot, the state "
            "words and the wake lock. The host writes the store and its buffer descriptors before a dispatch when "
            "they are stale. The helper core requests its own pages the same way. The example is Qwen3.6 35B-A3B "
            "Q4_K_M, whose four tile formats are pages on both cores.")
    end = f.steps(24, 40, MT_STEPS, 268, gap=10)
    f.card(24, end + 4, 200, 44, "command processor", "the dispatch's prologue")
    x0, ym = 324, 236
    xr, xp = x0 + 360, x0 + 460  # the request's and the page's lanes
    # the main core
    f.tile(x0, 24, 532, 144, "Main core", "(c, 4)")
    f.rect(x0 + 16, 52, 280, 100, "card", 6)
    f.text(x0 + 30, 72, "program memory", "ti")
    f.rect(x0 + 28, 82, 256, 26, "resident", 4)
    f.text(x0 + 38, 99, "resident: control code, tile path, pager", "c")
    f.rect(x0 + 28, 116, 256, 26, "card code", 4)
    f.text(x0 + 38, 133, "slot: one format's page", "c")
    f.buf(x0 + 316, 56, 120, 26, "state words", "code")
    f.buf(x0 + 316, 90, 120, 26, "wake lock", "code")
    f.arrow("code", (xp, 160), (xp, 69), (x0 + 438, 69))
    f.arrow("code", (xp, 103), (x0 + 438, 103))
    f.arrow("code", (xp, 160), (xp, 129), (x0 + 286, 129))
    f.badge(xp, 146, 5)
    f.text(x0 + 16, 196, "the helper core (c, 3) requests its own pages", "sb")
    f.text(x0 + 16, 210, "the same way, from the same store", "sb")
    # the memory tile
    f.tile(x0, ym, 532, 156, "Memory tile", "(c, 1)")
    f.rect(x0 + 16, ym + 32, 300, 108, "card", 6)
    f.text(x0 + 30, ym + 52, "page store · 32 KB", "ti")
    for i, core in enumerate(("main", "helper")):
        y = ym + 64 + 32 * i
        f.text(x0 + 30, y + 16, core, "sb")
        for j, fmt in enumerate(MT_PAGES):
            f.buf(x0 + 82 + 56 * j, y, 50, 24, fmt, "code")
    f.card(xr - 32, ym + 40, 64, 26, "queue")
    # 2 the request, 3 the queue, 4 the page from the store
    f.arrow("ctl", (xr, 178), (xr, ym - 10))
    f.badge(xr, 202, 2, "ctl")
    f.arrow("ctl", (xr, ym + 8), (xr, ym + 38))
    f.badge(xr - 18, ym + 24, 3, "ctl")
    f.arrow("ctl", (xr + 32, ym + 53), (xp - 12, ym + 53), (xp - 12, ym + 10))
    f.arrow("code", (x0 + 316, ym + 76), (xp + 12, ym + 76), (xp + 12, ym + 10))
    f.text(xp + 22, ym + 84, "the page's BD:", "sb")
    f.text(xp + 22, ym + 98, "40-47", "sm")
    f.arrow("code", (xp, ym - 10), (xp, 178))
    f.badge(xp, 202, 4)
    f.port(xr, 168, "stream port", "ctl")
    f.port(xp, 168, "TileControl", "code")
    f.port(xr, ym, "TileControl", "ctl")
    f.port(xp, ym, "MM2S 5", "code")
    # 1: the host's store
    f.arrow("code", (224, end + 26), (x0 + 14, end + 26))
    f.badge(268, end + 26, 1)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 10. page loads in a decode step: a load where the tiles' format changes, two around a phase's own page

LOADS = [  # (lanes: "both", "helper", "main"; kind; label; tiles or width)
    ("both", "load", "Q4_K", 0), ("both", "tiles", "Q4_K", 6), ("both", "load", "Q6_K", 0),
    ("both", "tiles", "Q6_K", 3), ("helper", "load", "HCC", 0), ("helper", "phase", "a phase", 96),
    ("helper", "load", "Q6_K", 0), ("both", "tiles", "Q6_K", 3), ("both", "load", "BFP16", 0),
    ("both", "tiles", "BFP16", 2), ("both", "tiles", "", 0),
]


def loads() -> Fig:
    f = Fig(300, "Page loads in a decode step",
            "A schematic of a few phases of a decode step on the main and helper cores of a column, which share every "
            "tile. A core loads a format's page before the first tile of that format that follows tiles of another "
            "format, so both cores load Q4_K, then Q6_K, then BFP16. A helper phase without tiles has a separate "
            "page: the helper loads it, then the Q6_K page again for the tiles after it, two loads for the phase. A load costs 86 cycles plus about 0.39 microseconds per KB of code.")
    f.eyebrow(24, 36, "Page loads in a decode step", "a few phases of a layer on the two cores of a column")
    lanes = {"main": 96, "helper": 148}
    for name, y in lanes.items():
        f.text(24, y + 4, f"{name} core", "ti")
        f.text(24, y + 18, f"(c, {4 if name == 'main' else 3})", "sm")
    x, tw = 128, 26
    callouts = []
    for who, kind, label, n in LOADS:
        on = list(lanes) if who == "both" else [who]
        if kind == "load":
            for lane in on:
                f.rect(x, lanes[lane] - 13, 8, 26, "solid code", 2)
            f.text(x + 4, (lanes[on[0]] - 20), label, "mo", "middle")
            if who == "helper":
                callouts.append((x + 4, label))
            x += 16
        elif kind == "tiles" and n:
            for lane in on:
                for i in range(n):
                    f.rect(x + i * tw, lanes[lane] - 13, tw - 4, 26, "card", 4)
            f.text(x + (n * tw - 4) / 2, 218, f"{n} {label} tiles", "sb", "middle")
            f.path(f"M{x:g},204V208H{x + n * tw - 4:g}V204", "axis")
            x += n * tw + 4
        elif kind == "phase":
            for lane in on:
                f.rect(x, lanes[lane] - 13, n, 26, "card ctl", 4)
                f.text(x + n / 2, lanes[lane] + 4, label, "c", "middle")
            f.text(x + n / 2, 218, "a helper phase", "sb", "middle")
            f.path(f"M{x:g},204V208H{x + n:g}V204", "axis")
            x += n + 8
    f.arrow("ctl", (128, 240), (x + 24, 240))
    f.text(x + 32, 243.5, "time", "pl")
    (hx, _), (qx, _) = callouts
    f.text(hx, 180, "its page", "sb", "middle")
    f.text(qx, 180, "the format's again", "sb", "middle")
    f.swatches(128, 276, [("card", "a tile: both cores, a half each"),
                          ("solid code", "a page load: 86 cycles + ~0.39 µs per KB of code"),
                          ("card ctl", "a phase without tiles")], gap=24)
    f.text(856, 243.5, "schematic, not to scale", "en", "end")
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 11. the page store across dispatches: what the array keeps, and the prologue that restores the rest

STALE = [  # (kind, x, width, label)
    ("pro", 140), ("step", 160), ("step", 196), ("step", 232),
    ("other", 284, 64, "prefill"), ("pro", 364), ("step", 384), ("step", 420),
    ("idle", 464, 112), ("pro", 588), ("step", 608), ("step", 644),
    ("other", 692, 72, "process B"), ("pro", 780), ("step", 800),
]
LOST = ((272, 364), (456, 588), (680, 780))  # (the store may be gone: from the event to the next prologue)


def stale() -> Fig:
    f = Fig(264, "The page store across dispatches",
            "A decode overlay's configuration comes back with its hardware context whenever it runs, but the page "
            "stores and their buffer descriptors are written by the host and are not part of it. They may be gone "
            "after a prefill dispatch (another hardware context), after an idle second (the NPU may power down), or "
            "after another process's turn on the NPU. The host then runs the prologue before the next decode step: "
            "the stores, their buffer descriptors and the cleared state words, about 0.3 ms.")
    ys, yc, yp = 72, 124, 156  # the dispatches' lane, the configuration's band, the store's
    f.text(24, ys + 4, "dispatches", "ti")
    f.text(24, yc + 4, "configuration", "ti")
    f.text(24, yp + 4, "page store", "ti")
    f.rect(136, yc - 9, 720, 18, "band data", 4)
    f.text(144, yc + 3.5, "restored with the context, every time", "sb")
    f.rect(136, yp - 9, 720, 18, "band code", 4)
    for a, b in LOST:
        f.rect(a, yp - 9, b - a, 18, "hatch", 0)
    for item in STALE:
        kind, x = item[0], item[1]
        if kind == "pro":
            f.rect(x, ys - 14, 14, 28, "solid code", 3)
            f.path(f"M{x + 7:g},{ys + 16}V{yp - 11}", "guide")
        elif kind == "step":
            f.rect(x, ys - 14, 32, 28, "card", 4)
        elif kind == "other":
            f.rect(x, ys - 14, item[2], 28, "card ctl", 4)
            f.text(x + item[2] / 2, ys + 3.5, item[3], "c", "middle")
        else:
            f.path(f"M{x:g},{ys}H{x + item[2]:g}", "guide")
            f.text(x + item[2] / 2, ys - 6, "≥ 1 s idle", "sb", "middle")
    for x, s1, s2 in ((140, "the model's", "first step"), (284, "a prefill: another", "hardware context"),
                      (464, "the NPU may have", "powered down"), (692, "another process", "took its turn")):
        f.text(x, 36, s1, "sb")
        f.text(x, 49, s2, "sb")
    f.swatches(136, 204, [("solid code", "prologue: the stores, their BDs, the state words cleared (~0.3 ms)"),
                          ("card", "a decode step"), ("card ctl", "someone else's dispatch")], gap=24)
    f.swatches(136, 228, [("band code", "the store holds the pages"), ("hatch", "may be gone: not loadable")], gap=24)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 12. how a page is built: kernel.o's call graph decides what is resident, the links place the pages at the slot

GRAPH = {  # node: (x, y, class)
    "core_2_3": (40, 60, "resident"), "run": (40, 120, "resident"), "gemm": (176, 60, "resident"),
    "pg_self": (176, 120, "resident"), "exp2": (312, 60, "resident"),
    "ext_a": (72, 232, "card code"), "attn": (200, 232, "card code"),
    "ext_ln": (72, 304, "card code"), "norm": (200, 304, "card code"), "geglu": (316, 304, "card code"),
}
NODE_W, NODE_H = 104, 28


def link() -> Fig:
    f = Fig(420, "What goes into a page",
            "Left: the call graph of a core's kernel object. The resident code is what the core's control code reaches "
            "through ordinary calls: the main loop, the GEMM, the pager and a helper the GEMM calls. The main loop "
            "reaches the pages' entries only through the state words, with no relocation, so what only an entry "
            "reaches is that page's code: ext_a and attn are page a, ext_ln, norm and geglu page ln. A page may call "
            "resident code (attn calls exp2) but never the pager. Right: aiecc links the core as usual, its startup "
            "code _main_init last; each page is a link of a copy of the object whose page sections are renamed, "
            "placed at the slot, the address of _main_init, with the resident code byte for byte the same.")
    f.panel(24, 24, 424, 372, "The kernel object's call graph", "kernel.o")

    def at(n: str, side: str) -> tuple[float, float]:
        x, y, _ = GRAPH[n]
        return {"r": (x + NODE_W, y + NODE_H / 2), "l": (x, y + NODE_H / 2), "b": (x + NODE_W / 2, y + NODE_H),
                "t": (x + NODE_W / 2, y)}[side]

    for a, b in (("core_2_3", "run"),):
        f.arrow("ctl", at(a, "b"), (at(b, "t")[0], at(b, "t")[1] - 2))
    f.arrow("ctl", at("run", "r"), (148, at("run", "r")[1]), (148, at("gemm", "l")[1]), (at("gemm", "l")[0] - 2,
                                                                                           at("gemm", "l")[1]))
    f.arrow("ctl", at("run", "r"), (at("pg_self", "l")[0] - 2, at("pg_self", "l")[1]))
    f.arrow("ctl", at("gemm", "r"), (at("exp2", "l")[0] - 2, at("exp2", "l")[1]))
    # the pages: reached only through the state words (dashed), their own calls
    f.rect(60, 212, 372, 56, "slot", 8)
    f.rect(60, 284, 372, 56, "slot", 8)
    f.text(424, 228, "page a", "sb", "end")
    f.text(424, 300, "page ln", "sb", "end")
    f.arrow("ctl dash", (96, 148), (96, 230))
    f.arrow("ctl dash", (48, 148), (48, 318), (70, 318))
    f.label(104, 186, "through state words", anchor="start", on="p")
    f.arrow("code", at("ext_a", "r"), (at("attn", "l")[0] - 2, at("attn", "l")[1]))
    f.arrow("code", at("attn", "r"), (364, at("attn", "r")[1]), (364, 90))
    f.arrow("code", at("ext_ln", "r"), (at("norm", "l")[0] - 2, at("norm", "l")[1]))
    f.arrow("code", at("norm", "r"), (at("geglu", "l")[0] - 2, at("geglu", "l")[1]))
    f.label(364, 168, "may call resident code", on="p")
    for n, (x, y, cls) in GRAPH.items():
        f.rect(x, y, NODE_W, NODE_H, cls, 5)
        f.text(x + NODE_W / 2, y + NODE_H / 2 + 3.5, n, "mo", "middle")
    f.text(176 + NODE_W / 2, 166, "no page reaches it", "sb", "middle")
    f.legend(40, 372, [("ctl", "a call"), ("ctl dash", "through a state word")])

    # the links
    f.panel(464, 24, 392, 372, "The links", "16 KB each")
    lx, lw, res = 480, 360, 0.55

    def lpos(frac: float) -> float:
        return lx + frac * lw

    rows = [("aiecc's link: the core's ELF", None), ("page a: its sections at the slot", "a"),
            ("page ln", "ln")]
    for i, (name, page) in enumerate(rows):
        y = 84 + 76 * i
        f.text(lx, y - 10, name, "sb")
        f.rect(lpos(0), y, lpos(res) - lpos(0), 28, "resident", 4)
        f.text(lpos(res / 2), y + 18, "resident code", "c", "middle")
        if page is None:
            f.rect(lpos(res) + 2, y, 34, 28, "card ctl", 4)
            f.text(lpos(res) + 19, y + 18, "init", "mo", "middle")
            f.text(lpos(res) + 44, y + 18, "_main_init: run once", "sb")
        else:
            w = 0.36 if page == "a" else 0.42
            f.rect(lpos(res) + 2, y, lpos(res + w) - lpos(res) - 2, 28, "card code", 4)
            f.text(lpos(res + w / 2), y + 18, f".ptxt: page {page}", "mo", "middle")
        f.rect(lpos(0), y, lw, 28, "axis", 4)
    f.path(f"M{lpos(res):g},64V{84 + 76 * 2 + 36}", "guide")
    f.text(lpos(res) + 4, 290, "the slot = _main_init's address", "sb")
    f.text(lpos(0), 290, "byte for byte the same", "sb")
    y = 316
    for s in ("Each page is a separate link: a copy of kernel.o", "with the page's sections renamed .text.f → .ptxt.f,",
              "and a copy of the core's linker script that places", ".ptxt at the slot."):
        f.text(lx, y, s, "lb")
        y += 16
    return f


# ---------------------------------------------------------------------------------------------------------------------
# 13. the vision overlay's rows in time: host role switches against pages (schematic)

OPS_SWITCH = [  # (label, units, rows that run it, kind)
    ("LN", 4, (4, 5), "op"), ("GEMM", 7, (2, 3, 4, 5), "op"), ("switch", 2, (4, 5), "switch"),
    ("self-attn", 7, (2, 3, 4, 5), "op"), ("switch", 2, (4, 5), "switch"), ("GEMM", 7, (2, 3, 4, 5), "op"),
    ("LN", 4, (4, 5), "op"), ("GEMM", 5, (2, 3, 4, 5), "op"), ("cross-attn", 7, (2, 3), "op"),
]
OPS_PAGES = [
    ("", 0.5, (2, 3, 4, 5), "page"), ("LN", 2, (2, 3, 4, 5), "op"), ("GEMM", 7, (2, 3, 4, 5), "op"),
    ("", 0.5, (2, 3, 4, 5), "page"), ("self-attn", 7, (2, 3, 4, 5), "op"), ("GEMM", 7, (2, 3, 4, 5), "op"),
    ("", 0.5, (2, 3, 4, 5), "page"), ("LN", 2, (2, 3, 4, 5), "op"), ("GEMM", 5, (2, 3, 4, 5), "op"),
    ("", 0.5, (2, 3, 4, 5), "page"), ("cross-attn", 3.5, (2, 3, 4, 5), "op"),
]
UNIT = 15.5


def timeline() -> Fig:
    f = Fig(372, "The vision overlay's rows in time",
            "A schematic of part of a transformer block on the 4 core rows. With host role switches, the LayerNorm "
            "runs on rows 4 and 5 only and cross-attention on rows 2 and 3 only, and every switch of rows 4 and 5 "
            "to attention and back waits for the array to drain. With pages, every row runs every operation, and a "
            "row's page arrives in its B stream just before the operation that needs it, about 2.7 microseconds.")
    x_start = 88
    for name, note, ops, y0 in (("Host role switches", "rows 2, 3: attention · rows 4, 5: the norms", OPS_SWITCH, 24),
                                ("Pages", "every row runs every operation", OPS_PAGES, 180)):
        f.eyebrow(24, y0 + 12, name, note)
        x = x_start
        for label, units, rows, kind in ops:
            w = units * UNIT
            for i, r in enumerate((5, 4, 3, 2)):
                y = y0 + 24 + 25 * i
                cls = {"op": "card", "switch": "solid ctl", "page": "solid code"}[kind] if r in rows else "hatch"
                f.rect(x + 1, y, w - 2, 21, cls, 4)
                if label and r in rows and kind == "op" and w > text_width(label, 10) + 8:
                    f.text(x + w / 2, y + 14.5, label, "c", "middle")
            if kind == "switch":
                f.text(x + w / 2, y0 + 24 + 100 + 12, "switch", "pl", "middle")
            x += w
        for i, r in enumerate((5, 4, 3, 2)):
            f.text(24, y0 + 39 + 25 * i, f"row {r}", "en")
    f.arrow("ctl", (x_start, 330), (x_start + 45 * UNIT, 330))
    f.text(x_start + 45 * UNIT + 8, 333.5, "time", "pl")
    f.swatches(x_start, 356, [("card", "operation"), ("hatch", "idle"),
                              ("solid ctl", "host role switch: drain, write, poll"), ("solid code", "page: ~2.7 µs")])
    f.text(856, 357, "schematic, not to scale", "en", "end")
    return f


FIGURES = {"classic": classic, "overlay": overlay, "budget": budget, "cores": cores, "steps": steps, "paths": paths,
           "packets": packets, "entries": entries, "memtile": memtile, "loads": loads, "stale": stale, "link": link,
           "timeline": timeline}


def main() -> None:
    for name, fn in FIGURES.items():
        f = fn()
        for suffix, theme in THEMES.items():
            (IMAGES / f"paging-{name}{suffix}.svg").write_text(f.svg(theme, PANEL[suffix]))


if __name__ == "__main__":
    main()
