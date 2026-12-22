"""The drawing kit of the documentation's figures: the two themes, the type scale, text metrics, and the marks the figures
share. ``charts.py`` (performance), ``design_diagrams.py`` (README, design.md) and ``paging_diagrams.py`` (paging.md)
draw with it. Standard library only.

The look, the same in every figure:

- Few words: names, values and short labels. What a figure means is the page's text around it, and conditions and
  exceptions are the page's too: no footnotes, no explaining lines. A chart has a title; a diagram has none, its heading
  in the page is above it.
- Color is meaning. In a diagram it is the kind of traffic: activations blue, weights and commands green, code orange,
  control grey; hardware, memories and files are neutral. In a chart it is the runtime or the device.
- Three depths, told apart by their ground and not by borders: a panel groups, a tile of the array is a step darker, and
  a memory, a unit or a file is a card on the figure's surface.
- Text is at least 11 px on the figure's 880, in the two inks whose contrast is over 4.5:1 on every ground; identifiers
  are monospace.
- A figure has no frame: its ground is the page's.

An SVG in an ``<img>`` cannot load fonts, so it takes the platform's (Segoe UI, SF, Noto Sans, Helvetica), whose widths
differ by up to 12%. ``text_width`` is Helvetica's, ``fits`` keeps that much room, and a line of several styles is one
``<text>`` with spans, which the browser sets one after the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parent
IMAGES = DOCS / "images"
WIDTH = 880
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace'

KINDS = ("data", "wts", "code", "ctl")  # the traffic: activations, weights and commands, code, control

Point = tuple[float, float]
Runs = str | list[tuple[str, str]]  # a text, or its spans: (text, class)


@dataclass(frozen=True)
class Theme:
    surface: str
    panel: str
    tile: str
    border: str
    ink: str
    ink2: str
    grid: str
    axis: str
    series: tuple[str, ...]  # charts.py's runtimes: all pairs validated for color vision deficiencies on the surface
    tints: tuple[str, ...]  # the first two runtimes' bars where a drafter lengthens them
    kinds: tuple[str, ...]  # KINDS' colors
    tint: float  # their opacity in a buffer


THEMES = {
    "": Theme(surface="#ffffff", panel="#f6f8fa", tile="#e8ecf0", border="#c8d1da", ink="#1f2328", ink2="#59636e",
              grid="#e6eaef", axis="#afb8c1", series=("#2a78d6", "#eb6834", "#1baf7a", "#8f4801"),
              tints=("#9cc3f2", "#f7c0a6"),
              kinds=("#2a78d6", "#1a9e6e", "#e0561f", "#59636e"), tint=0.22),
    "-dark": Theme(surface="#0d1117", panel="#151b23", tile="#242b35", border="#3d444d", ink="#f0f6fc", ink2="#9198a1",
                   grid="#1f262e", axis="#525a64", series=("#3987e5", "#d95926", "#199e70", "#8f4801"),
                   tints=("#1f5295", "#7d3a1e"),
                   kinds=("#4a94ec", "#22b07e", "#ea6a35", "#9198a1"), tint=0.32),
}

# Helvetica advance widths (1/1000 em)
_WIDTHS = {c: w for chars, w in (
    ("ijl", 222), (" .,:;!ft/'|I[]·", 278), ("r-()¹²³⁴⁵⁶⁷⁸⁹", 333), ('*"', 389), ("cksvxyzJ?", 500),
    ("0123456789abdeghnopqu_L$†‡–", 556), ("+=×<>~≈−", 584), ("FTZ", 611), ("ABEKPSVXY&", 667), ("CDHNRUw", 722),
    ("GOQ", 778), ("mM", 833), ("%", 889), ("W", 944), ("—→…", 1000)) for c in chars}
SLACK = 1.12  # the widest of the fonts against Helvetica


def text_width(s: str, size: float, bold: bool = False) -> float:
    return sum(_WIDTHS.get(c, 600) for c in s) * size / 1000 * (1.07 if bold else 1.0)


def mono_width(s: str, size: float = 11) -> float:
    return len(s) * size * 0.605


SIZES = {"title": (16, True), "h": (12, True), "t": (12, True), "b": (11.5, False),
         "s": (11, False), "v": (11, False), "vb": (11, True)}  # text classes: size, bold


def run_width(s: Runs, cls: str) -> float:
    """The width of a text of class ``cls``, spans in their classes ("m", "m2": monospace)."""
    cls = cls.split()[0]
    spans = [(s, cls)] if isinstance(s, str) else [(x, c or cls) for x, c in s]
    return sum(mono_width(x) if c in ("m", "m2") else text_width(x, *SIZES[c]) for x, c in spans)


def fits(s: Runs, cls: str, w: float) -> None:
    n = run_width(s, cls) * (1.0 if cls in ("m", "m2") else SLACK)
    assert n <= w, f"{s!r} takes {n:.0f} of {w:.0f} px"


def mix(a: str, b: str, f: float) -> str:
    """Color ``a`` over color ``b`` at opacity ``f``, as an opaque color."""
    ca, cb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#" + "".join(f"{round(x * f + y * (1 - f)):02x}" for x, y in zip(ca, cb, strict=True))


def _luminance(c: str) -> float:
    lin = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in
           (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _unit(dx: float, dy: float) -> Point:
    n = (dx * dx + dy * dy) ** 0.5 or 1
    return dx / n, dy / n


def route(pts: tuple[Point, ...], r: float = 7) -> str:
    """A path through ``pts`` with its corners rounded by up to ``r``."""
    d = f"M{pts[0][0]:g},{pts[0][1]:g}"
    for (x0, y0), (x1, y1), (x2, y2) in zip(pts, pts[1:], pts[2:], strict=False):
        a = min(r, (abs(x1 - x0) + abs(y1 - y0)) / 2, (abs(x2 - x1) + abs(y2 - y1)) / 2)
        (ux, uy), (vx, vy) = _unit(x1 - x0, y1 - y0), _unit(x2 - x1, y2 - y1)
        d += f"L{x1 - a * ux:g},{y1 - a * uy:g}Q{x1:g},{y1:g} {x1 + a * vx:g},{y1 + a * vy:g}"
    return d + f"L{pts[-1][0]:g},{pts[-1][1]:g}"


class Fig:
    """A figure's elements, drawn once for both themes (the theme is its stylesheet). ``desc`` is its text for screen
    readers. ``y`` is the layout cursor, after ``__init__`` the title's baseline. ``height`` None: the cursor's end."""

    def __init__(self, title: str = "", *, desc: str, height: float | None = None) -> None:
        self.title, self.desc, self.height = title, desc, height
        self.e: list[str] = []
        self.y = 0.0
        if title:
            self.y = 18.0
            self.text(0, self.y, title, "title")

    # ---- primitives

    def text(self, x: float, y: float, s: Runs, cls: str, anchor: str = "start", *, w: float = 0) -> None:
        """A text at its baseline, or spans [(text, class), ...]; ``w``: the room it must fit."""
        if w:
            fits(s, cls, w)
        a = "" if anchor == "start" else f' text-anchor="{anchor}"'
        body = escape(s) if isinstance(s, str) else "".join(
            f'<tspan class="{c}">{escape(x)}</tspan>' if c else escape(x) for x, c in s)
        self.e.append(f'<text x="{x:g}" y="{y:g}" class="{cls}"{a} xml:space="preserve">{body}</text>')

    def rect(self, x: float, y: float, w: float, h: float, cls: str, rx: float = 4, tip: str = "") -> None:
        t = f"><title>{escape(tip)}</title></rect>" if tip else "/>"
        self.e.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" class="{cls}"{t}')

    def path(self, d: str, cls: str, tip: str = "") -> None:
        t = f"><title>{escape(tip)}</title></path>" if tip else "/>"
        self.e.append(f'<path d="{d}" class="{cls}"{t}')

    # ---- the diagrams' marks

    def panel(self, x: float, y: float, w: float, h: float, name: Runs = "") -> None:
        """A group, named at its top left."""
        self.rect(x, y, w, h, "panel", 10)
        if name:
            self.text(x + 14, y + 22, name, "h")

    def tile(self, x: float, y: float, w: float, h: float, name: Runs = "") -> None:
        """A tile of the array, named at its top left."""
        self.rect(x, y, w, h, "tile", 8)
        if name:
            self.text(x + 12, y + 20, name, "h")

    def card(self, x: float, y: float, w: float, h: float, title: Runs = "", sub: Runs = "", kind: str = "",
             *, align: str = "middle", tcls: str = "t", scls: str = "s") -> None:
        """A memory, a unit or a file, tinted by the traffic it holds (``kind``): a title and a detail under it."""
        self.rect(x, y, w, h, f"card {kind}".strip(), 6)
        tx = x + w / 2 if align == "middle" else x + 12
        if title:
            self.text(tx, y + h / 2 + (-4 if sub else 4), title, tcls, align, w=w - 8)
        if sub:
            self.text(tx, y + h / 2 + 12, sub, scls, align, w=w - 8)

    def buf(self, x: float, y: float, w: float, h: float, label: Runs, kind: str, cls: str = "m") -> None:
        """A buffer or a word: a tinted block without a border."""
        self.rect(x, y, w, h, f"buf {kind}", 4)
        if label:
            self.text(x + w / 2, y + h / 2 + 4, label, cls, "middle", w=w - 4)

    def port(self, cx: float, cy: float, label: str, kind: str) -> float:
        """A DMA channel's or a stream port's tab centered at (cx, cy), on its tile's edge; returns its half width."""
        w = mono_width(label) + 14
        self.rect(cx - w / 2, cy - 9, w, 18, f"port {kind}", 4)
        self.text(cx, cy + 4, label, "m", "middle")
        return w / 2

    def arrow(self, kind: str, *pts: Point) -> None:
        """An arrow of ``kind`` along ``pts``, its head at the last point ("ctl dash": dashed)."""
        self.path(route(pts), f"a {kind}")

    def wire(self, kind: str, *pts: Point) -> None:
        self.path(route(pts), f"w {kind}")

    def label(self, x: float, y: float, s: Runs, anchor: str = "middle", on: str = "surface", cls: str = "s") -> None:
        """Text on a line, cut out of it by a halo of what lies behind (``on``: surface or tile)."""
        self.text(x, y, s, f"{cls} halo on-{on}", anchor)

    # ---- output

    def svg(self, t: Theme) -> str:
        h = round(self.height if self.height is not None else self.y)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{h}" viewBox="0 0 {WIDTH} {h}" '
                f'role="img" aria-labelledby="{"t " if self.title else ""}d">\n'
                + (f'<title id="t">{escape(self.title)}</title>\n' if self.title else "") +
                f'<desc id="d">{escape(self.desc)}</desc>\n<style>{_style(t)}</style>\n{_defs(t)}\n'
                f'<rect width="{WIDTH}" height="{h}" fill="{t.surface}"/>\n' + "\n".join(self.e) + "\n</svg>\n")

    def save(self, name: str) -> None:
        """Writes images/``name``.svg and its -dark variant."""
        path = IMAGES / name
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix, theme in THEMES.items():
            path.with_name(f"{path.name}{suffix}.svg").write_text(self.svg(theme))


def _style(t: Theme) -> str:
    css = [
        f"text{{font-family:{FONT};font-size:11px;fill:{t.ink2};font-variant-numeric:tabular-nums}}",
        f".title{{font-size:16px;font-weight:600;fill:{t.ink}}}.b{{font-size:11.5px}}",
        f".h,.t{{font-size:12px;font-weight:600;fill:{t.ink}}}.v{{fill:{t.ink}}}.vb{{font-weight:700;fill:{t.ink}}}",
        ".s,.b{font-weight:400}.b,.s{fill:" + t.ink2 + "}",
        f".m,.m2{{font-family:{MONO};font-size:11px;font-weight:400;fill:{t.ink}}}.m2{{fill:{t.ink2}}}",
        ".halo{paint-order:stroke;stroke-width:6px;stroke-linejoin:round}",
        f".on-surface{{stroke:{t.surface}}}.on-tile{{stroke:{t.tile}}}",
        f".axis{{stroke:{t.axis};fill:none}}",
        f".guide{{stroke:{t.axis};stroke-dasharray:3 3;fill:none}}",
        f".panel{{fill:{t.panel}}}.tile{{fill:{t.tile}}}.card{{fill:{t.surface};stroke:{t.border}}}",
        f".still{{fill:{mix(t.ink2, t.surface, .16)}}}.strong{{fill:{mix(t.ink2, t.surface, .55)}}}",
        f".core{{fill:{mix(t.ink2, t.surface, .42)}}}.mem{{fill:{mix(t.ink2, t.surface, .24)}}}",
        f".free{{fill:none;stroke:{t.border};stroke-dasharray:4 3}}.stream{{fill:none;stroke-width:9}}",
        f".res{{fill:{mix(t.kinds[2], t.surface, .5)}}}.respanel{{fill:{mix(t.kinds[2], t.surface, .1)}}}",
        f".limit{{stroke:{t.ink};stroke-width:1.5;fill:none}}.zoom{{fill:{t.tile}}}",
        f".idle{{fill:url(#hatch)}}.slot{{fill:{t.surface};stroke:{t.kinds[2]};stroke-dasharray:4 3}}",
        ".a,.w{fill:none;stroke-width:1.8;stroke-linejoin:round}.a.ctl,.w.ctl{stroke-width:1.3}",
        ".dash{stroke-dasharray:4 3}",
        f".t0{{fill:{t.tints[0]}}}.t1{{fill:{t.tints[1]}}}.gap{{stroke:{t.surface};stroke-width:1.5}}",
        f".outline{{fill:{t.grid};stroke:{t.ink2}}}.cut{{fill:none;stroke:{t.ink2};stroke-width:.75}}",
    ]
    for i, c in enumerate(t.series):
        css.append(f".f{i}{{fill:{c}}}")
    for k, c in zip(KINDS, t.kinds, strict=True):
        on = "#0d1117" if _luminance(c) > 0.2 else "#ffffff"  # (the better contrast)
        css += [f".a.{k},.w.{k},.stream.{k}{{stroke:{c}}}.a.{k}{{marker-end:url(#{k})}}",
                f".card.{k}{{fill:{mix(c, t.surface, .1)};stroke:{mix(c, t.surface, .5)}}}",
                f".port.{k}{{fill:{mix(c, t.surface, .18)};stroke:{c}}}.buf.{k}{{fill:{mix(c, t.surface, t.tint)}}}",
                f".solid.{k}{{fill:{c}}}.on-{k}{{fill:{on}}}"]
    return "".join(css)


def _defs(t: Theme) -> str:
    marks = "".join(
        f'<marker id="{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" '
        f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0.5,1L9.5,5L0.5,9z" fill="{c}"/></marker>'
        for k, c in zip(KINDS, t.kinds, strict=True))
    return (f'<defs>{marks}<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{t.panel}"/>'
            f'<path d="M0,0V6" stroke="{t.border}" stroke-width="2"/></pattern></defs>')
