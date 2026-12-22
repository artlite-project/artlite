"""The performance charts: docs/images/charts/<chart>.svg and <chart>-dark.svg from docs/data/*.json.

    python docs/charts.py

- ``overview`` (README.md): decode and prefill of a file per model, the one FastFlowLM's row is compared with, else the
  model's first.
- ``<model>`` (its page in docs/models/): every measured file of a model, after 1k and 32k tokens.
- an image prompt set of artlite.json's image_prompts, by its "chart" name (the model's page).
- ``bandwidth`` and ``npu-vs-igpu`` (npu-vs-igpu.md) from data/devices.json.

artlite.json holds Artlite's measurements. The data files with a "runtime" and "results" are runtimes Artlite is compared
with, in the same schema: a row is drawn under the Artlite row of the same model whose quant comes first in its
comparable_quants (default: the row's own quant), and left out when no Artlite row matches. same_shapes_as charts a model
under another model's name (same architecture and sizes, other weights; its "label" names it). A row's mtp (one drafter,
or a list of them) is a bar per drafter, whose solid part is the speed without it; a comparison's run with a drafter
stands under Artlite's run with the same one. image_prompts: a set draws the rows whose image_ttft_s (per vision encoder
and image) has the set's encoders, a group per image, its glyph the image's outline cut into its slices, all glyphs to
one scale.

A chart is its title, names, bars on common baselines and values: no axis, since every value is printed at its bar, and a
value nobody measured is left out. No footnotes, versions or conditions: those are methodology.md's and the data files'
notes.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

from figkit import DOCS, IMAGES, SLACK, WIDTH, Fig, Runs, run_width, text_width

DATA = DOCS / "data"
CHARTS = IMAGES / "charts"
RUNTIMES = ("Artlite", "FastFlowLM", "llama.cpp", "OpenFlowLM")  # a runtime keeps its color whoever else is drawn
SHORT, LONG = 1024, 32768  # the decode and prefill lengths


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")


def tenths(v: float) -> str:
    return f"{v + 1e-9:.1f}"  # (halves up: 3.05, a hair less in binary, is 3.1)


def whole(v: float) -> str:
    return f"{v + 1e-9:.0f}"


def tokens(n: int) -> str:
    return f"{n // 1024}k" if n % 1024 == 0 else str(n)


def times(r: float) -> str:
    return f"{r:.1f}×" if r < 9.95 else f"{r:.0f}×"


# ---- data


@dataclass(eq=False)
class Row:
    runtime: str
    group: str  # the chart: the model, or the model whose shapes it has
    raw: dict
    partner: Row | None = None  # a comparison row's Artlite row

    @property
    def quant(self) -> str:
        return self.raw["quant"]

    @property
    def color(self) -> int:
        return RUNTIMES.index(self.runtime) if self.runtime in RUNTIMES else len(RUNTIMES) - 1

    @property
    def label(self) -> str:
        return self.raw.get("label", self.runtime)

    @property
    def drafters(self) -> list[dict]:
        """The row's runs with a drafter (``mtp``: one, or a list)."""
        m = self.raw.get("mtp", [])
        return [m] if isinstance(m, dict) else m

    def get(self, key: str, n: int) -> float | None:
        return self.raw.get(key, {}).get(str(n))

    def bits(self) -> int:
        m = re.search(r"\d+", self.quant)
        return int(m.group()) if m else 4


@dataclass
class Data:
    rows: list[Row]  # Artlite's
    comparisons: list[Row]  # other runtimes' rows that have a partner
    groups: list[str]  # in artlite.json's order
    image_prompts: list[dict]

    def paired(self, row: Row) -> list[Row]:
        return [c for c in self.comparisons if c.partner is row]


def load() -> Data:
    files = {p.name: json.loads(p.read_text()) for p in sorted(DATA.glob("*.json"))}
    art = files.pop("artlite.json")
    rows = [Row("Artlite", r["model"], r) for r in art["results"]]
    others = [d for d in files.values() if "runtime" in d]
    others.sort(key=lambda d: RUNTIMES.index(d["runtime"]) if d["runtime"] in RUNTIMES else len(RUNTIMES))
    comparisons = []
    for other in others:
        for r in other["results"]:
            row = Row(other["runtime"], r.get("same_shapes_as", r["model"]), r)
            quants = r.get("comparable_quants", [r["quant"]])
            candidates = [a for q in quants for a in rows if a.group == row.group and a.quant == q]
            if candidates:
                row.partner = candidates[0]
                comparisons.append(row)
            else:
                print(f"charts: no Artlite row to compare {row.runtime} {r['model']} {r['quant']} with", file=sys.stderr)
    return Data(rows, comparisons, list(dict.fromkeys(r.group for r in rows)), art.get("image_prompts", []))


# ---- marks


def bar(fig: Fig, x: float, y: float, w: float, h: float, cls: str, tip: str) -> None:
    """A bar from the baseline x, square there, with a 4 px rounded data end."""
    r = min(4.0, w, h / 2)
    fig.path(f"M{x:.1f},{y:.1f}h{w - r:.1f}a{r:g},{r:g} 0 0 1 {r:g},{r:g}v{h - 2 * r:.1f}a{r:g},{r:g} 0 0 1 {-r:g},{r:g}"
             f"h{r - w:.1f}z", cls, tip)


@dataclass(eq=False)
class Bar:
    """A line of a bar chart: its name and per panel its value; ``base``: in the panels where the value is with a drafter,
    the speed without it (solid, the rest tinted; None: not measured). ``rival``: the Artlite line above it that it is
    compared with. ``both``: prints both speeds and compares those without a drafter where both lines have them."""
    name: Runs
    color: int
    values: dict[int | str, float]
    base: dict[int | str, float | None] = field(default_factory=dict)
    rival: Bar | None = None
    tip: str = ""
    both: bool = False

    def text(self, n: int | str, fmt: Callable[[float], str], lower_better: bool) -> Runs:
        """The value, and on a compared line how much faster Artlite is."""
        v, base = self.values[n], self.base.get(n)
        s: list[tuple[str, str]] = [(f"{fmt(base)} → {fmt(v)}" if self.both and base else fmt(v), "v")]
        if self.rival and n in self.rival.values:
            a = self.rival.values[n]
            if self.both and (n not in self.base or base):
                a, v = self.rival.base.get(n) or a, base or v
            s.append((f"  Artlite {times(v / a if lower_better else a / v)} faster", "vb"))
        return s


@dataclass(eq=False)
class Panel:
    key: int | str
    heading: Runs
    fmt: Callable[[float], str] = tenths


BAR_H, UNDER, NEXT = 13, 3, 8  # a bar, the gap to a compared one under it, to the next line


def draw_bars(fig: Fig, bars: list[Bar], panels: list[Panel], *, x0: float, y: float, name_x: float = 0,
              lower_better: bool = False, one_scale: bool = True, gap: float = NEXT) -> list[float]:
    """Panels of one width side by side from ``x0`` on, a line per bar and ``gap`` px before each that is not compared
    with the one above; ``one_scale``: the same px per unit in every panel. Returns the lines' y and the y after them."""
    between = 28
    width = (WIDTH - x0 + between) / len(panels) - between
    xs = [x0 + i * (width + between) for i in range(len(panels))]
    texts = {(b, p): b.text(p.key, p.fmt, lower_better) for b in bars for p in panels if p.key in b.values}
    scales = {p: min((width - 7 - run_width(t, "v") * SLACK) / b.values[p.key] for (b, q), t in texts.items() if q is p)
              for p in panels}
    if one_scale:
        scales = dict.fromkeys(panels, min(scales.values()))
    for p, x in zip(panels, xs, strict=True):
        if p.heading:
            fig.text(x, y, p.heading, "s")
    y += 10
    ys = []
    for i, b in enumerate(bars):
        if i:
            y += BAR_H + (UNDER if b.rival else gap)
        ys.append(y)
        fig.text(name_x + (12 if b.rival or b.base and not b.both else 0), y + BAR_H - 3, b.name, "b")
        for p, x in zip(panels, xs, strict=True):
            if p.key not in b.values:
                continue
            tip = f"{b.tip}: {b.values[p.key]:g}"
            end = max(b.values[p.key] * scales[p], 1.0)
            bar(fig, x, y, end, BAR_H, f"{'t' if p.key in b.base else 'f'}{b.color}", tip)
            if base := b.base.get(p.key):
                w = base * scales[p]
                fig.path(f"M{x:.1f},{y:.1f}h{w:.1f}v{BAR_H}h{-w:.1f}z", f"f{b.color}", tip)
                fig.path(f"M{x + w:.1f},{y:.1f}v{BAR_H}", "gap")
            fig.text(x + end + 6, y + BAR_H - 3, texts[b, p], "v")
    return [*ys, y + BAR_H]


def by_length(raw: dict, key: str) -> dict[int | str, float]:
    return {n: v for n in (SHORT, LONG) if (v := raw.get(key, {}).get(str(n))) is not None}


# ---- a model's chart


def model_bars(data: Data, group: str, key: str) -> list[Bar]:
    """The files of a model by size, each with its drafters and the runtimes compared with it."""
    bars = []
    for r in sorted((r for r in data.rows if r.group == group), key=lambda r: (r.bits(), -r.raw["decode_tps"][str(SHORT)])):
        main = Bar([(r.quant, "t")], r.color, by_length(r.raw, key), tip=f"Artlite {r.quant}")
        bars.append(main)
        paired = data.paired(r)
        bars += [Bar(c.label, c.color, v, rival=main, tip=c.label) for c in paired if (v := by_length(c.raw, key))]
        for d in r.drafters:
            if not (v := by_length(d, key)):
                continue
            name = d.get("drafter", "MTP")
            drafted = Bar([(f"+ {name}", "v")], r.color, v, dict(main.values), tip=f"Artlite {r.quant} + {name}")
            bars.append(drafted)
            bars += [Bar(f"{c.label} + {name}", c.color, z, {n: c.get(key, int(n)) for n in z}, drafted, f"{c.label} + {name}")
                     for c in paired for m in c.drafters if m.get("drafter", "MTP") == name and (z := by_length(m, key))]
    return bars


def model_chart(data: Data, group: str) -> Fig:
    fig = Fig(group, desc=f"Decode and prefill speed of {group} after 1k and 32k tokens, per file, with other NPU runtimes "
                          "under the comparable file")
    sections = [(name, model_bars(data, group, key), fmt) for name, key, fmt in (
        ("Decode, tokens/s", "decode_tps", tenths), ("Prefill, tokens/s", "prefill_tps", whole))]
    x0 = max(run_width(b.name, "b") * SLACK + (12 if b.rival or b.base else 0) for _, bars, _ in sections for b in bars) + 16
    y = fig.y + 4
    for name, bars, fmt in sections:
        y += 26
        fig.text(0, y, name, "h")
        panels = [Panel(n, f"{tokens(n)}-token prompt" if bars is sections[0][1] else "", fmt) for n in (SHORT, LONG)]
        *_, y = draw_bars(fig, bars, panels, x0=max(x0, 124), y=y)
    fig.y = y + 4
    return fig


# ---- the README's overview


def key(fig: Fig, y: float, items: list[tuple[tuple[str, ...], str]]) -> None:
    x = 0.0
    for swatches, s in items:
        for cls in swatches:
            fig.rect(x, y - 10, 12, 12, cls, 3)
            x += 14
        fig.text(x + 4, y, s, "v")
        x += 4 + text_width(s, 11) * SLACK + 22


def overview(data: Data) -> Fig:
    blocks = []
    for g in data.groups:
        other = next((c for c in data.comparisons if c.group == g and c.runtime == "FastFlowLM"), None)
        row = other.partner if other and other.partner else next(r for r in data.rows if r.group == g)
        lines: list[Bar] = []
        for r in (row, other):
            if r is None:
                continue
            plain = r.get("decode_tps", SHORT)
            drafted = max((d["decode_tps"][str(SHORT)] for d in r.drafters), default=None)
            values = {"decode": drafted or plain or 0.0, "prefill": r.get("prefill_tps", SHORT) or 0.0}
            base = {"decode": plain} if drafted else {}
            lines.append(Bar([(g.removesuffix(" Instruct"), "t")] if r is row else "", r.color, values, base,
                             lines[0] if lines else None, f"{r.runtime}, {r.raw['model']} {r.quant}", both=True))
        blocks.append((row.get("decode_tps", SHORT) or 0.0, lines))
    blocks.sort(key=lambda b: -b[0])
    fig = Fig("Tokens per second with a 1k-token prompt", desc="Decode and prefill speed of a file per model, Artlite's "
              "and FastFlowLM's")
    key(fig, fig.y + 26, [(("f0",), "Artlite"), (("f1",), "FastFlowLM"), (("t0", "t1"), "with a drafter")])
    bars = [b for _, lines in blocks for b in lines]
    panels = [Panel("decode", [("Decode", "h")]), Panel("prefill", [("Prefill", "h")], whole)]
    *_, fig.y = draw_bars(fig, bars, panels, x0=160, y=fig.y + 58, one_scale=False)
    fig.y += 2
    return fig


# ---- an image prompt's time to first token: a group per image, a panel per vision encoder

GLYPH = 40.0  # an image glyph's longest side in pixels: the largest image's (the others to the same scale)


def glyph(fig: Fig, x: float, y: float, w: float, h: float, rows: int, cols: int) -> None:
    """An image as its outline, cut into its slices."""
    fig.rect(x, y, w, h, "outline", 1.5)
    cuts = "".join(f"M{x + w * c / cols:.1f},{y:.1f}v{h:.1f}" for c in range(1, cols))
    cuts += "".join(f"M{x:.1f},{y + h * r / rows:.1f}h{w:.1f}" for r in range(1, rows))
    if cuts:
        fig.path(cuts, "cut")


def image_chart(data: Data, prompts: dict) -> Fig:
    encoders: dict[str, str] = prompts["encoders"]
    main = next(r for r in data.rows if any(e in r.raw.get("image_ttft_s", {}) for e in encoders))
    rows = [main, *(c for c in data.paired(main) if "image_ttft_s" in c.raw)]
    images = sorted(prompts["images"].items(), key=lambda im: (math.prod(im[1].get("slices", (1, 1))),
                                                               math.prod(im[1]["size"])))
    bars: list[Bar] = []
    for name, _ in images:
        first = len(bars)
        for r in rows:
            values = {e: t[name] for e in encoders if name in (t := r.raw["image_ttft_s"].get(e, {}))}
            bars.append(Bar([(r.label, "v" if r is main else "b")], r.color, values, rival=bars[first] if r is not main else None,
                            tip=f"{r.runtime}, {name}"))
    fig = Fig(prompts["title"], desc=prompts["about"])
    panels = [Panel(e, h, lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}") for e, h in encoders.items()]
    ys = draw_bars(fig, bars, panels, x0=GLYPH + 250, y=fig.y + (30 if any(encoders.values()) else 10), name_x=GLYPH + 126,
                   lower_better=True, gap=18)
    px = GLYPH / max(max(im["size"]) for _, im in images)
    for i, (_, im) in enumerate(images):
        (w, h), (sr, sc) = im["size"], im.get("slices", (1, 1))
        mid = (ys[i * len(rows)] + ys[(i + 1) * len(rows) - 1] + BAR_H) / 2
        glyph(fig, (GLYPH - w * px) / 2 + 0.5, mid - h * px / 2, w * px, h * px, sr, sc)
        fig.text(GLYPH + 14, mid - 2, im["label"], "t")
        fig.text(GLYPH + 14, mid + 12, f"{w} × {h}", "s")
    fig.y = ys[-1] + 6
    return fig


# ---- the NPU next to the iGPU and the CPU

DEVICES = {"NPU": "f0", "iGPU": "f2", "CPU": "strong"}


def bandwidth_chart(machines: list[dict]) -> Fig:
    npu, bus = machines[0]["reads"][0]["parts"][0][1], machines[0]["bus"]
    fig = Fig(f"{machines[0]['machine']}'s NPU reads {npu} GB/s, {npu / bus:.0%} of what the memory bus carries",
              desc="DRAM read rates of the NPU, the CPU and the iGPU against the bus's peak rate")
    name_w = 170
    scale = (WIDTH - name_w - 90) / max(m["bus"] for m in machines)
    y = fig.y + 20
    for m in machines:
        fig.text(0, y + 11, [(m["machine"], "t"), (f"  {m['bus']} GB/s bus", "s")], "t")
        y += 20
        for r in m["reads"]:
            fig.text(12, y + BAR_H - 3, r["name"], "b")
            fig.rect(name_w, y, m["bus"] * scale, BAR_H, "still", 4)
            x = float(name_w)
            for j, (device, v) in enumerate(r["parts"]):
                w, tip = v * scale, f"{m['machine']}, {r['name']}: {device} {v} GB/s"
                if j + 1 == len(r["parts"]):
                    bar(fig, x, y, w, BAR_H, DEVICES[device], tip)
                else:
                    fig.rect(x, y, w - 1.5, BAR_H, DEVICES[device], 0, tip)
                x += w
            fig.text(name_w + m["bus"] * scale + 8, y + BAR_H - 3, " + ".join(f"{v:g}" for _, v in r["parts"]), "v")
            y += BAR_H + 6
        y += 8
    fig.y = y - 6
    return fig


def device_chart(workloads: list[dict]) -> Fig:
    """Per workload how many times faster the faster device is, on its side, and how many times less energy the NPU
    takes: one scale."""
    fig = Fig("The iGPU writes text faster; the NPU reads prompts faster, on a third of the energy",
              desc="Speed and energy of the NPU against the iGPU per workload, on Strix Halo")
    name_w, label_w = 270, 74
    pairs = [((n / g) if "speed" in w else (g / n), w["energy"][1] / w["energy"][0])
             for w in workloads for n, g in [w.get("speed") or w["time"]]]
    left, right, less = max(1 / s for s, _ in pairs), max(s for s, _ in pairs), max(e for _, e in pairs)
    scale = (WIDTH - name_w - 3 * label_w) / (left + right + less)
    zero, zero2 = name_w + label_w + left * scale, WIDTH - label_w - less * scale
    y = fig.y + 28
    fig.text(zero - 8, y, "iGPU faster", "h", "end")
    fig.text(zero + 8, y, "NPU faster", "h")
    fig.text(zero2, y, "NPU takes less energy", "h")
    y += 12
    top = y
    for w, (s, e) in zip(workloads, pairs, strict=True):
        fig.text(0, y + BAR_H - 3, [(w["work"], "v"), (f"  {w['model']}", "s")], "v", w=name_w)
        n = max(s, 1 / s) * scale
        tip = f"{w['work']}, {w['model']}: {s:.2f}"
        if s >= 1:
            bar(fig, zero, y, n, BAR_H, DEVICES["NPU"], tip)
            fig.text(zero + n + 6, y + BAR_H - 3, times(s), "v")
        else:
            r = min(4.0, n)
            fig.path(f"M{zero:.1f},{y:.1f}h{r - n:.1f}a{r:g},{r:g} 0 0 0 {-r:g},{r:g}v{BAR_H - 2 * r:.1f}a{r:g},{r:g} 0 0 0 "
                     f"{r:g},{r:g}h{n - r:.1f}z", DEVICES["iGPU"], tip)
            fig.text(zero - n - 6, y + BAR_H - 3, times(1 / s), "v", "end")
        bar(fig, zero2, y, e * scale, BAR_H, DEVICES["NPU"], f"{tip}, energy {e:.2f}")
        fig.text(zero2 + e * scale + 6, y + BAR_H - 3, times(e), "v")
        y += BAR_H + NEXT
    for z in (zero, zero2):
        fig.path(f"M{z:.1f},{top - 2}V{y - NEXT + 2}", "axis")
    fig.y = y - 2
    return fig


def main() -> None:
    data = load()
    devices = json.loads((DATA / "devices.json").read_text())
    figures: dict[str, Callable[[], Fig]] = {"overview": lambda: overview(data)}
    figures |= {slug(g): (lambda g=g: model_chart(data, g)) for g in data.groups}
    figures |= {p["chart"]: (lambda p=p: image_chart(data, p)) for p in data.image_prompts}
    figures["bandwidth"] = lambda: bandwidth_chart(devices["bandwidth"])
    figures["npu-vs-igpu"] = lambda: device_chart(devices["workloads"])
    for old in CHARTS.glob("*.svg"):
        if old.stem.removesuffix("-dark") not in figures:
            old.unlink()
    pages = "".join(p.read_text() for p in (DOCS.parent / "README.md", *DOCS.rglob("*.md")))
    for name, draw in figures.items():
        draw().save(f"charts/{name}")
        if f"charts/{name}.svg" not in pages:
            print(f"charts: no page shows images/charts/{name}.svg", file=sys.stderr)


if __name__ == "__main__":
    main()
