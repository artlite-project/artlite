"""The README's "How it works" figure and docs/design.md's: docs/images/design/<name>.svg and <name>-dark.svg.

    python docs/design_diagrams.py
"""

from __future__ import annotations

from figkit import WIDTH, Fig, route

COLS = 8


def how_it_works() -> Fig:
    """The host's three paths into the NPU, and the weights' way through its one port to DRAM."""
    fig = Fig(desc="The host compiles each operator's design once and caches it, packs the model's weights into DRAM at "
              "every load, and patches a transaction for every step; the driver configures the array and runs the "
              "transactions; the NPU's eight columns stream the weights and the KV cache through one port to DRAM",
              height=400)
    fig.panel(0, 0, 520, 290, "Host")
    fig.panel(590, 0, 290, 290, "NPU")
    fig.rect(0, 328, WIDTH, 72, "panel", 10)
    fig.text(14, 368, "DRAM", "h")

    # the host's lanes
    x = [14, 115, 216, 317]
    w, h = 83, 40
    for y, name, when in ((54, "Build", "once"), (140, "Run", "every step"), (226, "Load", "at start")):
        fig.text(14, y, [(name, "t"), (f"  {when}", "s")], "t")
    for i, (a, b) in enumerate((("operator", ""), ("C++ kernel", "array design"), ("Peano", "array builder"), ("design", "cached"))):
        fig.card(x[i], 64, w, h, a, b, "code" if i == 3 else "", tcls="v" if b and i < 3 else "t", scls="v" if i < 3 else "s")
        fig.arrow("code" if i == 3 else "ctl", (x[i] + w, 84), (x[i] + w + 18, 84))
    fig.card(14, 150, 184, h, "artlite-cli, artlite-server")
    fig.arrow("ctl", (198, 170), (216, 170))
    fig.card(216, 150, 184, h, "transaction")
    fig.arrow("ctl", (400, 170), (418, 170))
    fig.card(418, 64, 88, 126, "driver")
    fig.card(14, 236, 184, h, "GGUF file")

    # the array: a shim tile, a memory tile and four cores per column
    tile, pitch, ax = 20, 25, 606
    cx = [ax + c * pitch + tile / 2 for c in range(COLS)]
    mid = (cx[3] + cx[4]) / 2
    for c in cx:
        fig.wire("wts", (c, 180), (c, 50))
    for ys, cls, name in (((38, 62, 86, 110), "core", "cores"), ((135,), "mem", "memory"), ((160,), "mem", "DMA")):
        for y in ys:
            for c in cx:
                fig.rect(c - tile / 2, y, tile, tile, cls, 4)
        fig.text(ax + COLS * pitch + 6, (ys[0] + ys[-1] + tile) / 2 + 4, name, "s")
    for c in cx:
        fig.arrow("wts", (mid, 246), (mid, 212), (c, 212), (c, 182))
    fig.rect(mid - 50, 244, 100, 26, "port wts", 5)
    fig.text(mid, 261, "57 GB/s", "vb", "middle")

    fig.arrow("code", (506, 84), (602, 84))
    fig.label(555, 76, "configures")
    fig.arrow("ctl", (506, 170), (602, 170))
    fig.label(555, 162, "runs")

    # DRAM
    fig.card(66, 340, mid - 70, 48, "weights", kind="wts")
    fig.card(mid + 4, 340, 866 - mid - 4, 48, "KV cache", kind="data")
    fig.arrow("wts", (106, 276), (106, 338))
    fig.label(116, 313, "packs", "start")
    fig.path(f"M{mid - 25:g},340V270", "stream wts")
    fig.arrow("data", (mid + 18, 340), (mid + 18, 272))
    fig.arrow("data", (mid + 34, 270), (mid + 34, 338))
    return fig


def architecture() -> Fig:
    """The layers from the commands to the hardware, a layer using those under it; dashed: not Artlite's."""
    fig = Fig(desc="Artlite's layers from top to bottom: the commands; the models; the subsystems they share; the overlay runtime "
              "and the operator framework, which builds with Artlite's array builder and Peano; the Python API; its C++ "
              "extension, beside which a C++ application uses the same C++ library; the library; its shim over the amdxdna "
              "driver, or over XRT, which runs on the amdxdna driver on Linux and on the MCDM driver on Windows; the NPU")
    x0, x1, gap, h, pitch = 104, WIDTH - 8, 8, 36, 44
    half, most = (x0 + x1) / 2, x0 + (x1 - x0) * 0.72
    rows: list[tuple[str, list[list[tuple[str, float]]]]] = [  # a band's rows of (name, share of the width)
        ("Python", [
            [("artlite-cli", 1), ("artlite-server", 1), ("artlite-bench", 1)],
            [("models", 1)],
            [("decode", 1), ("prefill", 1), ("moe", 1), ("vision", 1), ("dit", 1), ("gemm", 1), ("formats", 1)],
            [("overlay", 1), ("operators", 1)],
            [("artlite: Device, Tensor, Program", 0.48), ("iron, array", 0.24), ("Peano", 0.28)]]),
        ("C++", [
            [("artlite._native", 0.72), ("your C++ application", 0.28)],
            [("artlite: Kernel, Profiler", 1)],
            [("shim_xdna", 1), ("shim_xrt", 1)]]),
        ("System", [[("", 1), ("XRT", 1)], []]),
        ("Hardware", [[("NPU", 1)]]),
    ]
    y = 0.0
    for band, lines in rows:
        fig.rect(0, y, WIDTH, len(lines) * pitch + 8, "panel", 10)
        fig.text(14, y + (len(lines) * pitch + 8) / 2 + 4, band, "h")
        y += 8
        if band == "System":  # the drivers: amdxdna's under shim_xdna and XRT, the Windows one under XRT
            low, foot = y + pitch, y + pitch + h
            fig.path(route(((x0 + 40, y), (half - gap / 2, y), (half - gap / 2, low), (most - gap / 2, low), (most - gap / 2, foot),
                            (x0, foot), (x0, y), (x0 + 40, y)), 6) + "z", "card")
            fig.text((x0 + half) / 2, (y + foot) / 2 + 4, "amdxdna driver", "t", "middle")
            fig.rect(most + gap / 2, low, x1 - most - gap / 2, h, "free", 6)
            fig.text((most + x1) / 2, low + h / 2 + 4, "MCDM driver", "s", "middle")
        for cells in lines:
            x = float(x0)
            for s, share in cells:
                w = (x1 - x0 + gap) * share / sum(c[1] for c in cells) - gap
                outside = s in ("Peano", "your C++ application", "XRT")
                if s:
                    fig.rect(x, y, w, h, "free" if outside else "card", 6)
                    fig.text(x + w / 2, y + h / 2 + 4, s, "s" if outside else "t", "middle", w=w - 8)
                x += w + gap
            y += pitch
        y += 8
    fig.y = y - 8
    return fig


def compilation() -> Fig:
    """An operator's two sources, compiled side by side and joined by the link."""
    fig = Fig(desc="An operator renders kernel.cc, which Peano compiles to kernel.o, and design.json, which the array builder "
              "lowers meanwhile; the builder links both into main.pdi and insts.bin, or a fused program's designs into one ELF", height=182)
    w, h = 118, 40
    x = [1, 178, 380, 566, 761]
    top, mid, low = 36, 87, 138  # the rows' middles
    fig.card(x[0], mid - 20, w, h, "operator")
    fig.card(x[1], top - 20, w, h, "kernel.cc", tcls="m")
    fig.card(x[1], low - 20, w, h, "design.json", tcls="m")
    fig.card(x[2], top - 20, w, h, "kernel.o", kind="code", tcls="m")
    fig.card(x[3], mid - 20, w, h, "array builder")
    fig.card(x[4], top - 25, w, 50, "main.pdi", "insts.bin", kind="code", tcls="m", scls="m")
    fig.card(x[4], low - 20, w, h, "ELF", kind="code")
    for y in (top, low):
        fig.arrow("ctl", (x[0] + w, mid), (148, mid), (148, y), (x[1], y))
        fig.arrow("code", (x[3] + w, mid), (722, mid), (722, y), (x[4], y))
    fig.arrow("ctl", (x[1] + w, top), (x[2], top))
    fig.label((x[1] + w + x[2]) / 2, top - 8, "Peano")
    link = x[3] + w / 2
    fig.arrow("ctl", (x[2] + w, top), (link, top), (link, mid - 22))
    fig.arrow("ctl", (x[1] + w, low), (link, low), (link, mid + 22))
    fig.text(x[4] + w / 2, top + 40, "one design", "s", "middle")
    fig.text(x[4] + w / 2, low + 35, "a fused program", "s", "middle")
    return fig


def main() -> None:
    for draw in (how_it_works, architecture, compilation):
        draw().save(f"design/{draw.__name__.replace('_', '-')}")


if __name__ == "__main__":
    main()
