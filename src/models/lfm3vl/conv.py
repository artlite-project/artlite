"""The depthwise 3 x 3 conv's inputs (``artlite.vision.ops.DwConv``) on the window layout (``artlite.vision.windows``):
a patch's neighbour (dy, dx) is patch (py + dy, px + dx) of its window's neighbour (cy, cx) = ((py + dy) >> 1,
(px + dx) >> 1), class ((py + dy) & 1, (px + dx) & 1): a half's taps read per class a strip of 10 windows from the
half's first - 1 (cy 0), and classes 2, 3 the strip one window row above, 0, 1 the one below (gw windows away: those
fills' shim addresses are set per image size, ``conv_shift``). A gated input g lives in DDR as [window][class
4][channels] bf16 (``conv_ddr_bytes``: ``MARGIN`` windows before the first and after the last, which the strips of an
image up to ``GW_MAX`` windows wide read past its rows: masked); its edge masks per (band, column, half, class, tap)
are the image's (``dw_masks``).
"""

import numpy as np

from artlite.operators.design import COLS
from artlite.vision.windows import WIN

GW_MAX = 1024  # (an image's windows per row at most: 4096 merged tokens at transformers' aspect bound of 200)
MARGIN = GW_MAX + 2  # (windows of the conv input's margins)
CONV_C = 1280  # (the gated conv input's channels: LFM3-VL's width)


def windows_of(nb: int, b: int, c: int, p: int) -> np.ndarray:
    """The windows of band b, column c, half p (8, raster order)."""
    return ((p * nb + b) * COLS + c) * 8 + np.arange(8)


def dw_masks(gh: int, gw: int, nb: int, b: int, two: bool = False) -> np.ndarray:
    """Band b's depthwise conv masks: per column [row 4][half 2][class 4][tap 9][2] uint32 (the 4 core rows' copies;
    per tap of class q = (py, px) the lanes 8 j + c of its half's windows j whose neighbour patch is inside the image:
    bits 0..31 windows 0..3, the second word 4..7). two: each image takes a half (``Layout.two``), with the masks of
    its own windows."""
    out = np.zeros((COLS, 4, 2, 4, 9, 2), np.uint32)
    ph, pw = 2 * gh, 2 * gw
    for c in range(COLS):
        for p in range(2):
            w = (b * COLS + c) * 8 + np.arange(8) if two else windows_of(nb, b, c, p)
            wy, wx = np.divmod(w, gw)
            real = w < gh * gw
            for q in range(4):
                py, px = divmod(q, 2)
                for t in range(9):
                    dy, dx = t // 3 - 1, t % 3 - 1
                    y, x = 2 * wy + py + dy, 2 * wx + px + dx
                    ok = real & (y >= 0) & (y < ph) & (x >= 0) & (x < pw)
                    bits = [sum(0xFF << (8 * (j % 4)) for j in range(4 * h, 4 * h + 4) if ok[j]) for h in range(2)]
                    out[c, :, p, q, t] = bits
    return out


def conv_ddr_bytes(nb: int) -> int:
    """Bytes of a level's gated conv input in DDR: [window][class 4][channels] bf16 of nb bands' windows, ``MARGIN``
    windows before and after (window w at ``conv_window(w)``)."""
    return (nb * WIN + 2 * MARGIN) * 4 * CONV_C * 2


def conv_window(w: int) -> int:
    """The byte offset of window w in the conv input's DDR image."""
    return (MARGIN + w) * 4 * CONV_C * 2


def conv_strip(nb: int, b: int, c: int, p: int, part: str, k: int) -> int:
    """The byte offset in the conv input's DDR image of a strip (``ops.DwConv.strip_fill``'s first window, class and
    block) of band b, column c, half p, at gw = 0: "up" / "down" move by -gw / +gw windows per image (``conv_shift``)."""
    w0 = int(windows_of(nb, b, c, p)[0]) - 1
    q0 = 2 if part == "up" else 0
    return conv_window(w0) + q0 * CONV_C * 2 + k * 160


def conv_shift(part: str, gw: int) -> int:
    """The bytes a strip fill of ``part`` moves for an image gw windows wide."""
    assert gw <= GW_MAX, gw
    return {"mid": 0, "up": -gw, "down": gw}[part] * 4 * CONV_C * 2
