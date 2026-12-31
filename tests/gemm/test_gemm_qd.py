"""GemmQd's dequantizing core on the host: its kernels' sources at every tile count, its L1 placement (no NPU, no
compile)."""

import itertools

import pytest

from artlite.gemm.gemm_qd import REGION, place_around
from artlite.gemm.weight_stream import dq_source

from .test_dma import _op_planar

# planar formats' rows of a tile of 1024 columns
ROWS = {"Q2_K": 26, "Q3_K": 21, "Q4_0": 16, "Q4_1": 14, "Q5_0": 13, "Q5_1": 12, "Q5_K": 13, "Q6_K": 11, "NVFP4": 16, "MXFP4": 16, "IQ4_NL": 16, "IQ4_XS": 16,
        "IQ3_XXS": 23, "IQ3_S": 20, "IQ2_XXS": 24, "IQ2_XS": 24, "IQ2_S": 24, "IQ1_S": 32, "IQ1_M": 32}


@pytest.mark.parametrize("fmt", ROWS)
def test_sources_render(fmt: str) -> None:
    """The kernels of a pass of every tile count up to 96 rows, one tile included, render: a format whose rows are
    compacted has other windows and runs at each."""
    R = ROWS[fmt]
    for tiles in range(1, 96 // R + 1):
        op = _op_planar(fmt, R=R, S=9408 if fmt in ("Q2_K", "Q3_K") else 9280, kc=1024, M=192, K=2048, tiles=tiles,
                        blocks=((0, 2),), region_rt=2 * tiles)
        assert dq_source(op.geo, "gqd", dq_core=True), tiles


def _regions(lo: int, size: int) -> set[int]:
    return set(range(lo // REGION, (lo + size - 1) // REGION + 1))


@pytest.mark.parametrize("table,b,ws", [(2048, 9216, 4096), (4096, 9216, 6144), (4096, 13824, 2304)])
def test_place_around(table: int, b: int, ws: int) -> None:
    """A gather table's copies lie in two regions, neither the D objects'; no two buffers overlap."""
    D = ((0xC000, 0x1200), (0xD200, 0x1200))
    sizes = {"B": (2, b), "ws": (1, ws), "hb": (1, 64), "tab": (1, table), "tabb": (1, table)}
    out = place_around(tuple((k, n, size) for k, (n, size) in sizes.items()), D)
    assert out is not None and {k: len(v) for k, v in out.items()} == {k: n for k, (n, _) in sizes.items()}
    tab, tabb = _regions(out["tab"][0], table), _regions(out["tabb"][0], table)
    assert not tab & tabb and 3 not in tab | tabb
    spans = sorted([*D, *((lo, sizes[k][1]) for k, at in out.items() for lo in at)])
    assert spans[0][0] >= 0x800 and all(a + n <= c for (a, n), (c, _) in itertools.pairwise(spans))
    assert place_around((("B", 4, 16384),), D) is None  # (no room)
