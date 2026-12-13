"""The vision ops' host side (no NPU): the walks' literals, the checks that refuse a configuration that would hang or
read the wrong bytes, the roles."""

import numpy as np
import pytest

from artlite.txn import HardwareLimitError
from artlite.vision import design as D
from artlite.vision.ops import ConvSpec, Gemm, Out, WinAttention, mac_walks
from artlite.vision.ops import common as C
from artlite.vision.roles import ROLES, SPECS, Role
from artlite.vision.seq import RowOps


def test_walks() -> None:
    """The MAC's walks are the literal words ``core``'s kernels were written against."""
    assert mac_walks(64).tolist() == [1, 1152, 4, -3456, -2304, 0, 0, 1, -1152, 4, 0, -5760, 0, 0,
                                      1, 2560, 4, -2432, -1792, 0, 0]
    assert mac_walks(16).tolist() == [4, -1152, 0, 0, 0, 0, 0, 4, 0, 0, -5760, -5760, 0, 0, 4, 128, 0, 768, 768, 0, 0]
    assert C.PATS_4 == (1, -1152, 4, 0, -5760, 0, 0, 1, 2560, 4, -2432, -1792, 0, 0)


def test_b_objects() -> None:
    """A row's B objects are counted against its runs' bytes: a count off by one is refused."""
    RowOps(runs=[(0, D.Q), (D.Q, 3 * D.Q)], b_objects=4)
    with pytest.raises(HardwareLimitError, match="off by one"):
        RowOps(runs=[(0, D.Q), (D.Q, 3 * D.Q)], b_objects=3)


def test_roles() -> None:
    """A role is a ``Role`` or None; a mistyped one is refused where the op is built."""
    assert RowOps(runs=[], b_objects=0, role="gn").role is Role.GN
    with pytest.raises(ValueError):
        RowOps(runs=[], b_objects=0, role="gx")
    assert [r for r in ROLES if SPECS[r].clobbers_table] == [Role.C]


def test_memtile() -> None:
    """Tensors and walks past the memtile are refused with a message that names them."""
    Gemm(m=64, ntile=1, K=640, N=640, x=0x4000, y=0x20000)
    with pytest.raises(HardwareLimitError, match="output tensor"):
        Gemm(m=64, ntile=1, K=640, N=640, x=0x4000, y=D.HEAP - 1024)
    with pytest.raises(HardwareLimitError, match="residual"):
        Gemm(m=64, ntile=1, K=640, N=640, x=0x4000, y=0x20000, res=C.MEMTILE - 4096, out=Out.BF16)


def test_gemm_options() -> None:
    """Output kinds take their shapes only; an option another kind owns is refused."""
    base = {"m": 64, "ntile": 1, "K": 640, "N": 640, "x": 0x4000, "y": 0x20000}
    assert Gemm(**base, out="gelu").out is Out.GELU
    with pytest.raises(ValueError):
        Gemm(**base, out="gelu2")
    with pytest.raises(AssertionError, match="out rope: res required"):
        Gemm(**base, out="rope")
    with pytest.raises(AssertionError, match="no norm weights"):
        Gemm(**base, out="bf16", qkn=np.zeros(80, np.float32))
    with pytest.raises(AssertionError, match="act silu"):
        Gemm(**base, out="bf16", act="silu")


def test_conv() -> None:
    """A conv's tile geometry is checked against its GEMM; its tap words are packed once, per variant."""
    cv = ConvSpec(stride=1, R=1, Lg=4, zero=0x60000, rc=4, r0=1)
    g = Gemm(m=64, ntile=2, K=128, N=320, x=0x4000, y=0x20000, conv=cv)
    assert g.nkt == 18 and g.conv.tile_word(0, 2) == -0x55555556
    with pytest.raises(AssertionError, match="conv: m 16"):
        Gemm(m=16, ntile=1, K=128, N=320, x=0x4000, y=0x20000, conv=cv)
    with pytest.raises(AssertionError, match="rc: the tiles' rows"):
        Gemm(m=64, ntile=4, K=128, N=320, x=0x4000, y=0x20000, conv=cv)


def test_win_attention() -> None:
    """A window attention's KV heads' stride comes from its image's units: none is not a zero stride."""
    at = WinAttention(q=0, o=0, mask=0, kv=0, image_units=8)
    assert at.kv_head_bytes == WinAttention.kv_image(8) // 4 > 0
    with pytest.raises(ValueError, match="image"):
        WinAttention(q=0, o=0, mask=0, kv=0, image_units=0)


def _walk(addr: int, nbytes: int, dims: tuple | None, it: tuple | None, e: int) -> np.ndarray:
    """The byte addresses of a shim BD's words in its execution e (``txn.shim_bd``'s dims and iteration)."""
    w = np.arange(nbytes // 4)
    if dims is not None:
        n0, n1, s1, s2 = dims
        w = w % n0 + (w // n0) % n1 * s1 + w // (n0 * n1) * s2
    return addr + 4 * (w + (it[0] * (e % it[1]) if it else 0))


@pytest.mark.parametrize("nb, kv_heads", [(1, 0), (8, 0), (64, 0), (128, 0), (8, 4)])
def test_dense_slots(nb: int, kv_heads: int) -> None:
    """A dense attention's K / V^T slots ([group][head]) at 1 .. 128 bands (Qwen3-VL's 16384 tokens; LFM3-VL's 4 KV
    heads): each row streams its units' groups in order, a group's slots whole; the drains put each band's keys of
    every head at those slots (K at the slot, V^T a B slot after it); the op's shim BDs within their fields at any band
    count (a seq of the op, its rows and a band's drains)."""
    from artlite.operators.design import COLS
    from artlite.vision.seq import Seq
    from artlite.vision.vit import Keys, vit_level

    kv = 0x1_0000_0000
    lv = vit_level(nb)
    at = Keys("x", joint=True, dense=True, heads=16, kv_heads=kv_heads).attention(lv, kv=kv)
    slot = lambda g, head: kv + (g * at.heads + head) * at.sb
    for i, (r, ro) in enumerate(at.row_ops(0).items()):
        for run in ro.runs[1:]:
            got = np.concatenate([_walk(run[0], run[1] // run[3][1], run[2], run[3], e) for e in range(run[3][1])])
            want = np.concatenate([slot(g, at.hpr * i + u) + np.arange(0, at.sb, 4) for u in range(at.hpr)
                                   for g in range(at.ng)])
            assert np.array_equal(got, want), (nb, r)
    H = at.kvh
    for band in range(nb):
        for c in range(COLS):
            g = (band * COLS + c) * at.kpi // at.gk
            k, v = at.kv_drains(0, 0, c, part="k", band=band), at.kv_drains(0, 0, c, part="v", band=band)
            for part, co, base in (("k", k, 0), ("v", v, D.Q)):
                for t in co.drains:
                    addr, nbytes, dims, it = t.ddr
                    img = co.drains.index(t) // (at.heads // H)
                    rep = co.drains.index(t) % (at.heads // H)
                    for e in range(H):
                        w = _walk(addr, nbytes, dims, it, e)
                        s0 = slot(g + img * at.ngi, rep * H + e) + base
                        assert s0 <= w.min() and w.max() < s0 + D.Q, (nb, band, c, part)
    s = Seq(nop=kv, pages={r: kv for r in Role})
    for part in ("k", "v"):  # (the layers' ops: K's drains, V^T's in another)
        s.op({c: at.kv_drains(0, 0x4000, c, part=part, band=nb - 1) for c in range(COLS)}, {})
    s.op({}, at.row_ops(kv))
    s.finish()
