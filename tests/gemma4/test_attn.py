"""Host side of the Gemma decode overlay's attention (``models/gemma4/attn.py``): the sub-steps (the KV caches:
decode/test_kv.py). No NPU."""

import pytest

from artlite.decode.attn import Attn, U
from artlite.decode.vring import substeps


@pytest.mark.parametrize(("pg", "r"), [(16, 4), (16, 2)])
@pytest.mark.parametrize("S", [1, 2, 3, 4])
def test_substeps(pg: int, r: int, S: int) -> None:
    """The sub-steps cover the slots in order, each within one unit of pg positions (a cache group) and of r slots
    at most, at most U of them."""
    for p in range(2 * pg):
        subs = substeps(p, S, pg, r)
        assert [a for a0, n in subs for a in range(a0, a0 + n)] == list(range(S)) and len(subs) <= U
        assert all(1 <= n <= r and (p + a) // pg == (p + a + n - 1) // pg for a, n in subs)


@pytest.mark.parametrize("kp", [1, 2])
def test_span(kp: int) -> None:
    """Gemma's sub-steps (two head dims) stay within a pair of records in groups of 32 positions too; a design of one
    head dim's within a group."""
    gemma = Attn(hds=(256, 512), rot=(128, 64), chain=4, heads=4, kp=kp, qk_norm=True, v_norm=True, a_bytes=9216)
    assert gemma.pg == {256: 32, 512: 16} and [gemma.span(hd) for hd in gemma.hds] == [16, 16]
    one = Attn(hds=(256,), rot=(128,), chain=4, heads=4, kp=kp, qk_norm=True, v_norm=True, a_bytes=9216)
    assert one.span(256) == one.pg[256] == 32
