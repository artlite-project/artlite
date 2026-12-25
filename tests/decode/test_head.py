"""The LM head's rows on the host (``artlite.decode.head``, no NPU)."""

import numpy as np
import pytest

from artlite.decode.head import LogitsOrder


@pytest.mark.parametrize("scattered", [False, True])
def test_logits_order(scattered: bool) -> None:
    """The logits in id order, copied by runs or (short runs) gathered: x[:, order] for steps of 1 and 4 slots."""
    rng = np.random.default_rng(0)
    n = 4096
    order = rng.permutation(n + 512)[:n] if scattered else np.roll(np.arange(n), 1024) + 512
    to_ids = LogitsOrder(order, 4)
    assert (to_ids._order is not None) == scattered
    for S in (1, 4):
        x = rng.integers(0, 1 << 16, (S, n + 512), dtype=np.uint16)
        assert np.array_equal(to_ids(x), x[:, order])
