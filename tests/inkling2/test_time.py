"""Inkling 2's prefill time estimates (``models.inkling2.prefill``), on the file's header skeleton: no NPU."""

import pytest

from models.inkling2.prefill import TIME

from ..apps import unbuilt


def test_valid_seconds() -> None:
    """A chunk's estimate by its valid tokens is its terms' sum, and keeps nothing per valid tokens."""
    with unbuilt("inkling2-UD-Q4_K_XL") as b:
        pf = b.prefill
        for T, n in ((64, 16), (1536, 1030), (4096, 4096), (4096, 2100)):
            want = sum(c * TIME[name] for name, c in pf.chunk_terms(T, 1024, n).items())
            assert pf.valid_seconds(T, 1024, n) == pytest.approx(want, rel=1e-12), (T, n)
        kept = len(pf._est)
        for n in range(1, 2049):
            pf.valid_seconds(2048, 1024, n)
        assert len(pf._est) <= kept + 1
