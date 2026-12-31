"""The transactions of the decode overlays' steps (``ModelOverlay.keys``, ``prepare``) and what a checkpoint keeps, on
the fake device (``txn_dump.fake_npu``) from the model files' skeletons: no model files, no compile, no NPU."""

import dataclasses
import types
from collections.abc import Callable
from unittest import mock

import numpy as np
import pytest

from artlite import planning
from artlite.decode.attn256_steps import pass_subs
from artlite.decode.model import StepKey
from artlite.overlay import Transaction

from ..apps import AppBuild, unbuilt
from ..txn_dump import fake_npu

# host only: nothing for the background compilation's planning run to see (it would run the steps again)
pytestmark = pytest.mark.skipif(planning.planning_active(), reason="host only")


def _steps(b: AppBuild, drafter: bool) -> tuple[object, Callable[..., None]]:
    """The app's overlay or its MTP block's, and a step of it: (S, p, **keywords)."""
    ov, rng = b.overlay, np.random.default_rng(0)
    x, name = rng.standard_normal((16, ov.H)).astype(np.float32), type(ov).__name__
    if drafter:
        mtp = b.prefill.dp.d
        mtp.load()
        h = rng.standard_normal((16, mtp.h_width)).astype(np.float32)
        return mtp, lambda S, p, **kw: mtp.step(x[:S], h[:S], p, **kw)
    if name == "GemmaOverlay":
        rows = rng.standard_normal((16, len(ov.layers), ov.cfg.per_layer_dim)).astype(np.float32)
        return ov, lambda S, p, **kw: ov.step(x[:S], rows[:S], p, **kw)
    if name == "QwenOverlay":
        eng = ov.hc.eng if ov.hc is not None else None  # (Qwen4's Engram: the slots' gathered rows)
        rows = None if eng is None else rng.standard_normal((16, ov.image.region(eng, "ekv").K)).astype(np.float32)

        def step(S: int, p: int, branch: tuple[int, int] | None = None, **kw: object) -> None:
            ov.cur.gnext, ov.cur.committed, ov.cur.accepted = p, True, True  # (from any position)
            ov.step(x[:S], p, commit=branch is None, branch=branch, engram=None if rows is None else rows[:S], **kw)

        return ov, step
    return ov, lambda S, p, **kw: ov.step(x[:S], p, **kw)


@pytest.mark.parametrize("app", [
    "llama-1B-Q4_K_M", "gemma-E4B-Q4_0", "lfm3-Q4_K_M", "spark-4B-Q4_K_M", "flint-int4-dflash", "minicpm5-Q4_K_M",
    "gpt-oss-Q4_K_M", "inkling2-UD-Q4_K_M", "qwen-4B-Q4_K_M", "qwen-35B-A3B-Q4_K_M-mtp", "qwen3.6-35B-A3B-PARO",
    "qwen-3.8-27B-Q4_K_M-dflash", "qwen-3.8-27B-Q4_K_M-dspine", "qwen4-35B-A3B-UD-IQ4_XS", "qwen4-35B-A3B-UD-IQ4_XS-dflash"])
def test_keys(app: str) -> None:
    """``keys`` from a position on are the transactions its steps ask for, the next step's buffers aside: those of every
    position and slot count, of a branch where a step takes one; of the MTP block's steps too."""
    with fake_npu(digests=False) as attach, unbuilt(app) as b:
        attach(b.overlay.op)
        b.overlay.load()
        for drafter in (False, True)[:1 + (getattr(b.prefill, "dp", None) is not None)]:
            ov, step = _steps(b, drafter)
            asked: set[StepKey] = set()

            def transaction(key: StepKey, asked: set[StepKey] = asked) -> object:
                asked.add(key._replace(b=0))
                return types.SimpleNamespace(tr=None, S=key.S, b=key.b)

            patched, none = lambda *a, **kw: True, lambda *a, **kw: None
            with mock.patch.multiple(ov, create=True, _transaction=transaction, _set_position=patched, _set_parts=patched,
                                     _logits=none, ready=none), mock.patch.multiple(ov.dev, submit=none, wait=none):
                for S in range(1, ov.SLOTS + 1):
                    for at in ov.periods(0):
                        for p in range(at, at + 2 * ov.period):
                            step(S, p, logits=True)
                            if S == 8 and getattr(ov, "can_branch", False) and p % 8 < 4:
                                step(S, p, logits=True, branch=(p % 3, 2))
            ov._mode(None)
            assert asked == {k._replace(b=0) for S in range(1, ov.SLOTS + 1) for k in ov.keys(S)}


@pytest.mark.parametrize("app", ["gemma-E4B-Q4_0", "qwen-1B-Q4_K_M-np8", "qwen4-35B-A3B-UD-IQ4_XS"])
def test_prepare_later(app: str) -> None:
    """The builds that ``prepare`` hands over (``later``) make the transactions and the metadata it builds itself, whichever
    step ran before them (``VARIANT``), and leave that step's variant; each counts (``Transaction.made``)."""
    with fake_npu(digests=False) as attach, unbuilt(app) as b:
        ov = b.overlay
        attach(ov.op)
        ov.load()

        def prepare(later: list[Callable[[], None]] | None = None) -> None:
            ov.prepare(2, later=later)
            if ov.sequences > 1:
                ov.prepare_joint(later)
            if "ple" in ov.VARIANT:  # (Gemma's steps from the prefill's last layer)
                ov.prepare(1, start=ov.layers[-1], later=later)

        def made() -> tuple[dict, dict]:
            out = {k: ov._steps[k].tr.words.copy() for k in ov._steps}, dict(ov._meta_bytes)
            ov._steps.clear()
            ov._meta_bytes.clear()
            return out

        prepare()
        want, metas = made()
        assert len({k.variant for k in want}) > 1
        later: list[Callable[[], None]] = []
        prepare(later)
        assert len(later) == len(want) and not len(ov._steps)
        ran = tuple(not x if isinstance(x, bool) else x for x in ov._variant())
        for name, x in zip(ov.VARIANT, ran, strict=True):
            setattr(ov, name, x)
        count = Transaction.made
        for build in later:
            build()
        assert ov._variant() == ran and Transaction.made - count >= len(later)
        got, got_metas = made()
        assert got.keys() == want.keys() and got_metas.keys() == metas.keys()
        for k, words in want.items():
            np.testing.assert_array_equal(got[k], words, err_msg=repr(k))
        for k, w in metas.items():
            for x, y in zip(got_metas[k], w, strict=True):
                np.testing.assert_array_equal(x, y, err_msg=repr(k))


@pytest.mark.parametrize("app", [
    "qwen4-35B-A3B-UD-IQ4_XS-dflash", "qwen4-35B-A3B-UD-IQ4_XS-dflash-pool", "qwen-1B-Q4_K_M-np8",
    "qwen-3.8-27B-Q4_K_M-dspine", "qwen3.6-35B-A3B-PARO"])
def test_parts(app: str) -> None:
    """A step's transaction with the parts it shares with other steps copied (``QwenOverlay._part``) has the words and the
    records of the transfers issued: steps of 4 slots that end their block of positions and that do not, a step of one
    slot, steps of several sequences."""
    class Issued(dict):  # (every part issued, and kept)
        asked = 0

        def get(self, key: object, default: object = None) -> None:
            self.asked += 1

    with fake_npu(digests=False) as attach, unbuilt(app) as b:
        ov = b.overlay
        attach(ov.op)
        ov.load()
        ov._mode(None)
        keys = ov.keys(4)
        keys = keys[::max(1, len(keys) // 5)]
        assert {k.variant[1] for k in keys} == {False, True}
        keys += ov.keys(1)[:1]
        if ov.sequences > 1:  # (``prepare_joint``'s)
            keys += [ov._key(ov.SLOTS, True, pass_subs(n)) for n in (2, 3, ov.sequences)]

        def built(key: StepKey) -> tuple[np.ndarray, ...]:
            ov._steps.clear()
            st = ov._transaction(key)
            return (st.tr.words, st.panels.array(), st.chains.array(), st.ring.array(),
                    *(dataclasses.astuple(st.qsa) if st.qsa else ()))

        ov._pieces = first = Issued()
        issued = [built(k) for k in keys]
        assert len(first) < first.asked, "no part that two steps have"
        ov._pieces = dict(first)
        for k, want in zip(keys, issued, strict=True):
            for x, y in zip(built(k), want, strict=True):
                np.testing.assert_array_equal(x, y, err_msg=repr(k))
        assert len(ov._pieces) == len(first), "parts issued again"


@pytest.mark.parametrize("app", ["qwen-1B-Q4_K_M", "qwen-3.8-27B-Q4_K_M-dspine"])
def test_checkpoint_conv_objects(app: str) -> None:
    """A checkpoint keeps the conv objects that the next step reads: of a design of 16 slots, whichever of its two sets
    that is (``cursor``'s ``gb``: a round of two parts that kept tokens of its first part only moves it). A restore
    after another sequence puts them where the restored cursor reads them."""
    with fake_npu(digests=False) as attach, unbuilt(app) as b:
        ov = b.overlay
        attach(ov.op)
        ov.load()
        rng = np.random.default_rng(0)
        for gb in range(2 if ov.SLOTS == 16 else 1):
            ov.cur.gb = gb
            for name in ("GOBJ", "GOBJ2")[:1 + (ov.SLOTS == 16)]:
                v = ov.dev.view(name)
                v[:] = rng.integers(0, 256, v.size, np.uint8)
            live = ov.dev.view(ov.gobj_buf()).copy()
            snapshot = ov.snapshot(40)
            ov.reset()
            ov.restore(snapshot)
            assert ov.cur.gb == gb
            np.testing.assert_array_equal(ov.dev.view(ov.gobj_buf()), live)
