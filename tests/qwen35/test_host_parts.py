"""The qwen35 host side's parts that need no model or NPU: the lazy-commit cursor, the step records' tables, the drafters'
injection bookkeeping, the drafter prefill's protocol and the checks of its sizes, the files a DSpine drafter's design
takes."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from artlite import txn
from artlite.decode.dflash.core import MAX_CHUNK, MAX_PADDING, POS_PER_GROUP
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen_dspine_of, qwen_gguf, swift_gguf, unsloth_qwen_gguf
from artlite.prefill.dflash import DFlashPrefill
from artlite.prefill.drafter import DrafterPrefill
from models.dflash import DFlashDrafting, Injection
from models.qwen35 import conv_state
from models.qwen35.cursor import GdnCursor
from models.qwen35.qwen import app_image
from models.qwen35.steps import PanelTable, StatePanel, Step

from .. import skeletons


def test_cursor() -> None:
    """A cursor's blocks alternate between GSTATE's halves (three at 16 slots), a step's acceptance advances it (a step of
    two parts: from the conv objects of the part its accepted tokens end in), a copy assigned back restores every field, and
    reset makes a new one of as many halves, whose next step waits for no ``accept`` (the last one may have failed)."""
    cur = GdnCursor(gp=16, gh=1, gpos=19, committed=False)
    assert [cur.half(p) for p in (16, 23, 24, 31, 32, 40)] == [1, 1, 0, 0, 1, 0]
    cur.advance(5)  # (the step at 19 ends its block: past 24)
    assert (cur.kshift, cur.cshift, cur.gnext) == (8, 5, 24)
    cur.advance(2)
    assert (cur.kshift, cur.cshift, cur.gnext) == (0, 2, 21)
    fields = dataclasses.fields(cur)
    distinct = GdnCursor(**{f.name: (i + 1 if f.type is int else bool(i % 2)) for i, f in enumerate(fields)})
    saved = distinct.copy()
    cur.assign(distinct)
    assert cur == saved and cur is not distinct
    cur.committed = cur.accepted = False  # (a step of drafts that failed)
    cur.reset()
    assert cur == GdnCursor(nh=saved.nh) and cur.accepted
    cur = GdnCursor(nh=3, gpos=16, parts=2)
    assert [cur.half(p) for p in (0, 8, 16, 24)] == [0, 1, 2, 0]
    cur.advance(5)  # (in the first part: its histories in the other conv objects)
    assert (cur.gb, cur.gnext, cur.parts) == (1, 21, 1)
    cur.parts = 2
    cur.advance(11)  # (in the second part, at gpos + 8: its histories where the step's were)
    assert (cur.gb, cur.gpos, cur.gnext, cur.kshift) == (1, 24, 27, 0)


def test_panel_table() -> None:
    """A step's state panels as arrays, with the cache lines of the BD words that their patches write."""
    st = Step(4, ())
    for panel in (StatePanel(8, 100, 64, False), StatePanel(20, 200, 32, True), StatePanel(40, 300, 64, False)):
        st.panels.append(panel)
    t = PanelTable.of(st.panels.array())
    assert t.at.tolist() == [8, 20, 40] and t.offset.tolist() == [100, 200, 300]
    assert t.nbytes.tolist() == [64, 32, 64] and t.drain.tolist() == [False, True, False]
    assert t.lines.tolist() == sorted(set(((4 * np.array([8, 20, 40, 10, 22, 42])) & ~63).tolist()))


def test_conv_slot() -> None:
    """The conv state's bytes fit a column's GHDR slot of the models' channels; more do not."""
    conv_state.check_slot(1024)
    with pytest.raises(AssertionError):
        conv_state.check_slot(conv_state.HSLOT)


def test_injection() -> None:
    """A pending injection loses the sibling branch's rows with the carry (``drop_carry``); without a sibling's slots it is
    kept."""
    model = SimpleNamespace(carry=(7,))
    d = DFlashDrafting(model)
    d.inj = Injection(8, 5, 100, [0, 1, 2, 3, 6])
    d.drop_carry()
    assert d.inj == Injection(8, 4, 100, [0, 1, 2, 3])
    d.inj = Injection(8, 1, 100, [6])
    d.drop_carry()
    assert d.inj is None
    d.inj = Injection(8, 3, 100)
    d.drop_carry()
    assert d.inj == Injection(8, 3, 100)


class _Minimal(DrafterPrefill):
    def rows(self) -> dict[str, int]:
        return {}

    def buffers(self) -> dict[str, object]:
        return {}

    def external(self) -> set[str]:
        return set()

    def static(self, dev: object, ov: object) -> None:
        pass

    def end_items(self, T: int, tok: object, sl: object) -> list[tuple]:
        return []

    def seconds(self, Ss: float, **constants: float) -> float:
        return 0.0


def test_drafter_prefill_defaults() -> None:
    """A drafter that adds nothing at a chunk's start, at a layer's, in the parameters or around the chunk."""
    d = _Minimal()
    assert d.start_items(256, None) == [] and d.tap_items(0, 256, None) == [] and d.params(256, 0) == {}
    assert d.before(None, 0, 256) is None and d.after(None, 0, 200, 256) is None
    with pytest.raises(TypeError):
        DrafterPrefill()


def _dflash_prefill(sizes: tuple[int, ...]) -> DFlashPrefill:
    shape = SimpleNamespace(over=MAX_CHUNK // POS_PER_GROUP, max_chunk=MAX_CHUNK, max_padding=MAX_PADDING)
    p = object.__new__(DFlashPrefill)
    p.d, p.pf = SimpleNamespace(shape=shape), SimpleNamespace(sizes=sizes)
    return p


def test_dflash_prefill_sizes() -> None:
    """The prefill's sizes against the DFlash2 rings: the dense models' sizes pass, a chunk past the rings' room or a gap
    of more padding rows than the ring keeps out of its window does not."""
    from models.qwen35.prefill import SIZES

    _dflash_prefill(SIZES)._check_sizes()
    with pytest.raises(txn.HardwareLimitError, match="past the DFlash2 ring"):
        _dflash_prefill((*SIZES, 4096))._check_sizes()
    with pytest.raises(txn.HardwareLimitError, match="padding rows"):
        _dflash_prefill((256, 256 + MAX_PADDING + 32))._check_sizes()


def slots(path: str, drafter: str) -> int:
    """The slots of the image that the app lays out for a model file with a DSpine drafter."""
    gguf = GGUFFile(path)
    return app_image(gguf, QwenConfig.from_gguf(gguf), mtp=False, dflash=drafter, eight=False).slots_k


def test_dspine_files() -> None:
    """A DSpine drafter's design of 16 slots runs a plain file (Q4_K_M) and refuses one with gather tables, a layer of two
    gate and up formats or F32 matrices, naming them and the DFlash2 drafter that runs there."""
    plain = skeletons.path(qwen_gguf(size="3.8-27B"))
    drafter = qwen_dspine_of(plain)
    assert drafter is not None and slots(plain, drafter) == 16
    with pytest.raises(ValueError, match="gate and up tensors of two formats in a layer and .*IQ3_XXS tensors: use a "
                                         r"DFlash2 drafter \(-md .*DFlash2.*\.gguf\)"):
        slots(skeletons.path(unsloth_qwen_gguf()), drafter)
    with pytest.raises(ValueError, match="F32 matrices and IQ3_S, .*: use a DFlash2 drafter"):
        slots(skeletons.path(swift_gguf()), drafter)
