"""``OverlayModel._open``: the order of the load stages (the prefill compiles in a thread while the overlay loads, then the
drafters, the prefill's buffers, the wait for the weights); ``prepare``: the hardware contexts, then the steps'
transactions, built now or handed over (each model's: ``_prepare_steps``); ``outputs``' norm. No NPU."""

import functools
from collections.abc import Callable
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from artlite.decode.model import build_ahead
from models.flint.flint import NpuFlint
from models.gemma4.gemma import NpuGemma
from models.inkling2.inkling import NpuInkling
from models.overlay_model import OverlayModel
from models.qwen35.qwen import NpuQwen
from models.spark.spark import NpuSpark


class _Overlay:
    SLOTS = 2
    weights = None  # (the image packs in ``load``)

    def __init__(self, log: list[str]):
        self.log = log
        self.dev = SimpleNamespace(open=lambda: log.append("open"))

    def load(self, *, also: dict[str, int]) -> None:
        self.log.append("load")

    def prepare(self, S: int, logits: bool = True, *, later: list[Callable[[], None]] | None = None) -> None:
        if later is None:
            self.log.append(f"build {S} {logits}")
        else:
            later.append(lambda: self.log.append(f"build {S} {logits}"))

    def ready(self) -> None:
        self.log.append("ready")


class _Model(OverlayModel):
    causal = generates = True
    position = 0

    def __init__(self, log: list[str], *, prefill: bool):
        self.overlay = _Overlay(log)
        self.prefill = SimpleNamespace(compile=lambda: self._compile(log), bind=lambda: log.append("bind"), own={},
                                       prepare=lambda p, n: log.append(f"chunks {p} {n}")) if prefill else None

    def _compile(self, log: list[str]) -> None:
        log.append("compile")

    def _load_drafters(self) -> None:
        self.overlay.log.append("drafters")


def test_open_order_with_prefill() -> None:
    log: list[str] = []
    _Model(log, prefill=True)._open()
    assert set(log[:2]) == {"compile", "load"}  # (concurrent: either first)
    assert log[2:] == ["drafters", "bind", "ready"]


def test_open_without_prefill() -> None:
    log: list[str] = []
    _Model(log, prefill=False)._open()
    assert log == ["load", "drafters", "ready"]


def test_prepare() -> None:
    log: list[str] = []
    model = _Model(log, prefill=True)
    builds = ["build 1 False", "build 1 True", "build 2 False", "build 2 True"]
    model.prepare(7)
    assert log == ["open", "chunks 0 7", *builds]
    log.clear()
    later: list[Callable[[], None]] = []
    model.prepare(7, later=later)
    assert log == ["open", "chunks 0 7"]
    for build in later:
        build()
    assert log[2:] == builds


@pytest.mark.parametrize("kind", ["causal", "generates"])
def test_readouts_prepare_no_steps(kind: str) -> None:
    """A non-causal model and a readout model (no LM head): none of their steps is built ahead."""
    log: list[str] = []
    model = _Model(log, prefill=True)
    setattr(model, kind, False)
    model.prepare(7)
    assert log == ["open", "chunks 0 7"]


class _Steps:
    """A model's overlay or a drafter's: ``made``: what it built."""
    SLOTS, sequences = 4, 2
    layers = (0, 1)

    def __init__(self, name: str, made: list[tuple]):
        self.name, self.made = name, made
        self.dev = SimpleNamespace(open=lambda: None)

    def _ahead(self, later: list[Callable[[], None]] | None, *what: object) -> None:
        build_ahead(functools.partial(self.made.append, (self.name, *what)), later)

    def prepare(self, S: int, logits: bool = True, start: int | None = None, *, position: int = 0,
                later: list[Callable[[], None]] | None = None) -> None:
        self._ahead(later, S, logits, start, position)

    def prepare_joint(self, later: list[Callable[[], None]] | None = None) -> None:
        self._ahead(later, "joint")

    def prepare_round(self, S: int) -> None:
        self._ahead(None, "round", S)


@pytest.mark.parametrize("cls, drafter", [(NpuQwen, "dflash"), (NpuQwen, "drafter"), (NpuFlint, "dflash"),
                                          (NpuInkling, "dspark"), (NpuSpark, "dspark"), (NpuGemma, None)])
def test_models_leave_their_builds(cls: type[OverlayModel], drafter: str | None) -> None:
    """A model with a drafter hands over every build of ``prepare``, its drafter's and those that sequences share too (a
    server is ready before them): the ones it runs itself without ``later``, for the positions after the prompt."""
    made: list[tuple] = []
    model = object.__new__(cls)
    vars(model).update({"overlay": _Steps("model", made), "prefill": SimpleNamespace(layers=(0, 1)), "dflash": None,
                        "drafter": None, "dspark": None} | ({drafter: _Steps(drafter, made)} if drafter else {}))
    with mock.patch.object(cls, "_follows", True):
        model._prepare_steps(100, None)
        want = made.copy()
        made.clear()
        later: list[Callable[[], None]] = []
        model._prepare_steps(100, later)
    assert not made and {name for name, *_ in want} == {"model"} | ({drafter} if drafter else set())
    for build in later:
        build()
    assert made == want
    if cls is NpuGemma:  # (a prompt's last token: a step from the prefill's last layer)
        assert ("model", 1, True, 1, 0) in want
    if cls is NpuQwen:  # (the steps differ by position)
        assert ("model", "joint") in want
        assert {x[-1] for x in want if x[0] in ("model", "drafter") and len(x) == 5} == {100}


def test_output_norm() -> None:
    """``outputs``' rows go through the output norm; those of a model whose head mixer norms them (``_w_out`` None:
    Qwen4) stay as they are."""
    model = object.__new__(OverlayModel)
    model.cfg = SimpleNamespace(rms_norm_eps=0.0)
    rows, w = np.array([[3.0, 4.0], [0.5, -0.5]], np.float32), np.array([2.0, 1.0], np.float32)
    model._w_out = w
    want = rows * w / np.sqrt((rows * rows).mean(-1, keepdims=True))
    assert np.allclose(model._normed(rows.copy()), want)
    model._w_out = None
    assert np.array_equal(model._normed(rows.copy()), rows)
