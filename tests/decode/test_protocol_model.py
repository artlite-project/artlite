"""The decode overlays' host protocol (``protocol_model``): every app's decode overlay (``apps.py``, built from its model
files' skeletons: no model files, no compile, no NPU) runs steps of S = 1 .. SLOTS slots on the fake device
(``txn_dump.fake_npu``), each followed by its drafter's (an MTP block's rows, a block drafter's injection and block, a
DSpark drafter's round), and every dispatch's transaction is checked: per column the X and A objects the host pushes against
the counts of the main core and of each model core, as the designs render them (``decode.counts``). The MoE models' designs
also on an expert pool (``POOLED``: the steps whose routings wait for the host, ``artlite.moe.mailbox``).

``test_attention_steps``: the attention core's own steps (which ``model_cores`` leave out), at positions around the bounds
of the records and groups: what it takes of the caches and emits, against the host's ranges and D tasks."""

import contextlib
import multiprocessing
import os
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

import numpy as np
import pytest

from artlite import planning, portable
from artlite.decode import attn, vring
from artlite.decode import protocol as P
from artlite.decode.kv import Records
from artlite.decode.step import Part
from artlite.gguf_model import GGUFFile
from artlite.model_config import minicpm5_gguf
from models.minicpm5.overlay import MiniCPM5Overlay

from .. import apps, skeletons
from ..apps import APPS
from ..txn_dump import fake_npu
from .protocol_model import Memory, Streams, check, checked, stream_tasks

# host only: nothing for the background compilation's planning run to see (it would run the steps again)
pytestmark = pytest.mark.skipif(planning.planning_active(), reason="host only")

# (apps also on an expert pool of 128 slots a layer, "-pool": the designs of 4 and 8 slots, an MTP block's steps)
POOLED = ["qwen-35B-A3B-Q4_K_M-mtp", "qwen4-35B-A3B-UD-IQ4_XS", "qwen4-35B-A3B-UD-IQ4_XS-dflash"]
DECODE = [app for app, (path, _) in APPS.items() if path] + [f"{app}-pool" for app in POOLED]


@contextlib.contextmanager
def _pooled() -> Iterator[None]:
    """Within: every ``QwenImage`` holds an expert pool, and its steps are submitted without the host's answers."""
    from artlite.moe.mailbox import Mailbox
    from models.qwen35.image import QwenImage

    init = QwenImage.__init__
    with mock.patch.object(QwenImage, "__init__", lambda self, *a, **kw: init(self, *a, **kw | {"pool": 128})), \
            mock.patch.object(Mailbox, "_run", lambda self, tr: self.dev.submit(tr) or True):
        yield


def _unbuilt(designs: list[object], prefill: object, overlay: object) -> apps.AppBuild:
    """(``apps._built`` without the compile: the fake device runs no program)"""
    return apps.AppBuild(designs, prefill, overlay, [])


def _model_step(ov: object, rng: np.random.Generator) -> Callable[[int, int], None]:
    """A committing step of S slots at p of the app's model, as its overlay takes it."""
    def x(S: int) -> np.ndarray:
        return rng.standard_normal((S, ov.H)).astype(np.float32)

    name = type(ov).__name__
    if name == "GemmaOverlay":
        d = getattr(ov.cfg, "per_layer_dim", 0)
        return lambda S, p: ov.step(x(S), rng.standard_normal((S, len(ov.layers), d)).astype(np.float32) if d else None,
                                    p, logits=True)
    if name == "QwenOverlay":
        eng = ov.hc.eng if ov.hc is not None else None  # (Qwen4's Engram: the slots' gathered rows)
        width = ov.image.region(eng, "ekv").K if eng is not None else 0

        def step(S: int, p: int) -> None:
            e = rng.standard_normal((S, width)).astype(np.float32) if eng is not None else None
            ov.step(x(S), p, logits=True, commit=True, engram=e)
            ov.accept(ov.last_s)  # (a committing step's slots, all of them: S > 8 of 16 run as 16)

        return step
    return lambda S, p: ov.step(x(S), p, logits=True)


def _drafter(b: apps.AppBuild, attach: Callable[[object], object]) -> tuple[Callable[[int, int], None] | None, object]:
    """The app's drafter loaded on the fake device: its step after a model's step of S slots at p (None: no drafter;
    its positions follow the model's from 0, as the apps run it) and its design's operator."""
    ov, pf, rng = b.overlay, b.prefill, np.random.default_rng(1)

    def x(n: int) -> np.ndarray:
        return rng.standard_normal((n, ov.H)).astype(np.float32)

    if getattr(pf, "dp", None) is not None:  # (an MTP block: on the model's design)
        mtp = pf.dp.d
        mtp.load()
        return (lambda S, p: mtp.step(x(S), rng.standard_normal((S, mtp.h_width)).astype(np.float32), p,
                                      logits=True)), ov.op
    if getattr(pf, "fp", None) is not None:  # (a block drafter: DFlash2's, DSpine's)
        d = pf.fp.d
        attach(d.op)
        d.load()
        n, spine = d.shape.slots, d.shape.spine
        return (lambda S, p: d.step(S, S, p, x(n), p + S, **({"anchor": 7} if spine else {}))), d.op
    ds = getattr(pf, "ds", None)
    if ds is None:
        return None, ov.op
    if ds.op is not ov.op:
        attach(ds.op)
    ds.load()
    if hasattr(ds, "round"):  # (Inkling 2's: the step's taps, then the block)
        return (lambda S, p: ds.round(rng.standard_normal((S, ds.alpha.shape[1], ov.H)).astype(np.float32), p,
                                      x(1)[0])), ds.op
    return (lambda S, p: ds.run(S, p, x(ds.B), p + S)), ds.op


def _check(app: str) -> list[Exception]:
    """The app's steps checked: the errors."""
    path, build = APPS[app.removesuffix("-pool")]
    log: list[Exception] = []
    with fake_npu(digests=False) as attach, mock.patch.object(apps, "_built", _unbuilt), \
            _pooled() if app.endswith("-pool") else contextlib.nullcontext():
        b = build(skeletons.path(path))
        ov = b.overlay
        attach(ov.op)
        ov.load()
        assert (ov.mailbox is not None) == app.endswith("-pool")
        step = _model_step(ov, np.random.default_rng(0))
        draft, dop = _drafter(b, attach)
        with contextlib.ExitStack() as stack:
            for op in {id(o): o for o in (ov.op, dop)}.values():
                stack.enter_context(checked(op, log))
            p = 0
            for S in range(1, ov.step_slots + 1):  # (the model's steps, each with the drafter's after it)
                step(S, p)
                if draft is not None:
                    draft(S, p)
                p += S
    return log


def _report(app: str) -> str:
    """(a worker's ``_check``) The errors' text, or the exception's traceback: "" when none."""
    try:
        return "\n".join(str(e) for e in _check(app)[:10])
    except Exception:  # noqa: BLE001 (reported by the test)
        return traceback.format_exc()


def _size(app: str) -> int:
    """The app's model files' size (their skeletons' sparse files): the largest check first."""
    p = skeletons.path(APPS[app.removesuffix("-pool")][0])
    if os.path.isdir(p):
        return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)
    return os.path.getsize(p)


@pytest.fixture(scope="module")
def reports(request: pytest.FixtureRequest) -> dict[str, str]:
    """The selected apps' reports (``_report``), from processes that check them at once (half the CPU's threads, as
    many as the free memory holds); a single app's check runs in the test (its traceback, a debugger)."""
    sel = [item.callspec.params["app"] for item in request.session.items
           if item.module is request.module and hasattr(item, "callspec")]
    if len(sel) < 2:
        return {}
    order = sorted(sel, key=_size, reverse=True)
    mem = portable.available_memory() or 1 << 40
    workers = max(1, min(len(order), (os.cpu_count() or 1) // 2, mem // (3 << 30)))  # (a check: up to 2.5 GB)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return dict(zip(order, ex.map(_report, order), strict=True))


@pytest.mark.parametrize("app", DECODE)
def test_protocol(app: str, reports: dict[str, str]) -> None:
    if app in reports:
        assert not reports[app], reports[app]
        return
    log = _check(app)
    assert not log, "\n".join(str(e) for e in log[:10])


def _attention_step(at: attn.Attn, tok: np.ndarray, col: int) -> tuple[int, int, set[int], list[int]]:
    """A sub-step as the attention core of a column runs it (``attn.cc.jinja``; one head dim, own caches) by its token
    object: its first position, slots, the closed records whose P V it adds, the bytes of its D records in order."""
    hd, kp = at.hds[0], at.kp
    rec, kper, rg = Records(hd, kp), at.kper[hd], at.rg[hd]
    p, S, na = int(tok[attn.M_POS]), int(tok[P.M_NS]), int(tok[attn.M_TOK_NA + col])
    end = col % at.chain == at.chain - 1
    tails = min(S, 2) if end else 0
    ends = [p >> 3, (p + S - 1) >> 3]
    closed: set[int] = set()
    out = []
    for o in range((na >> 16) - tails):
        if o >= na & 0xFFFF:  # (past the attended objects: skipped)
            continue
        g, ph = divmod(o, kp + 1)
        r0 = (int(tok[attn.M_TOK_G0 + col]) >> 3) + rg * g
        if ph == kp:
            closed |= set(range(r0, min(r0 + rg, ends[0])))
        elif end:
            ks = [r for r in range(r0 + kper * ph, r0 + kper * (ph + 1)) if r in ends]
            out += [rec.k_bytes] * len(ks) * (2 if S > 1 and ends[0] == ends[1] else 1)
    out += [rec.v_bytes, rec.rows_bytes] * tails
    return p, S, closed, out + [2 * at.heads * hd * S] * end


def test_attention_steps() -> None:
    """MiniCPM5's steps of 1 and 2 slots, of one sequence and of two: every sub-step's columns cover each closed record
    once, and the chain's end emits as many bytes per record as the host's D tasks take."""
    with fake_npu(digests=False) as attach, mock.patch.object(vring.VRing, "check", lambda *a: None):  # (any position)
        ov = MiniCPM5Overlay(GGUFFile(skeletons.path(minicpm5_gguf())), max_positions=1024, sequences=2,
                             layers=[0, 1, 2])  # (dense, MoE)
        attach(ov.op)
        ov.load()
        at, consts, kernel = ov.op.attn, attn.consts(), ov.op.program.kernel()
        real, seen = kernel.dispatch, 0

        def dispatch(insts: object, buffers: list[object], **kw: object) -> None:
            nonlocal seen
            w = insts.map().view(np.uint32)
            words, mem = w[:int(w[3]) // 4].copy(), Memory(buffers)
            covered: dict[tuple[int, int], list[int]] = {}
            first: dict[tuple[int, int], int] = {}
            tasks = stream_tasks(words)
            for walk, x in zip(check(ov.op, words, mem), Streams.of(ov.op, words, mem).x, strict=True):
                c, toks, emitted, n = walk.col, {}, [], 0
                for m in (x[i] for i, _ in walk.groups):
                    f = int(m[P.M_FLAGS])
                    if f & consts["F_MAIN"]:
                        continue
                    if f & consts["F_TOK"]:
                        toks[int(m[P.M_TOK_KIND])] = m
                    elif f & consts["F_ATT"]:
                        p, S, closed, out = _attention_step(at, toks[int(m[attn.M_ATOK])], c)
                        if S:  # (0: the second sub-step of a step of one sequence)
                            covered.setdefault((c // at.chain, n), []).extend(closed)
                            first[c // at.chain, n] = p
                            emitted += out
                        n += 1
                assert emitted == [4 * t.words for t in tasks if t.col == c and
                                   (t.direction, t.channel) == ov.op.ENDPOINTS["D"]], f"column {c}: its D objects"
            for k, records in covered.items():
                assert sorted(records) == list(range(first[k] >> 3)), f"chain {k[0]}, sub-step {k[1]} at {first[k]}"
            seen += len(covered)
            real(insts, buffers, **kw)

        kernel.dispatch = kernel.dispatch_async = dispatch
        top = ov.max_positions
        for S in (1, 2):
            for p in (0, 1, 6, 7, 8, 15, 62, 63, 64, 65, 127, 191, 255, 256, 511, top - 2):
                ov.step(np.zeros((S, ov.H), np.float32), p, logits=True)
        for p, q in ((0, 63), (7, 8), (64, 511), (top - 1, 5)):  # (two sequences: a sub-step each)
            ov.step(np.zeros((2, ov.H), np.float32), (Part(0, p, 1), Part(1, q, 1)), logits=True)
        assert seen
