"""Inkling 2's DSpark drafter (``models.inkling2.dspark``) on the NPU against its torch model (``dspark_ref.Drafter``):

- the model's taps (``InklingOverlay(taps=)``: the residual entering the tap visits, the combine's second copy) against
  the CPU model's (``dspark_ref.model_taps``) over an essay's tokens;
- injections of an essay's taps (the K / V records of every layer against the reference's) and a block after them (its
  rows' normed states, ``joint_proj``'s h part, the head plane's screened logits of the listed tokens and their argmax
  among them), the reference's block of 4 rows;
- a round's one dispatch: the injection and the block's two, bit for bit;
- greedy rounds with drafts: the same text as without them (two chat prompts, 96 tokens), drafts accepted.

Each with the drafter's file in either form (``InklingDSparkConfig``: mainline, unsloth's), where the models directory
has it (unsloth's repository: the root's ``dspark-Inkling-2-Mini-Q8_0.gguf`` and its ``_Old`` copy).
"""

import dataclasses
import os

import numpy as np
import pytest
import torch

from artlite.gguf_model import GGUFFile
from artlite.model_config import InklingDSparkConfig, inkling_dspark_of, inkling_gguf
from models.inkling2.inkling import Inkling, NpuInkling
from models.sampling import Sampling

from ..common import essay, essays, forced_drafts
from ..llama_cpp import llama_tokenize
from ..model_files import require
from .dspark_ref import Drafter, model_taps
from .ref import Model, State
from .test_npu import TEXT_PROMPTS

pytestmark = pytest.mark.slow  # the whole GGUF model


FORMS = ("mainline", "unsloth")


def _paths(form: str = "") -> tuple[str, str]:
    """The model and its drafter (``form``: the first ``dspark-*.gguf`` beside the drafter that the model takes whose
    form it is)."""
    path = inkling_gguf()
    require(path)
    dpath = inkling_dspark_of(path)
    if dpath is None:
        pytest.skip(f"no DSpark drafter beside {path}")
    if form:
        d = os.path.dirname(dpath)
        files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith("dspark-") and f.endswith(".gguf")]
        dpath = next((f for f in files if InklingDSparkConfig.from_gguf(GGUFFile(f)).mainline == (form == "mainline")),
                     None)
        if dpath is None:
            pytest.skip(f"no DSpark drafter of the {form} form beside {path}")
    return path, dpath


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


@pytest.fixture(scope="module", params=FORMS)
def run(request: pytest.FixtureRequest) -> tuple[NpuInkling, list[int], np.ndarray]:
    """The model with its drafter (of each form), an essay's first 44 tokens as decode steps and their taps (the model's
    steps')."""
    path, dpath = _paths(request.param)
    m = NpuInkling(GGUFFile(path), capacity=2048, dspark=dpath)
    toks = llama_tokenize(path, essay("founders.txt"))[:45]
    rows = []
    for i in range(0, 44, 4):
        m.steps(toks[i:i + 4], logits=True)
        rows.append(m._rows_of(4))
    return m, toks, np.concatenate(rows)


def test_taps(run: tuple[NpuInkling, list[int], np.ndarray]) -> None:
    """The first tap (visit 5's input) at the slices' level; the deeper ones and the final state through the routing's
    near ties (``test_decode.test_pass``)."""
    m, toks, taps = run
    path, _ = _paths()
    ref = model_taps(Model(GGUFFile(path), q8=False), toks[:44], State(), m.dspark.cfg.taps).numpy()
    errs = [_rel(taps[:, j], ref[:, j]) for j in range(ref.shape[1])]
    print("taps' relative rms errors", [f"{e:.2e}" for e in errs])
    assert errs[0] < 1.5e-2 and max(errs) < 0.2  # (K and Q one block per 8 dims: 1.1e-2, hi + lo 0.97e-2)


def test_block(run: tuple[NpuInkling, list[int], np.ndarray]) -> None:
    """Injections of 44 positions in steps of 4, a block at 44: against the reference on the same taps."""
    m, toks, taps = run
    path, dpath = _paths()[0], m.dspark.gguf.path
    d = m.dspark
    d.reset()
    for q in range(0, 44, 4):
        d.dev.stale = True
        d.inject(taps[q:q + 4], q)
    ref = Drafter(GGUFFile(dpath), GGUFFile(path))
    ref.cfg = dataclasses.replace(ref.cfg, block=4)
    ref.inject(torch.from_numpy(taps), 0)
    for L in range(d.cfg.layers):
        k, v = d.read_kv(L, range(44))
        kr = torch.stack([ref.k[L][p] for p in range(44)]).numpy().transpose(1, 0, 2)
        vr = torch.stack([ref.v[L][p] for p in range(44)]).numpy().transpose(1, 0, 2)
        print(f"layer {L}: K {_rel(k, kr):.2e}, V {_rel(v, vr):.2e}")
        assert _rel(k, kr) < 1e-2 and _rel(v, vr) < 2e-2
    d.dev.stale = True
    d.block(m._step_inputs([toks[44]])[0][0], 44)
    h, base = ref.block(toks[44], 44)
    jr = (h @ ref.w("joint_proj.weight")[:, 2 * d.cfg.rank:2 * d.cfg.rank + d.cfg.hidden].T).numpy()
    listed = m.overlay.image.listed
    base = base.numpy()[:, listed]
    sc = d.screened().astype(np.float32)
    eh, ej, es = _rel(d.h(), h.numpy()), _rel(d.jh_rows()[1:], jr[1:]), _rel(sc[1:], base[1:])
    print(f"h {eh:.2e}, jh {ej:.2e}, screened logits {es:.2e}")
    assert eh < 2e-2 and ej < 3e-2 and es < 0.1  # (the plane: the high nibbles of the codes)
    assert sc.shape == base.shape and (sc[1:].argmax(1) == base[1:].argmax(1)).all()


def test_round(run: tuple[NpuInkling, list[int], np.ndarray]) -> None:
    """A round's one dispatch (``DSparkOverlay.round``: the injection of S positions, then the block) = the injection and
    the block as two dispatches, bit for bit: the records, the block's rows, jh and screened logits."""
    m, toks, taps = run
    d = m.dspark
    anchor = m._step_inputs([toks[44]])[0][0]
    for S in (1, 3, 4):
        got = []
        for one in (False, True):
            d.reset()
            d.dev.stale = True
            q = 0
            while q < 44 - S:
                n = min(4, 44 - S - q)
                d.inject(taps[q:q + n], q)
                q += n
            if one:
                d.round(taps[q:44], q, anchor)
            else:
                d.inject(taps[q:44], q)
                d.block(anchor, 44)
            got.append([*(x for L in range(d.cfg.layers) for x in d.read_kv(L, range(48))), d.h(), d.jh_rows(),
                        d.screened().astype(np.float32)])
        assert d.next == 44
        assert all(np.array_equal(a, b) for a, b in zip(*got, strict=True)), S


@pytest.mark.parametrize("name", ["code", "math"])
def test_rounds(run: tuple[NpuInkling, list[int], np.ndarray], name: str) -> None:
    """Greedy text of 96 tokens with the drafter's rounds = without drafts; drafts accepted."""
    m = run[0]
    path, _ = _paths()
    toks = Inkling(path).chat(TEXT_PROMPTS[name])
    m.lookup = False
    texts = {}
    for drafts in (0, 3):
        m.reset()
        m.drafted = m.accepted = 0
        logits = m.prompt(toks, logits=True)
        texts[drafts] = list(m.generate(logits, 96, Sampling(temp=0.0), toks, drafts=drafts))
        print(f"{name}, drafts {drafts}: {m.drafted} drafted, {m.accepted} accepted")
    assert texts[3] == texts[0] and m.accepted > 0


def test_prefill() -> None:
    """A prompt through prefill chunks (the drafter's records from the chunks' taps, ``InklingPrefill(dspark=)``): its
    records against the same prompt as decode steps', greedy rounds after it = no drafts."""
    path, dpath = _paths()
    toks = llama_tokenize(path, essay("founders.txt"))[:600]
    m = NpuInkling(GGUFFile(path), capacity=2048, dspark=dpath, prefill=True)
    m.prompt(toks, logits=True)
    m._inject()
    kp = [m.dspark.read_kv(L, range(560)) for L in range(m.dspark.cfg.layers)]
    s = NpuInkling(GGUFFile(path), capacity=2048, dspark=dpath)
    s.prompt(toks, logits=True)
    s._inject()
    for L, (k, v) in enumerate(kp):
        ks, vs = s.dspark.read_kv(L, range(560))
        print(f"layer {L}: K {_rel(k, ks):.2e}, V {_rel(v, vs):.2e} (the prefill's taps against the steps')")
        assert _rel(k, ks) < 0.1 and _rel(v, vs) < 0.15  # (the prefill's GEMMs and near-tied experts: its taps' own)
    m.lookup = False
    texts = {}
    for drafts in (0, 3):
        m.reset()
        m.drafted = m.accepted = 0
        logits = m.prompt(toks, logits=True)
        texts[drafts] = list(m.generate(logits, 96, Sampling(temp=0.0), toks, drafts=drafts))
        print(f"drafts {drafts}: {m.drafted} drafted, {m.accepted} accepted")
    assert texts[3] == texts[0] and m.accepted > 0


def test_prefill_ring() -> None:
    """The drafter's records from prefill chunks on the model's sliding-window rings (40 groups: chunks at the wrap; its
    local layers on the same ring) = on linear caches after the same chunks, bit for bit: the full layer's of every
    position, the local layers' of the last window."""
    path, dpath = _paths()
    g = GGUFFile(path)
    toks = llama_tokenize(path, essays())[:3000]
    W, got = 40, {}
    for wrap in (W, 0):
        m = NpuInkling(g, capacity=4096, wrap=wrap, prefill=True, dspark=dpath)
        chunks, fits, run = [], m.prefill.fits, m.prefill.run
        m.prefill.fits = lambda T, p0, fits=fits: fits(T, p0) and (p0 // 64) % W + -(-T // 64) <= W  # (the ring's)
        m.prefill.run = lambda e, p0, T=0, run=run, chunks=chunks: (chunks.append(p0), run(e, p0, T))[1]
        m.prompt(toks)
        m._inject()
        d = m.dspark
        assert d.next == len(toks) and (not wrap or any(p // 64 % W == 0 for p in chunks[1:])), (d.next, chunks)
        got[wrap] = [d.read_kv(L, range(0 if not d.cfg.local[L] else len(toks) - d.cfg.window, len(toks)))
                     for L in d.layers]
        del m, d
    for L, (a, b) in enumerate(zip(got[W], got[0], strict=True)):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), L


def test_chunk_params() -> None:
    """Every chunk the prefill may run (each size at each position where it fits, on a ring and on linear caches): its
    parameters lie within the library's bounds. All sizes share P_KV / P_KVR (the drafter's preps P_DKV / P_DKVR), so the
    bounds are the tightest over every size's operators, and the smallest chunk reaches the ring's and the caches' last
    group."""
    path, dpath = _paths()
    for wrap in (40, 0):
        m = NpuInkling(GGUFFile(path), capacity=4096, wrap=wrap, prefill=True, dspark=dpath)
        pf, ov, n = m.prefill, m.overlay, 0
        for T in pf.sizes:
            for p0 in range(0, m.capacity - T + 1, pf.group):
                if pf.fits(T, p0):
                    ov._hbase[ov.seq] = p0 - 3  # (the conv histories: a chunk that follows one ending at p0)
                    pf.lib.set_params(pf.params(T, p0, T))
                    n += 1
        assert pf.fits(64, m.capacity - 64) and (not wrap or pf.fits(64, (wrap - 1) * 64)), wrap
        print(f"wrap {wrap}: {n} chunks")
        del m, pf


def test_capacity_end() -> None:
    """Rounds up to the caches' last position: a round's block runs 4 positions from it, past the model's capacity
    (the drafter's caches hold them)."""
    path, dpath = _paths()
    m = NpuInkling(GGUFFile(path), capacity=128, dspark=dpath)
    toks = llama_tokenize(path, essay("founders.txt"))[:m.capacity]
    out = list(forced_drafts(m, toks, m.capacity - 8, prefill=False))
    assert len(out) == 7 and m.position == m.capacity - 1


def test_checkpoint() -> None:
    """A checkpoint after a prompt (the drafter's caches with the model's): the rounds after a restore give the text they
    gave before it, and the drafter drafts there."""
    path, _ = _paths()
    host = Inkling(path)
    toks = host.chat(TEXT_PROMPTS["code"])
    m = host.load(capacity=2048)
    m.lookup = False
    logits = np.array(m.prompt(toks, logits=True))
    ck = m.checkpoint()
    first = list(m.generate(logits, 64, Sampling(temp=0.0), toks))
    m.restore(ck.position, ck)
    m.drafted = 0
    again = list(m.generate(logits, 64, Sampling(temp=0.0), toks))  # (the prompt's last logits: a copy)
    print(f"{m.drafted} drafted after the restore")
    assert again == first and m.drafted > 0
