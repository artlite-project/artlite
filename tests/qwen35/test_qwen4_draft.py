"""Qwen4's multi-token-prediction drafter (``qwen35.draft.QwenDraft`` with hyper-connections: its block's eh per
stream, mixers, QSA attention with its own indexer, MoE and combines, the head's mixer, the head's plane picked exactly)
on the decode overlay of a 2-layer slice (layers 0 and 3, the head's first 4096 rows: the model's design with its
block's formats), against ``ref.mtp_block`` (fp32, its hyper-connection path) on llama.cpp's hidden states of an essay
(golden(mtp=): the model's residual streams before its head's mixer, ``h_nextn``, and the rows' token embeddings), in
steps of S rows from position 0 (``STEPS``):

- per row the next draft's h (the streams after the FFN's combine, ``hidden_state``) within ``TOL`` of the oracle's
  (rows whose router's 8th and 9th experts nearly tie: of the oracle that routes them as the NPU did), the head's
  input (its mixer's output, ``head_input``) within ``HEAD_TOL``, the guess (``pick``) the oracle's argmax where its
  top two logits are ``CLEAR`` apart (the head input's error moves their gap by up to 0.2, on one row 0.63);
- steps of 3 and 4 rows give the h, head inputs and logits of steps of one, bit for bit (the eh passes' drains into a
  step's lanes; the decode's steps of S slots are S steps of one);
- the prompt's records from the prefill (``prefill_hc.HcDraftPrefill``, ``test_draft_prefill``) against those of
  drafter steps;
- steps of 4 rows across 64K positions give the selections, h, head inputs and logits of steps of one, bit for bit
  (``test_draft_past_64k``): the select's long form against the select that holds the row, the attention's pieces;
- an expert pool gives the resident drafter's, bit for bit (``test_draft_pool``; past 64K positions with every step run
  again, ``test_draft_pool_past_64k``).

The block's mixers are Q5_K (the model's Q8_0 and Q6_K), whose decode tiles hold d and dmin as bf16: the decode's
arithmetic (``test_qwen4_decode.Emulation``, which the drafter's mixers meet within 5e-4) puts the attention's input 3.1%
from fp32 (the model's mixers 0.17%), h 1.7% median, 5.7% at most (row 58). The oracle's own distance from llama.cpp's
block (its activations rounded to Q8_K): h 2.8% median, 9.7% at most (row 69); its eh_proj fed llama.cpp's rounding is
llama.cpp's to 6e-7."""

import numpy as np
import pytest

from artlite.decode import attn256 as A1
from artlite.decode import qsa as qsa_module
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.operators.bfp16 import block_bytes
from models.qwen35.draft import QwenDraft, draft_formats, draft_gate_up
from models.qwen35.image import QwenImage
from models.qwen35.overlay import QwenOverlay
from models.qwen35.prefill_hc import HcPrefill

from .. import np_ops
from ..common import essay, essays, sized
from ..decode.kv_ref import kv_groups
from ..goldens.text import golden
from ..llama_cpp import QWEN4, llama_tokenize, require_name
from ..model_files import require
from ..moe.late import Late
from . import ref

MODEL = qwen4_gguf()
N = 100
TIE = 0.03  # (the router gap below which a row's 8th and 9th experts may trade places: ``test_draft``'s)
TOL = (2.5e-2, 8e-2)  # (h: median, largest; module docstring)
HEAD_TOL = (2.5e-2, 8e-2)  # (1.7% median, 5.4% at most)
CLEAR = 0.3
STEPS = (1, 3, 4)
PREFILL_TOL = 5e-2  # (logits 3.4%, h 3.6%, head input 4.0%: ``test_draft_prefill``)
PREFILL_KEY_TOL = 0.025, 0.075  # (``test_qwen4_prefill``'s QSA keys)
EDGE = 65504  # (``test_draft_past_64k``'s first position: a group of the caches before 65536)
# (its steps: 28 positions in steps of 4, a step of one, a step of 4 whose last slot is 65536, which selects in the long
# form where steps of one at its first 3 slots hold the row in L1, then steps of 4 across group 2051, past which the
# attention comes in pieces)
EDGE_STEPS = (4,) * 7 + (1, 4) + (4,) * 25
EDGE_POOL = 97  # (the attention layer's distinct block keys before EDGE: ``test_qwen4_decode``'s ``POOL``)


@pytest.fixture(scope="module")
def setup() -> tuple:
    require(MODEL)
    require_name(QWEN4)
    g = GGUFFile(MODEL)
    cfg = QwenConfig.from_gguf(g)
    L = cfg.num_hidden_layers
    tokens = llama_tokenize(MODEL, essay("apple.txt"))[:N]
    G = golden(MODEL, tokens, layers=(L, "g"), names="mtp_tok_embd|h_nextn", logits="none", mtp=MODEL)
    emb = np.asarray(G.mtp("mtp_tok_embd", L), np.float32).reshape(N, -1)
    hm = np.asarray(G["h_nextn"], np.float32).reshape(N, -1)
    h = np.concatenate([np.zeros_like(hm[:1]), hm[:-1]])
    target = QwenOverlay(g, layers=[0, 3], vocab=4096, max_positions=1024, formats=draft_formats(g),
                         gate_up=draft_gate_up(g), drafts=True)  # (``NpuQwen``'s design)
    draft = QwenDraft(target, g)
    target.load()
    draft.load()
    r = ref.mtp_block(g, cfg, emb, h, np.arange(N), head=draft.table.ids)
    t = g.tensor(f"blk.{L}.ffn_gate_inp.weight")
    p = np.sort(np_ops.softmax(r["mtp_attn_post_norm"] @ t.dequantize().reshape(t.rows, -1).T), -1)[:, ::-1]
    swap = (p[:, 7] - p[:, 8]) / p[:, 7] < TIE
    refs = [r, ref.mtp_block(g, cfg, emb, h, np.arange(N), head=draft.table.ids, swap=swap)]
    runs = {}
    for S in STEPS:
        draft.reset()
        out: dict[str, list] = {"logits": [], "picks": [], "h": [], "head": []}
        for q in range(0, N, S):
            k = min(S, N - q)
            raw = draft.step(emb[q:q + k], h[q:q + k], q)
            out["logits"] += [raw[s].copy() for s in range(k)]
            out["picks"] += [draft.pick(raw, s)[0] for s in range(k)]
            out["h"] += [draft.hidden_state(s) for s in range(k)]
            out["head"] += [draft.head_input(s) for s in range(k)]
        runs[S] = {k: np.stack(v) if k != "picks" else np.array(v) for k, v in out.items()}
    return draft, refs, runs


def _nearest(got: np.ndarray, wants: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per row the rms error of got relative to the nearer of the oracles' wants (the routing the NPU took), and which."""
    e = np.stack([np.sqrt(((got - w) ** 2).mean(-1) / (w ** 2).mean(-1)) for w in wants])
    return e.min(0), e.argmin(0)


def test_draft_rows(setup: tuple) -> None:
    """Steps of one row: h, the head's input and the guesses against the oracle (module docstring)."""
    _, refs, runs = setup
    run = runs[1]
    e, which = _nearest(run["h"].astype(np.float64), [r["h_nextn"].astype(np.float64) for r in refs])
    print(f"h: median {np.median(e):.2e}, max {e.max():.2e} (row {int(e.argmax())}); {int((which == 1).sum())} rows "
          f"routed as the 9th expert's oracle")
    eh = np.choose(which[:, None], [r["result_norm"] for r in refs])
    eh = np.sqrt(((run["head"] - eh) ** 2).mean(-1) / (eh ** 2).mean(-1))
    print(f"head input: median {np.median(eh):.2e}, max {eh.max():.2e} (row {int(eh.argmax())})")
    want = np.choose(which[:, None], [r["logits"] for r in refs])
    top2 = np.sort(want, -1)[:, -2:]
    clear = top2[:, 1] - top2[:, 0] > CLEAR
    agree = run["picks"] == want.argmax(-1)
    print(f"guesses: {int(agree[clear].sum())} of {int(clear.sum())} clear rows the oracle's, {int(agree.sum())} of {N}")
    assert np.median(e) < TOL[0] and e.max() < TOL[1], (np.median(e), e.max(), int(e.argmax()))
    assert np.median(eh) < HEAD_TOL[0] and eh.max() < HEAD_TOL[1], (np.median(eh), eh.max())
    bad = np.flatnonzero(clear & ~agree)
    assert not len(bad), [(int(i), float(top2[i, 1] - top2[i, 0]), float(eh[i])) for i in bad]


@pytest.mark.parametrize("S", STEPS[1:])
def test_draft_steps(setup: tuple, S: int) -> None:
    """Steps of S rows: the h, head inputs and logits of steps of one, bit for bit."""
    _, _, runs = setup
    for k in ("h", "head", "logits"):
        a, b = runs[S][k], runs[1][k]
        same = (a.view(np.uint16 if a.dtype.itemsize == 2 else np.uint32) ==
                b.view(np.uint16 if b.dtype.itemsize == 2 else np.uint32)).all(-1)
        assert same.all(), (k, np.flatnonzero(~same)[:12])


def test_draft_pool(setup: tuple) -> None:
    """The slice and its drafter on images of an expert pool of 32 slots a layer (``artlite.moe.pool``: the drafter's
    MoE layer a pool of its own, its misses packed from the file while each draft step waits after its routing): steps of S
    rows give the h, head inputs and logits of the resident drafter's steps of one, bit for bit, most of the first
    steps' experts missed."""
    _, _, runs = setup
    g = GGUFFile(MODEL)
    cfg = QwenConfig.from_gguf(g)
    N_ = len(runs[1]["h"])
    L = cfg.num_hidden_layers
    tokens = llama_tokenize(MODEL, essay("apple.txt"))[:N_]
    G = golden(MODEL, tokens, layers=(L, "g"), names="mtp_tok_embd|h_nextn", logits="none", mtp=MODEL)
    emb = np.asarray(G.mtp("mtp_tok_embd", L), np.float32).reshape(N_, -1)
    hm = np.asarray(G["h_nextn"], np.float32).reshape(N_, -1)
    h = np.concatenate([np.zeros_like(hm[:1]), hm[:-1]])
    target = QwenOverlay(g, layers=[0, 3], vocab=4096, max_positions=1024, formats=draft_formats(g),
                         gate_up=draft_gate_up(g), drafts=True, image=QwenImage(g, cfg, layers=[0, 3], vocab=4096, pool=32))
    draft = QwenDraft(target, g)
    target.load()
    draft.load()
    pool = draft.expert_pool
    assert pool is not None and draft.image.pool == 32 and not draft.image.staging
    for S in STEPS:
        draft.reset()
        out: dict[str, list] = {"logits": [], "h": [], "head": []}
        for q in range(0, N_, S):
            k = min(S, N_ - q)
            raw = draft.step(emb[q:q + k], h[q:q + k], q)
            out["logits"] += [raw[s].copy() for s in range(k)]
            out["h"] += [draft.hidden_state(s) for s in range(k)]
            out["head"] += [draft.head_input(s) for s in range(k)]
        for key, v in out.items():
            a, b = np.stack(v), runs[1][key]
            same = (a.view(np.uint16 if a.dtype.itemsize == 2 else np.uint32) ==
                    b.view(np.uint16 if b.dtype.itemsize == 2 else np.uint32)).all(-1)
            assert same.all(), (S, key, np.flatnonzero(~same)[:12])
    print(pool.stats(prefill=False))
    assert pool.misses > 32 and pool.uses > pool.misses


def test_draft_prefill() -> None:
    """Three chunks of 1024 tokens of the essays through the slice's prefill with the drafter's records (the carry between
    chunks; the last chunk past QSA's dense positions: its selection reads the pooled keys), then the drafter's step at
    the next position; the same step after drafter steps of 4 rows wrote the records from the same inputs (the
    embeddings, the slice's residual of the prefill's rows): its h, head input and logits within ``PREFILL_TOL``, the
    same guess; the drafter's QSA keys of every complete block within ``PREFILL_KEY_TOL``. The carry after the last chunk
    is its last row's residual, as the host's (``carry_of``) after decode steps.

    The two paths' records differ by the block's Q5_K mixers' error (module docstring): the prefill's attention mixer
    is 3.5% from fp32 on its own x0 (its up's gates: d and dmin as bf16 against lo's channels of up to 9 times their
    median rms; its normed streams' and lo's bfp16 panels), x0 1.4% (the hnorm panels of the 8192-wide residual).
    Judged by the oracle on 16 rows within QSA's dense positions, the prefill's records give h 5.0% median, the
    steps' 4.3%."""
    require(MODEL)
    require_name(QWEN4)
    g = GGUFFile(MODEL)
    T, nch = 1024, 3
    n = T * nch
    target = QwenOverlay(g, layers=[0, 3], vocab=4096, max_positions=4096, formats=draft_formats(g),
                         gate_up=draft_gate_up(g), drafts=True)
    draft = QwenDraft(target, g)
    pf = sized(HcPrefill, (T,))(target, draft=draft).compile()
    target.load()
    draft.load()
    pf.bind()
    tokens = llama_tokenize(MODEL, essays()[:5 * n])[:n + 1]
    emb = g.rows("token_embd.weight", tokens)
    for ov in (target, draft):
        ov.rope[:n + 4] = np.arange(n + 4)[:, None]
    hs = []
    for c in range(nch):
        pf.run(emb[c * T:(c + 1) * T], c * T, T)
        hs.append(pf.streams(0, T).reshape(T, -1))
    h = np.concatenate([np.zeros((1, draft.h_width), np.float32), *hs])  # (row q: the residual of q - 1)
    carry = pf.dp.carry.copy()
    pf.dp.carry_of(h[n])
    assert (pf.dp.carry == carry).all(), "the carry: the last row's residual"
    q, L = draft.qsa, draft.L
    nb = n // 4  # (the complete blocks)

    def step() -> tuple[np.ndarray, ...]:
        lg = np.asarray(draft.step(emb[n:n + 1], h[n:n + 1], n), np.float32)[0]
        return lg, draft.hidden_state(0), draft.head_input(0), q.keys(L, nb)

    a = step()
    draft.reset()
    for p in range(0, n, 4):
        draft.step(emb[p:p + 4], h[p:p + 4], p, logits=False)
    b = step()
    e = [float(np.sqrt(((u - v) ** 2).mean() / (v ** 2).mean())) for u, v in zip(a[:3], b[:3], strict=True)]
    keys = np.linalg.norm(a[3] - b[3], axis=1) / np.linalg.norm(b[3], axis=1)
    print(f"prefill's records against the steps': logits {e[0]:.2e}, h {e[1]:.2e}, head input {e[2]:.2e}; QSA keys mean "
          f"{keys.mean():.2e} max {keys.max():.2e}")
    assert max(e) < PREFILL_TOL and a[0].argmax() == b[0].argmax(), (e, a[0].argmax(), b[0].argmax())
    assert keys.mean() < PREFILL_KEY_TOL[0] and keys.max() < PREFILL_KEY_TOL[1]


def edge_runs(runs: tuple[tuple[int, ...], ...], *, pool: int = 0) -> list[list[tuple]]:
    """The drafter's steps of each of ``runs`` from ``EDGE`` on (its attention layer's history random, the block keys
    before EDGE drawn from ``EDGE_POOL`` random ones), on an expert pool of ``pool`` slots a layer whose host is late in
    every step (``Late``; 0: every expert resident): per slot its position, its selection of its complete blocks, its
    logits, h and head input."""
    require(MODEL)
    g = GGUFFile(MODEL)
    n = sum(EDGE_STEPS)
    target = QwenOverlay(g, layers=[0, 3], vocab=4096, max_positions=EDGE + 160, formats=draft_formats(g),
                         gate_up=draft_gate_up(g), drafts=True,
                         image=QwenImage(g, QwenConfig.from_gguf(g), layers=[0, 3], vocab=4096, pool=pool))
    draft = QwenDraft(target, g)
    target.load()
    draft.load()
    late = Late(draft) if pool else None
    q, L, dev, ash = draft.qsa, draft.L, draft.dev, draft.ash
    p = EDGE + sum(EDGE_STEPS[:8])
    assert qsa_module.Shape.of(p, 4).long and not qsa_module.Shape.of(65535, 1).long
    assert ash.pieces((EDGE + n - 1) // A1.POS_PER_GROUP) > 1
    rng = np.random.default_rng(0)
    nr = -(-draft.max_positions // (qsa_module.RING * qsa_module.KEYS))  # (records of KEYS blocks: [d-block][key][9 B])
    keys = rng.standard_normal((EDGE_POOL, q.dim)).astype(np.float32)[rng.integers(EDGE_POOL, size=qsa_module.KEYS * nr)]
    keys[EDGE // qsa_module.RING - 1] = 0  # (a step of one at EDGE pools the block before it again: from a zero ring)
    recs = block_bytes(keys.reshape(nr, qsa_module.KEYS, -1, 8)).transpose(0, 2, 1, 3).reshape(-1)
    kv = [kv_groups(*rng.standard_normal((2, EDGE, A1.HD)).astype(np.float32), draft.T, 1, dmajor=True)
          for _ in range(ash.kvh)]
    emb = rng.standard_normal((n, draft.H)).astype(np.float32)
    h = rng.standard_normal((n, draft.h_width)).astype(np.float32)

    def run(steps: tuple[int, ...]) -> list[tuple]:
        draft.reset()
        gobj = dev.view("GOBJ")
        gobj[q.recs[L]:q.recs[L] + recs.size] = recs
        for r in range(q.nring):
            gobj[q.idx[L, r]:q.idx[L, r] + q.ring] = 0
        dev.flush("GOBJ")
        for k, gr in enumerate(kv):
            o = draft.kv_off[L] + k * ash.head_bytes
            dev.view("KV")[o:o + gr.nbytes] = gr.reshape(-1)
        dev.flush("KV")
        out, t = [], 0
        for S in steps:
            p = EDGE + t
            if late is not None:
                late.arm()
            lg = draft.step(emb[t:t + S], h[t:t + S], p)
            bits = q.selection(S, (p + S) // qsa_module.RING)
            out += [(p + s, bits[s, :(p + s + 1) // qsa_module.RING], lg[s].view(np.uint16).copy(),
                     draft.hidden_state(s), draft.head_input(s)) for s in range(S)]
            t += S
        return out

    out = [run(steps) for steps in runs]
    assert late is None or draft.expert_pool.void >= late.late == sum(map(len, runs))
    return out


def check_edge(got: list[tuple], want: list[tuple]) -> None:
    for (p, *a), (_, *b) in zip(got, want, strict=True):
        for what, x, y in zip(("selection", "logits", "h", "head input"), a, b, strict=True):
            np.testing.assert_array_equal(x, y, err_msg=f"position {p}: {what}")


def test_draft_past_64k() -> None:
    """The drafter's steps of ``EDGE_STEPS`` across 64K positions (``edge_runs``) against steps of one at the same
    positions, bit for bit. The step across 65536 selects in the long form (``decode.qsa``'s ``hlong``, the overlay's
    ``longsel``) where the steps of one before 65536 hold the row; past group 2050 the attention comes in pieces
    (``attn256.AttnShape.pieces``)."""
    check_edge(*edge_runs((EDGE_STEPS, (1,) * sum(EDGE_STEPS))))


def test_draft_pool_past_64k(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same steps on an expert pool, each run again (its host late): the resident drafter's bits. A step that runs
    again reads the words that the gather wrote over its attention's objects as the host wrote them (the drafter's steps
    change nothing else of what they read)."""
    want, = edge_runs((EDGE_STEPS,))
    Late.shorten(monkeypatch)
    got, = edge_runs((EDGE_STEPS,), pool=32)
    check_edge(got, want)
