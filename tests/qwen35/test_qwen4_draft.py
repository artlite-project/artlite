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
  step's lanes; the decode's steps of S slots are S steps of one).

The block's mixers are Q5_K (the model's Q8_0 and Q6_K), whose decode tiles hold d and dmin as bf16: the decode's
arithmetic (``test_qwen4_decode.Emulation``, which the drafter's mixers meet within 5e-4) puts the attention's input 3.1%
from fp32 (the model's mixers 0.17%), h 1.7% median, 5.7% at most (row 58). The oracle's own distance from llama.cpp's
block (its activations rounded to Q8_K): h 2.8% median, 9.7% at most (row 69); its eh_proj fed llama.cpp's rounding is
llama.cpp's to 6e-7."""

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from models.qwen35.draft import QwenDraft, draft_formats, draft_gate_up
from models.qwen35.overlay import QwenOverlay

from .. import np_ops
from ..common import essay
from ..goldens.text import golden
from ..llama_cpp import QWEN4, llama_tokenize, require_name
from ..model_files import require
from . import ref

MODEL = qwen4_gguf()
N = 100
TIE = 0.03  # (the router gap below which a row's 8th and 9th experts may trade places: ``test_draft``'s)
TOL = (2.5e-2, 8e-2)  # (h: median, largest; module docstring)
HEAD_TOL = (2.5e-2, 8e-2)  # (1.7% median, 5.4% at most)
CLEAR = 0.3
STEPS = (1, 3, 4)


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
                         gu=draft_gate_up(g), drafts=True)  # (``NpuQwen``'s design)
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
