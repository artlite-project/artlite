"""Qwen4's prefill on the NPU (``models.qwen35.prefill_hc.HcPrefill``) on a slice of layers (``LAYERS``: GDN layers, the
Engram's among them, and an attention layer; the head mixer after them), from the embeddings and n-gram rows of an
essay's tokens: a chunk of 256 or of 512 (two sub-chunks; its last part padding), then a chunk of 64 (its last tokens
padding), then decode steps continuing from the state the prefill left, against the same overlay running every position as a decode step (fp32 residual, hi + lo GEMV
inputs: ``test_qwen4_decode``'s design):

- the head mixer's output (the LM head's input) of every prompt token within ``HEAD_TOL`` (token-relative RMS over the
  tokens) of the decode path's; the logits of the chunks' last tokens (``QwenOverlay.logits_of``) within ``LOGIT_TOL``;
- the decode steps' logits after the prefill within ``CONT_TOL`` of the decode-only path's (the error the prefill left
  in the caches and states; the decode path is deterministic, so against none);
- the attention layer's QSA keys of every block after the decode steps (the prefill's records, the blocks the steps
  pooled from the rings the prefill left) within ``KEY_TOL`` of the decode path's.

The bounds sit above the measured errors (head rms 4.0-4.2%, max 19%; a chunk's last logits 2.2-7.7%, as its token's
head input; decode after 1.0-2.1%; keys max 3.5%, the rings' blocks 1.4-1.7%), which move with the slice's routing: the prefill's GEMMs read bfp16 panels (~1.4% rms a projection: a block
input 1.2% after layer 0, the MoE input 2.1%) and the decode's hi + lo inputs, and the MoE layers flip near-tied
experts (the largest token errors, as ``test_prefill``'s 35B-A3B: up to 14% at such tokens); the model's KL decides."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.engram import Engram
from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen4_gguf

from ..common import essay
from ..llama_cpp import QWEN4, llama_tokenize, require_name
from ..model_files import require

MODEL = qwen4_gguf()
LAYERS = [0, 1, 2, 3]  # (GDN layers, the Engram's (1) among them, an attention layer)
N2, K = 45, 8  # (a chunk of N2 in 64 after the first chunk, then K decode steps)
HEAD_TOL, LOGIT_TOL, CONT_TOL, KEY_TOL = 0.075, 0.09, 0.025, 0.042


def token_rel(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Per token (row) the relative error."""
    g, w = (np.asarray(v, np.float64).reshape(len(got), -1) for v in (got, want))
    return np.linalg.norm(g - w, axis=1) / np.linalg.norm(w, axis=1)


def _head_rows(ov: object, S: int) -> np.ndarray:
    """The step's LM head inputs (S, hidden) fp32 (the head mixer's output, bf16)."""
    rows = ov.phase_rows((-1, "lm"), ov._sp(S, (-1, "lm")), slice(0, S))[:, :ov.H]
    return np.ascontiguousarray(rows).view(bfloat16).astype(np.float32)


@pytest.mark.parametrize("N1, T1", [(192, 256), (288, 512)], ids=["sub", "two-subs"])
def test_prefill_slice(N1: int, T1: int) -> None:
    """(module docstring; the first chunk N1 tokens in T1: one sub-chunk, or two, the second partly padding)"""
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill_hc import HcPrefill

    require(MODEL)
    require_name(QWEN4)
    g = GGUFFile(MODEL)
    P = N1 + N2
    tokens = np.asarray(llama_tokenize(MODEL, essay("apple.txt")), np.int32)[:P + K]
    x = g.rows("token_embd.weight", tokens)
    ov = QwenOverlay(g, layers=LAYERS, vocab=512, max_positions=1024)
    emb = Engram(g, ov.cfg.engram).embed(tokens)
    pf = HcPrefill(ov, sizes=(64, 128, 256, 512)).compile()
    ov.load()
    pf.bind()

    def decode(t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode steps of 4 slots over positions t0 .. t1 - 1: their head inputs and logits."""
        h, lg = [], []
        for t in range(t0, t1, 4):
            S = min(4, t1 - t)
            lg.append(np.asarray(ov.step(x[t:t + S], t, logits=True, engram=emb[t:t + S]), np.float32))
            h.append(_head_rows(ov, S))
        return np.concatenate(h), np.concatenate(lg)

    att = [L for L in LAYERS if ov.cfg.attention[L]]
    nb = (P + K) // 4  # (the complete blocks after the decode steps)
    ov.reset()
    want_h, want_lg = decode(0, P + K)
    want_k = {L: ov.qsa.keys(L, nb) for L in att}
    ov.reset()
    got_h, got_lg = [], []
    for t0, n, T in [(0, N1, T1), (N1, N2, 64)]:
        pf.run(x[t0:t0 + n], t0, T, engram=emb[t0:t0 + n])
        got_h.append(pf.hidden(0, n))
        got_lg.append(np.asarray(ov.logits_of(pf.hidden(n - 1)[0]), np.float32))
    cont_h, cont_lg = decode(P, P + K)
    keys = np.concatenate([token_rel(ov.qsa.keys(L, nb), want_k[L]) for L in att])
    got_h = np.concatenate(got_h)
    head = token_rel(got_h, want_h[:P])
    last = token_rel(np.stack(got_lg), want_lg[[N1 - 1, P - 1]])
    cont = token_rel(cont_lg, want_lg[P:])
    print(f"head inputs: rms {np.sqrt((head ** 2).mean()):.4f} mean {head.mean():.4f} max {head.max():.4f} (chunk 1 {head[:N1].mean():.4f}, chunk 2 "
          f"{head[N1:].mean():.4f}); last logits {last}; decode after the prefill {cont.mean():.4f} (head "
          f"{token_rel(cont_h, want_h[P:]).mean():.4f}); QSA keys mean "
          f"{keys.mean():.4f} max {keys.max():.4f} (blocks {P // 4 - 1}, {P // 4}: {keys[P // 4 - 1:P // 4 + 1]})")
    assert np.sqrt((head ** 2).mean()) < HEAD_TOL and last.max() < LOGIT_TOL and cont.mean() < CONT_TOL
    assert keys.max() < KEY_TOL


if __name__ == "__main__":
    pytest.main([__file__, "-s"])
