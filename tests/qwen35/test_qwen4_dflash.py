"""Qwen4-35B-A3B's DFlash2 block drafter (unsloth's ``MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf``, RadixArk's: 16 query heads
over 2 KV heads, a causal block of 8; taps = the attention mixer's output of layers 20 .. 36): ``dflash_ref.DFlash``
(fp32) against llama.cpp's draft-dflash on llama.cpp's taps (a build with PR #33695 takes the mixer's output, master the
streams' mean: the test compares the drafters on the same taps either way); the model's rounds with it. Its design on the
NPU: ``test_dflash``'s tests of kind "qwen4"."""

from typing import Any

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights
from artlite.model_config import DFlashConfig, QwenConfig, qwen4_gguf, qwen_dflash_of
from models.drafts import Planner
from models.qwen35.qwen import Qwen, wide_tiles
from models.sampling import Sampling
from models.tokenizer import BpeTokenizer

from .. import np_ops
from ..common import ASTRONAUT, essays
from ..goldens.text import golden
from ..model_files import require
from ..numerics import rel, rel_max
from . import dflash_ref
from .qwen4_goldens import MMPROJ

pytestmark = pytest.mark.slow  # the whole 35B on llama.cpp's CPU

NAMES = ("noise_norm", "attn_conv_in", "Qcur", "Kcur", "Vcur", "attn_conv_out", "ffn_inp", "ffn_conv_in", "ffn_out", "ffn_conv_out", "l_out")


def _files() -> tuple[str, str]:
    model = qwen4_gguf()
    require(model)
    path = qwen_dflash_of(model)
    if path is None:
        pytest.skip(f"no DFlash2 drafter of {model}")
    return model, path


def test_config() -> None:
    """The file's drafter: GQA 8:1, causal, the taps of the GDN layers."""
    _, path = _files()
    cfg = DFlashConfig.from_gguf(GGUFFile(path))
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.block, cfg.causal, cfg.taps) == (16, 2, 128, 8, True,
                                                                                        (20, 24, 28, 32, 36))


def test_ref() -> None:
    """The injection, the block's tensors per layer and the selector against llama.cpp on its taps."""
    model, path = _files()
    ids = BpeTokenizer(GGUFFile(model)).encode(essays()[:800])[:96]
    P = 80
    names = "|".join((*NAMES, "inp_g_embeddings", "Kcur_injected", "Vcur_injected", "result_norm", "result_output"))
    g = golden(model, ids, ubatch=len(ids), logits="none", dflash=path, dflash_at=P, dflash_names=names)
    taps = np.ascontiguousarray(g.dflash("taps"))
    d = dflash_ref.DFlash(path, model, 256)
    assert rel_max(d.inject(taps, np.arange(P)), g.dflash("inp_g_embeddings")) < 0.02
    for L in range(d.cfg.layers):
        assert rel_max(d.K[L, :P], np.asarray(g.dflash("Kcur_injected", L))) < 0.04
        assert rel_max(d.V[L, :P], np.asarray(g.dflash("Vcur_injected", L))) < 0.04
    emb = np_ops.f32(d.model.rows("token_embd.weight", [ids[P]] + [d.cfg.mask_token] * (d.cfg.block - 1)))
    out = d.block(emb, P)
    for L in range(d.cfg.layers):
        for n in NAMES:
            # (the conv-in rows: llama.cpp's Q8_K activations through the dynamic coefficients, one channel (1153, a
            # large-norm one) up to 0.8 off where it is ~0.5: 5-6% in RMS, the conv-out rows and the residual within 6%)
            if n.endswith("conv_in"):
                assert rel(out[f"{n}-{L}"], np.asarray(g.dflash(n, L))) < 0.08, (n, L)
            else:
                assert rel_max(out[f"{n}-{L}"], np.asarray(g.dflash(n, L))) < 0.08, (n, L)
    logits = np.asarray(g.dflash("result_output"))
    assert rel_max(out["logits"], logits) < 0.05  # (3.6%: the last layer's residual 5.6% off at its maximum)
    assert (out["logits"].argmax(-1) == logits.argmax(-1)).all()
    k, T = d.cfg.top_k, d.cfg.block
    lat = np.asarray(g["dflash.lattice"])
    drafts = d.walk(lat[:, :k].astype(np.int64), lat[:, k:k + k * k].reshape(T, k, k))
    cand, score = d.lattice(out["logits"], out["gate"], ids[P])
    # the lattices along llama.cpp's walk (its drafts from its own lattice): after each draft that both top-k lists hold,
    # the next scores of the candidates both lists hold within 1 of llama.cpp's (scores up to ~20; measured up to 0.6),
    # 12 of the 16 common at least (14). (Not the walks: ours parts from llama.cpp's at a near tie, or at a candidate
    # past the other list's last, its logit within 0.15 of the boundary.)
    lc, lsc = lat[:, :k].astype(np.int64), lat[:, k:k + k * k].reshape(T, k, k)
    compared = 0
    for i in range(1, T):
        prev = drafts[i - 2] if i > 1 else None
        if prev is not None and not (prev in lc[i - 1] and prev in cand[i - 1]):
            continue
        rl, ro = (0, 0) if prev is None else (list(lc[i - 1]).index(prev), list(cand[i - 1]).index(prev))
        common = set(lc[i].tolist()) & set(cand[i].tolist())
        diff = [score[i, ro, list(cand[i]).index(t)] - lsc[i, rl, list(lc[i]).index(t)] for t in common]
        assert len(common) >= 12 and np.abs(diff).max() < 1, (i, drafts, sorted(common), np.abs(diff).max())
        compared += 1
    assert compared >= T - 2, (compared, drafts)


def test_rounds() -> None:
    """Greedy rounds on a code prompt through the prefill (its records, the drafter's taps from the model's steps): the text of
    one-token steps token for token (a step of S slots is S steps of one), more than 4.5 tokens a round of at most 8 (the
    drafter's design: 5.13)."""
    model, path = _files()
    g = GGUFFile(model)
    tk = BpeTokenizer(g)
    m = Qwen(model, spec_type="draft-dflash", draft_model=path).load(capacity=2048)
    m.lookup = False
    ids = tk.encode("<|im_start|>user\nWrite a Python function that returns the n-th Fibonacci number using memoization, with a "
                    "docstring and two tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    logits = m.forward(ids)
    m.prepare(len(ids))
    out = list(m.generate(logits, 160, Sampling(temp=0.0), ids))
    rounds = len(out) - 1 - m.accepted
    print(f"{len(out)} tokens in {rounds} rounds: {(len(out) - 1) / rounds:.2f} a round")
    m.reset()
    m.DRAFTS = 0
    plain = list(m.generate(m.forward(ids), 160, Sampling(temp=0.0), ids))
    assert out == plain, next(i for i, (a, b) in enumerate(zip(out, plain, strict=True)) if a != b)
    assert m.overlay.SLOTS == 8
    assert (len(out) - 1) / rounds > 4.5, (len(out), rounds)


def test_image_rounds() -> None:
    """Greedy rounds after an image (its tokens in the drafter's cache at their slots, not at their M-RoPE positions),
    then over a second turn: the text of one-token steps on the same design, more than 1.5 tokens a round
    (a description: 2.04)."""
    model, path = _files()
    require(MMPROJ)
    app = Qwen(model, mmproj=MMPROJ, spec_type="draft-dflash", draft_model=path)
    m = app.load(capacity=2048)
    m.lookup = False
    most = m.DRAFTS
    first: list[dict[str, object]] = [{"role": "user", "content": [
        {"type": "image", "image": ASTRONAUT}, {"type": "text", "text": "Describe the image in detail."}]}]
    turns = [first, [*first, {"role": "assistant", "content": "An astronaut on a horse."},
                     {"role": "user", "content": "Write a Python function that returns the colours in it."}]]
    for messages in turns:
        seq = app.chat(messages)
        out: dict[int, list[int]] = {}
        for drafts in (most, 0):
            m.DRAFTS = drafts
            m.reset()
            before = m.accepted
            logits = m.forward(seq)
            m.prepare(len(seq))
            out[drafts] = list(m.generate(logits, 160, Sampling(temp=0.0), seq))
            if drafts:
                rounds = len(out[drafts]) - 1 - (m.accepted - before)
                print(f"{len(seq)} tokens, {len(out[drafts])} in {rounds} rounds: {(len(out[drafts]) - 1) / rounds:.2f} a round")
                assert (len(out[drafts]) - 1) / rounds > 1.5
        a, b = out.values()
        assert a == b, next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), "length")


def test_wide_tiles() -> None:
    """A file whose experts' tiles have more than 16 rows (UD-IQ2_XS: IQ2_XS, IQ2_S, IQ3_XXS) drafts with its MTP block,
    the DFlash2 drafter's design of 8 slots taking tiles of 16 rows at most; asked for, the drafter is refused."""
    model = qwen4_gguf("UD-IQ2_XS")
    _files()
    require(model)
    tiles = {q: wide_tiles(g, QwenConfig.from_gguf(g)) for q in ("UD-IQ2_XS", "UD-IQ4_XS")
             for g in [open_weights(qwen4_gguf(q))]}
    assert tiles == {"UD-IQ2_XS": ["IQ2_S", "IQ2_XS", "IQ3_XXS"], "UD-IQ4_XS": []}, tiles
    with pytest.raises(ValueError, match="tiles of more than 16 rows"):
        Qwen(model, spec_type="draft-dflash")


def _row_bytes(raw: Any, s: int) -> bytes:
    """Slot s's logits of a step as the NPU gave them (a screened head's: its screened bf16 row and the residual its
    exact logits come from)."""
    r = raw[s]
    return r.screened.tobytes() + np.asarray(r.x).tobytes() if hasattr(r, "screened") else np.asarray(r).tobytes()


@pytest.mark.parametrize("P", [2100, 8192])
def test_rounds_exact(monkeypatch: pytest.MonkeyPatch, P: int) -> None:
    """The design of 8 slots (the drafter's), after P tokens of the essays through the prefill (QSA's selection from 2052
    positions on): greedy rounds of random widths (the token and 0 .. 7 of the block's drafts, the drafter in every
    round) give every kept slot the logits of steps of one on the same design, bit for bit."""
    model, path = _files()
    g = GGUFFile(model)
    m = Qwen(model, spec_type="draft-dflash", draft_model=path).load(capacity=P + 160)
    assert m.overlay.SLOTS == 8
    m.lookup = False
    ids = BpeTokenizer(g).encode(essays()[:8 * P])[:P]
    rng = np.random.default_rng(P)
    monkeypatch.setattr(m, "_width", lambda chains: int(rng.integers(0, len(chains) + 1)))
    monkeypatch.setattr(Planner, "choose", lambda self, m, k, *, agree, drafter: None if drafter else 0)
    verify, kept = m._verify, m._kept
    rows: dict[int, bytes] = {}
    slots: dict[int, tuple[int, int]] = {}  # (a kept position's step: its S, its slot)
    last: list[Any] = []
    widths: list[int] = []

    def _verify(tokens: list[int], mtp: bool) -> Any:
        last[:] = [verify(tokens, mtp)]
        widths.append(len(tokens))
        return last[0]

    def _kept(p: int, tokens: list[int], n: int, mtp: bool, won: int = 0) -> None:
        for s in range(n):
            rows[p + s], slots[p + s] = _row_bytes(last[0], s), (widths[-1], s)
        kept(p, tokens, n, mtp, won)

    monkeypatch.setattr(m, "_verify", _verify)
    monkeypatch.setattr(m, "_kept", _kept)
    logits = m.forward(ids)
    m.prepare(len(ids))
    out = list(m.generate(logits, 96, Sampling(temp=0.0), ids))
    drafted, where = dict(rows), dict(slots)
    print(f"steps of S: {np.bincount(widths, minlength=9)[1:].tolist()}")
    rows.clear()
    m.reset()
    m.DRAFTS = 0
    plain = list(m.generate(m.forward(ids), 96, Sampling(temp=0.0), ids))
    same = next((i for i, (a, b) in enumerate(zip(out, plain, strict=False)) if a != b), min(len(out), len(plain)))
    # (position q's row follows the tokens through q: the texts' common start)
    bad = [q for q in sorted(drafted) if q < P + same and drafted[q] != rows[q]]
    assert not bad, (f"{len(bad)} of {len(drafted)} positions differ, the first at {bad[0]} (a step of S {where[bad[0]][0]}, "
                     f"slot {where[bad[0]][1]}): {[(q, *where[q]) for q in bad[:8]]}")
    assert out == plain, same
    assert max(widths) == 8
