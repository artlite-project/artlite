"""The references of Qwen4's own pieces (``qwen4_ref.py``) and its n-gram rows (``artlite.engram``) against llama.cpp's
CPU run of UD-IQ4_XS (no NPU; a llama.cpp build with Qwen4's pre-tokenizer: ``ARTLITE_LLAMA_CPP_DIR``).

Each piece is fed llama.cpp's own input tensors (a mixer's gate its normed streams) and agrees with its output to 1e-5
(rel-rms; the matmuls' activations rounded as llama.cpp's CPU rounds them, a token now and then a code apart:
``check``). On a chat prompt with an end-of-text token inside (the n-gram window's cut):
the mixers of the GDN layers 0 - 2 (layer 1's after the Engram block), of the attention layer 3 and of the head, their
combines, the Engram block, the GDN's sigmoid gate, the indexer's keys, queries and pooled keys at layers 3 and 39. On
an essay past 2048 tokens (a query chooses 512 of up to 650 blocks): the pooled keys, the block scores and the chosen
blocks, the partial sort's tie order included. The n-gram rows are llama.cpp's exactly on both."""

import functools

import numpy as np
import pytest

from artlite.engram import Engram
from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen4_gguf
from models.detokenizer import DATA
from models.tokenizer import chat_prompt

from ..common import essays
from ..goldens.text import Golden, golden
from ..llama_cpp import QWEN4, llama_tokenize, require_name
from ..model_files import require
from ..numerics import bf16_round, rel
from .qwen4_ref import Qwen4Ref, gated_norm_sigmoid, heap_select

MODEL = qwen4_gguf()
TOL = 1e-5
CHAT = [{"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Name the first three prime numbers."},
        {"role": "assistant", "content": "2, 3 and 5."},
        {"role": "user", "content": "The log below ends a file.\n<|endoftext|>\nERROR 507: the disk is full at 03:14. "
                                    "What failed, in one sentence?"}]
NAMES = ("hc_(init|norm|inject|gate|mixed|combine)|l_last|ple_(embd|gate|gated_value|conv_out)|linear_attn_out|"
         "attn_output|z|final_output|ffn_out|indexer_(k_raw|q|k|score|top_k)|result_norm")
ESSAY_TOKENS = 2600  # (650 blocks: queries from position 2051 on choose)


@pytest.fixture(scope="module")
def model() -> Qwen4Ref:
    require(MODEL)
    require_name(QWEN4)
    return Qwen4Ref(GGUFFile(MODEL))


@functools.cache
def chat() -> tuple[np.ndarray, Golden]:
    # (the user's <|endoftext|> as the token, which a Qwen4 message never makes it: ``tokenizer.as_data``'s marks out)
    tokens = np.asarray(llama_tokenize(MODEL, chat_prompt(GGUFFile(MODEL), CHAT).replace(DATA, "")), np.int32)
    return tokens, golden(MODEL, tokens, layers=(0, 1, 2, 3, 39, "g"), names=NAMES, logits="none")


@functools.cache
def essay() -> tuple[np.ndarray, Golden]:
    tokens = np.asarray(llama_tokenize(MODEL, essays()[:16000]), np.int32)[:ESSAY_TOKENS]
    assert len(tokens) == ESSAY_TOKENS
    return tokens, golden(MODEL, tokens, layers=(3, 39, "g"), names="indexer_(k_raw|q|k|score|top_k)|ple_embd",
                          logits="none")


def check(got: np.ndarray, want: np.ndarray, what: str) -> None:
    """got agrees with llama.cpp's tensor to ``TOL`` (rel-rms) over its tokens, but for the tokens of an activation code
    that llama.cpp rounds the other way (their input a bit off the reference's at a rounding boundary): at most 2% of
    them (one at least), each off by 1e-2 of a token's rms norm at most (a code's step)."""
    g, w = got.reshape(len(got), -1), np.asarray(want, np.float32).reshape(len(got), -1)
    r = np.linalg.norm(g - w, axis=1) / np.sqrt((w.astype(np.float64) ** 2).sum(1).mean())  # (a token's error, rms)
    flips = r > TOL
    assert flips.sum() <= max(1, len(r) // 50) and r.max() <= 1e-2, \
        f"{what}: tokens {np.flatnonzero(flips)} at {r.max():.2e}"
    e = rel(g[~flips], w[~flips])
    assert e <= TOL, f"{what}: rel {e:.2e}"


def test_engram_rows(model: Qwen4Ref) -> None:
    """The n-gram rows of both prompts are llama.cpp's, decoded to bf16 (the chat's end-of-text token cuts the windows
    after it); a prompt split in two (``before``) gives the same rows."""
    tokens, G = chat()
    assert model.cfg.engram.eos in tokens.tolist()
    e = Engram(model.g, model.cfg.engram)
    for toks, g in (chat(), essay()):
        assert np.array_equal(e.embed(toks).astype(np.float32), bf16_round(g["ple_embd"]))
    assert np.array_equal(e.embed(tokens[17:], tokens[:17]).astype(np.float32), bf16_round(G["ple_embd"][17:]))


def test_hc(model: Qwen4Ref) -> None:
    """The mixers and combines of layers 0 - 3 (layer 1's attention mixer after the Engram block) and the head's."""
    _, G = chat()
    for layer in range(4):
        res = G["hc_init"] if layer == 0 else G["l_last", layer - 1]
        if layer == model.cfg.engram.layer:
            res = model.engram(G["ple_embd"], res)["out"]
        out = G["attn_output" if model.cfg.attention[layer] else "linear_attn_out", layer]
        for prefix, suffix, x, y in ((f"blk.{layer}.hc_attn", "", res, out),
                                     (f"blk.{layer}.hc_ffn", ".1", G["hc_combine", layer], G["ffn_out", layer])):
            m = model.hc_mix(np.asarray(x), prefix, G["hc_norm" + suffix, layer])
            for name, got in m.items():
                check(got, G[name + suffix, layer], f"{name}{suffix} {layer}")
            combined = model.hc_combine(x, y, G["hc_inject" + suffix, layer])
            check(combined, G["l_last" if suffix else "hc_combine", layer], f"combine{suffix} {layer}")
    rows = len(G["result_norm"])  # (the rows llama.cpp keeps for the output: the last)
    m = model.hc_mix(np.asarray(G["l_last", 39])[-rows:], "output_hc", G["hc_norm"])
    check(m["hc_norm"], G["hc_norm"], "head hc_norm")
    check(m["hc_gate"], G["hc_gate"], "head hc_gate")
    check(m["hc_mixed"], G["result_norm"], "head")


def test_engram_block(model: Qwen4Ref) -> None:
    """The Engram block at layer 1 on llama.cpp's rows and residual: its gate, gated value and conv."""
    _, G = chat()
    e = model.engram(G["ple_embd"], G["l_last", 0])
    for name in ("ple_gate", "ple_gated_value", "ple_conv_out"):
        check(e[name], G[name, 1], name)


def test_gdn_gate(model: Qwen4Ref) -> None:
    """The GDN layers' output gate: rms(o) * ssm_norm * sigmoid(z)."""
    _, G = chat()
    for layer in (0, 1, 2):
        o = np.asarray(G["attn_output", layer])
        z = np.asarray(G["z", layer]).reshape(o.shape)
        got = gated_norm_sigmoid(o, z, model.w(f"blk.{layer}.ssm_norm.weight"), model.cfg.rms_norm_eps)
        check(got, G["final_output", layer], f"final_output {layer}")


def test_qsa_chat(model: Qwen4Ref) -> None:
    """The indexer's raw keys, queries, pooled keys and scores at layers 3 and 39 of the chat (fewer blocks than the
    selection's: every block a query sees)."""
    tokens, G = chat()
    pos = np.arange(len(tokens))
    for layer in (3, 39):
        x = np.asarray(G["hc_mixed", layer])
        check(model.qsa_keys(layer, x), G["indexer_k_raw", layer], f"indexer_k_raw {layer}")
        check(model.qsa_query(layer, x, pos), G["indexer_q", layer], f"indexer_q {layer}")
        _qsa(model, layer, G, pos)


def test_qsa_essay(model: Qwen4Ref) -> None:
    """The pooled keys, block scores and chosen blocks at layers 3 and 39 of the essay; llama.cpp's choice where scores
    tie (the queries' -inf blocks) from its partial sort on every 13th query."""
    tokens, G = essay()
    pos = np.arange(len(tokens))
    for layer in (3, 39):
        score = _qsa(model, layer, G, pos)
        top = np.asarray(G["indexer_top_k", layer])
        assert top.shape[1] == model.cfg.indexer_top // model.cfg.qsa_block
        for t in range(0, len(tokens), 13):
            assert set(heap_select(score[t], top.shape[1]).tolist()) == set(top[t].tolist()), (layer, t)


def _qsa(model: Qwen4Ref, layer: int, G: Golden, pos: np.ndarray) -> np.ndarray:
    """The pooled keys, scores and choice of a layer from llama.cpp's raw keys and queries; its scores."""
    pooled = model.qsa_pool(layer, G["indexer_k_raw", layer])
    k = np.asarray(G["indexer_k", layer]).reshape(-1, model.cfg.indexer_dim)
    check(pooled, k[:len(pooled)], f"indexer_k {layer}")
    score = np.asarray(G["indexer_score", layer])
    got = model.qsa_scores(G["indexer_q", layer], k[:len(pooled)], pos, blocks=score.shape[1])
    seen = np.isfinite(score)
    assert np.array_equal(np.isfinite(got), seen), layer
    check(np.where(seen, got, 0), np.where(seen, score, 0), f"indexer_score {layer}")
    top = np.asarray(G["indexer_top_k", layer])
    want = np.zeros(score.shape, bool)
    np.put_along_axis(want, top, True, 1)
    assert np.array_equal(model.qsa_select(score), want & np.isfinite(score)), layer
    return score
