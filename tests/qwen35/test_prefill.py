"""The qwen35 prefill ELFs (models/qwen35/prefill.py) on a slice of four layers in the middle of a model (three GDN
layers and a full-attention layer), fed llama.cpp's residual stream before the slice (prompt mode): a chunk of two
sub-chunks (the second mostly padding), then chunks of the two ``SMALL`` sizes (the last with padding tokens), against
llama.cpp's residual after the slice; then decode steps (the overlay) continuing from the state the prefill left (KV cache, GDN states, conv
states), against llama.cpp and against the same overlay running every position as a decode step. ggml-org's
Qwen3.6-35B-A3B Q4_K_M: its Q8_0 shared experts. Occamy 1.0 APEX: its
IQ3_XXS experts (layers 20 .. 23). unsloth's Qwen3.8-27B UD-IQ4_XS: layers 12 .. 15, gate /
up in IQ2_XS + IQ3_S, Q3_K + IQ3_XXS, IQ2_S, IQ3_XXS + IQ2_S (GEMMs of two weight streams); UD-IQ3_XXS: layers 12 .. 15,
IQ1_S and IQ1_M down and gate / up projections (gate / up in two formats with IQ2_XS and IQ2_XXS)."""


import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig

from ..common import check_param_ranges, essay, sized
from ..goldens.text import golden
from ..llama_cpp import llama_tokenize
from ..model_files import require, size_gguf
from ..numerics import rel_max


def test_prefill_group() -> None:
    """Qwen3.6-35B-A3B's first layers (to its first attention layer) on an image of an expert pool of 64 slots a layer:
    chunks layer-major in groups of two (``QwenPrefill.run_group``: each chunk on its copies of the residual and the
    panels, the pool's visits routed per chunk and packed once) against the same chunks one at a time, 512 + 512 random
    tokens from position 0, 32 decode steps, then 512 + 416 in 512 (the GDN states' half the steps left), 4 decode
    steps; each group's last outputs and the steps' residual bit for bit."""
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill import QwenPrefill

    path = size_gguf("35B-A3B")
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    layers = list(range(cfg.attention.index(True) + 1))
    plan = [[(0, 512, 512), (512, 512, 512)], (1024, 32), [(1056, 512, 512), (1568, 416, 512)], (1984, 4)]
    P = 1988
    x = g.rows("token_embd.weight", [int(t) for t in np.random.default_rng(5).integers(0, 50000, P)])
    runs, stats = [], []
    for together in (False, True):
        ov = QwenOverlay(g, layers=layers, vocab=512, max_positions=2560,
                         image=QwenImage(g, cfg, layers=layers, vocab=512, pool=64))
        pf = sized(QwenPrefill, (512,))(ov).compile()
        assert pf.together == 2
        ov.load()
        pf.bind()
        ov.reset()
        out = []
        for part in plan:
            if isinstance(part, tuple):  # (decode steps of one token)
                for t in range(part[0], sum(part)):
                    ov.step(x[t], t, logits=False)
                    out.append(ov.hidden(-1).copy())
                continue
            if together:
                pf.run_group([(x[t0:t0 + n], n, T) for t0, n, T in part], part[0][0])
            else:
                for t0, n, T in part:
                    pf.run(x[t0:t0 + n], t0, T)
            out.append(pf.hidden(0, part[-1][1]).copy())
        runs.append(out)
        stats.append(ov.expert_pool.stats())
        ov.dev = None
    bad = [i for i, (a, b) in enumerate(zip(*runs, strict=True)) if not np.array_equal(a, b)]
    print(*stats, sep="\n")
    assert not bad, f"outputs {bad} (groups, steps) differ from the chunks' one at a time"


@pytest.mark.parametrize(("size", "La"), [("9B", 0), ("9B-mtp", 0), ("27B", 0), ("1B", 0), ("35B-A3B", 0),
                                         ("35B-A3B-ggml", 0), ("occamy", 0), ("kev", 0), ("ud-iq4xs", 15),
                                         pytest.param("ud-iq3xxs", 15, marks=pytest.mark.slow)],
                         ids=["9B", "9B-mtp", "27B", "1B", "35B-A3B", "35B-A3B-ggml", "occamy", "kev", "ud-iq4xs",
                              "ud-iq3xxs"])
def test_prefill_slice(size: str, La: int) -> None:
    """(La: the slice's attention layer, its last; 0: the one in the middle)"""
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill import QwenPrefill

    path = size_gguf(size)
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    La = La or [i for i, a in enumerate(cfg.attention) if a][cfg.attention.count(True) // 2]
    layers = list(range(La - 3, La + 1))
    n1, n2, n3, K = 288, 32, 45, 6  # (the chunks' valid tokens: n1 of 512, n2 of 64, n3 of 128; then K decode steps)
    P = n1 + n2 + n3
    tokens = llama_tokenize(path, essay("apple.txt"))[:P + K]
    moe = bool(g.arch_meta("expert_count"))
    G = golden(path, tokens, layers=(layers[0] - 1, *layers) if moe else (layers[0] - 1, La),
                   names="l_out|ffn_moe_logits" if moe else "l_out", logits="none")
    x_in = np.asarray(G["l_out", layers[0] - 1], np.float32)
    want = np.asarray(G["l_out", La], np.float32)
    # (the caches end one 64-token chunk past the 512 one: the later chunks start where a 512 chunk would overrun them,
    # the attentions' and preps' shared offsets within their arguments' padding, ``kv_pad``)
    ov = QwenOverlay(g, layers=layers, vocab=512, max_positions=576)
    pf = sized(QwenPrefill, (64, 128, 512))(ov).compile()
    assert check_param_ranges(pf)
    ov.load()
    pf.bind()

    def x(t0: int, n: int) -> np.ndarray:
        return x_in[t0:t0 + n]

    err = []
    for t0, n, T in [(0, n1, 512), (n1, n2, 64), (n1 + n2, n3, 128)]:
        pf.run(x(t0, n), t0, T)
        got = pf.hidden(0, n)
        err += [rel_max(got[i], want[t0 + i]) for i in range(n)]
    cont = []
    for t in range(P, P + K):
        ov.step(x(t, 1)[0], t, logits=False)
        cont.append(rel_max(ov.hidden(-1), want[t]))
    ov.reset()
    dec = []
    for t in range(P + K):
        ov.step(x(t, 1)[0], t, logits=False)
        if t >= P:
            dec.append(rel_max(ov.hidden(-1), want[t]))
    err = np.asarray(err)
    # (the prefill GEMMs multiply bfp16 activations by the weights dequantized to bfp16: ~1.4% rms per projection vs
    # the decode GEMV's bf16 x, which adds 0.2-0.6% to the decode path's mean error (9B 0.34 -> 0.79%, 27B 0.45 -> 0.62%,
    # 1B 1.26 -> 1.69%: llama.cpp's own noise is ~3x the 9B's, Kev 0.62 -> 1.25%); 9B: max 6.4%, an outlier dimension
    # cancelling in layer 19; 35B-A3B: mean 1.8%, the experts' two
    # GEMMs and routing flips: x ~1% off changes a few % of the top-8 sets per layer, and a token whose 8th and 9th
    # logits nearly tie in a layer of the slice may take another expert in either run (up to 14% at one such token;
    # the NPU's own prefill and decode paths up to 10% apart at one), so the largest error is over the tokens llama.cpp
    # routes clearly: the 8th / 9th gap above 0.01 in every layer (2 / 3 of them; max 7%))
    clear = np.ones(P, bool)
    if moe:
        clear = np.min([np.diff(np.sort(np.asarray(G["ffn_moe_logits", L], np.float32), 1)[:, -9:-7], axis=1)[:, 0]
                        for L in layers], 0)[:P] > 0.01
    print(f"{size} layers {layers}: prefill error mean {np.mean(err):.4f} max {np.max(err):.4f} (sub-chunk 2 mean "
          f"{np.mean(err[256:n1]):.4f}, chunks 2, 3 mean {np.mean(err[n1:n1 + n2]):.4f}, {np.mean(err[n1 + n2:]):.4f}); "
          f"decode after the prefill "
          f"{np.mean(cont):.4f}, decode only {np.mean(dec):.4f}; median {np.median(err):.4f}, p95 "
          f"{np.percentile(err, 95):.4f}, above 5%: {int((err > 5e-2).sum())} of {len(err)}"
          + (f"; clearly routed {int(clear.sum())}: max {np.max(err[clear]):.4f}" if moe else ""))
    if moe:
        assert np.max(err[clear]) < 0.12 and np.mean(err) < 2.4 * np.mean(dec)
    else:
        assert np.max(err) < 8e-2 and np.mean(err) < np.mean(dec) + 8e-3
    assert np.mean(cont) < 1.5 * np.mean(dec) + 2e-3


@pytest.mark.parametrize("case", ["qwen3.5-0.8B-paro", "qwen3.8-27B-paro-int5", "qwen3.8-27B-paro",
                                  "qwen3.6-35B-A3B-paro"], ids=["0.8B", "27B", "27B-int4", "35B-A3B"])
def test_prefill_paro(case: str) -> None:
    """Qwen3.5-0.8B-PARO (a checkpoint directory: each projection on its rotated copy of its input, ``prefill.rotate``)
    up to its first full-attention layer: a chunk of two sub-chunks (the second part padding), then a chunk of 128 (the
    last tokens padding), from the embeddings, against llama.cpp on its pseudo-quantized GGUF (``goldens.paro``); then
    decode steps continuing from the state the prefill left, against llama.cpp and against the overlay running every
    position as a decode step. Qwen3.8-27B-PARO-int5: its P5_128 gate and up as rows (``prefill.gemm.plan_gate_up_rows``,
    down's rotation in ``rows`` mode), against llama.cpp on its first layers (F16); Qwen3.8-27B-PARO (int4): its P4_128
    gate and up in separate GEMMs at both sub-chunk sizes (both copies' A strip of 2 x 5120 columns stays in the
    memtile at 128 tokens, not at 256: ``plan_gate_up_pair``'s ``dual_T``); Qwen3.6-35B-A3B-PARO: its MoE layers
    (``moe.prefill``'s PARO path: the experts' h rotated in their slots, ``moe.slot_rot``). (Measured: 0.8B prefill mean
    1.7%, max 12.3% (one token: its GDN gates' a / b rows, folded into gin_z's copy, through exp; 7.1% with the fold
    against the exact transform, at the same KL), 27B 0.6% and 2.5%, 27B int4 0.5% and 1.8%, 35B-A3B 0.6% and 3.3% (its
    routing: near ties of the router's logits from inputs 0.5% off flip a token's experts): bfp16 GEMM inputs against
    the decode's bf16 ones, whose error is 0.5%; the decode after the prefill as close as the decode alone, over 16
    tokens.)"""
    from artlite.hf_model import HfModel
    from artlite.model_config import checkpoint
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill import QwenPrefill

    from ..goldens.paro import PseudoGguf

    path = checkpoint(case)
    require(path)
    g = HfModel(path)
    La = QwenConfig.from_gguf(g).attention.index(True)
    ref = PseudoGguf(path) if "0.8B" in case else PseudoGguf(path, f16=True, layers=La + 2)
    n1, n2, K = 288, 100, 16
    P = n1 + n2
    tokens = ref.tokenize(essay("apple.txt"))[:P + K]
    want = np.asarray(golden(ref, tokens, layers=("g", La), names="l_out", logits="none")["l_out", La], np.float32)
    emb = g.rows("token_embd.weight", tokens)
    ov = QwenOverlay(g, layers=list(range(La + 1)), vocab=512, max_positions=1024)
    pf = sized(QwenPrefill, (128, 512))(ov).compile()
    ov.load()
    pf.bind()
    err = []
    for t0, n, T in [(0, n1, 512), (n1, n2, 128)]:
        pf.run(emb[t0:t0 + n], t0, T)
        got = pf.hidden(0, n)
        err += [rel_max(got[i], want[t0 + i]) for i in range(n)]

    def steps(t0: int) -> list[float]:
        out = []
        for t in range(t0, P + K):
            ov.step(emb[t:t + 1], t, logits=False)
            if t >= P:
                out.append(rel_max(ov.hidden(-1), want[t]))
            ov.accept(1)
        return out

    cont = steps(P)
    ov.reset()
    dec = steps(0)
    print(f"prefill error mean {np.mean(err):.4f} max {np.max(err):.4f}; decode after the prefill {np.mean(cont):.4f}, "
          f"decode only {np.mean(dec):.4f}")
    assert np.max(err) < 1.5e-1 and np.mean(err) < 2.2e-2
    assert np.mean(cont) < 1.5 * np.mean(dec) + 2e-3
