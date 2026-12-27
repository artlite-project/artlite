"""Qwen4's prefill on the NPU (``models.qwen35.prefill_hc.HcPrefill``) on a slice of layers (``LAYERS``: GDN layers, the
Engram's among them, and an attention layer; the head mixer after them), from the embeddings and n-gram rows of an
essay's tokens, then decode steps continuing from the state the prefill left, against the same overlay running every
position as a decode step (fp32 residual, hi + lo GEMV inputs: ``test_qwen4_decode``'s design). The chunks: one of 256
or of 512 (two sub-chunks; its last part padding), then one of 64 (its last tokens padding); or QSA's past 2051
positions (``test_prefill_qsa``: window 0's selection, a chunk up to its end, window 1's); or an MoE size between 2048
and 4096 from position 0 past 2051 (``test_prefill_size``). Gates:

- the head mixer's output (the LM head's input) of every prompt token within ``HEAD_TOL`` (token-relative RMS over the
  tokens) of the decode path's; the logits of the chunks' last tokens (``QwenOverlay.logits_of``) within ``LOGIT_TOL``;
- the decode steps' logits after the prefill within ``CONT_TOL`` of the decode-only path's (the error the prefill left
  in the caches and states; the decode path is deterministic, so against none);
- the attention layer's QSA keys of every block after the decode steps (the prefill's records, the blocks the steps
  pooled from the rings the prefill left) within ``KEY_TOL`` of the decode path's (QSA's: ``QSA_KEY_TOL``).

The bounds sit above the measured errors (head rms 4.0-4.5%, max 29%; a chunk's last logits 2.2-7.7%, as its token's
head input; decode after 1.0-2.1%; keys max 4.6%, the rings' blocks 1.3-1.7%; QSA's 4296 tokens: head rms 4.0%, its
chunks' means 3.2-3.6% as the first's 3.6%, last logits 2.6-4.2%, decode after 2.1%, keys mean 2.0% and max 7.2%, at the
tail of the head inputs' tokens; the 2304 and 3840 chunks: head rms 4.0-4.1%, decode after 1.6-1.7%, keys max 7.2%), which move with the slice's routing: the prefill's GEMMs read bfp16 panels (~1.4% rms
a projection: a block input 1.2% after layer 0, the MoE input 2.1%) and the decode's hi + lo inputs, the HC gates are
bytes (rms 0.0013 of a sigmoid, below their GEMM's ~0.003), and the MoE layers flip near-tied experts (the largest token
errors, as ``test_prefill``'s 35B-A3B: up to 14% at such tokens); the model's KL decides."""

import itertools
import re

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.engram import Engram
from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen4_gguf

from .. import skeletons
from ..common import check_param_ranges, essay, essays, sized
from ..llama_cpp import QWEN4, llama_tokenize, require_name
from ..model_files import require

MODEL = qwen4_gguf()
LAYERS = [0, 1, 2, 3]  # (GDN layers, the Engram's (1) among them, an attention layer)
N2, K = 45, 8  # (a chunk of N2 in 64 after the first chunk, then K decode steps)
N3 = 200  # (QSA: the tokens of window 1's chunk)
HEAD_TOL, LOGIT_TOL, CONT_TOL, KEY_TOL = 0.075, 0.09, 0.025, 0.05
QSA_KEY_TOL = 0.025, 0.075  # (QSA's: the keys' mean and max over its 1074 blocks)


def token_rel(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Per token (row) the relative error."""
    g, w = (np.asarray(v, np.float64).reshape(len(got), -1) for v in (got, want))
    return np.linalg.norm(g - w, axis=1) / np.linalg.norm(w, axis=1)


def _head_rows(ov: object, S: int) -> np.ndarray:
    """The step's LM head inputs (S, hidden) fp32 (the head mixer's output, bf16)."""
    rows = ov.phase_rows((-1, "lm"), ov.sp(S, (-1, "lm")), slice(0, S))[:, :ov.H]
    return np.ascontiguousarray(rows).view(bfloat16).astype(np.float32)


def _paths(tokens: np.ndarray, chunks: list[tuple[int, int, int]], *, sizes: tuple[int, ...],
           max_positions: int) -> tuple[np.ndarray, ...]:
    """The slice's prompt of P tokens through the prefill's chunks (p0, n, T) then K decode steps, and every position
    as a decode step: per prompt token the head inputs' error, per chunk its last logits', per step after the prefill
    its logits', per block of the attention layers the QSA keys' (``token_rel``)."""
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill_hc import HcPrefill

    g = GGUFFile(MODEL)
    P = sum(n for _, n, _ in chunks)
    x = g.rows("token_embd.weight", tokens)
    ov = QwenOverlay(g, layers=LAYERS, vocab=512, max_positions=max_positions)
    emb = Engram(g, ov.cfg.engram).embed(tokens)
    pf = sized(HcPrefill, sizes)(ov).compile()
    assert check_param_ranges(pf)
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
    for t0, n, T in chunks:
        pf.run(x[t0:t0 + n], t0, T, engram=emb[t0:t0 + n])
        got_h.append(pf.hidden(0, n))
        got_lg.append(np.asarray(ov.logits_of(pf.hidden(n - 1)[0]), np.float32))
    _, cont_lg = decode(P, P + K)
    keys = np.concatenate([token_rel(ov.qsa.keys(L, nb), want_k[L]) for L in att])
    head = token_rel(np.concatenate(got_h), want_h[:P])
    last = token_rel(np.stack(got_lg), want_lg[[t0 + n - 1 for t0, n, _ in chunks]])
    cont = token_rel(cont_lg, want_lg[P:])
    at = np.cumsum([0] + [n for _, n, _ in chunks])
    print(f"head inputs: rms {np.sqrt((head ** 2).mean()):.4f} max {head.max():.4f}, per chunk "
          f"{[round(float(head[a:b].mean()), 4) for a, b in itertools.pairwise(at)]}; last logits {last}; "
          f"decode after the prefill {cont.mean():.4f}; QSA keys mean {keys.mean():.4f} max {keys.max():.4f} (blocks "
          f"{P // 4 - 1}, {P // 4}: {keys[P // 4 - 1:P // 4 + 1]})")
    return head, last, cont, keys


class _Types(GGUFFile):
    """The model's skeleton (host only: no weights) with the tensors whose names match a pattern in another type."""

    def __init__(self, types: dict[str, str]):
        super().__init__(skeletons.path(MODEL))
        for n, (dims, _, *rest) in self.tensor_info.items():
            for pattern, qtype in types.items():
                if re.search(pattern, n):
                    self.tensor_info[n] = (dims, qtype, *rest)


@pytest.mark.parametrize("types", [
    {r"ple_(key|value)": "Q3_K"}, {r"hc_(attn|ffn)_down": "IQ4_XS", r"[0-4]\.hc_ffn_down": "Q5_K"},
    {r"hc_attn_up": "IQ3_S", r"hc_ffn_up": "Q3_K"}, {r"ffn_down_shexp": "Q3_K"},
    {r"ffn_down_shexp": "IQ3_XXS"}, {r"exps": "Q6_K", r"ffn_gate_exps": "Q4_K", r"ffn_(gate|up|down)_shexp": "Q8_0"},
    {r"exps": "Q6_K", r"(gate|up)_exps": "Q5_K",
     r"attn_(q|k|v|output|gate|qkv)\.|ssm_(out|alpha|beta)|_shexp|hc_|ple|^output\.": "Q8_0"}],
    ids=["engram-Q3_K", "down-IQ4_XS-Q5_K", "up-IQ3_S-Q3_K", "shared-down-Q3_K", "shared-down-IQ3_XXS",
         "experts-Q4_K-Q6_K", "few-types"])
def test_type_mixes(types: dict[str, str]) -> None:
    """(host only) Files whose tensors have other types than unsloth's (llama-quantize's K-quants, imatrix mixes): the
    decode design, all its formats code pages, and the prefill's operators of every chunk size plan and render: the
    Engram's rows at one pitch in every sub-chunk's size, the mixers' downs and ups (tiles of more than 16 rows: fewer a
    pass), the shared expert's down in theirs, the experts' gate and up of two."""
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill_hc import HcPrefill

    ov = QwenOverlay(_Types(types), layers=LAYERS, vocab=512, max_positions=8192)
    assert ov.op.paged == tuple(sorted(ov.image.formats()))
    assert ov.op.pg_split  # (however few the formats: one memtile channel's BDs do not hold their pages and the helper's)
    pf = HcPrefill(ov)
    for op in {id(op): op for rl in pf.runlists.values() for op, *_ in rl}.values():
        assert op.kernel_source() is not None


@pytest.mark.parametrize("N1, T1", [(192, 256), (288, 512)], ids=["sub", "two-subs"])
def test_prefill_slice(N1: int, T1: int) -> None:
    """(module docstring; the first chunk N1 tokens in T1: one sub-chunk, or two, the second partly padding)"""
    require(MODEL)
    require_name(QWEN4)
    tokens = np.asarray(llama_tokenize(MODEL, essay("apple.txt")), np.int32)[:N1 + N2 + K]
    head, last, cont, keys = _paths(tokens, [(0, N1, T1), (N1, N2, 64)], sizes=(64, 128, 256, 512), max_positions=1024)
    assert np.sqrt((head ** 2).mean()) < HEAD_TOL and last.max() < LOGIT_TOL and cont.mean() < CONT_TOL
    assert keys.max() < KEY_TOL


def test_prefill_qsa() -> None:
    """(module docstring) QSA's chunks past 2051 positions: the essays' first 2048 tokens in a chunk of 2048 (every key
    attended), 1984 in another (window 0's selection, ``HcPrefill``'s ("qsa", 2048): its padding past the window),
    64 in 256 up to the window's end, then N3 in 256 in window 1 (("qsa2", 256))."""
    require(MODEL)
    require_name(QWEN4)
    chunks = [(0, 2048, 2048), (2048, 1984, 2048), (4032, 64, 256), (4096, N3, 256)]
    P = sum(n for _, n, _ in chunks)
    tokens = np.asarray(llama_tokenize(MODEL, essays()[:5 * (P + K)]), np.int32)[:P + K]
    head, last, cont, keys = _paths(tokens, chunks, sizes=(256, 2048), max_positions=8192)
    assert np.sqrt((head ** 2).mean()) < HEAD_TOL and last.max() < LOGIT_TOL and cont.mean() < CONT_TOL
    assert keys.mean() < QSA_KEY_TOL[0] and keys.max() < QSA_KEY_TOL[1]


@pytest.mark.parametrize("T", [2304, 3840])
def test_prefill_size(T: int) -> None:
    """(module docstring) A chunk of ``MOE_SIZES`` between 2048 and 4096 (9 and 15 sub-chunks): T - 96 tokens from
    position 0 (its queries past 2051 on window 0's selection), then N2 in 128."""
    require(MODEL)
    require_name(QWEN4)
    chunks = [(0, T - 96, T), (T - 96, N2, 128)]
    P = sum(n for _, n, _ in chunks)
    tokens = np.asarray(llama_tokenize(MODEL, essays()[:5 * (P + K)]), np.int32)[:P + K]
    head, last, cont, keys = _paths(tokens, chunks, sizes=(128, T), max_positions=8192)
    assert np.sqrt((head ** 2).mean()) < HEAD_TOL and last.max() < LOGIT_TOL and cont.mean() < CONT_TOL
    assert keys.mean() < QSA_KEY_TOL[0] and keys.max() < QSA_KEY_TOL[1]


def test_prefill_pool() -> None:
    """The slice on an image of an expert pool (``artlite.moe.pool``: 64 of each layer's 256 experts in slots, the
    others through the ring of two layers' runs; the slots settled to each chunk's most used) against the resident
    image: chunks of 416 random tokens in 512 (packed ahead) and 216 in 256 (at each layer's routing), two decode
    steps of 4, a chunk of 45 in 64, two decode steps; the head inputs of every prompt token and the steps' logits bit
    for bit."""
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill_hc import HcPrefill

    require(MODEL)
    g = GGUFFile(MODEL)
    plan = [("chunk", 0, 416, 512), ("chunk", 416, 216, 256), ("steps", 632, 8, 0), ("chunk", 640, 45, 64),
            ("steps", 685, 8, 0)]
    P = 693
    tokens = np.random.default_rng(3).integers(0, 50000, P).astype(np.int32)
    x = g.rows("token_embd.weight", tokens)
    runs, stats = [], None
    for pool in (0, 64):
        ov = QwenOverlay(g, layers=LAYERS, vocab=512, max_positions=1024,
                         image=QwenImage(g, layers=LAYERS, vocab=512, pool=pool))
        emb = Engram(g, ov.cfg.engram).embed(tokens)
        pf = sized(HcPrefill, (64, 256, 512))(ov).compile()
        ov.load()
        pf.bind()
        ov.reset()
        out = []
        for kind, t0, n, T in plan:
            if kind == "chunk":
                pf.run(x[t0:t0 + n], t0, T, engram=emb[t0:t0 + n])
                out.append(pf.hidden(0, n).copy())
            else:
                for t in range(t0, t0 + n, 4):
                    out.append(np.asarray(ov.step(x[t:t + 4], t, logits=True, engram=emb[t:t + 4]), np.float32))
        runs.append(out)
        stats = ov.expert_pool and ov.expert_pool.stats()
        ov.dev = None
    bad = [i for i, (a, b) in enumerate(zip(*runs, strict=True)) if not np.array_equal(a, b)]
    print(stats)
    assert not bad, f"outputs {bad} (chunks and steps in order) differ from the resident image's"


def test_prefill_group() -> None:
    """Chunks of an expert pool's prompt layer-major in groups of two (``HcPrefill.run_group``: each chunk on its copies
    of the carried buffers, the pool's visits routed per chunk and packed once) against the same chunks one at a time:
    an essay's 1024 + 1024 tokens from position 0, 8 decode steps of 4, then 1024 + 416 in 512 from 2080 (QSA's past
    2051; the GDN states' half the steps left), 2 decode steps; each group's last head inputs, the steps' logits and
    the attention layer's QSA keys bit for bit."""
    from models.qwen35.image import QwenImage
    from models.qwen35.overlay import QwenOverlay
    from models.qwen35.prefill_hc import HcPrefill

    require(MODEL)
    require_name(QWEN4)
    plan = [[(0, 1024, 1024), (1024, 1024, 1024)], (2048, 32), [(2080, 1024, 1024), (3104, 416, 512)], (3520, 8)]
    P = 3528
    g = GGUFFile(MODEL)
    tokens = np.asarray(llama_tokenize(MODEL, essays()[:5 * P]), np.int32)[:P]
    x = g.rows("token_embd.weight", tokens)
    runs, stats = [], []
    for together in (False, True):
        ov = QwenOverlay(g, layers=LAYERS, vocab=512, max_positions=8192,
                         image=QwenImage(g, layers=LAYERS, vocab=512, pool=64))
        emb = Engram(g, ov.cfg.engram).embed(tokens)
        pf = sized(HcPrefill, (512, 1024))(ov).compile()
        assert pf.together == 2
        ov.load()
        pf.bind()
        ov.reset()
        out = []
        for part in plan:
            if isinstance(part, tuple):  # (decode steps of 4)
                t0, n = part
                for t in range(t0, t0 + n, 4):
                    out.append(np.asarray(ov.step(x[t:t + 4], t, logits=True, engram=emb[t:t + 4]), np.float32))
            elif together:
                pf.run_group([(x[t0:t0 + n], n, T) for t0, n, T in part], part[0][0],
                             engram=[emb[t0:t0 + n] for t0, n, _ in part])
            else:
                for t0, n, T in part:
                    pf.run(x[t0:t0 + n], t0, T, engram=emb[t0:t0 + n])
            if isinstance(part, list):
                out.append(pf.hidden(0, part[-1][1]).copy())
        out += [ov.qsa.keys(L, P // 4) for L in LAYERS if ov.cfg.attention[L]]
        runs.append(out)
        stats.append(ov.expert_pool.stats())
        ov.dev = None
    bad = [i for i, (a, b) in enumerate(zip(*runs, strict=True)) if not np.array_equal(a, b)]
    print(*stats, sep="\n")
    assert not bad, f"outputs {bad} (groups, steps, keys) differ from the chunks' one at a time"


if __name__ == "__main__":
    pytest.main([__file__, "-s"])
