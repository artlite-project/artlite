"""The MiniCPM5 prefill (models/minicpm5/prefill.py: ``MiniCPM5Prefill``; its attention: prefill/test_attn_groups.py,
its MoE block: moe/test_prefill.py) on the NPU:

- a slice of three layers (dense, MoE with Q6_K downs, MoE with Q4_K downs) against the decode path on the same tokens:
  a prompt from position 0, after decode steps, after a first prompt's chunks, chunks of 64 to 512 and of 2048 and 4096
  (the attention in two parts): the caches and the last token's logits;
- the same slice's output rows of a chunk against the numpy reference (``ref.layer``, fp32 weights);
- the last layer after a first token whose key's scores reach 1e5 (log2 units): its output rows against the reference.

The two paths round differently (the prefill's GEMM operands are bfp16 panels, its residual bf16), and a position whose
routing has two near-tied experts can take either: the errors per position are held in their median and 95th percentile.
The model-level gate is test_npu.py's KL against llama.cpp.
"""

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import MiniCPM5Config, minicpm5_gguf
from models.minicpm5.overlay import MiniCPM5Overlay
from models.minicpm5.prefill import MiniCPM5Prefill
from models.tokenizer import BpeTokenizer

from ..common import check_param_ranges, essays, sized
from ..model_files import require
from ..numerics import rel
from . import ref

VOCAB = 1024
LAYERS = [0, 1, 3]
SIZES = (64, 128, 256, 512)  # (the tests' library: fewer designs to compile)
BIG = (64, 2048, 4096)
# (a first prompt's tokens through the prefill, then decode steps (their sizes), then the prompt's tokens, sizes; the
# steps end at a whole cache group: a chunk starts there)
CASES = [(0, (), 300, SIZES), (0, (2,) * 31 + (1, 1), 700, SIZES), (128, (1,) + (2,) * 31 + (1,), 6200, BIG)]
assert all((f + sum(s)) % 64 == 0 for f, s, *_ in CASES)
CACHE = {"K": (0.025, 0.03), "V": (0.06, 0.08)}  # the caches' errors per position to the decode's: median, 95th percentile
# (1.5-2.0% and 2.3%, 2.3-4.9% and 6.3%)
# The output rows' errors against those of llama.cpp's activations, by percentile (test_decode.py's ``OF_Q8``)
OF_Q8 = {"slice": {50: 0.9, 95: 0.9}, "large scores": {50: 1.5, 95: 1.2}}


@pytest.fixture(scope="module")
def minicpm5() -> tuple[GGUFFile, MiniCPM5Config]:
    path = minicpm5_gguf()
    require(path)
    g = GGUFFile(path)
    return g, MiniCPM5Config.from_gguf(g)


def _x(g: GGUFFile, n: int) -> np.ndarray:
    ids = BpeTokenizer(g).encode(essays()[:16 * n])[:n]
    assert len(ids) == n
    return ref.embeddings(g, np.asarray(ids)).astype(np.float32)


def _steps(ov: MiniCPM5Overlay, x: np.ndarray, p: int, sizes: tuple[int, ...]) -> int:
    for S in sizes:
        ov.step(x[p:p + S], p, logits=False)
        p += S
    return p


def _prompt(ov: MiniCPM5Overlay, pf: MiniCPM5Prefill, x: np.ndarray, p: int) -> np.ndarray:
    """x[p:] through the prefill's chunks, the tokens they leave as decode steps: the last token's logits (fp32)."""
    n = x.shape[0]
    m = 0
    for T in pf.plan(p, n - p):
        m = min(T, n - p)
        pf.run(x[p:p + m], p, T)
        p += m
    if p == n:
        return np.asarray(ov.logits_of(pf.hidden(m - 1)), np.float32)
    while p < n:
        S = min(ov.step_slots, n - p)
        out = np.asarray(ov.step(x[p:p + S], p), np.float32)
        p += S
    return out[-1]


def _rows(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Per position (axis -2) the relative rms error over its other axes."""
    g, w = np.moveaxis(got, -2, 0), np.moveaxis(want, -2, 0)
    return np.array([rel(a, b) for a, b in zip(g, w, strict=True)])


@pytest.mark.parametrize(("first", "steps", "n", "sizes"), CASES,
                         ids=[f"{f}-after{f + sum(s)}-n{n}-T{max(z)}" for f, s, n, z in CASES])
def test_minicpm5_prefill_layers(minicpm5: tuple[GGUFFile, MiniCPM5Config], first: int, steps: tuple[int, ...], n: int,
                                 sizes: tuple[int, ...]) -> None:
    """The caches the prefill leaves against the decode path's for the same essay tokens (``CACHE``), the last token's
    logits within 12% (4.3-9.0%)."""
    g, _ = minicpm5
    p0 = first + sum(steps)
    x = _x(g, p0 + n)
    ov = MiniCPM5Overlay(g, layers=LAYERS, vocab=VOCAB, max_positions=-(-(p0 + n) // 1024) * 1024 + 1024)
    ov.load()
    p = 0
    while p < x.shape[0]:
        S = min(ov.step_slots, x.shape[0] - p)
        want_l = np.asarray(ov.step(x[p:p + S], p), np.float32)[-1]
        p += S
    pos = range(x.shape[0])
    want = {L: ov.read_kv(L, pos) for L in LAYERS}
    ov.reset()
    pf = sized(MiniCPM5Prefill, sizes)(ov).compile().bind()
    check_param_ranges(pf)
    if first:
        _prompt(ov, pf, x[:first], 0)
    got_l = _prompt(ov, pf, x, _steps(ov, x, first, steps))
    worst = {"logits": (rel(got_l, want_l),) * 2}
    for L in LAYERS:
        k, v = ov.read_kv(L, pos)
        for name, a, b in (("K", k, want[L][0]), ("V", v, want[L][1])):
            e = _rows(a, b)
            worst[f"{name}.{L}"] = (float(np.median(e)), float(np.percentile(e, 95)))
    print({k: tuple(round(x, 4) for x in v) for k, v in worst.items()})
    assert worst.pop("logits")[0] < 0.12, worst
    assert all(e < t for k, v in worst.items() for e, t in zip(v, CACHE[k[0]], strict=True)), worst


def _output_rows(pf: MiniCPM5Prefill, x: np.ndarray) -> np.ndarray:
    """The residual after the last layer of every row of x (a prompt from position 0)."""
    p, rows = 0, []
    for T in pf.plan(0, len(x), steps=False):
        m = min(T, len(x) - p)
        pf.run(x[p:p + m], p, T)
        rows.append(pf.hidden(0, m))
        p += m
    assert p == len(x)
    return np.concatenate(rows)


def _reference(g: GGUFFile, cfg: MiniCPM5Config, layers: list[int], x: np.ndarray, *, q8: bool) -> np.ndarray:
    for L in layers:
        x = ref.layer(g, L, x, cfg=cfg, positions=np.arange(len(x)), q8=q8)["l_out"]
    return x


@pytest.mark.parametrize("case", ["slice", "large scores"])
def test_minicpm5_prefill_ref(minicpm5: tuple[GGUFFile, MiniCPM5Config], case: str) -> None:
    """The slice's output rows of a prompt from position 0 against the fp32 reference, next to llama.cpp's activations
    (``ref``'s ``q8``); "large scores": the last layer after a first token whose residual lies in one dim, as BOS's
    almost does there (test_decode.py's ``test_minicpm5_large_scores``)."""
    g, cfg = minicpm5
    n = 1024
    x, layers = _x(g, n), LAYERS
    if case == "large scores":
        layers = [cfg.num_hidden_layers - 1]
        x[0] = np.where(np.arange(cfg.hidden_size) == 305, -137.0, 0.0)
    want, q8 = (_reference(g, cfg, layers, x, q8=q) for q in (False, True))
    ov = MiniCPM5Overlay(g, layers=layers, vocab=VOCAB, max_positions=2048)
    ov.load()
    pf = sized(MiniCPM5Prefill, SIZES)(ov).compile().bind()
    got = _output_rows(pf, x)
    ov.reset()
    dec = []
    for p in range(0, n, 2):
        ov.step(x[p:p + 2], p, logits=False)
        dec += [ov.hidden(-1, slot=s).copy() for s in range(2)]
    errs = [_rows(np.asarray(a), want) for a in (got, dec, q8)]
    pct = {p: [round(float(np.percentile(e, p)), 4) for e in errs] for p in (50, 95, 100)}
    print("rows' errors at percentiles: the prefill's, the decode's, llama.cpp's activations'", pct)
    assert all(pct[p][0] < f * pct[p][2] for p, f in OF_Q8[case].items()), pct
