"""The Flint decode overlay (models/flint: ``FlintOverlay``) on the NPU:

- slices of layers with a truncated vocabulary against the numpy reference (``ref.layer``, fp32 weights): layers 0 .. 5
  (dense full-attention without positional encoding, MoE sliding-window, MoE full) over 600 positions (past the window
  of 513) in steps of 1 .. 4 tokens, K cached as hi + lo blocks, and an MoE full layer (5) with single K blocks: the
  logits, the residual after the last layer's attention;
- steps of S slots give each slot the logits of a step of one, bit for bit (the attention's sub-steps, the MoE's partials
  summed on the slots' grid whatever the union of the step's experts), also where a step continues from fewer slots than
  the last one ran (rejected drafts);
- several sequences on one device, alternated and in joint steps: every slot the logits of its sequence alone, bit for
  bit, with linear caches and with the sliding-window caches as rings, one sequence across the wrap.

Each on the official file, where it is here, and on random weights in its header (``random_gguf``: layers 0 .. 5, the
first experts of a layer) with random inputs.
"""

from typing import NamedTuple

import numpy as np
import pytest

from artlite.decode.protocol import SLOTS
from artlite.decode.step import Part
from artlite.gguf_model import GGUFFile
from artlite.model_config import FlintConfig, flint_gguf
from models.flint.overlay import FlintOverlay
from models.tokenizer import BpeTokenizer

from ..common import essay
from ..model_files import require
from ..numerics import rel
from ..random_model import random_gguf
from . import ref

VOCAB = 1024
STEPS = (1, 4, 3, 2, 4, 4, 1, 3, 3, 2, 1, 4)  # (step sizes, repeated: every alignment to the records and their pairs)
TOL = 0.03  # (relative rms error of the logits: bfp16 x panels, bf16 sums, the caches' blocks; ~1% here; a position whose
# routing flips a near-tied expert up to ~6%: the 95th percentile and the median are held)


class Model(NamedTuple):
    g: GGUFFile
    cfg: FlintConfig
    random: bool

    def inputs(self, n: int) -> np.ndarray:
        """The embeddings of n tokens of an essay (random weights: random rows)."""
        if self.random:
            return np.random.default_rng(1).standard_normal((n, self.cfg.hidden_size), np.float32)
        ids = BpeTokenizer(self.g).encode(essay("apple.txt"))[:n]
        return self.g.rows("token_embd.weight", np.asarray(ids)).astype(np.float32)


@pytest.fixture(scope="module", params=["official", "random"])
def flint(request: pytest.FixtureRequest) -> Model:
    path = flint_gguf()
    if request.param == "random":
        path = random_gguf(path, types={r"_exps|_shexp|ffn_(gate|up|down)\.|attn_(q|k|v|output)\.|^output\.": "Q4_1_64"},
                           fill=r"^blk\.[0-5]\.|^output", experts=(256, 32),
                           around={r"(attn|ffn|output)_norm\.": 0.2, r"_[qk]_norm\.": 1.0})
    else:
        require(path)
    g = GGUFFile(path)
    return Model(g, FlintConfig.from_gguf(g), request.param == "random")


def _run(ov: FlintOverlay, x: np.ndarray, steps: tuple[int, ...]) -> np.ndarray:
    """The logits (fp32) of every position of x, in steps of the given sizes (repeated) from position 0."""
    out = np.zeros((x.shape[0], ov.vocab), np.float32)
    p, i = 0, 0
    while p < x.shape[0]:
        n = min(steps[i % len(steps)], x.shape[0] - p)
        i += 1
        out[p:p + n] = np.asarray(ov.step(x[p:p + n], p), np.float32)
        p += n
    return out


@pytest.mark.parametrize(("layers", "n", "kv_k", "steps"),
                         [([5], 40, "single", STEPS), ([0, 1, 2, 3, 4, 5], 600, "hilo", STEPS)],
                         ids=["moe-full-single", "six"])
def test_flint_overlay_layers(flint: Model, layers: list[int], n: int, kv_k: str, steps: tuple[int, ...]) -> None:
    g, cfg = flint.g, flint.cfg
    x = flint.inputs(n)
    h, pos = x.copy(), np.arange(n)
    for L in layers:
        out = ref.layer(g, cfg, L, h, pos, q8=False)
        ffn_in, h = out["ffn_inp"], out["l_out"]
    _, want = ref.head_logits(g, cfg, h, np.arange(VOCAB), q8=False)
    ov = FlintOverlay(g, layers=layers, vocab=VOCAB, max_positions=1024, kv_k=kv_k)
    ov.load()
    got = _run(ov, x, steps)
    errs = np.array([rel(got[p], want[p]) for p in range(n)])
    agree = float(np.mean(got.argmax(1) == want.argmax(1)))
    p0 = n - _sizes(n, steps)[-1]  # (the last step's first slot: its residual after the last layer's attention)
    ffn = rel(ov.ffn_in(layers[-1]), ffn_in[p0])
    print(f"logits median {np.median(errs):.4f}, p95 {np.percentile(errs, 95):.4f}, max {errs.max():.4f}, argmax {agree:.3f}, "
          f"ffn_in {ffn:.4f}")
    assert np.median(errs) < TOL / 2 and np.percentile(errs, 95) < TOL and ffn < TOL and agree > 0.9, (errs, agree, ffn)


def _sizes(n: int, steps: tuple[int, ...]) -> list[int]:
    """The step sizes ``_run`` takes over n positions."""
    out, p, i = [], 0, 0
    while p < n:
        out.append(min(steps[i % len(steps)], n - p))
        p += out[-1]
        i += 1
    return out


def test_flint_overlay_steps(flint: Model) -> None:
    """Steps of 1 .. 4 slots give the logits of steps of one, bit for bit (a dense and an MoE layer); so do steps that
    continue from fewer slots than the last one ran (a generation's rejected drafts: the slots past the accepted ones hold
    other tokens)."""
    g, n_all = flint.g, 60
    x = flint.inputs(2 * n_all)  # (the second half: rejected drafts' tokens)
    x, others = x[:n_all], x[n_all:]
    ov = FlintOverlay(g, layers=[1, 2], vocab=VOCAB, max_positions=512)
    ov.load()
    one = _run(ov, x, (1,))
    ov.reset()
    assert np.array_equal(_run(ov, x, STEPS), one)
    ov.reset()
    rng = np.random.default_rng(0)
    p = 0
    while p < n_all:
        n = min(int(rng.integers(1, 5)), n_all - p)
        acc = int(rng.integers(1, n + 1))
        xs = x[p:p + n].copy()
        xs[acc:] = others[rng.integers(0, n_all, n - acc)]
        got = np.asarray(ov.step(xs, p), np.float32)
        assert np.array_equal(got[:acc], one[p:p + acc]), p
        p += acc


@pytest.mark.parametrize(("layers", "wrap", "lengths"), [([1, 2], 0, (72, 72, 72)), ([2, 3], 9, (640, 150, 40))],
                         ids=["linear", "ring"])
def test_flint_overlay_sequences(flint: Model, layers: list[int], wrap: int, lengths: tuple[int, ...]) -> None:
    """Three sequences on one device (``FlintOverlay(sequences=3)``: separate texts at separate positions) give,
    slot by slot, the logits of each sequence alone in steps of one, bit for bit: alternated (``select``: a step of 1 ..
    4 slots of one, then of the next) and in joint steps (``step``'s parts: slots dealt at random, a sequence's second
    slot too, one sequence joining later; an MoE layer runs the union of the slots' experts). "ring": the
    sliding-window caches as rings of 9 groups (576 positions), the first sequence across the wrap while the others
    are before it."""
    g, nseq = flint.g, len(lengths)
    xs = np.split(flint.inputs(sum(lengths)), np.cumsum(lengths)[:-1])
    ov = FlintOverlay(g, layers=layers, vocab=VOCAB, max_positions=1024, wrap=wrap, sequences=nseq)
    ov.load()
    want = []
    for s in range(nseq):  # (alone, in steps of one, as sequence 0)
        ov.select(0)
        ov.reset()
        want.append(_run(ov, xs[s], (1,)))
    assert not np.array_equal(want[0][:32], want[1][:32]), "the sequences' texts differ"

    def check(got: np.ndarray, at: list[tuple[int, int]], what: str) -> None:
        bad = [(s, p) for row, (s, p) in zip(np.asarray(got, np.float32), at, strict=True)
               if not np.array_equal(row, want[s][p])]
        assert not bad, f"{what}: (sequence, position) {bad[:8]} differ from the sequence alone"

    def fresh() -> None:
        for s in range(nseq):
            ov.select(s)
            ov.reset()

    fresh()  # alternated: a step of one sequence, then of the next
    pos, i = [0] * nseq, 0
    while any(pos[s] < lengths[s] for s in range(nseq)):
        s = i % nseq
        n = min(STEPS[(i // nseq + s) % len(STEPS)], lengths[s] - pos[s])
        i += 1
        if n:
            ov.select(s)
            check(ov.step(xs[s][pos[s]:pos[s] + n], pos[s]), [(s, pos[s] + k) for k in range(n)], "alternated")
            pos[s] += n

    fresh()  # joint steps
    rng = np.random.default_rng(0)
    pos, steps, patterns = [0] * nseq, 0, set()
    while any(pos[s] < lengths[s] for s in range(nseq)):
        take = [[s, 1] for s in range(nseq) if pos[s] < lengths[s] and not (s == nseq - 1 and steps < 12)]
        spare = SLOTS - len(take)
        for t in take:  # (more slots for the same sequence)
            while spare and rng.random() < 0.4 and pos[t[0]] + t[1] < lengths[t[0]]:
                t[1] += 1
                spare -= 1
        parts = tuple(Part(s, pos[s], n) for s, n in take)
        patterns.add(ov._join(parts))
        got = ov.step(np.concatenate([xs[s][pos[s]:pos[s] + n] for s, n in take]), parts)
        check(got, [(s, pos[s] + k) for s, n in take for k in range(n)], f"step {steps}")
        for s, n in take:
            pos[s] += n
        steps += 1
    assert max(len(u) for u in patterns) >= 3, "a step of three sequences"
