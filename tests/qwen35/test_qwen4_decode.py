"""Qwen4's decode on the NPU (``models.qwen35.overlay`` with hyper-connections, ``artlite.decode.hc``): each HC op of a
layer slice (a GDN layer, an attention layer, the head) fed the NPU's own inputs, against the decode's arithmetic on
the host (``Emulation``: the GEMVs as ``tests.decode.mmv.ref_tile`` computes them, x as hi + lo panels, the k groups'
sums rounded to bf16; fp32 outputs; the rest fp32):

- a combine's x gamma (the next mixer's input) within 1e-5 of x times the next mixer's norm weights (fp32 products of
  bf16 parts, ``al::mulff``: ~2^-16 an element);
- a mixer's rank rows lo within 3e-4 and inject rows within 1e-4 of the emulation's on the NPU's streams; its block
  input (bf16) within 3e-4 of the emulation's up and mix on the NPU's lo (the error before the rounding: the RMS over
  tokens of the token-relative error, the rounding's own taken out);
- a combine's residual within 1e-5 of x + w o (w = 2 sigmoid(inject) of the NPU's inject rows, o the block's output on
  the NPU, from the streams' updates);
- the Engram's residual (layer 1, over 36 positions: its history wraps) within ``ENG_TOL`` of the emulation's (its key
  and value as the BFP16 GEMV computes them, the rest fp32) and within ``ENG_F32`` of fp32 (``Qwen4Ref.engram``), both
  on the NPU's streams before it (the emulation's own distance: the BF16 projections' BFP16 tiles, 1.0e-3 over these
  positions, 0.4-2.5e-3 a token); the combine before it multiplies x by the Engram's query and key norm weights;
- QSA's pooled index keys (layer 3, ``decode.qsa``: 9 blocks, two records) within ``QSA_TOL`` of the emulation's (its raw
  keys as the BFP16 GEMV computes them on the NPU's block input, pooled in fp32) rounded to bfp16 (bit-identical on
  these tokens), and within ``QSA_F32`` of fp32's (``Qwen4Ref.qsa_pool`` of fp32 raw keys of the same input: the BFP16
  tiles' 5e-3, the keys' own bfp16 rounding 6e-3).

Each in steps of one slot, of 3 and of 4 (after one of 2: ``SIZES``): the Engram a pass per slot (the last slot of a step
of 4 reads its first's history row), QSA's steps across two blocks.

The emulation's own distance from fp32 (``qwen4_ref.Qwen4Ref(llama=False)``) is the design's (lo 0.7-1.5e-3, the block
input 0.3-1.7e-3 on these tokens); over a whole model it meets the budgets of a block's residual and input, which the
whole-model test checks. llama.cpp's tensors are no reference for single ops: its CPU quantizes the activations
(Q8_K / Q8_0), and its block inputs lie 1e-2 - 6e-2 from fp32."""

import functools

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.decode.hc import HcTransfers
from artlite.engram import Engram
from artlite.formats import tile_format
from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen4_gguf
from artlite.operators.bfp16 import values
from models.qwen35.overlay import QwenOverlay

from ..decode.mmv import ref_tile
from ..llama_cpp import QWEN4, require_name
from ..model_files import require
from ..np_ops import f32, sigmoid, silu
from .qwen4_ref import Qwen4Ref
from .test_qwen4_ref import chat

MODEL = qwen4_gguf()
LAYERS = [0, 1, 3]  # (a GDN layer, the Engram's (a GDN layer), an attention layer)
T = 36  # (tokens of the chat prompt, a step each: the Engram's history of 9 positions wraps; QSA's 9 blocks of 4)
XG_TOL, LO_TOL, INJ_TOL, IN_TOL, RES_TOL, ENG_TOL, ENG_F32 = 1e-5, 3e-4, 1e-4, 3e-4, 1e-5, 3e-5, 1.2e-3
QSA, QSA_TOL, QSA_F32 = 3, 1e-3, 1.2e-2  # (the slice's attention layer: QSA's pooled index keys)
# (the steps' slots over the T tokens: one each; 3 each, a block's last position in a step's first slot; 4 each after
# one of 2, steps across two blocks and the Engram's tap of its first slot in its last)
SIZES = {"s1": (1,) * T, "s3": (3,) * (T // 3), "s4": (2,) + (4,) * (T // 4 - 1) + (2,)}


def token_rel(got: np.ndarray, want: np.ndarray) -> float:
    """The RMS over tokens (rows) of the token-relative error."""
    g, w = (np.asarray(v, np.float64).reshape(len(got), -1) for v in (got, want))
    return float(np.sqrt(((np.linalg.norm(g - w, axis=1) / np.linalg.norm(w, axis=1)) ** 2).mean()))


def rounded_rel(got: np.ndarray, want: np.ndarray) -> float:
    """``token_rel`` of a bf16 output against fp32 values without the rounding's own error (in quadrature)."""
    e, q = token_rel(got, want), token_rel(want.astype(bfloat16).astype(np.float32), want)
    return float(np.sqrt(max(e * e - q * q, 0.0)))


class Emulation:
    """The decode's arithmetic of a mixer on the host (module docstring)."""

    def __init__(self, ref: Qwen4Ref):
        self.ref = ref
        self._f: dict[str, dict] = {}

    def gemv(self, x: np.ndarray, name: str) -> np.ndarray:
        """x (T, K) @ W.T as the 4-slot decode GEMV of the weight's format (fp32 out)."""
        if name not in self._f:
            self._f[name] = self.ref.g.tensor(name).fields()
        fmt = tile_format(self.ref.g.tensor(name).qtype)  # (BF16: BFP16, as the image packs it)
        return f32(np.concatenate([ref_tile(fmt, self._f[name], f32(x[i:i + 4]), 4)[:len(x[i:i + 4])]
                                   for i in range(0, len(x), 4)]))

    def down(self, x: np.ndarray, prefix: str) -> np.ndarray:
        """[lo | inject] (T, rank + hc) of the streams x (T, hc, n)."""
        r = self.ref
        name = f"{prefix}_down_inject.weight" if f"{prefix}_down_inject.weight" in r.g else f"{prefix}_down.weight"
        return self.gemv(r.norm(x, f"{prefix}_norm.weight").reshape(len(x), -1), name) * np.float32(1 / r.hc)

    def engram(self, emb: np.ndarray, x: np.ndarray) -> np.ndarray:
        """The streams after the Engram (T, hc, n) of the positions' rows emb (T, heads dim) from position 0, the streams
        x before it."""
        r = self.ref
        r.mm = self.gemv  # (its key and value)
        try:
            return r.engram(emb, x)["out"]
        finally:
            del r.mm

    def mix(self, x: np.ndarray, lo: np.ndarray, prefix: str) -> np.ndarray:
        """The block input (T, n) of the streams x and the rank rows lo."""
        r = self.ref
        xn = r.norm(x, f"{prefix}_norm.weight")
        y = self.gemv(silu(lo), f"{prefix}_up.weight").reshape(xn.shape)
        return (xn * sigmoid(y)).sum(1, dtype=np.float32) * np.float32(1 / r.hc)


def order() -> tuple[list[tuple[int, int, str]], int]:
    """(mixer, the combine whose streams it reads, its weights' prefix) of the slice's mixers and the head's, in the
    step's order of combines (the step's first, the Engram's, one after each mixer's block); the Engram's combine."""
    out, nc, ce = [], 1, -1
    for L in LAYERS:
        if L == ENGRAM:
            ce, nc = nc, nc + 1
        for m in ("attn", "ffn"):
            out.append((len(out), nc - 1, f"blk.{L}.hc_{m}"))
            nc += 1
    return [*out, (len(out), nc - 1, "output_hc")], ce


ENGRAM = 1  # (the Engram's layer: ``QwenConfig.engram``)


def run(sizes: str = "s1") -> dict:
    """``slice_run``'s, its failure raised again (a hang dispatches once, not once a test)."""
    r = slice_run(sizes)
    if isinstance(r, Exception):
        raise r
    return r


@functools.cache
def slice_run(sizes: str) -> dict | Exception:
    try:
        return _slice_run(sizes)
    except Exception as e:  # noqa: BLE001
        return e


def _slice_run(sizes: str) -> dict:
    """The slice's ops over T tokens in steps of ``SIZES[sizes]`` slots (layer 0 reads llama.cpp's input streams; the
    Engram the chat's rows): per combine i its streams and their x gamma, per mixer m its rank rows, inject rows and
    block input (``HcTransfers.KEEP``)."""
    require(MODEL)
    require_name(QWEN4)
    tokens, G = chat()
    g = GGUFFile(MODEL)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HcTransfers, "KEEP", True)
        ov = QwenOverlay(g, layers=LAYERS, vocab=4096, max_positions=2304)
    assert ov.cfg.engram.layer == ENGRAM
    emb = Engram(g, ov.cfg.engram).embed(tokens[:T])
    ov.load()
    hc, (mixers, _) = ov.hc, order()
    nc = max(c for _, c, _ in mixers) + 1
    inputs = [p for L in LAYERS for p in (ov._input(L), (L, "moe_in"))] + [(-1, "lm")]  # (the mixers' outputs)
    out: dict = {"x": [], "xg": [], "inj": [], "lo": [], "blk": []}
    t = 0
    for S in SIZES[sizes]:
        x0 = np.asarray(G["hc_init"][t:t + S], np.float32).reshape(S, ov.cfg.hc, -1)
        ov.step(x0, t, logits=True, engram=emb[t:t + S])
        out["x"].append([hc.streams(S, i) for i in range(nc)])
        out["xg"].append([hc.streams(S, i, gamma=True) for i in range(nc)])
        out["inj"].append([hc.inject(S, m) for m in range(len(mixers) - 1)])
        out["lo"].append([hc.rank(S, m) for m in range(len(mixers))])
        rows = [ov.phase_rows(p, ov._sp(S, p), slice(0, S))[:, :ov.H] for p in inputs]
        out["blk"].append([np.ascontiguousarray(r).view(bfloat16).astype(np.float32) for r in rows])
        t += S
    out = {k: [np.concatenate(v) for v in zip(*rows, strict=True)] for k, rows in out.items()}
    out["qsa"] = ov.qsa.keys(QSA, T // 4)
    out["x0"] = np.asarray(G["hc_init"][:T], np.float32).reshape(T, ov.cfg.hc, -1)
    out["emb"] = emb.astype(np.float32)
    return out


@pytest.fixture(scope="module")
def emu() -> Emulation:
    require(MODEL)
    return Emulation(Qwen4Ref(GGUFFile(MODEL), llama=False))


@pytest.fixture(scope="module", params=list(SIZES))
def sizes(request: pytest.FixtureRequest) -> str:
    """The steps' slots (``SIZES``)."""
    return request.param


def test_first_combine(sizes: str) -> None:
    """The step's first combine takes the input streams as they are."""
    r = run(sizes)
    np.testing.assert_array_equal(r["x"][0], r["x0"])


MIXERS = order()[0]


@pytest.mark.parametrize("m, i, prefix", MIXERS, ids=[p for _, _, p in MIXERS])
def test_mixer(emu: Emulation, sizes: str, m: int, i: int, prefix: str) -> None:
    """A mixer's x gamma (the combine before's), rank and inject rows and block input from the NPU's inputs."""
    r, ref = run(sizes), emu.ref
    x = r["x"][i]
    e = token_rel(r["xg"][i], x * ref.w(f"{prefix}_norm.weight").reshape(ref.hc, ref.n))
    assert e <= XG_TOL, f"x gamma {e:.2e}"
    d = emu.down(x, prefix)
    e = token_rel(r["lo"][m], d[:, :ref.cfg.hc_rank])
    assert e <= LO_TOL, f"lo {e:.2e}"
    if prefix != "output_hc":
        e = token_rel(r["inj"][m], d[:, ref.cfg.hc_rank:])
        assert e <= INJ_TOL, f"inject {e:.2e}"
    e = rounded_rel(r["blk"][m], emu.mix(x, r["lo"][m], prefix))
    assert e <= IN_TOL, f"block input {e:.2e}"


@pytest.mark.parametrize("m, i, prefix", MIXERS[:-1], ids=[p for _, _, p in MIXERS[:-1]])
def test_combine(sizes: str, m: int, i: int, prefix: str) -> None:
    """The residual after a mixer's block: x + w o with the NPU's scatter weights and block output (o from the stream
    of the largest weight)."""
    r = run(sizes)
    x, after = r["x"][i], r["x"][i + 1]
    w = 2 * sigmoid(r["inj"][m])  # (T, hc)
    s = w.argmax(1)
    o = (after - x)[np.arange(T), s] / w[np.arange(T), s][:, None]
    e = token_rel(after, x + w[..., None] * o[:, None])
    assert e <= RES_TOL, f"residual {e:.2e}"


def test_engram(emu: Emulation, sizes: str) -> None:
    """The Engram's x gamma in (x times its query's and key's norm weights) and its residual out (module docstring)."""
    r, ref = run(sizes), emu.ref
    i = order()[1]  # (the Engram's combine: the one before it gives its input)
    x, p = r["x"][i - 1], f"blk.{ENGRAM}.ple_"
    e = token_rel(r["xg"][i - 1], x * (ref.w(p + "norm_query.weight") * ref.w(p + "norm_key.weight")).reshape(ref.hc, ref.n))
    assert e <= XG_TOL, f"x gamma {e:.2e}"
    e = token_rel(r["x"][i], emu.engram(r["emb"], x))
    print(f"residual vs the emulation {e:.2e}")
    assert e <= ENG_TOL, f"residual vs the emulation {e:.2e}"
    e = token_rel(r["x"][i], ref.engram(r["emb"], x)["out"])
    print(f"residual vs fp32 {e:.2e}")
    assert e <= ENG_F32, f"residual vs fp32 {e:.2e}"


def test_qsa_keys(emu: Emulation, sizes: str) -> None:
    """QSA's pooled index keys of the attention layer's blocks (module docstring)."""
    r, ref = run(sizes), emu.ref
    x = r["blk"][next(m for m, _, p in MIXERS if p == f"blk.{QSA}.hc_attn")]
    want = ref.qsa_pool(QSA, emu.gemv(x, f"blk.{QSA}.indexer.k_proj.weight"))
    e, q = token_rel(r["qsa"], values(want)), token_rel(values(want), want)
    print(f"keys vs the emulation's in bfp16 {e:.2e} (bfp16's own {q:.2e})")
    assert e <= QSA_TOL, f"keys vs the emulation {e:.2e}"
    e = token_rel(r["qsa"], ref.qsa_pool(QSA, ref.qsa_keys(QSA, x)))
    print(f"keys vs fp32 {e:.2e}")
    assert e <= QSA_F32, f"keys vs fp32 {e:.2e}"
