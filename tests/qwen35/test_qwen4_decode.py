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
  the NPU, from the streams' updates).

The emulation's own distance from fp32 (``qwen4_ref.Qwen4Ref(llama=False)``) is the design's (lo 0.7-1.5e-3, the block
input 0.3-1.7e-3 on these tokens); over a whole model it meets the budgets of a block's residual and input, which the
whole-model test checks. llama.cpp's tensors are no reference for single ops: its CPU quantizes the activations
(Q8_K / Q8_0), and its block inputs lie 1e-2 - 6e-2 from fp32."""

import functools

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.decode.hc import HcTransfers
from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen4_gguf
from models.qwen35.overlay import QwenOverlay

from ..decode.mmv import ref_tile
from ..llama_cpp import QWEN4, require_name
from ..model_files import require
from ..np_ops import f32, sigmoid, silu
from .qwen4_ref import Qwen4Ref
from .test_qwen4_ref import chat

MODEL = qwen4_gguf()
LAYERS = [0, 3]  # (a GDN layer, an attention layer)
T = 6  # (tokens of the chat prompt, a step each)
XG_TOL, LO_TOL, INJ_TOL, IN_TOL, RES_TOL = 1e-5, 3e-4, 1e-4, 3e-4, 1e-5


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
        fmt = self.ref.g.tensor(name).qtype
        return f32(np.concatenate([ref_tile(fmt, self._f[name], f32(x[i:i + 4]), 4)[:len(x[i:i + 4])]
                                   for i in range(0, len(x), 4)]))

    def down(self, x: np.ndarray, prefix: str) -> np.ndarray:
        """[lo | inject] (T, rank + hc) of the streams x (T, hc, n)."""
        r = self.ref
        name = f"{prefix}_down_inject.weight" if f"{prefix}_down_inject.weight" in r.g else f"{prefix}_down.weight"
        return self.gemv(r.norm(x, f"{prefix}_norm.weight").reshape(len(x), -1), name) * np.float32(1 / r.hc)

    def mix(self, x: np.ndarray, lo: np.ndarray, prefix: str) -> np.ndarray:
        """The block input (T, n) of the streams x and the rank rows lo."""
        r = self.ref
        xn = r.norm(x, f"{prefix}_norm.weight")
        y = self.gemv(silu(lo), f"{prefix}_up.weight").reshape(xn.shape)
        return (xn * sigmoid(y)).sum(1, dtype=np.float32) * np.float32(1 / r.hc)


@functools.cache
def run() -> dict:
    """The slice's ops over T steps (layer 0 reads llama.cpp's input streams): per combine i its streams and their x
    gamma, per mixer m its rank rows, inject rows and block input (``HcTransfers.KEEP``)."""
    require(MODEL)
    require_name(QWEN4)
    _, G = chat()
    g = GGUFFile(MODEL)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HcTransfers, "KEEP", True)
        ov = QwenOverlay(g, layers=LAYERS, vocab=4096, max_positions=2304)
    ov.load()
    ov.prepare(1, logits=True)
    hc, n = ov.hc, len(LAYERS)
    inputs = [p for L in LAYERS for p in (ov._input(L), (L, "moe_in"))] + [(-1, "lm")]  # (the mixers' outputs)
    out: dict = {"x": [], "xg": [], "inj": [], "lo": [], "blk": []}
    for t in range(T):
        ov.step(np.asarray(G["hc_init"][t], np.float32).reshape(1, ov.cfg.hc, -1), t, logits=True)
        out["x"].append([hc.streams(1, i)[0] for i in range(2 * n + 1)])
        out["xg"].append([hc.streams(1, i, gamma=True)[0] for i in range(2 * n + 1)])
        out["inj"].append([hc.inject(1, m)[0] for m in range(2 * n)])
        out["lo"].append([hc.rank(1, m)[0] for m in range(2 * n + 1)])
        rows = [ov.phase_rows(p, ov._sp(1, p), [0])[0, :ov.H] for p in inputs]
        out["blk"].append([np.ascontiguousarray(r).view(bfloat16).astype(np.float32) for r in rows])
    out = {k: [np.stack(v) for v in zip(*rows, strict=True)] for k, rows in out.items()}
    out["x0"] = np.asarray(G["hc_init"][:T], np.float32).reshape(T, ov.cfg.hc, -1)
    return out


@pytest.fixture(scope="module")
def emu() -> Emulation:
    require(MODEL)
    return Emulation(Qwen4Ref(GGUFFile(MODEL), llama=False))


def mixers() -> list[tuple[int, str]]:
    """(index, weights' prefix) of the slice's mixers and the head's (mixer i reads combine i's streams)."""
    return [(2 * k + j, f"blk.{L}.hc_{m}") for k, L in enumerate(LAYERS) for j, m in enumerate(("attn", "ffn"))] + \
        [(2 * len(LAYERS), "output_hc")]


def test_first_combine() -> None:
    """The step's first combine takes the input streams as they are."""
    r = run()
    np.testing.assert_array_equal(r["x"][0], r["x0"])


@pytest.mark.parametrize("i, prefix", mixers(), ids=[p for _, p in mixers()])
def test_mixer(emu: Emulation, i: int, prefix: str) -> None:
    """A mixer's x gamma (the combine before's), rank and inject rows and block input from the NPU's inputs."""
    r, ref = run(), emu.ref
    x = r["x"][i]
    e = token_rel(r["xg"][i], x * ref.w(f"{prefix}_norm.weight").reshape(ref.hc, ref.n))
    assert e <= XG_TOL, f"x gamma {e:.2e}"
    d = emu.down(x, prefix)
    e = token_rel(r["lo"][i], d[:, :ref.cfg.hc_rank])
    assert e <= LO_TOL, f"lo {e:.2e}"
    if prefix != "output_hc":
        e = token_rel(r["inj"][i], d[:, ref.cfg.hc_rank:])
        assert e <= INJ_TOL, f"inject {e:.2e}"
    e = rounded_rel(r["blk"][i], emu.mix(x, r["lo"][i], prefix))
    assert e <= IN_TOL, f"block input {e:.2e}"


@pytest.mark.parametrize("i, prefix", mixers()[:-1], ids=[p for _, p in mixers()[:-1]])
def test_combine(i: int, prefix: str) -> None:
    """The residual after a mixer's block: x + w o with the NPU's scatter weights and block output (o from the stream
    of the largest weight)."""
    r = run()
    x, after = r["x"][i], r["x"][i + 1]
    w = 2 * sigmoid(r["inj"][i])  # (T, hc)
    s = w.argmax(1)
    o = (after - x)[np.arange(T), s] / w[np.arange(T), s][:, None]
    e = token_rel(after, x + w[..., None] * o[:, None])
    assert e <= RES_TOL, f"residual {e:.2e}"
