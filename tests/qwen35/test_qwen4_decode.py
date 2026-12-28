"""Qwen4's decode on the NPU (``models.qwen35.overlay`` with hyper-connections, ``artlite.decode.hc``): each HC op of a
layer slice (a GDN layer, an attention layer, the head) fed the NPU's own inputs, against the decode's arithmetic on
the host (``Emulation``: the GEMVs as ``tests.decode.mmv.ref_tile`` computes them, x as hi + lo panels (the design of 8
slots: single bfp16), the k groups' sums rounded to bf16; fp32 outputs; the rest fp32):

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
  positions, 0.4-2.5e-3 a token; on the design of 8 slots 1.4e-3, x one bfp16 panel a slot instead of a hi and a lo
  panel); the combine before it multiplies x by the Engram's query and key norm weights;
- QSA's pooled index keys (layer 3, ``decode.qsa``: 9 blocks, two records; on the design of 8 slots a step's two blocks,
  one block twice, two records at once) within ``QSA_TOL`` of the emulation's (its raw
  keys as the BFP16 GEMV computes them on the NPU's block input, pooled in fp32) rounded to bfp16 (bit-identical on
  these tokens), and within ``QSA_F32`` of fp32's (``Qwen4Ref.qsa_pool`` of fp32 raw keys of the same input: the BFP16
  tiles' 5e-3, the keys' own bfp16 rounding 6e-3);
- QSA's selection with a top of ``QSA_TOP`` blocks (the steps from position 19 on select): each selecting step's index
  queries within ``IQ_TOL`` of the emulation's GEMV on the NPU's block input (bf16, the rounding's own error taken out);
  its blocks' keys against those of its scores emulated in fp32 on the NPU's queries (normed and rotated, as bfp16) and
  keys (``key16``: at most ``KEY_OFF`` apart, the bfp16 queries' roundings, most equal); its selection exactly the top
  keys (ties: the first blocks) and the blocks past the slot's complete ones;
- the same scores (of the blocks within half the threshold's score) and selections past position 49152 (``LONG``: the
  cursor jumped there, the attention layer's block keys drawn from ``POOL`` random ones) with the model's top of 512
  blocks: the select's keys past its x panels' in the helper's scratch, the threshold's ties across both; there QSA's
  gather (``decode.qsa_gather``) gives the masked form's logits and streams bit for bit, and steps of several slots
  those of steps of one on the same design (``LONG_STEPS``: 4 slots; 8 slots across a group of the caches), the
  select streamed (``qsa.LONG_M``: the long form past 64K positions) the bits of the select that holds the row, and an
  expert pool (``moe.mailbox``: its waits push tasks on the gather's channel) the resident image's;
- the attention's pieces (``attn256.AttnShape.pieces``: a chain core's range a segment at a time, past 64K positions)
  with segments of ``PIECE_SEG`` groups over the long run: the gather's words of each piece, steps of several slots
  bit-identical to steps of one, and within ``PIECE_TOL`` of the run without pieces (the cores' partials merge over
  other ranges);
- an MoE layer whose experts' downs have fewer than 16 rows a tile (the design of 8 slots: ``dacc``, blocks of any rows
  at any row), on random weights within ``MOE_TOL`` of fp32 on the NPU's block input; tiles of 16 rows added so the bits
  of ``xacc``'s sums (blocks at 16-aligned rows).

Each in steps of one slot, of 3 and of 4 (after one of 2) on the design of 4 slots, and in steps of 5 .. 8 and of 1 .. 4
and 6 on the design of 8 (``SIZES``): the Engram a pass per slot (the last slot of a step of 4 reads its first's history
row), QSA's steps across two blocks (8 slots: three, the query rows in two objects). The attention's masks of a selection:
``tests/decode/test_attn256.py``'s ``test_attention_qsa``.

The emulation's own distance from fp32 (``qwen4_ref.Qwen4Ref(llama=False)``) is the design's (lo 0.7-1.5e-3, the block
input 0.3-1.7e-3 on these tokens); over a whole model it meets the budgets of a block's residual and input, which the
whole-model test checks. llama.cpp's tensors are no reference for single ops: its CPU quantizes the activations
(Q8_K / Q8_0), and its block inputs lie 1e-2 - 6e-2 from fp32."""

import functools

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.decode import attn256 as A1
from artlite.decode import qsa as qsa_module
from artlite.decode import qsa_gather as QG
from artlite.decode.attn256_steps import F_ATT_AT, att_words
from artlite.decode.hc import HcTransfers
from artlite.engram import Engram
from artlite.formats import tile_format
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.moe.image import expert_downs
from artlite.operators.bfp16 import block_bytes, values
from artlite.operators.design import COLS
from models.qwen35 import overlay as overlay_module
from models.qwen35.image import QwenImage
from models.qwen35.overlay import QwenOverlay

from ..decode import qsa_gather_ref as QR
from ..decode.kv_ref import kv_groups
from ..decode.mmv import ref_tile
from ..llama_cpp import QWEN4, require_name
from ..model_files import require
from ..moe import ref as moe_ref
from ..moe.late import Late
from ..np_ops import f32, rms_norm, sigmoid, silu
from ..random_model import random_gguf
from .qwen4_ref import Qwen4Ref
from .ref import rope_partial
from .test_qwen4_ref import chat

MODEL = qwen4_gguf()
LAYERS = [0, 1, 3]  # (a GDN layer, the Engram's (a GDN layer), an attention layer)
T = 36  # (tokens of the chat prompt, a step each: the Engram's history of 9 positions wraps; QSA's 9 blocks of 4)
XG_TOL, LO_TOL, INJ_TOL, IN_TOL, RES_TOL, ENG_TOL = 1e-5, 3e-4, 1e-4, 3e-4, 1e-5, 3e-5
ENG_F32 = {4: 1.2e-3, 8: 1.7e-3}  # (by the design's slots)
QSA, QSA_TOL, QSA_F32 = 3, 1e-3, 1.2e-2  # (the slice's attention layer: QSA's pooled index keys)
DOWNS, MOE_TOL = {0: "Q5_K", 2: "Q6_K", 3: "Q8_0"}, 2.5e-2  # (layers: their experts' downs of 13, 11, 8 rows a tile)
QSA_TOP, IQ_TOL, KEY_OFF = 4, 3e-4, 8  # (QSA's selection: the top blocks, the index queries, keys apart at most)
# (the steps' slots over the T tokens: one each; 3 each, a block's last position in a step's first slot; 4 each after
# one of 2, steps across two blocks and the Engram's tap of its first slot in its last; on the design of 8 slots, steps
# of 5, 8 and 7: both halves of the slots' objects, the second's partly; and steps of 1 .. 4 and 6 there: packed inputs
# of 1, 2 and 4 strips)
SIZES = {"s1": (1,) * T, "s3": (3,) * (T // 3), "s4": (2,) + (4,) * (T // 4 - 1) + (2,), "s8": (5, 8, 7, 8, 8),
         "s8s": (2, 3, 4, 6, 1, 8, 4, 2, 6)}


def design_slots(sizes: str) -> int:
    """The slots of the design the steps of ``SIZES[sizes]`` run on."""
    return 8 if max(SIZES[sizes]) > 4 else 4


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

    def gemv(self, x: np.ndarray, name: str, slots: int = 4) -> np.ndarray:
        """x (T, K) @ W.T as the decode GEMV of the weight's format on a design of ``slots`` slots (fp32 out)."""
        if name not in self._f:
            self._f[name] = self.ref.g.tensor(name).fields()
        fmt = tile_format(self.ref.g.tensor(name).qtype)  # (BF16: BFP16, as the image packs it)
        return f32(np.concatenate([ref_tile(fmt, self._f[name], f32(x[i:i + slots]), slots)[:len(x[i:i + slots])]
                                   for i in range(0, len(x), slots)]))

    def down(self, x: np.ndarray, prefix: str, slots: int = 4) -> np.ndarray:
        """[lo | inject] (T, rank + hc) of the streams x (T, hc, n)."""
        r = self.ref
        name = f"{prefix}_down_inject.weight" if f"{prefix}_down_inject.weight" in r.g else f"{prefix}_down.weight"
        return self.gemv(r.norm(x, f"{prefix}_norm.weight").reshape(len(x), -1), name, slots) * np.float32(1 / r.hc)

    def engram(self, emb: np.ndarray, x: np.ndarray, slots: int = 4) -> np.ndarray:
        """The streams after the Engram (T, hc, n) of the positions' rows emb (T, heads dim) from position 0, the streams
        x before it."""
        r = self.ref
        r.mm = lambda v, name: self.gemv(v, name, slots)  # (its key and value)
        try:
            return r.engram(emb, x)["out"]
        finally:
            del r.mm

    def mix(self, x: np.ndarray, lo: np.ndarray, prefix: str, slots: int = 4) -> np.ndarray:
        """The block input (T, n) of the streams x and the rank rows lo."""
        r = self.ref
        xn = r.norm(x, f"{prefix}_norm.weight")
        y = self.gemv(silu(lo), f"{prefix}_up.weight", slots).reshape(xn.shape)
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


def _slice_run(sizes: str, *, rows: bool = False) -> dict:
    """The slice's ops over T tokens in steps of ``SIZES[sizes]`` slots (layer 0 reads llama.cpp's input streams; the
    Engram the chat's rows): per combine i its streams and their x gamma, per mixer m its rank rows, inject rows and
    block input (``HcTransfers.KEEP``). ``rows``: the experts' downs added as tiles of any rows are (``dacc``)."""
    require(MODEL)
    require_name(QWEN4)
    tokens, G = chat()
    g = GGUFFile(MODEL)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HcTransfers, "KEEP", True)
        mp.setattr(qsa_module, "TOP", QSA_TOP)
        if rows:
            mp.setattr(overlay_module, "expert_downs", lambda img: tuple((f, False) for f, _ in expert_downs(img)))
        ov = QwenOverlay(g, layers=LAYERS, vocab=4096, max_positions=2304, slots=design_slots(sizes))
    assert not rows or [k[2] for k in ov.op.dpages] == [False], ov.op.dpages
    assert ov.cfg.engram.layer == ENGRAM
    emb = Engram(g, ov.cfg.engram).embed(tokens[:T])
    ov.load()
    hc, (mixers, _) = ov.hc, order()
    nc = max(c for _, c, _ in mixers) + 1
    inputs = [p for L in LAYERS for p in (ov._input(L), (L, "moe_in"))] + [(-1, "lm")]  # (the mixers' outputs)
    out: dict = {"x": [], "xg": [], "inj": [], "lo": [], "blk": []}
    sel = []  # (QSA's selecting steps: position, slots, queries, keys, bits)
    t = 0
    for S in SIZES[sizes]:
        x0 = np.asarray(G["hc_init"][t:t + S], np.float32).reshape(S, ov.cfg.hc, -1)
        ov.step(x0, t, logits=True, engram=emb[t:t + S])
        if ov.qsa.selects(t, S):
            n = (t + S) // 4
            sel.append((t, S, ov.qsa.queries(S), ov.qsa.block_keys(S, n), ov.qsa.selection(S, n + 8)))
        out["x"].append([hc.streams(S, i) for i in range(nc)])
        out["xg"].append([hc.streams(S, i, gamma=True) for i in range(nc)])
        out["inj"].append([hc.inject(S, m) for m in range(len(mixers) - 1)])
        out["lo"].append([hc.rank(S, m) for m in range(len(mixers))])
        rows = [ov.phase_rows(p, ov.sp(S, p), slice(0, S))[:, :ov.H] for p in inputs]
        out["blk"].append([np.ascontiguousarray(r).view(bfloat16).astype(np.float32) for r in rows])
        t += S
    out = {k: [np.concatenate(v) for v in zip(*rows, strict=True)] for k, rows in out.items()}
    out["qsa"] = ov.qsa.keys(QSA, T // 4)
    out["sel"] = sel
    out["x0"] = np.asarray(G["hc_init"][:T], np.float32).reshape(T, ov.cfg.hc, -1)
    out["slots"] = ov.SLOTS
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
    d = emu.down(x, prefix, r["slots"])
    e = token_rel(r["lo"][m], d[:, :ref.cfg.hc_rank])
    assert e <= LO_TOL, f"lo {e:.2e}"
    if prefix != "output_hc":
        e = token_rel(r["inj"][m], d[:, ref.cfg.hc_rank:])
        assert e <= INJ_TOL, f"inject {e:.2e}"
    e = rounded_rel(r["blk"][m], emu.mix(x, r["lo"][m], prefix, r["slots"]))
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


@pytest.mark.parametrize("sizes", ["s8", "s8s"])
def test_down_rows(sizes: str) -> None:
    """Experts' downs of 16 rows a tile added by ``dacc`` and by ``xacc``: the same bits (module docstring)."""
    want, got = run(sizes)["x"], _slice_run(sizes, rows=True)["x"]
    assert len(got) == len(want) and all(np.array_equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("gate_up", ["IQ4_XS", "Q4_K"])
def test_down_tiles(gate_up: str) -> None:
    """The MoE layers of ``DOWNS`` (module docstring); gate and up of a format with a table (the helper's half of a tile
    in its RES object) and of one without."""
    layers = "|".join(map(str, DOWNS))
    g = GGUFFile(random_gguf(MODEL, experts=(256, 32), fill=rf"^blk\.({layers})\.(hc_ffn_norm|ffn_)", types={
        r"\.ffn_(gate|up)_exps\.": gate_up, **{rf"^blk\.{L}\.ffn_down_exps\.": q for L, q in DOWNS.items()}}))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HcTransfers, "KEEP", True)
        ov = QwenOverlay(g, layers=list(DOWNS), vocab=512, max_positions=2304, slots=8)
    assert {k[1] for k in ov.op.dpages} == {13, 11, 8}, ov.op.dpages
    ov.load()
    x = 0.3 * np.random.default_rng(1).standard_normal((T, ov.cfg.hc, ov.H)).astype(np.float32)
    xs, outs, t = [], [], 0
    for S in SIZES["s8"]:  # (the other weights are zeros: streams of equal weights 1)
        ov.step(x[t:t + S], t, logits=False)
        at = [ov.hc.streams(S, 2 * i + 1 + d) for i in range(len(DOWNS)) for d in (0, 1)]
        outs.append([after[:, 0] - before[:, 0] for before, after in zip(at[::2], at[1::2], strict=True)])
        rows = [ov.phase_rows((L, "moe_in"), ov.sp(S, (L, "moe_in")), slice(0, S))[:, :ov.H] for L in DOWNS]
        xs.append([np.ascontiguousarray(r).view(bfloat16).astype(np.float32) for r in rows])
        t += S
    for i, L in enumerate(DOWNS):
        v, got = (np.concatenate([step[i] for step in s]) for s in (xs, outs))
        def w(name: str, L: int = L) -> np.ndarray:
            return f32(g.tensor(f"blk.{L}.ffn_{name}.weight").dequantize())
        router, k = w("gate_inp"), ov.cfg.n_experts_used
        logits = v @ router.T
        ids, weights = moe_ref.moe_route(logits, k)
        want = moe_ref.moe_ffn(v, ids, weights, moe_ref.experts(g, L)) + moe_ref.shared_expert(
            v, w("gate_shexp"), w("up_shexp"), w("down_shexp"), w("gate_inp_shexp"))
        # (the tokens whose last expert no rounding of the router's input swaps for the next one)
        top = np.sort(logits, 1)[:, ::-1]
        clear = top[:, k - 1] - top[:, k] > 1e-3 * np.linalg.norm(v, axis=1) * np.linalg.norm(router, axis=1).max()
        e = [token_rel(a[None], b[None]) for a, b in zip(got[clear], want[clear], strict=True)]
        print(f"{DOWNS[L]} downs, layer {L}: median {np.median(e):.2e}, max {max(e):.2e} of {len(e)} tokens")
        assert len(e) >= 10 and max(e) <= MOE_TOL, (L, e)


def test_engram(emu: Emulation, sizes: str) -> None:
    """The Engram's x gamma in (x times its query's and key's norm weights) and its residual out (module docstring)."""
    r, ref = run(sizes), emu.ref
    i = order()[1]  # (the Engram's combine: the one before it gives its input)
    x, p = r["x"][i - 1], f"blk.{ENGRAM}.ple_"
    e = token_rel(r["xg"][i - 1], x * (ref.w(p + "norm_query.weight") * ref.w(p + "norm_key.weight")).reshape(ref.hc, ref.n))
    assert e <= XG_TOL, f"x gamma {e:.2e}"
    e = token_rel(r["x"][i], emu.engram(r["emb"], x, r["slots"]))
    print(f"residual vs the emulation {e:.2e}")
    assert e <= ENG_TOL, f"residual vs the emulation {e:.2e}"
    e = token_rel(r["x"][i], ref.engram(r["emb"], x)["out"])
    print(f"residual vs fp32 {e:.2e}")
    assert e <= ENG_F32[design_slots(sizes)], f"residual vs fp32 {e:.2e}"


def test_qsa_keys(emu: Emulation, sizes: str) -> None:
    """QSA's pooled index keys of the attention layer's blocks (module docstring)."""
    r, ref = run(sizes), emu.ref
    x = r["blk"][next(m for m, _, p in MIXERS if p == f"blk.{QSA}.hc_attn")]
    want = ref.qsa_pool(QSA, emu.gemv(x, f"blk.{QSA}.indexer.k_proj.weight", r["slots"]))
    e, q = token_rel(r["qsa"], values(want)), token_rel(values(want), want)
    print(f"keys vs the emulation's in bfp16 {e:.2e} (bfp16's own {q:.2e})")
    assert e <= QSA_TOL, f"keys vs the emulation {e:.2e}"
    e = token_rel(r["qsa"], ref.qsa_pool(QSA, ref.qsa_keys(QSA, x)))
    print(f"keys vs fp32 {e:.2e}")
    assert e <= QSA_F32, f"keys vs fp32 {e:.2e}"


def key16(score: np.ndarray) -> np.ndarray:
    """A block's 16-bit key of its fp32 score (``decode.qsa``: the bits' top 20 less those of 2^-12, - 32767, within
    +-32767; the last 12 bits rounded to nearest even)."""
    y = np.clip(f32(score).view(np.int32).astype(np.int64) - qsa_module.KEY_BASE, -qsa_module.KEY_CLAMP,
                qsa_module.KEY_CLAMP)
    return np.round(y / 4096).astype(np.int16)  # (numpy's round: to even)


def test_qsa_queries(emu: Emulation, sizes: str) -> None:
    """The selecting steps' index queries (QI) against the emulation's GEMV on the NPU's block input."""
    r = run(sizes)
    x = r["blk"][next(m for m, _, p in MIXERS if p == f"blk.{QSA}.hc_attn")]
    assert r["sel"], "no step selects"
    got, want = [], []
    for t, S, qi, _, _ in r["sel"]:
        got.append(qi.reshape(S, -1))
        want.append(emu.gemv(x[t:t + S], f"blk.{QSA}.indexer.q_proj.weight", r["slots"]))
    e = rounded_rel(np.concatenate(got), np.concatenate(want))
    print(f"index queries vs the emulation {e:.2e}")
    assert e <= IQ_TOL, f"index queries {e:.2e}"


def check_scores(ref: Qwen4Ref, keys: np.ndarray, sel: list, top: int = 0) -> None:
    """The selecting steps' block keys (K16) against those of the scores emulated in fp32 on the NPU's queries (normed
    and rotated, as bfp16) and the blocks' keys (``keys``: (blocks, dim)); with ``top``, of the blocks whose score is at
    least half a slot's top-th (a score near 0, where a head's products cancel, keeps few exact bits: its key may lie far
    from the emulation's, never near a selection)."""
    cfg = ref.cfg
    d, n = [], 0
    for t, S, qi, k16, _ in sel:
        pos = np.arange(t, t + S)
        q = rms_norm(qi, ref.w(f"blk.{QSA}.indexer.q_norm.weight"), cfg.rms_norm_eps)
        q = values(rope_partial(q, cfg.rope_theta(pos)))  # (the Q panels' bfp16)
        qk = np.einsum("shd,bd->shb", q, keys[:k16.shape[1]], dtype=np.float32)
        h = np.maximum(qk, 0)
        sc = (h[:, 0] + h[:, 2]) + (h[:, 1] + h[:, 3])
        want = key16(sc)
        for s in range(S):
            nv = (t + s + 1) // 4
            on = sc[s, :nv] >= np.sort(sc[s, :nv])[-top] / 2 if top else slice(None)
            d.append((k16[s, :nv].astype(np.int32) - want[s, :nv])[on])
            n += len(d[-1])
    d = np.concatenate(d)
    print(f"keys: {n}, equal {np.mean(d == 0):.3f}, within 1 {np.mean(abs(d) <= 1):.3f}, max {abs(d).max()}")
    assert abs(d).max() <= KEY_OFF and np.mean(abs(d) <= 1) >= 0.9


def check_selection(sel: list, top: int) -> None:
    """The selecting steps' bits: the top ``top`` of each slot's complete blocks by the NPU's keys (ties: the first
    blocks), every block from its complete ones on."""
    for t, S, _, k16, bits in sel:
        for s in range(S):
            nv = (t + s + 1) // 4
            want = np.ones(bits.shape[1], bool)
            if nv > top:
                order = np.argsort(-k16[s, :nv].astype(np.int32), kind="stable")
                want[:nv] = False
                want[order[:top]] = True
            np.testing.assert_array_equal(bits[s], want, err_msg=f"position {t + s}")


def test_qsa_scores(emu: Emulation, sizes: str) -> None:
    """The selecting steps' block keys against those of the scores emulated on the NPU's queries and keys."""
    r = run(sizes)
    check_scores(emu.ref, r["qsa"], r["sel"])


def test_qsa_selection(sizes: str) -> None:
    """The selecting steps' bits (``check_selection``) with a top of ``QSA_TOP`` blocks."""
    r = run(sizes)
    check_selection(r["sel"], QSA_TOP)


LONG = 53248  # (the long run's first position: past 4 x 12288, where the select's keys spill into the helper's scratch)
# (the pieces' test: segments of 512 groups, 4 pieces at LONG; a token's logits apart at most: the attention's partials
# merged in another order, its outputs ~1e-2 apart, ``tests/decode/test_attn256.py``'s ``test_attention_qsa_pieces``; a
# token at a near tie of its router that takes another expert: ~5e-2)
PIECE_SEG, PIECE_TOL, FLIP_TOL = 512, 2e-2, 1e-1
POOL = 97  # (the long run's distinct block keys: the threshold's ties spread over both of the select's key buffers)


# (the long runs' steps and their design's slots: on the design of 8, steps across a group of the caches (3 + 4 + 1
# slots: 5 rounds), steps that pool one block, two, two in two records)
LONG_STEPS = {"s4": ((1, 1, 1, 1, 4, 4), 4), "s8": ((1, 1, 1, 8, 8, 8, 2, 8, 8, 5), 8)}


@pytest.fixture(scope="module", params=list(LONG_STEPS))
def lsteps(request: pytest.FixtureRequest) -> str:
    """The long run's steps (``LONG_STEPS``)."""
    return request.param


@functools.cache
def long_run(gather: bool, steps: tuple[int, ...], slots: int, streamed: bool = False, seg: int = 0, pool: int = 0
             ) -> dict | Exception:
    try:
        return _long_run(gather, steps, slots, streamed, seg, pool)
    except Exception as e:  # noqa: BLE001
        return e


def _long_run(gather: bool, steps: tuple[int, ...], slots: int, streamed: bool, seg: int, pool: int) -> dict:
    """The slice's steps of ``steps`` slots from position ``LONG`` on, on the design of ``slots`` slots (the cursor
    jumped there; the attention layer's block keys drawn from ``POOL`` random ones, the model's top; its caches' history
    random), QSA's gather on or off (``qsa.GATHER``), the select streamed or not (``qsa.LONG_M``), segments of ``seg``
    groups (``attn256.SEG``, 0: the design's), on an expert pool of ``pool`` slots a layer, its host late once in every
    step (``Late``: each runs again; 0: every expert resident): per step its queries, block keys and bits, its logits and
    streams (out), the gather's words against the host's model (``gather_check``)."""
    require(MODEL)
    require_name(QWEN4)
    tokens, G = chat()
    g = GGUFFile(MODEL)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HcTransfers, "KEEP", True)
        mp.setattr(qsa_module, "GATHER", gather)
        if streamed:
            mp.setattr(qsa_module, "LONG_M", 1)
        if seg:
            mp.setattr(A1, "SEG", seg)
        if pool:
            Late.shorten(mp)
        img = QwenImage(g, QwenConfig.from_gguf(g), layers=LAYERS, vocab=4096, pool=pool)
        ov = QwenOverlay(g, layers=LAYERS, vocab=4096, max_positions=LONG + 64, slots=slots, image=img)
        emb = Engram(g, ov.cfg.engram).embed(tokens[:sum(steps)])
        ov.load()
        qsa, hc, nc = ov.qsa, ov.hc, order()[0][-1][1] + 1
        rng = np.random.default_rng(0)
        nr = -(-ov.max_positions // (qsa_module.RING * qsa_module.KEYS))  # (records of KEYS blocks: [d-block][key][9 B])
        keys = rng.standard_normal((POOL, qsa.dim)).astype(np.float32)[rng.integers(POOL, size=qsa_module.KEYS * nr)]
        recs = block_bytes(keys.reshape(nr, qsa_module.KEYS, -1, 8)).transpose(0, 2, 1, 3).reshape(-1)
        ov.dev.view("GOBJ")[qsa.recs[QSA]:qsa.recs[QSA] + recs.size] = recs
        ov.dev.flush("GOBJ", qsa.recs[QSA], recs.size)
        kv = ov.dev.view("KV")  # (the attention layer's history: random K and V, as stored)
        for h in range(ov.ash.kvh):
            gr = kv_groups(*rng.standard_normal((2, LONG, A1.HD)).astype(np.float32), ov.T, 1, dmajor=True)
            o = ov.kv_off[QSA] + h * ov.ash.head_bytes
            kv[o:o + gr.nbytes] = gr.reshape(-1)
        ov.dev.flush("KV")
        cur = ov.cur  # (the GDN cursor: the same place in a block of 8)
        cur.gpos, cur.gnext = cur.gpos + LONG, cur.gnext + LONG
        late = Late(ov) if pool else None
        sel, out, t = [], [], 0
        for S in steps:
            p = LONG + t
            if late is not None:
                late.arm()
            lg = ov.step(np.asarray(G["hc_init"][t:t + S], np.float32).reshape(S, ov.cfg.hc, -1), p,
                         engram=emb[t:t + S])
            n = (p + S) // 4
            sel.append((p, S, qsa.queries(S), qsa.block_keys(S, n), qsa.selection(S, n + 8)))
            out.append((np.array(lg), [np.array(hc.streams(S, i)) for i in range(nc)]))
            if gather or seg:
                gather_check(ov, p, S)
            t += S
        assert late is None or ov.expert_pool.void >= late.late == len(steps)
    return {"sel": sel, "out": out, "keys": qsa.keys(QSA, (LONG + t) // 4), "top": qsa.top}


def gather_check(ov: QwenOverlay, p: int, S: int) -> None:
    """A gathered step's words of the attention layer (``decode.qsa_gather``) against the host's model
    (``tests.decode.qsa_gather_ref`` of BM's bits): per sub-step and column its F_ATT objects' words, its compacted
    rows (CM), its pieces' objects' words and rows, its control stream (CTL), which the replay reads as the model's
    entries."""
    qsa, ash, dev = ov.qsa, ov.ash, ov.dev
    dev.fetch("ACT")
    act = dev.view("ACT")
    subs = ov.subs(p, S)
    assert qsa.gathers(subs), subs
    row, T = qsa.k["ROW_BYTES"], ov.T
    hdr = F_ATT_AT < QG.HDR_WORDS  # (the words the gather drains over an F_ATT object's)
    at = F_ATT_AT[hdr]
    for u, e, a, n, Z in qsa.sub_steps(subs):
        g = (p + a) // A1.POS_PER_GROUP
        bm = np.stack([act[qsa.bm + s * qsa.bmrow:qsa.bm + (s + 1) * qsa.bmrow] for s in range(a, a + n)])
        w = att_words(ash, subs, p)[0]
        for c in range(COLS):
            k = c % ash.nph
            lo, hi = ash.bounds(g)[k:k + 2]
            pieces = [QR.core_runs(bm, *QR.bounds(ash, g, z)[k:k + 2], g, QG.runs_cap(e))
                      for z in range(Z)]
            ents, gw = [[] for _ in pieces], qsa.gather_words(QSA, c, u).view(np.uint32).astype(np.int64)
            po = dev.address("ACT", qsa.po[c, u]) if Z > 1 else 0
            for r in range(e):
                want = np.zeros(QG.HDR_WORDS, np.int32)
                want[at] = w[u + r, c, hdr]
                fo = [ov.fatt_object(QSA, c, u + r, b) for b in range(len(ov.fobj))]
                got = [act[o:o + 4 * QG.HDR_WORDS].view(np.int32) for o in fo]
                got = [x for x in got if x[A1.M_POS] == p + a]
                assert len(got) == 1, (u, r, c)
                np.testing.assert_array_equal(got[0][at], QR.piece_words(want, pieces, lo, hi, k)[at],
                                              err_msg=f"F_ATT words: p {p} sub-step {u} round {r} column {c}")
                for z in range(1, Z):
                    o = qsa.po[c, u] + (z - 1) * T
                    np.testing.assert_array_equal(
                        act[o:o + 4 * QG.HDR_WORDS].view(np.int32)[at],
                        QR.piece_object(want, pieces[z], end=z == Z - 1, k=k)[at],
                        err_msg=f"piece {z}'s words: p {p} sub-step {u} column {c}")
                split = subs[u + r][2]
                h = (split & A1.SPLIT_KV) >> 2 if e == 2 else int(gw[QG.GW_KH])
                head = int(gw[QG.GW_HEAD + 2 * h] | gw[QG.GW_HEAD + 2 * h + 1] << 32)
                ring = int(gw[QG.GW_RING + 2 * h] | gw[QG.GW_RING + 2 * h + 1] << 32)
                for z, rs in enumerate(pieces):  # (a round's entries after the round before's; pieces: one round)
                    ents[z] += QR.entries(rs, head=head, ring=ring, T=T, k=k, nph=ash.nph, g=g, p=p + a, S=n,
                                          pkt=int(gw[QG.GW_PKT + (e == 2)]), nxt=po + z * T if z < Z - 1 else None)
            for z, rs in enumerate(pieces):
                o = qsa.cm[c, u] if not z else qsa.po[c, u] + (z - 1) * T + A1.PIECE_ROWS
                np.testing.assert_array_equal(act[o:o + n * A1.QSA_ROW].reshape(n, A1.QSA_ROW)[:, :row],
                                              QR.compact(bm, rs, row), err_msg=f"rows: p {p} sub-step {u} column {c} "
                                              f"piece {z}")
            base = dev.address("ACT", qsa.ctl[c, u])
            words = act[qsa.ctl[c, u]:qsa.ctl[c, u] + QG.ctl_bytes(qsa.zmax)].view(np.uint32)
            want = QR.stream(ents, base)
            for z, pe in enumerate(ents):  # (each piece's blocks; block 0 with the first)
                a0, a1 = QG.block_at(1, z) // 4, QG.block_at(-(-len(pe) // QG.PER_BLOCK), z) // 4 + QG.BLOCK_WORDS
                np.testing.assert_array_equal(words[0 if not z else a0:a1], want[0 if not z else a0:a1],
                                              err_msg=f"CTL: p {p} sub-step {u} column {c} piece {z}")
            data, rd, lock, most = QR.replay(words, base)
            flat = [x for pe in ents for x in pe]
            assert data == flat and rd == QR.reads(flat) and lock == QG.DONE and most <= 3, (p, u, c, lock, most)


def long(lsteps: str, gather: bool = True, ones: bool = False, streamed: bool = False, seg: int = 0,
         pool: bool = False) -> dict:
    """``long_run``'s of ``LONG_STEPS[lsteps]`` (``ones``: as many steps of one slot on the same design; ``pool``: on the
    smallest expert pool), its failure raised again."""
    steps, slots = LONG_STEPS[lsteps]
    r = long_run(gather, (1,) * sum(steps) if ones else steps, slots, streamed, seg, 8 * slots if pool else 0)
    if isinstance(r, Exception):
        raise r
    return r


def test_qsa_scores_long(emu: Emulation, lsteps: str) -> None:
    """The long run's block keys against those of the scores emulated on the NPU's queries and keys, where they reach
    half the selection's threshold (random keys: many scores near 0)."""
    r = long(lsteps)
    check_scores(emu.ref, r["keys"], r["sel"], r["top"])


def test_qsa_selection_long(lsteps: str) -> None:
    """The long run's bits (``check_selection``) with the model's top."""
    r = long(lsteps)
    check_selection(r["sel"], r["top"])


def test_qsa_select_streamed(lsteps: str) -> None:
    """The long run with the select streamed past one K16 object (``qsa.LONG_M``: the long form, ``hlong``, of the
    rows past 64K positions) against the select that holds the row: the same bits, logits and streams."""
    got, want = long(lsteps, streamed=True), long(lsteps)
    for (p, S, *_, bg), (*_, bw) in zip(got["sel"], want["sel"], strict=True):
        np.testing.assert_array_equal(bg, bw, err_msg=f"p {p} S {S}: bits")
    check_same(got, want)


def check_same(got: dict, want: dict) -> None:
    """Two long runs of the same steps: every step's logits and streams bit for bit."""
    for t, ((lg, xs), (lw, xw)) in enumerate(zip(got["out"], want["out"], strict=True)):
        np.testing.assert_array_equal(lg, lw, err_msg=f"step {t}: logits")
        for i, (x, y) in enumerate(zip(xs, xw, strict=True)):
            np.testing.assert_array_equal(x, y, err_msg=f"step {t}: combine {i}'s streams")


def test_qsa_gather_long(lsteps: str) -> None:
    """QSA's gather over the long run (its words checked in each step, ``gather_check``): every step's logits and streams
    bit-identical to the masked form's (every group of a core's range streamed, its unselected blocks masked: a masked
    group adds exactly nothing)."""
    check_same(long(lsteps), long(lsteps, False))


def test_pool_long(lsteps: str) -> None:
    """The long run on an expert pool, the host late once in every step: the bits of the resident run. The waits of its
    MoE layers (``moe.mailbox``) and the gather of its attention layer push their tasks by the same control packets, and a
    step that runs again reads the words that the gather wrote over its attention objects', as the host wrote them."""
    check_same(long(lsteps, pool=True), long(lsteps))


def test_qsa_steps_long(lsteps: str) -> None:
    """The long run's steps of several slots, gathered (the units of the union of the slots' selections), against steps
    of one at the same positions on the same design: the logits and streams of each slot bit for bit
    (``decode.qsa_gather``: a group another slot selected is fully masked for this one)."""
    check_ones(lsteps, long(lsteps), long(lsteps, ones=True))


def check_ones(lsteps: str, got: dict, ones: dict) -> None:
    """A long run's steps against steps of one (``test_qsa_steps_long``)."""
    t = 0
    for S, (lg, xs) in zip(LONG_STEPS[lsteps][0], got["out"], strict=True):
        for s in range(S):
            lw, xw = ones["out"][t + s]
            np.testing.assert_array_equal(lg[s], lw[0], err_msg=f"position {LONG + t + s}: logits")
            for i, (x, y) in enumerate(zip(xs, xw, strict=True)):
                np.testing.assert_array_equal(x[s], y[0], err_msg=f"position {LONG + t + s}: combine {i}'s streams")
        t += S


def test_qsa_pieces_long(lsteps: str) -> None:
    """The long run with segments of ``PIECE_SEG`` groups (4 pieces a sub-step; the gather's words of each checked in
    each step): its steps of several slots bit-identical to steps of one, and every token's logits within ``PIECE_TOL`` of
    the run without pieces, but for one at most that takes another expert (``FLIP_TOL``)."""
    got = long(lsteps, seg=PIECE_SEG)
    check_ones(lsteps, got, long(lsteps, ones=True, seg=PIECE_SEG))
    errs = [token_rel(g[None], w[None]) for (lg, _), (lw, _) in zip(got["out"], long(lsteps)["out"], strict=True)
            for g, w in zip(lg, lw, strict=True)]
    assert sum(e > PIECE_TOL for e in errs) <= 1 and max(errs) <= FLIP_TOL, errs
