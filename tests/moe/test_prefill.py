"""An MoE layer's prefill operators (artlite/moe: the router, the shared expert, the experts' work lists, the combine)
on the decode images (``qwen35.image.QwenImage``, ``flint.image.FlintImage``, ``minicpm5.image.MiniCPM5Image``: layers
packed in host memory, each GEMM's W argument copied to the device) of Qwen3.6-35B-A3B Q4_K_M (layers 3, 5: Q6_K / Q4_K
downs), Occamy 1.0 APEX (layers 3, 13: Q3_K / IQ3_XXS experts, a Q5_K shared expert), Flint's official file (layer 2:
Q4_1_64 tiles, the top 6 by sigmoid, an ungated shared expert of 1024) and ggml-org's Q8_0 MTP file of Qwen3.6-35B-A3B
(its block, layer 40: Q8_0 experts and shared expert, gate / up passes of half a SiLU group), the experts of
ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO IQ3_S, Q3_K and IQ2_S (IQ1_S .. IQ3_S, Q2_0, Q2_K and Q5_K tiles, many of 20 .. 32
rows; Q2_K downs of two header units), and MiniCPM5-15B-A2.5B Q4_K_M (layers 3, 5: Q4_K / Q6_K downs; 160 experts, the
top 16 by sigmoid + a bias per expert, an ungated shared expert of 512), against fp64 models on the operators' own
inputs. The shared expert also in the formats that none of these files has it in, on random weights in MiniCPM5's shapes
(``RANDOM``). The combine's sizes with ``t_param`` (its token loop from ``CHUNK_T``, MoEPrefill's, or from MoE's
``CHUNK_PARAM``) share one device (host only)."""


import dataclasses
import functools

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

import artlite
from artlite.decode.route import centred_bias, column_experts
from artlite.gguf_model import GGUFFile
from artlite.model_config import (
    flint_gguf,
    inkling_gguf,
    minicpm5_gguf,
    occamy_gguf,
    qwen4_gsq_gguf,
    qwen_gguf,
    qwen_mtp_gguf,
)
from artlite.moe import gemm as MG
from artlite.moe.gather import CombineOperator, shared_w
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.operators.fused.design import without_sequences
from artlite.prefill.chunks import CHUNK_T, SUB_T
from artlite.prefill.norm import PrefillNormOperator
from artlite.prefill.row_group import row_group_gemm

from ..common import to_numpy
from ..model_files import require
from ..np_ops import sigmoid
from ..numerics import rel_max, to_panels
from ..random_model import random_gguf
from . import ref
from .plans import computed, random_plan, rows_of

# (model, layer): the layers each image holds
MODELS = {"35B-A3B": (lambda: qwen_gguf("Q4_K_M", "35B-A3B"), (3, 5)), "occamy": (occamy_gguf, (3, 13)),
          "flint": (flint_gguf, (2,)), "mtp8": (lambda: qwen_mtp_gguf("Q8_0"), (40,)),
          "minicpm5": (minicpm5_gguf, (3, 5)),
          **{f"gsq-{q}": (lambda q=q: qwen4_gsq_gguf(q), L) for q, L in (("IQ3_S", (1, 2, 3, 4, 5)), ("Q3_K", (1, 37)),
                                                                        ("IQ2_S", (0, 1)))}}
FLINT = "flint"  # (its block's norm: ffn_norm; sigmoid gating; no shared gate)
MINICPM = "minicpm5"  # (as Flint, with a bias per expert and the weights times a scale: ``_routing``)
# MiniCPM5's layer 3 of random weights in other formats: "minicpm5:<format>" its shared expert, "minicpm5:exps-<format>" its
# experts (``FILLED`` of them; the other expert tensors zeros), "<gate>+<up>" for a format: gate and up in two, down in
# the gate's (the published Qwen4 builds' most frequent pairs, the largest weight objects, of which a core holds one, and
# tiles of rows past a window)
RANDOM = ("BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q3_K", "Q2_K", "Q2_0", "NVFP4", "MXFP4", "IQ4_NL", "IQ4_XS", "IQ3_S",
          "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S")
SPLIT = ("Q4_K+Q5_K", "IQ3_S+IQ4_XS", "IQ4_XS+Q4_K", "IQ3_XXS+IQ2_S", "Q5_K+Q8_0", "Q8_0+Q6_K", "Q2_K+Q3_K", "IQ1_S+IQ4_XS")
FILLED = 4
INKLING = "inkling"  # (its router alone: no shared expert, sigmoid gating with a bias per expert)
MODELS |= {INKLING: (inkling_gguf, (6,))}


def _formats(fmt: str, *, experts: bool) -> str:
    """MiniCPM5's file with layer 3's shared expert, or its experts, of random weights in ``fmt`` ("<gate>+<up>": two)."""
    kind = "_exps" if experts else "_shexp"
    gate, _, up = fmt.partition("+")
    types = {rf"^blk\.3\.ffn_up{kind}\.": up or gate, rf"^blk\.3\..*{kind}\.": gate}
    return random_gguf(minicpm5_gguf(), types=types, fill=rf"^blk\.3\.(.*{kind}{'' if experts else '|ffn_norm'})\.",
                       experts=(32, FILLED) if experts else None)


MODELS |= {f"{MINICPM}:{q}": (functools.partial(_formats, q, experts=False), (3,)) for q in (*RANDOM, *SPLIT)}
MODELS |= {f"{MINICPM}:exps-{q}": (functools.partial(_formats, q, experts=True), (3,))
           for q in ("Q8_0", "Q5_K", *RANDOM, *SPLIT)}
MTP = "mtp8"  # (an MTP file: its block's image, ``qwen35.draft.DraftImage``)
# (the router's design is a model's; Inkling 2 Mini's: an input width with a partial last K chunk)
ROUTER = [("35B-A3B", 3), ("occamy", 3), ("flint", 2), ("minicpm5", 3), (INKLING, 6)]
EXPERTS = [("35B-A3B", 3), ("35B-A3B", 5), ("occamy", 3), ("occamy", 13), ("flint", 2),
           ("mtp8", 40), *(("gsq-IQ3_S", L) for L in (1, 2, 3, 4, 5)), ("gsq-Q3_K", 1), ("gsq-Q3_K", 37),
           ("gsq-IQ2_S", 0), ("gsq-IQ2_S", 1), ("minicpm5", 3), ("minicpm5", 5),  # (every expert format once)
           *((f"{MINICPM}:exps-{q}", 3) for q in ("Q8_0", "Q5_K", *RANDOM, *SPLIT))]
BLOCK = [("35B-A3B", 5), ("occamy", 13), ("flint", 2), ("mtp8", 40), ("minicpm5", 3), ("minicpm5", 5)]
# (downs of 16-row and of 32-row tiles: their rows also as bfp16 blocks, ``y_bfp16``)
Y_BLOCKS = [("35B-A3B", 5), ("minicpm5", 3), (f"{MINICPM}:exps-Q2_0", 3)]
_state: dict[str, object] = {}


def _family(model: str) -> str:
    """A ``MODELS`` name's model (``RANDOM``'s: MiniCPM5)."""
    return model.split(":")[0]


def _image(model: str = "35B-A3B") -> tuple[GGUFFile, object, np.ndarray]:
    """A model's image of its layers, packed (cached per module)."""
    path, layers = MODELS[model][0](), MODELS[model][1]
    require(path)
    if _state.get("model") != model:
        g = GGUFFile(path)
        if model == FLINT:
            from models.flint.image import FlintImage
            img = FlintImage(g, layers=list(layers), vocab=COLS * 64)
        elif _family(model) == MINICPM:
            from models.minicpm5.image import MiniCPM5Image
            img = MiniCPM5Image(g, layers=list(layers), vocab=COLS * 64)
        elif model == INKLING:
            from models.inkling2.image import InklingImage
            img = InklingImage(g, layers=list(layers), vocab=COLS * 1024)
        elif model == MTP:
            from models.qwen35.draft import DraftImage, mtp_config
            img = DraftImage(g, mtp_config(g), layers=list(layers))
        else:
            from models.qwen35.image import QwenImage
            img = QwenImage(g, layers=list(layers), vocab=COLS * 64)
        W = np.zeros(img.nbytes, np.uint8)
        img.pack(W)
        _state.update(model=model, g=g, img=img, W=W)
    return _state["g"], _state["img"], _state["W"]


def _w_arg(op: object, W: np.ndarray, w_off: int, dev: object) -> object:
    """A GEMM's W argument from the image (zeros outside it)."""
    w = np.zeros(op.w_bytes, np.uint8)
    a, b = max(w_off, 0), min(w_off + op.w_bytes, W.size)
    w[a - w_off:b - w_off] = W[a:b]
    return artlite.from_numpy(w.view(bfloat16), dev)


def _wn(model: str, g: GGUFFile, L: int) -> np.ndarray:
    """The MoE block's norm weight (fp64)."""
    name = "ffn_norm" if _family(model) in (FLINT, MINICPM, INKLING) else "post_attention_norm"
    return np.asarray(g.tensor(f"blk.{L}.{name}.weight").dequantize(), np.float64).reshape(-1)


def _routing(model: str, g: GGUFFile, L: int, cfg: object) -> dict[str, object]:
    """The routing of a model's layer, ``moe.ref.moe_route``'s and ``plan.route``'s arguments (minicpm5: the layer's
    biases less their smallest, as the prefill and the decode hold them, and the weights' scale)."""
    if model == INKLING:
        bias = np.asarray(g.tensor(f"blk.{L}.exp_probs_b.bias").dequantize(), np.float32).reshape(-1)
        return {"gating": "sigmoid", "bias": bias}
    if _family(model) != MINICPM:
        return {"gating": "sigmoid" if model == FLINT else "softmax"}
    bias = centred_bias(np.asarray(g.tensor(f"blk.{L}.exp_probs_b.bias").dequantize(), np.float32).reshape(-1))
    return {"gating": "sigmoid", "bias": bias, "scale": cfg.expert_scale}


def _logits(c: np.ndarray, E: int) -> np.ndarray:
    """(T, E) the experts' logits of the router's output (T, COLS, pitch): column i's rows in ``column_experts``'
    order."""
    out = np.empty((len(c), E), c.dtype)
    out[:, column_experts(E).reshape(-1)] = c[:, :, :E // COLS].reshape(len(c), E)
    return out


def _clear(logits: np.ndarray, k: int, routing: dict[str, object]) -> np.ndarray:
    """(T,) whether the k-th and the (k + 1)-th largest of what the routing orders by (the logits; with a bias, sigmoid
    + bias) are more than 1e-3 apart."""
    key = logits if routing.get("bias") is None else sigmoid(logits) + routing["bias"]
    srt = np.sort(key, 1)[:, ::-1]
    return srt[:, k - 1] - srt[:, k] > 1e-3


def _f32(g: GGUFFile, name: str) -> np.ndarray:
    t = g.tensor(name)
    return np.asarray(t.dequantize(), np.float64).reshape(t.rows, t.cols)


def _unpaced(op: object) -> object:
    """A paced prefill GEMM's standalone twin (its constructor's arguments, pace None, periodic False): the paced design
    reads its level from a library's scratchpad, which a standalone program has none of (its outputs are the twin's at
    every level: tests/prefill/test_gemm.py), and only a library writes out a runtime sequence's periodic regions (the
    same kernels: ``GemmQOperator``'s ``periodic``)."""
    args, kwargs = op._ctor
    return type(op)(*args, **{**kwargs, "pace": None, "periodic": False})


@pytest.mark.parametrize(("model", "L"), ROUTER)
def test_router(model: str, L: int) -> None:
    """The post-attention norm with lo panels (``PrefillNormOperator(lo=True)``), then the router GEMM
    (``moe.gemm.router``: BFP16 hi / lo rows against x hi + lo, fp32 pairs): the logits within 5e-5 of fp64 math on the
    bf16 residual (rms, the fp32 norm weight, the F32 rows; x hi + lo carries ~2^-16 of each block's maximum: 2.6e-5, the
    logits 3.1-4.2e-5), the shared gate's within 8e-5 (one row: 4.6-5.8e-5); the top k the oracle's where the k-th / (k + 1)-th
    gap exceeds 1e-3."""
    g, img, W = _image(model)
    cfg = img.cfg
    T, H, E = 256, cfg.hidden_size, cfg.n_experts
    region = img.region(L, "router" if model == INKLING else "moe_in")
    gm = MG.router(region, T)
    op = _unpaced(gm.op)
    norm = PrefillNormOperator(T=T, E=H, eps=cfg.rms_norm_eps, lo=True, add=model != INKLING)  # (Inkling's: no delta)
    norm.compile(), op.compile()
    dev = norm.device
    rng = np.random.default_rng(L)
    x = (rng.standard_normal((T, H)) * 2).astype(np.float32).astype(bfloat16)
    wn = _wn(model, g, L)
    xb = artlite.from_numpy(x.reshape(-1), dev)
    xn = artlite.empty((2 * T * H * 9 // 16,), dtype=bfloat16, device=dev)
    wb = artlite.from_numpy(wn.astype(np.float32).astype(bfloat16), dev)
    if norm.add:
        norm.dispatch(xb, artlite.from_numpy(np.zeros(T * H, bfloat16), dev), wb, xb, xn)
    else:
        norm.dispatch(xb, wb, xn)
    C = artlite.empty((T, op.N), dtype=bfloat16, device=dev)
    op.dispatch(xn, _w_arg(op, W, gm.w_off, dev), C)
    C.sync_from_device()
    c = C.numpy().view(np.float32).reshape(T, COLS, MG.router_pitch(region))
    got = c[:, :, :E // COLS].reshape(T, E) if model == INKLING else _logits(c, E)  # (Inkling's columns: runs)
    xd = x.astype(np.float64)
    xr = xd / np.sqrt((xd ** 2).mean(-1, keepdims=True) + cfg.rms_norm_eps) * wn
    want = xr @ _f32(g, f"blk.{L}.ffn_gate_inp.weight").T
    err, err_sg = rel_max(got, want), 0.0
    if MG.gated(region):
        want_sg = xr @ _f32(g, f"blk.{L}.ffn_gate_inp_shexp.weight")[0]
        err_sg = rel_max(c[:, :, MG.router_gate(region)], np.repeat(want_sg[:, None], COLS, 1))
    print(f"layer {L}: logits rel-rms {err:.2e}, shared gate {err_sg:.2e}")
    assert err < 5e-5 and err_sg < 8e-5
    routing = _routing(model, g, L, cfg)
    ids, _ = ref.moe_route(got.astype(np.float32), cfg.n_experts_used, **routing)
    rids, _ = ref.moe_route(want.astype(np.float32), cfg.n_experts_used, **routing)
    clear = _clear(want.astype(np.float32), cfg.n_experts_used, routing)
    assert (np.sort(ids, 1) == np.sort(rids, 1)).all(1)[clear].all()


def _normed(model: str, L: int, T: int) -> tuple[object, object, np.ndarray, np.ndarray]:
    """The post-attention norm (lo panels) of random bf16 x on the device: (its device, xn [hi | lo] panels, x fp64,
    x / rms(x) w fp64)."""
    g, img, _ = _image(model)
    cfg = img.cfg
    H = cfg.hidden_size
    norm = PrefillNormOperator(T=T, E=H, eps=cfg.rms_norm_eps, lo=True).compile()
    dev = norm.device
    rng = np.random.default_rng(100 + L)
    x = (rng.standard_normal((T, H)) * 2).astype(np.float32).astype(bfloat16)
    wn = _wn(model, g, L)
    xb = artlite.from_numpy(x.reshape(-1), dev)
    xn = artlite.empty((2 * T * H * 9 // 16,), dtype=bfloat16, device=dev)
    norm.dispatch(xb, artlite.from_numpy(np.zeros(T * H, bfloat16), dev),
                  artlite.from_numpy(wn.astype(np.float32).astype(bfloat16), dev), xb, xn)
    xd = x.astype(np.float64)
    return dev, xn, xd, xd / np.sqrt((xd ** 2).mean(-1, keepdims=True) + cfg.rms_norm_eps) * wn


SHARED = [("35B-A3B", 3, 256), ("35B-A3B", 5, 64), ("occamy", 3, 128), ("occamy", 13, 64), ("flint", 2, 256),
          ("mtp8", 40, 128), ("mtp8", 40, 64), ("minicpm5", 3, 256), ("minicpm5", 5, 64),
          *((f"{MINICPM}:{q}", 3, 256) for q in (*RANDOM, *SPLIT))]


@pytest.mark.parametrize(("model", "L", "T"), SHARED)
def test_shared_gate_up(model: str, L: int, T: int) -> None:
    """The shared expert's gate / up (``moe.gemm.shared_gate_up``: Q4_K, Occamy's Q5_K planar SiLU groups, the MTP
    block's Q8_0 half groups; ``RANDOM``'s and ``SPLIT``'s) on the norm's hi panels: silu(gate) up within 2.5e-2 rms of fp64 on their
    values (the bfp16 weights, the bf16 C tile over 32 k-tiles, the bfp16 output panels: ~2.0e-2 in Q4_K and Q5_K, 1.5e-2 in
    Q8_0), its largest error within 4.5e-2 of the largest value (Occamy's layer 3: 4.1e-2 at that value itself)."""
    g, img, W = _image(model)
    cfg = img.cfg
    H, F = cfg.hidden_size, cfg.shared_ffn
    gm = MG.shared_gate_up(img.region(L, "moe_in"), T, width=F)
    op = _unpaced(gm.op).compile()
    dev, xn, _, _ = _normed(model, L, T)
    xn.sync_from_device()
    pan = np.zeros(2 * op.M * H * 9 // 16, bfloat16)  # (op.M: T, or whole token chunks of three core rows)
    pan[:xn.numpy().size] = xn.numpy()
    out = artlite.empty((op.M * F * 9 // 16,), dtype=bfloat16, device=dev)
    op.dispatch(artlite.from_numpy(pan, dev), _w_arg(op, W, gm.w_off, dev), out)
    out.sync_from_device()
    got = bfp16.from_panels(out.numpy()[:T * F * 9 // 16], T, F).astype(np.float64)
    xh = bfp16.from_panels(pan[:2 * T * H * 9 // 16], T, 2 * H).astype(np.float64)[:, :H]
    b = f"blk.{L}."
    gate, up = xh @ _f32(g, b + "ffn_gate_shexp.weight").T, xh @ _f32(g, b + "ffn_up_shexp.weight").T
    with np.errstate(over="ignore"):  # (NVFP4's random scales: gates below -709)
        want = gate / (1 + np.exp(-gate)) * up
    err, rms = rel_max(got, want), np.sqrt(((got - want) ** 2).mean() / (want ** 2).mean())
    print(f"layer {L} T {T}: shared silu(gate) up err {err:.2e}, rms {rms:.2e}")
    assert err < 4.5e-2 and rms < 2.5e-2


@pytest.mark.parametrize(("model", "L", "T"), [c for c in SHARED if "+" not in c[0]])
def test_shared_down(model: str, L: int, T: int) -> None:
    """The shared expert's down (``prefill.row_group``: row groups of 2, GemmQd; Q6_K / Q4_K in the 35B's layers 3 / 5,
    Occamy's Q5_K of 13 rows, the MTP block's Q8_0; ``RANDOM``'s) on random bfp16 panels of the shared width: every
    column's outputs at its pitch within 1.7e-2 of the exact product on the panels' values (the largest error over the largest
    value: ~0.9e-2 for Q6_K, 1.0e-2 for Q8_0, 1.4-1.5e-2 for Q4_K)."""
    g, img, W = _image(model)
    cfg = img.cfg
    H, F = cfg.hidden_size, cfg.shared_ffn
    region = img.region(L, "sdown")
    pitch = MG.shared_pitch(img, [L])
    gm = row_group_gemm(region, T, pitch=pitch)
    op = _unpaced(gm.op).compile()
    dev = op.device
    A = (torch.randn(T, F, generator=torch.Generator().manual_seed(L)) * 0.5).bfloat16()
    pan = to_panels(to_numpy(A))
    Aq = bfp16.from_panels(pan, T, F).astype(np.float64)
    C = artlite.from_numpy(np.zeros((op.M, op.N), bfloat16), dev)
    op.dispatch(artlite.from_numpy(np.concatenate([pan, np.zeros(op.M * F * 9 // 16 - pan.size, bfloat16)]), dev),
                _w_arg(op, W, gm.w_off, dev), C)
    C.sync_from_device()
    c = C.numpy().astype(np.float32)[:T].reshape(T, COLS, pitch)[:, :, :H // COLS].reshape(T, H)
    want = Aq @ _f32(g, f"blk.{L}.ffn_down_shexp.weight").T
    err = rel_max(c, want)
    print(f"layer {L} ({region.blocks[0].fmt}) T {T}: shared down err {err:.2e}")
    assert err < 1.7e-2


@pytest.mark.parametrize(("model", "L"), EXPERTS)
def test_expert_gemms(model: str, L: int) -> None:
    """The experts' gate / up and down (``moe.expert_gemm``: per column a work list of 192-token chunks, each of a
    random expert, rows 64 .. 191 active or not, some of two columns' chunks pairs of one expert that read its weights
    once (bit for bit as with weights of their own); the weights, A strips and drains pushed by the column's control
    stream) in one program: per chunk H = silu(gate) up within 2.2e-2 rms of fp64 on the chunk's A panels (Q4_K the
    most: 2.0e-2), the down within 1.2e-2 of the exact product of the NPU's H (both halves; the 35B's Q4_K gate / up,
    Q6_K / Q4_K downs; Occamy's Q3_K and IQ3_XXS; the MTP block's Q8_0, gate / up in half SiLU groups; the GSQ files'
    formats), the largest errors within 4.5e-2 and 2e-2 of the largest values, on the rows computed (the bands before the
    markers in A, ``ExpertGemmOperator.marks``, and in H); an inactive chunk's rows 64 .. (but the column's last chunk's)
    untouched; columns of 1 .. cap chunks. ``Y_BLOCKS``: the down writing bfp16ebs8 blocks too (``y_bfp16``), its rows
    the bf16 ones rounded to such blocks, bit for bit."""
    from artlite.moe import plan as MP
    from artlite.moe.expert_gemm import CHUNK, N_PARAM, ExpertGemmOperator, M
    from artlite.operators.fused import Library
    from artlite.txn import device_address

    g, img, W = _image(model)
    cfg = img.cfg
    H, F, cap = cfg.hidden_size, cfg.expert_ffn, 4
    gu_r, dn_r = img.region(L, "exp_gu"), img.region(L, "exp_down")
    gu = ExpertGemmOperator.of("gu", gu_r, cap=cap, out=F)
    dn = ExpertGemmOperator.of("down", dn_r, cap=cap, out=H)
    dnb = ExpertGemmOperator.of("down", dn_r, cap=cap, out=H, y_bfp16=True) if (model, L) in Y_BLOCKS else None
    lib = Library(f"t_moe_eg_{model}{L}", [gu, dn, *([dnb] if dnb else [])]).compile().load()
    dev = lib.device
    plan = random_plan(np.random.default_rng(L), cap=cap, E=FILLED if ":" in model else cfg.n_experts)
    plan.sizes[1] = np.minimum(plan.sizes[1], M)  # (a column whose only rows 64 .. are its last chunk's)
    ns = plan.counts
    Wd = artlite.empty((img.nbytes // 2,), dtype=bfloat16, device=dev)
    Wd._raw.map()[:] = W
    Wd._raw.sync_to_device()
    A = (torch.randn(COLS, cap, CHUNK, H, generator=torch.Generator().manual_seed(L)) * 0.5).bfloat16()
    pan = np.stack([np.stack([to_panels(to_numpy(A[c, k])) for k in range(cap)]) for c in range(COLS)])
    XP = artlite.from_numpy(pan.reshape(-1), dev)
    gu.marks(plan, XP._raw.map())
    UNSET = 0x7FC1  # (what no drain writes)
    Hb = artlite.empty((COLS * cap * gu.c_slot,), dtype=bfloat16, device=dev)
    Yb = artlite.empty((COLS * cap * dn.c_slot,), dtype=bfloat16, device=dev)
    cbs = [artlite.empty((COLS * op.cb_words * 2,), dtype=bfloat16, device=dev) for op in (gu, dn)]
    bufs = (*cbs, XP, Hb, Yb)
    w, cgu, cdn, xp, h, y = (device_address(b, 0, lib._ctx) for b in (Wd, *bufs))
    lib.set_params({f"{N_PARAM}{c}": int(ns[c]) for c in range(COLS)})

    def run(plan: MP.Plan) -> tuple[np.ndarray, np.ndarray]:  # (H, Y as int16)
        for op, cb, at, region, a_in, out in ((gu, cbs[0], cgu, gu_r, xp, h), (dn, cbs[1], cdn, dn_r, h, y)):
            op.streams(plan, slab=w + region.offset, half_bytes=region.col_stride, a=a_in, c=out, at=at,
                       out=cb._raw.map().view(np.uint32).reshape(COLS, -1))
            cb._raw.sync_to_device()
        for b in (Hb, Yb):
            b._raw.map().view(np.int16)[:] = UNSET
            b._raw.sync_to_device()
        lib.run([(0, [cgu, xp, h]), (1, [cdn, h, y])], bufs=[b._raw for b in (Wd, *bufs)])
        for b in (Hb, Yb):
            b.sync_from_device()
        return tuple(b.numpy().view(np.int16).copy() for b in (Hb, Yb))

    got = run(plan)
    if dnb:  # (the same H, the down's rows as blocks)
        Bb = artlite.from_numpy(np.full(COLS * cap * dnb.c_slot, UNSET, np.int16).view(bfloat16), dev)
        cbb = artlite.empty((COLS * dnb.cb_words * 2,), dtype=bfloat16, device=dev)
        cbd, b = (device_address(x, 0, lib._ctx) for x in (cbb, Bb))
        dnb.streams(plan, slab=w + dn_r.offset, half_bytes=dn_r.col_stride, a=h, c=b, at=cbd,
                    out=cbb._raw.map().view(np.uint32).reshape(COLS, -1))
        cbb._raw.sync_to_device()
        lib.run([(2, [cbd, h, b])], bufs=[x._raw for x in (Wd, *bufs, cbb, Bb)])
        Bb.sync_from_device()
        yb = dnb.y_rows(Bb.numpy().view(np.int16).reshape(COLS, cap, -1))[..., :H]
    own = run(dataclasses.replace(plan, shared=np.zeros_like(plan.shared)))  # (every chunk with weights of its own)
    hr, ho = (p[0].reshape(COLS, cap, -1) for p in (got, own))
    hv = hr.view(bfloat16)
    yr, yo = (dn.y_rows(p[1].reshape(COLS, cap, -1))[..., :H] for p in (got, own))
    yv = yr.view(bfloat16)
    ex_w = ref.experts(g, L)
    errs: dict[str, list[tuple[float, float]]] = {"H": [], "down": []}  # (per chunk: largest, rms)
    for c in range(COLS):
        for k in range(int(ns[c])):
            rows = CHUNK if plan.sizes[c, k] > M or k == ns[c] - 1 else M
            gate, up, down = (np.asarray(m, np.float64) for m in ex_w(int(plan.experts[c, k])))
            r = computed(plan, c, k)
            aq = bfp16.from_panels(pan[c, k], CHUNK, H).astype(np.float64)[r]
            hg, hu = aq @ gate.T, aq @ up.T
            g = rows // 8 * F // 8 * 36  # (H: the rows' token groups' panels first)
            assert (hr[c, k, :g] != UNSET).any() and (hr[c, k, g:] == UNSET).all(), (c, k, rows)
            assert (yr[c, k, rows:] == UNSET).all() and not (yr[c, k, :rows] == UNSET).all(axis=1).any(), (c, k)
            assert np.array_equal(*(h.reshape(CHUNK // 8, -1)[r[::8] // 8] for h in (hr[c, k], ho[c, k]))), (c, k)
            assert np.array_equal(yr[c, k, r], yo[c, k, r]), (c, k)
            if dnb:
                assert np.array_equal(yb[c, k, r], bfp16.values(yv[c, k, r].astype(np.float32))), (c, k)
            got_h = bfp16.from_panels(hv[c, k], CHUNK, F).astype(np.float64)
            with np.errstate(over="ignore"):  # (NVFP4's random scales: gates below -709)
                act = hg / (1 + np.exp(-hg)) * hu
            for name, x, want in (("H", got_h[r], act),
                                  ("down", yv[c, k, r].astype(np.float64), got_h[r] @ down.T)):
                errs[name].append((rel_max(x, want), np.sqrt(((x - want) ** 2).mean() / (want ** 2).mean())))
    worst = {name: np.max(e, 0) for name, e in errs.items()}
    print(f"layer {L}: chunks {ns.tolist()}, {plan.shared.tolist()} of pairs; "
          + ", ".join(f"{name} err max {m:.2e}, rms {r:.2e}" for name, (m, r) in worst.items()))
    assert (worst["H"] < (4.5e-2, 2.2e-2)).all() and (worst["down"] < (2e-2, 1.2e-2)).all()


@pytest.mark.parametrize(("model", "L"), BLOCK)
def test_moe_block(model: str, L: int) -> None:
    """A whole MoE block of 256 tokens (random bf16 residual) in two programs around the host's routing (``plan``):
    the norm with lo panels, the router, the shared expert (gate / up, down: the prefill's whole-chunk designs); then the
    gathered norm (XP), the experts' gate / up and down (work lists), the combine and the residual norm. The routing from the NPU's logits equals the
    oracle's top k where the gaps are clear; the delta (routed + shared, ``moe_ffn`` + ``shared_expert`` on the routing
    the NPU's logits give) within 2.5e-2 of fp64 (the experts' bfp16 inputs and weights, bf16 H and y); the residual
    x + delta exactly the bf16 sum."""
    from artlite.moe import plan as MP
    from artlite.moe.expert_gemm import N_GROUPS, N_PARAM, ExpertGemmOperator
    from artlite.moe.gather import CombineOperator, GatherNormOperator, ds_row
    from artlite.operators.fused import Library
    from artlite.txn import device_address

    g, img, W = _image(model)
    cfg = img.cfg
    T, H, F, Fs, E, K = 256, cfg.hidden_size, cfg.expert_ffn, cfg.shared_ffn, cfg.n_experts, cfg.n_experts_used
    eps, cap = cfg.rms_norm_eps, 34
    mi, sd = img.region(L, "moe_in"), img.region(L, "sdown")
    pitch = MG.shared_pitch(img, [L])
    norm_lo = PrefillNormOperator(T=T, E=H, eps=eps, lo=True, t_param=SUB_T)  # (as MoEPrefill's: the sizes' device)
    router, sgu = MG.router(mi, T, whole=True), MG.shared_gate_up(mi, T, width=Fs, whole=True)
    sdown = row_group_gemm(sd, T, pitch=pitch, row=ds_row(pitch, K), mc_param=MG.CHUNK_PARAM, mc_unit=MG.CHUNK_UNIT)
    gnorm = GatherNormOperator(E=H, eps=eps, cap=cap)
    gu = ExpertGemmOperator.of("gu", img.region(L, "exp_gu"), cap=cap, out=F)
    dn = ExpertGemmOperator.of("down", img.region(L, "exp_down"), cap=cap, out=H)
    if dn.y_fits_bfp16:  # (as ``MoEPrefill``'s)
        dn = ExpertGemmOperator.of("down", img.region(L, "exp_down"), cap=cap, out=H, y_bfp16=True)
    comb = CombineOperator(E=H, T=T, ds_pitch=pitch, y_layout=dn.y_layout, K=K, t_param=CHUNK_T, t_unit=1,
                           y_bfp16=dn.c_blocks)
    norm = PrefillNormOperator(T=T, E=H, eps=eps)
    ops = [norm_lo, router.op, sgu.op, sdown.op, gnorm, gu, dn, comb, norm]
    lib = Library(f"t_moe_block_{model}{L}", ops).compile().load()
    dev = lib.device
    rng = np.random.default_rng(10 + L)
    x = (rng.standard_normal((T, H)) * 2).astype(np.float32).astype(bfloat16)
    wn = _wn(model, g, L)
    bufs = {}

    def buf(name: str, n: int, init: np.ndarray | None = None) -> object:
        bufs[name] = artlite.from_numpy(init if init is not None else np.zeros(n, bfloat16), dev)
        return bufs[name]

    buf("PX", 0, x.reshape(-1))
    buf("D", T * H)
    buf("WN", 0, wn.astype(np.float32).astype(bfloat16))
    buf("XN2", 2 * T * H * 9 // 16)
    buf("LG", T * router.op.N)
    buf("HS", T * Fs * 9 // 16)
    buf("DS", sdown.op.M * sdown.op.N)
    Wd = buf("W", img.nbytes // 2)
    Wd._raw.map()[:] = W
    Wd._raw.sync_to_device()
    for name, op in (("CBG", gnorm), ("CBU", gu), ("CBD", dn), ("CBC", comb)):
        buf(name, COLS * op.cb_words * 2)
    buf("XP", COLS * cap * gnorm.slot)
    buf("H", COLS * cap * gu.c_slot)
    buf("Y", COLS * cap * dn.c_slot)
    buf("DL", T * H)
    buf("XN", T * H * 9 // 16)
    a = {k: device_address(b, 0, lib._ctx) for k, b in bufs.items()}
    raw = [b._raw for b in bufs.values()]
    lib.set_params({MG.CHUNK_PARAM: T // MG.CHUNK_UNIT} | norm_lo.item_params() | comb.item_params())
    lib.run([(0, [a["PX"], a["D"], a["WN"], a["PX"], a["XN2"]]),
             (1, [a["XN2"], a["W"] + router.w_off, a["LG"]]),
             (2, [a["XN2"], a["W"] + sgu.w_off, a["HS"]]),
             (3, [a["HS"], a["W"] + sdown.w_off, a["DS"]])], bufs=raw)
    for k in ("LG", "PX"):
        bufs[k].sync_from_device()
    lg = bufs["LG"].numpy().view(np.float32).reshape(T, COLS, MG.router_pitch(mi))
    logits, sg = _logits(lg, E), lg[:, 0, MG.router_gate(mi)] if MG.gated(mi) else None
    routing = _routing(model, g, L, cfg)
    ids, w = MP.route(logits, K, **routing)
    plan = MP.Plan.of(ids, cap=cap, E=E)
    # the control streams, the weights, the counts
    for name, op, work, kw in (
            ("CBG", gnorm, plan, {"x": a["PX"], "pitch": 2 * H, "xp": a["XP"]}),
            ("CBU", gu, plan, {"slab": a["W"] + img.region(L, "exp_gu").offset, "a": a["XP"], "c": a["H"],
                               "half_bytes": img.region(L, "exp_gu").col_stride}),
            ("CBD", dn, plan, {"slab": a["W"] + img.region(L, "exp_down").offset, "a": a["H"], "c": a["Y"],
                               "half_bytes": img.region(L, "exp_down").col_stride}),
            ("CBC", comb, plan.pos, {"y": a["Y"]})):
        op.streams(work, out=bufs[name]._raw.map().view(np.uint32).reshape(COLS, -1), at=a[name], **kw)
    gu.marks(plan, bufs["XP"]._raw.map())
    wt = bufs["DS"]._raw.map().view(np.float32).reshape(sdown.op.M, -1)[:T, COLS * pitch // 2:]  # (a row's weights)
    wt[:, :K] = w
    wt[:, shared_w(K)] = 1 / (1 + np.exp(-sg.astype(np.float64))) if MG.gated(mi) else 1.0
    for k in ("CBG", "CBU", "CBD", "CBC", "DS"):
        bufs[k]._raw.sync_to_device()
    lib.set_params({f"{N_PARAM}{c}": int(x) for c, x in enumerate(plan.counts | gnorm.groups(plan) << N_GROUPS)})
    lib.run([(4, [a["CBG"], a["WN"], a["XP"]]), (5, [a["CBU"], a["XP"], a["H"]]), (6, [a["CBD"], a["H"], a["Y"]]),
             (7, [a["CBC"], a["DS"], a["DL"]]), (8, [a["PX"], a["DL"], a["WN"], a["PX"], a["XN"]])], bufs=raw)
    for k in ("DL", "PX"):
        bufs[k].sync_from_device()
    got = bufs["DL"].numpy().astype(np.float64).reshape(T, H)
    # the oracle on the NPU's routing
    xd = x.astype(np.float64)
    xr = xd / np.sqrt((xd ** 2).mean(-1, keepdims=True) + eps) * wn
    want_lg = xr @ _f32(g, f"blk.{L}.ffn_gate_inp.weight").T
    rids, _ = ref.moe_route(want_lg.astype(np.float32), K, **routing)
    clear = _clear(want_lg.astype(np.float32), K, routing)
    assert (np.sort(ids, 1) == np.sort(rids, 1)).all(1)[clear].all()
    b = f"blk.{L}."
    shared = ref.shared_expert(xr, *(g.tensor(b + t).dequantize() for t in
                                     ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")),
                               _f32(g, b + "ffn_gate_inp_shexp.weight")[0] if MG.gated(mi) else None)
    want = ref.moe_ffn(xr, ids, w, ref.experts(g, L)) + shared
    err, rms = rel_max(got, want), np.sqrt(((got - want) ** 2).mean() / (want ** 2).mean())
    print(f"layer {L}: chunks per column {plan.counts.tolist()}; delta err max {err:.2e}, rms {rms:.2e}")
    assert err < 4e-2 and rms < 3e-2
    assert np.array_equal(bufs["PX"].numpy().reshape(T, H).view(np.uint16),
                          (x.astype(np.float32) + got.astype(np.float32)).astype(bfloat16).view(np.uint16))


# (ds_pitch, y_bfp16, Y's layout (passes, vp, tiles, run, row)): bf16 rows with and without a shared expert; rows of
# bfp16 blocks: Inkling's NVFP4 and Q8_0 downs', and runs that the memtile reorders (vp 2)
COMBINES = [(0, False, (18, 1, 4, 32, 128)), (288, False, (18, 1, 4, 32, 128)), (0, True, (18, 1, 4, 32, 128)),
            (0, True, (18, 1, 8, 16, 128)), (288, True, (9, 2, 4, 32, 128)), (288, True, (9, 2, 2, 64, 128))]


@pytest.mark.parametrize(("ds_pitch", "y_bfp16", "layout"), COMBINES, ids=lambda x: str(x).replace(" ", ""))
def test_combine(ds_pitch: int, y_bfp16: bool, layout: tuple[int, ...]) -> None:
    """The combine alone (random outputs, bf16 or bfp16ebs8 blocks of 8; chunk slots at random tokens) against fp64:
    without a shared expert (``ds_pitch`` 0, Inkling's: DS the weights alone) and with one."""
    _combine(ds_pitch, y_bfp16, layout, H=2304, K=8, out_pitch=0)


# (y_bfp16, Y's layout): gpt-oss's down (23 passes of 4 tiles of 16 rows in 2 slots), and runs the memtile reorders
PADDED_COMBINES = [(False, (23, 1, 4, 32, 128)), (True, (23, 1, 4, 32, 128)), (True, (12, 2, 4, 32, 128))]


@pytest.mark.parametrize(("y_bfp16", "layout"), PADDED_COMBINES, ids=lambda x: str(x).replace(" ", ""))
def test_combine_pitch(y_bfp16: bool, layout: tuple[int, ...]) -> None:
    """gpt-oss's combine (``out_pitch``): 12 terms a token, rows of 2880 bf16 written at a pitch of 3072, the columns
    past 2880 left as they were."""
    _combine(0, y_bfp16, layout, H=2880, K=12, out_pitch=3072)


def _combine(ds_pitch: int, y_bfp16: bool, layout: tuple[int, ...], *, H: int, K: int, out_pitch: int) -> None:
    from artlite.moe.expert_gemm import Y_BLOCK
    from artlite.moe.gather import ds_row, wt_row
    from artlite.moe.plan import CHUNK
    from artlite.operators.fused import Library
    from artlite.txn import device_address

    T, cap, pitch = 256, 4, out_pitch or H
    p, v, tiles, run, row = layout
    kw = {"E": H, "ds_pitch": ds_pitch, "y_layout": layout, "K": K, "y_bfp16": y_bfp16}
    if out_pitch:
        kw["out_pitch"] = out_pitch
    op, other = CombineOperator(T=T, **kw), CombineOperator(T=64, **kw)  # (a library's two)
    lib = Library(f"t_combine{ds_pitch}_{p}_{tiles}_{int(y_bfp16)}_{out_pitch}", [op, other]).compile().load()
    dev = lib.device
    rng = np.random.default_rng(ds_pitch)
    n = T - 3  # (the padding tokens' rows: the first token's first)
    pos = rng.permutation(COLS * cap * CHUNK)[:n * K].astype(np.int32).reshape(n, K)
    dr = ds_row(ds_pitch, K)

    def random(size: int) -> np.ndarray:
        return (rng.standard_normal(size).astype(np.float32) * 0.5).astype(bfloat16)

    y = random(COLS * cap * p * v * CHUNK * row)  # (``ExpertGemmOperator.y_layout``'s mini-blocks)
    if y_bfp16:  # (blocks of different magnitudes)
        yf = y.astype(np.float32).reshape(-1, 8) * np.ldexp(1.0, rng.integers(-3, 3, (y.size // 8, 1))).astype(np.float32)
        blocks = bfp16.block_bytes(yf)
        yv, y = bfp16.block_values(blocks).reshape(-1), blocks.reshape(-1).view(bfloat16)
    else:
        yv = y
    ds = random(T * dr)
    weights = ds.view(np.float32).reshape(T, -1)[:, COLS * ds_pitch // 2:]
    assert weights.shape[1] == wt_row(K)
    w, ws = (rng.random((T, K)) / 4).astype(np.float32), (rng.random(T)).astype(np.float32)
    weights[:] = 0
    weights[:, :K] = w
    if ds_pitch:
        weights[:, shared_w(K)] = ws
    bufs = [artlite.from_numpy(a, dev) for a in
            (np.zeros(COLS * op.cb_words * 2, bfloat16), ds, np.full(T * pitch, 7, bfloat16), y)]
    at = [device_address(b, 0, lib._ctx) for b in bufs]
    out = bufs[0]._raw.map().view(np.uint32).reshape(COLS, -1)
    op.streams(pos, y=at[3], out=out, at=at[0])
    bufs[0]._raw.sync_to_device()
    lib.run([(0, at[:3])], bufs=[b._raw for b in bufs])
    bufs[2].sync_from_device()
    got = bufs[2].numpy().astype(np.float64).reshape(T, pitch)
    assert (got[:, H:] == 7).all()
    got = got[:, :H]
    every = np.concatenate([pos, np.full((T - n, K), pos[0, 0])])
    want = np.zeros((T, H))
    if ds_pitch:
        want += ds.reshape(T, dr)[:, :COLS * ds_pitch].astype(np.float64) * ws[:, None]
    # (slot, mini-block, pass, C object, token, tile, run -> slot, mini-block, token, pass, tile, object, run)
    a = yv.astype(np.float64).reshape(COLS * cap, CHUNK // Y_BLOCK, p, v, Y_BLOCK, row)[..., :tiles * run]
    a = a.reshape(*a.shape[:-1], tiles, run).transpose(0, 1, 4, 2, 5, 3, 6).reshape(COLS * cap * CHUNK, -1)[:, :H]
    want += (a[every] * w[:, :, None]).sum(1)
    err = rel_max(got[:n], want[:n])
    print(f"ds_pitch {ds_pitch}, y_bfp16 {y_bfp16}, layout {layout}: err max {err:.2e}")
    assert err < 8e-3


def test_gather_norm_width() -> None:
    """gpt-oss's gathered norm (``width``: rows of 2880 at a pitch of 3072, panels of 3072 columns) in chunks of 128
    pairs against fp64: ones past column 2880, the rows of each chunk's groups in their places, the rest of XP left
    as it was."""
    from artlite.moe.expert_gemm import N_GROUPS, N_PARAM
    from artlite.moe.gather import GatherNormOperator
    from artlite.operators.fused import Library
    from artlite.txn import device_address

    H, W, chunk, cap, T, eps = 3072, 2880, 128, 3, 300, 1e-5
    op = GatherNormOperator(E=H, eps=eps, cap=cap, width=W, chunk=chunk)
    lib = Library("t_gather_norm_width", [op, PrefillNormOperator(T=chunk, E=1024, eps=eps)]).compile().load()  # (two)
    dev = lib.device
    rng = np.random.default_rng(0)
    plan = random_plan(rng, cap=cap, E=32, chunk=chunk)
    plan.rows[:] = rng.integers(0, T, plan.rows.shape)
    x = (rng.standard_normal((T, H)) * np.exp(rng.standard_normal((T, 1)))).astype(np.float32).astype(bfloat16)
    wn = rng.uniform(0.5, 1.5, H).astype(np.float32).astype(bfloat16)  # (its columns past W are not read)
    bufs = [artlite.from_numpy(a, dev) for a in
            (np.zeros(COLS * op.cb_words * 2, bfloat16), wn,
             np.full(2 * COLS * cap * op.slot, 0xA5, np.uint8).view(bfloat16), x.reshape(-1))]
    at = [device_address(b, 0, lib._ctx) for b in bufs]
    out = bufs[0]._raw.map().view(np.uint32).reshape(COLS, -1)
    op.streams(plan, x=at[3], pitch=2 * H, xp=at[2], out=out, at=at[0])
    bufs[0]._raw.sync_to_device()
    lib.set_params({f"{N_PARAM}{c}": int(n) for c, n in enumerate(plan.counts | op.groups(plan) << N_GROUPS)})
    lib.run([(0, at[:3])], bufs=[b._raw for b in bufs])
    bufs[2].sync_from_device()
    blocks = np.ascontiguousarray(bufs[2].numpy()).view(np.uint8).reshape(-1, 9)
    got = bfp16.block_values(blocks).reshape(COLS * cap, chunk // 8, H // 8, 8, 8).transpose(0, 1, 3, 2, 4)
    got = got.reshape(COLS * cap, chunk, H).astype(np.float64)

    xd = x.astype(np.float64)[:, :W]
    xn = xd / np.sqrt((xd ** 2).mean(-1, keepdims=True) + eps) * wn.astype(np.float64)[:W]
    want, there = np.zeros((COLS * cap, chunk, H)), np.zeros((COLS * cap, chunk), bool)
    for c in range(COLS):
        for k in range(plan.counts[c]):
            at_rows = rows_of(int(plan.sizes[c, k]), 8, chunk)
            want[c * cap + k, at_rows, :W], want[c * cap + k, at_rows, W:] = xn[plan.rows[c, k, at_rows]], 1
            there[c * cap + k, at_rows] = True
    assert (blocks.reshape(COLS * cap, chunk // 8, -1)[~there[:, ::8]] == 0xA5).all()
    assert (got[there][:, W:] == 1).all()  # (exact)
    err = rel_max(got[there][:, :W], want[there][:, :W])
    print(f"gather norm, width {W}: err max {err:.2e}")
    assert err < 1e-2


@pytest.mark.parametrize("K", [8, 16])
def test_combine_shared_device(K: int) -> None:
    """With ``t_param``, the combine's chunk sizes share one device (the designs differ in their runtime sequences
    alone), each item reading its tokens (``MoEPrefill``'s: ``CHUNK_T``) or its token chunks."""
    sizes = (64, 128, 256, 512, 1536)
    ops = [CombineOperator(E=2048, T=T, ds_pitch=256, y_layout=(16, 1, 8, 16, 128), K=K, t_param=CHUNK_T, t_unit=1)
           for T in sizes]
    assert len({without_sequences(op.design_text()) for op in ops}) == 1
    assert [op.item_params() for op in ops] == [{CHUNK_T: T} for T in sizes]
    ops = [CombineOperator(E=2048, T=T, ds_pitch=256, y_layout=(16, 1, 8, 16, 128), K=K, t_param=MG.CHUNK_PARAM,
                           t_unit=MG.CHUNK_UNIT) for T in sizes[2:]]
    assert len({without_sequences(op.design_text()) for op in ops}) == 1
    assert [op.item_params() for op in ops] == [{MG.CHUNK_PARAM: T // MG.CHUNK_UNIT} for T in sizes[2:]]
