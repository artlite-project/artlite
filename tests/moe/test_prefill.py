"""An MoE layer's prefill operators (artlite/moe: the router, the shared expert, the experts' work lists, the combine)
on the decode images (``qwen35.image.QwenImage``, ``flint.image.FlintImage``, ``minicpm5.image.MiniCPM5Image``: layers
packed in host memory, each GEMM's W argument copied to the device) of Qwen3.6-35B-A3B Q4_K_M (layers 3, 5: Q6_K / Q4_K
downs), Occamy 1.0 APEX (layers 3, 13: Q3_K / IQ3_XXS experts, a Q5_K shared expert), Flint's official file (layer 2:
Q4_1_64 tiles, the top 6 by sigmoid, an ungated shared expert of 1024) and ggml-org's Q8_0 MTP file of Qwen3.6-35B-A3B
(its block, layer 40: Q8_0 experts and shared expert, gate / up passes of half a SiLU group), the experts of
ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO IQ3_S, Q3_K and IQ2_S (IQ1_S .. IQ3_S, Q2_0, Q2_K and Q5_K tiles, many of 20 .. 32
rows; Q2_K downs of two header units), and MiniCPM5-15B-A2.5B Q4_K_M (layers 3, 5: Q4_K / Q6_K downs; 160 experts, the
top 16 by sigmoid + a bias per expert, an ungated shared expert of 512), against fp64 models on the operators' own
inputs. The combine's sizes with ``t_param`` (its token loop from ``CHUNK_T``, MoEPrefill's, or from MoE's
``CHUNK_PARAM``) share one device (host only)."""


import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

import artlite
from artlite.decode.route import centred_bias, column_experts
from artlite.gguf_model import GGUFFile
from artlite.model_config import (
    flint_gguf,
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
from . import ref

# (model, layer): the layers each image holds
MODELS = {"35B-A3B": (lambda: qwen_gguf("Q4_K_M", "35B-A3B"), (3, 5)), "occamy": (occamy_gguf, (3, 13)),
          "flint": (flint_gguf, (2,)), "mtp8": (lambda: qwen_mtp_gguf("Q8_0"), (40,)),
          "minicpm5": (minicpm5_gguf, (3, 5)),
          **{f"gsq-{q}": (lambda q=q: qwen4_gsq_gguf(q), L) for q, L in (("IQ3_S", (1, 2, 3, 4, 5)), ("Q3_K", (1, 37)),
                                                                        ("IQ2_S", (0, 1)))}}
FLINT = "flint"  # (its block's norm: ffn_norm; sigmoid gating; no shared gate)
MINICPM = "minicpm5"  # (as Flint, with a bias per expert and the weights times a scale: ``_routing``)
MTP = "mtp8"  # (an MTP file: its block's image, ``qwen35.draft.DraftImage``)
ROUTER = [("35B-A3B", 3), ("occamy", 3), ("flint", 2), ("minicpm5", 3)]  # (the router's design is a model's)
EXPERTS = [("35B-A3B", 3), ("35B-A3B", 5), ("occamy", 3), ("occamy", 13), ("flint", 2),
           ("mtp8", 40), *(("gsq-IQ3_S", L) for L in (1, 2, 3, 4, 5)), ("gsq-Q3_K", 1), ("gsq-Q3_K", 37),
           ("gsq-IQ2_S", 0), ("gsq-IQ2_S", 1), ("minicpm5", 3), ("minicpm5", 5)]  # (every expert format once)
BLOCK = [("35B-A3B", 5), ("occamy", 13), ("flint", 2), ("mtp8", 40), ("minicpm5", 3), ("minicpm5", 5)]
_state: dict[str, object] = {}


def _image(model: str = "35B-A3B") -> tuple[GGUFFile, object, np.ndarray]:
    """A model's image of its layers, packed (cached per module)."""
    path, layers = MODELS[model][0](), MODELS[model][1]
    require(path)
    if _state.get("model") != model:
        g = GGUFFile(path)
        if model == FLINT:
            from models.flint.image import FlintImage
            img = FlintImage(g, layers=list(layers), vocab=COLS * 64)
        elif model == MINICPM:
            from models.minicpm5.image import MiniCPM5Image
            img = MiniCPM5Image(g, layers=list(layers), vocab=COLS * 64)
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
    name = "ffn_norm" if model in (FLINT, MINICPM) else "post_attention_norm"
    return np.asarray(g.tensor(f"blk.{L}.{name}.weight").dequantize(), np.float64).reshape(-1)


def _routing(model: str, g: GGUFFile, L: int, cfg: object) -> dict[str, object]:
    """The routing of a model's layer, ``moe.ref.moe_route``'s and ``plan.route``'s arguments (minicpm5: the layer's
    biases less their smallest, as the prefill and the decode hold them, and the weights' scale)."""
    if model != MINICPM:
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
    region = img.region(L, "moe_in")
    gm = MG.router(region, T)
    op = _unpaced(gm.op)
    norm = PrefillNormOperator(T=T, E=H, eps=cfg.rms_norm_eps, lo=True)
    norm.compile(), op.compile()
    dev = norm.device
    rng = np.random.default_rng(L)
    x = (rng.standard_normal((T, H)) * 2).astype(np.float32).astype(bfloat16)
    wn = _wn(model, g, L)
    xb = artlite.from_numpy(x.reshape(-1), dev)
    xn = artlite.empty((2 * T * H * 9 // 16,), dtype=bfloat16, device=dev)
    norm.dispatch(xb, artlite.from_numpy(np.zeros(T * H, bfloat16), dev),
                  artlite.from_numpy(wn.astype(np.float32).astype(bfloat16), dev), xb, xn)
    C = artlite.empty((T, op.N), dtype=bfloat16, device=dev)
    op.dispatch(xn, _w_arg(op, W, gm.w_off, dev), C)
    C.sync_from_device()
    c = C.numpy().view(np.float32).reshape(T, COLS, MG.router_pitch(region))
    got = _logits(c, E)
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
          ("mtp8", 40, 128), ("mtp8", 40, 64), ("minicpm5", 3, 256), ("minicpm5", 5, 64)]


@pytest.mark.parametrize(("model", "L", "T"), SHARED)
def test_shared_gate_up(model: str, L: int, T: int) -> None:
    """The shared expert's gate / up (``moe.gemm.shared_gate_up``: Q4_K, Occamy's Q5_K planar SiLU groups, the MTP
    block's Q8_0 half groups) on the norm's hi panels: silu(gate) up within 2.5e-2 rms of fp64 on those panels' values
    (the bfp16 weights, the bf16 C tile over 32 k-tiles, the bfp16 output panels: ~2.0e-2 in Q4_K and Q5_K, 1.5e-2 in
    Q8_0), its largest error within 4.5e-2 of the largest value (Occamy's layer 3: 4.1e-2 at that value itself)."""
    g, img, W = _image(model)
    cfg = img.cfg
    H, F = cfg.hidden_size, cfg.shared_ffn
    gm = MG.shared_gate_up(img.region(L, "moe_in"), T, width=F)
    op = _unpaced(gm.op).compile()
    dev, xn, _, _ = _normed(model, L, T)
    out = artlite.empty((T * F * 9 // 16,), dtype=bfloat16, device=dev)
    op.dispatch(xn, _w_arg(op, W, gm.w_off, dev), out)
    out.sync_from_device()
    got = bfp16.from_panels(out.numpy(), T, F).astype(np.float64)
    xn.sync_from_device()
    xh = bfp16.from_panels(xn.numpy(), T, 2 * H).astype(np.float64)[:, :H]
    b = f"blk.{L}."
    gate, up = xh @ _f32(g, b + "ffn_gate_shexp.weight").T, xh @ _f32(g, b + "ffn_up_shexp.weight").T
    want = gate / (1 + np.exp(-gate)) * up
    err, rms = rel_max(got, want), np.sqrt(((got - want) ** 2).mean() / (want ** 2).mean())
    print(f"layer {L} T {T}: shared silu(gate) up err {err:.2e}, rms {rms:.2e}")
    assert err < 4.5e-2 and rms < 2.5e-2


@pytest.mark.parametrize(("model", "L", "T"), SHARED)
def test_shared_down(model: str, L: int, T: int) -> None:
    """The shared expert's down (``prefill.row_group``: row groups of 2, GemmQd; Q6_K / Q4_K in the 35B's layers 3 / 5,
    Occamy's Q5_K of 13 rows, the MTP block's Q8_0) on random bfp16 panels of the shared width: every column's
    outputs at its pitch within 1.7e-2 of the exact product on the panels' values (the largest error over the largest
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
    random expert, rows 64 .. 191 active or not; the weights, A strips and drains pushed by the column's control stream)
    in one program: per chunk H = silu(gate) up within 3.5e-2 of fp64 on the chunk's A panels, the down within 3.4e-2
    of the exact product of the NPU's H (both halves; the 35B's Q4_K gate / up, Q6_K / Q4_K downs; Occamy's Q3_K and
    IQ3_XXS; the MTP block's Q8_0, gate / up in half SiLU groups: H 3.3e-2, the largest; the GSQ files' formats), on
    the rows that move; an inactive chunk's rows 64 .. (but the column's last chunk's) untouched; columns of 1 .. cap
    chunks."""
    from artlite.moe.expert_gemm import CHUNK, N_PARAM, ExpertGemmOperator, M
    from artlite.operators.fused import Library
    from artlite.txn import device_address

    g, img, W = _image(model)
    cfg = img.cfg
    H, F, cap = cfg.hidden_size, cfg.expert_ffn, 3
    gu_r, dn_r = img.region(L, "exp_gu"), img.region(L, "exp_down")
    gu = ExpertGemmOperator.of("gu", gu_r, cap=cap, out=F)
    dn = ExpertGemmOperator.of("down", dn_r, cap=cap, out=H)
    lib = Library(f"t_moe_eg_{model}{L}", [gu, dn]).compile().load()
    dev = lib.device
    rng = np.random.default_rng(L)
    ns = rng.integers(1, cap + 1, size=COLS)
    ns[0] = cap
    ex = [list(rng.integers(0, cfg.n_experts, size=int(n))) for n in ns]
    act = [rng.random(int(n)) < 0.5 for n in ns]
    act[1][:] = False  # (a column whose only rows 64 .. are its last chunk's)
    Wd = artlite.empty((img.nbytes // 2,), dtype=bfloat16, device=dev)
    Wd._raw.map()[:] = W
    Wd._raw.sync_to_device()
    A = (torch.randn(COLS, cap, CHUNK, H, generator=torch.Generator().manual_seed(L)) * 0.5).bfloat16()
    pan = np.stack([np.stack([to_panels(to_numpy(A[c, k])) for k in range(cap)]) for c in range(COLS)])
    XP = artlite.from_numpy(pan.reshape(-1), dev)
    UNSET = 0x7FC1  # (what no drain writes)
    Hb = artlite.from_numpy(np.full(COLS * cap * gu.c_slot, UNSET, np.int16).view(bfloat16), dev)
    Yb = artlite.from_numpy(np.full(COLS * cap * dn.c_slot, UNSET, np.int16).view(bfloat16), dev)
    cbs = {}
    for op, name, region, a_in, out in ((gu, "gu", gu_r, XP, Hb), (dn, "dn", dn_r, Hb, Yb)):
        cb = artlite.from_numpy(np.zeros(COLS * op.cb_words * 2, bfloat16), dev)
        cbv, cw = cb._raw.map().view(np.uint32), op.cb_words
        op.streams(list(ex), list(act), cb=[device_address(cb, 4 * c * cw, lib._ctx) for c in range(COLS)],
                   slab=device_address(Wd, region.offset, lib._ctx), slab_stride=region.col_stride,
                   c_address=[device_address(out, 2 * c * cap * op.c_slot, lib._ctx) for c in range(COLS)],
                   a_address=[device_address(a_in, 2 * c * cap * op.a_slot, lib._ctx) for c in range(COLS)],
                   out=[cbv[c * cw:(c + 1) * cw] for c in range(COLS)])
        cb._raw.sync_to_device()
        cbs[name] = cb
    lib.set_params({f"{N_PARAM}{c}": int(ns[c]) for c in range(COLS)})
    a = {k: device_address(b, 0, lib._ctx) for k, b in (("gu", cbs["gu"]), ("dn", cbs["dn"]), ("xp", XP), ("h", Hb),
                                                        ("y", Yb))}
    lib.run([(0, [a["gu"], a["xp"], a["h"]]), (1, [a["dn"], a["h"], a["y"]])],
            bufs=[b._raw for b in (Wd, cbs["gu"], cbs["dn"], XP, Hb, Yb)])
    Hb.sync_from_device()
    Yb.sync_from_device()
    hv = Hb.numpy().reshape(COLS, cap, -1)
    hr = hv.view(np.int16)
    yr = dn.y_rows(Yb.numpy().view(np.int16).reshape(COLS, cap, -1))[..., :H]
    yv = yr.view(bfloat16)
    ex_w = ref.experts(g, L)
    errs_h, errs_y = [], []
    for c in range(COLS):
        for k in range(int(ns[c])):
            rows = CHUNK if act[c][k] or k == ns[c] - 1 else M
            gate, up, down = (np.asarray(m, np.float64) for m in ex_w(int(ex[c][k])))
            aq = bfp16.from_panels(pan[c, k], CHUNK, H).astype(np.float64)[:rows]
            hg, hu = aq @ gate.T, aq @ up.T
            g = rows // 8 * F // 8 * 36  # (H: the rows' token groups' panels first)
            assert (hr[c, k, :g] != UNSET).any() and (hr[c, k, g:] == UNSET).all(), (c, k, rows)
            assert (yr[c, k, rows:] == UNSET).all() and not (yr[c, k, :rows] == UNSET).all(axis=1).any(), (c, k)
            got_h = bfp16.from_panels(hv[c, k], CHUNK, F).astype(np.float64)[:rows]
            errs_h.append(rel_max(got_h, hg / (1 + np.exp(-hg)) * hu))
            errs_y.append(rel_max(yv[c, k, :rows].astype(np.float64), got_h @ down.T))
    print(f"layer {L}: chunks {ns.tolist()}; H err max {max(errs_h):.2e}, down err max {max(errs_y):.2e}")
    assert max(errs_h) < 3.5e-2 and max(errs_y) < 1.35 * 2 ** -9 * (2048 / 64) ** 0.5


@pytest.mark.parametrize(("model", "L"), BLOCK)
def test_moe_block(model: str, L: int) -> None:
    """A whole MoE block of 256 tokens (random bf16 residual) in two programs around the host's routing (``plan``):
    the norm with lo panels, the router, the shared expert (gate / up, down: the prefill's whole-chunk designs); then the
    gathered norm (XP), the experts' gate / up and down (work lists), the combine and the residual norm. The routing from the NPU's logits equals the
    oracle's top k where the gaps are clear; the delta (routed + shared, ``moe_ffn`` + ``shared_expert`` on the routing
    the NPU's logits give) within 2.5e-2 of fp64 (the experts' bfp16 inputs and weights, bf16 H and y); the residual
    x + delta exactly the bf16 sum."""
    from artlite.moe import plan as MP
    from artlite.moe.expert_gemm import N_PARAM, ExpertGemmOperator, M
    from artlite.moe.gather import CHAIN, CombineOperator, GatherNormOperator, ds_row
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
    comb = CombineOperator(E=H, T=T, ds_pitch=pitch, y_layout=dn.y_layout, K=K, t_param=CHUNK_T, t_unit=1)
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
    counts = plan.counts
    # the control streams, the weights, the counts
    px_rows = a["PX"] + 2 * H * np.arange(T)
    for name, op, region in (("CBU", gu, img.region(L, "exp_gu")), ("CBD", dn, img.region(L, "exp_down"))):
        v, cw = bufs[name]._raw.map().view(np.uint32), op.cb_words
        a_in, out = (a["XP"], a["H"]) if name == "CBU" else (a["H"], a["Y"])
        op.streams(plan.experts, [s > M for s in plan.sizes], cb=[a[name] + 4 * c * cw for c in range(COLS)],
                   slab=a["W"] + region.offset, slab_stride=region.col_stride,
                   c_address=[out + 2 * c * cap * op.c_slot for c in range(COLS)],
                   a_address=[a_in + 2 * c * cap * op.a_slot for c in range(COLS)],
                   out=[v[c * cw:(c + 1) * cw] for c in range(COLS)])
    v, cw = bufs["CBG"]._raw.map().view(np.uint32), gnorm.cb_words
    gnorm.streams([px_rows[r] for r in plan.rows], plan.sizes, cb=[a["CBG"] + 4 * c * cw for c in range(COLS)],
                  xp=[a["XP"] + 2 * c * cap * gnorm.slot for c in range(COLS)],
                  out=[v[c * cw:(c + 1) * cw] for c in range(COLS)])
    v = bufs["CBC"]._raw.map().view(np.uint32)
    y_rows = a["Y"] + 2 * dn.y_offset(plan.pos)
    tpc = T // COLS
    for c in range(COLS):
        words = comb.stream(y_rows[c * tpc:(c + 1) * tpc].reshape(-1), cb=a["CBC"] + 4 * c * comb.cb_words)
        v[c * comb.cb_words:c * comb.cb_words + words.size] = words
    wt = bufs["DS"]._raw.map().view(np.float32).reshape(sdown.op.M, -1)[:T, COLS * pitch // 2:]  # (a row's weights)
    wt[:, :K] = w
    wt[:, shared_w(K)] = 1 / (1 + np.exp(-sg.astype(np.float64))) if MG.gated(mi) else 1.0
    for k in ("CBG", "CBU", "CBD", "CBC", "DS"):
        bufs[k]._raw.sync_to_device()
    groups = [int((-(-plan.sizes[c] // CHAIN)).sum()) for c in range(COLS)]
    lib.set_params({f"{N_PARAM}{c}": counts[c] | groups[c] << 8 for c in range(COLS)})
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
    print(f"layer {L}: chunks per column {counts}; delta err max {err:.2e}, rms {rms:.2e}")
    assert err < 4e-2 and rms < 3e-2
    assert np.array_equal(bufs["PX"].numpy().reshape(T, H).view(np.uint16),
                          (x.astype(np.float32) + got.astype(np.float32)).astype(bfloat16).view(np.uint16))


@pytest.mark.parametrize("K", [8, 16])
def test_combine_shared_device(K: int) -> None:
    """With ``t_param``, the combine's chunk sizes share one device (the designs differ in their runtime sequences
    alone), each item reading its tokens (``MoEPrefill``'s: ``CHUNK_T``) or its token chunks."""
    sizes = (64, 128, 256, 512, 1536)
    ops = [CombineOperator(E=2048, T=T, ds_pitch=256, y_layout=(16, 1, 8, 16, 128), K=K, t_param=CHUNK_T, t_unit=1)
           for T in sizes]
    assert len({without_sequences(op.mlir_text()) for op in ops}) == 1
    assert [op.item_params() for op in ops] == [{CHUNK_T: T} for T in sizes]
    ops = [CombineOperator(E=2048, T=T, ds_pitch=256, y_layout=(16, 1, 8, 16, 128), K=K, t_param=MG.CHUNK_PARAM,
                           t_unit=MG.CHUNK_UNIT) for T in sizes[2:]]
    assert len({without_sequences(op.mlir_text()) for op in ops}) == 1
    assert [op.item_params() for op in ops] == [{MG.CHUNK_PARAM: T // MG.CHUNK_UNIT} for T in sizes[2:]]
