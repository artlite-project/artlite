"""Inkling 2's MoE in the prefill (``artlite.moe`` on ``models.inkling2.image``'s expert units: 512, 512 and 128
channels of h; NVFP4 layers 0 .. 19, Q8_0 20 .. 23): the experts' work-list GEMMs against fp64 models on the operators'
own inputs, a visit's block through the prefill."""

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

import artlite
from artlite.gguf_model import GGUFFile
from artlite.model_config import InklingConfig, inkling_gguf
from artlite.operators import bfp16
from artlite.operators.design import COLS

from ..common import sized, to_numpy
from ..model_files import require
from ..moe.plans import computed, plan_of, random_plan
from ..numerics import rel, rel_max, to_panels
from ..random_model import random_gguf

_state: dict[str, object] = {}


def _image(L: int, quant: str = "UD-Q4_K_XL") -> tuple[GGUFFile, InklingConfig, object, np.ndarray]:
    """Layer L's image of a file, packed (the last one cached per module); quant "gu+dn": UD-Q4_K_XL's with random experts
    whose gate and up are of the type gu, their downs of dn."""
    if _state.get("L") != (L, quant):
        from models.inkling2.image import InklingImage

        gu, _, dn = quant.partition("+")
        if dn:
            path = random_gguf(inkling_gguf(), types={r"ffn_gate_up_exps\.weight": gu, r"ffn_down_exps\.weight": dn},
                               fill=rf"^blk\.{L}\.ffn_(gate_up|down)_exps", around={r"_exps\.scale": 0.005})
        else:
            path = inkling_gguf(quant)
            require(path)
        g = GGUFFile(path)
        img = InklingImage(g, layers=[L], vocab=COLS * 64)
        W = np.zeros(img.nbytes, np.uint8)
        img.pack(W)
        _state.update(L=(L, quant), g=g, cfg=img.cfg, img=img, W=W)
    return _state["g"], _state["cfg"], _state["img"], _state["W"]


def _situ(g: np.ndarray, u: np.ndarray, lb: float) -> np.ndarray:
    return 4 * np.tanh(g / 4) / (1 + np.exp(-g)) * lb * np.tanh(u / lb)


@pytest.mark.parametrize(("quant", "L"), [("UD-Q4_K_XL", 0), ("UD-Q4_K_XL", 20), ("UD-Q4_K_M", 20), ("Q5_K+Q5_1", 0),
                                          ("Q5_K+Q5_0", 0), ("Q4_0+Q4_0", 0)], ids=str)
def test_expert_gemms(quant: str, L: int) -> None:
    """Inkling's expert GEMMs (``models.inkling2.moe.InkMoE``'s operators and items) in one program (per column a work
    list of 192-token chunks of random experts, rows 64 .. 191 active or not, some of two columns' chunks pairs of one
    expert that read its weights once): the gate / up (``Region.qt`` inputs: passes of a tail group; items of equal
    passes over the units in turn, NVFP4 2, Q8_0 3; UD-Q4_K_M's layer 20 (Q5_K: 3 windows a group, the tail tile's header
    records moved) an item a unit, into an EH of 1168 columns), H = situ(gate, up) on the chunk's A panels (scaled by the
    expert's gate / up scale, as the gathered norm does; the bands before the markers, ``ExpertGemmOperator.marks``); the
    down (units 0 and 1 as two halves: row groups of 2, two super-blocks a slot; unit 2 the third part: half a
    super-block a slot; its rows bfp16ebs8 blocks of 8 values, Q5_0's and Q5_1's tiles bf16) against the exact product of
    the NPU's H (and that product rounded to such blocks), and its blocks bit for bit against the rows of the same down
    writing bf16, rounded to them. Q5_1 (as most published files with Q5_K gate / ups have it) and Q5_0: random weights."""
    from artlite.moe.expert_gemm import CHUNK, N_PARAM, ExpertGemmOperator, M
    from artlite.operators.fused import Library
    from artlite.txn import device_address
    from models.inkling2.moe import InkMoE

    g, cfg, img, W = _image(L, quant)
    H, F, cap, lb = cfg.hidden_size, cfg.expert_ffn, 3, cfg.situ_linear_beta
    moe = InkMoE(img, layers=[L], sizes=(64,), sub=64, eps=cfg.rms_norm_eps)
    cap = min(cap, moe.cap)
    ops = moe.units[L]
    width = ops[moe.gemm_items[L][0][1]].N  # (EH's columns: whole passes)
    a_pitch = width if width != cfg.expert_ffn else 0  # (the same down writing bf16 rows, the other models' form)
    plain = ExpertGemmOperator.of("down", img.region(L, "exp_dn0"), cap=moe.cap, out=H, third=img.region(L, "exp_dn2"),
                                  a_pitch=a_pitch)
    lib = Library(f"t_ink_eg{L}", [*ops.values(), plain]).compile().load()
    idx = {n: i for i, n in enumerate(ops)} | {"plain": len(ops)}
    dev = lib.device
    few = random_plan(np.random.default_rng(5), cap=cap, E=cfg.n_experts)
    few.sizes[1] = np.minimum(few.sizes[1], M)
    ns, ex = few.counts, few.experts
    plan = plan_of([e[:n] for e, n in zip(ex, ns)], [s[:n] for s, n in zip(few.sizes, ns)], cap=moe.cap, shared=few.shared)
    gsc = moe.tab[L][2].astype(np.float64)  # (the experts' gate / up scales: ones without NVFP4)
    Wd = artlite.empty((img.nbytes // 2,), dtype=bfloat16, device=dev)
    Wd._raw.map()[:] = W
    Wd._raw.sync_to_device()
    A = torch.randn(COLS, cap, CHUNK, H, generator=torch.Generator().manual_seed(L)) * 0.5
    for c in range(COLS):
        for k in range(int(ns[c])):
            A[c, k] *= float(gsc[ex[c][k]])
    A = A.bfloat16()
    pan = np.stack([np.stack([to_panels(to_numpy(A[c, k])) for k in range(cap)] +
                             [np.zeros_like(to_panels(to_numpy(A[c, 0])))] * (moe.cap - cap)) for c in range(COLS)])
    XP = artlite.from_numpy(pan.reshape(-1), dev)
    ops[moe.gemm_items[L][0][1]].marks(plan, XP._raw.map())
    UNSET = 0x7FC1
    buf = {"XP": XP}
    for name, op in (("EH", ops[moe.gemm_items[L][0][1]]), ("EY", ops["dn"]), ("EY bf16", plain)):
        buf[name] = artlite.from_numpy(np.full(COLS * moe.cap * op.c_slot, UNSET, np.int16).view(bfloat16), dev)
    items, cbs = [], []
    down = moe.gemm_items[L][-1]
    for _, name, slab, where, a_in, out in [*moe.gemm_items[L], (down[0], "plain", *down[2:5], "EY bf16")]:
        op = plain if name == "plain" else ops[name]
        cb = artlite.from_numpy(np.zeros(COLS * op.cb_words * 2, bfloat16), dev)
        op.streams(plan, slab=device_address(Wd, slab, lib._ctx), a=device_address(buf[a_in], 0, lib._ctx),
                   c=device_address(buf[out], 0, lib._ctx), **where,
                   out=cb._raw.map().view(np.uint32).reshape(COLS, -1), at=device_address(cb, 0, lib._ctx))
        cb._raw.sync_to_device()
        cbs.append(cb)
        items.append((idx[name], [device_address(b, 0, lib._ctx) for b in (cb, buf[a_in], buf[out])]))
    lib.set_params({f"{N_PARAM}{c}": int(ns[c]) for c in range(COLS)})
    lib.run(items, bufs=[b._raw for b in (Wd, *cbs, *buf.values())])
    for b in buf.values():
        b.sync_from_device()
    hv = buf["EH"].numpy().reshape(COLS, moe.cap, -1)
    yv = ops["dn"].y_rows(buf["EY"].numpy().view(np.int16).reshape(COLS, moe.cap, -1))[..., :H]
    blocks = ops["dn"].c_blocks  # (else both downs are one)
    yv = yv if blocks else yv.view(bfloat16)
    y16 = plain.y_rows(buf["EY bf16"].numpy().view(np.int16).reshape(COLS, moe.cap, -1))[..., :H].view(bfloat16)
    b = f"blk.{L}."
    errs: dict[str, list[float]] = {"EH": [], "EY bf16": [], "EY": [], "EY rounded": []}
    for c in range(COLS):
        for k in range(int(ns[c])):
            e = int(ex[c][k])
            rows = computed(plan, c, k)
            gu = np.asarray(g.rows(b + "ffn_gate_up_exps.weight", np.arange(2 * F * e, 2 * F * (e + 1))), np.float64)
            dn = np.asarray(g.rows(b + "ffn_down_exps.weight", np.arange(H * e, H * (e + 1))), np.float64)
            aq = bfp16.from_panels(pan[c, k], CHUNK, H).astype(np.float64)[rows]
            hg, hu = aq @ gu[:F].T, aq @ gu[F:].T
            got = bfp16.from_panels(hv[c, k], CHUNK, width).astype(np.float64)[:, :F]
            errs["EH"].append(rel_max(got[rows], _situ(hg, hu, lb)))
            want = got[rows] @ dn.T
            errs["EY bf16"].append(rel_max(y16[c, k, rows].astype(np.float64), want))
            errs["EY"].append(rel_max(yv[c, k, rows].astype(np.float64), want))
            errs["EY rounded"].append(rel_max(yv[c, k, rows].astype(np.float64), bfp16.values(want).astype(np.float64)))
            both = y16[c, k, rows].astype(np.float32)
            assert np.array_equal(yv[c, k, rows].astype(np.float32), bfp16.values(both) if blocks else both), (c, k)
    print(f"chunks {ns.tolist()}, {few.shared.tolist()} of pairs; " + ", ".join(f"{n} err max {max(v):.2e}" for n, v in errs.items()))
    # (Q8_0's weights lose more in bfp16 blocks than NVFP4's: H up to 3.8e-2 with the epilogue's bf16 situ, whose own
    # rms error is 0.8%; the down up to 1.5e-2, 2.1e-2 with its rows rounded to blocks)
    assert max(errs["EH"]) < 4e-2 and max(errs["EY bf16"]) < 2e-2
    assert max(errs["EY"]) < 2.5e-2 and max(errs["EY rounded"]) < 3e-2


def test_moe_block() -> None:
    """Visit 0 with its FFN through the prefill (``models.inkling2.prefill``, a chunk of 200 tokens): the FFN's input
    (the depth mix after the attention) against the CPU model's, the router's logits, the top 8 the host takes from them
    against the model's sets (near ties flip: the MoE's chaos), and the combine's output (DL) against an fp64 MoE on the
    NPU's routing (the gathered norm with the experts' gate / up scales, the experts' GEMMs, the combine)."""
    from artlite.decode.route import top_k_bias
    from models.inkling2.overlay import InklingOverlay
    from models.inkling2.prefill import InklingPrefill

    from .ref import Model, VisitCache, rms

    g, cfg, _, _ = _image(0)
    H, F, n, b = cfg.hidden_size, cfg.expert_ffn, 200, "blk.0."
    toks = np.random.default_rng(3).integers(0, cfg.vocab_size, n)
    x = rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * \
        torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    m = Model(g, cfg)
    m.record = {"ffn_in", "ffn_moe_logits", "ffn_moe_topk"}
    with torch.no_grad():
        m.visit(cfg.visits[0], x, [], VisitCache(), 0)
    ov = InklingOverlay(g, visits=[0], max_positions=1024)
    ov.load()
    pf = sized(InklingPrefill, (256,))(ov).compile().bind()
    ov.reset()
    dev, rows, route = ov.dev, {}, pf.moe.host_route

    def host_route(L: int, **kw: object) -> object:  # (the FFN's input as the gathered norm reads it: the experts'
        name, o = pf._buf(kw["xf"])  # outputs share its buffer after it, ``prefill.POOLS``)
        dev.fetch(name, o, 2 * n * H)
        rows["XM0"] = dev.view(name)[o:o + 2 * n * H].view(bfloat16).astype(np.float64).reshape(n, H)
        return route(L, **kw)

    pf.moe.host_route = host_route
    pf.run(x.numpy(), 0, 256)
    dev.fetch("DL", 0, 2 * n * H)
    rows["DL"] = dev.view("DL")[:2 * n * H].view(bfloat16).astype(np.float64).reshape(n, H)
    e_in = rel(rows["XM0"], m.out[("ffn_in", 0)].numpy())
    lg = pf.moe.logits(n=n, dev=dev)
    e_lg = rel(lg, m.out[("ffn_moe_logits", 0)].numpy())
    bias, dsc, _ = pf.moe.tab[0]
    ids, wts = top_k_bias(lg, cfg.n_experts_used, bias, dsc)
    same = (np.sort(ids, 1) == np.sort(m.out[("ffn_moe_topk", 0)].numpy(), 1)).all(1).mean()
    xn = rms(torch.from_numpy(rows["XM0"].astype(np.float32)), cfg.rms_norm_eps).double().numpy() * \
        m.vec(b + "ffn_norm.weight").double().numpy()
    sgu = m.vec(b + "ffn_gate_up_exps.scale").double().numpy()
    want = np.zeros((n, H))
    for e in np.unique(ids):
        t, j = np.nonzero(ids == e)
        gu = xn[t] @ np.asarray(g.rows(b + "ffn_gate_up_exps.weight", np.arange(2 * F * e, 2 * F * (e + 1))), np.float64).T
        gu *= sgu[e]
        h = _situ(gu[:, :F], gu[:, F:], cfg.situ_linear_beta)
        want[t] += wts[t, j][:, None] * (h @ np.asarray(g.rows(b + "ffn_down_exps.weight", np.arange(H * e, H * (e + 1))),
                                                         np.float64).T)
    e_dl = rel(rows["DL"], want)
    print(f"FFN input {e_in:.2e}, logits {e_lg:.2e}, top-8 sets as the model's for {same:.2f} of the tokens, "
          f"DL on the NPU's routing {e_dl:.2e}")
    assert e_in < 2e-2 and e_lg < 1e-2 and same > 0.8 and e_dl < 2.5e-2
