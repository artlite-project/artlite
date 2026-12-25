"""``moe.slot_rot.SlotRotOperator`` on the NPU: the experts' h panels in their chunk slots rotated in place, each chunk's
items (32 tokens) over its strips' valid rows by the downs' rotation (Qwen3.6-35B-A3B-PARO's, or a random one), bit for bit
against ``prefill.rotate``'s host model; the slots' other rows untouched."""

import numpy as np
from ml_dtypes import bfloat16

from artlite.moe.expert_gemm import N_ITEMS, N_PARAM
from artlite.moe.plan import CHUNK
from artlite.moe.slot_rot import TOK, SlotRotOperator
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.paro import Rotation
from artlite.prefill.norm import PrefillNormOperator

from ..numerics import to_panels
from ..prefill.test_rotate import model
from .plans import plan_of, rows_of


def _rotation(rng: np.random.Generator) -> Rotation:
    try:
        from artlite.hf_model import HfModel
        from artlite.model_config import checkpoint

        return HfModel(checkpoint("qwen3.6-35B-A3B-paro")).tensor("blk.1.ffn_down_exps.weight").rot()
    except (OSError, FileNotFoundError, KeyError):
        pairs = np.stack([np.concatenate([rng.permutation(128) for _ in range(4)]) for _ in range(8)])
        return Rotation(rng.uniform(-1.2, 1.2, (8, 256)), pairs, rng.uniform(-2, 2, 512), 128)


def test_slot_rot() -> None:
    import artlite
    from artlite.operators.fused import Library
    from artlite.txn import device_address

    rng = np.random.default_rng(3)
    K, cap = 512, 6
    tf = _rotation(rng).tan_form(None, unit=True)
    op = SlotRotOperator(K=K, cap=cap)
    lib = Library("t_slot_rot", [op, PrefillNormOperator(T=128, E=1024, eps=1e-6)]).compile().load()  # (a library: two)
    dev = lib.device
    sizes = [rng.integers(1, CHUNK + 1, rng.integers(1, cap + 1)) for _ in range(COLS)]  # (a column's chunks' rows)
    sizes[0] = np.array([65, 96, 97, 144, 32, 33])  # (three items apart, 6 in a row, one and two in the first strip)
    plan = plan_of([[0] * len(s) for s in sizes], sizes, cap=cap)
    x = (rng.standard_normal((COLS, cap, CHUNK, K)) * np.exp(rng.standard_normal((COLS, cap, CHUNK, 1)))).astype(np.float32)
    hp = np.stack([np.stack([to_panels(x[c, k]) for k in range(cap)]) for c in range(COLS)])  # ([c][k][panels])
    h = artlite.from_numpy(hp.reshape(-1).copy(), dev)
    cb = artlite.from_numpy(np.zeros(COLS * op.cb_words * 2, bfloat16), dev)
    ro = artlite.from_numpy(tf.pair_objects(TOK).reshape(-1).view(bfloat16), dev)
    a = {n: device_address(b, 0, lib._ctx) for n, b in (("H", h), ("CB", cb), ("RO", ro))}
    op.streams(plan, h=a["H"], out=cb._raw.map().view(np.uint32).reshape(COLS, -1), at=a["CB"])
    cb._raw.sync_to_device()
    lib.set_params({f"{N_PARAM}{c}": int(n) << N_ITEMS for c, n in enumerate(op.items(plan))})
    lib.run([(0, [a["CB"], a["RO"], a["H"], a["H"]])], bufs=[h._raw, cb._raw, ro._raw])
    h.sync_from_device()
    got = h.numpy().reshape(COLS, cap, -1)
    bad = 0
    for c in range(COLS):
        for k in range(cap):
            vals = bfp16.from_panels(hp[c, k], CHUNK, K)
            want = vals.copy()
            if k < len(sizes[c]):
                rows = rows_of(sizes[c][k], TOK)
                want[rows] = bfp16.from_panels(to_panels(model(vals[rows], tf)), len(rows), K)
            bad += int((bfp16.from_panels(got[c, k], CHUNK, K) != want).sum())
    assert bad == 0, f"{bad} values differ"
