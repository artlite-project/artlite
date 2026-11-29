"""The DSpine block drafter of Qwen3.8-27B on the model's design of 16 slots (``decode.dflash.overlay.DSpine16Overlay``, on the
decode design of 16 slots too) against ``dspine_ref.DSpine``: a verify of up to 16 rows injected, a block of 16 (its own module: one
27B overlay a process)."""

import numpy as np
import pytest

from artlite.decode.dflash.overlay import DSpine16Overlay
from artlite.decode.protocol import interleave
from artlite.gguf_model import GGUFFile
from models.qwen35.image import QwenImage
from models.qwen35.overlay import QwenOverlay
from models.qwen35.qwen import block_drafter, dflash_taps

from ..goldens.text import golden
from ..numerics import bf16_round, rel_max
from . import dspine_ref
from .test_dspine import _emb, _files, _inject, _Npu, _tokens

pytestmark = pytest.mark.slow


class _Npu16(_Npu):
    """The drafter on the model's overlay of 16 slots."""

    def __init__(self, model: str, path: str):
        g = GGUFFile(model)
        image = QwenImage(g, mtp=False, dflash=dflash_taps(path), sixteen=True)
        self.target = QwenOverlay(g, max_positions=4096, image=image, slots=16)
        self.target.load()
        self.d = block_drafter(self.target, path)
        assert isinstance(self.d, DSpine16Overlay)
        self.d.load()
        self.head = self.d.head.block("lm").rows.reshape(-1).copy()
        self.plane = self.d.head.block("lm").fmt == "Q6_KH"

    def taps(self, rows: np.ndarray) -> None:
        """Rows (S, taps, hidden) as a step of S slots leaves them: each K group's x in its region (``tap_regions``)."""
        tgt, S = self.target, rows.shape[0]
        act = tgt.dev.view("ACT")
        for i, L in enumerate(self.d.cfg.taps):
            k0 = 0
            for off, K in tgt.tap_regions(L):
                x = interleave(rows[:, i, k0:k0 + K], tgt._sp(S)).view(np.uint8).reshape(-1)
                act[off:off + x.size] = x
                tgt.dev.flush("ACT", off, x.size)
                k0 += K


@pytest.fixture(scope="module")
def npu16() -> _Npu16:
    return _Npu16(*_files())


@pytest.mark.parametrize("P", [97, 300])
def test_injection16(npu16: _Npu16, P: int) -> None:
    """Rows of an essay's taps injected as steps of 16 slots with random accepted rows (junk past them: the attention core's two
    parts, the second keeping what the first does not), then a block of 16: the head's logits and the lattice's parts against the
    reference."""
    model, path = _files()
    ids = _tokens(model, P + 16)
    d = npu16.d
    G = golden(model, ids, ubatch=len(ids), layers=tuple(t - 1 for t in d.cfg.taps), names="l_out", logits="none")
    taps = np.asarray(bf16_round(np.stack([np.asarray(G["l_out", t - 1], np.float32)[:P] for t in d.cfg.taps], 1)), np.float32)
    d.reset()
    rng, q = np.random.default_rng(5), 0
    while q < P:
        S = min(16, P - q)
        keep = int(rng.integers(1, S + 1))
        rows = taps[q:q + S].copy()
        rows[keep:] = 7.0
        npu16.taps(rows)
        d.step(S, keep, q, None, 0)
        q += keep
    rf = dspine_ref.DSpine(path, model, P + 16, head=npu16.head, plane=npu16.plane)
    rf.inject(taps, np.arange(P))
    emb = _emb(rf, ids[P], 16)
    d.step(0, 0, P, emb, P, anchor=ids[P])
    out = rf.block(emb, P, ids[P])
    raw, rms, q16 = d.gates(16)
    L = d.cfg.layers - 1
    assert rel_max(d.logits(16).astype(np.float32), out["logits"]) < 0.035
    assert rel_max(raw, out[f"raw-{L}"]) < 0.03 and rel_max(rms, out["rms"]) < 0.02 and rel_max(q16[1:], out["q"][1:]) < 0.05


@pytest.mark.parametrize("P", [80, 301])
def test_block16(npu16: _Npu16, P: int) -> None:
    """A block of 16 (part a's rows written back as the window of part b) on llama.cpp's taps of an essay against the reference's
    block of 16: the head's logits, the top 16, the last write's parts, 15 drafts through the lattice; then the same block again
    gives the same logits (the write-back left the sequence's records as a block reads them)."""
    model, path = _files()
    ids = _tokens(model, P + 16)
    d = npu16.d
    G = golden(model, ids, ubatch=len(ids), layers=tuple(t - 1 for t in d.cfg.taps), names="l_out", logits="none")
    taps = np.asarray(bf16_round(np.stack([np.asarray(G["l_out", t - 1], np.float32)[:P] for t in d.cfg.taps], 1)), np.float32)
    d.reset()
    _inject(npu16, taps, None)
    rf = dspine_ref.DSpine(path, model, P + 16, head=npu16.head, plane=npu16.plane)
    rf.inject(taps, np.arange(P))
    emb = _emb(rf, ids[P], 16)
    d.step(0, 0, P, emb, P, anchor=ids[P])
    out = rf.block(emb, P, ids[P])
    logits = d.logits(16).astype(np.float32)
    raw, rms, q = d.gates(16)
    L = d.cfg.layers - 1
    assert rel_max(logits, out["logits"]) < 0.035
    assert rel_max(raw, out[f"raw-{L}"]) < 0.03 and rel_max(rms, out["rms"]) < 0.02 and rel_max(q[1:], out["q"][1:]) < 0.05
    top = [len(set(np.argsort(-logits[s])[:16].tolist()) & set(np.argsort(-out["logits"][s])[:16].tolist())) for s in range(1, 16)]
    assert min(top) >= 14, top
    drafts = d.selector.walk(d.logits(16), (raw, rms, q), ids[P], npu16.head, 15, set())
    cand, score = rf.lattice(out, ids[P])
    for i, t in enumerate(drafts, 1):
        c = 0 if i == 1 else list(cand[i - 1]).index(drafts[i - 2])
        assert t in cand[i] and score[i, c].max() - score[i, c, list(cand[i]).index(t)] < 1, (i, drafts)
    d.step(0, 0, P, emb, P, anchor=ids[P])
    assert np.array_equal(d.logits(16).astype(np.float32), logits)
