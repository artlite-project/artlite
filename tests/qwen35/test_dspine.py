"""The DSpine block drafter (``decode.dflash.overlay.DSpineOverlay``) of Qwen3.8-27B on the model's design of 16 slots:
``dspine_ref.DSpine`` (fp32, Tencent's forward: the same as their code at fp32 and Ajay9o9's llama.cpp fork's drafts on its file,
checked outside the tests: llama.cpp does not run it) and the design on the NPU against it on the same taps. The rounds, prompts,
the cache's restores and the other paths of a session: ``test_dflash``'s, run with this drafter too.

- the walk through the rows the lattice visits (``host.Lattice``) is the whole lattice's;
- injections of random S up to 16 (the attention core's two parts) with junk rows past the kept ones, past a wrap of the ring
  (an 8192-position window): every closed record of the window and the open rows;
- blocks of 16 (part a's rows written back as the window of part b) on llama.cpp's taps of an essay: the head's logits, the top
  16, the last write's parts, the drafts.
"""

import numpy as np
import pytest

from artlite.decode.dflash.core import HD, PAIR, ROWS_B
from artlite.decode.dflash.host import Lattice
from artlite.decode.dflash.overlay import DSpineOverlay
from artlite.decode.kv import kv_from_groups
from artlite.decode.protocol import interleave
from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen_dspine_of
from models.qwen35.image import QwenImage
from models.qwen35.overlay import QwenOverlay
from models.qwen35.qwen import block_drafter, dflash_taps
from models.tokenizer import BpeTokenizer

from .. import np_ops
from ..common import essays
from ..goldens.text import golden
from ..model_files import require, size_gguf
from ..numerics import bf16_round, rel_max
from . import dspine_ref
from .test_dflash import _bf16

pytestmark = pytest.mark.slow  # the whole 27B's head and taps


def _files() -> tuple[str, str]:
    model = size_gguf("3.8-27B")
    require(model)
    path = qwen_dspine_of(model)
    if path is None:
        pytest.skip(f"no DSpine drafter of {model}")
    return model, path


def _tokens(model: str, n: int) -> list[int]:
    return BpeTokenizer(GGUFFile(model)).encode(essays()[:8 * n])[:n]


def _emb(d: dspine_ref.DSpine, token: int) -> np.ndarray:
    return np_ops.f32(d.model.rows("token_embd.weight", [token] + [d.cfg.mask_token] * 15))


def test_walk() -> None:
    """On random taps: the walk through the rows it visits (``host.Lattice``, the NPU path's host side) gives the whole lattice's
    drafts."""
    model, path = _files()
    P = 40
    taps = np.random.default_rng(5).normal(0, 1, (P, 5, 5120)).astype(np.float32)
    head = np.arange(8192)
    d = dspine_ref.DSpine(path, model, P + 16, head=head)
    d.inject(taps, np.arange(P))
    a = d.block(_emb(d, 3000), P, 3000)
    cand, score = d.lattice(a, 3000)
    lat = Lattice(d.gguf, d.model, d.cfg)
    lat.logits = lambda ids, g: d.lm_rows(ids) @ g  # (the reference's rows: any head)
    L, lg = d.cfg.layers - 1, np.asarray(a["logits"], np.float32)
    idx = np.argsort(-lg, -1, kind="stable")[:, :d.cfg.top_k]
    tops = [(lg[t, idx[t]], head[idx[t]].astype(np.int32)) for t in range(1, 16)]  # (``DFlashOverlay.tops``)
    got = lat.walk(tops, (a[f"raw-{L}"], a["rms"], a["q"]), 3000, 15, set())
    assert got == d.walk(cand, score, 15)


class _Npu:
    """The drafter on the model's overlay of 16 slots (nothing else runs the model: taps go straight into its x)."""

    def __init__(self, model: str, path: str):
        g = GGUFFile(model)
        image = QwenImage(g, mtp=False, dflash=dflash_taps(path), sixteen=True)
        self.target = QwenOverlay(g, max_positions=4096, image=image, slots=16)
        self.target.load()
        self.d = block_drafter(self.target, path)
        assert isinstance(self.d, DSpineOverlay)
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
def npu() -> _Npu:
    return _Npu(*_files())


def _inject(n: _Npu, taps: np.ndarray, rng: np.random.Generator | None) -> None:
    """Rows in steps of 16 of them, or (rng) of random S with rows past a random ``keep`` junk."""
    q, P = 0, taps.shape[0]
    while q < P:
        S = min(16 if rng is None else int(rng.integers(1, 17)), P - q)
        keep = S if rng is None else int(rng.integers(1, S + 1))
        rows = taps[q:q + S].copy()
        rows[keep:] = 7.0
        n.taps(rows)
        n.d.step(S, keep, q, None, 0)
        q += keep


def _llama_taps(d: DSpineOverlay, model: str, ids: list[int], P: int) -> np.ndarray:
    """llama.cpp's inputs of the drafter's tap layers of the first P tokens (P, taps, hidden), bf16 values."""
    G = golden(model, ids, ubatch=len(ids), layers=tuple(t - 1 for t in d.cfg.taps), names="l_out", logits="none")
    return np.asarray(bf16_round(np.stack([np.asarray(G["l_out", t - 1], np.float32)[:P] for t in d.cfg.taps], 1)), np.float32)


def test_injection(npu: _Npu) -> None:
    """An injection's records: the ring after a wrap (its window 8192), the open rows."""
    model, path = _files()
    d = npu.d
    d.reset()
    P = 8700
    assert P > d.shape.ring * 32, "past a wrap"
    taps = np.random.default_rng(2).normal(0, 1 / 16, (P, len(d.cfg.taps), d.H)).astype(np.float32)
    _inject(npu, taps, np.random.default_rng(1))
    assert d.next == P
    rf = dspine_ref.DSpine(path, model, P + 16, head=np.arange(64))
    rf.inject(taps, np.arange(P))
    kv, T, G = d.dev.view("KV"), d.T, d.shape.ring
    d.dev.fetch("KV")
    ro = P >> 3
    for L, c in ((0, 0), (3, 5), (4, 7)):
        for r in range(ro - 1050, ro, 7):
            a = d._ring(L, c) + (r >> 2) % G * T
            k, v = kv_from_groups(kv[a:a + 2 * 2 * PAIR].reshape(1, 2, 2 * PAIR).copy(), HD, dmajor=True)
            at = (r & 3) * 8
            assert rel_max(k[at:at + 8], rf.K[L, 8 * r:8 * r + 8, c]) < 0.03, (L, c, r)
            assert rel_max(v[at:at + 8], rf.V[L, 8 * r:8 * r + 8, c]) < 0.03, (L, c, r)
        rows = _bf16(kv[d._open(L, c):d._open(L, c) + 4 * ROWS_B]).reshape(4, 16, 8, 8)
        pos = np.arange(8 * ro, P)
        for part, x in enumerate((rf.K, rf.V)):
            got = rows[2 * part + (ro & 1)][:, pos - 8 * ro].transpose(1, 0, 2).reshape(len(pos), -1)
            assert rel_max(got, x[L, pos, c]) < 0.03


def _check_block(npu: _Npu, rf: dspine_ref.DSpine, ids: list[int], P: int) -> tuple[np.ndarray, dict]:
    """The block of 16 at P after ids[P]: the head's logits and the lattice's parts against the reference's. Returns the logits
    and the reference's outputs."""
    d = npu.d
    emb = _emb(rf, ids[P])
    d.step(0, 0, P, emb, P, anchor=ids[P])
    out = rf.block(emb, P, ids[P])
    logits = d.logits().astype(np.float32)
    raw, rms, q = d.gates()
    L = d.cfg.layers - 1
    assert rel_max(logits, out["logits"]) < 0.035
    # (q of slot 1 on: the anchor's own code is the codebook's in the reference, unused)
    assert rel_max(raw, out[f"raw-{L}"]) < 0.03 and rel_max(rms, out["rms"]) < 0.02 and rel_max(q[1:], out["q"][1:]) < 0.05
    return logits, out


@pytest.mark.parametrize("P", [97, 300])
def test_injection_block(npu: _Npu, P: int) -> None:
    """Rows of an essay's taps injected as steps of up to 16 slots with random accepted rows (junk past them: the attention
    core's two parts, the second keeping what the first does not), then a block of 16 against the reference."""
    model, path = _files()
    ids = _tokens(model, P + 16)
    d = npu.d
    taps = _llama_taps(d, model, ids, P)
    d.reset()
    _inject(npu, taps, np.random.default_rng(5))
    rf = dspine_ref.DSpine(path, model, P + 16, head=npu.head, plane=npu.plane)
    rf.inject(taps, np.arange(P))
    _check_block(npu, rf, ids, P)


@pytest.mark.parametrize("P", [80, 301])
def test_block(npu: _Npu, P: int) -> None:
    """A block of 16 (part a's rows written back as the window of part b) on llama.cpp's taps of an essay against the reference's:
    the head's logits, the top 16, the last write's parts, 15 drafts (each the reference lattice's best after its predecessor, or
    within 1 of it: a near tie); then the same block again gives the same logits (the write-back left the sequence's records as a
    block reads them)."""
    model, path = _files()
    ids = _tokens(model, P + 16)
    d = npu.d
    taps = _llama_taps(d, model, ids, P)
    d.reset()
    _inject(npu, taps, None)
    rf = dspine_ref.DSpine(path, model, P + 16, head=npu.head, plane=npu.plane)
    rf.inject(taps, np.arange(P))
    logits, out = _check_block(npu, rf, ids, P)
    top = [len(set(np.argsort(-logits[s])[:16].tolist()) & set(np.argsort(-out["logits"][s])[:16].tolist())) for s in range(1, 16)]
    assert min(top) >= 14, top
    drafts = d.selector.walk(d.tops(15), d.gates(), ids[P], 15, set())
    cand, score = rf.lattice(out, ids[P])
    for i, t in enumerate(drafts, 1):
        c = 0 if i == 1 else list(cand[i - 1]).index(drafts[i - 2])
        assert t in cand[i] and score[i, c].max() - score[i, c, list(cand[i]).index(t)] < 1, (i, drafts)
    d.step(0, 0, P, _emb(rf, ids[P]), P, anchor=ids[P])
    assert np.array_equal(d.logits().astype(np.float32), logits)
