"""The DSpine block drafter (``decode.dflash.overlay.DSpineOverlay``) of Qwen3.8-27B: ``dspine_ref.DSpine`` (fp32, Tencent's forward:
the same as their code at fp32 and Ajay9o9's llama.cpp fork's drafts on its file, checked outside the tests: llama.cpp does not run it)
and the design on the NPU against it on the same taps. The rounds, prompts, the cache's restores and the other paths of a session:
``test_dflash``'s, run with this drafter too.

- the reference: a causal block's rows those of a longer one (a dispatch's 8 positions are the trained 16's first 8); the walk through
  the rows it visits (``host.Lattice``) is the whole lattice's;
- injections of random S with junk rows past a wrap of the ring (an 8192-position window): every closed record of the window and the
  open rows;
- the attention core on its own operands past the window (random taps, causal in its open records);
- the block on llama.cpp's taps of an essay: the head's logits, the top 16, the last write's parts, the drafts.
"""

import numpy as np
import pytest

from artlite.decode.dflash.core import HD, PAIR, POS_PER_GROUP, QC, ROWS_B
from artlite.decode.dflash.host import Lattice
from artlite.decode.dflash.overlay import DSpineOverlay
from artlite.decode.kv import kv_from_groups
from artlite.decode.protocol import META, XB, interleave
from artlite.gguf_model import GGUFFile
from artlite.model_config import qwen_dspine_of
from artlite.operators.design import COLS
from models.qwen35.image import QwenImage
from models.qwen35.overlay import QwenOverlay
from models.qwen35.qwen import block_drafter, dflash_taps
from models.tokenizer import BpeTokenizer

from .. import np_ops
from ..common import essays
from ..goldens.text import golden
from ..model_files import require, size_gguf
from ..numerics import bf16_round, rel_max
from . import dspine_ref, ref
from .test_dflash import _bf16, _pan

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


def _emb(d: dspine_ref.DSpine, token: int, T: int = 8) -> np.ndarray:
    return np_ops.f32(d.model.rows("token_embd.weight", [token] + [d.cfg.mask_token] * (T - 1)))


def test_causal_walk() -> None:
    """On random taps: a block of 8 rows is the first 8 rows of one of 16 (every layer's output, the lattice of its positions); the
    walk through the rows it visits (``host.Lattice``, the NPU path's host side) gives the whole lattice's drafts."""
    model, path = _files()
    P = 40
    taps = np.random.default_rng(5).normal(0, 1, (P, 5, 5120)).astype(np.float32)
    head = np.arange(8192)
    d = dspine_ref.DSpine(path, model, P + 16, head=head)
    d.inject(taps, np.arange(P))
    a, b = d.block(_emb(d, 3000, 16), P, 3000), d.block(_emb(d, 3000, 8), P, 3000)
    for L in range(d.cfg.layers):
        assert rel_max(a[f"l_out-{L}"][:8], b[f"l_out-{L}"]) < 1e-5, L
    ca, sa = d.lattice(a, 3000)
    cb, sb = d.lattice(b, 3000)
    assert (ca[1:8] == cb[1:]).all() and rel_max(sa[1:8], sb[1:]) < 1e-4
    lat = Lattice(d.gguf, d.model, d.cfg)
    lat.logits = lambda ids, g: d.lm_rows(ids) @ g  # (the reference's rows: any head)
    L = d.cfg.layers - 1
    parts = (a[f"raw-{L}"], a["rms"], a["q"])
    want = d.walk(ca, sa, 15)
    got = lat.walk(np.asarray(a["logits"], np.float32), parts, 3000, head.astype(np.int32), 15, set())
    assert got == want, (got, want)


class _Npu:
    """The drafter on the model's overlay (nothing else runs the model: taps go straight into its x)."""

    def __init__(self, model: str, path: str):
        g = GGUFFile(model)
        image = QwenImage(g, mtp=False, dflash=dflash_taps(path))
        self.target = QwenOverlay(g, max_positions=4096, image=image)
        self.target.load()
        self.d = block_drafter(self.target, path)
        assert isinstance(self.d, DSpineOverlay)
        self.d.load()
        self.head = self.d.head.block("lm").rows.reshape(-1).copy()
        self.plane = self.d.head.block("lm").fmt == "Q6_KH"

    def taps(self, rows: np.ndarray) -> None:
        """Rows (S, taps, hidden) as a step of S slots leaves them in the model's activations."""
        tgt, S = self.target, rows.shape[0]
        act = tgt.dev.view("ACT")
        for i, L in enumerate(self.d.cfg.taps):
            rg = tgt.inp[tgt._input(L)][0]
            x = interleave(rows[:, i], tgt._sp(S)).view(np.uint8).reshape(-1)
            act[rg.off + XB:rg.off + XB + x.size] = x
            tgt.dev.flush("ACT", rg.off + XB, x.size)


@pytest.fixture(scope="module")
def npu() -> _Npu:
    return _Npu(*_files())


def _inject(n: _Npu, taps: np.ndarray, rng: np.random.Generator | None, start: int = 0) -> None:
    """Rows from start on in steps of 8 of them, or (rng) of random S with rows past a random ``keep`` junk."""
    q, P = start, taps.shape[0]
    while q < P:
        S = min(8 if rng is None else int(rng.integers(1, 9)), P - q)
        keep = S if rng is None else int(rng.integers(1, S + 1))
        rows = taps[q:q + S].copy()
        rows[keep:] = 7.0
        n.taps(rows)
        n.d.step(S, keep, q, None, 0)
        q += keep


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
    rf = dspine_ref.DSpine(path, model, P + 8, head=np.arange(64))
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


def _attention_errors(d: DSpineOverlay, rf: dspine_ref.DSpine, L: int, p: int) -> np.ndarray:
    """The block at p just ran: per column, slot and query head the relative error of the attention core's o (aout's x) against the
    attention of the core's own operands (the rows' raw q, K, V in ACT, the ring, the open object; K and Q as the core's panels):
    causal, a row over its window."""
    d.dev.fetch("ACT")
    d.dev.fetch("KV")
    act, kv, T, G, W, cfg = d.dev.view("ACT"), d.dev.view("KV"), d.T, d.shape.ring, d.shape.window, d.cfg
    ro = p >> 3
    first = max(p - W + 1, 0) // POS_PER_GROUP
    th = cfg.rope_theta(np.arange(p, p + 8)).astype(np.float64)
    wq, wk = (rf.vec(f"blk.{L}.attn_{n}_norm.weight").astype(np.float64) for n in "qk")

    def normed(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + cfg.rms_norm_eps) * w
        return ref.rope_partial(y.reshape(8, -1, HD), th).astype(np.float64)

    rg, errs = d.inp[(L, "aout")][0], []
    for c in range(COLS):
        raw = np.stack([_bf16(act[d._q(L, c) + s * XB + 4 * META:][:2 * (QC + 2) * HD]) for s in range(8)]).reshape(8, QC + 2, HD)
        q, kb, vb = normed(raw[:, :QC], wq), normed(raw[:, QC:QC + 1], wk)[:, 0], raw[:, QC + 1]
        closed = [kv_from_groups(kv[a:a + 2 * 2 * PAIR].reshape(1, 2, 2 * PAIR).copy(), HD, dmajor=True)
                  for a in (d._ring(L, c) + g % G * T for g in range(first, ((ro - 1) >> 2) + 1))]
        n = 8 * ro - POS_PER_GROUP * first
        Kc = np.concatenate([np.asarray(k, np.float64) for k, _ in closed])[:n]
        Vc = np.concatenate([np.asarray(v, np.float64) for _, v in closed])[:n]
        rows = _bf16(kv[d._open(L, c):d._open(L, c) + 4 * ROWS_B]).reshape(4, 16, 8, 8)
        Ko, Vo, old = np.zeros((16, HD)), np.zeros((16, HD)), p - 8 * ro
        Ko[:old] = rows[ro & 1].transpose(1, 0, 2).reshape(8, -1)[:old]
        Vo[:old] = rows[2 + (ro & 1)].transpose(1, 0, 2).reshape(8, -1)[:old]
        Ko[old:old + 8], Vo[old:old + 8] = kb, vb
        K, V = np.concatenate([Kc, _pan(Ko)]), np.concatenate([Vc, _pan(Vo.reshape(2, 8, HD).transpose(0, 2, 1)).transpose(0, 2, 1).reshape(16, HD)])
        pos = POS_PER_GROUP * first + np.arange(K.shape[0])
        o = _bf16(act[rg.off + XB + 2 * 8 * QC * HD * c:][:2 * 8 * QC * HD]).reshape(QC, 16, 8, 8).transpose(2, 0, 1, 3).reshape(8, QC, HD)
        for s in range(8):
            sc = _pan(q[s]) @ K.T / np.sqrt(HD)
            sc[:, (pos <= p + s - W) | (pos > p + s)] = -np.inf
            a = np.exp(sc - sc[:, -16:].max(-1, keepdims=True))
            want = (_pan(a) @ V) / a.sum(-1, keepdims=True)
            errs += np.sqrt(((o[s] - want) ** 2).sum(-1) / (want * want).sum(-1)).tolist()
    return np.array(errs)


@pytest.mark.parametrize("P", [93, 8300])
def test_attention_core(npu: _Npu, P: int) -> None:
    """The attention core against the attention computed from its operands, at every layer, on random taps (random S, junk rows; P
    8300: past the window): causal in its open records, each layer's o within its panels' rounding."""
    model, path = _files()
    d = npu.d
    d.reset()
    taps = np.random.default_rng(3).normal(0, 1 / 16, (P, len(d.cfg.taps), d.H)).astype(np.float32)
    _inject(npu, taps, np.random.default_rng(1))
    rf = dspine_ref.DSpine(path, model, 8, head=np.arange(64))
    d.step(0, 0, P, _emb(rf, 1000), P, anchor=1000)
    for L in range(d.cfg.layers):
        e = _attention_errors(d, rf, L, P)
        assert np.median(e) < 0.03 and np.quantile(e, 0.98) < 0.08 and e.max() < 0.25, (L, np.median(e), e.max())


@pytest.mark.parametrize("P", [80, 301])
def test_block(npu: _Npu, P: int) -> None:
    """The block on llama.cpp's taps of an essay (the model's inputs of the tap layers): the head's logits, the top 16, the last write's
    parts (raw, rms, q), the drafts (each the reference lattice's best after its predecessor, or within 1 of it: a near tie)."""
    model, path = _files()
    ids = _tokens(model, P + 16)
    d = npu.d
    G = golden(model, ids, ubatch=len(ids), layers=tuple(t - 1 for t in d.cfg.taps), names="l_out", logits="none")
    taps = np.asarray(bf16_round(np.stack([np.asarray(G["l_out", t - 1], np.float32)[:P] for t in d.cfg.taps], 1)), np.float32)
    d.reset()
    _inject(npu, taps, None)
    rf = dspine_ref.DSpine(path, model, P + 8, head=npu.head, plane=npu.plane)
    rf.inject(taps, np.arange(P))
    emb = _emb(rf, ids[P])
    d.step(0, 0, P, emb, P, anchor=ids[P])
    out = rf.block(emb, P, ids[P])
    logits = d.logits().astype(np.float32)
    raw, rms, q = d.gates()
    L = d.cfg.layers - 1
    assert rel_max(logits, out["logits"]) < 0.035
    # (q of slot 1 on: the anchor's own code is the codebook's in the reference, unused)
    assert rel_max(raw, out[f"raw-{L}"]) < 0.03 and rel_max(rms, out["rms"]) < 0.02 and rel_max(q[1:], out["q"][1:]) < 0.05
    top = [len(set(np.argsort(-logits[s])[:16].tolist()) & set(np.argsort(-out["logits"][s])[:16].tolist())) for s in range(1, 8)]
    assert min(top) >= 14, top
    drafts = d.selector.walk(d.logits(), (raw, rms, q), ids[P], npu.head, 7, set())
    cand, score = rf.lattice(out, ids[P])
    for i, t in enumerate(drafts, 1):
        c = 0 if i == 1 else list(cand[i - 1]).index(drafts[i - 2])
        assert t in cand[i] and score[i, c].max() - score[i, c, list(cand[i]).index(t)] < 1, (i, drafts)


@pytest.mark.parametrize("P", [80, 301])
def test_block16(npu: _Npu, P: int) -> None:
    """A block of 16 (two passes of 8: the first's rows written back as the window of the second, its slot 7's code the second's
    slot 0's predecessor) on llama.cpp's taps of an essay against the reference's block of 16: as ``test_block``, 15 drafts; then
    a block of 8 at the same position is the first 8 rows (the write-back left the sequence's records as they were)."""
    model, path = _files()
    ids = _tokens(model, P + 16)
    d = npu.d
    G = golden(model, ids, ubatch=len(ids), layers=tuple(t - 1 for t in d.cfg.taps), names="l_out", logits="none")
    taps = np.asarray(bf16_round(np.stack([np.asarray(G["l_out", t - 1], np.float32)[:P] for t in d.cfg.taps], 1)), np.float32)
    d.reset()
    _inject(npu, taps, None)
    rf = dspine_ref.DSpine(path, model, P + 16, head=npu.head, plane=npu.plane)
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
    drafts = d.selector.walk(d.logits(16), (raw, rms, q), ids[P], npu.head, 15, set())
    cand, score = rf.lattice(out, ids[P])
    for i, t in enumerate(drafts, 1):
        c = 0 if i == 1 else list(cand[i - 1]).index(drafts[i - 2])
        assert t in cand[i] and score[i, c].max() - score[i, c, list(cand[i]).index(t)] < 1, (i, drafts)
    first = logits[:8].copy()
    d.step(0, 0, P, emb[:8], P, anchor=ids[P])
    assert np.array_equal(d.logits().astype(np.float32), first)
