"""MOSS-Image's DiT on the NPU (models.moss_image.dit): its token layouts, RoPE rows, V^T images and kept modulations
(no NPU); on the NPU with the checkpoint's weights, a block's ops one dispatch each against numpy's emulation of the
cores' arithmetic (tests/dit's references) on the NPU's own inputs: bit for bit where the emulation's order is the
cores' (the bf16 C GEMMs with their norms and epilogues), within the fp32 sums' last bits where the MMUL sums an fp32 C
in its own order, the attention as tests/dit/test_qkv.py's; the text refiner against the official one; (slow) a forward
against the official bf16 forward."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.dit import attn as A
from artlite.dit import design as D
from artlite.dit import gemm as G
from artlite.dit.device import DitDevice
from artlite.hf_model import HfModel
from artlite.model_config import moss_image_dir
from artlite.operators import bfp16
from artlite.overlay import Transactions
from artlite.vision.images import ImageStore
from models.moss_image import dit as dit_module
from models.moss_image.branch import Branch
from models.moss_image.dit import DIM, FFN, HEADS, K1, KE, OP, VK_MAX, XP, Layout, NpuDit, rope_rows
from models.moss_image.sampling import Scheduler, euler, guided, noise

from ..common import cached_ref
from ..dit import attn_ref, test_gemm, test_qkv
from ..model_files import require, write_safetensors
from ..numerics import rel
from ..vision.test_images import FakeDevice
from . import make_goldens, ref
from .make_goldens import PROMPTS, text_rows

invsqrt = test_gemm.invsqrt
bf = test_gemm.bf


def test_layout() -> None:
    """CFG with the negative branch skipping block 22: [negative, positive], every block's range ending at the end (no
    padding past 64); skip-layer guidance: ranges that end before the end, so sequences of 256; a long layout: the qkv
    GEMMs' ranges of whole sequences within VK_MAX."""
    lay = Layout.make(32, 32, [[62], [10]], [frozenset(), frozenset({22})], 42)
    assert [(s.branch, s.t0, s.n) for s in lay.seqs] == [(1, 0, 1088), (0, 1088, 1088)]
    assert lay.runs(0) == [(0, 2176)] and lay.runs(22) == [(1088, 2176)]
    lay = Layout.make(32, 32, [[62], [10], [62]], [frozenset(), frozenset({22}), frozenset({7, 8})], 42)
    assert [(s.branch, s.n) for s in lay.seqs] == [(1, 1280), (0, 1280), (2, 1280)]
    assert lay.runs(7) == [(0, 2560)] and lay.runs(22) == [(1280, 3840)]
    lay = Layout.make(128, 128, [[300], [10]], [frozenset(), frozenset({22})], 42)
    assert all(s.n % 256 == 0 for s in lay.seqs) and lay.segments(0, lay.M) == [(s.t0, s.t1) for s in lay.seqs]
    assert all(t1 - t0 <= VK_MAX for t0, t1 in lay.segments(0, lay.M))


def test_rope_rows() -> None:
    """The official RoPE rows (``_RoPE`` in fp32, then bf16): all but a few values (torch's fp32 sin) equal."""
    official = ref._RoPE(128, 10000.0)(12, 20, 37, "cpu")[0].to(torch.bfloat16).float().numpy()
    ours = rope_rows(12, 20, 37)
    assert ours.shape == official.shape and np.mean(ours == official) > 0.9999


class HostStore(ImageStore):
    """``DitDevice``'s images and command slots on the host (no design, no pages)."""

    commands = DitDevice.commands
    attn_commands = DitDevice.attn_commands


def test_vt_images() -> None:
    """Every op of a layout's program addresses V^T where its image still is, the image as large as the op needs: the
    first block's qkv GEMM on fewer tokens than a later one's (skip-layer guidance skipping block 0), in one range and
    in several (``VK_MAX``); other layouts add no images."""
    dit = NpuDit.__new__(NpuDit)
    dit.depth, dit.npu = 3, HostStore(FakeDevice())
    dit._cmds, dit._acmds, dit._addr, dit._vprogs, dit._shared, dit._progs = {}, {}, {}, {}, set(), Transactions()
    w = {k: [0] * 4 for k in ("qkv", "o", "ug", "d1", "d2")}

    def check(lay: Layout, p: str, layers: range) -> int:
        """The qkv GEMMs of the layout's blocks, after checking their V^T."""
        b = dit._bufs(lay, p)
        ops = [op for i in layers for op in dit._block_ops(lay, b, w, layer=i, text=bool(p))]
        spans = {dit.npu.address(n): dit.npu.span(n)[2] for n in dit.npu.names() if n.startswith(f"{p}vt")}
        qkv = [(g, kw) for kind, g, kw in ops if kind == "gemm" and g.out == G.Out.QKV]
        for g, kw in qkv:
            assert spans.get(kw["vt"], 0) >= g.vt_bytes(kw["vk"])
        for kind, _, kw in ops:
            if kind == "attn":
                assert any(a <= kw["vt"] < a + n for a, n in spans.items())
        return len(qkv)

    for side, negative, qkvs in ((64, 10, 3), (64, 300, 3), (128, 10, 8), (64, 90, 3)):
        lay = Layout.make(side, side, [[60], [negative], [60]], [frozenset(), frozenset(), frozenset({0})], dit.depth)
        assert check(lay, "", range(dit.depth)) == qkvs
    assert check(Layout.text_layout([60, 10]), "t", range(1)) == 1
    assert [n for n in dit.npu.names() if "vt" in n] == ["vt0", "vt1", "vt2", "tvt0"]


def test_modulations_kept() -> None:
    """``begin`` prepares a run's timesteps in one batch, whatever another run left (a timestep's last bits depend on
    its batch), and keeps no other run's (~4 MB each); the same run again finds its own."""
    dit = NpuDit.__new__(NpuDit)
    dit.c, dit._cver, dit._run = np.zeros(1, np.float32), np.zeros(1, np.int64), []
    dit._v, dit._tsl, dit._hdr = {}, {}, {}
    prepared: list[list[float]] = []

    def prepare(ts: list[np.float32]) -> None:
        prepared.append([float(t) for t in ts])
        dit._v.update({float(t): () for t in ts})

    dit._prepare = prepare
    dit.begin([900.0, 500.0])
    dit._tsl[500.0] = dit._hdr["head",] = ()
    dit.begin([500.0, 100.0])
    assert prepared == [[900.0, 500.0], [500.0, 100.0]] and set(dit._v) == {500.0, 100.0}
    assert not dit._tsl and not dit._hdr
    dit.begin([500.0, 100.0])
    assert len(prepared) == 2


@pytest.fixture(scope="module")
def dit() -> NpuDit:
    """The checkpoint's DiT of its first two blocks (the block count of its metadata cut as ``NpuDit`` reads it)."""
    path = moss_image_dir()
    require(os.path.join(path, "transformer"))

    def two(path: str) -> HfModel:
        hf = HfModel(path)
        hf.meta = hf.meta | {"moss_image.block_count": 2}
        return hf

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dit_module, "HfModel", two)
        return NpuDit(path)


def near(y: np.ndarray, want: np.ndarray, frac: float = 0.999) -> None:
    """fp32 C's results: all but a few equal, the others within a bf16 rounding step."""
    assert np.mean(y == want) >= frac, np.mean(y == want)
    np.testing.assert_array_less(np.abs(y - want), 2.0 ** -7 * np.abs(want) + 1e-30)


def test_block(invsqrt: None, dit: NpuDit) -> None:
    """The patch embedding and block 0 on one sequence (8 x 8 image tokens, 40 text rows), each op in a dispatch of its
    own, against the emulation on the NPU's inputs."""
    rng = np.random.default_rng(0)
    h = w = 8
    ctx = (2 * rng.standard_normal((40, 4096))).astype(bfloat16).astype(np.float32)
    lat = rng.standard_normal((1, 128, h, w)).astype(np.float32)
    t = np.float32(600.0)
    dit.prepare([t])
    rows, keys = dit.texts([Branch((ctx,))])
    lay = Layout.make(h, w, [[40]], [frozenset()], dit.depth)
    b = dit._bufs(lay)
    dit._write_inputs(lay, rows, (lay, keys))
    dit._write_latents(lay, lat)
    dit._write_items([("emb",), *(("blk", i) for i in range(dit.depth)), *(("rp", j) for j in dit.wrp), ("head",)],
                     float(t))
    blk, _, vq, vu = dit._v[float(t)]
    npu, M = dit.npu, lay.M

    def run(op: tuple) -> None:
        kind, obj, kw = op
        if kind == "gemm" and obj.out == G.Out.QKV:
            kw = kw | {"ks": dit._buf("ks_test", obj.ks_bytes())}
        d = npu.seq(nr=obj.max_nr() if kind == "gemm" else 2)
        (d.gemm if kind == "gemm" else d.attn)(obj, **kw)
        npu.run(d.transaction())

    rbs = DIM // D.PASS * D.OCH * 2

    def rows_of(name: str, T: int, plane: int = 0) -> np.ndarray:
        return G.from_xrows(G.plane(npu.read(name, T // 8 * rbs), DIM, plane), T, DIM)

    def panels(name: str, T: int, c: int, pitch: int) -> np.ndarray:
        return G.from_panels(test_gemm.unpitched(npu.read(name, T // 16 * pitch), T // 16, pitch, c // 8 * 144), T, c)

    mats = dit.block_mats("blk.0")
    # the patch embedding: x' = bf16(the text rows + bf16(C)), the block's panels and statistics
    ge = dit.ends(M)["emb"]
    T = ge.tokens
    run(dit._op(ge, x=b["emb"], w=dit.we, y=b["xr"], res=b["xr0"], yp=b["p1"], fence=True))
    x0 = bf(rows_of("xr0", T) + bf(test_gemm.mac(G.from_panels(npu.read("emb_x", T // 16 * KE * 18), T, KE),
                                                  dit.end_mats()["emb"].numpy(), True, xq=False)))
    xr = rows_of("xr", T)
    near(xr, x0)
    fac = bf(dit.norm1[0] * (1 + blk[1]))
    np.testing.assert_array_equal(panels("p1", T, DIM, XP), bfp16.values(bf(xr * fac)))
    # qkv: the norm from the rows' statistics, v, the heads' norms and RoPE (c = 0), Q / K panels, V^T, K's sums
    ops = dit._block_ops(lay, b, dit.w[0], layer=0)
    g = ops[0][1]
    T = g.tokens
    run(ops[0])
    r = test_gemm.rstd(G.row_stats(G.plane(npu.read("xr", T // 8 * rbs), DIM, 0), T, DIM), DIM)
    sc = np.zeros((T, 128), np.float32)
    for s in lay.seqs:
        sc[s.t0:s.t0 + s.s] = rope_rows(h, w, s.text)
    qk, v, kv = test_qkv.reference(panels("p1", T, DIM, XP), mats["qkv"].numpy(), dit.qn[0], dit.kn[0], sc, HEADS,
                                   r=r, v=vq[0], cm=dit.c[0], xq=False)
    np.testing.assert_array_equal(G.from_panels(npu.read("qk", T // 16 * 2 * HEADS * D.OCH), T, 2 * HEADS * D.PASS), qk)
    vt = npu.read(f"vt{0}", g.vt_bytes(g.vt_keys()))
    np.testing.assert_array_equal(A.from_vt_panels(vt, T, HEADS * D.PASS, g.vt_keys()), v)
    b_ks = npu.read("ks_test", g.ks_bytes())
    sums = np.ascontiguousarray(b_ks.reshape(len(g.strips), 8, HEADS // 4, 4, D.OCH)[..., :512]).view(np.float32)
    np.testing.assert_array_equal(sums, test_qkv.ksums_ref(g, kv))
    # the attention (of the NPU's Q, K, V^T)
    run(ops[1])
    a = ops[1][1]
    q_all = G.from_panels(npu.read("qk", a.nq // 16 * 2 * HEADS * D.OCH), a.nq, 2 * HEADS * D.PASS)
    o = G.from_panels(npu.read("o", a.nq // 16 * OP), a.nq, DIM)
    for hh in range(HEADS):
        hs = slice(D.PASS * hh, D.PASS * (hh + 1))
        k = np.zeros((a.nk, D.PASS), np.float32)
        k[:a.S] = q_all[:a.S, DIM + D.PASS * hh:DIM + D.PASS * (hh + 1)]
        vv = np.zeros((a.nk, D.PASS), np.float32)
        vv[:a.S] = v[:a.S, hs]
        emu = attn_ref.emulate(q_all[:, hs], k, vv, a.S)[:a.S]
        assert np.mean(o[:a.S, hs] == emu) > 0.99, hh
    # o: x' = bf16(x + C gate_a) in place, the up / gate norm's panels and statistics
    g = ops[2][1]
    T = g.tokens
    x_before = rows_of("xr", T)
    run(ops[2])
    ro = test_gemm.reference(G.from_panels(npu.read("o", T // 16 * OP), T, DIM), mats["o"].numpy(), False, xq=False)
    xp = bf(x_before + ro * bf(blk[2]))
    xr = rows_of("xr", T)
    np.testing.assert_array_equal(xr, xp)
    np.testing.assert_array_equal(panels("p2", T, DIM, OP), bfp16.values(bf(xp * bf(dit.norm2[0] * (1 + blk[4])))))
    # up / gate: the norm, SiTU into the down projection's panels
    g = ops[3][1]
    T = g.tokens
    run(ops[3])
    r = test_gemm.rstd(G.row_stats(G.plane(npu.read("xr", T // 8 * rbs), DIM, 0), T, DIM), DIM)
    c = test_gemm.reference(panels("p2", T, DIM, OP), mats["ug"].numpy(), False, r=r, v=vu[0], xq=False)
    hx = G.from_panels(npu.read("h", T // 16 * FFN // 8 * 144), T, FFN)
    np.testing.assert_array_equal(hx, bfp16.values(test_gemm.situ_ref(c)))
    # down: the first K part's bf16(C) into the partial plane, the second's x' = bf16(x + bf16(C + P) gate_f) with
    # block 1's panels
    run(ops[4])
    p = rows_of("xr", T, 1)
    near(p, test_gemm.reference(hx[:, :K1], mats["d1"].numpy(), True, xq=False))
    run(ops[5])
    xr = rows_of("xr", T)
    n = len(xp)  # (o's tokens: fewer than the fp32 GEMMs' pairs of bands)
    near(xr[:n], bf(xp + bf(test_gemm.mac(hx[:n, K1:], mats["d2"].numpy(), True, xq=False) + p[:n]) * bf(blk[5])))
    np.testing.assert_array_equal(panels("p1", T, DIM, XP), bfp16.values(bf(xr * bf(dit.norm1[1] * (1 + blk[1])))))


def test_refiner(dit: NpuDit) -> None:
    """The text refiner of two prompts at once (random rows of the encoder's scale, as many as the study's fridge
    prompt's 62 and the empty negative prompt's 10) against the official one (bf16): within 2.5% (measured 1.6%; 0.95%
    and 0.64% on the study's encoder rows), every row's cosine >= 0.999."""
    rng = np.random.default_rng(1)
    ctx = [(3 * rng.standard_normal((n, 4096))).astype(bfloat16).astype(np.float32) for n in (62, 10)]
    rows = dit._refine(ctx)
    official = ref.load_transformer(os.path.join(moss_image_dir(), "transformer"))
    with torch.no_grad():
        for c, r in zip(ctx, rows, strict=True):
            rope = official.rope(1, 1, len(c), "cpu")[:, 1:].to(torch.bfloat16)
            want = official.text_embedder(torch.from_numpy(c)[None].to(torch.bfloat16), rope)[0].float().numpy()
            cos = (r * want).sum(1) / np.linalg.norm(r, axis=1) / np.linalg.norm(want, axis=1)
            assert rel(r, want) < 0.025 and cos.min() > 0.999, (rel(r, want), cos.min())


def test_shared_buffer(dit: NpuDit) -> None:
    """A forward after another owner of the device's shared buffer (the VAE decoder: ``ImageStore.shared``) wrote all
    of it with random bytes: the same velocities and K sums (the next forward's c), bit for bit. The skipping branch's
    block runs on a range whose strips read rows past every row the forward writes (its K sums count them)."""
    rng = np.random.default_rng(3)
    ctx = [(3 * rng.standard_normal((n, 4096))).astype(bfloat16).astype(np.float32) for n in (30, 10)]
    lat = rng.standard_normal((1, 128, 16, 24)).astype(np.float32)
    t = np.float32(700.0)
    branches = [Branch((ctx[0],)), Branch((ctx[1],), frozenset({1}))]
    dit.begin([t])
    first = dit(lat, t, branches)
    c = dit.c.copy()  # (the next forward's K smoothing: this one's K sums)
    npu = dit.npu
    buf = npu.span("xr")[0]
    npu.claim("vae")
    v = npu.dev.view(buf)
    v[:] = np.random.default_rng(4).integers(0, 256, v.size, dtype=np.uint8)
    npu.dev.flush(buf)
    dit.begin([t])  # (K smoothing from c = 0 again)
    again = dit(lat, t, branches)
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True)) and np.array_equal(dit.c, c)


def test_layout_changes(dit: NpuDit, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forwards of other branch sets and prompts between (``cfg_reuse``; a server's requests): the same velocities, bit
    for bit, as after the inputs written from nothing (the text rows of the layout before must be gone); also after a
    write that failed."""
    rng = np.random.default_rng(6)
    ctx = [(3 * rng.standard_normal((n, 4096))).astype(bfloat16).astype(np.float32) for n in (37, 10, 130)]
    lat = rng.standard_normal((1, 128, 13, 24)).astype(np.float32)  # (312 image tokens: text from the middle of a block)
    t = np.float32(700.0)
    sets = [[Branch((ctx[0],)), Branch((ctx[1],), frozenset({1}))], [Branch((ctx[0],))], [Branch((ctx[2],))]]

    def run(branches: list[Branch]) -> list[np.ndarray]:
        dit.begin([t])
        return dit(lat, t, branches)

    want = []
    for branches in sets:
        dit._inputs_key = dit._rope_key = dit._lat_key = None
        want.append(run(branches))
    for k in (0, 1, 0, 2, 1, 2, 0):
        assert all(np.array_equal(a, b) for a, b in zip(run(sets[k]), want[k], strict=True)), k

    def fail(*_: object) -> None:
        raise MemoryError

    with monkeypatch.context() as m, pytest.raises(MemoryError):
        m.setattr(dit.npu, "write", fail)
        run(sets[2])
    assert all(np.array_equal(a, b) for a, b in zip(run(sets[0]), want[0], strict=True))


VELOCITY = {  # (prompt, size, the run's steps, the gate step; bounds on pos / neg / guided; "base...": MOSS-Image-Base)
    "fridge512": ("fridge", 512, 50, 25, (0.0292, 0.0305, 0.0849)),
    "poster1024": ("poster", 1024, 20, 10, (0.0225, 0.0226, 0.0666)),
    "poster2048": ("poster", 2048, 50, 0, (0.02, 0.018, 0.045)),
    "base512": ("fridge", 512, 50, 0, (0.018, 0.018, 0.045)),
}


def checkpoint(name: str) -> str:
    """The pipeline's directory of a ``VELOCITY`` case."""
    return moss_image_dir("Base" if name.startswith("base") else "SFT")


def official_step(name: str) -> dict[str, torch.Tensor]:
    """A case's official trajectory (CFG 3, the negative branch skipping block 22, seed 42) at its gate step k: the
    latents of steps k - 1 and k, their timesteps, the official bf16 forward's velocities at k (cached in tests/refs:
    ~5 min at 512², ~12 at 1024², ~6 at 2048²'s step 0)."""
    prompt, size, steps, k, _ = VELOCITY[name]
    path = checkpoint(name)

    def compute() -> dict[str, torch.Tensor]:
        sched = Scheduler.from_config(os.path.join(path, "scheduler", "scheduler_config.json"))
        sigmas = sched.sigmas(steps)
        ts = sched.timesteps(sigmas)
        dit = ref.backend(ref.load_transformer(os.path.join(path, "transformer"))).transformer
        branches = [Branch((text_rows(PROMPTS[prompt]),)), Branch((text_rows(""),), frozenset({22}))]
        x = prev = noise(42, (1, 128, size // 16, size // 16))
        for i in range(k + 1):
            pos, neg = dit(x, ts[i], branches)
            if i == k:
                out = {"prev": prev, "x": x, "ts": ts[max(k - 1, 0):k + 1], "pos": pos, "neg": neg}
                return {key: torch.from_numpy(np.asarray(v)) for key, v in out.items()}
            prev = x
            x = euler(x, guided(pos, neg, None, cfg_scale=3.0, slg_scale=0.0), sigmas[i], sigmas[i + 1])
        raise AssertionError

    return cached_ref(path, f"velocity_{name}", VELOCITY[name][:4], compute,
                      sources=[ref.__file__, make_goldens.__file__])


@pytest.mark.slow
@pytest.mark.parametrize("name", VELOCITY)
def test_velocity(name: str) -> None:
    """One step's velocities (both CFG branches) against the official bf16 forward's on the official trajectory, K
    smoothing from the NPU's forward at the step before: the relative L2 error of the positive, negative and guided
    velocities within 1.05x the precision study's emulation of the adopted arithmetic (numerics.py's d8, measured on the
    official encoder's rows: 0.0278 / 0.0290 / 0.0809 at 512², 0.0214 / 0.0215 / 0.0634 at 1024²; the NPU 0.0275 /
    0.0265 / 0.0799 and 0.0220 / 0.0224 / 0.0618); 2048² at its first step (c = 0), a check of its token layout
    (sequences of 256, the qkv GEMMs per segment; the NPU 0.0156 / 0.0132 / 0.0351); MOSS-Image-Base at its first step
    (the NPU 0.0155 / 0.0152 / 0.0386)."""
    path = checkpoint(name)
    require(os.path.join(path, "transformer"))
    want = official_step(name)
    prompt, _, _, k, bounds = VELOCITY[name]
    dit = NpuDit(path)
    branches = [Branch((text_rows(PROMPTS[prompt]),)), Branch((text_rows(""),), frozenset({22}))]
    ts = want["ts"].numpy()
    dit.begin(ts)
    if k:
        dit(want["prev"].numpy(), ts[0], branches)  # (K smoothing's means)
    pos, neg = dit(want["x"].numpy(), ts[-1], branches)
    wp, wn = want["pos"].numpy(), want["neg"].numpy()
    got = (rel(pos, wp), rel(neg, wn), rel(neg + 3 * (pos - neg), wn + 3 * (wp - wn)))
    print(f"{name}: pos {got[0]:.4f} neg {got[1]:.4f} guided {got[2]:.4f}")
    assert all(g <= b for g, b in zip(got, bounds, strict=True)), (got, bounds)


@pytest.mark.slow
def test_branches() -> None:
    """The pipeline's branch sets on the NPU at a non-square size (384 x 256), each velocity against the official bf16
    forward of its sample alone (the first step's noise and timestep, c = 0): CFG with skip-layer guidance (three
    branches: the negative one skipping block 22, the SLG one blocks 7 and 8: sequences of 256) over a batch of two
    prompts, then CFG 1 (the positive branch alone) on the same latents; within 0.04 (measured 0.014 - 0.026)."""
    path = moss_image_dir()
    require(os.path.join(path, "transformer"))
    dit = NpuDit(path)
    sched = Scheduler.from_config(os.path.join(path, "scheduler", "scheduler_config.json"))
    t = sched.timesteps(sched.sigmas(50))[0]
    pos = (text_rows(PROMPTS["fridge"]), text_rows(PROMPTS["poster"]))
    neg = (text_rows(""), text_rows(""))
    lat = noise(7, (2, 128, 16, 24))
    official = ref.backend(ref.load_transformer(os.path.join(path, "transformer"))).transformer
    dit.begin([t])
    for branches in ([Branch(pos), Branch(neg, frozenset({22})), Branch(pos, frozenset({7, 8}))], [Branch(pos)]):
        got = dit(lat, t, branches)
        for b, br in enumerate(branches):
            for k in range(2):
                (want,) = official(lat[k:k + 1], t, [Branch((br.contexts[k],), br.skip)])
                e = rel(got[b][k], want[0])
                print(f"{len(branches)} branches: branch {b} sample {k}: {e:.4f}")
                assert e < 0.04, (b, k, e)


def lora_file(path: Path, hf: HfModel) -> dict[str, torch.Tensor]:
    """A LoRA file that changes every linear of the DiT by 0.3 of its norm (rank 4 pairs; block 1's q, k and v by one
    LoKr of the fused matrix, block 2's o by a DoRA that also scales its rows), a norm's weights and a bias: written to
    ``path``; the changed tensors (bf16)."""
    rng = np.random.default_rng(5)
    raw = {n: hf.hf_array(n) for n in hf.hf_names() if n.endswith((".weight", ".bias"))}
    file, out = {}, {}

    def weights(name: str) -> torch.Tensor:
        return torch.from_numpy(np.array(raw[name])).view(torch.bfloat16).float()

    def normal(*shape: int) -> torch.Tensor:
        return torch.from_numpy(rng.standard_normal(shape).astype(np.float32))

    def change(module: str, w: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        """The module's pair in the file (up scaled so that the change has 0.3 of w's norm)."""
        up = up * 0.3 * w.norm() / (up @ down).norm()
        file[f"diffusion_model.{module}.lora_up.weight"], file[f"diffusion_model.{module}.lora_down.weight"] = up, down
        return up @ down

    for name in (n for n in raw if raw[n].ndim == 2 and not n.startswith("layers.1.proj.")):
        w = weights(name)
        d = change(name.removesuffix(".weight"), w, normal(w.shape[0], 4), normal(4, w.shape[1]))
        if name == "layers.2.proj.o.weight":
            m = w.norm(dim=1, keepdim=True) * (1 + 0.1 * normal(len(w), 1))
            file["diffusion_model.layers.2.proj.o.dora_scale"] = m
            d = m / w.norm(dim=1, keepdim=True) * (w + d) - w
        out[name] = (w + d).to(torch.bfloat16)
    qkv = [f"layers.1.proj.{x}.weight" for x in "qkv"]
    w = torch.cat([weights(n) for n in qkv])
    a, b = normal(16, 16), normal(576, 192)
    a *= 0.3 * w.norm() / torch.kron(a, b).norm()
    file["lora_unet_layers_1_proj_qkv.lokr_w1"], file["lora_unet_layers_1_proj_qkv.lokr_w2"] = a, b
    out |= {n: x.to(torch.bfloat16) for n, x in zip(qkv, (w + torch.kron(a, b)).chunk(3), strict=True)}
    for name, key in (("layers.0.norm1.weight", "diff"), ("shared_block_modulation.bias", "diff_b")):
        w = weights(name)
        d = file[f"diffusion_model.{name.rsplit('.', 1)[0]}.{key}"] = 0.1 * w.abs().mean() * normal(*w.shape)
        out[name] = (w + d).to(torch.bfloat16)
    write_safetensors(path, {n: t.numpy() for n, t in file.items()})
    return out


@pytest.mark.slow
def test_lora(tmp_path: Path) -> None:
    """LoRA files merged at the load: a 256² forward (the first step's noise and timestep) against the official bf16
    forward with the changed weights, which the changes move by 0.35: within 0.08 (measured 0.066; the changed weights
    as a checkpoint on the NPU 0.062, the base model's 0.018), and the velocity's change kept (0.966; 0.994)."""
    path = moss_image_dir()
    sub = os.path.join(path, "transformer")
    require(sub)
    file = tmp_path / "lora.safetensors"
    changed = lora_file(file, HfModel(sub))
    lat, rows = noise(7, (1, 128, 16, 16)), text_rows(PROMPTS["fridge"])
    t = Scheduler.from_config(os.path.join(path, "scheduler", "scheduler_config.json")).sigmas(50)[0] * 1000

    def compute() -> list[torch.Tensor]:
        model = ref.load_transformer(sub)
        out = []
        for state in ({}, changed):
            model.load_state_dict(state, strict=False, assign=True)
            v, = ref.backend(model).transformer(lat, t, [Branch((rows,))])
            out.append(torch.from_numpy(np.asarray(v)))
        return out

    base, want = (v.numpy() for v in cached_ref(path, "velocity_lora", (7, 256, 5), compute,
                                                sources=[ref.__file__, make_goldens.__file__, __file__]))
    dit = NpuDit(path, loras=[(str(file), 1.0)])
    dit.begin([t])
    got, = dit(lat, t, [Branch((rows,))])
    d = (want - base).ravel()
    kept = float((got - base).ravel() @ d / (d @ d))
    print(f"with the LoRA {rel(got, want):.4f}, the base model's velocity {rel(base, want):.4f}, kept {kept:.4f}")
    assert rel(got, want) < 0.08 and rel(base, want) > 0.3 and abs(kept - 1) < 0.05


@pytest.mark.slow
def test_forward() -> None:
    """A 256² forward with CFG (the negative branch skipping block 22, K smoothing from the same step's forward)
    against the official bf16 forward (the same latents, timestep and text rows): within 0.15 (the NPU 0.126 / 0.135,
    numerics.py's d8 0.117 / 0.123 and all16 0.106 / 0.106: random text rows put every arithmetic far from the
    official; the text encoder's rows give 3%). A wiring check: the image gates measure the precision."""
    path = moss_image_dir()
    require(os.path.join(path, "transformer"))
    dit = NpuDit(path)
    rng = np.random.default_rng(2)
    ctx = [(3 * rng.standard_normal((n, 4096))).astype(bfloat16).astype(np.float32) for n in (30, 10)]
    lat = rng.standard_normal((1, 128, 16, 16)).astype(np.float32)
    t = np.float32(700.0)
    branches = [Branch((ctx[0],)), Branch((ctx[1],), frozenset({22}))]
    dit.begin([t])
    dit(lat, t, branches)  # (K smoothing's means)
    v = dit(lat, t, branches)
    official = ref.load_transformer(os.path.join(path, "transformer"))
    with torch.no_grad():
        for vb, c, skip in zip(v, ctx, (None, [22]), strict=True):
            want = official(torch.from_numpy(lat), torch.tensor([t]), torch.from_numpy(c)[None].to(torch.bfloat16),
                            skip_layers=skip).sample.float().numpy()
            assert rel(vb, want) < 0.15, rel(vb, want)
