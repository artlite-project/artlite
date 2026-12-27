"""Qwen4's n-gram embeddings on the host (``artlite.engram``): the native hash against a transcription of llama.cpp's
(``llm_graph_input_qwen4exp_ple::set_input``), the gather against gguf-py's and the file's row dequantization."""

from pathlib import Path

import gguf
import numpy as np
import pytest
from gguf.quants import IQ4_NL

from artlite import Error, _native
from artlite.engram import TABLE, Engram
from artlite.gguf_model import GGUFFile
from artlite.model_config import EngramConfig, QwenConfig, qwen4_gguf

from .model_files import require
from .numerics import bf16_round
from .tensors import random_tensor

EOS = 7
CFG = EngramConfig(layer=1, ngram=3, heads_per_ngram=2, dim=64, conv=4, eos=EOS, image=9,
                   multipliers=(23703573157769, 20109073645365, 8052911324071), offsets=(0, 101, 204, 307),
                   sizes=(101, 103, 103, 107))


def _rows_ref(cfg: EngramConfig, window: list[int]) -> np.ndarray:
    """llama.cpp's hash of the positions after the window's first ngram - 1 tokens, in Python's integers."""
    k, out = cfg.ngram - 1, []
    for p in range(k, len(window)):
        ctx, cut = [window[p]], False
        for s in range(1, cfg.ngram):
            cut = cut or window[p - s] < 0 or window[p - s] == cfg.eos
            ctx.append(cfg.eos if cut else window[p - s])
        mixed, row = (ctx[0] * cfg.multipliers[0]) % 2**64, []
        for g in range(2, cfg.ngram + 1):
            mixed ^= (ctx[g - 1] * cfg.multipliers[g - 1]) % 2**64
            row += [mixed % cfg.sizes[h] + cfg.offsets[h] for h in range((g - 2) * cfg.heads_per_ngram,
                                                                           (g - 1) * cfg.heads_per_ngram)]
        out.append(row)
    return np.array(out, np.int32)


def _engram(path: Path, qtype: str = "IQ4_NL") -> tuple[Engram, np.ndarray]:
    """An Engram over a file holding a random table of ``qtype`` rows, and the table's values (gguf-py's)."""
    t = random_tensor(qtype, CFG.offsets[-1] + CFG.sizes[-1], CFG.dim, 0)
    w = gguf.GGUFWriter(str(path), "test")
    w.add_tensor(TABLE, t.raw, raw_dtype=gguf.GGMLQuantizationType[qtype])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return Engram(GGUFFile(str(path)), CFG), t.dequantize()


def test_hash(tmp_path: Path) -> None:
    """The rows of random token runs (the eos among them, image tokens) equal llama.cpp's hash; a run split anywhere
    (``before``: the tokens ahead of it) gives the same rows as the whole, the sequence's start as eos."""
    e, _ = _engram(tmp_path / "t.gguf")
    rng = np.random.default_rng(0)
    for seed in range(20):
        tokens = rng.choice([EOS, 9, *rng.integers(0, 2**31 - 1, 8)], 40).tolist()
        want = _rows_ref(CFG, [-1, -1, *tokens])
        assert np.array_equal(e.rows(tokens), want), seed
        for cut in (1, 2, 17):
            assert np.array_equal(e.rows(tokens[cut:], before=tokens[:cut]), want[cut:]), (seed, cut)
        assert np.array_equal(_rows_ref(CFG, [-1, -1, *tokens]), _rows_ref(CFG, [EOS, EOS, *tokens]))


@pytest.mark.parametrize("qtype", ["IQ4_NL", "Q8_0", "Q5_1"])
def test_gather(tmp_path: Path, qtype: str) -> None:
    """Gathered rows (IQ4_NL: the AVX-512 decode; the others: the row dequantization) are the table's values rounded to
    nearest even in bf16, on one thread (300 rows) and on several (3000); a row outside the table refuses."""
    e, w = _engram(tmp_path / "t.gguf", qtype)
    if qtype == "IQ4_NL":
        assert np.array_equal(w, IQ4_NL.dequantize_rows(np.ascontiguousarray(e.table)).reshape(w.shape))
    for n in (0, 300, 3000):
        rows = np.random.default_rng(n).integers(0, len(w), n).astype(np.int32)
        assert np.array_equal(e.gather(rows).astype(np.float32), bf16_round(w[rows]))
    tokens = [3, 4, EOS, 5, 6]
    want = bf16_round(w[e.rows(tokens).reshape(-1)].reshape(len(tokens), -1))
    assert np.array_equal(e.embed(tokens).astype(np.float32), want)
    bad = np.array([0, len(w)], np.int32)
    with pytest.raises(Error, match=f"row {len(w)} of a table of {len(w)}"):  # (the read's range check, then the
        # gather's)
        e.gather(bad)
    with pytest.raises(Error, match="row 414 of a table of 414"):
        _native.engram_gather(e.qtype, e.table, bad, np.empty((2, CFG.dim), np.uint16))


def test_read_rows(tmp_path: Path) -> None:
    """``FileReads.read_rows``: rows at base + row x stride, repeated and unsorted, one item of rows and several, the
    last one ending at the file's end; a row outside the file refuses before any is read."""
    data = np.random.default_rng(0).integers(0, 256, 3 << 20, np.uint8)
    path = tmp_path / "rows"
    data.tofile(path)
    size, width, stride = len(data), 72, 1000
    count = (size - width) // stride + 1
    base = size - width - (count - 1) * stride
    reads = _native.FileReads([str(path)], False, 4)
    for n in (0, 1, 64, 256, 257, 20000):
        rows = np.random.default_rng(n).integers(0, count, n).astype(np.int32)
        rows[:1] = count - 1
        out = np.empty((n, width), np.uint8)
        reads.read_rows(0, base, stride, rows, out)
        assert np.array_equal(out, data[base + rows[:, None].astype(np.int64) * stride + np.arange(width)]), n
    for row, step in ((-1, stride), (count, stride), (2**31 - 1, stride), (2, 2**63)):  # (the last: past 2^64)
        out = np.zeros((2, width), np.uint8)
        with pytest.raises(Error, match=f"row {row} .* outside a file of {size}"):
            reads.read_rows(0, base, step, np.array([0, row], np.int32), out)
        assert not out.any()
    reads.read_rows(0, base, stride, np.zeros(2, np.int32), np.empty((2, 0), np.uint8))


@pytest.mark.parametrize("threads", [1, 4])
def test_read_stream(tmp_path: Path, threads: int) -> None:
    """``FileReads.stream`` yields every group once with exact bytes across multi-piece, multi-group and single-thread
    runs, and cleans up safely on early exit or invalid arguments."""
    data = np.random.default_rng(1).integers(0, 256, 3 << 20, np.uint8)
    path = tmp_path / "stream"
    data.tofile(path)
    fr = _native.FileReads([str(path)], False, threads)
    # 5 reads across 3 groups (including a >1 MB read split into multiple pieces and sparse group ids).
    specs = [
        (0, 4096, 65536, 0, 0),
        (0, 128 << 10, 1400 << 10, 65536, 1),
        (0, 1600 << 10, 32768, 65536 + (1400 << 10), 1),
        (0, 2000 << 10, 49152, 65536 + (1400 << 10) + 32768, 3),
        (0, 2200 << 10, 16384, 65536 + (1400 << 10) + 32768 + 49152, 3),
    ]
    total = sum(s[2] for s in specs)
    out = np.zeros(total, np.uint8)
    reads = np.array([s[:4] for s in specs], np.int64)
    groups = np.array([s[4] for s in specs], np.int32)
    seen: list[int] = []
    with fr.stream(out, reads, groups) as st:
        while ready := st.next():
            for gid in ready:
                seen.append(int(gid))
                for f, off, n, at, g in specs:
                    if g == gid:
                        assert np.array_equal(out[at:at + n], data[off:off + n])
        assert st.next() == []
    assert sorted(seen) == [0, 1, 3]
    # Early exit before draining all groups leaves the FileReads usable for subsequent calls.
    out.fill(0)
    with fr.stream(out, reads, groups) as st:
        first = st.next()
        assert first
    fr.read(out, reads[:1])
    assert np.array_equal(out[:specs[0][2]], data[specs[0][1]:specs[0][1] + specs[0][2]])
    # Validation errors.
    with pytest.raises(Error):
        fr.stream(out, reads, groups[:-1])
    with pytest.raises(Error):
        fr.stream(out, reads, np.array([-1] * len(specs), np.int32))


def test_model_table() -> None:
    """Qwen4's table (the second of its files): its configuration's rows within it, a prompt's rows decoded as the
    file's row dequantization rounded to bf16."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    e = Engram(g, QwenConfig.from_gguf(g).engram)
    tokens = np.random.default_rng(2).integers(0, 248000, 300)
    rows = e.rows(tokens).reshape(-1)
    assert np.array_equal(e.embed(tokens).reshape(-1, e.cfg.dim).astype(np.float32), bf16_round(g.rows(TABLE, rows)))
