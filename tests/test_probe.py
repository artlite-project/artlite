"""artlite-probe (models.probe) on the NPU: its table, the array clock and the DDR rates in their ranges; the rows of
``--pages`` on the host; ``--kinds`` and ``--checksums`` on the 1B's prompt chunk."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from artlite.model_config import llama_gguf
from models import probe
from models.diagnose import checksums

from .dma_model import channel_rows
from .model_files import require

BUFFER = 16 * probe.CHANNEL_BYTES


def test_page_cases() -> None:
    """``--pages``' rows do what their names say (the decoded BDs, no NPU): the pages a channel's task visits, rows per
    page, rows within their pages, channels on separate pages and inside the probe's buffers."""
    src, dst = 1 << 32, 2 << 32  # (page-aligned stand-ins of the buffers' device addresses)
    names = [case.name for case in probe.PAGE_CASES]
    assert len(set(names)) == len(names)
    for case in probe.PAGE_CASES[1:]:
        rows = case.rows
        for reads, writes in case.tasks():
            words, total = probe.page_transaction(case, reads, writes, src, dst)
            channels = channel_rows(words)
            assert len(channels) == len(reads) + len(writes), case.name
            seen: dict[int, set[int]] = {src: set(), dst: set()}
            for starts, run, repeat in channels.values():
                base = src if starts[0] < dst else dst
                assert repeat == case.repeat and run == rows.run, case.name
                assert base <= starts.min() and starts.max() + run <= base + BUFFER, case.name
                first, last = (starts - base) // probe.PAGE, (starts - base + run - 1) // probe.PAGE
                if run > probe.PAGE:
                    assert (starts % probe.PAGE == 0).all() and (last - first + 1 == run // probe.PAGE).all()
                elif "slices" not in case.name:
                    assert (first == last).all(), f"{case.name}: a row crosses a page"
                pages = set(first.tolist())
                assert not pages & seen[base], f"{case.name}: channels share pages"
                seen[base] |= pages
                visits = 1 + np.count_nonzero(first[1:] != first[:-1])  # (runs of rows on one page)
                if "slices" in case.name:  # (512 rows a task, a page or two each)
                    assert len(first) == visits == 512 and ((last - first) <= 1).all(), case.name
                elif " rows" in case.name:  # (in_pages: k rows a page, each of its pages once)
                    k = int(case.name.split(", ")[1].split(" a page")[0]) if run < probe.PAGE else 1
                    assert len(first) == visits * k and len(pages) == visits, case.name
                    assert str(len(pages)) in case.name.split(":")[1] and visits * k * run == case.nbytes
                else:  # (cycle: 16 turns through n pages, a page each row; the skewed rows move a few on)
                    n = case.nbytes * (case.iteration or (0, 1))[1] // (16 * 256)
                    assert visits == len(first) == 16 * n and n <= len(pages) < 2 * n, case.name
                    assert all(len(set(first[t * n:(t + 1) * n].tolist())) == n for t in range(16)), case.name
                    assert str(n) in case.name.split(" pages")[0]
            assert total == case.repeat * case.nbytes * len(channels)


def test_probe(capsys: pytest.CaptureFixture[str]) -> None:
    probe.main(["--seconds", "0.2"])
    out = capsys.readouterr().out
    rows = {cells[1].strip(): cells[2].strip() for line in out.splitlines()
            if line.startswith("| ") and len(cells := line.split("|")) == 4 + len(probe.REFERENCES)}
    assert all(set(ref) <= set(rows) for _, ref in probe.REFERENCES), out
    assert 400 < float(rows[probe.CLOCK]) < 3000, out
    assert 400 < float(rows[probe.CLOCK_LOAD]) < 3000, out
    assert 0 < float(rows[probe.ROUND_TRIP]) < 10000, out
    one, all16 = float(rows[probe.CASES[0][0]]), float(rows[probe.CASES[2][0]])
    assert 2 < one < all16, out
    assert 4 < float(rows[probe.PER_CYCLE]) < 128, out


def test_probe_pages(capsys: pytest.CaptureFixture[str]) -> None:
    probe.main(["--pages", "--seconds", "0.05"])
    out = capsys.readouterr().out
    rows = {cells[1].strip(): cells[2].strip() for line in out.splitlines()
            if line.startswith("| ") and len(cells := line.split("|")) == 4 + len(probe.PAGE_REFERENCES)}
    rows.pop("")  # (the header)
    assert list(rows) == probe.PAGE_ROWS, out
    rates = {name: [float(x) for x in value.split(" / ")] for name, value in rows.items() if name != probe.CLOCK}
    assert all(len(v) == (1 if case.mixed else 2) for case, v in zip(probe.PAGE_CASES, rates.values(), strict=True))
    assert all(10 < x < 1000 for x in rates[probe.PAGE_CASES[0].name]), out  # (GB/s)
    assert all(0.5 < x < 2000 for v in rates.values() for x in v), out


@pytest.mark.slow
def test_probe_kinds(capsys: pytest.CaptureFixture[str]) -> None:
    """``--kinds``: the whole chunk and every operator kind of the 1B's 1024-token chunk with a time; the kinds' items
    are the chunk's; the dense GEMMs unpaced on a machine that throttles nothing (no "unpaced" column entries)."""
    path = llama_gguf("Q4_K_M", "1B")
    require(path)
    probe.main(["--kinds", "-m", path, "--seconds", "0.1"])
    out = capsys.readouterr().out
    rows = [[c.strip() for c in line.split("|")[1:-1]] for line in out.splitlines() if line.startswith("| ")][1:]
    assert rows[0][0] == "the whole chunk" and len(rows) > 6, out
    assert sum(int(r[1]) for r in rows[1:]) == int(rows[0][1]), out
    assert all(float(r[2]) > 0 for r in rows), out
    assert any(r[0].startswith("GemmQOperator gu Q4_K") for r in rows) and any("Attn" in r[0] for r in rows), out


@pytest.mark.slow
def test_probe_checksums(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """``--checksums``: the 1B's items repeat, the prompt's logits are the same an item a dispatch, and close to the decode
    steps'; every item of the three traced runs has a line with its output's checksum, the same in all three; one bit of
    an item's output changed (``fault``): the file's first line that differs is that item's."""
    path = llama_gguf("Q4_K_M", "1B")
    require(path)

    def lines(folder: str) -> tuple[str, list[list[str]]]:
        (tmp_path / folder).mkdir()
        probe.main(["--checksums", "-m", path, "-p", "36", "--out-dir", str(tmp_path / folder)])
        text = next((tmp_path / folder).glob("artlite-checksums-*-36.txt")).read_text()
        runs = text.split("\nrun ")[1:]
        return capsys.readouterr().out, [r.split("\nms per item")[0].splitlines()[1:] for r in runs]

    out, runs = lines("good")
    assert "the items' results repeat" in out and ": the same; as prompts run" in out, out
    assert float(out.split(": KL ")[1].split(";")[0]) < 0.05, out
    assert len(runs) == 3 and len(runs[0]) > 20 and runs[0] == runs[1] == runs[2]
    assert all(" -> " in line and "=" in line.split(" -> ")[1] for line in runs[0]), runs[0]

    arguments, item = checksums.Trace._arguments, len(runs[0]) // 2

    def fault(self: checksums.Trace, *args: Any, clear: bool = False) -> str:
        if args[1] == "out" and not clear and len(self.lines) == item:
            _, b, at = self._place(args[0][1][-1])
            b.sync_from_device(64, at)
            b.map()[at] ^= 1
            b.sync_to_device(64, at)
        return arguments(self, *args, clear=clear)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checksums.Trace, "_arguments", fault)
        _, bad = lines("bad")
    assert [a == b for a, b in zip(runs[0], bad[0], strict=True)].index(False) == item
