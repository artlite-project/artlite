"""``artlite-probe --checksums -m FILE``: checksums of what every item of a prompt's prefill reads and writes, for a model
whose prompts go wrong on one machine only. The NPU's results do not depend on its clock, on the pace, the page size or
the backend, so of two machines' files (the same model file, prompt and commit) the first line that differs names the
item that computes something else, or the host step before it.

The prompt (``TEXT``, repeated to the tokens asked for) runs:

- three times with a dispatch per item (``Trace``), each on buffers of zeros where the load left zeros (an item may leave
  parts of its output as they were): at the machine's own pace (``artlite.prefill.pace``), then twice unpaced. The last
  two's lines are the same unless an item's result varies from run to run; the first's, the ones to compare between
  machines, may differ from them in a few buffers that the load and the prompt before both wrote;
- twice as prompts run (many items a dispatch, the next one queued meanwhile): other logits than the traced runs' are a
  fault of items in a row;
- as decode steps, without the prefill (up to ``STEPS`` tokens): how far the prefill's logits are from the decode's.

An item's line: its operator, then per argument the buffer, the byte offset in it and a CRC-32 (``name+offset=crc``;
"->": the outputs). The weights are summed once, per region of the image (``weight_lines``), an item's line has their
offset alone; the control streams are left out: they hold device addresses. A routed MoE layer's host steps
(``moe.prefill.MoEPrefill``) have lines of their own (``host``): the plan, each control stream written again with the
same addresses on every machine (``ADDRESSES``), the weights of the experts it names, where the streams point. The routed
items' gathered inputs and outputs are chunk slots: those with a chunk count, set to zero before the item writes them (it
leaves the rows without a token as they were); of the downs' (Y) the rows that the combine reads, the model's outputs
alone (the last tile's rows past them come from the bytes after the expert's weights, another expert's or a free slot's)."""

from __future__ import annotations

import bisect
import collections
import hashlib
import os
import time
import zlib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from ml_dtypes import bfloat16

from artlite import backend, txn
from artlite.build_dir import DESIGN, KERNEL
from artlite.gguf_model import GGUFFile
from artlite.moe.expert_gemm import ExpertGemmOperator
from artlite.moe.gather import GatherNormOperator
from artlite.moe.prefill import MoEPrefill
from artlite.operators.design import COLS
from artlite.prefill import pace as pacing

if TYPE_CHECKING:
    from artlite.decode.image import Region
    from artlite.moe.gather import CombineOperator
    from artlite.moe.plan import Plan
    from artlite.moe.slot_rot import SlotRotOperator
    from artlite.operators.base import ArgSpec
    from artlite.operators.fused.elf import FusedElf
    from artlite.operators.fused.program import Item
    from artlite.overlay import OverlayDevice
    from artlite.prefill.chunks import ChunkPrefill

    from ..npu_model import NpuModel

TEXT = "Explain what an NVMe SSD is in two simple sentences. "
STEPS = 128
ADDRESSES = ("x", "xp", "slab", "a", "c", "y", "h")  # the operators' ``streams`` arguments that are device addresses
THREADS = 8
PIECE = 4 << 20  # bytes a thread sums at once


def _crc(*arrays: np.ndarray) -> str:
    """The CRC-32 of arrays in a row."""
    crc = 0
    for a in arrays:
        crc = zlib.crc32(np.ascontiguousarray(a).view(np.uint8), crc)
    return f"{crc:08x}"


class Trace:
    """While entered, the prefill's programs run with a dispatch per item: ``lines`` gets a line per item and per routed
    layer's host step (module docstring), ``seconds`` an item's time, by its line."""

    def __init__(self, pf: ChunkPrefill):
        self.lib = pf.lib
        self.lines: list[str] = []
        self.seconds: dict[int, float] = {}
        moe = getattr(pf, "moe", None)
        self.moe = moe if isinstance(moe, MoEPrefill) else None
        self._host: list[str | Callable[[], str]] = []  # (a function: a sum of what the hook has ready at its end)
        self._ctx = pf.lib.load()._ctx  # (on XRT: open, its addresses)
        unique = {id(b): (name, b) for name, b in reversed(pf._buffers().items())}
        self._buffers = sorted(((txn.device_address(b, 0, self._ctx), name, b) for name, b in unique.values()),
                               key=lambda x: x[0])
        self._starts = [a for a, _, _ in self._buffers]

    def __enter__(self) -> Self:
        self._pool = ThreadPoolExecutor(THREADS)
        self.lib.run = self._run  # (the instance's: the class's is ``_run``'s)
        if self.moe is not None:
            self.moe._streams = self._streams
        return self

    def __exit__(self, *exc: object) -> None:
        del self.lib.run
        if self.moe is not None:
            del self.moe._streams
        self._pool.shutdown()

    def _place(self, address: int) -> tuple[str, Any, int]:
        """(name, buffer, byte offset) of a device address."""
        start, name, b = self._buffers[bisect.bisect_right(self._starts, address) - 1]
        assert address - start < b.size, f"no buffer at {address:#x}"
        return name, b, address - start

    def _bytes(self, address: int, nbytes: int) -> np.ndarray:
        """The bytes at a device address, as the NPU left them."""
        _, b, at = self._place(address)
        b.sync_from_device(nbytes, at)
        return b.map()[at:at + nbytes]

    def _sum(self, address: int, ranges: Sequence[tuple[int, int]]) -> str:
        """``name+offset=crc`` of (offset, bytes) ranges from a device address on: the CRC-32 of their pieces' (``PIECE``;
        up to the buffer's end)."""
        name, b, start = self._place(address)
        if name == "W":
            return f"{name}+{start}"
        ranges = [(off, min(n, b.size - start - off)) for off, n in ranges]
        pieces = [(address + off + i, min(PIECE, n - i)) for off, n in ranges for i in range(0, n, PIECE)]
        sums = self._pool.map(lambda p: zlib.crc32(self._bytes(*p)), pieces)
        return f"{name}+{start}={_crc(np.fromiter(sums, np.uint32))}"

    def _slots(self, op: Any, spec: ArgSpec) -> list[tuple[int, int]] | None:
        """(byte offset, bytes) of the chunk slots with a chunk in a routed item's argument; None: another argument."""
        if self.moe is None or not (isinstance(op, ExpertGemmOperator) or
                                    isinstance(op, GatherNormOperator) and spec.direction == "out"):
            return None
        n = spec.nbytes // (COLS * op.cap)
        return [((c * op.cap + k) * n, n) for c, count in enumerate(self.moe._routed[2].counts) for k in range(count)]

    def _rows(self, op: ExpertGemmOperator, address: int, slot: int) -> str:
        """``name+offset=crc`` of a routed down's output Y, chunk slots of ``slot`` bytes: the rows that the plan has."""
        assert self.moe is not None
        name, _, start = self._place(address)
        chunk, row = np.divmod(np.unique(self.moe._routed[2].pos), self.moe.chunk)

        def rows(k: int) -> int:
            y = self._bytes(address + k * slot, slot)
            y = op.y_rows(y if op.c_blocks else y.view(bfloat16))[row[chunk == k], :self.moe.H]
            return zlib.crc32(np.ascontiguousarray(y).view(np.uint8))

        return f"{name}+{start}={_crc(np.fromiter(self._pool.map(rows, np.unique(chunk).tolist()), np.uint32))}"

    def _arguments(self, item: Item, direction: str, *, clear: bool = False) -> str:
        """The checksums of an item's inputs or outputs; clear: its chunk slots set to zero instead (of an expert gate /
        up's, the columns that it writes: ``MoEPrefill.static``)."""
        block, addresses = item
        op = self._operator(block)
        control = hasattr(op, "cb_words")  # (its first argument: the control streams)
        out, k = [], 0
        for i, spec in enumerate(op.arg_specs):
            at, k = addresses[k:k + spec.heads], k + spec.heads
            if spec.direction != direction or (control and i == 0):
                continue
            slots = self._slots(op, spec)
            if clear:
                for off, n in slots or ():
                    _, b, start = self._place(at[0] + off)
                    view = b.map()[start:start + n]
                    if self.moe is not None and isinstance(op, ExpertGemmOperator) and op.kind == "gu":
                        view = view.reshape(-1, self.moe.F // 8, 72)[:, :self.moe.h_cols // 8]  # (8 tokens' panels)
                    view[...] = 0
                    b.sync_to_device(n, start)
                continue
            if direction == "out" and isinstance(op, ExpertGemmOperator) and op.kind == "down" and slots:
                out.append(self._rows(op, at[0], slots[0][1]))
                continue
            parts = slots or [(0, spec.nbytes - (spec.heads - 1) * spec.pitch)]  # (a head's)
            out += [self._sum(a, parts) for a in at]
        return " ".join(out)

    def _operator(self, block: int) -> Any:
        return self.lib.runlist[self.lib._asm.blocks[block].entry][0]

    def _streams(self, name: str, op: GatherNormOperator | ExpertGemmOperator | CombineOperator | SlotRotOperator,
                 work: Plan | np.ndarray, *, dev: OverlayDevice, lib: FusedElf, **kw: int | np.ndarray | None) -> None:
        """(``MoEPrefill._streams``, and the host's checksums)"""
        moe = self.moe
        assert moe is not None
        type(moe)._streams(moe, name, op, work, dev=dev, lib=lib, **kw)
        if isinstance(op, GatherNormOperator):
            self._host.append(f"plan={self._plan(work)}")
        out = np.zeros((COLS, op.cb_words), np.uint32)
        fixed: dict[str, Any] = {k: (i + 1) << 36 for i, k in enumerate(ADDRESSES) if k in kw}
        op.streams(work, out=out, at=0, **kw | fixed | ({"runs": None} if "runs" in kw else {}))
        self._host.append(f"{name}={_crc(out)}")
        if isinstance(op, ExpertGemmOperator):
            self._host.append(self._experts(op, work, **kw))

    @staticmethod
    def _plan(plan: Plan) -> str:
        chunks = [(a[c, :n]) for a in (plan.experts, plan.sizes, plan.rows) for c, n in enumerate(plan.counts)]
        return _crc(plan.counts, plan.shared, *chunks, plan.pos)

    def _experts(self, op: ExpertGemmOperator, plan: Plan, *, slab: int, half_bytes: int, runs: np.ndarray | None,
                 **_: object) -> Callable[[], str]:
        """The plan's experts' weights at the addresses the streams have them, to be summed once the hook has returned: an
        expert pool packs them meanwhile (``ExpertPool.ready``)."""
        assert self.moe is not None
        region = self.moe.img.region(self.moe._routed[0], "exp_gu" if op.kind == "gu" else "exp_down")
        experts = np.unique(np.concatenate([plan.experts[c, :n] for c, n in enumerate(plan.counts)]))
        at = [slab + (int(runs[e]) if runs is not None else int(e) * 2 * half_bytes) for e in experts]
        halves = [a + half * half_bytes for a in at for half in range(2)]

        def line() -> str:
            assert self._pool is not None
            sums = self._pool.map(lambda a: zlib.crc32(self._bytes(a, region.col_bytes)), halves)
            return f"experts={_crc(np.fromiter(sums, np.uint32))}"

        return line

    def _run(self, items: Sequence[Item], *, splits: Iterable[int] = (), bufs: Sequence[Any],
             hooks: Mapping[int, Callable[[], None]] | None = None, synced: Collection[int] = (),
             guest: object = None) -> int:
        """(``Library.run``'s arguments: its own hooks run before the item they start, as there)"""
        read, start = "", 0.0

        def before(i: int) -> None:
            nonlocal read, start
            if i:
                self.seconds[len(self.lines)] = time.perf_counter() - start
                self.lines.append(f"{i - 1} {type(self._operator(items[i - 1][0])).__name__} {read} -> "
                                  f"{self._arguments(items[i - 1], 'out')}")
            if hooks and i in hooks:
                hooks[i]()
                if self._host and self.moe is not None:
                    host = " ".join(x if isinstance(x, str) else x() for x in self._host)
                    self.lines.append(f"host layer {self.moe._routed[0]} {host}")
                    self._host.clear()
            if i < len(items):
                read = self._arguments(items[i], "in")
                self._arguments(items[i], "out", clear=True)
            start = time.perf_counter()

        every = range(len(items))
        n = type(self.lib).run(self.lib, items, splits=every, bufs=bufs, synced=every,
                               hooks={i: lambda i=i: before(i) for i in every})
        before(len(items))
        return n


def file_lines(path: str) -> list[str]:
    """The model file: per file of it its size and the SHA-256 of all before its tensors' data (the metadata, the
    tensors' names, types and shapes); the tensors by type."""
    gguf = GGUFFile(path)
    first: dict[int, int] = {}
    for name in gguf.tensor_info:
        shard, at = gguf.location(name)
        first[shard] = min(at, first.get(shard, at))
    types = collections.Counter(t for _, t, _, _ in gguf.tensor_info.values())
    out = []
    for i, (p, data) in enumerate(gguf.files):
        header = hashlib.sha256(data[:first.get(i, 0)]).hexdigest()
        out.append(f"file {os.path.basename(p)}: {len(data)} bytes, header {header[:16]}")
    return [*out, "tensors: " + ", ".join(f"{n} {t}" for t, n in types.most_common())]


def build_lines(pf: ChunkPrefill) -> list[str]:
    """The prefill's build: SHA-256 of its files (the kernels' source without what differs by platform: the separators
    in its comments' paths, line ends)."""
    build = pf.lib.build
    assert build is not None, "a compiled prefill"
    out = [f"build {build.name}, backend {backend.NAME}"]

    def read(path: str) -> tuple[str, bytes]:  # (the name alone: a path may have the user's)
        with open(path, "rb") as f:
            return os.path.basename(path), f.read()

    with build.files(DESIGN, KERNEL) as temps:
        files = [read(path) for path in (temps.design, temps.source, temps.object)]
    files += [(name, build.read(name)) for name in build.outputs]
    for name, data in files:
        if name.endswith((".json", ".cc")):
            data = data.replace(b"\r\n", b"\n")
        if name.endswith(".cc"):
            data = data.replace(b"\\", b"/")
        out.append(f"  {name} {len(data)} {hashlib.sha256(data).hexdigest()[:16]}")
    return out


def weight_lines(pf: ChunkPrefill) -> list[str]:
    """The CRC-32 of each region of the weight image, as the NPU reads it (a layer's experts: the traces' ``host`` lines)."""
    w = pf._buffers()["W"]

    def line(r: Region) -> str:
        crc = 0
        for c in range(r.cols):
            at = r.offset + c * r.col_stride
            w.sync_from_device(r.col_bytes, at)
            crc = zlib.crc32(w.map()[at:at + r.col_bytes], crc)
        return f"layer {r.layer} {r.name} W+{r.offset}={crc:08x}"

    with ThreadPoolExecutor(THREADS) as pool:
        return ["weights", *pool.map(line, pf.img.regions)]


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64) - x.max()
    return x - np.log(np.exp(x).sum())


def run(path: str, *, tokens: int, moe_slots: int | None = None) -> tuple[list[str], list[str]]:
    """(the lines that sum the check up, the file's other lines: the weights', the traced runs', the items' times)"""
    from .. import open_model

    model = open_model(path, spec_type="none", **({} if moe_slots is None else {"moe_slots": moe_slots}))
    npu: NpuModel = model.load(capacity=max(4096, 2 * tokens))
    pf = npu.prefill
    if pf is None:
        raise SystemExit(f"artlite-probe --checksums: {os.path.basename(path)} has no chunk prefill")
    blank = []  # (the buffers that the load leaves all zero; the host tracks what it wrote into the others)
    for name, b in pf._buffers().items():
        if name != "W":
            b.sync_from_device(b.size, 0)
            blank += [b] if not b.map().any() else []
    text = model.encode(TEXT)
    ids = (text * -(-tokens // len(text)))[:tokens]
    word = pf.pace_ready()

    def logits() -> tuple[np.ndarray, float]:
        npu.reset()
        t = time.perf_counter()
        out = np.array(npu.prompt(ids, logits=True), np.float32).reshape(-1)
        return out, time.perf_counter() - t

    traces, outs = [], []
    for pace in (word, 0, 0):
        pf.pace = pace
        for b in blank:
            b.map()[:] = 0
            b.sync_to_device(b.size, 0)
        with Trace(pf) as trace:
            outs.append(logits()[0])
        traces.append(trace)
    pf.pace = word
    runs = [logits() for _ in range(2)]
    crcs = [_crc(x) for x in outs + [x for x, _ in runs]]
    lines = [t.lines for t in traces]

    def title(line: str) -> str:
        return " ".join(line.split(" ", 3)[:3 if line.startswith("host") else 2])

    paces = pacing.describe(word) or "none"
    head = [*file_lines(path), *build_lines(pf),
            f"{len(ids)} tokens, {len(lines[0])} items and host steps; paces: {paces}"]
    varying = [title(x[0]) for x in zip(*lines[1:], strict=True) if len(set(x)) > 1]
    head.append("the items' results repeat" if not varying else
                f"{len(varying)} items' results VARY from run to run, the first: {varying[0]}")
    slowest = max(((s, title(t.lines[i])) for t in traces for i, s in t.seconds.items()), key=lambda x: x[0])
    head.append(f"the longest item: {slowest[1]}, {slowest[0] * 1e3:.1f} ms")
    same = all(np.array_equal(x, outs[0]) for x in [*outs[1:], *(x for x, _ in runs)])
    head.append(f"logits (an item a dispatch, the same unpaced twice, as prompts run twice): {' '.join(crcs)}: "
                f"{'the same' if same else 'DIFFERENT'}; as prompts run: "
                f"{', '.join(f'{t * 1e3:.0f}' for _, t in runs)} ms")
    if len(ids) <= STEPS:
        npu.prefill = None
        try:
            steps, _ = logits()
        finally:
            npu.prefill = pf
        p, q = _log_softmax(steps), _log_softmax(runs[0][0])
        top = [", ".join(repr(model.tokenizer.decode_bytes([int(i)]).decode("utf-8", "replace"))
                         for i in np.argsort(-x)[:3]) for x in (p, q)]
        head.append(f"the prefill's logits against the decode steps': KL {float((np.exp(p) * (p - q)).sum()):.4f}; the "
                    f"first three tokens: {top[1]} against {top[0]}")
    names = (f"run 1 (paces: {paces})", "run 2 (unpaced)", "run 3 (unpaced)")
    times = [f"{title(lines[0][i])} {' '.join(f'{t.seconds[i] * 1e3:.2f}' for t in traces)}" for i in traces[0].seconds]
    return head, [*weight_lines(pf), *(line for name, t in zip(names, traces, strict=True) for line in (name, *t.lines)),
                  "ms per item, runs 1 to 3", *times]
