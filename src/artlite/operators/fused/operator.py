"""``FusedOperator``: a runlist of operators compiled into one ELF and dispatched at once, on named buffers in three
host BOs (input, output, scratch: ``layout``).

Usage::

    fused = FusedOperator(name="silu_gelu", runlist=[(silu, "in", "t"), (gelu, "t", "out")], input_args=["in"],
                          output_args=["out"]).compile()
    fused.get_buffer("in")[:] = x
    fused.sync_inputs()
    fused()
    fused.sync_outputs()
    y = fused.get_buffer("out").copy()

Lifecycle: ``compile()`` (no device) -> ``load()`` (the BOs and the patched control program; implicit at the first
buffer access or dispatch) -> host writes, syncs, dispatches. Every buffer the runlist reads before an operator writes
it must be an input, external, declared ``uninitialized`` or written by the host (``get_buffer``) before the first
dispatch: a forgotten weight upload is an error, not silent zeros.
"""

import bisect
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from ... import _native, txn
from ...elf_parser import ParsedElf
from .elf import FusedElf, ShimBd
from .layout import Runlist, Span, parse_name


class FusedOperator(FusedElf):
    def __init__(self, *, name: str, runlist: Runlist, input_args: Sequence[str], output_args: Sequence[str],
                 buffer_sizes: Mapping[str, int] | None = None, expand_load_pdis: bool = True,
                 external_buffers: Mapping[str, tuple[Any, int]] | None = None,
                 uninitialized: Sequence[str] | None = None):
        """``external_buffers``: scratch buffers in another host BO, name -> (BO, byte offset in it), e.g. the weights
        a model's prefill and decode ELFs share: they need a size, are neither allocated nor synced here (their owner
        does both), and the BDs that address them address that BO. ``uninitialized``: buffers read before any operator
        writes them whose contents do not matter (e.g. an input the kernel ignores in this configuration)."""
        self.input_args, self.output_args = list(input_args), list(output_args)
        self.buffer_sizes = dict(buffer_sizes or {})
        self.external_buffers = dict(external_buffers or {})
        if missing := [n for n in self.external_buffers if n not in self.buffer_sizes]:
            raise ValueError(f"{name}: external buffers need sizes: {missing}")
        super().__init__(name=name, runlist=runlist, inputs=input_args, outputs=output_args, sizes=self.buffer_sizes,
                         external=self.external_buffers, expand_load_pdis=expand_load_pdis)
        self.uninitialized = set(uninitialized or ())
        unknown = self.uninitialized - {parse_name(n)[0] for _, *names in self.runlist for n in names}
        if unknown:
            raise ValueError(f"{name}: uninitialized buffers not in the runlist: {sorted(unknown)}")
        self._host_written: set[str] = set()
        self._checked = False  # (the host writes, at the first dispatch)
        self._views: dict[str, np.ndarray] = {}

    def render_args(self) -> tuple:
        return (*super().render_args(), self.input_args, self.output_args, self.buffer_sizes,
                list(self.external_buffers))

    def _reads_before_writes(self) -> list[str]:
        """Buffers some operator reads before any operator writes them, but the inputs, the external and the
        uninitialized ones: the host must write them."""
        written = set(self.input_args) | set(self.external_buffers) | self.uninitialized
        need: list[str] = []
        for op, *names in self.runlist:
            specs = op.get_arg_spec()
            bases = [parse_name(n)[0] for n in names]
            need += [b for spec, b in zip(specs, bases)
                     if spec.direction == "in" and b not in written and b not in need]
            written.update(b for spec, b in zip(specs, bases) if spec.direction == "out")
        return need

    def _check_host_writes(self) -> None:
        if self._checked:
            return
        if missing := [n for n in self._reads_before_writes() if n not in self._host_written]:
            raise RuntimeError(f"{self.name}: buffers read by the runlist but never written by the host: "
                               f"{missing[:8]}{' ...' if len(missing) > 8 else ''} (write them through get_buffer, "
                               f"or declare them uninitialized)")
        self._checked = True

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load(self, elf: ParsedElf) -> None:
        """The data BOs (PASID-based DMA; the external buffers live in other BOs) and the control program with
        every BD address patched, in an instruction BO."""
        super()._load(elf)
        dev, sizes = self._device, self.layout.space_bytes
        self._ext = []  # (scratch start, end, BO, byte offset in the BO)
        for name, (bo, offset) in self.external_buffers.items():
            s = self.layout.spans[name]
            if s.space != "scratch":
                raise ValueError(f"{self.name}: external buffer {name} must be a scratch buffer")
            if offset + s.nbytes > bo.size:  # (the NPU would read and write past the BO)
                raise ValueError(f"{self.name}: external buffer {name} of {s.nbytes} bytes at {offset} in a BO of {bo.size}")
            self._ext.append((s.offset, s.offset + s.nbytes, bo, offset))
        scratch = min((e[0] for e in self._ext), default=sizes["scratch"])
        # (together: one XRT buffer of their size, ``OverlayDevice.alloc_all``)
        self._in_bo, self._out_bo, self._scratch_bo = dev.alloc_host_buffers(
            [max(n, 2) for n in (sizes["input"], sizes["output"], scratch)])
        code, self._bds = self._control_program(
            elf, lambda bd: txn.device_address(*self._bo_at(bd.space, bd.start), self._ctx))
        self._code = np.array(code, copy=True)  # (the patched control program: `repoint` rewrites its BDs' words)
        self._insts_bo = dev.alloc_insts_buffer(self._code.nbytes)
        np.copyto(self._insts_bo.map(), self._code.view(np.uint8))
        self._insts_bo.sync_to_device()
        # (the BOs a dispatch uses, for the drivers that pin a command's BOs for the job)
        self._dispatch_bufs = [self._in_bo, self._out_bo, self._scratch_bo, *self._pdis.values()]
        for *_, bo, _ in self._ext:
            if all(bo is not b for b in self._dispatch_bufs):
                self._dispatch_bufs.append(bo)

    def repoint(self, name: str, bo: Any, offset: int) -> None:
        """Re-address an external buffer's transfers: ``name`` now lies at byte ``offset`` of ``bo``. Only the control
        program's BDs' address words change (the buffer's bytes are not copied), so a model whose layers hold the
        weights of one BO switches a layer for the price of its BDs (a few hundred bytes and their cache lines).

        The BD's device address is a 48-bit value: word 1 the low 32 bits (word aligned), word 2 its bits 47:32 in the
        low half (``elf_parser.patch_control_code``)."""
        self.load()
        span = self.layout.spans[name]
        if name not in self.external_buffers:
            raise ValueError(f"{self.name}: {name} is not an external buffer")
        if offset + span.nbytes > bo.size:
            raise ValueError(f"{self.name}: {name} of {span.nbytes} bytes at {offset} in a BO of {bo.size}")
        self.external_buffers[name] = (bo, offset)
        code, lines = self._code, set()
        for bd in self._bds:
            if bd.space != span.space or not span.offset <= bd.start < span.offset + span.nbytes:
                continue
            addr = txn.device_address(bo, offset + bd.start - span.offset, self._ctx)
            i = bd.offset // 4
            hi = int(code[i + 2])
            code[i + 1] = addr & 0xFFFFFFFC
            code[i + 2] = (hi & 0xFFFF0000) | ((addr >> 32) & 0xFFFF)
            lines.update((bd.offset // 64 * 64, (bd.offset + 12) // 64 * 64))  # (a BD's address words may straddle lines)
        view = self._insts_bo.map().view(np.uint8)
        for line in lines:  # (the words' cache lines, patched in place: the BDs are 32 bytes, one line each)
            view[line:line + 64] = code.view(np.uint8)[line:line + 64]
        self._insts_bo.sync_lines(np.asarray(sorted(lines), np.int64))

    def _bo_at(self, space: str, offset: int) -> tuple[Any, int]:
        """(BO, byte offset in it) of a byte of a space."""
        if space == "scratch":
            for start, end, bo, boff in self._ext:
                if start <= offset < end:
                    return bo, boff + offset - start
        return {"input": self._in_bo, "output": self._out_bo, "scratch": self._scratch_bo}[space], offset

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def span(self, name: str) -> Span:
        """Where a buffer (or ``"NAME[a:b]"``) lies: its space, byte offset and size."""
        return self.layout.span(name)

    def buffer_bo(self, name: str) -> tuple[Any, int]:
        """(host BO, byte offset) of a buffer, e.g. for another ELF's ``external_buffers``."""
        self.load()
        return self._bo_at(*self.span(name)[:2])

    def get_buffer(self, name: str) -> np.ndarray:
        """A bf16 view (``ml_dtypes.bfloat16``) of a buffer in its host BO (writes reach the device at the next sync). Counts as a host write
        of the buffer."""
        self.load()
        self._host_written.add(parse_name(name)[0])
        if name not in self._views:
            s = self.span(name)
            bo, offset = self._bo_at(s.space, s.offset)
            view = np.frombuffer(bo.map(), np.uint8, s.nbytes, offset)
            self._views[name] = view.view(bfloat16)
        return self._views[name]

    def sync_inputs(self) -> None:
        """Flush the input and scratch BOs to the device (and the host's buffers in the output BO:
        ``_sync_outputs_written``)."""
        self.load()
        self._in_bo.sync_to_device()
        self._scratch_bo.sync_to_device()
        self._sync_outputs_written()

    def sync_input_only(self) -> None:
        """Flush the input BO to the device (and what the host wrote of the output BO)."""
        self.load()
        self._in_bo.sync_to_device()
        self._sync_outputs_written()

    def _sync_outputs_written(self) -> None:
        """Flush the output-BO buffers the host accessed (``get_buffer``: an input that is also an output, which lives
        in the output BO): else its host writes may stay in the CPU's caches."""
        for name in self._views:
            s = self.span(name)
            if s.space == "output":
                bo, offset = self._bo_at(s.space, s.offset)
                bo.sync_to_device(s.nbytes, offset)

    def sync_scratch_from_device(self, length: int | None = None, offset: int = 0) -> None:
        """Pull the scratch BO (or ``length`` bytes from ``offset``) from the device."""
        self.load()
        if length is None:
            self._scratch_bo.sync_from_device()
        else:
            self._scratch_bo.sync_from_device(length, offset)

    def sync_outputs(self) -> None:
        """Pull the output BO from the device."""
        self.load()
        self._out_bo.sync_from_device()

    # ------------------------------------------------------------------
    # The control program's shim BDs
    # ------------------------------------------------------------------

    def shim_bds(self) -> list[ShimBd]:
        """The data BDs of the control program, in instruction order."""
        self.load()
        return list(self._bds)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def __call__(self, *, spin_after_s: float | None = None, nap_s: float = 0.0005) -> None:
        """Dispatch the runlist (no syncs; ``set_params`` first for runtime parameters).

        ``spin_after_s``: sleep this long, then busy-poll the completion instead of blocking in the driver. Keeps
        the host core awake (after a blocking wait of several ms the first host work on the result runs several
        times slower); use slightly less than the expected run time."""
        kern = self._kernel()
        self._check_host_writes()
        try:
            if spin_after_s is None:
                kern.dispatch_elf(self._insts_bo, self._dispatch_bufs)
                return
            kern.dispatch_elf_async(self._insts_bo, self._dispatch_bufs)
            if spin_after_s > 0:  # (short naps keep the core in shallow idle states: one long sleep slows the next work)
                end = time.perf_counter() + spin_after_s
                while time.perf_counter() < end and not kern.dispatch_poll():
                    time.sleep(nap_s)
            while not kern.dispatch_poll():
                pass
            kern.dispatch_wait()  # (retires the command; raises DispatchError on a failure)
        except _native.DispatchError as e:
            self._note(e)
            raise

    def _note(self, e: _native.DispatchError) -> None:
        """Add to a DispatchError the runlist entries whose configuration holds the operation the firmware reports (a
        configuration per change of operator: ``fused.design``). Never raises."""
        try:
            ops = txn.op_offsets(self._insts_bo.map().view(np.uint32)[4:])
            i = txn.reported_op(e.health, len(ops))
            if i is None:
                e.add_note(f"{self.name}: {txn.no_op_note(e.health, len(ops))}")
                return
            loads = [k for k, (_, op) in enumerate(ops) if op == txn.OP_LOAD_PDI]
            k = bisect.bisect_right(loads, i) - 1
            starts = [n for n, (op, *_) in enumerate(self.runlist) if n == 0 or op is not self.runlist[n - 1][0]]
            if k < 0:
                where = "before the first configuration"
            elif len(loads) != len(starts):
                where = f"after configuration {k} of {len(loads)}"
            else:
                last = (starts[k + 1] if k + 1 < len(starts) else len(self.runlist)) - 1
                where = (f"configuration {k}: entries {starts[k]}..{last} of the runlist "
                         f"({type(self.runlist[starts[k]][0]).__name__})")
            e.add_note(f"{self.name}: operation {i} of {len(ops)} (txn_op_idx {i}) is {where}")
        except Exception as note_error:  # noqa: BLE001 (the dispatch's error is the one to see)
            e.add_note(f"(no program position: {note_error!r})")

    def run(self, *, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """One shot: write ``inputs`` (by buffer name), sync every data BO (overlapping input and output names
        work; an input's bytes taken as bf16), dispatch, return copies of the outputs by name."""
        self.load()
        for name, tensor in inputs.items():
            self.get_buffer(name)[:] = np.ascontiguousarray(tensor).reshape(-1).view(bfloat16)
        for bo in (self._in_bo, self._out_bo, self._scratch_bo):
            bo.sync_to_device()
        self()
        self._in_bo.sync_from_device()
        self._out_bo.sync_from_device()
        return {name: self.get_buffer(name).copy() for name in self.output_args}
