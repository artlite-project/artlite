"""Tests for FusedOperator: compile and dispatch multiple ops as one ELF."""

import os
import re
import time

import numpy as np
import pytest
import torch
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import Kernel, ObjectFifo, Program, Runtime, ScratchpadParameter, TaskGroup, Worker, sync_parameters
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

import artlite
from artlite import backend
from artlite.operators import FusedOperator
from artlite.operators.base import ArgSpec, ArtcOperator
from artlite.operators.fused import Library
from artlite.operators.templating import JINJA_ENV

from ..common import to_numpy, to_torch
from ..numerics import verify_close
from .elementwise import SiluOperator, StreamOperator

_ADD_SRC = JINJA_ENV.from_string("""
extern "C"
void {{ name }}(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict c) {
    event0();
    aie::set_rounding(aie::rounding_mode::conv_even);
    auto ones = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
    for (int i = 0; i < {{ ts }} / 32; i++) {
        aie::accum<accfloat, 32> acc;
        acc.from_vector(aie::load_v<32>(a), 0);
        aie::store_v(c, aie::mac(acc, ones, aie::load_v<32>(b)).template to_vector<bfloat16>());
        a += 32; b += 32; c += 32;
    }
    event1();
}
""")


class AddOperator(StreamOperator):
    """c = a + b on 1-D bf16 vectors (a two-input op for the runlist tests)."""

    def __init__(self, *, size: int):
        super().__init__(size=size, num_columns=1, tile_size=None, dtypes_in=(bfloat16, bfloat16),
                         dtypes_out=(bfloat16,))

    @property
    def kernel_name(self) -> str:
        return f"test_add_bf16_{self.tile}"

    def get_kernel_src(self) -> str:
        return _ADD_SRC.render(name=self.kernel_name, ts=self.tile)


class TestFusedOperator:
    """Basic fused operator tests using simple element-wise ops."""

    def test_silu_add(self):
        """Fuse silu + add:  out = silu(in) + in."""
        SIZE = 1024
        silu = SiluOperator(size=SIZE)
        add = AddOperator(size=SIZE)

        fused = FusedOperator(
            name="test_silu_add",
            runlist=[
                (silu, "in", "scratch"),  # scratch = silu(in)
                (add, "in", "scratch", "out"),  # out = in + scratch
            ],
            input_args=["in"],
            output_args=["out"],
        )
        fused.compile()

        torch.manual_seed(42)
        inp = torch.randn(SIZE, dtype=torch.bfloat16)

        ref_silu = torch.nn.functional.silu(inp)
        ref = inp + ref_silu

        result = fused.run(inputs={"in": to_numpy(inp)})
        verify_close(result["out"], ref, rel_tol=0.04, abs_tol=1e-6, label="silu_add")

        # manual buffer access on the same ELF: write inputs, call, read outputs
        inp2 = torch.randn(SIZE, dtype=torch.bfloat16)
        fused.get_buffer("in")[:] = to_numpy(inp2)
        fused.sync_inputs()
        fused()
        fused.sync_outputs()
        verify_close(to_torch(fused.get_buffer("out").copy()), inp2 + torch.nn.functional.silu(inp2),
                     rel_tol=0.04, abs_tol=1e-6, label="get_buffer")


_SHIFT_SRC = JINJA_ENV.from_string("""
extern "C"
void {{ name }}(bfloat16 *__restrict a, bfloat16 *__restrict c) {
    al::copy<{{ n }}, 32>(c, a);
}
""")


class ShiftOperator(ArtcOperator):
    """out = x[s : s + n] with s the scratchpad parameter ``t_shift`` (bf16 elements; x holds 2 n): an operator that
    reads a runtime parameter."""

    PARAM = "t_shift"

    def __init__(self, *, n: int):
        self.n = n
        super().__init__()

    def get_kernel_src(self) -> str:
        return _SHIFT_SRC.render(name=f"test_shift_{self.n}", n=self.n)

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (2 * self.n,), bfloat16), ArgSpec("out", (self.n,), bfloat16)]

    def get_mlir_artifact(self) -> Module:
        n = self.n
        ty = np.ndarray[(n,), np.dtype[bfloat16]]
        k = Kernel(f"test_shift_{n}", "kernel.o", [ty, ty])
        i_f, o_f = ObjectFifo(ty, name="sh_i"), ObjectFifo(ty, name="sh_o")
        shift = ScratchpadParameter(self.PARAM, np.int32)

        def core(i_h, o_h, kern):
            a, c = i_h.acquire(1), o_h.acquire(1)
            kern(a, c)
            o_h.release(1)
            i_h.release(1)

        def seq(x, out, ih, oh):
            sync_parameters()
            tg = TaskGroup()
            ih.fill(x, TensorAccessPattern((2 * n,), 0, [1, 1, 1, n], [0, 0, 0, 1]), offset_parameter=shift, group=tg)
            oh.drain(out, TensorAccessPattern((n,), 0, [1, 1, 1, n], [0, 0, 0, 1]), group=tg, wait=True)
            tg.finish()

        w = Worker(core, [i_f.cons(), o_f.prod(), k], tile=Tile(0, 2))
        rt = Runtime(seq, [np.ndarray[(2 * n,), np.dtype[bfloat16]], ty, i_f.prod(tile=Tile(0, 0)),
                           o_f.cons(tile=Tile(0, 0))])
        return Program(NPU2(), rt, workers=[w]).resolve_program()


def test_library_program():
    """A program assembled from a library ELF's blocks (``Library``): 4 items of 2 entries in 3 dispatches of one
    context, the arguments bound per item; a parameter written once is read in the first and the second piece."""
    from artlite.txn import device_address

    n = 1024
    shift, add = ShiftOperator(n=n), AddOperator(size=n)
    lib = Library("t_library", [shift, add]).compile().load()  # (on XRT, buffer addresses need a context first)
    dev = artlite.Device()
    x = torch.randn(2 * n).bfloat16()
    bx = artlite.from_numpy(to_numpy(x), dev)
    t, u, v, out = (artlite.empty((n,), dtype=bfloat16, device=dev) for _ in range(4))
    a = {k: device_address(b, 0, lib._ctx) for k, b in {"x": bx, "t": t, "u": u, "v": v, "out": out}.items()}
    items = [(0, [a["x"], a["t"]]), (1, [a["t"], a["t"], a["u"]]), (0, [a["x"], a["v"]]), (1, [a["u"], a["v"], a["out"]])]
    lib.set_params({ShiftOperator.PARAM: 128})
    assert lib.run(items, splits=[1, 3], bufs=[b._raw for b in (bx, t, u, v, out)]) == 3
    out.sync_from_device()
    want = (3 * x[128:128 + n].float()).bfloat16()  # (2 x[s : s + n] + x[s : s + n])
    torch.testing.assert_close(to_torch(out.numpy()).float(), want.float(), rtol=1e-2, atol=1e-2)


def test_library_odd_entries():
    """A library of an odd number of entries, whose sequence aiecc ends with one more PDI load (``program._cut``)."""
    n = 1024
    ops = [ShiftOperator(n=n), AddOperator(size=n), AddOperator(size=2 * n)]
    lib = Library("t_library_odd", ops).compile().load()
    assert len(lib._asm.blocks) == len(ops)


def test_library_program_packets(monkeypatch):
    """The program of ``test_library_program`` with every configuration's program memory by control packets (the
    loader of ``ctrlpkt``) gives the outputs of the one with blockwrites."""
    from artlite.operators.fused import ctrlpkt
    from artlite.txn import device_address

    n = 1024
    shift, add = ShiftOperator(n=n), AddOperator(size=n)
    dev = artlite.Device()
    x = torch.randn(2 * n).bfloat16()
    outs = []
    for packets in (False, True):
        monkeypatch.setattr(ctrlpkt, "PACKETS", packets)
        monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
        lib = Library("t_library", [shift, add]).compile()
        lib.load()
        assert all(bool(blk.packets) == packets for blk in lib._asm.blocks)
        bx = artlite.from_numpy(to_numpy(x), dev)
        t, u, v, out = (artlite.empty((n,), dtype=bfloat16, device=dev) for _ in range(4))
        a = {k: device_address(b, 0, lib._ctx) for k, b in {"x": bx, "t": t, "u": u, "v": v, "out": out}.items()}
        items = [(0, [a["x"], a["t"]]), (1, [a["t"], a["t"], a["u"]]), (0, [a["x"], a["v"]]),
                 (1, [a["u"], a["v"], a["out"]])]
        lib.set_params({ShiftOperator.PARAM: 64})
        lib.run(items, bufs=[b._raw for b in (bx, t, u, v, out)])
        out.sync_from_device()
        outs.append(to_torch(out.numpy()).clone())
    assert torch.equal(outs[0], outs[1])
    torch.testing.assert_close(outs[1].float(), (3 * x[64:64 + n].float()).bfloat16().float(), rtol=1e-2, atol=1e-2)


def test_library_data_packets(monkeypatch):
    """A design with a static table in data memory (SiLU's gather table) alternating with another: with packets the
    table travels in them (no data-memory blockwrite left in its configuration but the marker's), and the outputs
    are the blockwrites' bit for bit."""
    from artlite import txn
    from artlite.operators.fused import ctrlpkt
    from artlite.txn import device_address

    n = 1024
    silu, add = SiluOperator(size=n), AddOperator(size=n)
    dev = artlite.Device()
    x = torch.randn(n).bfloat16()
    outs = []
    for packets in (False, True):
        monkeypatch.setattr(ctrlpkt, "PACKETS", packets)
        monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
        lib = Library("t_library_dm", [silu, add]).compile()
        lib.load()
        cfg = lib._asm.blocks[0].config[4:]
        dm = [hex(int(cfg[p + 2])) for p, op in txn.op_offsets(cfg)  # (core data-memory blockwrites)
              if op == txn.OP_BLOCKWRITE and (cfg[p + 2] >> 20) & 0x1F >= 2 and cfg[p + 2] & 0xFFFFF < 0x10000]
        assert bool(dm) != packets, dm
        bx = artlite.from_numpy(to_numpy(x), dev)
        t, out = (artlite.empty((n,), dtype=bfloat16, device=dev) for _ in range(2))
        a = {k: device_address(b, 0, lib._ctx) for k, b in {"x": bx, "t": t, "out": out}.items()}
        items = [(0, [a["x"], a["t"]]), (1, [a["t"], a["x"], a["out"]]), (0, [a["out"], a["t"]]),
                 (1, [a["t"], a["x"], a["out"]])]
        lib.run(items, bufs=[b._raw for b in (bx, t, out)])
        out.sync_from_device()
        outs.append(to_torch(out.numpy()).clone())
    assert torch.equal(outs[0], outs[1])
    s = torch.nn.functional.silu
    torch.testing.assert_close(outs[1].float(), s(s(x.float()) + x.float()) + x.float(), rtol=5e-2, atol=5e-2)


class AxpyOperator(AddOperator):
    """c = a + s b, s a compile-time constant: designs of different s differ only in program memory."""

    def __init__(self, *, size: int, s: float):
        self.s = s
        super().__init__(size=size)

    @property
    def kernel_name(self) -> str:
        return f"test_axpy_bf16_{self.tile}_{int(self.s)}"

    def get_kernel_src(self) -> str:
        return _ADD_SRC.render(name=self.kernel_name, ts=self.tile).replace("(bfloat16)1.0f", f"(bfloat16){self.s}f")


def test_library_program_memory_variants(monkeypatch):
    """Two entries whose configurations differ only in program memory, with it by control packets (the rest of their
    configurations then identical): each item runs its own entry's program."""
    from artlite.operators.fused import ctrlpkt
    from artlite.txn import device_address

    n = 1024
    monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
    lib = Library("t_library_pm", [AxpyOperator(size=n, s=2.0), AxpyOperator(size=n, s=3.0)]).compile()
    lib.load()
    b0, b1 = lib._asm.blocks

    def bare(blk: object) -> np.ndarray:  # (its configuration without its packets' buffer addresses)
        c = blk.config.copy()
        for w, _ in blk.packets:
            c[w:w + 2] = 0
        return c[4:]

    assert b0.packets and np.array_equal(bare(b0), bare(b1)) and b0.design != b1.design
    dev = artlite.Device()
    x, y = torch.randn(n).bfloat16(), torch.randn(n).bfloat16()
    bx, by = artlite.from_numpy(to_numpy(x), dev), artlite.from_numpy(to_numpy(y), dev)
    t, u = (artlite.empty((n,), dtype=bfloat16, device=dev) for _ in range(2))
    a = {k: device_address(b, 0, lib._ctx) for k, b in {"x": bx, "y": by, "t": t, "u": u}.items()}
    lib.run([(0, [a["x"], a["y"], a["t"]]), (1, [a["x"], a["y"], a["u"]])], bufs=[b._raw for b in (bx, by, t, u)])
    for s, out in ((2, t), (3, u)):
        out.sync_from_device()
        torch.testing.assert_close(to_torch(out.numpy()).float(), (x.float() + s * y.float()).bfloat16().float(), rtol=1e-2,
                                   atol=1e-2)


_DOUBLE_SRC = JINJA_ENV.from_string("""
extern "C"
void {{ name }}(bfloat16 *__restrict a, bfloat16 *__restrict c) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    auto ones = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
    for (int i = 0; i < {{ n }} / 32; i++) {
        aie::accum<accfloat, 32> acc;
        acc.from_vector(aie::load_v<32>(a), 0);
        aie::store_v(c, aie::mac(acc, ones, aie::load_v<32>(a)).template to_vector<bfloat16>());
        a += 32; c += 32;
    }
}
""")


class ChainOperator(ArtcOperator):
    """out = 4 x by two cores on neighbouring tiles, each doubling, the first's output in shared memory (no DMA): the
    second core acquires its neighbour's locks. ``objects``: a run's objects of ``n`` elements (one array design for any
    number)."""

    def __init__(self, *, n: int, objects: int = 1):
        self.n, self.size = n, objects * n
        super().__init__()

    def get_kernel_src(self) -> str:
        return _DOUBLE_SRC.render(name=f"test_double_{self.n}", n=self.n)

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.size,), bfloat16), ArgSpec("out", (self.size,), bfloat16)]

    def get_mlir_artifact(self) -> Module:
        ty, arg = (np.ndarray[(k,), np.dtype[bfloat16]] for k in (self.n, self.size))
        k = Kernel(f"test_double_{self.n}", "kernel.o", [ty, ty])
        i_f, ab, o_f = ObjectFifo(ty, name="ch_i"), ObjectFifo(ty, name="ch_ab"), ObjectFifo(ty, name="ch_o")

        def core(i_h, o_h, kern):
            a, c = i_h.acquire(1), o_h.acquire(1)
            kern(a, c)
            o_h.release(1)
            i_h.release(1)

        def seq(x, out, ih, oh):
            tg = TaskGroup()
            ih.fill(x, TensorAccessPattern((self.size,), 0, [1, 1, 1, self.size], [0, 0, 0, 1]), group=tg)
            oh.drain(out, TensorAccessPattern((self.size,), 0, [1, 1, 1, self.size], [0, 0, 0, 1]), group=tg, wait=True)
            tg.finish()

        workers = [Worker(core, [i_f.cons(), ab.prod(), k], tile=Tile(0, 2)),
                   Worker(core, [ab.cons(), o_f.prod(), k], tile=Tile(0, 3))]
        rt = Runtime(seq, [arg, arg, i_f.prod(tile=Tile(0, 0)), o_f.cons(tile=Tile(0, 0))])
        return Program(NPU2(), rt, workers=workers).resolve_program()


def test_library_without_reset(monkeypatch):
    """Configurations without the array reset (``program.Quiet``): a design whose second core waits on its neighbour's
    lock when it ends (``neighbour_locks.census`` finds it; the next configuration flushes it) alternating with another, in one
    piece: every configuration but the first without the reset, the outputs the reset path's bit for bit."""
    from artlite.operators.fused import ctrlpkt
    from artlite.operators.fused import library as fused_library
    from artlite.txn import device_address

    n = 1024
    monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
    lib = Library("t_library_reuse", [ChainOperator(n=n), AddOperator(size=n)]).compile()
    lib.load()
    asm = lib._asm
    assert asm.reuse and asm._neighbours[0][1], "the chain's second core acquires its neighbour's lock"
    dev = artlite.Device()
    x = torch.randn(n).bfloat16()
    bx = artlite.from_numpy(to_numpy(x), dev)
    t, out = (artlite.empty((n,), dtype=bfloat16, device=dev) for _ in range(2))
    a = {k: device_address(b, 0, lib._ctx) for k, b in {"x": bx, "t": t, "out": out}.items()}
    items = [(0, [a["x"], a["t"]]), (1, [a["t"], a["x"], a["out"]])]
    for _ in range(7):
        items += [(0, [a["out"], a["t"]]), (1, [a["t"], a["x"], a["out"]])]
    outs = []
    for reuse in (False, True):
        asm.reuse = reuse
        lib._cache.clear()
        fused_library._PIECES.held = [None, None]
        parity = asm.parity
        asm.assemble(items)  # (on the host only)
        assert (asm.parity != parity) == reuse  # (1 PDI load with the reset in the 16 configurations, else 16)
        _zero(out)
        lib.run(items, bufs=[b._raw for b in (bx, t, out)])
        out.sync_from_device()
        outs.append(to_torch(out.numpy()).clone())
    assert torch.equal(outs[0], outs[1])
    torch.testing.assert_close(outs[1].float(), _chain_ref(x), rtol=5e-2, atol=5e-2 * float(_chain_ref(x).abs().max()))


def test_library_shared_design_locks(monkeypatch):
    """An entry that shares the array design of an earlier one, before a design on the same tiles and locks, without the
    array reset: the lock its second core waits on when it ends is flushed as after the entry that has the design's
    objects (``neighbour_locks.census``), and no release of the next design is lost."""
    from artlite.operators.fused import ctrlpkt
    from artlite.txn import device_address

    n, rounds = 128, 8
    monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
    lib = Library("t_library_shared", [ChainOperator(n=n), ChainOperator(n=n, objects=2), ChainOperator(n=2 * n)])
    lib.compile().load()
    asm = lib._asm
    assert [b.design for b in asm.blocks] == [0, 0, 2] and asm.reuse
    assert [d.devices for e in range(3) for d in lib.designs(e)] == \
        [("op0_ChainOperator",), ("op0_ChainOperator",), ("op2_ChainOperator",)]  # (a hang report's: ``coredump``)
    dev = artlite.Device()
    x = torch.randn(2 * n * rounds).bfloat16()
    bx = artlite.from_numpy(to_numpy(x), dev)
    t, out = (artlite.empty((2 * n * rounds,), dtype=bfloat16, device=dev) for _ in range(2))
    ax, at, ao = (device_address(b, 0, lib._ctx) for b in (bx, t, out))
    at_round = [4 * n * r for r in range(rounds)]  # (bytes)
    items = [i for o in at_round for i in ((1, [ax + o, at + o]), (2, [at + o, ao + o]))]
    lib.run(items, bufs=[b._raw for b in (bx, t, out)])
    out.sync_from_device()
    assert torch.equal(to_torch(out.numpy()), 16 * x)
    after = [asm._before(e, 2)[0] for e in (0, 1)]
    assert after[0].size and np.array_equal(*after)


def _zero(t: artlite.Tensor) -> None:
    """Clear a tensor on the device (``Tensor.sync_to_device`` flushes once only: stale host lines would come back)."""
    t._raw.map()[:] = 0
    t._raw.sync_to_device()


def _chain_ref(x: torch.Tensor) -> torch.Tensor:
    """The output of the chain / add program of ``test_library_without_reset`` (8 rounds of 4 y + x)."""
    y = x.float()
    for _ in range(8):
        y = 4 * y + x.float()
    return y


def test_library_abort(monkeypatch):
    """A program whose hook raises before its second piece is dispatched (that piece assembled: the assembler's PDI
    parity advanced), then the same program again; again after a piece assembled on the host only: no hang (each
    piece's first configuration resets the array whatever the parity says, though the first piece left a core waiting
    on its neighbour's lock), the outputs a clean run's bit for bit."""
    from artlite.operators.fused import ctrlpkt
    from artlite.txn import device_address

    class Abort(Exception):
        pass

    def abort() -> None:
        raise Abort

    n = 1024
    monkeypatch.setattr(ctrlpkt, "worth", lambda loader: True)
    lib = Library("t_library_reuse", [ChainOperator(n=n), AddOperator(size=n)]).compile()
    lib.load()
    dev = artlite.Device()
    x = torch.randn(n).bfloat16()
    bx = artlite.from_numpy(to_numpy(x), dev)
    t, out = (artlite.empty((n,), dtype=bfloat16, device=dev) for _ in range(2))
    a = {k: device_address(b, 0, lib._ctx) for k, b in {"x": bx, "t": t, "out": out}.items()}
    items = [(0, [a["x"], a["t"]]), (1, [a["t"], a["x"], a["out"]])]
    for _ in range(7):
        items += [(0, [a["out"], a["t"]]), (1, [a["t"], a["x"], a["out"]])]
    bufs = [b._raw for b in (bx, t, out)]

    def run() -> torch.Tensor:
        _zero(out)
        assert lib.run(items, splits=[7], bufs=bufs) == 2  # (piece 0 ends with the chain)
        out.sync_from_device()
        return to_torch(out.numpy()).clone()

    ref = run()
    torch.testing.assert_close(ref.float(), _chain_ref(x), rtol=5e-2, atol=5e-2 * float(_chain_ref(x).abs().max()))
    with pytest.raises(Abort):
        lib.run(items, splits=[7], bufs=bufs, hooks={7: abort})
    assert torch.equal(run(), ref)
    lib._asm.assemble(items[:7])
    assert torch.equal(run(), ref)


def test_control_packets_encoding(tmp_path):
    """``ctrlpkt.packets`` encodes a tile's writes as mlir-aie's aie-translate does (stream and control headers with
    their parity, up to 4 words a packet)."""
    import os
    import subprocess

    from artlite.operators import toolchain
    from artlite.operators.fused import ctrlpkt

    rng = np.random.default_rng(1)
    writes = [(0x20000, rng.integers(0, 1 << 32, 9, dtype=np.uint64).astype(np.uint32)),
              (0x20400, rng.integers(0, 1 << 32, 4, dtype=np.uint64).astype(np.uint32))]
    ops = "\n".join(f"      aiex.control_packet {{address = {(3 << 25) | (4 << 20) | (a + 4 * i)} : ui32, data = "
                     f"array<i32: {', '.join(str(int(np.int32(v))) for v in d[i:i + 4])}>, opcode = 0 : i32, "
                     f"stream_id = 0 : i32}}" for a, d in writes for i in range(0, len(d), 4))
    mlir = tmp_path / "pk.mlir"
    mlir.write_text(f"module {{\n  aie.device(npu2) {{\n    %t = aie.tile(3, 4) {{controller_id = "
                    f"#aie.packet_info<pkt_type = 0, pkt_id = {ctrlpkt.ROW_ID[4]}>}}\n    aie.runtime_sequence() {{\n"
                    f"{ops}\n    }}\n  }}\n}}\n")
    out = tmp_path / "pk.bin"
    translate = os.path.join(os.path.dirname(toolchain.aiecc()), "aie-translate")
    subprocess.run([translate, "--aie-ctrlpkt-to-bin", str(mlir), "-o", str(out)], check=True)
    want = np.fromfile(out, np.uint32)
    assert np.array_equal(ctrlpkt.packets(ctrlpkt.ROW_ID[4], writes), want)


def _vm_pin() -> int:
    """The process's pinned bytes: the amdxdna driver charges the user memory it pins to RLIMIT_MEMLOCK."""
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith("VmPin:"))


def _add_chain(name: str, **kw: object) -> FusedOperator:
    """y = (x + w) + w with w a scratch weight buffer (external if given)."""
    add = AddOperator(size=1024)
    return FusedOperator(name=name, runlist=[(add, "x", "w", "t"), (add, "t", "w", "y")], input_args=["x"],
                         output_args=["y"], **kw)


class TestFusedLifecycle:
    """Runlist validation, control-program patching and buffers shared between ELFs."""

    def test_reads_before_writes(self):
        assert _add_chain("t_rbw")._reads_before_writes() == ["w"]
        assert _add_chain("t_rbw_u", uninitialized=["w"])._reads_before_writes() == []
        with pytest.raises(ValueError, match="nope"):
            _add_chain("t_rbw_x", uninitialized=["nope"])

    def test_async_dispatches(self):
        """Several dispatches in flight (each ~22 ms: SiLU 48 times over each tile on one core); a wait that keeps one
        leaves the last pending."""
        SIZE = 1 << 20
        fused = FusedOperator(name="test_async_silu", runlist=[(SiluOperator(size=SIZE, repeat=48), "in", "out")],
                              input_args=["in"], output_args=["out"]).compile()
        torch.manual_seed(0)
        inp = torch.randn(SIZE, dtype=torch.bfloat16)
        fused.get_buffer("in")[:] = to_numpy(inp)
        fused.sync_inputs()
        kern = fused._kernel()
        kern.dispatch_elf(fused._insts_bo, fused._dispatch_bufs)  # (XRT: a context's first wait may return late)
        for _ in range(3):
            kern.dispatch_elf_async(fused._insts_bo, fused._dispatch_bufs)
        assert not kern.dispatch_poll()
        kern.dispatch_wait(keep=1)
        assert not kern.dispatch_poll()
        kern.dispatch_wait()
        assert kern.dispatch_poll()
        fused.sync_outputs()
        verify_close(fused.get_buffer("out"), torch.nn.functional.silu(inp), rel_tol=0.04, abs_tol=1e-6,
                     label="async")

    def test_missing_host_write(self):
        f = _add_chain("t_missing").compile()
        f.get_buffer("x")[:] = 0
        try:
            f()
        except RuntimeError as e:
            assert "'w'" in str(e)
        else:
            raise AssertionError("dispatch without writing w must fail")

    def test_shared_buffer(self):
        """ELF 2 reads ELF 1's scratch buffer in place (external_buffers)."""
        add = AddOperator(size=1024)
        a = FusedOperator(name="t_share_a", runlist=[(add, "x", "x", "s")], input_args=["x"], output_args=["y"],
                          buffer_sizes={"y": 2})
        a.compile()
        # (the external BO exists once ELF 1 is loaded)
        b = FusedOperator(name="t_share_b", runlist=[(add, "s", "x2", "y")], input_args=["x2"], output_args=["y"],
                          buffer_sizes={"s": 2048}, external_buffers={"s": a.load().buffer_bo("s")})
        b.compile()
        torch.manual_seed(3)
        x, x2 = torch.randn(1024).bfloat16(), torch.randn(1024).bfloat16()
        a.get_buffer("x")[:] = to_numpy(x)
        a.sync_input_only()
        a()
        b.get_buffer("x2")[:] = to_numpy(x2)
        b.sync_input_only()
        b()
        b.sync_outputs()
        ref = (x.float() + x.float()).bfloat16().float() + x2.float()
        verify_close(to_torch(b.get_buffer("y").copy()), ref.bfloat16(), rel_tol=0.01, abs_tol=1e-2, label="shared")

    def test_user_buffer(self):
        """External buffers in a user-memory BO (Device.alloc_user_buffer): the shim BDs addressing them point into
        the BO, the NPU reads w from it and writes t into it."""
        from artlite.txn import device_address

        dev = artlite.Device()
        ub = dev.alloc_user_buffer(4 << 20)
        f = _add_chain("t_user", buffer_sizes={"w": 2048, "t": 2048},
                       external_buffers={"w": (ub, 1 << 20), "t": (ub, 3 << 20)}).compile().load()
        assert (backend.XRT or ub.paddr % (2 << 20) == 0) and not ub.map().any()  # (amdxdna: whole blocks of 2 MB)
        w_span, t_span = f.span("w"), f.span("t")
        words = f._insts_bo.map().view(np.uint32)
        ext = {"w": (w_span, 1 << 20), "t": (t_span, 3 << 20)}
        in_ext = dict.fromkeys(ext, 0)
        for bd in f.shim_bds():
            addr = int(words[bd.offset // 4 + 1]) | (int(words[bd.offset // 4 + 2]) & 0xFFFF) << 32
            for key, (span, base) in ext.items():
                if bd.space == "scratch" and span.offset <= bd.start < span.offset + span.nbytes:
                    in_ext[key] += 1
                    assert addr == device_address(ub, base + bd.start - span.offset, f._ctx), key
                    break
            else:
                assert addr == device_address(*f._bo_at(bd.space, bd.start), f._ctx)
        assert in_ext["w"] == 2, f"expected the two reads of w, got {in_ext['w']}"
        assert in_ext["t"] >= 1, "t is written and read through the user BO"
        torch.manual_seed(7)
        x, w = torch.randn(1024).bfloat16(), torch.randn(1024).bfloat16()
        ub.map()[1 << 20:(1 << 20) + 2048] = w.view(torch.uint8).numpy()
        ub.sync_to_device(2048, 1 << 20)
        f.get_buffer("x")[:] = to_numpy(x)
        f.sync_input_only()
        f()
        f.sync_outputs()
        ub.sync_from_device(2048, 3 << 20)
        t = torch.from_numpy(ub.map()[3 << 20:(3 << 20) + 2048].copy()).view(torch.bfloat16)
        verify_close(t, (x.float() + w.float()).bfloat16(), rel_tol=0.01, abs_tol=1e-2, label="user t")
        ref = ((x.float() + w.float()).bfloat16().float() + w.float()).bfloat16()
        verify_close(to_torch(f.get_buffer("y").copy()), ref, rel_tol=0.01, abs_tol=1e-2, label="user y")

    def test_sync_lines(self):
        """Scattered host writes flushed by their lines (Buffer.sync_lines: a step's patches): the NPU reads them, and
        lines 48 MB apart cost their lines, not their span (on XRT a span of a step's patches in ACT took 0.4 ms of
        CLFLUSH a call on Linux, 15.5 ms of driver sync on Windows, where it ran beside a dispatch: NPU timeouts)."""
        dev = artlite.Device()
        ub = dev.alloc_user_buffer(64 << 20)
        at = 48 << 20
        f = _add_chain("t_lines", buffer_sizes={"w": 2048}, external_buffers={"w": (ub, at)}).compile().load()
        torch.manual_seed(8)
        x, w = torch.randn(1024).bfloat16(), torch.randn(1024).bfloat16()
        ub.map()[at:at + 2048] = w.view(torch.uint8).numpy()
        ub.map()[64] = 1
        lines = np.array([64, *range(at, at + 2048, 64)], np.int64)
        ub.sync_lines(lines)
        f.get_buffer("x")[:] = to_numpy(x)
        f.sync_input_only()
        f()
        f.sync_outputs()
        ref = ((x.float() + w.float()).bfloat16().float() + w.float()).bfloat16()
        verify_close(to_torch(f.get_buffer("y").copy()), ref, rel_tol=0.01, abs_tol=1e-2, label="lines y")

        def cost(flush: object) -> float:
            best = float("inf")
            for _ in range(5):
                ub.map()[lines] += 1
                t = time.perf_counter()
                flush()
                best = min(best, time.perf_counter() - t)
            return best

        span = cost(lambda: ub.sync_to_device(at + 2048 - 64, 64))
        assert cost(lambda: ub.sync_lines(lines)) * 10 < span

    def test_buffer_pinned_once(self):
        """A buffer that two hardware contexts address (a model's weights: its decode overlay's, its prefill library's)
        is pinned once, at one address. On XRT an XRT buffer of a context's memory group would pin it again in every
        context: on Windows another allocation of its size in the NPU's share of memory, on Linux the pages charged to
        RLIMIT_MEMLOCK again (/proc's VmPin)."""
        fs = [_add_chain(name) for name in ("t_pin_a", "t_pin_b")]
        ctxs = []
        for f in fs:
            f.compile().load()._kernel()
            ctxs.append(f.load()._ctx)
        assert ctxs[0] is not ctxs[1]
        buf = artlite.Device().alloc_user_buffer(256 << 20)  # (on XRT: a separate region)
        linux = os.path.exists("/proc/self/status")
        pinned = _vm_pin() if linux else 0
        assert buf.paddr_in(ctxs[0]) == buf.paddr_in(ctxs[1])
        if linux:
            assert _vm_pin() - pinned <= buf.size  # (amdxdna: 0, pinned at its allocation; XRT: once)

    @pytest.mark.parametrize("small_pages", [(), (1,)], ids=["pages2M", "pages4K"])
    def test_buffers_together(self, small_pages: tuple[int, ...]):
        """Buffers allocated together (``Device.alloc_host_buffers``; ``small_pages``: those in 4 KB pages) are separate
        zeroed memory, pinned at their size: on XRT ranges of one XRT buffer (device addresses their whole pages apart),
        not of a shared region of 1 GB that would be pinned whole. One that is freed leaves the others as they are."""
        f = _add_chain("t_pin_a").compile()
        f.load()._kernel()
        ctx = f.load()._ctx
        linux = os.path.exists("/proc/self/status")
        pinned = _vm_pin() if linux else 0
        sizes = [4096, 3 << 20, 100, 5 << 20]
        bufs = artlite.Device().alloc_host_buffers(sizes, small_pages)
        assert [b.size for b in bufs] == sizes and not any(b.map().any() for b in bufs)
        for i, b in enumerate(bufs):
            b.map()[:] = i + 1
        assert all((b.map() == i + 1).all() for i, b in enumerate(bufs))
        at = [b.paddr_in(ctx) for b in bufs]  # (XRT: its XRT buffer made, the memory pinned)
        if backend.XRT:
            assert [a - at[0] for a in at] == [0, 4096, 4096 + (3 << 20), 2 * 4096 + (3 << 20)]
        whole = [-(-n // 4096) * 4096 for n in sizes]
        if linux:
            assert _vm_pin() - pinned <= sum(whole)
        del bufs[1]
        if linux and not backend.XRT:  # (XRT: the region's last buffer frees it)
            assert _vm_pin() - pinned <= sum(whole) - whole[1]
        assert [(b.map() == i).all() for b, i in zip(bufs, (1, 3, 4), strict=True)] == [True] * 3

    @pytest.mark.skipif(not os.path.exists("/sys/kernel/mm/transparent_hugepage"), reason="no transparent huge pages")
    def test_page_sizes(self):
        """The pages the buffers ask the kernel for (``memory::advise_pinned``): 2 MB ones from 2 MB on, a user buffer
        with ``small_pages`` (Strix Halo's weight images, ``overlay.weights_in_small_pages``) 4 KB ones."""

        def advice(buf: object) -> set[str]:  # (of the mapping that holds the buffer)
            at, inside = buf.map().ctypes.data, False
            with open("/proc/self/smaps") as f:
                for line in f:
                    if m := re.match(r"([0-9a-f]+)-([0-9a-f]+) ", line):
                        inside = int(m[1], 16) <= at < int(m[2], 16)
                    elif inside and line.startswith("VmFlags:"):
                        return set(line.split()) & {"hg", "nh"}
            raise AssertionError("no mapping holds the buffer")

        dev = artlite.Device()
        for small, flag in ((True, "nh"), (False, "hg")):  # (on XRT: a separate region)
            assert advice(dev.alloc_user_buffer(256 << 20, small_pages=small)) == {flag}
        assert advice(dev.alloc_host_buffer(2 << 20)) == {"hg"}
        assert [advice(b) for b in dev.alloc_host_buffers([2 << 20, 3 << 20])] == [{"hg"}] * 2

    def test_scratch_segments(self, monkeypatch):
        """Scratch larger than one sequence argument's 32-bit relocation addends is passed as
        several arguments ("segments"; forced here with a 2 KB limit): the patched BDs still
        address the right buffers, also inside an external one."""
        from artlite.operators.fused import layout

        monkeypatch.setattr(layout, "SEGMENT_BYTES", 2048)
        a = FusedOperator(name="t_seg_a", runlist=[(AddOperator(size=1024), "x", "x", "s")],
                          input_args=["x"], output_args=["y"], buffer_sizes={"y": 2})
        a.compile()
        f = _add_chain("t_seg", buffer_sizes={"w": 2048}, external_buffers={"w": a.load().buffer_bo("s")}).compile()
        assert len(f.segments) == 2, f.segments  # t | w (each 2 KB)
        torch.manual_seed(5)
        x, w = torch.randn(1024).bfloat16(), torch.randn(1024).bfloat16()
        a.get_buffer("x")[:] = to_numpy(w * 0.5)
        a.sync_input_only()
        a()  # s = w
        f.get_buffer("x")[:] = to_numpy(x)
        f.sync_input_only()
        f()
        f.sync_outputs()
        wv = (w * 0.5).float() + (w * 0.5).float()
        ref = ((x.float() + wv).bfloat16().float() + wv).bfloat16()
        verify_close(to_torch(f.get_buffer("y").copy()), ref, rel_tol=0.01, abs_tol=1e-2, label="segments")
        assert {bd.space for bd in f.shim_bds()} == {"input", "output", "scratch"}


def test_scratch_segments_overlap():
    """A scratch slice that crosses a segment's limit (a prefill GEMM's weight slice in an image above
    3.75 GB) starts a new segment that overlaps the previous one (host only)."""
    from artlite.operators.fused.layout import Span, scratch_segments

    spans = ((0, 30), (30, 70), (60, 100))
    segs = scratch_segments([Span("scratch", a, b - a) for a, b in spans], 64)
    assert segs == [(0, 30), (30, 70), (60, 100)], segs
    assert all(any(s <= a and b <= e for s, e in segs) for a, b in spans)


def test_patch_rejects_unknown_relocations():
    """Control code with a relocation the patcher does not handle is an error, not silently unpatched (host only)."""
    from artlite.elf_parser import (
        ElfGroup,
        ElfRelocation,
        ElfSection,
        ElfSymbol,
        ParsedElf,
        patch_control_code,
    )

    text = ElfSection(name=".ctrltext.0", index=1, offset=0, size=16, addr=0, file=bytes(16), flags=0, type=0, link=0,
                      info=0)
    elf = ParsedElf(groups={0: ElfGroup(0, text)}, section_to_group={1: 0},
                    sections=[ElfSection("", 0, 0, 0, 0, b"", 0, 0, 0, 0), text],
                    symbols=[ElfSymbol("", 0, 0, 0), ElfSymbol("0", 0, 16, 1)],
                    relocations=[ElfRelocation(offset=0, sym_index=1, rela_type=5, addend=4)])
    data, bds = patch_control_code(elf, address=lambda bd: 0x8000_1000 + bd.start, pdis={}, scratchpad=None)
    assert bds == [(0, "0", 4, 0)] and int.from_bytes(data[4:8], "little") == 0x8000_1004
    for rela_type, sym in ((3, "0"), (8, "scratch-pad-ctrl")):  # scalar_32bit; a scratchpad without its address
        elf.relocations = [ElfRelocation(offset=0, sym_index=1, rela_type=rela_type, addend=0)]
        elf.symbols[1].name = sym
        with pytest.raises(ValueError, match="relocation"):
            patch_control_code(elf, address=lambda bd: 0, pdis={}, scratchpad=None)


def test_without_sequences():
    """The design key of a library's device sharing: the module text without its runtime sequences."""
    from artlite.operators.fused.design import without_sequences
    text = 'aie.device(npu2) {\n  %t = aie.tile(0, 0)\n  aie.runtime_sequence @sequence(%a: memref<8xi32>) {\n' \
           '    aiex.npu.write32 {address = 0 : ui32, value = 1 : ui32}\n  }\n  aie.end\n}'
    assert without_sequences(text) == 'aie.device(npu2) {\n  %t = aie.tile(0, 0)\n  aie.end\n}'


class _FailingAddOperator(AddOperator):
    def get_kernel_src(self) -> str:
        raise RuntimeError("no kernel source")


def test_render_mlir(monkeypatch):
    """A library's designs rendered in processes (``parallel_compile.render_mlir``) equal those rendered here, and an
    operator whose render fails raises its exception here (no NPU)."""
    from artlite import parallel_compile
    monkeypatch.setattr(parallel_compile, "jobs", lambda: 4)
    sizes = [32 * (i + 1) for i in range(parallel_compile.RENDER_PROCESSES_FROM)]
    ops = [AddOperator(size=n) for n in sizes]
    assert all(len(op.arg_specs) == 3 for op in ops)  # (as a prefill's runlists leave them: pickled with the operator)
    parallel_compile.render_mlir(ops)
    assert all("_mlir_text" in op.__dict__ and "_kernel_source" in op.__dict__ for op in ops)
    for op, n in zip(ops, sizes, strict=True):
        here = AddOperator(size=n)
        assert op.mlir_text() == here.mlir_text() and op.kernel_source().texts == here.kernel_source().texts
    with pytest.raises(RuntimeError, match="no kernel source"):
        parallel_compile.render_mlir([AddOperator(size=n) for n in sizes[1:]] + [_FailingAddOperator(size=32)])


def test_skip_known_bds():
    """A memory tile's BD written again with the values it holds is left out (its words, operation count and the BD
    address words after it moved); a BD with an iteration (word 6: the DMA advances its current step) never is."""
    from artlite.operators.fused.bdelide import Run
    reg = (3 << 25) | (1 << 20) | 0xA0040  # (column 3's memory tile, BD 2)

    def run(word6: int) -> Run:  # (a blockwrite of the BD's 8 words, a masked write of its address field, a push)
        bd = [1, 0, reg, 48, 7, 0, 0, 0, 0, 0, word6, 0x8000, 3, 0, reg + 4, 0, 0x100, 0x7FFFF, 24]
        push = [0, 0, (1 << 20) | 0x1D214, 0, 2, 24]  # (a write32 after it: a BD address word at +2)
        words = np.array(bd + push, np.uint32)
        return Run(words, 3, np.array([len(words) - 4]))

    state = np.full((64, 384), -1, np.int64)
    r1 = run(0)
    out = r1.emit(state)
    assert len(out.words) == len(r1.words) and out.n_ops == 3
    out = r1.emit(state)
    assert np.array_equal(out.words, r1.words[-6:]) and out.n_ops == 1 and out.bd_words[0] == 2
    r3 = run(5 << 17)  # (Iteration_Wrap 5)
    for _ in range(2):
        out = r3.emit(state)
        assert len(out.words) == len(r3.words) and out.n_ops == 3


def test_periodic_unroll(monkeypatch):
    """A periodic region (``repeat.periodic``: a loop's head, two periods between the markers, its tail) and its unroll
    (``repeat.unroll``): copy j = copy 0 + j (copy 1 - copy 0) in its words and its BDs' offsets, the BD and parameter
    words after it moved, its operations counted; a RunOp without one unchanged; copies whose operations differ
    refused."""
    from aie.dialects import aiex

    from artlite import txn
    from artlite.operators.fused import repeat
    from artlite.operators.fused.bdelide import Run

    log: list = []
    monkeypatch.setattr(aiex, "npu_write32", lambda reg, value, column, row: log.append((reg, value, column, row)))
    for i in repeat.periodic(13, head=2, tail=0):  # (a middle of 11: the tail one more, 5 copies)
        log += [i]  # (in turn with the markers)
    assert log == [0, 1, (repeat.SPARE, repeat.PERIODIC | 5 << 16, 1, 0), 2, 3, 4, 5,
                   (repeat.SPARE, repeat.PERIODIC_END, 1, 0), 12]
    assert repeat.periodic(6, head=2, tail=0) == range(6)  # (two copies: nothing to unroll)

    def w32(reg: int, value: int) -> list[int]:
        return [txn.OP_WRITE, 0, reg, 0, value, 24]

    core = txn.tile_address(2, 3, 0x400)  # (a core's parameter word)
    bd = txn.tile_address(0, 0, txn.SHIM_BD0)

    def copy(j: int, reg: int = txn.tile_address(0, 0, 0x1D214)) -> list[int]:  # (a value that grows by 8 a copy)
        return w32(reg, 100 + 8 * j) + w32(bd + 4, 0) + w32(core, 0)

    # (words 0 .. 5 a write, 6 .. 11 the begin marker, the copies from 12 and 30 (their BD words 22 and 40, parameter
    # words 28 and 46), 48 .. 53 the end marker, then a write with a BD word at 58)
    words = np.array(w32(bd, 1) + w32(repeat.PERIODIC_MARK, repeat.PERIODIC | 5 << 16) + copy(0) + copy(1)
                     + w32(repeat.PERIODIC_MARK, repeat.PERIODIC_END) + w32(bd + 8, 0), np.uint32)
    run = Run(words, 10, np.array([22, 40, 58]), np.array([[28, 3], [46, 3]]))
    arg, rel = np.array([1, 1, 0]), np.array([64, 64 + 4096, 16])
    out, out_arg, out_rel = repeat.unroll(run, arg, rel)
    assert out.n_ops == 17 and np.array_equal(out.words, np.array(
        w32(bd, 1) + [x for j in range(5) for x in copy(j)] + w32(bd + 8, 0), np.uint32))
    assert np.array_equal(out.bd_words, [6 + 18 * j + 10 for j in range(5)] + [100])
    assert np.array_equal(out_arg, [1] * 5 + [0]) and np.array_equal(out_rel, [64 + 4096 * j for j in range(5)] + [16])
    assert np.array_equal(out.params, [[6 + 18 * j + 16, 3] for j in range(5)])
    plain = Run(words[:6], 1, np.zeros(0, np.int64))
    assert repeat.unroll(plain, arg[:0], rel[:0])[0] is plain
    bad = words.copy()
    bad[32] += 4  # (copy 1's first write: another register)
    with pytest.raises(AssertionError, match="copies"):
        repeat.unroll(Run(bad, 10, run.bd_words, run.params), arg, rel)
