"""The tile registers of ``artlite.npu_regs`` against ``xaie2pgbl_params.h`` (the NPU's register map: aie-rt's, in
aie-codegen ``aie-regdb``'s; shipped in the mlir_aie wheel), and the BD lock fields' decoder."""

import glob
import os
import re
from importlib.util import find_spec

import pytest

from artlite import npu_regs, portable, txn
from artlite.npu_regs import CORE_TILE, MEM_TILE, SHIM_TILE, BdLocks

_SUFFIXES = ("_MASK", "_DEFVAL", "_LSB", "_WIDTH")


class Header:
    """The register addresses and field positions of the header: ``reg("MEMORY_MODULE_LOCK0_VALUE")``,
    ``span("CORE_MODULE_STREAM_SWITCH_MASTER_CONFIG_")``: [first, last + 4) of the registers with that prefix."""

    def __init__(self, path: str):
        self.defs: dict[str, int] = {}
        with open(path) as f:
            for line in f:
                m = re.match(r"\s*#define XAIE2PGBL_(\w+)\s+(0x[0-9A-Fa-f]+|\d+)\b", line)
                if m:
                    self.defs[m[1]] = int(m[2], 0)

    def reg(self, name: str) -> int:
        return self.defs[name]

    def has(self, name: str) -> bool:
        return name in self.defs

    def span(self, prefix: str) -> tuple[int, int]:
        regs = [v for k, v in self.defs.items() if k.startswith(prefix) and not k.endswith(_SUFFIXES)]
        assert regs, prefix
        return min(regs), max(regs) + 4

    def lsb(self, name: str) -> int:
        return self.defs[name + "_LSB"]

    def width(self, name: str) -> int:
        return self.defs[name + "_WIDTH"]


@pytest.fixture(scope="module")
def h() -> Header:
    wheel = find_spec("mlir_aie").submodule_search_locations[0]
    # (aie-rt's include/xaiengine/, aie-codegen's include/aie_codegen_inc/)
    found = glob.glob(os.path.join(wheel, "runtime_lib", "*", "xaiengine", "include", "*", "xaie2pgbl_params.h"))
    if not found:  # (a moved header fails here: a skip would hide it)
        (pytest.skip if portable.WINDOWS else pytest.fail)("the mlir_aie wheel ships no xaie2pgbl_params.h")
    h = Header(found[0])
    assert h.has("CORE_MODULE_CORE_CONTROL"), found[0]
    return h


def _dma(h: Header, module: str, tile: npu_regs.TileMap, channels: tuple[int, int]) -> None:
    """The DMA channel registers of a tile: S2MM then MM2S, 8 B a channel (control, start queue)."""
    s2mm, mm2s = channels
    assert h.reg(f"{module}_DMA_S2MM_0_CTRL") == tile.dma[0] and tile.s2mm_channels == s2mm
    assert h.reg(f"{module}_DMA_S2MM_0_START_QUEUE") == tile.dma[0] + 4 == tile.start_queues[0]
    assert h.reg(f"{module}_DMA_S2MM_{s2mm - 1}_CTRL") == tile.dma[0] + 8 * (s2mm - 1)
    assert h.reg(f"{module}_DMA_MM2S_0_CTRL") == tile.mm2s_ctrl
    assert h.reg(f"{module}_DMA_MM2S_{mm2s - 1}_CTRL") == tile.dma[1] - 8
    assert not h.has(f"{module}_DMA_S2MM_{s2mm}_CTRL") and not h.has(f"{module}_DMA_MM2S_{mm2s}_CTRL")
    assert len(tile.channel_ctrl) == s2mm + mm2s
    for bits in ("S2MM", "MM2S"):
        assert (1 << h.width(f"{module}_DMA_{bits}_0_START_QUEUE_START_BD_ID")) - 1 == tile.start_bd_mask


def _locks_and_bds(h: Header, module: str, tile: npu_regs.TileMap, n_locks: int, n_bds: int, word: int) -> None:
    assert h.reg(f"{module}_LOCK0_VALUE") == tile.locks[0]
    assert h.reg(f"{module}_LOCK1_VALUE") - tile.locks[0] == npu_regs.LOCK_STRIDE
    assert h.reg(f"{module}_LOCK{n_locks - 1}_VALUE") + npu_regs.LOCK_STRIDE == tile.locks[1]
    assert not h.has(f"{module}_LOCK{n_locks}_VALUE")
    assert h.reg(f"{module}_DMA_BD0_0") == tile.bds[0]
    assert h.reg(f"{module}_DMA_BD1_0") - tile.bds[0] == npu_regs.BD_STRIDE
    assert h.reg(f"{module}_DMA_BD{n_bds - 1}_0") + npu_regs.BD_STRIDE == tile.bds[1] and tile.n_bds == n_bds
    assert not h.has(f"{module}_DMA_BD{n_bds}_0")
    assert h.reg(f"{module}_DMA_BD0_{word}") == tile.bd_register(0, word)
    f, bd = tile.lock_word, f"{module}_DMA_BD0_{word}_"
    assert f.word == word
    assert f.valid == h.lsb(bd + "VALID_BD") and f.acq_enable == h.lsb(bd + "LOCK_ACQ_ENABLE")
    assert f.acq_value == h.lsb(bd + "LOCK_ACQ_VALUE") and h.width(bd + "LOCK_ACQ_VALUE") == 7
    assert f.rel_id == h.lsb(bd + "LOCK_REL_ID") and f.rel_value == h.lsb(bd + "LOCK_REL_VALUE")
    assert f.acq_id_width == h.width(bd + "LOCK_ACQ_ID") == h.width(bd + "LOCK_REL_ID")
    assert h.lsb(bd + "LOCK_ACQ_ID") == 0
    assert h.width(bd + "LOCK_REL_VALUE") == 7 and h.lsb(bd + "VALID_BD") == h.lsb(bd + "VALID_BD")


def _switch(h: Header, module: str, tile: npu_regs.TileMap) -> None:
    prefix = f"{module}_STREAM_SWITCH_"
    assert h.span(prefix + "MASTER_CONFIG_") == tile.masters
    assert h.span(prefix + "SLAVE_CONFIG_") == tile.slaves
    assert min(v for k, v in h.defs.items() if k.startswith(prefix + "SLAVE_") and k.endswith("_SLOT0")) == tile.slot0
    assert h.reg(prefix + "MASTER_CONFIG_NORTH0") == tile.north0_master
    assert h.reg(prefix + "MASTER_CONFIG_TILE_CTRL") == tile.tile_ctrl_master
    if tile.south0_slave is not None:
        assert h.reg(prefix + "SLAVE_CONFIG_SOUTH_0") == tile.south0_slave
        assert h.reg(prefix + "SLAVE_SOUTH_0_SLOT0") == tile.south0_slots
    master = prefix + "MASTER_CONFIG_NORTH0"
    assert h.reg(master + "_MASTER_ENABLE_MASK") == npu_regs.SWITCH_ENABLE
    assert h.reg(master + "_PACKET_ENABLE_MASK") == npu_regs.SWITCH_PACKET


def test_core_tile(h: Header) -> None:
    _locks_and_bds(h, "MEMORY_MODULE", CORE_TILE, 16, 16, 5)
    _dma(h, "MEMORY_MODULE", CORE_TILE, (2, 2))
    _switch(h, "CORE_MODULE", CORE_TILE)
    assert h.reg("CORE_MODULE_PROGRAM_MEMORY") == CORE_TILE.program[0]
    assert h.reg("CORE_MODULE_PROGRAM_MEMORY_ERROR_INJECTION") == CORE_TILE.program[1]
    assert h.reg("CORE_MODULE_CORE_CONTROL") == CORE_TILE.control[0]
    assert h.lsb("CORE_MODULE_CORE_CONTROL_RESET") == 1 and npu_regs.CORE_CONTROL_RESET == 1 << 1
    assert h.reg("MEMORY_MODULE_DATAMEMORY") == 0
    assert CORE_TILE.data_bytes <= min(v for k, v in h.defs.items() if k.startswith("MEMORY_MODULE_") and v
                                       and not k.startswith("MEMORY_MODULE_DATAMEMORY") and not k.endswith(_SUFFIXES))
    assert CORE_TILE.own_locks == range(16) and CORE_TILE.iteration_word is None


def test_memory_tile(h: Header) -> None:
    _locks_and_bds(h, "MEM_TILE_MODULE", MEM_TILE, 64, 48, 7)
    _dma(h, "MEM_TILE_MODULE", MEM_TILE, (6, 6))
    _switch(h, "MEM_TILE_MODULE", MEM_TILE)
    assert h.reg("MEM_TILE_MODULE_DATAMEMORY") == 0
    assert MEM_TILE.data_bytes <= min(v for k, v in h.defs.items() if k.startswith("MEM_TILE_MODULE_") and v
                                      and not k.startswith("MEM_TILE_MODULE_DATAMEMORY") and not k.endswith(_SUFFIXES))
    word = MEM_TILE.iteration_word
    bd = f"MEM_TILE_MODULE_DMA_BD0_{word}_ITERATION_"
    assert h.lsb(bd + "STEPSIZE") == 0 and h.lsb(bd + "WRAP") == h.width(bd + "STEPSIZE")
    assert MEM_TILE.iteration_mask == (1 << (h.lsb(bd + "WRAP") + h.width(bd + "WRAP"))) - 1  # (not Iteration_Current)
    assert h.lsb(bd + "CURRENT") == h.lsb(bd + "WRAP") + h.width(bd + "WRAP")


def test_shim_tile(h: Header) -> None:
    _locks_and_bds(h, "NOC_MODULE", SHIM_TILE, 16, 16, 7)
    _switch(h, "PL_MODULE", SHIM_TILE)
    assert h.reg("PL_MODULE_STREAM_SWITCH_SLAVE_CONFIG_SOUTH_3") == npu_regs.SHIM_SLAVE_SOUTH3
    assert h.reg("NOC_MODULE_MUX_CONFIG") == npu_regs.SHIM_MUX
    assert 1 << h.lsb("NOC_MODULE_MUX_CONFIG_SOUTH3") == npu_regs.SHIM_MUX_SOUTH3_DMA  # (1: the DMA)


def test_txn_registers(h: Header) -> None:
    """The shim DMA words ``txn`` owns, and the memory and core tile registers it takes from ``npu_regs``."""
    assert h.reg("NOC_MODULE_DMA_BD0_0") == txn.SHIM_BD0
    assert h.reg("NOC_MODULE_DMA_BD1_0") - txn.SHIM_BD0 == txn.BD_BYTES
    assert h.reg("NOC_MODULE_DMA_S2MM_0_CTRL") == txn.CTRL[txn.S2MM][0]
    assert h.reg("NOC_MODULE_DMA_MM2S_1_TASK_QUEUE") == txn.QUEUE[txn.MM2S][1]
    assert txn.MEM_BD0 == MEM_TILE.bds[0] and txn.MEM_LOCK0 == MEM_TILE.locks[0]
    assert txn.CORE_LOCK0 == CORE_TILE.locks[0]
    assert h.reg("MEM_TILE_MODULE_DMA_S2MM_0_CTRL") == txn.MEM_S2MM_CTRL
    assert h.reg("MEM_TILE_MODULE_DMA_MM2S_0_CTRL") == txn.MEM_MM2S_CTRL


def test_counter_registers(h: Header) -> None:
    """The performance counters' control and counter registers of each module (the map is the NPU's, not AM029's),
    its Event_Generate register and its user events."""
    from aie.utils.trace.events import get_events_for_device

    events = get_events_for_device("npu2p")
    for module, prefix, ctrl in (
        (npu_regs.CORE, "CORE_MODULE_", ("CONTROL0", "CONTROL1")),
        (npu_regs.MEM, "MEMORY_MODULE_", ("CONTROL0",)),
        (npu_regs.MEMTILE, "MEM_TILE_MODULE_", ("CONTROL0", "CONTROL1")),
        (npu_regs.SHIM, "PL_MODULE_", ("CTRL0",)),
    ):
        assert list(module.ctrl) == [h.reg(prefix + "PERFORMANCE_" + name) for name in ctrl]
        assert [module.address(i) for i in range(module.max_counters)] == [
            h.reg(f"{prefix}PERFORMANCE_COUNTER{i}") for i in range(module.max_counters)
        ]
        assert module.event_generate == h.reg(prefix + "EVENT_GENERATE")
        enum = getattr(events, module.events)
        assert list(module.user_events) == [e.value for e in enum if e.name.startswith("USER_EVENT_")], module.name


def test_core_events(h: Header) -> None:
    """The core events Artlite programs (mlir-aie's event names for the NPU) and the PC event registers."""
    from aie.utils.trace.events import get_events_for_device

    ev = get_events_for_device("npu2p").CoreEvent
    assert [npu_regs.EVENT_TRUE, npu_regs.EVENT_INSTR_0, npu_regs.EVENT_INSTR_1, npu_regs.EVENT_LOCK_STALL,
            npu_regs.EVENT_MEMORY_STALL, npu_regs.EVENT_STREAM_STALL, npu_regs.EVENT_ACTIVE, *npu_regs.EVENT_PC] == [
        ev.TRUE.value, ev.INSTR_EVENT_0.value, ev.INSTR_EVENT_1.value, ev.LOCK_STALL.value, ev.MEMORY_STALL.value,
        ev.STREAM_STALL.value, ev.ACTIVE.value, *(getattr(ev, f"PC_{k}").value for k in range(4))]
    assert list(npu_regs.PC_EVENTS) == [h.reg(f"CORE_MODULE_PC_EVENT{k}") for k in range(4)]
    assert npu_regs.PC_VALID == 1 << h.lsb("CORE_MODULE_PC_EVENT0_VALID")
    assert list(npu_regs.EVENT_PC_RANGE) == [ev.PC_RANGE_0_1.value, ev.PC_RANGE_2_3.value]
    shim = get_events_for_device("npu2p").ShimTileEvent
    for (d, ch), (a, b) in npu_regs.SHIM_CHANNEL_STALLS.items():
        want = (f"DMA_S2MM_{ch}_STREAM_STARVATION", f"DMA_S2MM_{ch}_MEMORY_BACKPRESSURE") if d == txn.S2MM else \
            (f"DMA_MM2S_{ch}_MEMORY_STARVATION", f"DMA_MM2S_{ch}_STREAM_BACKPRESSURE")
        assert (shim(a).name, shim(b).name) == want


def test_dma_status(h: Header) -> None:
    """Every tile kind's channel status registers (S2MM, then MM2S) and the fields ``DmaStatus`` decodes."""
    for module, tile in (("MEMORY_MODULE", CORE_TILE), ("MEM_TILE_MODULE", MEM_TILE), ("NOC_MODULE", SHIM_TILE)):
        want = [v for d in ("S2MM", "MM2S") for i in range(8) if (v := h.defs.get(f"{module}_DMA_{d}_STATUS_{i}"))]
        assert list(tile.status_registers) == want, module
        for d in ("S2MM", "MM2S"):
            f = f"{module}_DMA_{d}_STATUS_0_"
            assert h.lsb(f + "STATUS") == 0 and h.width(f + "STATUS") == 2
            assert h.lsb(f + "STALLED_LOCK_ACQ") == 2 and h.lsb(f + "STALLED_LOCK_REL") == 3
            assert h.lsb(f + ("STALLED_STREAM_STARVATION" if d == "S2MM" else "STALLED_STREAM_BACKPRESSURE")) == 4
            assert h.lsb(f + ("STALLED_TCT_OR_COUNT_FIFO_FULL" if d == "S2MM" else "STALLED_TCT")) == 5
            assert h.lsb(f + "TASK_QUEUE_OVERFLOW") == 18 and h.lsb(f + "CHANNEL_RUNNING") == 19
            assert h.lsb(f + "TASK_QUEUE_SIZE") == 20 and h.width(f + "TASK_QUEUE_SIZE") == 3
            assert h.lsb(f + "CUR_BD") == 24 and tile.n_bds <= 1 << h.width(f + "CUR_BD") <= 64
            errors = {h.lsb(k[:-4]) for k in h.defs if k.startswith(f) and k.endswith("_LSB")
                      and ("ERROR" in k or "AXI" in k)}
            assert errors <= set(npu_regs.DMA_ERRORS) and all(8 <= b < 18 for b in errors), (f, errors)
    w = 2 | 1 << 2 | 1 << 11 | 1 << 19 | 2 << 20 | 37 << 24
    s = npu_regs.DmaStatus.of(w)
    assert (s.state, s.lock_acquire, s.errors, s.running, s.queue, s.bd) == (2, True, 1 << 3, True, 2, 37)
    assert not s.idle and npu_regs.DmaStatus.of(0).idle


def test_core_state(h: Header) -> None:
    assert h.reg("CORE_MODULE_CORE_STATUS") == npu_regs.CORE_STATUS
    assert (h.reg("CORE_MODULE_CORE_PC"), h.reg("CORE_MODULE_CORE_SP"), h.reg("CORE_MODULE_CORE_LR")) == \
        (npu_regs.CORE_PC, npu_regs.CORE_SP, npu_regs.CORE_LR)
    assert (h.reg("CORE_MODULE_CORE_LE"), h.reg("CORE_MODULE_CORE_LE_REGISTER_VALUE_DEFVAL")) == \
        (npu_regs.CORE_LE, npu_regs.CORE_LE_RESET)
    bits = {h.lsb(k[:-4]): k[len("CORE_MODULE_CORE_STATUS_"):-4] for k in h.defs
            if k.startswith("CORE_MODULE_CORE_STATUS_") and k.endswith("_LSB")}
    norm = lambda s: s.upper().replace(" ", "_").replace("CORE_", "")
    assert {b: norm(n) for b, n in npu_regs.CORE_STATUS_BITS.items()} == {b: norm(n) for b, n in bits.items()}
    shim, mem, core = npu_regs.hang_registers()
    assert core[:4] == [npu_regs.CORE_STATUS, npu_regs.CORE_PC, npu_regs.CORE_SP, npu_regs.CORE_LR]
    assert len(shim) == 4 + 16 + 16 and len(mem) == 12 + 64 + 48 and len(core) == 4 + 4 + 16 + 16
    assert all(len(set(r)) == len(r) for r in (shim, mem, core))


def test_bd_locks() -> None:
    """A core tile's BD word 5 and a memory tile's BD word 7."""
    w = 1 << 25 | 7 << 18 | 9 << 13 | 1 << 12 | (-2 & 0x7F) << 5 | 3  # (valid, release 7 of 9, acquire 3 >= 2)
    assert CORE_TILE.bd_locks(w) == BdLocks(True, True, 3, -2, 9, 7)
    assert CORE_TILE.bd_locks(0) == BdLocks(False, False, 0, 0, 0, 0)
    w = 1 << 31 | 5 << 24 | 130 << 16 | 1 << 15 | 1 << 8 | 70
    assert MEM_TILE.bd_locks(w) == BdLocks(True, True, 70, 1, 130, 5)
    assert CORE_TILE.own_lock_register(3) == 0x1F000 + 3 * 16 and MEM_TILE.own_lock_register(66) == 0xC0000 + 2 * 16
