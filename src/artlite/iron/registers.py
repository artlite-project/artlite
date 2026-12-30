"""Register accesses of a runtime sequence, addressed inside a tile (``npu_regs``)."""

from __future__ import annotations

from ..array import model as M
from .sequence import active_sequence


def npu_write32(address: int, value: int, *, column: int, row: int) -> None:
    active_sequence().emit(M.Write32(address, value, column, row))


def npu_maskwrite32(address: int, value: int, mask: int, *, column: int, row: int) -> None:
    active_sequence().emit(M.MaskWrite32(address, value, mask, column, row))


def npu_maskpoll(address: int, value: int, mask: int, *, column: int, row: int) -> None:
    """Wait until the register's bits ``mask`` are ``value``."""
    active_sequence().emit(M.MaskPoll(address, value, mask, column, row))


def npu_sync(direction: str, channel: int, *, column: int, row: int) -> None:
    """Wait for a task-complete token of a DMA channel (S2MM or MM2S) whose task the sequence did not configure."""
    active_sequence().emit(M.Sync((column, row), direction, channel))
