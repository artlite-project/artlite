"""The device (NPU2: 8 columns of a shim, a memory tile and 4 core tiles) and its tiles. A design places everything
itself."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    col: int
    row: int

    def __post_init__(self) -> None:
        if not (0 <= self.col < 8 and 0 <= self.row < 6):
            raise ValueError(f"no tile ({self.col}, {self.row}) on an NPU2")

    @property
    def xy(self) -> tuple[int, int]:
        return self.col, self.row
