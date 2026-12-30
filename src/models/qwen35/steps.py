"""A qwen35 step's transaction and the records of the BDs that its position patches.

``Step`` is the built transaction of a step of S slots with the words that follow the position: the attentions' cache and
ring reads and record drains (``decode.attn256_steps.AttnStep``'s) and a chunkwise GDN core's state panels (their GSTATE
half follows the block of the step's position): ``StatePanel``, as arrays in ``PanelTable``. Each record is written where
the transfer is queued (``decode.attn256_steps``, ``gdn_steps``) and read where the position patches it, by name.
"""

import dataclasses
from typing import NamedTuple

import numpy as np

from artlite.decode.attn256_steps import AttnStep
from artlite.decode.qsa import QsaRows
from artlite.overlay import PatchRows, bd_lines


class StatePanel(NamedTuple):
    """A chunkwise core's state transfer: its BD word index, its GSTATE offset in a half, its bytes and whether it is a
    drain."""

    at: int
    offset: int
    nbytes: int
    drain: bool


class ChainBD(NamedTuple):
    """A GDN chain's transfer that follows its sequence or its slots (an overlay of several sequences,
    ``gdn_steps.GdnTransfers._chains``): its BD word index, the chain, its kind and its byte offset - in GOBJ (``GOBJ``: the
    objects the chain reads; its rows of gdn_in, ``ROWS``: of the chain's slots' bytes; ``GOUT``: its histories out, into the
    objects the next chain or step reads: 16 slots, ``cursor``), in a half of GSTATE (``PANEL``: the block's; ``UPDATE``:
    the next block's), or in ACT (``OUT``: its outputs, from its first slot's bytes on)."""

    at: int
    chain: int
    kind: int
    offset: int

    GOBJ, ROWS, PANEL, UPDATE, OUT, GOUT = range(6)


@dataclasses.dataclass(eq=False)
class PanelTable:
    """The columns of ``StatePanel``s (``Step.panels``), and the transaction's cache lines they patch."""

    at: np.ndarray
    offset: np.ndarray
    nbytes: np.ndarray
    drain: np.ndarray
    lines: np.ndarray

    @classmethod
    def of(cls, panels: np.ndarray) -> "PanelTable":
        at, offset, nbytes, drain = panels.T.copy()
        return cls(at, offset, nbytes, drain.astype(bool), bd_lines(at))


@dataclasses.dataclass(eq=False)
class Step(AttnStep):
    """The transaction of a step of S slots (``AttnStep``) and its chunkwise GDN cores' state panels."""

    panels: PatchRows = dataclasses.field(default_factory=lambda: PatchRows(4))  # (``StatePanel``s)
    table: PanelTable | None = None  # (``panels`` as arrays; None: no panel)
    half: int = -1  # (the GSTATE half the panels are patched for: ``gdn_steps.GdnTransfers.patch_panels``)
    chains: PatchRows = dataclasses.field(default_factory=lambda: PatchRows(4))  # (``ChainBD``s)
    chain_lines: np.ndarray | None = None  # (the transaction's cache lines that ``chains`` patch)
    chained: tuple | None = None  # (per chain the sequence, slots and half ``chains`` are patched for: ``patch_chains``)
    ring: PatchRows = dataclasses.field(default_factory=lambda: PatchRows(5))  # (the Engram's history transfers:
    # ``decode.hc.HcTransfers.engram``)
    ring_lines: np.ndarray | None = None  # (the transaction's cache lines that ``ring`` patches)
    qsa: QsaRows | None = None  # (QSA's transfers that a position patches: ``decode.qsa.QsaTransfers.bds``)
