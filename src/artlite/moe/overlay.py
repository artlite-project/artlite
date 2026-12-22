"""The decode overlay of an attention model with MoE layers (``AttentionMoeOverlay``: Flint, MiniCPM5): the phases and buffers
that ``decode.attn_overlay``'s attention and ``moe.steps``' MoE layers share in a step of token slots.

Per step (one dispatch; the weights stream once for all slots) the columns read the token objects (per cache kind and
sub-step its positions and cache ranges, the RoPE tables) and the slots' residual slices (F_LOADR: the embeddings,
fp32), then per layer L (column c, KV head h = c / ``CHAIN``, j = c % ``CHAIN``):

- qkv (normed: ``attn_norm``) -> the KV head's attention region [q objects SLOTS | raw K / V objects SLOTS | gate objects
  SLOTS] (the last with ``Attn.ogate`` only): the column's query heads at heads j x (heads / CHAIN) .. of each q and gate
  object, its part of K_h and V_h (dims j x (head_dim / CHAIN) ..) in the raw K / V objects; att (the operator cores, a
  chain of ``CHAIN`` per KV head: ``decode.attn``) -> o into o's input (its K groups of 2048), the new positions' records
  (the chain ends' columns) into the cache; o (F_RESID, F_EMITR) -> the FFN's input;
- a dense layer: gate_up (normed: ``ffn_norm``), silu(gate) up -> down's input; down (F_RESID, F_EMITR) -> the next layer's
  qkv;
- an MoE layer: moe_in (normed: ``ffn_norm``; the shared expert's gate / up, the router's logits) | the route object |
  sdown (the shared expert's down, ungated, into the residual) | the expert object | the combine -> the next layer's qkv
  (``moe.steps``, ``decode.design``'s "MoE": the operator phase "moe");

and the LM head (normed: ``output_norm``) -> LOGITS [slot][vocab] bf16.

The step's transaction is built once per S and pattern of sub-steps (and LM head or not) and patched per step
(``decode.attn_overlay``). A column's weights between two operator phases are one run of the (column-major) image: one A
task; an MoE layer's run ends with its sdown (the array pushes its experts' slabs next), the next one goes after the
array's last packet."""

import os
from typing import ClassVar

import numpy as np

from ..decode import phases as mp
from ..decode import route as MR
from ..decode.attn_overlay import AttentionOverlay
from ..decode.model import InputRegion
from ..decode.protocol import C_LEN, F_EMITR, F_GU, F_NORM, F_RESID, M_XC0, META, SLOTS, XB, XPAY
from ..decode.step import StepPlan
from ..operators import cdo
from ..operators.design import COLS
from ..overlay import Sequence
from .steps import CP_BYTES, MOE_BLOCKS, MoeTransfers

PHASES = {"dense": ("qkv", "att", "o", "gate_up", "down"), "moe": ("qkv", "att", "o", "moe_in", "sdown", "moe")}
FLAGS = {"qkv": F_NORM, "o": F_RESID | F_EMITR, "gate_up": F_NORM | F_GU, "down": F_RESID | F_EMITR, "lm": F_NORM,
         "moe_in": F_NORM, "sdown": F_RESID}


class AttentionMoeOverlay(AttentionOverlay):
    """The decode overlay of an attention model with MoE layers (module docstring; its image a ``moe.image.
    AttentionMoeImage``, its config with ``moe_layer(L)``). A model's ``__init__`` sets what ``AttentionOverlay`` asks for and
    calls ``_plan``."""

    KV_PAD: ClassVar[int]  # positions past the caches (the last layer's): the prefill's slices of a cache
    SEQ = ("KV",)
    OPS = ("att", "moe")  # (the operator cores' phases; "moe": the MoE transfers after moe_in and sdown)
    NORMED = frozenset({"qkv", "gate_up", "moe_in", "lm"})
    moe_steps: MoeTransfers
    pg: int  # (positions of a cache group)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def phases(self, lm: bool = True) -> list[tuple[int, str]]:
        """The step's phases in order (``lm`` False: without the LM head)."""
        out = [(L, n) for L in self.layers for n in PHASES["moe" if self.cfg.moe_layer(L) else "dense"]]
        return out + ([(-1, "lm")] if lm else [])

    def _flags(self, L: int, name: str) -> int:
        return FLAGS[name]

    def _next(self, L: int) -> tuple[int, str]:
        """The phase that reads layer L's output."""
        i = self.layers.index(L)
        return self._input(self.layers[i + 1] if i + 1 < len(self.layers) else -1)

    def _plan(self) -> None:
        """Byte offsets in ACT and KV."""
        self.moe_steps = MoeTransfers(self)
        self._layout = dict.fromkeys(("ACT", "KV"), 0)
        take = self.take
        self.toks = (take("ACT", len(self.kinds) * SLOTS * XB),)
        self.loadr = take("ACT", COLS * SLOTS * XB)
        for L, name in self.phases():
            if name not in self.OPS:
                self._add_inputs((L, name))
        # per layer and KV head [q objects SLOTS | raw K / V objects SLOTS | gate objects SLOTS]; q object a's metadata
        # words: the F_ATT object of the sub-step from slot a on (its token SLOTS kind + a)
        self.att_reg = {(L, h): take("ACT", self.att_objects * SLOTS * XB) for L in self.layers for h in range(self.kv_heads)}
        # (per MoE layer its route object, per column its routing's objects and expert object; PART)
        moe = [L for L in self.layers if self.cfg.moe_layer(L)]
        self.xch = {L: take("ACT", XB) for L in moe}
        self.cp = {L: take("ACT", COLS * (CP_BYTES + XB)) for L in moe}
        self.part = take("ACT", COLS * self.part_col)
        self._plan_caches(self.layers, pad=self.KV_PAD // self.pg * self.G * self.T)
        self._sizes()

    @property
    def step_slots(self) -> int:
        """(the experts of a step's slots fit a column's runs: ``MoeTransfers.step_slots``)"""
        return self.moe_steps.step_slots

    @property
    def part_col(self) -> int:
        """PART's bytes per column: the combine's metadata object, then per slot and half of the column's slice the 8
        columns' partials of it ([slot][half][column][hidden / 16] fp32 on the slot's grid: one object's payload each,
        ``decode.design``'s "MoE")."""
        assert self.H * 2 == XPAY, "a half of a slot's slice of the 8 columns in one X object's payload"
        return XB + 2 * SLOTS * XPAY

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """(the control route's registers free: ``decode.route.check_route``)"""
        MR.check_route(cdo.values(os.path.dirname(self.op.program.insts_path)), range(COLS))
        super()._load()

    # ------------------------------------------------------------------
    # The transaction of a step
    # ------------------------------------------------------------------

    def _groups(self, L: int, name: str, S: int) -> list[mp.Group]:
        return mp.groups(self.image.region(L, name), FLAGS[name], S, block_flags=MOE_BLOCKS if name == "moe_in" else None,
                         slots=self.SLOTS)

    def _meta(self, L: int, name: str, rg: InputRegion, m: np.ndarray) -> np.ndarray:
        if name == "sdown":  # (its panels in the side chunk: the experts' gate / up read moe_in's)
            m[M_XC0] = self.op.max_g - 1
        return m

    def _meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """(and per MoE layer its route object's and expert objects' templates, the combine's)"""
        return super()._meta_writes(S) + self.moe_steps.meta_writes(S)

    def phase_weights(self, seq: Sequence, phase: tuple[int, str], gi: int) -> None:
        """(``moe.steps``: a column-major image's tiles come with the runs)"""

    def _begin(self, seq: Sequence) -> None:
        self.moe_steps.route(seq)  # (the control packets' route; the routing's shim locks)

    def _gemv(self, seq: Sequence, st: StepPlan, phase: tuple[int, str]) -> None:
        if phase[1] in ("moe_in", "sdown"):  # (their inputs and outputs: the MoE operator phase's, ``moe.steps``)
            return
        super()._gemv(seq, st, phase)

    def _operator(self, seq: Sequence, st: StepPlan, L: int, name: str, weights: list[tuple[int, str]]) -> None:
        if name == "moe":
            self.moe_steps.build(seq, L, st.S, self._next(L), weights or None)
        else:
            super()._operator(seq, st, L, name, weights)

    def _qkv_out(self, seq: Sequence, c: int, L: int, S: int) -> None:
        """Column c's drains of a qkv phase (module docstring), per slot into its objects: q's heads, with ``Attn.ogate`` the
        gate's, then the parts of K and V (C objects of each, or of half an object's rows each: both in one)."""
        dev, chain, hd = self.dev, self.CHAIN, self.hd
        h, j = divmod(c, chain)
        reg = self.att_reg[(L, h)] + 4 * META
        qh, part = self.q_heads // chain, hd // chain
        for i in (0, 2) if self.at.ogate else (0,):
            seq.drain("C", c, dev.address("ACT", reg + i * SLOTS * XB + 2 * hd * qh * j), S * 2 * qh * hd,
                      (C_LEN // 2, S, XB // 4, C_LEN // 2))
        assert part % C_LEN == 0 or 2 * part == C_LEN, (hd, chain)
        dims = (C_LEN // 2, S, XB // 4, hd // 2) if part == C_LEN else (part // 2, 2, hd // 2, XB // 4)
        assert part <= C_LEN, part
        seq.drain("C", c, dev.address("ACT", reg + SLOTS * XB + 2 * part * j), S * 2 * 2 * part, dims)

    def _outputs(self, seq: Sequence, st: StepPlan, phase: tuple[int, str]) -> None:
        """The C drains of a GEMV phase (after its last group)."""
        L, name = phase
        S, h8, ffn = st.S, self.H // COLS, self.cfg.intermediate_size // COLS
        for c in range(COLS):
            if name == "qkv":
                self._qkv_out(seq, c, L, S)
            elif name == "o":
                self.values_to(seq, c, (L, "moe_in" if self.cfg.moe_layer(L) else "gate_up"), e0=h8 * c, n=h8, S=S)
            elif name == "gate_up":
                self.values_to(seq, c, (L, "down"), e0=ffn * c, n=ffn, S=S)
            elif name == "down":
                self.values_to(seq, c, self._next(L), e0=h8 * c, n=h8, S=S)
            else:
                self._logits_out(seq, c, S)

    # ------------------------------------------------------------------
    # Readbacks
    # ------------------------------------------------------------------

    def ffn_in(self, L: int, slot: int = 0) -> np.ndarray:
        """The residual stream after layer L's attention (its FFN's input, bf16 as fp32) in the last step, of a slot."""
        return self._read_input(self.inp[(L, "moe_in" if self.cfg.moe_layer(L) else "gate_up")][0], slot, self.H)
