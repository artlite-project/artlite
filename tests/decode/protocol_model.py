"""The host protocol model of the decode overlays: a step's transaction, decoded on the fake device
(``tests/txn_dump.py``'s), checked against what the cores' programs will take of it, without the NPU.

A column's X objects reach every core of the column that takes the X stream, and each of them walks the stream by its
own rules: a group's first object (a phase's metadata object, another core's object) says how many X and A objects
follow it, the core takes or skips them, the next object starts the next group. A host that pushes other counts than a
core takes, or two cores that count a group differently, hang the array (each core waits for an object that never
comes, or takes the next group's as its own). The model:

- ``stream_tasks``: the transaction's shim tasks per channel, as the firmware runs them (the BDs' words at each push);
- ``Streams``: per column the X objects that reach its cores (their metadata words, read from the fake device's
  buffers at the addresses the BDs read) and the A objects (counted: ``tile_bytes`` each), by the design's routes (a
  packet-switched stream's ids: a broadcast's, a shared A stream's pairs; control packets reach no core);
- ``MainCore``: the main core's program (``decode.cores``) on its trip counts as ``hbegin`` sets them
  (``design.hbegin.cc.jinja``): per group the X and A objects it takes;
- ``check``: every column's walk ends exactly at the end of its pushes (no group runs past them, none is left over).

What the model does not see: tasks the array pushes itself (an MoE layer's expert slabs, QSA's gathered cache groups:
``Sequence.device_task``), which the host's words do not show (their groups are counted as their metadata says), and
objects the NPU writes during the step (an expert object's items: its template's words, as the host wrote them).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from artlite import txn
from artlite.decode import counts
from artlite.decode import protocol as P
from artlite.operators.design import COLS


class ProtocolError(AssertionError):
    """A column's pushes and a core's walk of them disagree."""


# ----------------------------------------------------------------------------------------------------------------
# The transaction's shim tasks
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Task:
    """A shim task as pushed: its column, direction, channel, the BD's words (address, length in words, dims (n0, n1,
    s1, s2) or None, iteration (step, count) in words or None, packet id or None) and its repeat count."""

    col: int
    direction: int
    channel: int
    address: int
    words: int
    dims: tuple[int, int, int, int] | None
    iteration: tuple[int, int] | None
    packet: int | None
    repeat: int
    op: int  # (the push's operation index)


def stream_tasks(words: np.ndarray) -> list[Task]:
    """The shim tasks of a transaction in push order, each with its BD's words at the push (``txn.Txn.shim_bd``)."""
    w = np.ascontiguousarray(words, np.uint32)
    body = w[4:].tolist()
    bds: dict[tuple[int, int], list[int]] = {}
    queues = {reg: (d, ch) for d, regs in txn.QUEUE.items() for ch, reg in enumerate(regs)}
    out = []
    bdw = txn.BD_BYTES // 4
    for i, (p, op) in enumerate(txn.op_offsets(w[4:])):
        if op == txn.OP_BLOCKWRITE:
            addr = body[p + 2]
            col, row, reg = addr >> 25, (addr >> 20) & 0x1F, addr & 0xFFFFF
            if row != 0 or not txn.SHIM_BD0 <= reg < txn.SHIM_BD0 + txn.SHIM_BDS * txn.BD_BYTES:
                continue
            vals, w0 = body[p + 4:p + (body[p + 3] >> 2)], (reg - txn.SHIM_BD0) >> 2
            for j in range(0, len(vals), bdw) if w0 % bdw == 0 else ():  # (whole BDs: their words at once)
                bd = (w0 + j) // bdw
                if bd < txn.SHIM_BDS and j + bdw <= len(vals):
                    bds[(col, bd)] = vals[j:j + bdw]
            for j in range(len(vals)) if w0 % bdw else range(len(vals) // bdw * bdw, len(vals)):
                bd, k = divmod(w0 + j, bdw)
                if bd < txn.SHIM_BDS:
                    bds.setdefault((col, bd), [0] * bdw)[k] = vals[j]
        elif op == txn.OP_WRITE:
            addr, value = body[p + 2], body[p + 4]
            col, row, reg = addr >> 25, (addr >> 20) & 0x1F, addr & 0xFFFFF
            if row != 0 or reg not in queues:
                continue
            d, ch = queues[reg]
            b = bds[(col, value & 0xF)]
            if b[7] & txn.BD_USE_NEXT:
                raise ProtocolError(f"operation {i}: a chained BD (the model reads single BDs)")
            n0, n1 = b[3] >> 20, (b[4] >> 20) & 0x3FF
            dims = (n0, n1, (b[4] & 0xFFFFF) + 1, (b[5] & 0xFFFFF) + 1) if n0 else None
            it = ((b[6] & 0xFFFFF) + 1, ((b[6] >> 20) & 0x3F) + 1) if b[6] else None
            out.append(Task(col, d, ch, b[1] | (b[2] & 0xFFFF) << 32, b[0], dims, it,
                            (b[2] >> 19) & 0x1F if b[2] & txn.BD_PACKET else None, ((value >> 16) & 0xFF) + 1, i))
    return out


# ----------------------------------------------------------------------------------------------------------------
# The objects that reach the cores
# ----------------------------------------------------------------------------------------------------------------


class Memory:
    """The fake device's buffers by device address (``txn.device_address`` of their ``paddr``)."""

    def __init__(self, buffers: list[object]):
        bs = sorted({id(b): b for b in buffers}.values(), key=lambda b: b.paddr)
        self.starts = np.array([b.paddr + txn.DDR_AIE_ADDR_OFFSET for b in bs], np.int64)
        self.ends = self.starts + np.array([b.size for b in bs], np.int64)
        self.arrays = [b.map() for b in bs]

    def words(self, addresses: np.ndarray) -> np.ndarray:
        """The int32 words at device addresses (word-aligned); a word in no buffer is an error."""
        a = np.asarray(addresses, np.int64).ravel()
        k = np.searchsorted(self.starts, a, side="right") - 1
        bad = (k < 0) | (a + 4 > self.ends[np.maximum(k, 0)])
        if bad.any():
            raise ProtocolError(f"a stream reads {int(bad.sum())} words outside every buffer (first {hex(a[bad][0])})")
        out = np.empty(a.size, np.int32)
        order = np.argsort(k, kind="stable")
        cuts = np.searchsorted(k[order], np.arange(len(self.arrays) + 1))
        for j, arr in enumerate(self.arrays):
            sel = order[cuts[j]:cuts[j + 1]]
            if sel.size:
                out[sel] = arr[:arr.size // 4 * 4].view(np.int32)[(a[sel] - self.starts[j]) >> 2]
        return out.reshape(np.shape(addresses))


class Stream:
    """One column's stream as its cores see it: the tasks that reach it, their words back to back."""

    def __init__(self, tasks: list[Task]):
        self.tasks = tasks
        # (per task: address, words, dims n0 n1 s1 s2 (none: one row of its words), iteration step and count, repeat)
        self.par = np.array([(t.address, t.words, *(t.dims or (t.words, 1, 0, 0)), *(t.iteration or (0, 1)), t.repeat)
                             for t in tasks], np.int64).reshape(-1, 9)
        self.ends = np.cumsum(self.par[:, 1] * self.par[:, 8])
        self.n_words = int(self.ends[-1]) if tasks else 0

    def _at(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Device addresses of the stream's words w, their indices i in their task's repeat, its words and row (n0)."""
        j = np.searchsorted(self.ends, w, side="right")
        address, words, n0, n1, s1, s2, step, count, repeat = self.par[j].T
        r, i = np.divmod(w - (self.ends[j] - words * repeat), words)
        return address + 4 * (i % n0 + i // n0 % n1 * s1 + i // (n0 * n1) * s2 + step * (r % count)), i, words, n0

    def addresses(self, w: np.ndarray) -> np.ndarray:
        """Device addresses of the stream's words w."""
        w = np.asarray(w, np.int64)
        return self._at(w.ravel())[0].reshape(w.shape)

    def runs(self, w0: np.ndarray, n: int) -> np.ndarray:
        """Device addresses of the n stream words from each of w0 on ((len(w0), n)): from the first one's where the n
        words lie in one row of its task's repeat (contiguous), else word by word."""
        w0 = np.asarray(w0, np.int64)
        a0, i, words, n0 = self._at(w0)
        out = a0[:, None] + 4 * np.arange(n)
        split = (i % n0 + n > n0) | (i + n > words)
        if split.any():
            out[split] = self.addresses(w0[split, None] + np.arange(n))
        return out


@dataclasses.dataclass
class Streams:
    """Per column the X objects' metadata words ((n, META) int32) and the A objects' count, of one transaction."""

    x: list[np.ndarray]
    a: list[int]
    x_tasks: list[list[Task]]
    a_tasks: list[list[Task]]

    @classmethod
    def of(cls, op: object, words: np.ndarray, mem: Memory) -> Streams:
        tasks = stream_tasks(words)
        x_tasks: list[list[Task]] = [[] for _ in range(COLS)]
        a_tasks: list[list[Task]] = [[] for _ in range(COLS)]
        packet = getattr(op, "PACKET", {})
        for t in tasks:
            for name, per in (("X", x_tasks), ("A", a_tasks)):
                if (t.direction, t.channel) == op.ENDPOINTS[name]:
                    for c in _destinations(op, name, t, packet):
                        per[c].append(t)
        xb = P.XB // 4
        xs = []
        for c in range(COLS):
            s = Stream(x_tasks[c])
            if s.n_words % xb:
                raise ProtocolError(f"column {c}: X pushes {s.n_words * 4} bytes, not whole X objects of {P.XB}")
            n = s.n_words // xb
            xs.append(mem.words(s.runs(np.arange(n) * xb, P.META)) if n else np.zeros((0, P.META), np.int32))
        tb = op.tile_bytes // 4
        a = []
        for c in range(COLS):
            nw = sum(t.words * t.repeat for t in a_tasks[c])
            if nw % tb:
                raise ProtocolError(f"column {c}: A pushes {nw * 4} bytes, not whole A objects of {op.tile_bytes}")
            a.append(nw // tb)
        return cls(xs, a, x_tasks, a_tasks)


def _destinations(op: object, stream: str, t: Task, packet: dict[str, int]) -> list[int]:
    """The columns whose cores a task of a stream reaches (``decode.design``'s routes: a stream's own packet id its column,
    the broadcast's every column, a shared A stream's pair both columns; on a packet-switched stream a task without
    a header (control packets) reaches no core)."""
    if stream not in packet:
        return [t.col]
    if t.packet == packet[stream]:
        return [t.col]
    if stream == "X" and getattr(op, "bcast", False) and t.packet == P.BC_ID:
        return list(range(COLS))
    if stream == "A" and t.packet is not None and P.AB_ID <= t.packet < P.AB_ID + len(op.a_bcast):
        return list(op.a_bcast[t.packet - P.AB_ID])
    if t.packet is None:
        return []
    raise ProtocolError(f"operation {t.op}: a task of column {t.col}'s {stream} stream with packet id {t.packet}: no "
                        f"route of the design")


# ----------------------------------------------------------------------------------------------------------------
# The cores' walks: per X object, the X and A objects of its group (the object itself counted in)
# ----------------------------------------------------------------------------------------------------------------


def _ceil_shift(n: int, s: int) -> int:
    return (n + (1 << s) - 1) >> s


@dataclasses.dataclass
class Group:
    """The objects of an X object's group as a core takes them: X (the object itself counted in), A; ``device``: its A
    objects are the array's own tasks (an expert object's), which the host's words do not show."""

    x: int
    a: int
    device: bool = False


class MainCore:
    """The main core's walk: ``begin`` / ``hbegin`` (``design.main``, ``design.hbegin``) set the trip counts of the
    program's loops (``decode.cores``), which take the X and A objects counted here. One per column: it keeps the state
    words that outlive an object (a token object's cache objects S_NAS, the step's parts S_PARTS)."""

    def __init__(self, op: object, col: int):
        self.op, self.col = op, col
        self.c = P.consts(rpost=op.rot and op.post, ink=op.ink, hc=bool(op.hc))
        self.nas = [0] * P.N_TOK
        self.parts = 0
        self._phases: dict[tuple[bytes, int], Group] = {}  # (a phase's walk: of its words and the step's parts)

    def group(self, m: np.ndarray) -> Group:
        op, c, f = self.op, self.c, int(m[P.M_FLAGS])
        if not f & c["F_MAIN"]:  # (another core's object: begin's skip counts)
            nskip, naskip = int(m[P.M_SKIP]), int(m[P.M_NASKIP])
            x, a = 1 + nskip, 0
            if op.ink:
                negrp = int(m[c["M_EGRP"]])
                x += negrp
                a += negrp * int(m[c["M_EGA"]]) + int(m[c["M_ETAIL"]])
            if op.tok and f & c["F_TOK"]:
                self.nas[int(m[P.M_TOK_KIND])] = int(m[P.M_TOK_NG + self.col])
                if op.ink and int(m[P.M_TOK_KIND]) == 0:
                    self.parts = int(m[c["M_TOK_PARTS"]])
            elif op.tok and naskip < 0:
                naskip = self.nas[-1 - naskip]
            return Group(x, a + naskip)
        if f & c["F_LOADR"]:
            return Group(1, 0)
        if op.moe and f & c["F_ROUTE"]:
            return Group(1, 0)
        if op.moe and f & c["F_EXPERT"]:
            return Group(1, 0, device=True)
        key = (m.tobytes(), self.parts)
        if key not in self._phases:
            self._phases[key] = self._phase(m, f)
        return self._phases[key]

    def _phase(self, m: np.ndarray, f: int) -> Group:
        """``hbegin`` on a phase's metadata, then the program's loops (``decode.cores``)."""
        op, c = self.op, self.c
        S, slots, packed, rot, post, states, hc, ink, moe = (int(m[P.M_NS]), op.slots, op.packed, op.rot, op.post,
                                                             op.states, op.hc, op.ink, op.moe)
        ls8 = slots >= 8
        nx = int(m[P.M_NX])
        lp = counts.input_lper(packed=packed, slots=slots, moe=moe, sp=counts.input_sp(slots))({"m": m}) if packed else 0
        nxs = 1 << lp
        if rot and f & c["F_PSQ"]:
            nx -= nxs
        ncf = nhg = nink = npart = niqb = 0
        if states and f & c["F_STATES"]:
            nxs = 1
            ncf = (1 + (S > 4) if hc and ls8 else 1) if f & c["F_COEF"] else 0
        if hc and f & c["F_HMIX"]:
            nhg = 1 if S == 1 else hc << (1 if ls8 and S > 4 else 0)
        if ink and f & c["F_INK"]:
            nink = 1
            npart = self.parts & 15 if self.parts else 1
            niqb = 1 if (int(m[c["M_INKN"]]) >> 12) & 15 else 0
        nt = int(m[P.M_NT])
        nps = 0
        if post:
            nps = int(bool(f & c["F_POST"]) or (rot and f & (c["F_RPS"] | c["F_RUPD"]) == c["F_RPS"] | c["F_RUPD"]))
        nno = nxp = 0
        if f & (c["F_NORM"] | (c["F_POST"] if post else 0)):
            nno = -(-nx // op.nx_per_norm)
        else:
            nxp = _ceil_shift(nx, lp) if packed else nx
        if states and f & c["F_STATES"]:
            nno = 1 if f & c["F_NORM"] else 0
            nxp = nx - ncf - nhg if hc else (0 if f & c["F_NORM"] else nx)
        nhi = nha = nhc = 0
        nsub = 1  # (moe: the object's own pass)
        if hc and m[c["M_HCOMB"]]:
            nhi, nha, nhc = int(m[c["M_HNI"]]), int(m[c["M_HNA"]]), int(m[c["M_HNC"]])
            nxp, nsub = 0, 0
        if hc:
            nhi += ncf + nhg
        if ink and f & c["F_BLEND"]:
            nxs, nxp, nno = 1, 1, 0
        nra = nrx = nrp = npq = naskip = 0
        if rot:
            nrot = int(m[c["M_NRA"]])
            nt -= nrot
            npq = int(bool(f & c["F_PSQ"]))
            if f & c["F_ROTE"]:
                nra = nrot
            if f & c["F_ROTX"]:
                n = int(m[c["M_RGN"]])
                wide = c["F_RACT"] | ((c["F_RPOST"] | c["F_RSLOT"]) if post else 0)
                per = 16 >> (slots.bit_length() - 1 - lp) >> (1 if f & wide else 0)
                if post:
                    naskip, nt = nt, 0
                    nrx = (int(m[P.M_NX]) >> lp) - nps
                else:
                    nrx = int(m[P.M_NX]) >> lp
                nxp = nno = 0
                nrp = (min(n, per) + 1) >> 1
        # (nbegin: per norm-weight object the input objects under it, the strips each takes; F_STATES: all of them)
        xn, xd = 0, 0
        for _ in range(nno if op.norm_objs else 0):
            n = min(op.nx_per_norm, nx - xd)
            k = (nx if states and f & c["F_STATES"] else _ceil_shift(n, nxs.bit_length() - 1)) if packed else n
            xn += k
            xd += k * nxs
        if nno and not op.norm_objs:
            raise ProtocolError(f"a phase with norm-weight objects (flags {f:#x}) in a design without their path")
        ccoef = ncf if states and not hc else 0
        x = 1 + nps + nhi + ccoef + npq + xn + nxp + nha * nhc + nink * npart + nrx
        a = nno + (nsub if moe else 1) * nt + nha + nink * (1 + niqb) + nra + nrx * nrp + naskip
        return Group(x, a)


class ModelCore:
    """A model core's walk of its column's X stream (and A stream: ``takes_a``) as its ``begin`` counts the objects of
    another core's group: the main core's phases in the main core's order, the other model cores' objects by M_SKIP.
    ``group`` returns None for the core's own objects (its own work: their counts are the main core's skip words)."""

    name = "model core"
    takes_a = False

    def __init__(self, consts: dict[str, int]):
        self.c = consts
        self.inside = False  # (within its own step: after its own object, until the next main phase)
        self._phases: dict[object, Group] = {}  # (a phase's walk by its words)

    def group(self, m: np.ndarray) -> Group | None:
        c, f = self.c, int(m[P.M_FLAGS])
        if f & c["F_MAIN"]:
            return Group(1, 0) if f & c["F_LOADR"] else self.phase(m, f)
        if self.own(f):
            return None
        return Group(1 + int(m[P.M_SKIP]), 0)

    def own(self, f: int) -> bool:
        return bool(f & self.c["F_ATT"])

    def phase(self, m: np.ndarray, f: int) -> Group:
        raise NotImplementedError


class XCore(ModelCore):
    """A core that takes X only: a phase's input objects (``counts.PhaseSkip.inputs``, as the design renders it)."""

    def __init__(self, name: str, consts: dict[str, int], skip: counts.PhaseSkip, *, own: tuple[str, ...]):
        super().__init__(consts)
        self.name, self.skip, self.own_flags = name, skip, own

    def own(self, f: int) -> bool:
        return any(f & self.c[n] for n in self.own_flags)

    def phase(self, m: np.ndarray, f: int) -> Group:
        key = m.tobytes()
        if key not in self._phases:
            self._phases[key] = Group(1 + self.skip.input_objects(m), 0)
        return self._phases[key]


class NormCore(ModelCore):
    """A core that takes X and A (an attention core): a phase's objects in the main core's order
    (``counts.PhaseSkip.counts``, as the design renders it); tok: the token objects' (an ink design's: the step's parts,
    which its F_INK phases' history objects follow)."""

    takes_a = True

    def __init__(self, name: str, consts: dict[str, int], skip: counts.PhaseSkip, *, tok: bool = False,
                 conv: int = 0):
        super().__init__(consts)
        self.name, self.skip, self.tok, self.conv = name, skip, tok, conv
        self.nparts = 1

    def group(self, m: np.ndarray) -> Group | None:
        f = int(m[P.M_FLAGS])
        if self.tok and not f & self.c["F_MAIN"] and f & self.c["F_TOK"]:
            if self.skip.states and int(m[P.M_TOK_KIND]) == 0:
                parts = int(m[self.c["M_TOK_PARTS"]])
                self.nparts = parts & 15 if parts else 1
            return Group(1, 0)
        return super().group(m)

    def own(self, f: int) -> bool:
        return bool(f & self.c["F_ATT"]) or bool(self.conv and f & self.conv)

    def phase(self, m: np.ndarray, f: int) -> Group:
        key = (m.tobytes(), self.nparts)
        if key not in self._phases:
            x, a = self.skip.counts(m, nparts=self.nparts)
            self._phases[key] = Group(1 + x, a)
        return self._phases[key]


def model_cores(op: object) -> list[ModelCore]:
    """The model cores of a column of ``op``'s design that take its X stream, each with its walk's rules (the design's
    ``PhaseSkip``, which its cores' source renders)."""
    from artlite.decode import attn as decode_attn
    from artlite.decode import attn256
    from artlite.decode.attn256_design import Attn256DecodeOperator
    from artlite.decode.attn_operator import AttentionDecodeOperator
    from artlite.decode.dflash import core as dflash_core

    out: list[ModelCore] = []
    if isinstance(op, AttentionDecodeOperator) and op.attn is not None:
        sh = op.attn
        cs = decode_attn.consts(ink=sh.ink, states=sh.states)
        out.append(NormCore("attention", cs, op.attn_skip, tok=True, conv=sh.conv.flag if sh.conv is not None else 0))
    if isinstance(op, Attn256DecodeOperator) and op.attn is not None:
        out.append(NormCore("attention", attn256.consts(), op.attn_skip))
    gdn = getattr(op, "gdn", None)
    if gdn is not None:
        from models.qwen35 import gdn as qgdn

        cs = qgdn.consts()
        out.append(XCore("GDN", cs, op.phase_skip(), own=("F_GDN",) if gdn.slots == 8 else ()))
    if isinstance(op, dflash_core.DFlashOperator):
        cs = dflash_core.consts()
        out.append(NormCore("dflash attention", cs, op.phase_skip()))
        out.append(XCore("dflash residual" if op.shape.spine else "dflash conv", cs, op.phase_skip(), own=("F_CV",)))
    return out


# ----------------------------------------------------------------------------------------------------------------
# The check
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Walk:
    """A column's walk: the groups (X object index, the main core's Group), the objects pushed."""

    col: int
    groups: list[tuple[int, Group]]
    x: int
    a: int


def check(op: object, words: np.ndarray, mem: Memory, *, cores: list[ModelCore] | None = None,
          state: dict[int, tuple[MainCore, list[ModelCore]]] | None = None) -> list[Walk]:
    """Walk every column's X stream of a transaction (``words``) by the main core's counts, check that each model core
    counts every group of another core alike, and that the walk ends exactly at the end of the column's X and A pushes
    (but for an expert object's A objects: the array's own). ``state``: the cores' walks per column across the
    transactions of a run (the token objects' words outlive a step); returns the walks."""
    st = Streams.of(op, words, mem)
    out = []
    for c in range(COLS):
        if state is not None and c in state:
            main, mcs = state[c]
        else:
            main, mcs = MainCore(op, c), model_cores(op) if cores is None else cores
            if state is not None:
                state[c] = (main, mcs)
        X, xi, ai, device, groups = st.x[c], 0, 0, False, []
        while xi < len(X):
            m = X[xi]
            g = main.group(m)
            main_phase = bool(m[P.M_FLAGS] & P.F_MAIN)
            for mc in mcs:
                if main_phase:
                    mc.inside = False
                h = mc.group(m)
                if h is None:  # (its own object: its step's objects follow, which it takes by its own rules)
                    mc.inside = True
                    continue
                if mc.inside and not main_phase:  # (an object of another core within the core's own step: the
                    # attention's raw K / V objects and the cache objects of its step, taken by it in its order)
                    continue
                # (another core's group: its A objects may be the attention's to take within its own step, the cache
                # objects of a token object; only the X objects compare)
                if h.x != g.x or (mc.takes_a and main_phase and not g.device and h.a != g.a):
                    raise ProtocolError(f"column {c}, X object {xi} (flags {int(m[P.M_FLAGS]):#x}): the main core takes "
                                        f"{g.x} X and {g.a} A objects, the {mc.name} core {h.x} X and {h.a} A")
            groups.append((xi, g))
            xi += g.x
            ai += g.a
            device |= g.device
        if xi != len(X):
            raise ProtocolError(f"column {c}: the last group runs past the X pushes ({xi} objects of {len(X)})")
        if ai != st.a[c] and not device:
            raise ProtocolError(f"column {c}: the main core takes {ai} A objects, the host pushes {st.a[c]}")
        out.append(Walk(c, groups, len(X), st.a[c]))
    return out


@contextmanager
def checked(op: object, log: list[Exception] | None = None) -> Iterator[None]:
    """Within: every dispatch of ``op``'s fake program (``txn_dump.fake_npu``'s, attached) checked (``check``) on its
    buffers; an error raised at the dispatch, or (``log``) collected."""
    k = op._program._kernel()
    real = k.dispatch
    state: dict[int, tuple[MainCore, list[ModelCore]]] = {}

    def dispatch(insts: object, buffers: list[object], **kw: object) -> None:
        w = insts.map().view(np.uint32)[int(kw.get("instr_offset", 0)) // 4:]
        words = w[:int(w[3]) // 4].copy()
        try:
            check(op, words, Memory(buffers), state=state)
        except ProtocolError as e:
            if log is None:
                raise
            log.append(e)
        real(insts, buffers, **kw)

    k.dispatch = k.dispatch_async = dispatch
    try:
        yield
    finally:
        k.dispatch, k.dispatch_async = real, real
