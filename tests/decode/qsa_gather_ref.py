"""The QSA gather's host model (``artlite.decode.qsa_gather``): a chain core's units, its F_ATT words, its compacted QSA
rows and its A control stream, as the helper's ``hgun`` and ``hgth`` build them."""

import itertools

import numpy as np

from artlite import txn
from artlite.decode import attn256 as A1
from artlite.decode import protocol as PR
from artlite.decode import qsa_gather as QG
from artlite.operators.fused.ctrlpkt import parity

Entry = tuple[int, int, int]  # (device address, bytes, word 2's packet bits)


def runs(units: list[int]) -> list[tuple[int, int]]:
    """Sorted groups -> their runs (first, count) of consecutive groups."""
    out: list[tuple[int, int]] = []
    for x in units:
        if out and out[-1][0] + out[-1][1] == x:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((x, 1))
    return out


def units(sel: np.ndarray, lo: int, hi: int, g: int, cap: int = 1 << 20) -> list[int]:
    """A chain core's units in its range lo .. hi - 1 read as whole groups (module docstring of ``qsa_gather``): sel
    (S, groups) uint8, per slot a byte a group (its blocks' bits); at most ``cap`` runs (the smallest gaps merged)."""
    u = [x for x in range(lo, hi) if sel[:, x].any()]
    if lo <= g < hi and (not u or u[-1] != g):
        u.append(g)
    rs = runs(u or [lo])
    while len(rs) > cap:
        t = min(b[0] - a[0] - a[1] for a, b in itertools.pairwise(rs))
        out = [rs[0]]
        for x, n in rs[1:]:
            if x - out[-1][0] - out[-1][1] <= t:
                out[-1] = (out[-1][0], x + n - out[-1][0])
            else:
                out.append((x, n))
        rs = out
    return [x for x0, n in rs for x in range(x0, x0 + n)]


def core_runs(sel: np.ndarray, lo: int, hi: int, g: int, cap: int = 1 << 20) -> list[tuple[int, int]]:
    """A chain core's runs of units (first, count) as ``hgth`` reads them (``units``)."""
    return runs(units(sel, lo, hi, g, cap))


def vgroups(rs: list[tuple[int, int]]) -> tuple[int, int]:
    """Runs' (``core_runs``) virtual groups n and G0 = their last group - (n - 1)."""
    n = sum(b for _, b in rs)
    return n, rs[-1][0] + rs[-1][1] - 1 - (n - 1)


def header(words: np.ndarray, rs: list[tuple[int, int]], lo: int, hi: int, k: int) -> np.ndarray:
    """An F_ATT object's first ``HDR_WORDS`` words (int32) with the gather's runs of chain core k's range lo .. hi - 1."""
    w = np.array(words[:QG.HDR_WORDS], np.int32)
    n, g0 = vgroups(rs)
    w[PR.M_NASKIP] += 2 * (n - (hi - lo))
    w[A1.M_G0] = g0
    if k == 0:
        w[A1.M_GATT] = g0 + n
    return w


def unit_bytes(sel: np.ndarray, rs: list[tuple[int, int]]) -> np.ndarray:
    """The units' bytes (S, n) of each slot (sel: as ``units``)."""
    return np.stack([sel[:, x] for a, b in rs for x in range(a, a + b)], 1).astype(np.uint8)


def compact(sel: np.ndarray, rs: list[tuple[int, int]], row: int) -> np.ndarray:
    """The compacted QSA rows (S, row) uint8 of the runs (sel: as ``units``): unit i's bytes at (G0 & 3) + i, the rest
    0."""
    n, g0 = vgroups(rs)
    out = np.zeros((len(sel), row), np.uint8)
    out[:, (g0 & 3) + np.arange(n)] = unit_bytes(sel, rs)
    return out


def entries(rs: list[tuple[int, int]], *, head: int, ring: int, T: int, k: int, nph: int, g: int, p: int, S: int,
            pkt: int) -> list[Entry]:
    """A round's data entries: its runs' groups' K and V objects, (k = 0) group g's, (the last core) its tails (the
    ring's records of positions p and p + S - 1, ``attn256.AttnShape.records``)."""
    out = [(head + A1.OBJS * T * a, A1.OBJS * T * b, pkt) for a, b in rs]
    if k == 0:
        out.append((head + A1.OBJS * T * g, A1.OBJS * T, pkt))
    if k == nph - 1:
        rp, rl = p >> 3, (p + S - 1) >> 3
        out += [(ring + ((rl if t else rp) & 1) * T, T, pkt) for t in range(2 if S > 1 else 1)]
    return out


def _coalesce(rd: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Reads (address, bytes) with each one that continues the one before merged into it."""
    out: list[tuple[int, int]] = []
    for a, n in rd:
        if out and out[-1][0] + out[-1][1] == a:
            out[-1] = (out[-1][0], out[-1][1] + n)
        else:
            out.append((a, n))
    return out


def reads(ents: list[Entry]) -> list[tuple[int, int]]:
    """The data entries' reads (address, bytes) in order, contiguous ones merged."""
    return _coalesce([(a, n) for a, n, _ in ents])


def stream(ents: list[Entry], base: int) -> np.ndarray:
    """The control stream (``CTL_BYTES`` / 4 uint32, zero past its blocks) of the data entries at device address base:
    block 0 (``qsa_gather.block0``), then the builder's blocks."""
    assert 1 <= len(ents) <= QG.ENTRIES, len(ents)
    sh, out = parity(QG.CID), np.zeros(QG.CTL_BYTES // 4, np.uint32)
    out[:QG.BLOCK0_LEN] = QG.block0(base)
    cw = QG.const_words()
    tpl = [cw[QG.ENTRY_WORDS * i:QG.ENTRY_WORDS * (i + 1)] for i in range(QG.PER_BLOCK + 1)]  # (the entries', none)
    ends = [cw[(QG.GW_NEXT - QG.GW_ENTRY) + 8 * i:(QG.GW_NEXT - QG.GW_ENTRY) + 8 * (i + 1)] for i in range(2)]
    blocks = [ents[i:i + QG.PER_BLOCK] for i in range(0, len(ents), QG.PER_BLOCK)]
    for j, blk in enumerate(blocks, 1):
        w: list[int] = []
        for i in range(QG.PER_BLOCK):
            if i >= len(blk):
                w += tpl[QG.PER_BLOCK]
                continue
            a, nbytes, pkt = blk[i]
            e = list(tpl[i])
            e[2:5] = [nbytes // 4, a & 0xFFFFFFFF, (a >> 32) | pkt]
            if j == len(blocks) and i == len(blk) - 1:  # (the last entry: LOCK_DONE by DONE)
                e[10] |= QG.REL_DONE
            w += e
        t = list(ends[(j + 1) & 1])
        if j < len(blocks):
            a = base + QG.block_at(j + 1)
            t[3:5] = [a & 0xFFFFFFFF, a >> 32]
        w += t if j < len(blocks) else QG.last_end(t)
        assert len(w) == QG.BLOCK_WORDS and w[0] == sh
        o = QG.block_at(j) // 4
        out[o:o + len(w)] = w
    return out


def replay(words: np.ndarray, base: int) -> tuple[list[Entry], list[tuple[int, int]], int, int]:
    """A stream (``stream``'s words at device address base) as the shim runs it: TileControl's writes and pushes, the A
    channel's tasks in queue order (a task: a linear BD). Returns the data entries (address, bytes,
    packet bits), their reads (``reads``), LOCK_DONE's value after them and the most tasks queued at once past the one
    that runs."""
    regs: dict[int, int] = {}
    queue: list[tuple[int | None, int]] = [(None, 1)]  # (block 0: the host's task, its words at base)
    data: list[Entry] = []
    rd: list[tuple[int, int]] = []
    state, most = {"lock": 0}, 0
    bd0 = txn.SHIM_BD0 & 0xFFFFF
    lock_reg = (txn.SHIM_LOCK0 + 16 * QG.LOCK_DONE) & 0xFFFFF

    def bd(i: int) -> list[int]:
        return [regs.get(bd0 + txn.BD_BYTES * i + 4 * w, 0) for w in range(8)]

    def control(at: int, n: int) -> None:
        o = (at - base) // 4
        assert 0 <= o and o + n <= len(words), (at, n)
        w, i = [int(x) for x in words[o:o + n]], 0
        while i < n:
            assert w[i] == parity(QG.CID), (i, hex(w[i]))
            h = w[i + 1]
            assert h == parity(h & 0x7FFFFFFF), hex(h)
            k, reg = ((h >> 20) & 3) + 1, h & 0xFFFFF
            for j in range(k):
                regs[reg + 4 * j] = w[i + 2 + j]
            if reg == txn.QUEUE[txn.MM2S][0] & 0xFFFFF:
                queue.append((w[i + 2] & 0xF, ((w[i + 2] >> 16) & 0xFF) + 1))
            if reg == lock_reg:
                state["lock"] = w[i + 2]
            i += 2 + k
        assert i == n

    while queue:
        t, rep = queue.pop(0)
        if t is None:
            control(base, QG.BLOCK0_LEN)
            most = max(most, len(queue))
            continue
        w = bd(t)
        assert w[7] & txn.BD_VALID and not w[7] & txn.BD_USE_NEXT, (t, w)
        a = w[1] | (w[2] & 0xFFFF) << 32
        if t in QG.B_BDS:
            assert not w[2] & txn.BD_PACKET and rep == 1 and not w[3] >> 20
            control(a, w[0])
            most = max(most, len(queue))
        else:
            assert rep == 1 and not w[3] >> 20, (t, rep, w)  # (one linear task)
            data.append((a, 4 * w[0], w[2] & ~0xFFFF))
            rd.append((a, 4 * w[0]))
        if w[7] >> 13 & 0xF == QG.LOCK_DONE and w[7] >> 18 & 0x7F:
            state["lock"] += rep * (w[7] >> 18 & 0x7F)
    return data, _coalesce(rd), state["lock"], most
