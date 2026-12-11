"""The QSA gather's host model (``artlite.decode.qsa_gather``): a chain core's units, its F_ATT words, its compacted QSA
rows and its A control stream, as the helper's ``hgth`` builds them."""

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


def split(sel: np.ndarray, g: int, cap: int = 1 << 20) -> list[int] | None:
    """The chain's ranges of a sub-step in group g (``hgun``): core k the groups b[k] .. b[k + 1] - 1, a quarter of the
    units each (core k's from unit n k / 4 on, n the groups 0 .. g with a selected block, and g); None (each core its
    range of the masked form, ``attn256.AttnShape.bounds``) where a quarter has more than ``cap`` runs or n < 4. sel:
    as ``units``."""
    grp = sel[:, :g + 1].any(0)
    grp[g] = True
    idx = np.flatnonzero(grp)
    n = len(idx)
    if n < 4:
        return None
    s = [n * j // 4 for j in range(4)] + [n]
    if max(len(runs(list(idx[s[k]:s[k + 1]]))) for k in range(4)) > cap:
        return None
    return [0, *(int(idx[s[j]]) for j in (1, 2, 3)), g + 1]


def units(sel: np.ndarray, lo: int, hi: int, g: int, cap: int = 1 << 20) -> list[int]:
    """A chain core's units in its range lo .. hi - 1 (module docstring of ``qsa_gather``): sel (S, groups) uint8, per
    slot a byte a group (its blocks' bits); at most ``cap`` runs (the smallest gaps merged)."""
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


def header(words: np.ndarray, u: list[int], lo: int, hi: int, k: int) -> np.ndarray:
    """An F_ATT object's first ``HDR_WORDS`` words (int32) with the gather's units u of chain core k's range lo .. hi - 1."""
    w = np.array(words[:QG.HDR_WORDS], np.int32)
    n = len(u)
    w[PR.M_NASKIP] += 2 * (n - (hi - lo))
    w[A1.M_G0] = u[-1] - (n - 1)
    if k == 0:
        w[A1.M_GATT] = w[A1.M_G0] + n
    return w


def compact(sel: np.ndarray, u: list[int], row: int) -> np.ndarray:
    """The compacted QSA rows (S, row) uint8 of units u (sel: as ``units``): unit i's bytes at (G0 & 3) + i, the rest 0."""
    g0 = u[-1] - (len(u) - 1)
    out = np.zeros((len(sel), row), np.uint8)
    out[:, (g0 & 3) + np.arange(len(u))] = sel[:, u]
    return out


def entries(u: list[int], *, head: int, ring: int, T: int, k: int, nph: int, g: int, p: int, S: int,
            pkt: int) -> list[Entry]:
    """A round's data entries: its units' runs, (k = 0) group g's K and V objects, (the last core) its tails (the ring's
    records of positions p and p + S - 1, ``attn256.AttnShape.records``)."""
    out = [(head + A1.OBJS * T * x, A1.OBJS * T * n, pkt) for x, n in runs(u)]
    if k == 0:
        out.append((head + A1.OBJS * T * g, A1.OBJS * T, pkt))
    if k == nph - 1:
        rp, rl = p >> 3, (p + S - 1) >> 3
        out += [(ring + ((rl if t else rp) & 1) * T, T, pkt) for t in range(2 if S > 1 else 1)]
    return out


def stream(ents: list[Entry], base: int) -> np.ndarray:
    """The control stream (``CTL_BYTES`` / 4 uint32, zero past its blocks) of the data entries at device address base:
    block 0 (``qsa_gather.block0``), then the builder's blocks."""
    assert 1 <= len(ents) <= QG.ENTRIES, len(ents)
    sh, out = parity(QG.CID), np.zeros(QG.CTL_BYTES // 4, np.uint32)
    out[:QG.BLOCK0_WORDS - 1] = QG.block0(base)

    def ctl(reg: int, n: int) -> int:
        return parity(((n - 1) << 20) | (reg & 0xFFFFF))

    blocks = [ents[i:i + 3] for i in range(0, len(ents), 3)]
    push = [sh, ctl(txn.QUEUE[txn.MM2S][0], 1), QG.D_BDS[0]]
    for j, blk in enumerate(blocks, 1):
        w: list[int] = []
        for i in range(3):
            a, nbytes, pkt = blk[i] if i < len(blk) else (0, 0, 0)
            w += [sh, ctl(QG.bd_reg(QG.D_BDS[i]), 4), nbytes // 4, a & 0xFFFFFFFF, (a >> 32) | pkt, 0]
        if j < len(blocks):
            nxt, a = QG.B_BDS[(j + 1) & 1], base + QG.block_at(j + 1)
            w += [*push, sh, ctl(QG.bd_reg(nxt), 4), QG.BLOCK_WORDS, a & 0xFFFFFFFF, a >> 32, 0,
                  sh, ctl(txn.QUEUE[txn.MM2S][0], 1), nxt]
        else:
            w += [sh, ctl(QG.bd_reg(QG.D_BDS[len(blk) - 1], 4), 4), txn.BD_BURST_512B, txn.BD_AXCACHE, 0,
                  txn.BD_VALID | txn.shim_lock_bits(release=(QG.LOCK_DONE, 1)),
                  sh, ctl(txn.SHIM_LOCK0 + 16 * QG.LOCK_DONE, 1), 0, *push]
        assert len(w) == QG.BLOCK_WORDS
        o = QG.block_at(j) // 4
        out[o:o + len(w)] = w
    return out


def replay(words: np.ndarray, base: int) -> tuple[list[Entry], int, int]:
    """A stream (``stream``'s words at device address base) as the shim runs it: TileControl's writes and pushes, the A
    channel's tasks in queue order (a task: a BD and the ones it chains). Returns the data transfers (address, bytes,
    packet bits), LOCK_DONE's value after them, and the most tasks queued at once (the one that runs included)."""
    regs: dict[int, int] = {}
    queue = [None]  # (block 0: the host's task, its words at base)
    data: list[Entry] = []
    state, most = {"lock": 0}, 1
    bd0 = txn.SHIM_BD0 & 0xFFFFF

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
                queue.append(w[i + 2] & 0xF)
            if reg == (txn.SHIM_LOCK0 + 16 * QG.LOCK_DONE) & 0xFFFFF:
                state["lock"] = w[i + 2]
            i += 2 + k
        assert i == n

    while queue:
        t = queue.pop(0)
        if t is None:
            control(base, QG.BLOCK0_WORDS - 1)
            most = max(most, 1 + len(queue))
            continue
        i = t
        while True:
            w = bd(i)
            assert w[7] & txn.BD_VALID, (i, w)
            a = w[1] | (w[2] & 0xFFFF) << 32
            if i in QG.B_BDS:
                assert not w[2] & txn.BD_PACKET
                control(a, w[0])
                most = max(most, 1 + len(queue))
            else:
                data.append((a, 4 * w[0], w[2] & ~0xFFFF))
            if w[7] >> 13 & 0xF == QG.LOCK_DONE and w[7] >> 18 & 0x7F:
                state["lock"] += w[7] >> 18 & 0x7F
            if not w[7] & txn.BD_USE_NEXT:
                break
            i = w[7] >> 27 & 0xF
    return data, state["lock"], most
