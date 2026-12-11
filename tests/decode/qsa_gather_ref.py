"""The QSA gather's host model (``artlite.decode.qsa_gather``): a chain core's units, its F_ATT words, its compacted QSA
rows and its A control stream, as the helper's ``hgun`` and ``hgth`` build them."""

import itertools

import numpy as np

from artlite import txn
from artlite.decode import attn256 as A1
from artlite.decode import protocol as PR
from artlite.decode import qsa_gather as QG
from artlite.operators.fused.ctrlpkt import parity

Entry = tuple[int, int, int, int]  # (device address, bytes, word 2's packet bits, a walk's d2 in bytes or 0)


def runs(units: list[int]) -> list[tuple[int, int]]:
    """Sorted groups -> their runs (first, count) of consecutive groups."""
    out: list[tuple[int, int]] = []
    for x in units:
        if out and out[-1][0] + out[-1][1] == x:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((x, 1))
    return out


def _or(sel: np.ndarray) -> np.ndarray:
    """A group's byte of the sub-step's slots (sel: as ``units``) ORed: its blocks any slot selected."""
    return np.bitwise_or.reduce(sel, axis=0)


def _half(b: int) -> bool:
    """Whether a group of ORed byte b is a half group (its selected blocks in one pair)."""
    return bool(b) and not (b & 15 and b >> 4)


def split(sel: np.ndarray, g: int, cap: int = 1 << 20, pairs: bool | None = None) -> list[int] | None:
    """The chain's ranges of a sub-step in group g (``hgun``): core k the groups b[k] .. b[k + 1] - 1, a quarter of the
    pairs each (core k's from pair n k / 4 on, n the pairs of the groups 0 .. g with a selected block, and g whole; a
    half group's one, ``qsa_gather.PAIRS``; without pairs a group's one); None (each core its range of the masked form,
    ``attn256.AttnShape.bounds``) where a quarter's entries would be more than ``cap`` (by pairs: its runs of whole
    groups and half its half groups; without pairs: its runs of groups) or n < 8 (without pairs: 4). sel: as
    ``units``."""
    pairs = QG.PAIRS if pairs is None else pairs
    ob = _or(sel[:, :g + 1])
    grp = ob != 0
    grp[g] = True
    idx = np.flatnonzero(grp)
    whole = {int(x) for x in idx if not pairs or x == g or not _half(int(ob[x]))}
    w = np.array([1 + (pairs and int(x) in whole) for x in idx])
    n, cum = int(w.sum()), np.concatenate([[0], np.cumsum(w)])
    if n < (8 if pairs else 4):
        return None
    s = [0, *(int(np.searchsorted(cum, n * j // 4, side="right")) - 1 for j in (1, 2, 3)), len(idx)]
    for k in range(4):
        q = [int(x) for x in idx[s[k]:s[k + 1]]]
        if 2 * len(runs([x for x in q if x in whole])) + sum(x not in whole for x in q) > 2 * cap:
            return None
    return [0, *(int(idx[s[j]]) for j in (1, 2, 3)), g + 1]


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


def pair_units(sel: np.ndarray, lo: int, hi: int, g: int, far: int = QG.PAIR_GROUPS) -> list[tuple[int, int]]:
    """A chain core's units in its range lo .. hi - 1 by pairs (``hgth``'s scan): runs of whole groups (first, count)
    and units of two pairs (2 ga + pa, -(2 gb + pb) - 1): a half group's pair with the next half group's at most far
    groups on; a half group left over its group's pairs 0 and 1 (its first ga, gb = ga); g whole, the last."""
    ob = _or(sel)
    out: list[tuple[int, int]] = []
    last, pend = -2, -1
    for x in range(lo, hi):
        if not ob[x] and x != g:
            continue
        if x != g and _half(int(ob[x])):
            h = 2 * x + int(ob[x] >> 4 != 0)
            if pend < 0:
                pend = h
                continue
            f = x - (pend >> 1) > far
            out.append((pend & ~1, -(pend | 1) - 1) if f else (pend, -h - 1))
            pend, last = h if f else -1, -2
            continue
        if x == g and pend >= 0:
            out.append((pend & ~1, -(pend | 1) - 1))
            pend = last = -2
        if x == last + 1:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((x, 1))
        last = x
    if pend >= 0:
        out.append((pend & ~1, -(pend | 1) - 1))
    return out


def core_entries(sel: np.ndarray, lo: int, hi: int, g: int, cap: int = 1 << 20, pairs: bool | None = None,
                 far: int = QG.PAIR_GROUPS) -> list[tuple[int, int]]:
    """A chain core's units as ``hgth`` reads them: by pairs (``pair_units``) where they are some and at most cap
    entries, else its groups whole (``units``' runs)."""
    if QG.PAIRS if pairs is None else pairs:
        e = pair_units(sel, lo, hi, g, far)
        if 0 < len(e) <= cap:
            return e
    return runs(units(sel, lo, hi, g, cap))


def vgroups(ents: list[tuple[int, int]]) -> tuple[int, int]:
    """Entries' (``core_entries``) virtual groups n and G0 = their last group - (n - 1)."""
    n = sum(b if b > 0 else 1 for _, b in ents)
    return n, max(a + b - 1 if b > 0 else (-b - 1) >> 1 for a, b in ents) - (n - 1)


def header(words: np.ndarray, ents: list[tuple[int, int]], lo: int, hi: int, k: int) -> np.ndarray:
    """An F_ATT object's first ``HDR_WORDS`` words (int32) with the gather's entries of chain core k's range
    lo .. hi - 1."""
    w = np.array(words[:QG.HDR_WORDS], np.int32)
    n, g0 = vgroups(ents)
    w[PR.M_NASKIP] += 2 * (n - (hi - lo))
    w[A1.M_G0] = g0
    if k == 0:
        w[A1.M_GATT] = g0 + n
    return w


def unit_bytes(sel: np.ndarray, ents: list[tuple[int, int]]) -> np.ndarray:
    """The units' bytes (S, n) of each slot (sel: as ``units``): a whole group's its own, a unit of two pairs their
    nibbles (the first's low)."""
    cols = []
    for a, b in ents:
        if b > 0:
            cols += [sel[:, x] for x in range(a, a + b)]
        else:
            c = -b - 1
            cols.append(((sel[:, a >> 1] >> 4 * (a & 1)) & 15) | ((sel[:, c >> 1] >> 4 * (c & 1)) & 15) << 4)
    return np.stack(cols, 1).astype(np.uint8)


def compact(sel: np.ndarray, ents: list[tuple[int, int]], row: int) -> np.ndarray:
    """The compacted QSA rows (S, row) uint8 of the entries (sel: as ``units``): unit i's bytes at (G0 & 3) + i, the
    rest 0."""
    n, g0 = vgroups(ents)
    out = np.zeros((len(sel), row), np.uint8)
    out[:, (g0 & 3) + np.arange(n)] = unit_bytes(sel, ents)
    return out


def entries(ents: list[tuple[int, int]], *, head: int, ring: int, T: int, k: int, nph: int, g: int, p: int, S: int,
            pkt: int) -> list[Entry]:
    """A round's data entries: its units' (a run: linear; two pairs: T bytes from the first on, the second d on, twice),
    (k = 0) group g's K and V objects, (the last core) its tails (the ring's records of positions p and p + S - 1,
    ``attn256.AttnShape.records``)."""
    out = []
    for a, b in ents:
        if b > 0:
            out.append((head + A1.OBJS * T * a, A1.OBJS * T * b, pkt, 0))
        else:
            c = -b - 1
            at = A1.OBJS * T * (a >> 1) + QG.PAIR_BYTES * (a & 1)
            out.append((head + at, T, pkt, A1.OBJS * T * (c >> 1) + QG.PAIR_BYTES * (c & 1) - at))
    if k == 0:
        out.append((head + A1.OBJS * T * g, A1.OBJS * T, pkt, 0))
    if k == nph - 1:
        rp, rl = p >> 3, (p + S - 1) >> 3
        out += [(ring + ((rl if t else rp) & 1) * T, T, pkt, 0) for t in range(2 if S > 1 else 1)]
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


def reads(ents: list[Entry], T: int) -> list[tuple[int, int]]:
    """The data entries' reads (address, bytes) in order, contiguous ones merged: a linear one's whole; two pairs' (K,
    then V T on) each its pairs and its pad (the walk's 64 bytes 2 d on)."""
    out = []
    for a, n, _, d in ents:
        if not d:
            out.append((a, n))
            continue
        for v in (0, T):
            out += [(a + v, QG.PAIR_BYTES), (a + v + d, QG.PAIR_BYTES), (a + v + 2 * d, T - 2 * QG.PAIR_BYTES)]
    return _coalesce(out)


def stream(ents: list[Entry], base: int, T: int) -> np.ndarray:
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
            a, nbytes, pkt, d = blk[i]
            e = list(tpl[i])
            e[2:5] = [nbytes // 4, a & 0xFFFFFFFF, (a >> 32) | pkt]
            if d:
                e[5], (e[8], e[9]), e[13] = QG.W3_WALK, QG.walk(d, T), e[13] | 1 << 16
            if j == len(blocks) and i == len(blk) - 1:  # (the last entry: LOCK_DONE by DONE in all)
                e[10] |= QG.REL_DONE | (QG.DONE >> bool(d)) << 18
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


def replay(words: np.ndarray, base: int, T: int) -> tuple[list[Entry], list[tuple[int, int]], int, int]:
    """A stream (``stream``'s words at device address base) as the shim runs it: TileControl's writes and pushes, the A
    channel's tasks in queue order (a task: a BD and its repeats, its address generator: d0 .. d2 and the iteration).
    Returns the data entries (address, bytes, packet bits, a walk's d2 in bytes or 0), their reads (``reads``),
    LOCK_DONE's value after them and the most tasks queued at once past the one that runs."""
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

    def walk(w: list[int], at: int) -> list[tuple[int, int]]:  # (the address generator's contiguous reads)
        n0, n1 = w[3] >> 20 & 0x3FF, w[4] >> 20 & 0x3FF
        if not n0:
            return [(at, 4 * w[0])]
        s0, s1, s2 = (w[3] & 0xFFFFF) + 1, (w[4] & 0xFFFFF) + 1, (w[5] & 0xFFFFF) + 1
        out: list[tuple[int, int]] = []
        for i in range(w[0]):
            i0, r = i % n0, i // n0
            i1, i2 = (r % n1, r // n1) if n1 else (r, 0)
            a = at + 4 * (s0 * i0 + s1 * i1 + s2 * i2)
            if out and out[-1][0] + out[-1][1] == a:
                out[-1] = (out[-1][0], out[-1][1] + 4)
            else:
                out.append((a, 4))
        return out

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
            walked = bool(w[3] >> 20)
            assert rep == (2 if walked else 1), (t, rep, w)
            if walked:  # (two pairs: 576 words twice, then d2; repeats T apart)
                want = (QG.W3_WALK, 2 << 20 | (QG.WALK - 1), QG.W6_KV | (T // 4 - 1))
                assert (w[3], w[4] & 0x3FFFFFFF, w[6]) == want, w
            data.append((a, 4 * w[0], w[2] & ~0xFFFF, 4 * ((w[5] & 0xFFFFF) + 1) if walked else 0))
            step, count = (w[6] & 0xFFFFF) + 1, ((w[6] >> 20) & 0x3F) + 1
            for r in range(rep):
                rd += walk(w, a + 4 * step * (r % count) if walked else a)
        if w[7] >> 13 & 0xF == QG.LOCK_DONE and w[7] >> 18 & 0x7F:
            state["lock"] += rep * (w[7] >> 18 & 0x7F)
    return data, _coalesce(rd), state["lock"], most
