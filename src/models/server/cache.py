"""The server's prompt cache (``PromptCache``): the sequences whose KV records and states it keeps - the one the device
holds and others in host RAM - and what a prompt continues from.

An entry (``Entry``) is a sequence: the tokens of its positions, its checkpoints (``NpuModel.checkpoint``: the model's
state at a position besides the KV records before it; at a prompt's end with its logits) and the host copies of its KV
records
(``NpuModel.read_records``, in segments: each save copies the positions after the last one's). The
device holds one entry (``active``). A prompt continues from the entry that keeps the most of it: the device's end
when the prompt extends it, else a checkpoint at or below their common prefix, or (a model that rewinds: ``recurrent``
False) the multiple of ``group`` below it; another entry's records are written to the device from where the device
holds the same tokens, then its checkpoint is restored. The prompt runs the rest.

Saving: before the device's sequence loses more than ``MIN_SAVE`` positions that RAM does not hold, they are copied
(their records, a checkpoint at its end), so that a conversation another one interrupted continues where it was:
agents interleave several (Claude Code's subagents, opencode's title requests, a web UI's chats).

Checkpoints of a recurrent model (Qwen's Gated DeltaNet states cannot go back: a prompt keeps a prefix only where its
state was saved): at each prompt's end, after it ran (the next request re-renders the answer, often in other tokens -
a client's own echo of a tool call, a newline before the end token -; a regenerated answer starts from its logits),
where the conversation's first user message begins (``Model.user_turn``: the system prompt and tools, which the
client's next sessions share), periodically along long prompts (every ``CHECKPOINT_STRIDE`` positions on a cache group
boundary, so diverging near a prompt's tail bounds how much re-prefills) and at a saved sequence's end; with a
template that drops the earlier answers' thoughts (Qwen3.5's, MiniCPM-V's, ``preserve_thinking`` off) or when a
prompt ends inside an open thought (clients that drop ``reasoning_content`` or an empty thought: the next turn
re-renders this answer's opener before the prompt's end) also where the last message begins (``Model.turn``). The marks
inside a prompt (``marks``) run it in parts: the first user message's at the cache group below (the long part after it
starts where a prefill chunk can), the periodic ones at cache group multiples past it within the checkpoint and RAM
budgets, and the last message's at its token (the part after it is the opener's few tokens: a split there costs ~0.14
s on the 35B-A3B, at the group ~0.2-0.3 s). At most ``checkpoints`` per sequence (the oldest go first, the lowest
stays). A model that rewinds takes one at a saved sequence's end only (exact there, inside a cache group).

Memory: the saved records and every checkpoint (Qwen3.6-35B-A3B: 17.6 KB of records per position, 80 MB per
checkpoint) within ``ram`` bytes (< 0: no limit; 0: nothing saved, the device's checkpoints only): middle checkpoints of
saved entries are dropped first (oldest first, keeping the lowest and highest), then the least recently used entry is
cut back to its first checkpoint (the prefix later sessions share) and dropped; the device's own checkpoints go last.
A sequence that this would drop at once, or cut back to what RAM holds already, is not saved (Inkling 2 Mini at 35K
positions with 512 MB: ~1 GB of records copied for nothing, 0.4 s, at every switch).
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from artlite.decode.model import nbytes_of

from ..npu_model import Checkpoint, NpuModel
from ..sequence import Sequence

log = logging.getLogger("artlite.server")

MIN_SAVE = 512  # positions of the device's sequence a prompt may drop without saving them
CHECKPOINT_STRIDE = 4096  # positions between periodic checkpoints in a recurrent model's long prompt


def common_prefix(a: list[int] | Sequence, b: list[int] | Sequence) -> int:
    """The length of the longest common prefix of two prompts' tokens (ids; a sequence's given rows by their bytes)."""
    if isinstance(a, Sequence) or isinstance(b, Sequence):
        a, b = (x.cache_keys() if isinstance(x, Sequence) else x for x in (a, b))
        return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    n = min(len(a), len(b))
    d = np.flatnonzero(np.asarray(a[:n], np.int64) != np.asarray(b[:n], np.int64))
    return int(d[0]) if len(d) else n


def _cut(segments: list[list], n: int) -> list[list]:
    """Records segments of positions 0 .. n - 1 alone."""
    out = [s for s in segments if s[0].start < n]
    if out and out[-1][0].end > n:
        out[-1] = [r.cut(n) for r in out[-1]]
    return out


def _held(*entries: "Entry") -> int:
    """Host memory of entries (records and checkpoints shared by them counted once)."""
    seen: dict[int, int] = {}
    for e in entries:
        for seg in e.segments:
            seen.update((id(r), r.nbytes) for r in seg)
        seen.update((id(c), c.nbytes) for c in e.checkpoints.values())
        seen.update((id(x), x.nbytes) for x in e.logits.values())
    return sum(seen.values())


@dataclass(eq=False)
class Entry:
    """A cached sequence: ``tokens`` at its positions, ``checkpoints`` (position -> state, oldest first; ``logits``:
    those of the prompt that ended there), ``segments``: host copies of its records (``NpuModel.read_records``' of
    positions start .. end - 1, in order) of which positions 0 .. ``valid`` - 1 are its tokens' (the device's entry
    holds the rest on the device)."""

    tokens: list[int] | Sequence = field(default_factory=list)
    checkpoints: dict[int, Checkpoint] = field(default_factory=dict)
    logits: dict[int, np.ndarray] = field(default_factory=dict)
    segments: list[list] = field(default_factory=list)
    valid: int = 0

    def cut(self, n: int) -> None:
        """Keep positions 0 .. n - 1."""
        self.tokens = self.tokens[:n]
        self.checkpoints = {p: c for p, c in self.checkpoints.items() if p <= n}
        self.logits = {p: x for p, x in self.logits.items() if p <= n}
        self.valid = min(self.valid, n)
        if not self.valid:
            self.segments = []

    def branch(self, n: int) -> "Entry":
        """Another entry of positions 0 .. n - 1 (sharing the checkpoints and records)."""
        out = Entry(self.tokens, dict(self.checkpoints), dict(self.logits), list(self.segments), self.valid)
        out.cut(n)
        return out


class PromptCache:
    """The prompt cache of ``npu`` (module docstring): ``ram`` bytes of host memory (< 0: no limit), ``checkpoints`` per
    sequence at most; ``turn``, ``user_turn``: the tokens that begin a message, a user message (a recurrent model's
    marks; None: none)."""

    def __init__(self, npu: NpuModel, *, ram: int = 8192 << 20, checkpoints: int = 32, turn: list[int] | None = None,
                 user_turn: list[int] | None = None):
        self.npu, self.ram, self.max_checkpoints = npu, ram, checkpoints
        self.turn, self.user_turn = turn, user_turn
        self.active = Entry()
        self.entries: list[Entry] = []  # (the others, saved: least recently used first)
        self._checkpoint_bytes = 0  # (the last checkpoint's: ``_kept``)

    @property
    def tokens(self) -> list[int] | Sequence:
        """The tokens at the device's cached positions."""
        return self.active.tokens

    def nbytes(self) -> int:
        """Host memory the cache holds (records and checkpoints shared by entries counted once)."""
        return _held(self.active, *self.entries)

    # ------------------------------------------------------------------
    # A prompt
    # ------------------------------------------------------------------

    def _keeps(self, e: Entry, c: int, n: int) -> int:
        """The positions of entry e a prompt of n tokens that shares its first c with it keeps."""
        live = e is self.active
        if live and len(e.tokens) <= c < n:
            return len(e.tokens)
        k = max((p for p in e.checkpoints if p <= min(c, n - 1) or p == c == n and p in e.logits), default=0)
        if not self.npu.recurrent:
            m = min(c, n - 1, len(e.tokens) if live else e.valid)
            k = max(k, m - m % self.npu.group)
        return k

    def keeps(self, ids: list[int] | Sequence) -> int:
        """The positions of a prompt that ``prepare`` would keep (no work on the device: an engine's choice of the lane
        a job goes to)."""
        return max(self._keeps(e, common_prefix(e.tokens, ids), len(ids)) for e in (self.active, *self.entries))

    def prepare(self, ids: list[int] | Sequence, *, enabled: bool = True) -> tuple[int, np.ndarray | None, str]:
        """Put the device where ``ids`` continue from: the positions kept (the device holds ``ids[:kept]``), the logits
        of the last one when all of them are (the checkpoint of a prompt that ended there), and how (for the log)."""
        npu, act = self.npu, self.active
        best, kept, matched = act, 0, 0
        if enabled:
            for e in (act, *reversed(self.entries)):
                c = common_prefix(e.tokens, ids)
                k = self._keeps(e, c, len(ids))
                if k > kept:
                    best, kept, matched = e, k, c
        how = ""
        if best is act:
            if kept < len(act.tokens):  # (in place: a checkpoint or a rewind)
                if self._freeze(kept) is act:
                    self.active = act.branch(kept)
                else:
                    act.cut(kept)
                cp = self.active.checkpoints.get(kept)
                if cp is not None and (npu.recurrent or kept % npu.group):
                    npu.restore(kept, cp)
                    how = f"checkpoint at {kept}" + (f" ({matched} matched)" if matched > kept else "")
                elif kept:
                    kept = npu.rewind(kept)
                else:
                    npu.restore(0)
        else:  # (another entry: its records from where the device holds the same tokens, then its state)
            t0 = time.perf_counter()
            d = min(common_prefix(act.tokens, best.tokens), kept)
            self._freeze(0)
            for seg in best.segments:
                s0, s1 = max(d, seg[0].start), min(kept, seg[0].end)
                if s0 < s1:
                    npu.write_records(seg, s0, s1)
            npu.restore(kept, best.checkpoints.get(kept))
            self.entries.remove(best)
            if len(best.tokens) - kept > MIN_SAVE:  # (the rest of it stays saved)
                self.entries.append(best)
                self.active = best.branch(kept)
            else:
                best.cut(kept)
                self.active = best
            how = (f"a {len(best.tokens)}-token sequence from RAM ({kept - d} positions' records in "
                   f"{time.perf_counter() - t0:.2f} s" + (f"; {matched} matched" if matched > kept else "") + ")")
        self._fit()
        return kept, self.active.logits.get(kept) if kept == len(ids) else None, how

    def _freeze(self, n: int) -> Entry | None:
        """Before the device keeps only positions 0 .. n - 1 of its sequence: a copy of it stays in RAM (returned) when
        RAM would hold more than MIN_SAVE positions past n - the device's sequence itself, the records RAM lacks
        saved when RAM keeps more than MIN_SAVE positions of it past what it holds (``_kept``), else what RAM holds of
        it."""
        act = self.active
        if self._kept(n) - max(n, act.valid) > MIN_SAVE:
            self._save()
            out = act
        elif act.valid - n > MIN_SAVE:
            out = act.branch(act.valid)
        else:
            return None
        self.entries.append(out)
        return out

    def _kept(self, n: int) -> int:
        """The positions of the device's sequence that RAM would keep if it were saved now, before the device keeps
        its first n alone: all of them when the records plus the end and lowest checkpoints fit within ``ram`` (middle
        checkpoints may be thinned by ``_fit``), else those of its first checkpoint (``_fit``: a recurrent model's,
        when the device does not keep that one and it fits), else none. Estimated: the records of all positions
        (``NpuModel.record_bytes``), a checkpoint at the end as large as the last one."""
        act, end = self.active, len(self.active.tokens)
        if self.ram <= 0:
            return end if self.ram < 0 else 0
        bpp = self.npu.record_bytes
        low = min(act.checkpoints, default=end)
        end_cp = (act.checkpoints[end].nbytes + nbytes_of(act.logits.get(end))
                  if end in act.checkpoints else self._checkpoint_bytes)
        low_cp = (act.checkpoints[low].nbytes + nbytes_of(act.logits.get(low))
                  if self.npu.recurrent and low < end else 0)
        if end * bpp + end_cp + low_cp <= self.ram:
            return end
        if not self.npu.recurrent or not n < low < end:
            return 0
        return low if low * bpp + low_cp <= self.ram else 0

    def _save(self) -> None:
        """The device's sequence into RAM: the records RAM lacks and a checkpoint at its end."""
        npu, act = self.npu, self.active
        t0 = time.perf_counter()
        n = len(act.tokens)
        seg = npu.read_records(act.valid, n)  # (it supersedes the records past ``valid`` of the segments before)
        act.segments = [s for s in act.segments if s[0].start < act.valid] + [seg]
        act.valid = n
        if n not in act.checkpoints:
            self._add(act, npu.checkpoint())
        log.info("prompt cache: a %d-token sequence saved (%.2f GB of records in %.2f s)", n,
                 sum(r.nbytes for r in seg) / 1e9, time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # During and after a prompt
    # ------------------------------------------------------------------

    def marks(self, ids: list[int] | Sequence, kept: int, *, answer: bool = False) -> list[int]:
        """The positions inside a prompt (after ``kept``, before its end) where it stops for a checkpoint, a recurrent
        model's: where the first user message begins, at the cache group below (none in the group a prompt from a group
        starts in; in the group of a prompt from inside one, at its token: those run as decode steps anyway);
        periodic marks every ``CHECKPOINT_STRIDE`` tokens (rounded up to ``group``) past ``kept`` and the first user
        message, capped by ``checkpoints`` and ``ram``; ``answer``: also where the last message begins."""
        if not self.npu.recurrent or self.max_checkpoints <= 0:
            return []
        t = np.asarray(ids.ids if isinstance(ids, Sequence) else ids, np.int64)

        def find(pattern: list[int] | None, last: bool) -> int | None:
            if not pattern or len(t) < len(pattern):
                return None
            hits = np.flatnonzero((np.lib.stride_tricks.sliding_window_view(t, len(pattern)) == pattern).all(1))
            return int(hits[-1 if last else 0]) if len(hits) else None

        out: set[int] = set()
        user: int | None = None
        if (m := find(self.user_turn, False)) is not None:
            g = m - m % self.npu.group
            if g > kept or kept % self.npu.group:
                user = g if g > kept else m
                out.add(user)
        ans = find(self.turn, True) if answer else None
        if ans is not None:
            out.add(ans)
        if CHECKPOINT_STRIDE > 0 and self.max_checkpoints > 1:
            g = self.npu.group
            step = -(-CHECKPOINT_STRIDE // g) * g
            base = max(kept, user if user is not None else 0)
            start = base + (-base % g)
            stop = (ans if ans is not None and kept < ans < len(ids) else len(ids)) - g
            periodic = list(range(start + step, stop + 1, step))
            if periodic:
                has_low = bool(self.active.checkpoints) or (user is not None and kept < user < len(ids))
                reserve = 1 + int(has_low) + int(ans is not None and kept < ans < len(ids))
                limit = max(self.max_checkpoints - reserve, 0)
                if self.ram > 0 and self._checkpoint_bytes > 0:
                    limit = min(limit, max(self.ram // self._checkpoint_bytes - reserve, 0))
                if limit > 0:
                    out.update(periodic[-limit:])
        return sorted(m for m in out if kept < m < len(ids))

    def checkpoint(self, tokens: list[int] | Sequence, logits: np.ndarray | None = None) -> None:
        """The device holds ``tokens`` (a prompt, or its first part): a recurrent model's checkpoint there (``logits``:
        the prompt's last token's, at its end)."""
        self.active.tokens = tokens
        if not self.npu.recurrent or self.max_checkpoints <= 0:
            return
        assert self.npu.position == len(tokens), (self.npu.position, len(tokens))
        self._add(self.active, self.npu.checkpoint())
        if logits is not None:
            self.active.logits[len(tokens)] = logits
        self._fit()

    def ran(self, tokens: list[int] | Sequence) -> None:
        """After a job: the tokens at the device's cached positions."""
        act = self.active
        if (c := common_prefix(act.tokens, tokens)) < len(act.tokens):
            act.cut(c)
        act.tokens = tokens

    def clear(self) -> None:
        """The device's state is unknown (a failure): its sequence keeps what RAM holds of it."""
        act = self.active
        if act.valid > MIN_SAVE:
            self.entries.append(act.branch(act.valid))
        self.active = Entry()

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def _covered(self, e: Entry, n: int) -> bool:
        """Whether another entry holds e's first n positions and a checkpoint there."""
        return any(f is not e and n in f.checkpoints and f.valid >= n and common_prefix(f.tokens, e.tokens) >= n
                   for f in (*self.entries, self.active))

    def _add(self, e: Entry, cp: Checkpoint) -> None:
        """A checkpoint of entry e (beyond ``checkpoints`` of them: its oldest but the lowest go)."""
        e.checkpoints[cp.position] = cp
        self._checkpoint_bytes = cp.nbytes
        while len(e.checkpoints) > max(self.max_checkpoints, 1):
            low = min(e.checkpoints)
            old = next(p for p in e.checkpoints if p != low)
            del e.checkpoints[old]
            e.logits.pop(old, None)

    def _fit(self) -> None:
        """Within ``ram`` bytes: middle checkpoints of saved entries (keeping lowest and highest, least recently used
        first), then the least recently used entries cut back to their first checkpoint, then dropped; then the device's
        records past what they hold, its own checkpoints, oldest first (its lowest last). (``ram`` 0: nothing saved,
        the device's checkpoints by their count alone.)"""
        if self.ram <= 0:
            return
        for e in self.entries:
            while self.nbytes() > self.ram and len(e.checkpoints) > 2:
                low, high = min(e.checkpoints), max(e.checkpoints)
                old = next(p for p in e.checkpoints if p not in (low, high))
                del e.checkpoints[old]
                e.logits.pop(old, None)
        while self.nbytes() > self.ram and self.entries:
            e = self.entries.pop(0)
            low = min(e.checkpoints, default=0)
            if self.npu.recurrent and len(e.checkpoints) > 1 and low and not self._covered(e, low):
                e.cut(low)
                e.segments = _cut(e.segments, low)
                self.entries.append(e)
                log.info("prompt cache: a sequence cut back to its first %d tokens", low)
            else:
                log.info("prompt cache: a %d-token sequence dropped", len(e.tokens))
        act = self.active
        if self.nbytes() > self.ram:
            act.segments = _cut(act.segments, act.valid)
        while self.nbytes() > self.ram and len(act.checkpoints) > 1:
            low = min(act.checkpoints)
            old = next(p for p in act.checkpoints if p != low)
            del act.checkpoints[old]
            act.logits.pop(old, None)
