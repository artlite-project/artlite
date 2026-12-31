"""A screened LM head: the NPU reads the head's plane (``PLANES``: a Q6_K head's high plane, ``formats.q6h``: its scales
and the top 2 bits of its codes, 39% of its bytes; an F16 / BF16 head's Q4_0 plane, quantized from its rows at load:
28% of its bytes), and the host computes the logits that can matter exactly, from the model file's own rows (read in
place, as an embedding lookup).

With a row's weights d sc (q - 32) = a (p + r), p the plane's part of a code and r the rest (its low 4 bits less 8), the
plane's logit of row i is sum a p g against the exact sum a (p + r) g (g: the head's input, the normed hidden state).
Per row, from the file's codes at load (``_native.screen_stats``): rho_i = sum a^2 r (p + r) / sum a^2 (p + r)^2, the
share of a logit the plane lacks in the mean (~0.083: a row's largest logits are 8% short, 2 - 3 logits of a token's
best), and what is left once that is put back, a deviation sigma_i = sqrt(mean a^2 (r - rho (p + r))^2) |g| / (1 - rho)
(~0.75 of a logit on Qwen3.6-35B-A3B; a Q4_0 plane's: rho ~0, and its largest 32-value block's deviation of what it
rounds away, ``_native.screen_stats_plane``: the input's outlier channels put a row's error in a few blocks). So a
logit lies within ``Z`` sigma_i of its estimate, the screened value / (1 - rho_i): its bounds (of a generation's 200 K
largest logits the furthest lay 4.7 sigma off; without rho the largest logits lie 4 - 6 sigma low). The rows computed
exactly for the k largest logits (``Screen.candidates``; a mask's by the passes ``_native.screen_*``, which read the
logits and the rows' numbers and write nothing; without one in one native call, several slots' at once on the threads
the runtime keeps: ``Screen.tops``, a drafter's block or a round's step):

1. the ``SEEDS`` largest screened ones (2 k where that is more, ``SEED_MAX`` at most: a sampler of all tokens' k of
   1000 took 2000 rows, 2.5 ms a token on Inkling 2, against 0.4 ms; step 3 still takes the window's): the largest of
   their exact logits, m, is a lower bound of the largest logit, their k-th largest one of the k-th;
2. those whose upper bound reaches m (and the largest lower bound): the largest logit M is among them (an argmax: a
   few rows more);
3. for k > 1, those whose upper bound reaches both M - ``WINDOW`` (a logit further below the largest weighs e^-WINDOW
   of it) and the k-th largest of the exact logits so far: the k largest logits, as far as they lie in the window (a
   sampler's 20 candidates: ~100 rows in all). Steps 2 and 3: ``ROWS`` at most each (a flat distribution: the highest
   upper bounds).

A row is only left out when its upper bound is below another row's exact value or lower bound.

A mask (a constraint's tokens: ``models.sampling.Mask``) restricts every step to the tokens it allows: the k largest of
those are as exact as an unmasked choice's.

``Screened`` is a step's logits as the overlays return them, a ``ScreenedRow`` per slot: ``top(k)`` its k largest
logits (what ``models.sampling`` takes: fp32 sums of the file's weights against g, closer to the model than the cores'
bf16 logits, whose argmax differs from the exact one's in ~0.5% of a generation's steps), ``at`` the exact logits of
given tokens (a mask's), ``dense(k)`` (vocab,) fp32 with those exact and every other logit its estimate, below them (a
row to keep or to sum: the tail's ~0.7 costs a whole distribution ~0.004 nats of KL), and as an array every logit exact
(``exact``: the whole head on the host, ~0.15 us per row and 1024 columns: tests and quality tools).
"""

import copy
from collections.abc import Callable
from dataclasses import replace
from typing import overload

import numpy as np
from ml_dtypes import bfloat16

from .. import _native, settings
from ..formats import q6h, q8h, tile_format
from ..gguf_model import GGUFFile, QTensor

Z = 6.0  # a logit's bounds: Z sigma_i around its estimate
K = 64  # the largest logits that are exact when a row is taken as an array (a sampler's own k: ``ScreenedRow.top``)
WINDOW = 10.0  # ... down to this far below the largest (e^-10: 5e-5 of its probability at temperature 1)
SEEDS = 16  # step 1's rows
SEED_MAX = 128  # step 1's rows at most
ROWS = 2048  # the rows of step 2, of step 3 at most
IDS = 16384  # the rows a native pass collects (past them: numpy's)
FILE_FORMATS = 3  # a screened head: in files of this many tile formats at most (``screened``)


# an LM head's GGUF type -> its plane's tile format
PLANES = {q6h.SOURCE: "Q6_KH", q8h.SOURCE: "Q8_0H", "F16": "Q4_0", "BF16": "Q4_0"}
HALF = ("F16", "BF16")  # (heads whose plane the image quantizes at load: ``derived``)
OPT_IN = (q8h.SOURCE,)  # (heads screened only where a model's image asks: ``screened(opt_in=)``, Inkling's, gpt-oss's)


def screens(qtype: str) -> bool:
    """Whether an LM head of this GGUF type can be screened (its plane has a tile format)."""
    return qtype in PLANES


def plane(qtype: str) -> str:
    """The tile format of an LM head's plane."""
    return PLANES[qtype]


def derived(fmt: str, qtype: str) -> bool:
    """Whether tiles of format ``fmt`` of a tensor of GGUF type ``qtype`` are a half-precision head's Q4_0 plane: rows
    the image quantizes at load (``_native.q4_0_rows``), the packer packing those."""
    return qtype in HALF and fmt == PLANES[qtype]


def screened(qtype: str, formats: set[str], *, opt_in: bool = False, max_formats: int | None = FILE_FORMATS) -> bool:
    """Whether a model's image screens its LM head of GGUF type ``qtype`` (``settings.LM_SCREEN``): a type with a plane, in
    a file of up to ``max_formats`` tile formats (``formats``: those of its other matrices; the head's own counts, not
    its plane's; None: any, a design whose formats are all code pages, whose link checks their slot). Each paged
    format's dispatch takes 64 B of the main cores' page slot, and Occamy's seven leave its largest page that short with
    an eighth. ``OPT_IN`` types (a Q8_0 head) only with ``opt_in``."""
    return (settings.LM_SCREEN.get() and screens(qtype) and (opt_in or qtype not in OPT_IN)
            and (max_formats is None or len(formats | {tile_format(qtype)}) <= max_formats))


def half_rows(t: QTensor) -> np.ndarray:
    """A half-precision tensor's rows as (rows, cols) uint16 words (a view of its mapping)."""
    return np.asarray(t.raw).view(np.uint16).reshape(t.rows, t.cols)


def plane_rows(t: QTensor) -> np.ndarray:
    """A half-precision head's Q4_0 plane as GGUF rows (rows, cols / 32 * 18) uint8 (``_native.q4_0_rows``)."""
    out = np.empty((t.rows, t.cols // 32 * 18), np.uint8)
    _native.q4_0_rows(half_rows(t), t.qtype == "BF16", t.cols, out)
    return out


class Screen:
    """The host side of a screened LM head: tensor ``name`` of the file (its rows the token ids'), normed by ``norm``
    (hidden,) fp32 with ``eps`` (None: the head's input as it is, a hyper-connection model's head mixer's output);
    ``n``: the vocabulary's rows."""

    # (a view's, ``view``: the head it is of, its rows whose tokens may change, its sigma over ``Z``)
    base: "Screen"
    watch: np.ndarray
    zs: np.float32

    def __init__(self, gguf: GGUFFile, name: str, norm: np.ndarray | None, eps: float, n: int):
        t = gguf.tensor(name)
        assert screens(t.qtype) and n <= t.rows, (name, t.qtype, n)
        self.half = t.qtype in HALF  # (a half-precision head: rows of words, bf16 or fp16)
        self.bf16 = t.qtype == "BF16"
        self.q8 = t.qtype == q8h.SOURCE  # (a Q8_0 head)
        self.raw = half_rows(t) if self.half else t.raw  # (the file's rows: its mapping)
        self.eps, self.n = eps, n
        self._populate: Callable[[], None] | None = lambda: gguf.populate(name)  # (before the first rows: ``exact``)
        self.norm = None if norm is None else np.ascontiguousarray(norm, np.float32)
        # (per row: 1 / (1 - rho_i), and Z sigma_i per unit of |g|)
        self.scale, self.bound = np.empty(n, np.float32), np.empty(n, np.float32)
        if self.half:  # (the plane of the vocabulary's rows alone: a readout model's few)
            _native.screen_stats_plane(self.raw, self.bf16, plane_rows(replace(t, rows=n, raw=np.asarray(t.raw)[:n])),
                                       t.cols, self.scale, self.bound)
        elif self.q8:
            _native.screen_stats_q8(t.raw, t.cols, self.scale, self.bound)
        else:
            _native.screen_stats(t.raw, t.cols, self.scale, self.bound)
        self.bound *= np.float32(Z)
        # (per block of rows: the extremes of their scales and bounds, which let a pass skip the blocks no row of which
        # reaches a threshold: ``_native.screen_reach``)
        self.blocks = np.empty(4 * -(-n // _native.SCREEN_BLOCK), np.float32)
        _native.screen_blocks(self.scale, self.bound, self.blocks)
        self.rows = 0  # (rows computed exactly so far)
        self.taken = 0  # (choices so far: ``candidates``)
        self.tokens: np.ndarray | None = None  # (a view's: the token of each of its rows, ``view``)
        self._held: np.ndarray | None = None  # (int32: those of its last ``sync``, its bounds' and its exact rows')
        self.cols, self.qtype = t.cols, t.qtype
        self.native = self._choices()

    def _choices(self) -> _native.ScreenHead:
        """The native side of the unmasked choices, over this screen's arrays."""
        return _native.ScreenHead(self.raw, self.qtype, self.cols, self.scale, self.bound, self.blocks, self._held, ROWS,
                                  WINDOW)

    def view(self, tokens: np.ndarray, norm: np.ndarray | None, eps: float, watch: np.ndarray, *, z: float = Z) -> "Screen":
        """This head over the rows of ``tokens`` (a drafter head's: the token of each of its logits, ``head.HeadTable.ids``,
        changed in place), its input normed by ``norm`` with ``eps`` (the drafter's output norm): every row's bounds (at
        ``z`` sigma) and exact logits its token's, ``candidates`` and ``top`` in the view's rows. ``watch``: the rows whose
        tokens may change (the table's): ``sync`` takes their bounds again."""
        v = copy.copy(self)
        v.base, v.tokens, v.watch, v.zs = self, tokens, np.asarray(watch, np.int64), np.float32(z / Z)
        v.n, v.norm, v.eps = len(tokens), None if norm is None else np.ascontiguousarray(norm, np.float32), eps
        v.scale, v.bound = self.scale[tokens], self.bound[tokens] * v.zs
        v.blocks = np.empty(4 * -(-v.n // _native.SCREEN_BLOCK), np.float32)
        v._held = tokens.astype(np.int32)
        assert 0 <= v._held.min() and v._held.max() < len(self.scale), v._held
        _native.screen_blocks(v.scale, v.bound, v.blocks)
        v.native = v._choices()
        return v

    def sync(self) -> None:
        """(a view) The bounds of the watched rows whose tokens changed since the last call."""
        assert self.tokens is not None and self._held is not None  # (a view's)
        now = self.tokens[self.watch]
        moved = now != self._held[self.watch]
        if moved.any():
            rows, t = self.watch[moved], now[moved]
            self.scale[rows], self.bound[rows] = self.base.scale[t], self.base.bound[t] * self.zs
            self._held[rows] = t
            _native.screen_blocks(self.scale, self.bound, self.blocks)

    def input(self, x: np.ndarray) -> np.ndarray:
        """The head's input g (hidden,) fp32 of a slot's residual x (the bf16 values the head's phase read): x w / rms(x)
        (no ``norm``: x)."""
        if self.norm is None:
            return np.asarray(x, np.float32)
        x = np.asarray(x, np.float64)
        return (x * (1.0 / np.sqrt(np.dot(x, x) / x.size + self.eps)) * self.norm).astype(np.float32)

    def _resident(self) -> None:
        """The head's rows of the file in memory (once, after the loader gave the file's pages back:
        ``GGUFFile.release``)."""
        if self._populate is not None:
            self._populate()
            self._populate = None

    def exact(self, ids: np.ndarray, g: np.ndarray) -> np.ndarray:
        """The exact logits (len(ids),) fp32 of the tokens ``ids`` against the head's input g: the file's rows, read in
        place (``_native.screen_exact``: ~0.1 us per 1024 columns of a row)."""
        self._resident()
        self.rows += len(ids)
        if self._held is not None:  # (a view's rows: their tokens')
            ids = self._held[ids]
        if self.half:
            return _native.screen_exact_half(self.raw, self.bf16, np.ascontiguousarray(ids, np.int32), g)
        if self.q8:
            return _native.screen_exact_q8(self.raw, np.ascontiguousarray(ids, np.int32), g)
        return _native.screen_exact(self.raw, np.ascontiguousarray(ids, np.int32), g)

    def _above(self, bits: np.ndarray, gnorm: float, thr: float, mask: np.ndarray) -> np.ndarray:
        """The allowed rows whose upper bound reaches thr, ascending (int32; a copy)."""
        ids = np.empty(IDS, np.int32)  # (the call's own buffer: several sequences' choices run on separate threads)
        n = _native.screen_above(bits, self.scale, self.bound, gnorm, thr, ids, mask)
        if n <= len(ids):
            return ids[:n].copy()
        up = self._upper(bits, gnorm) >= thr
        return np.flatnonzero(up & np.unpackbits(mask.view(np.uint8), count=self.n, bitorder="little").astype(bool)
                              ).astype(np.int32)

    def _upper(self, bits: np.ndarray, gnorm: float, ids: np.ndarray | slice = slice(None)) -> np.ndarray:
        """The upper bounds of the rows ``ids`` (fp32)."""
        return bits[ids].view(bfloat16).astype(np.float32) * self.scale[ids] + self.bound[ids] * np.float32(gnorm)

    def candidates(self, screened: np.ndarray, g: np.ndarray, k: int, mask: np.ndarray | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
        """The rows computed exactly for the k largest logits of a slot (the module docstring's steps), from its
        screened logits (n,) bf16 and the head's input g: their tokens (int32, in no order) and exact logits (fp32).
        ``mask``: of the tokens a vocabulary bitmask allows (``models.sampling.Mask.bits``): every step among them, the
        k largest of those as exact as an unmasked choice's."""
        bits, gnorm, seeds = screened.view(np.uint16), float(np.linalg.norm(g)), self._seeds(k)
        if mask is None:
            self._resident()
            ids, e = self.native.candidates(bits, g, gnorm, k, seeds)
            self.rows += len(ids)
        else:
            ids = _native.top_logits(bits, seeds, mask=mask)[1]
            e = self.exact(ids, g)
            if not len(e):
                return ids, e
            thr = max(float(e.max()), _native.screen_lower(bits, self.scale, self.bound, gnorm, mask))
            ids, e = self._more(bits, gnorm, thr, ids, e, g, mask)
            if k > 1:
                thr = float(e.max()) - WINDOW
                if len(e) >= k:
                    thr = max(thr, float(np.partition(e, -k)[-k]))
                ids, e = self._more(bits, gnorm, thr, ids, e, g, mask)
        self.taken += 1
        return ids, e

    def _seeds(self, k: int) -> int:
        """Step 1's rows for the k largest logits."""
        return min(max(SEEDS, 2 * k), SEED_MAX, self.n)

    def _more(self, bits: np.ndarray, gnorm: float, thr: float, ids: np.ndarray, e: np.ndarray, g: np.ndarray,
              mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(ids, e) and the allowed rows whose upper bound reaches thr (``ROWS`` at most: the highest upper bounds),
        exact."""
        more = self._above(bits, gnorm, thr, mask)
        more = more[~np.isin(more, ids)]
        if len(more) > ROWS:
            more = np.sort(more[np.argpartition(self._upper(bits, gnorm, more), -ROWS)[-ROWS:]])
        if not len(more):
            return ids, e
        return np.concatenate([ids, more]), np.concatenate([e, self.exact(more, g)])

    def top(self, screened: np.ndarray, g: np.ndarray, k: int, mask: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
        """The k largest logits of a slot, fp32, descending (equal ones: the lower token first), and their tokens
        (int32): the exact ones (``candidates``), then, where fewer than k lie in the window, the largest screened ones
        of the other tokens (their estimates), below them (``mask``: of the allowed tokens)."""
        if mask is None:
            return self.tops(screened[None], g[None], k)[0]
        ids, e = self.candidates(screened, g, k, mask)
        order = np.lexsort((ids, -e))[:k]
        return self._filled(screened, e[order], ids[order], k, mask)

    def tops(self, screened: np.ndarray, g: np.ndarray, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """``top`` of several slots (their screened logits (slots, n), their inputs (slots, hidden)), at once: shared by
        the threads the runtime keeps for short runs (``_native.ScreenHead.tops``)."""
        self._resident()
        out, rows = self.native.tops(screened.view(np.uint16), g, np.array([np.linalg.norm(x) for x in g], np.float32), k,
                                     self._seeds(k))
        self.rows += rows
        self.taken += len(out)
        return [self._filled(x, v, i, k) for x, (v, i) in zip(screened, out, strict=True)]

    def _filled(self, screened: np.ndarray, v: np.ndarray, i: np.ndarray, k: int, mask: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """``top``'s logits v and tokens i of a slot, all its exact ones where they are fewer than k: then the largest
        screened ones of the other tokens too."""
        if not len(i) or len(i) >= min(k, self.n):
            return v, i
        sv, si = _native.top_logits(screened.view(np.uint16), min(k + len(i), self.n), mask=mask)
        keep = ~np.isin(si, i)
        sv, si = sv[keep][:k - len(i)], si[keep][:k - len(i)]
        below = np.nextafter(v.min(), np.float32(-np.inf))
        return np.concatenate([v, np.minimum(sv * self.scale[si], below)]), np.concatenate([i, si])

    def logits(self, screened: np.ndarray, g: np.ndarray, k: int) -> np.ndarray:
        """A slot's logits (n,) fp32: the k largest exact (``candidates``), the others their estimates, below the k-th
        of those."""
        ids, e = self.candidates(screened, g, k)
        floor = np.partition(e, -k)[-k] if len(e) >= k else e.min()
        a = np.empty(self.n, np.float32)
        _native.screen_dense(screened.view(np.uint16), self.scale,
                             float(np.nextafter(np.float32(floor), np.float32(-np.inf))), a)
        a[ids] = e
        return a


class ScreenedRow:
    """A slot's logits of a screened head: ``top(k)`` its k largest (exact), ``at`` the exact logits of given tokens,
    ``dense(k)`` (vocab,) fp32 with the k (``K``) largest exact, ``exact()`` and as an array every logit exact.
    Computed when taken (``Screened``)."""

    dtype = np.dtype(np.float32)
    ndim = 1

    def __init__(self, screen: Screen, screened: np.ndarray, x: np.ndarray, alive: Callable[[], bool]):
        self.screen, self.screened, self.x, self.alive = screen, screened, x, alive
        self.shape = screened.shape
        self._g: np.ndarray | None = None
        self._top: tuple[int, np.ndarray, np.ndarray] | None = None
        self._dense: tuple[int, np.ndarray] | None = None
        self._exact: np.ndarray | None = None

    def __len__(self) -> int:
        return self.shape[0]

    def _input(self) -> np.ndarray:
        if not self.alive():
            raise RuntimeError("a screened step's logits are taken before the overlay's next dispatch of logits")
        if self._g is None:
            self._g = self.screen.input(self.x)
        return self._g

    def top(self, k: int, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The k largest logits, fp32, descending (equal ones: the lower token first), and their tokens (int32);
        ``mask``: of the tokens a vocabulary bitmask allows (``models.sampling.Mask.bits``), as exact."""
        if mask is not None:
            return self.screen.top(self.screened, self._input(), k, mask)
        if self._top is None or self._top[0] < k:
            self._top = (k, *self.screen.top(self.screened, self._input(), k))
        return self._top[1][:k], self._top[2][:k]

    def at(self, ids: np.ndarray) -> np.ndarray:
        """The exact logits (len(ids),) fp32 of the tokens ``ids``."""
        return self.screen.exact(np.asarray(ids), self._input())

    def dense(self, k: int = K) -> np.ndarray:
        """(vocab,) fp32: the k largest logits exact (those within the window), the others screened, below them."""
        if self._dense is None or self._dense[0] < k:
            self._dense = (k, self.screen.logits(self.screened, self._input(), k))
        return self._dense[1]

    def exact(self) -> np.ndarray:
        """(vocab,) fp32: every logit exact (the whole head against g on the host)."""
        if self._exact is None:
            self._exact = self.screen.exact(np.arange(len(self), dtype=np.int32), self._input())
        return self._exact

    def astype(self, dtype: np.dtype) -> np.ndarray:
        return self.exact().astype(dtype)

    def __getitem__(self, i: int | np.ndarray) -> np.ndarray | np.float32:
        """A token's exact logit (a chosen token's, for its log-probability), or those of an array of tokens."""
        if self._exact is not None:
            return self._exact[i]
        return self.at(np.atleast_1d(i))[0] if np.ndim(i) == 0 else self.at(np.asarray(i))

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        out = self.exact()
        return out if dtype is None else out.astype(dtype)


class Screened:
    """A step's logits of a screened head: a ``ScreenedRow`` per slot (``[i]``; ``dense()`` and as an array: (slots,
    vocab) fp32 of the rows' ``dense()`` / ``exact()``).
    ``screened``: the NPU's logits (slots, vocab) bf16, a view of the overlay's buffer: a row is taken before the next
    dispatch of logits (``alive``); ``x``: the slots' residuals (slots, hidden) the head read."""

    dtype = np.dtype(np.float32)
    ndim = 2

    def __init__(self, screen: Screen, screened: np.ndarray, x: np.ndarray, alive: Callable[[], bool]):
        assert screened.dtype == bfloat16 and len(x) == len(screened)
        self.shape = screened.shape
        self._of = (screen, screened, x, alive)
        self._rows = [ScreenedRow(screen, s, xi, alive) for s, xi in zip(screened, x, strict=True)]

    def ready(self, k: int, a: int, b: int) -> None:
        """The k largest logits of slots a .. b - 1 taken at once (``Screen.tops``), for their ``top(k)``."""
        rows, (screen, screened, _, _) = self._rows[a:b], self._of
        for r, (v, i) in zip(rows, screen.tops(screened[a:b], np.stack([r._input() for r in rows]), k), strict=True):
            r._top = (k, v, i)

    def take(self, a: int, b: int) -> "Screened":
        """Slots a .. b - 1 over copies of the NPU's rows: valid past the overlay's next dispatch of logits (several
        sequences' step: each one's rows, read while the next step runs)."""
        screen, screened, x, _ = self._of
        return Screened(screen, screened[a:b].copy(), x[a:b], lambda: True)

    def rows(self, sel: slice | np.ndarray) -> "Screened":
        """The slots ``sel`` (a step's caller's rows of its slots): a slice's over the NPU's rows (valid as this
        step's), an index array's over copies."""
        screen, screened, x, alive = self._of
        return Screened(screen, screened[sel], x[sel], alive)

    def __len__(self) -> int:
        return self.shape[0]

    @overload
    def __getitem__(self, i: int) -> ScreenedRow: ...

    @overload
    def __getitem__(self, i: slice) -> np.ndarray: ...

    def __getitem__(self, i: int | slice) -> ScreenedRow | np.ndarray:
        if isinstance(i, slice):
            return np.stack([r.exact() for r in self._rows[i]])
        return self._rows[i]

    def dense(self) -> np.ndarray:
        return np.stack([r.dense() for r in self._rows])

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        out = self[:]
        return out if dtype is None else out.astype(dtype)
