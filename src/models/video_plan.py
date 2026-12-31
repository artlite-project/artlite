"""A video in a prompt as Qwen3-VL's and LFM3-VL's processors read it (``Qwen3VLVideoProcessor``,
``Lfm3VlVideoProcessor``; llama.cpp's mtmd: ``mtmd_video_config_init``): which of its frames (``VideoPlan``), at which
size, and its tokens (``video_sequence``).

Frames sampled at 2 a second: n = trunc(n_src / fps x 2) clamped to 4 .. ``most`` and to the video's frames, the source
frames round(linspace(0, n_src - 1, n)); one size for every frame (``video_size``: the pixels of all of them bounded, a
model's bound per frame); consecutive frames in pairs, one temporal patch each (the patch embedding's two kernels on
its two frames; an odd last frame alone: both kernels on it, as on an image).

Its tokens are per pair its timestamp ``<t seconds>`` (the mean of its source frames' times, "%.1f"),
``<|vision_start|>``, its merged tokens, ``<|vision_end|>`` and, for a model that hears it (LFM3-Omni), the pair's rows
of its soundtrack: the soundtrack is one clip (``models.video.soundtrack``), split at each pair's first frame
(``VideoPlan.slices``) and its encoder rows by round(samples / 1280) at those points, the last pair taking the rest
(``VideoPlan.rows``).
"""

import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from artlite.vision.windows import TOKEN_PX

from .images import Grid
from .sequence import Sequence

VISION_START, VISION_END = "<|vision_start|>", "<|vision_end|>"
FPS = 2.0  # (the frames sampled a second)
LEAST = 4  # (the frames at least, of a video that has them)
VIDEO_PIXELS = (4096, 25165824)  # (all of the frames' pixels: at least, at most)
ROW_SAMPLES = 1280  # (the soundtrack's samples a row of the speech encoder: 8 mel frames of 160)
KEEP_BYTES = 1 << 29  # (the embedding rows of the videos kept: two of the longest, many short ones)


def video_size(width: int, height: int, n: int, pixels: tuple[int, int] = VIDEO_PIXELS) -> tuple[int, int]:
    """(width, height) of a video's frames for n of them (Qwen3-VL's video ``smart_resize`` in float64, as llama.cpp's:
    sides below ``TOKEN_PX`` scaled up first; the pixels of t_bar = 2 round(n / 2) frames bounded by ``pixels``, the scale
    computed over n frames)."""
    f, h, w = TOKEN_PX, float(height), float(width)
    if h < f or w < f:
        s = max(f / h, f / w)
        h, w = float(int(h * s)), float(int(w * s))
    lo, hi = pixels
    t = round(n / 2) * 2
    hb, wb = round(h / f) * f, round(w / f) * f
    if t * hb * wb > hi:
        beta = math.sqrt(n * h * w / hi)
        hb, wb = math.floor(h / beta / f) * f, math.floor(w / beta / f) * f
    elif t * hb * wb < lo:
        beta = math.sqrt(lo / (n * h * w))
        hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return max(f, wb), max(f, hb)


@dataclass(frozen=True)
class VideoPlan:
    """A video's sampled frames (module docstring): the source frame of each (``indices``), the frames' size
    (``width`` x ``height``), the source's rate (``fps``: a float32's value; times in float64, as llama.cpp's)."""

    indices: tuple[int, ...]
    width: int
    height: int
    fps: float

    @classmethod
    def of(cls, n_frames: int, fps: float, width: int, height: int, *, most: int, tokens: int,
           image_size: Callable[[int, int], tuple[int, int]], frame_pixels: int = 0) -> "VideoPlan":
        """The plan of a video stream of n_frames at fps (``models.video.Info``): at most ``most`` frames; a frame of
        more than ``tokens`` merged tokens (the tower's largest image; llama.cpp does not cap it: a video under 3 s of
        more than 4 Mpx a frame) takes an image's size instead (``image_size``); ``frame_pixels``: each of at most so
        many pixels, the bounds over an even number of frames (Qwen3VLVideoProcessor's ``cap_pixels_per_frame``)."""
        n = min(max(int(n_frames / fps * FPS), LEAST), most, n_frames)
        step = (n_frames - 1) / (n - 1) if n > 1 else 0.0
        idx = tuple(int(np.rint(i * step)) for i in range(n))
        even = n + n % 2
        w, h = (video_size(width, height, even, (VIDEO_PIXELS[0], frame_pixels * even)) if frame_pixels else
                video_size(width, height, n))
        if w * h > tokens * TOKEN_PX * TOKEN_PX:
            w, h = image_size(width, height)
        return cls(idx, w, h, fps)

    @property
    def grid(self) -> Grid:
        return Grid(self.height // TOKEN_PX, self.width // TOKEN_PX)

    def pairs(self, n: int | None = None) -> list[tuple[int, ...]]:
        """The temporal patches of the first n frames (default all): frames (2 i, 2 i + 1), an odd last one alone."""
        n = len(self.indices) if n is None else n
        return [tuple(range(i, min(i + 2, n))) for i in range(0, n, 2)]

    def stamps(self) -> list[str]:
        """Each pair's timestamp text: the mean of its planned source frames' times (a stream that ends inside a pair
        too: llama.cpp's)."""
        return [f"<{(self.indices[p[0]] / self.fps + self.indices[p[-1]] / self.fps) / 2.0:.1f} seconds>"
                for p in self.pairs()]

    def slices(self, n_samples: int, rate: int = 16000, n: int | None = None) -> list[tuple[int, int]]:
        """Each pair's samples [begin, end) of a soundtrack of n_samples: from the pair's first frame's time to the next
        pair's (the first from 0, the last to the end)."""
        pairs = self.pairs(n)
        first = lambda g: min(n_samples, int(np.rint(self.indices[pairs[g][0]] / self.fps * rate)))
        return [(0 if g == 0 else first(g), n_samples if g == len(pairs) - 1 else first(g + 1))
                for g in range(len(pairs))]

    def rows(self, slices: list[tuple[int, int]], n_rows: int) -> list[tuple[int, int]]:
        """Each pair's rows [begin, end) of the soundtrack's n_rows: a pair with samples ends at round(its samples' end
        / ``ROW_SAMPLES``) (clamped), the last such pair at n_rows (llama.cpp's split of the joined pieces)."""
        last = max((g for g, (b, e) in enumerate(slices) if e > b), default=-1)
        out, at, total = [], 0, 0
        for g, (b, e) in enumerate(slices):
            if e <= b:
                out.append((at, at))
                continue
            total += e - b
            end = n_rows if g == last else min(max(int(np.rint(total / ROW_SAMPLES)), at), n_rows)
            out.append((at, end))
            at = end
        return out


def video_sequence(pairs: list[Sequence], stamps: list[str], encode: Callable[[str], list[int]],
                   rows: list[Sequence] | None = None) -> Sequence:
    """A video's tokens between the chat template's markers (module docstring): per pair its timestamp, its tokens
    (``Grid.sequence``) between ``<|vision_start|>`` and ``<|vision_end|>``, then its soundtrack rows (``rows``, a
    sequence per pair: ``models.lfm3a.host.clip_sequence``); each text piece tokenized alone (llama.cpp's mtmd)."""
    parts = []
    for i, (pair, stamp) in enumerate(zip(pairs, stamps, strict=True)):
        parts += [encode(stamp), encode(VISION_START), pair, encode(VISION_END)]
        if rows is not None and len(rows[i]):
            parts.append(rows[i])
    return Sequence.join(parts)


class Videos:
    """The last videos' sequences by their key (a digest of the file and how it is read), up to ``KEEP_BYTES`` of
    embedding rows, so that a conversation's videos run the encoders once."""

    def __init__(self) -> None:
        self._kept: OrderedDict[bytes, Sequence] = OrderedDict()

    def get(self, key: bytes, make: Callable[[], Sequence]) -> Sequence:
        """The sequence kept under ``key``, else ``make()``, kept."""
        if key not in self._kept:
            self._kept[key] = make()
            while len(self._kept) > 1 and sum(s.rows.nbytes for s in self._kept.values()) > KEEP_BYTES:
                self._kept.popitem(last=False)
        self._kept.move_to_end(key)
        return self._kept[key]
