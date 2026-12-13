"""Small host-side helpers the operators share: attribute dicts for the kernel templates, 64-byte-aligned regions
(workspaces, buffer layouts) and their C++ structs, bf16 roundings of constants and arrays, the 8 x 8 bit masks of the
MMUL panels, the RoPE rows, an operator argument's bytes and elements."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np
from ml_dtypes import bfloat16

if TYPE_CHECKING:
    from .base import ArtcOperator


class Attr(dict):
    """dict with attribute access (Jinja: ``w_.st``)."""

    __getattr__ = dict.__getitem__


def rup(n: int, a: int = 64) -> int:
    """n rounded up to a multiple of a."""
    return -(-n // a) * a


def regions(sizes: Iterable[tuple[str, int]], align: int = 64) -> dict[str, int]:
    """Byte offsets of consecutive regions ((name, bytes) in order, each from a multiple of ``align`` on) and their end
    ("size"): a core's workspace."""
    out, off = {}, 0
    for name, n in sizes:
        out[name] = off
        off += rup(n, align)
    out["size"] = off
    return out


_SIZES = {"uint8_t": 1, "int8_t": 1, "int16_t": 2, "uint16_t": 2, "bfloat16": 2, "int32_t": 4, "uint32_t": 4,
          "float": 4, "al::panel": 72}  # (``region_struct``: the element types it pads for)


def region_struct(name: str, offsets: Mapping[str, int], align: int = 64, **types: str | Mapping[str, str]) -> str:
    """The C++ struct ``name`` of a buffer's regions at ``offsets`` (``regions``' offsets with "size"), for the kernel
    templates (a Jinja global): a kernel reads the region ``sc`` as ``ws->sc``, an array of its element type. Each
    region is a member from its offset to the next region's, ``align``-aligned like the regions: an array of its type
    in ``types`` (uint8_t if not named there), or for a region that holds different data in turn a union of such
    arrays, {member: type} (``ws->qa.rows``); regions at the same offset share their bytes as an anonymous union
    (``ws->stage``, ``ws->vn``). ``types`` may name regions that a configuration leaves out; a type other than the
    scalars and ``al::panel`` (a struct: ``ws->scr.rot->u``) must fit in its region; one that leaves its region short
    (a core's state words: ``ws->st->p``) is followed by another region, whose alignment fills the rest. Padding fills
    a region its arrays of scalars or panels leave short. The struct's static_asserts check
    every offset, its size against the offsets, and that each struct fits its region."""
    regs = sorted((off, n) for n, off in offsets.items() if n != "size")
    starts = sorted({off for off, _ in regs})
    ends = dict(zip(starts, starts[1:] + [offsets["size"]]))

    def array(t: str, member: str, nbytes: int) -> str:
        return f"{t} {member}[{nbytes} / sizeof({t})];"

    def short(t: str, nbytes: int) -> int:
        """The bytes an array of t leaves of nbytes (0 for a type of unknown size)."""
        size = _SIZES.get(t)
        return nbytes % size if size else 0

    def views(n: str) -> dict[str, str]:
        t = types.get(n, "uint8_t")
        return {n: t} if isinstance(t, str) else dict(t)

    def whole(vs: Iterable[str], nbytes: int) -> bool:
        """Whether one of the types vs fills nbytes with its array."""
        return any(t in _SIZES and not short(t, nbytes) for t in vs)

    def union(vs: dict[str, str], nbytes: int) -> str:
        pad = "" if whole(vs.values(), nbytes) else f" uint8_t pad_[{nbytes}];"
        return f"union {{ {' '.join(array(t, v, nbytes) for v, t in vs.items())}{pad} }}"

    lines = [f"struct {name} {{"]
    for off in starts:
        names, nbytes = [n for o, n in regs if o == off], ends[off] - off
        if len(names) == 1 and isinstance(t := types.get(names[0], "uint8_t"), str):
            lines.append(f"    alignas({align}) {array(t, names[0], nbytes)}")
            if rest := short(t, nbytes):
                lines.append(f"    uint8_t {names[0]}_pad[{rest}];")
        elif len(names) == 1:
            lines.append(f"    alignas({align}) {union(views(names[0]), nbytes)} {names[0]};")
        else:
            members = " ".join(array(t, n, nbytes) if isinstance(t := types.get(n, "uint8_t"), str)
                               else f"{union(views(n), nbytes)} {n};" for n in names)
            whole_ = whole((t for n in names for t in views(n).values()), nbytes)
            pad = "" if whole_ else f" uint8_t {names[0]}_pad[{nbytes}];"
            # (alignas on its first member: Clang ignores an anonymous union's own, which then follows a region its
            # struct leaves short right after that struct)
            lines.append(f"    union {{ alignas({align}) {members}{pad} }};")
    lines.append("};")
    lines += [f"static_assert(offsetof({name}, {n}) == {off});" for off, n in regs]
    fits: dict[str, int] = {}  # (each struct's smallest region)
    for off, n in regs:
        for t in set(views(n).values()) - _SIZES.keys():
            fits[t] = min(fits.get(t, ends[off] - off), ends[off] - off)
    lines += [f"static_assert(sizeof({t}) <= {nbytes});" for t, nbytes in sorted(fits.items())]
    lines.append(f"static_assert(sizeof({name}) == {offsets['size']});")
    return "\n".join(lines)


def bf16_value(x: float) -> float:
    """x rounded to bf16 (round to nearest even)."""
    return float(np.float32(x).astype(bfloat16))


def bf16_bits(x: float) -> int:
    """The bit pattern of x rounded to bf16 (round to nearest even)."""
    return int(np.float32(x).astype(bfloat16).view(np.uint16))


def bf16_hilo(x: float) -> tuple[float, float]:
    """The bf16 hi and lo parts of an fp32 constant (hi + lo: x to ~16 bits)."""
    hi = bf16_value(x)
    return hi, bf16_value(x - hi)


def bf16_bits_array(x: np.ndarray) -> np.ndarray:
    """The bit patterns (uint16) of the values of x (fp32) rounded to bf16 (round to nearest even)."""
    return np.ascontiguousarray(x, np.float32).astype(bfloat16).view(np.uint16)


def bf16_hilo_bits(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The bf16 bit patterns of the hi and lo parts (x - hi) of the values of x (fp32)."""
    x = np.asarray(x, np.float32)
    hi = bf16_bits_array(x)
    return hi, bf16_bits_array(x - (hi.astype(np.uint32) << 16).view(np.float32))


def mask64(keep: Callable[[int, int], bool]) -> int:
    """The 64-bit mask of an 8 x 8 panel's (row, column) pairs that ``keep`` accepts: bit 8 row + column."""
    return sum(1 << (8 * r + c) for r in range(8) for c in range(8) if keep(r, c))


def cos_sin_rows(theta: np.ndarray) -> np.ndarray:
    """(n, 2 k) fp32 [cos | sin] per row of the angles theta (n, k), taken in float64."""
    th = np.asarray(theta, np.float64)
    return np.concatenate([np.cos(th), np.sin(th)], 1).astype(np.float32)


def arg_bytes(op: ArtcOperator, i: int) -> int:
    """Bytes of an operator's argument i (``get_arg_spec``)."""
    return op.get_arg_spec()[i].nbytes


def arg_elems(op: ArtcOperator, i: int) -> int:
    """Elements of an operator's argument i (``get_arg_spec``): the sizes its design's types and taps use."""
    spec = op.get_arg_spec()[i]
    return spec.nbytes // spec.dtype.itemsize
