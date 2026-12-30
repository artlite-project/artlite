"""The types a design names, as the model has them: an array's and a scalar's."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from ..array.model import MemType

type DType = type[np.generic] | np.dtype

_NAMES: dict[Any, str] = {
    np.int8: "i8", np.uint8: "ui8", np.int16: "i16", np.uint16: "ui16", np.int32: "i32", np.uint32: "ui32",
    np.int64: "i64", np.float32: "f32", bfloat16: "bf16"}


def scalar(dtype: DType) -> str:
    """The model's name of an element type."""
    try:
        return _NAMES[dtype.type if isinstance(dtype, np.dtype) else dtype]
    except KeyError:
        raise TypeError(f"no element type of a design: {dtype}") from None


def array(shape: Sequence[int], dtype: DType) -> MemType:
    """The type of an array of ``shape``: a buffer, a FIFO's object, a kernel's argument, an argument of the runtime
    sequence."""
    return MemType(tuple(int(n) for n in shape), scalar(dtype))

