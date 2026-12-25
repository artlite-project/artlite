"""artlite - Lightweight NPU runtime for AMD Ryzen AI.

Provides Device, Tensor, and Program classes for NPU dispatch.
Compilation is handled by the ``operators`` package (ArtcOperator subclasses).

Simple usage::

    op = SomeOperator(...).compile()
    output = op.run(input_tensor)

Pipeline usage (batch dispatch, explicit sync)::

    dev = artlite.Device()
    op_a = OpA(...).compile(device=dev)
    op_b = OpB(...).compile(device=dev)

    x = artlite.from_numpy(x_np, dev)
    tmp = artlite.empty(x.shape, dtype=x.dtype, device=dev)
    y = artlite.empty(x.shape, dtype=x.dtype, device=dev)

    op_a.dispatch(x, tmp)  # no host sync
    op_b.dispatch(tmp, y)  # tmp stays on device
    result = y.numpy()  # one sync at the end
"""

import os
import warnings

# ``python -m artlite.<module>`` of a module the package imports itself (profiling): runpy imports the package first,
# then warns that the module it runs as __main__ is loaded already (harmless for these CLIs)
warnings.filterwarnings("ignore", r"'artlite\.\w+' found in sys\.modules after import of package 'artlite'",
                        RuntimeWarning)

# numpy's OpenBLAS on one thread (read as numpy loads it): the host's products are a few rows (a decision head, a pooling),
# which a pool of threads turns into busy-waiting cores (Kev-4B's head, 512 x 2560 against a question's rows: 11.5 CPUs
# spinning while the NPU worked, 62 W instead of ~25)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

# numpy's arrays in 4 KB pages: numpy asks for huge pages (madvise) from 4 MB on, and where RAM lacks free 2 MB pages (a
# model's buffers, its files in the page cache) the kernel frees one inside each page fault - beside Qwen4's 20 GB an
# image encoder's 16 MB of outputs took 0.2 - 0.5 s to read instead of 16 ms, a 600 MB copy ~1 s instead of ~0.15 s
np._core.multiarray._set_madvise_hugepage(False)  # ty: ignore[possibly-missing-submodule]  # (numpy's own import)

from . import profiling, settings, txn
from .argspec import ArgDirection, ArgSpec
from .backend import _native  # (first: the backend ARTLITE_BACKEND selects is artlite._native)
from .runtime import Program, Tensor, bfloat16, empty, from_numpy

settings.warn_unknown()

# Re-export low-level C++ bindings for advanced usage
Kernel = _native.Kernel
Error = _native.Error
ExecutableError = _native.ExecutableError
DispatchError = _native.DispatchError
HeapFullError = _native.HeapFullError  # ty: ignore[missing-attribute]  # (the build's stub omits it)
Device = _native.Device

__all__ = ["ArgDirection", "ArgSpec", "Device", "DispatchError", "Error", "ExecutableError", "HeapFullError", "Kernel",
           "Program", "Tensor", "bfloat16", "empty", "from_numpy", "profiling", "settings", "txn"]
