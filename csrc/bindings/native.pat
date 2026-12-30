# What nanobind's stub generator cannot see of errors.cpp's exceptions: what a DispatchError carries, and the one that
# is made with Python's C API (the build's stub: src/artlite/_native.pyi)
_native.DispatchError:
    class DispatchError(Error):
        state: int
        health: dict[str, int] | None
        dump: NDArray[numpy.uint32] | None
        registers: NDArray[numpy.uint32] | None
        dump_note: str

_native.__suffix__:
    class HeapFullError(Error):
        pass
