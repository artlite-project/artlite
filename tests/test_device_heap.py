"""The amdxdna shim's device heap (``shim_xdna/device.h``, ``pdev::allocate``): a DEV BO is asked of the driver only once
the process's map of the heap shows a hole for it, so the process makes room first (``set_heap_reclaim``) and gives up
nothing for what the whole heap cannot hold. Each case runs in a fresh process (the heap is the process's, shared by
all its devices). Opens no hardware context; skipped on XRT (its heap is out of the process's sight)."""

import multiprocessing

import pytest

from artlite import backend

pytestmark = pytest.mark.skipif(backend.XRT, reason="XRT places instruction buffers itself")

MB = 1 << 20


def _in_process(f: object) -> dict[str, object]:
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(f)


def _full_heap() -> tuple[object, int, list[object]]:
    """A device whose heap is at its limit, its free bytes then, and the 1 MB DEV BOs that fill it (by address)."""
    from artlite import _native

    _native.set_heap_reclaim(lambda: False)
    dev = _native.Device()
    while dev.grow_heap():
        pass
    free = dev.heap_free()
    bufs = []
    while dev.heap_free() >= MB:
        bufs.append(dev.alloc_insts_buffer(MB))
    return dev, free, sorted(bufs, key=lambda b: b.paddr)


def _fragmented() -> dict[str, object]:
    from artlite import _native

    dev, free, bufs = _full_heap()
    first = bufs[0].paddr
    kept = bufs[0::2]  # (every other BO freed: half the heap free, in holes of 1 MB)
    del bufs
    calls = []

    def reclaim() -> bool:
        calls.append(len(kept))
        return bool(kept) and kept.pop(0) is not None  # (the lowest address first)

    _native.set_heap_reclaim(reclaim)
    big = dev.alloc_insts_buffer(4 * MB)
    out = {"calls": len(calls), "at_first": big.paddr == first}
    del big
    kept.clear()
    _native.set_heap_reclaim(lambda: False)
    out["returned"] = dev.heap_free() == free
    return out


def test_fragmented_heap() -> None:
    """Half the heap free in 1 MB holes: a 4 MB BO gives up the two BOs that open a 4 MB hole, and no more, and lies
    where the driver's best fit puts it (the start of that hole); every byte comes back."""
    out = _in_process(_fragmented)
    assert out["calls"] == 2
    assert out["at_first"]
    assert out["returned"]


def _too_large() -> dict[str, object]:
    from artlite import _native

    dev, _, bufs = _full_heap()
    calls = []

    def reclaim() -> bool:
        calls.append(len(bufs))
        return bool(bufs) and bufs.pop() is not None

    _native.set_heap_reclaim(reclaim)
    try:
        dev.alloc_insts_buffer(512 * MB + MB)
        raised = False
    except _native.HeapFullError:
        raised = True
    return {"raised": raised, "calls": len(calls), "kept": len(bufs)}


def test_larger_than_the_heap() -> None:
    """A BO the whole heap cannot hold: HeapFullError, nothing given up for it."""
    out = _in_process(_too_large)
    assert out["raised"] and out["calls"] == 0 and out["kept"] > 0
