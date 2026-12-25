"""The vision overlay's DDR images by name (``ImageStore``): sub-allocated from a few large host buffers of an overlay's
device, written and read by name (the code pages too: ``load_pages``), laid out the same on another device (``layout``
/ ``restore``), and their addresses in a transaction's shim BDs found by image and rewritten for other images (``refs``
/ ``resolve``: another layer's of the same layout)."""

from collections.abc import Callable, Iterable, Mapping

import numpy as np

from ..operators import paging
from ..overlay import OverlayDevice, alloc_weights


class ImageStore:
    """DDR images by name (``alloc`` / ``write`` / ``read`` / ``address``) in the host buffers of ``dev``, ``CHUNK``
    bytes each (a dispatch lists every buffer, and the driver's command holds some 500; an image larger than a chunk gets
    a separate buffer, and so does an image allocated ``own``), in one buffer with others allocated together
    (``alloc_group``), or in a buffer that owners never running at once share (``shared``: a model's activations and its
    decoder's tensors)."""

    CHUNK = 64 << 20

    def __init__(self, dev: OverlayDevice):
        self.dev = dev
        self._images: dict[str, tuple[str, int, int]] = {}  # (name -> chunk, offset, bytes)
        self._chunk: str | None = None  # (the newest chunk's buffer)
        self._top = self.CHUNK  # (the bytes used of the newest chunk)
        self._own: set[str] = set()  # (the images ``alloc``'d own: their buffers theirs alone)
        self._shared: str | None = None  # (the shared buffer, ``shared``)
        self._asked: dict[str, dict[str, int]] = {}  # (per owner its shared images' bytes, in the order first asked)
        self._holder: str | None = None  # (the owner that last claimed the shared buffer)

    def names(self) -> list[str]:
        """The images' names in allocation order."""
        return list(self._images)

    def span(self, name: str) -> tuple[str, int, int]:
        """An image's host buffer, its offset in it and its bytes."""
        return self._images[name]

    def load_pages(self, pager: paging.Pager, names: Iterable[str], *, words: int, n: int) -> dict[str, int]:
        """The code pages ``names`` of ``pager`` as images "_page_<name>" (``paging.Pager.slots``: n B slots of
        ``words`` words each): their device addresses by name; a hang's report names the cores' pages."""
        self.dev.watch_pages([pager])
        out = {}
        for name in names:
            pg = pager.slots(name, words=words, n=n)
            self.alloc(f"_page_{name}", pg.nbytes)
            self.write(f"_page_{name}", pg)
            out[name] = self.address(f"_page_{name}")
        return out

    def has(self, name: str) -> bool:
        return name in self._images

    def alloc(self, name: str, nbytes: int, *, own: bool = False) -> np.ndarray:
        """A DDR image of at least nbytes (an existing one of that name if it is large enough; else a new one), zeroed
        when new; returns its host view. ``own``: in a buffer of its own, freed when a larger image of the name replaces
        it (whatever addresses it: the transactions built on it, any view of it, is stale then)."""
        nbytes = -(-nbytes // 4096) * 4096
        if name in self._images and self._images[name][2] >= nbytes:
            return self._view(name)
        assert not any(name in a for a in self._asked.values()), f"{name}: a shared image"
        if name in self._own:
            self._own.discard(name)
            self.dev.free(self._images.pop(name)[0])
        if nbytes > self.CHUNK or own:  # (a separate buffer)
            chunk = self._fresh("_big")
            self.dev.alloc(chunk, nbytes)
            self._images[name] = (chunk, 0, nbytes)
            if own:
                self._own.add(name)
            return self._view(name)
        if self._top + nbytes > self.CHUNK:
            self._chunk, self._top = self._fresh("_chunk"), 0
            self.dev.alloc(self._chunk, self.CHUNK)
        self._images[name] = (self._chunk, self._top, nbytes)  # ty: ignore[invalid-assignment]  # (_top starts full)
        self._top += nbytes
        return self._view(name)

    def alloc_group(self, sizes: Mapping[str, int]) -> None:
        """A model's weights as images (name -> bytes; those the store lacks) in one buffer of their sum
        (``overlay.alloc_weights``), zeroed: a dispatch that reads many of them lists one buffer (an XRT command lists
        at most 5 regions, ``artlite.backend``)."""
        sizes = {name: -(-n // 4096) * 4096 for name, n in sizes.items() if name not in self._images}
        if not sizes:
            return
        group = self._fresh("_group")
        self.dev.adopt(group, alloc_weights(self.dev.device, sum(sizes.values())))
        at = 0
        for name, n in sizes.items():
            self._images[name] = (group, at, n)
            at += n

    def shared(self, owner: str, sizes: Mapping[str, int]) -> None:
        """Images (name -> bytes) of ``owner`` in the store's shared buffer, which owners that never run at once share:
        each owner lays out its images from the buffer's start (each as large as the largest asked of it so far, in
        the order first asked), and the buffer is as large as the largest owner's layout (a larger one replaces it and
        frees the old: every owner's images move then). An image that grows moves the owner's images after it. The
        bytes are whichever owner's ran last: an owner ``claim``s the buffer before it uses them."""
        asked = self._asked.setdefault(owner, {})
        grown = {name: -(-n // 4096) * 4096 for name, n in sizes.items()}
        grown = {name: n for name, n in grown.items() if n > asked.get(name, 0)}
        if not grown:
            return
        asked.update(grown)
        need = max(sum(a.values()) for a in self._asked.values())
        owners = [asked]
        if self._shared is None or self.dev.view(self._shared).nbytes < need:
            if self._shared is not None:
                self.dev.free(self._shared)
            self._shared, self._holder = self._fresh("_shared"), None
            self.dev.alloc(self._shared, need)
            owners = list(self._asked.values())
        for a in owners:
            at = 0
            for name, n in a.items():
                self._images[name] = (self._shared, at, n)
                at += n

    def claim(self, owner: str) -> bool:
        """``owner`` about to use its shared images (``shared``): whether another owner claimed the buffer since its
        last claim (their bytes are the other's; a new buffer's are zeros)."""
        lost, self._holder = self._holder not in (None, owner), owner
        return lost

    def _fresh(self, stem: str) -> str:
        """A buffer name not in use (buffers are named by their count when made; a freed one leaves a gap)."""
        n = len(self.dev.buffers)
        while f"{stem}{n}" in self.dev.buffers:
            n += 1
        return f"{stem}{n}"

    def _view(self, name: str) -> np.ndarray:
        chunk, off, n = self._images[name]
        return self.dev.view(chunk)[off:off + n]

    def view(self, name: str) -> np.ndarray:
        """An image's host bytes (written there: then ``flush``)."""
        return self._view(name)

    def flush(self, name: str, offset: int = 0, nbytes: int | None = None) -> None:
        """Host writes of an image (its bytes from offset on, nbytes of them: default all) -> DDR."""
        chunk, off, n = self._images[name]
        self.dev.flush(chunk, off + offset, n - offset if nbytes is None else nbytes)

    def flush_lines(self, name: str, offsets: np.ndarray) -> None:
        """Host writes of an image's cache lines (byte offsets of 64-byte lines, no repeats) -> DDR."""
        chunk, off, _ = self._images[name]
        self.dev.flush_at(chunk, off + np.asarray(offsets, np.int64))

    def fetch_lines(self, name: str, offsets: np.ndarray) -> None:
        """Drop the CPU's cached copies of an image's lines that the NPU wrote (byte offsets of 64-byte lines, no
        repeats), before the host reads a few bytes of each: cheaper than a read of the whole image. (A flush writes
        back and invalidates; the CPU wrote none of these lines.)"""
        self.flush_lines(name, offsets)

    def write(self, name: str, data: np.ndarray, offset: int = 0) -> None:
        """Host bytes -> an image (flushed)."""
        data = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        chunk, off, n = self._images[name]
        assert offset + data.size <= n, (name, offset, data.size, n)
        self.dev.view(chunk)[off + offset:off + offset + data.size] = data
        self.dev.flush(chunk, off + offset, data.size)

    def read(self, name: str, nbytes: int | None = None, offset: int = 0) -> np.ndarray:
        """An image's bytes, fetched from the device."""
        chunk, off, n = self._images[name]
        nbytes = n - offset if nbytes is None else nbytes
        self.dev.fetch(chunk, off + offset, nbytes)
        return self.dev.view(chunk)[off + offset:off + offset + nbytes].copy()

    def address(self, name: str, offset: int = 0) -> int:
        chunk, off, _ = self._images[name]
        return self.dev.address(chunk, off + offset)

    def layout(self) -> dict:
        """The DDR layout: the host buffers in creation order (name, bytes), per image its buffer, offset and bytes
        (``restore`` rebuilds it on another device)."""
        return {"buffers": [(n, self.dev.view(n).nbytes) for n in self.dev.buffers], "images": dict(self._images),
                "chunk": self._chunk, "top": self._top}

    def restore(self, layout: dict) -> None:
        """``layout()`` of a device built from the same design: the buffers this one lacks allocated together (the same
        names; ``OverlayDevice.alloc_all``), the images where they were (their bytes zero: the owner writes them)."""
        self.dev.alloc_all(dict(layout["buffers"]))
        self._images = dict(layout["images"])
        self._chunk, self._top = layout["chunk"], layout["top"]

    def refs(self, at: np.ndarray, address: np.ndarray) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Shim BD addresses of a transaction (``txn.Txn.addresses``) by image: their word indices, the images' names and
        per address its image (an index into them) and offset in it (``resolve`` rewrites them for other images: another
        layer's of the same layout)."""
        names = self.names()
        base = np.array([self.address(n) for n in names], np.int64)
        size = np.array([self._images[n][2] for n in names], np.int64)
        order = np.argsort(base)
        k = order[np.searchsorted(base[order], address, side="right") - 1]
        # (<=: an end)
        assert ((address >= base[k]) & (address <= base[k] + size[k])).all(), "a shim address outside the images"
        used, inv = np.unique(k, return_inverse=True)
        return at, [names[j] for j in used], np.stack([inv, address - base[k]], 1)

    def resolve(self, words: np.ndarray, refs: tuple, rename: Callable[[str], str]) -> None:
        """Rewrite in place the shim addresses of ``refs`` (``refs``) in words for the images ``rename`` maps theirs to
        (each of at least the bytes the old one had)."""
        idx, names, at = refs
        base = np.array([self.address(rename(n)) for n in names], np.int64)
        a = base[at[:, 0]] + at[:, 1]
        words[idx] = (a & 0xFFFFFFFF).astype(np.uint32)
        words[idx + 1] = (a >> 32).astype(np.uint32)
