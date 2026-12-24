"""The vision overlay's DDR image store on the host (``images.ImageStore`` over a stand-in device): sub-allocation from
chunks, own buffers freed when they grow, the buffer that owners share, a layout restored on another device, the shim
addresses of a transaction found by image and rewritten for other images."""

import numpy as np
import pytest

from artlite.vision import images
from artlite.vision.images import ImageStore


class FakeDevice:
    """The overlay device's buffers by name: host arrays at fixed addresses."""

    def __init__(self) -> None:
        self.buffers: dict[str, np.ndarray] = {}
        self.ids: dict[str, int] = {}  # (a buffer's address: its allocation's number)
        self.n = 0
        self.device = object()

    def alloc(self, name: str, nbytes: int) -> None:
        self.adopt(name, np.zeros(nbytes, np.uint8))

    def adopt(self, name: str, buffer: np.ndarray) -> None:
        assert name not in self.buffers, name
        self.buffers[name] = buffer
        self.ids[name], self.n = self.n, self.n + 1

    def free(self, name: str) -> None:
        del self.buffers[name]

    def alloc_all(self, sizes: dict[str, int]) -> None:
        for name, nbytes in sizes.items():
            if name not in self.buffers:
                self.alloc(name, nbytes)

    def view(self, name: str) -> np.ndarray:
        return self.buffers[name]

    def address(self, name: str, offset: int = 0) -> int:
        return (1 << 40) * (1 + self.ids[name]) + offset

    def flush(self, name: str, offset: int, nbytes: int) -> None:
        pass

    def fetch(self, name: str, offset: int, nbytes: int) -> None:
        pass


class Store(ImageStore):
    CHUNK = 1 << 16


def test_alloc_and_layout_restore() -> None:
    """Images land in chunks (a larger one in a separate buffer); the layout rebuilds the same buffers and images on
    another device."""
    a = Store(FakeDevice())
    for name, n in (("a", 5000), ("b", 40000), ("c", 30000), ("big", 200000), ("a", 100)):
        a.alloc(name, n)
    a.write("b", np.arange(100, dtype=np.uint8), 8)
    assert a.names() == ["a", "b", "c", "big"] and a.span("a")[2] == 8192 and a.span("big")[0].startswith("_big")
    b = Store(FakeDevice())
    b.restore(a.layout())
    assert b.names() == a.names() and [b.address(n) for n in b.names()] == [a.address(n) for n in a.names()]
    assert not b.read("b", 100, 8).any()  # (restored images are zero: the owner writes them)
    b.alloc("d", 1000)  # (the restored device goes on in the newest chunk, where the first left off)
    a.alloc("d", 1000)
    assert b.span("d") == a.span("d")


def test_weights_in_a_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model's weights lie one after another in one buffer of ``overlay.alloc_weights`` (its pages by their size); an
    image the store has stays where it is."""
    dev = FakeDevice()
    s, asked = Store(dev), []

    def weights(device: object, nbytes: int) -> np.ndarray:
        asked.append((device, nbytes))
        return np.zeros(nbytes, np.uint8)

    monkeypatch.setattr(images, "alloc_weights", weights)
    s.alloc("b", 100)
    s.alloc_group({"a": 5000, "b": 5000, "c": 4096})
    s.alloc_group({"a": 5000})  # (nothing new: no buffer)
    group = s.span("a")[0]
    assert asked == [(dev.device, 8192 + 4096)] and dev.buffers[group].nbytes == 8192 + 4096
    assert s.span("a") == (group, 0, 8192) and s.span("c") == (group, 8192, 4096) and s.span("b")[0] != group


def test_refs_resolve() -> None:
    """The shim addresses of a transaction by image, then the same words for other images of the layout."""
    s = Store(FakeDevice())
    for name in ("x.0", "x.1", "y"):
        s.alloc(name, 8192)
    words = np.zeros(20, np.uint32)
    addrs = [(2, s.address("x.0", 100)), (7, s.address("y", 4096)), (11, s.address("x.0", 8000))]
    for i, a in addrs:
        words[i], words[i + 1] = a & 0xFFFFFFFF, a >> 32
    refs = s.refs(*np.array(addrs).T)
    assert refs[1] == ["x.0", "y"] and refs[2].tolist() == [[0, 100], [1, 4096], [0, 8000]]
    s.resolve(words, refs, lambda n: "x.1" if n == "x.0" else n)
    got = [int(words[i]) | int(words[i + 1]) << 32 for i, _ in addrs]
    assert got == [s.address("x.1", 100), s.address("y", 4096), s.address("x.1", 8000)]


def test_own() -> None:
    """An own image has a buffer of its own, freed when a larger one replaces it; the buffers' names stay unique."""
    s = Store(FakeDevice())
    s.alloc("a", 5000, own=True)
    s.alloc("b", 1000)
    first = s.address("a")
    s.alloc("a", 8192, own=True)  # (large enough: kept)
    assert s.address("a") == first
    s.alloc("a", 9000, own=True)
    assert s.address("a") != first and len(s.dev.buffers) == 2 and s.span("a")[2] == 12288
    s.alloc("c", 100, own=True)
    assert len({s.span(n)[0] for n in "abc"}) == 3 and len(s.dev.buffers) == 3


def test_shared() -> None:
    """Owners lay their images out from the shared buffer's start, each image its largest size; the buffer as large as
    the largest owner's layout, replaced (the old one freed) when it grows; claims tell an owner whether another one
    ran since."""
    s = Store(FakeDevice())
    s.shared("dit", {"x": 5000, "y": 8192})
    assert s.span("x")[1:] == (0, 8192) and s.span("y")[1:] == (8192, 8192)
    s.shared("vae", {"a": 4096, "b": 20000})
    base = s.address("x")
    assert s.span("a")[1:] == (0, 4096) and s.span("b")[1:] == (4096, 20480) and s.address("a") == base
    assert not s.claim("dit") and not s.claim("dit") and s.claim("vae") and s.claim("dit") and not s.claim("dit")
    s.shared("dit", {"x": 100})  # (smaller: nothing moves)
    assert s.span("y")[1] == 8192
    s.shared("dit", {"x": 9000})  # (grows within the buffer: the images after it move)
    assert s.address("y") == base + 12288 and s.dev.view(s.span("y")[0]).nbytes == 24576
    s.shared("vae", {"c": 20000})  # (past the buffer: a new one, every owner's images in it)
    assert len(s.dev.buffers) == 1 and s.dev.view(s.span("c")[0]).nbytes == 4096 + 20480 + 20480
    assert s.address("x") not in (base, 0) and s.span("x")[1:] == (0, 12288) and s.span("c")[1] == 24576
    assert not s.claim("vae")  # (a new buffer: zeros)
