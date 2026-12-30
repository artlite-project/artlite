"""The image encoders' loader on the window layout (``artlite.vision.windows``): what Qwen3-VL's, LFM3-VL's and Inkling
2's ``NpuVision`` share: the encoder built or restored on the vision device for the largest level its images need, an
image's embeddings and its tokens."""

from abc import abstractmethod
from typing import ClassVar

import numpy as np
from PIL import Image

from artlite.vision.device import VisionDevice
from artlite.vision.program import ProgramStore
from artlite.vision.shell import MediaEncoder, digest
from artlite.vision.windows import WIN, WindowEncoder

from .images import Grid
from .sequence import Sequence, load_image


class NpuImageEncoder[E: WindowEncoder](MediaEncoder):
    """An mmproj's ``windows.WindowEncoder`` (``network``) for images of at most ``max_tokens`` merged tokens, each at
    its encoder size (``pixels``)."""

    MOST_TOKENS: ClassVar[int]  # (the host's cap: the encoder is built for it whatever ``max_tokens``)
    CLS_SLOTS: ClassVar[int] = 0  # (an image's slots beside its merged tokens': a class token's, ``windows.Layout.cls``)
    encoder: E | None
    max_tokens: int

    def bands(self) -> int:
        """The encoder's largest level: its largest images' and the cap's."""
        return -(-(max(self.max_tokens, self.MOST_TOKENS) + self.CLS_SLOTS) // WIN)

    @abstractmethod
    def network(self, npu: VisionDevice, w: dict, *, max_bands: int, state: dict | None, store: ProgramStore
                ) -> E:
        """The encoder on a device (``windows.WindowEncoder``)."""

    @abstractmethod
    def pixels(self, im: Image.Image) -> tuple[np.ndarray, Grid]:
        """An image at its encoder size (uint8 (H, W, 3)) and its token grid."""

    def accept(self, state: dict) -> bool:
        return state["max_bands"] >= self.bands()

    def build(self, npu: VisionDevice, w: dict, state: dict | None, store: ProgramStore) -> list:
        if state is not None:
            state = dict(state, programs=dict(state["programs"]))
            store.restore(state["programs"])  # (the programs built after the state)
        self.encoder = self.network(npu, w, max_bands=self.bands() if state is None else state["max_bands"],
                                    state=state, store=store)
        return [self.encoder]

    def state(self) -> dict:
        return self.encoder.state() | {"max_bands": self.encoder.max_bands}

    def embeddings(self, im: Image.Image) -> tuple[np.ndarray, Grid]:
        """An image's embeddings (its merged tokens in raster order, projection_dim) and its token grid."""
        px, grid = self.pixels(im)
        encoder = self.encoder
        assert encoder is not None  # (built: ``load``, or the caller's ``shared_device``)
        return self.results.get(digest(px), lambda: encoder(px)), grid

    def sequence(self, image: str | bytes | Image.Image) -> Sequence:
        """An image (a file, its bytes or a PIL image) as the language model's tokens (the chat template's ``markup``
        around them is the prompt's)."""
        im = image if isinstance(image, Image.Image) else load_image(image)
        embd, grid = self.embeddings(im)
        return grid.sequence(embd)
