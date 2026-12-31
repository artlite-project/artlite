"""LFM3-VL's images on the NPU for the lfm3 language models (``NpuVision``): an image at its encoder size
(``host.image_pixels``: between ``min_tokens`` and ``max_tokens`` merged tokens, after the mmproj's
``image_input_max_pixels``), its embeddings (``models.lfm3vl.encoder.Encoder``: on the vision overlay in a separate
hardware context; with LFM3-Omni's mmproj on the one its speech networks share,
``artlite.vision.shell.shared_device``) and its tokens (``images.Grid.sequence``).

A video's frames go through in pairs (``pairs``: a program per size, as an image's).

Every load packs the weights from the mmproj file (BF16 / F16 / Q8_0 -> BFP16: ``artlite.vision.weights``, the native
packer). The encoder's built state (the programs of the smallest and the largest images, the layout and commands) is
cached as Qwen3-VL's (``artlite.vision.shell``), keyed by the mmproj file and the code; another size's program is built
on its first image and kept in the cache directory too. An image's embeddings are kept by its pixels' digest, so a
conversation's image runs the encoder once.
"""

import numpy as np
from PIL import Image

from artlite.model_config import ClipConfig
from artlite.vision.device import VisionDevice
from artlite.vision.program import ProgramStore
from artlite.vision.shell import (
    require_dims,
    require_half_norm,
    require_projector,
    require_token_bounds,
)
from artlite.vision.vit import kinds_of
from artlite.vision.weights import gguf_getter
from artlite.vision.windows import TOKEN_PX

from ..image_encoder import NpuImageEncoder
from ..images import Grid
from . import encoder as V
from .conv import GW_MAX
from .host import MAX_TOKENS, image_pixels, token_bounds

PROJECTORS = ("lfm3vl",)  # the mmproj projector types (``clip.projector_type``) of the encoder


class NpuVision(NpuImageEncoder[V.Encoder]):
    """The vision encoder and projector of an mmproj file (projector ``lfm3vl``) on the NPU; an image's merged tokens
    between ``min_tokens`` and ``max_tokens`` (llama.cpp's ``--image-min-tokens`` / ``--image-max-tokens``; default the
    mmproj's bounds, its ``image_min_pixels`` / ``image_max_pixels`` over 1024, the maximum at most 4096:
    LFM3-VL-2B 64 .. 4096, LFM3-Omni-2B 64 .. 2048)."""

    KIND = "lfm3vl"
    MODULES = ("models.lfm3vl.npu",)
    MOST_TOKENS = MAX_TOKENS  # (also a video's pairs' most)
    MOST_PER_ROW = GW_MAX
    markup = ("<|vision_start|>", "<|vision_end|>")  # (around an image's tokens: llama.cpp's mtmd, the chat template's)

    def __init__(self, path: str, *, min_tokens: int | None = None, max_tokens: int | None = None, load: bool = True):
        super().__init__(path)
        self.clip = c = ClipConfig.from_gguf(self.gguf)
        require_projector(path, c.projector, PROJECTORS, "LFM3-VL")
        require_dims(path, "a vision encoder", {"hidden": (c.hidden, V.H), "heads": (c.heads, V.HEADS),
                                                "KV heads": (c.kv_heads, V.KVH), "FFN": (c.ffn, V.FFN),
                                                "patch": (c.patch_size, V.PATCH), "merge": (c.merge, 2)})
        require_half_norm(path, c)
        self.min_tokens, self.max_tokens = token_bounds(c.min_pixels, c.max_pixels, min_tokens, max_tokens)
        require_token_bounds(self.min_tokens, self.max_tokens)
        self.encoder = None
        if load:  # (else ``build`` on a device of the caller's: ``shared_device``)
            self.load()

    def weights(self) -> dict:
        return V.weights(gguf_getter(self.gguf), kinds_of(self.gguf.tensor_info, self.clip.layers, V.CONV_PROBE),
                         self.clip.projection_dim)

    def network(self, npu: VisionDevice, w: dict, *, max_bands: int, state: dict | None, store: ProgramStore
                ) -> V.Encoder:
        return V.Encoder(npu, w, max_bands=max_bands, state=state, store=store)

    def pixels(self, im: Image.Image) -> tuple[np.ndarray, Grid]:
        px = image_pixels(im, min_tokens=self.min_tokens, max_tokens=self.max_tokens,
                          input_max_pixels=self.clip.input_max_pixels)
        grid = Grid(px.shape[0] // TOKEN_PX, px.shape[1] // TOKEN_PX)
        if grid.gw > GW_MAX:
            raise ValueError(f"an image of {grid.gw} tokens per row (at most {GW_MAX})")
        return px, grid
