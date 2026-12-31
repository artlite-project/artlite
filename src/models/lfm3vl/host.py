"""LFM3-VL's images in the lfm3 language models (their mmproj, projector ``lfm3vl``: LFM3-VL-2B's, d1-2B's): an image's
size and pixels, its tokens.

Size (``target_size``): the whole image at its aspect, no tiles: each side rounded to a multiple of ``TOKEN_PX`` (the
patch 16 times the 2 x 2 merge: 32 pixels), then scaled into [min_tokens, max_tokens] merged tokens (transformers'
``smart_resize`` of Qwen2-VL in float64, round half to even, as llama.cpp's ``mtmd_image_preprocessor_lfm3vl``; the
bounds: the mmproj's ``image_min_pixels`` / 1024 = 64 tokens and at most 4096, where llama.cpp's default maximum is
2116: ``MIN_TOKENS``, ``MAX_TOKENS``), taken from the original by Pillow's bicubic filter (llama.cpp's is Pillow's with
torchvision's int16 weights: a pixel at most a level apart). An image of more pixels than the mmproj's
``image_input_max_pixels`` (d1's: 1638400) is first downscaled to at most as many (``image_pixels``), and the rule above
takes that image as the original, as llama.cpp's.

Tokens: the chat template's ``<|vision_start|><|image|><|vision_end|>`` per image (``IMAGE``: ``models.lfm.lfm``
splices the image's tokens in, ``models.sequence.splice_media``), the placeholder replaced by the image's merged tokens
(gh x gw, raster order: ``Grid.sequence``), one position each (the language model's positions are 1-D).

Videos (``video_plan``: transformers' ``Lfm3VlVideoProcessor`` and LFM3-Omni's processor as llama.cpp's mtmd runs them,
``MTMD_VIDEO_TEMPLATE_LFM3`` / ``_LFM3_OMNI``): ``models.video_plan``'s, of at most 768 frames (with the soundtrack,
LFM3-Omni: 384), in the place of the chat template's ``<|video|>``.
"""

import math

import numpy as np
from PIL import Image

from artlite.vision.windows import TOKEN_PX

from ..images import resized
from ..video_plan import VideoPlan

MIN_TOKENS, MAX_TOKENS = 64, 4096  # (an image's merged tokens: the mmproj's min pixels / 1024, the cap)
IMAGE = "<|image|>"  # (the chat template's place of an image, between <|vision_start|> and <|vision_end|>)
VIDEO = "<|video|>"  # (the chat template's place of a video, between <|vision_start|> and <|vision_end|>)
FRAMES, FRAMES_HEARD = 768, 384  # (a video's frames at most; with its soundtrack)


def token_bounds(min_pixels: int, max_pixels: int, min_tokens: int | None = None,
                 max_tokens: int | None = None) -> tuple[int, int]:
    """An image's merged tokens at least and at most: ``min_tokens`` / ``max_tokens`` where given, else the mmproj's
    ``image_min_pixels`` / ``image_max_pixels`` over 1024, the maximum at most ``MAX_TOKENS``."""
    return min_tokens or max(1, min_pixels // 1024), max_tokens or min(MAX_TOKENS, max_pixels // 1024)


def target_size(width: int, height: int, *, min_tokens: int = MIN_TOKENS, max_tokens: int = MAX_TOKENS
                ) -> tuple[int, int]:
    """(width, height) of an image's encoder input: multiples of ``TOKEN_PX`` (a merged token's pixels per side) of
    between min_tokens and max_tokens tokens at about the image's aspect (module docstring)."""
    f, h, w = TOKEN_PX, float(height), float(width)
    min_px, max_px = min_tokens * f * f, max_tokens * f * f
    hb, wb = round(h / f) * f, round(w / f) * f  # (Python's round: half to even, as C's nearbyint)
    if hb * wb > max_px:
        beta = math.sqrt(h * w / max_px)
        hb, wb = math.floor(h / beta / f) * f, math.floor(w / beta / f) * f
    elif hb * wb < min_px:
        beta = math.sqrt(min_px / (h * w))
        hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return max(f, wb), max(f, hb)


def image_pixels(im: Image.Image, *, min_tokens: int = MIN_TOKENS, max_tokens: int = MAX_TOKENS,
                 input_max_pixels: int = 0) -> np.ndarray:
    """An RGB image at its encoder size (``target_size``): uint8 (H, W, 3). An image of more than ``input_max_pixels``
    pixels (0: no bound) is first downscaled by Pillow's bicubic filter, its sides int(side x scale) at the scale that
    gives as many (llama.cpp's)."""
    w, h = im.size
    if 0 < input_max_pixels < w * h:
        scale = math.sqrt(input_max_pixels / (w * h))
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)
    return resized(im, target_size(*im.size, min_tokens=min_tokens, max_tokens=max_tokens))


def video_plan(n_frames: int, fps: float, width: int, height: int, *, heard: bool) -> VideoPlan:
    """The plan of a video stream (``models.video.Info``), with its soundtrack (``heard``) or not (module docstring)."""
    return VideoPlan.of(n_frames, fps, width, height, most=FRAMES_HEARD if heard else FRAMES, tokens=MAX_TOKENS,
                        image_size=target_size)
