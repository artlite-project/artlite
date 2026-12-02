"""MOSS-Image's image sizes: any width and height that are positive multiples of 16 (the latents' 2 x 2 patches of
the VAE's 8x downsampling), and the official app's presets (``gradio_presets.py``): a pixel count (0.25M = 512² to
4M) at an aspect ratio, each edge rounded to a multiple of 16 (``fit_size``). The model card recommends 1M to 2M
pixels."""

import math

LATENT = 16  # (image pixels per latent pixel, each way)
RATIOS = ("1:8", "1:4", "1:3", "1:2", "9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9", "2:1", "3:1", "4:1", "8:1")
PIXELS = (262144, 1048576, 1572864, 2097152, 4194304)


def check_size(width: int, height: int) -> None:
    """ValueError unless both are positive multiples of 16."""
    if width <= 0 or height <= 0 or width % LATENT or height % LATENT:
        raise ValueError(f"{width}x{height}: the width and the height must be positive multiples of {LATENT}")


def ratio_value(ratio: str) -> float:
    """"16:9" -> 16 / 9 (width over height)."""
    w, h = map(float, ratio.split(":"))
    return w / h


def fit_size(pixels: int, ratio: str) -> tuple[int, int]:
    """(width, height) of about ``pixels`` pixels at ``ratio``, each edge rounded to the nearest multiple of 16 (at
    least 16)."""
    r = ratio_value(ratio)
    width, height = math.sqrt(pixels * r), math.sqrt(pixels / r)
    w, h = (max(LATENT, math.floor(edge / LATENT + 0.5) * LATENT) for edge in (width, height))
    return w, h
