"""The MOSS-Image VAE's decode (diffusers' ``AutoencoderKLFlux2``), in its own environment.

The pipeline's latents (1, 128, H, W) are the DiT's; the official decode is the VAE's BatchNorm's statistics undone
(``z * sqrt(running_var + eps) + running_mean``), the 2 x 2 latent patch unpacked (128 -> 32 channels at 2 H, 2 W),
``vae.decode`` fp32, the range clamped to [-1, 1] and the image written.

torch and diffusers are not the engine's dependencies (``tests/test_no_torch.py``): run this file with a separate
environment that has them::

    uv venv /tmp/moss-vae && uv pip install --python /tmp/moss-vae/bin/python torch diffusers
    /tmp/moss-vae/bin/python tests/moss_image/moss_vae.py latents.npy image.png --height 512 --width 512

The latents file is the pipeline's ``sample`` output (``numpy.save`` of the (1, 128, H, W) fp32 array).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2


def decode(latents: np.ndarray, vae_path: str, *, height: int, width: int) -> np.ndarray:
    """The pipeline's latents -> the image (1, 3, height, width) fp32 in [0, 1]."""
    vae = AutoencoderKLFlux2.from_pretrained(vae_path, torch_dtype=torch.float32, local_files_only=True).eval()
    bn, eps = vae.bn, vae.config.batch_norm_eps
    z = torch.from_numpy(np.ascontiguousarray(latents, np.float32)).to(torch.float32)
    assert z.shape == (1, 128, height // 16, width // 16), z.shape
    z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    with torch.no_grad():
        images = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
    return (images * 0.5 + 0.5).clamp(0, 1).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="MOSS-Image's VAE decode")
    ap.add_argument("latents", help="the pipeline's latents (.npy: 1, 128, H/16, W/16)")
    ap.add_argument("image", help="the PNG to write")
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--vae", default=str(Path.home() / ".artlite/models/OpenMOSS-Team/MOSS-Image-SFT/vae"))
    ap.add_argument("--npz", default="", help="also write the raw image array to this .npy")
    args = ap.parse_args()
    pixels = decode(np.load(args.latents), args.vae, height=args.height, width=args.width)
    if args.npz:
        np.save(args.npz, pixels)
    from PIL import Image

    img = Image.fromarray((pixels[0].transpose(1, 2, 0) * 255.0).round().astype(np.uint8))
    img.save(args.image)
    print(f"wrote {args.image}: {img.size[0]}x{img.size[1]}, mean {pixels.mean():.4f}, "
          f"range [{pixels.min():.3f}, {pixels.max():.3f}]")


if __name__ == "__main__":
    main()
