"""MOSS-Image (OpenMOSS-Team's MOSS-Image-SFT and MOSS-Image-Base), text to image: a 42-block diffusion transformer over
the image's 2 x 2 latent patches and the prompt's rows, conditioned by Qwen3.5-9B's text model, decoded by FLUX.2's
VAE. ``pipeline``: the official pipeline's run and options (``MossImage``); ``sampling``: its scheduler, noise,
guidance and Euler update; ``modulation``: the DiT's time conditioning on the host; ``sizes``: image sizes and the
official app's presets; ``text_encoder``: the prompts' rows from Qwen3.5-9B on the NPU."""
