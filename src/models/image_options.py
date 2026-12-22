"""The options of an image pipeline's load, the same in ``artlite-cli`` and ``artlite-server`` (``open_pipeline``)."""

import argparse
from collections.abc import Sequence

from artlite.model_config import model_path


class Joined(argparse.Action):
    """A comma-separated list that a repeated option adds to (llama.cpp's ``--lora a --lora b``); the first one replaces
    the default."""

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: str | Sequence[object] | None, option_string: str | None = None) -> None:
        held = getattr(namespace, self.dest, None)
        setattr(namespace, self.dest, values if held is None or held is self.default else f"{held},{values}")


def add_load_options(p: argparse.ArgumentParser | argparse._ArgumentGroup) -> None:
    """``--text-encoder`` and ``--lora``."""
    p.add_argument("--text-encoder", type=model_path, metavar="FILE",
                   help="a Qwen3.5-9B GGUF file as the text encoder (MOSS-Image; default: text_encoder/)")
    p.add_argument("--lora", "--lora-scaled", action=Joined, metavar="FILE[:SCALE],...",
                   help="LoRA files (safetensors) merged into the DiT's weights at the load, each with a strength "
                        "(MOSS-Image; default 1)")
