"""LoRAs of MOSS-Image's DiT (``artlite.lora``): the checkpoint's tensors a file changes, by the names the community's
files give them (kohya's, ComfyUI's, diffusers' and PEFT's prefixes before the checkpoint's own names;
``layers.<i>.proj.qkv``: q, k and v of a checkpoint whose three are one matrix)."""

from collections.abc import Sequence

from artlite.hf_model import HfModel
from artlite.lora import Change, read

TRAINING = ("crepa_projector",)  # (SimpleTuner's: a loss' projection of the activations, not the model's)


def changes(hf: HfModel, files: Sequence[tuple[str, float]]) -> dict[str, list[Change]]:
    """The LoRA files' (path, strength) changes by the DiT's tensor (its name in ``hf``), checked against its shapes."""
    out: dict[str, list[Change]] = {}
    if not files:
        return out
    shapes = {n: hf.hf_array(n).shape for n in hf.hf_names() if n.endswith((".weight", ".bias"))}
    modules = {n.rsplit(".", 1)[0] for n in shapes}
    fused = {f"{m}kv": [m[:-1] + x for x in "qkv"] for m in modules if m.endswith(".proj.q")}
    for path, strength in files:
        for name, own in read(path, strength, modules, fused=fused, training=TRAINING).items():
            for c in own:
                if c.shape != shapes.get(name):
                    raise ValueError(f"{path}: {name}: a change of {c.shape} for weights of {shapes.get(name)}")
            key = f"blk.{name.removeprefix('layers.')}" if name.startswith("layers.") else name
            out.setdefault(key, []).extend(own)
    return out
