"""LoRA files (safetensors) merged into a model's weights at its load (``read``, ``merge``, ``apply``).

A LoRA changes a linear's weights by ``strength * alpha / rank * up @ down``. The NPU's GEMMs read bfp16 weights, whose
grid is coarser than a typical change (MOSS-Image's 4-step LoRA: a twentieth of a grid step on average): the merge
(``_native.lora_merge``) keeps every weight's own bfp16 value and adds the change rounded at random to the grid, the
fraction as the probability, so that the products carry the change's mean and the base model's rounding stays what it is
without a LoRA (a block that a strong LoRA changes by several steps: the sum to the nearest). The merged weights cost no
NPU time; they take the packed size of the base's (nothing else is kept). Weights that stay on the host take the change
in fp32 (``apply``).

A file's changes of a module's weight (``Change``), as ComfyUI computes them (but for a DoRA whose magnitudes are of a
fused matrix and whose LoRAs are of its parts: ComfyUI leaves the magnitudes out):

- ``Pair``: a LoRA's matrices.
- ``Kron``: LoKr's Kronecker product ``w1 (x) w2``, each a matrix or a product of two (only then an alpha counts: files
  of whole matrices have a placeholder).
- ``Hadamard``: LoHa's ``(a1 @ b1) * (a2 @ b2)``.
- ``Dora``: one of these with DoRA's magnitudes: ``m / |W| (W + change) - W``, |W| the norms of W's rows.
- ``Diff``: the difference itself, of a matrix, a norm's weights or a bias.

Names: kohya's and ComfyUI's (``lora_down`` / ``lora_up`` with ``alpha``; a module's name with underscores after
``lora_unet_``, or dotted after ``diffusion_model.``), diffusers' and PEFT's (``lora_A`` / ``lora_B``; ``transformer.``,
``base_model.model.``; alpha from the header's ``lora_adapter_metadata`` or the ``adapter_config.json`` next to the
file). Without an alpha a file's scale is 1, as every tool has it. What a file has besides (replaced weights, a control
adapter's inputs, the matrices of custom adapters) is refused: the image without it would not be the file's.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import ml_dtypes
import numpy as np

from . import _native
from .model_config import model_path

_DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64,
           "F8_E4M3": ml_dtypes.float8_e4m3fn, "F8_E5M2": ml_dtypes.float8_e5m2}
# a tensor's name after its module's: the part of the change
_PARTS = {f"{a}{b}": part for part, names in (("down", ("lora_down", "lora_A", "lora.down", "lora_A.default")),
                                              ("up", ("lora_up", "lora_B", "lora.up", "lora_B.default")))
          for a in names for b in (".weight", "")}
_PARTS |= {n: n for n in ("alpha", "dora_scale", "lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b",
                          "hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b", "diff", "diff_b")}
_PARTS |= {"w_norm": "diff", "b_norm": "diff_b"}  # (LyCORIS' names of a norm's differences)
_NAME = re.compile(rf"(.+?)[._]({'|'.join(sorted(map(re.escape, _PARTS), key=len, reverse=True))})")
_PREFIXES = ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.")
_FLAT = ("lora_unet_", "lora_transformer_")  # (before a module's name with underscores)


def _f32(a: np.ndarray) -> np.ndarray:
    """A tensor's values as fp32 (an fp32 one in place)."""
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return np.require(a, np.float32, ["C", "A"])


@dataclass(frozen=True)
class Pair:
    """``scale * up @ down``: up (R, rank), down (rank, C), as the file has them."""

    up: np.ndarray
    down: np.ndarray
    scale: float

    @property
    def shape(self) -> tuple[int, ...]:
        return self.up.shape[0], self.down.shape[1]

    def rows(self, a: int, b: int) -> Pair:
        return replace(self, up=self.up[a:b])

    def delta(self, w: Callable[[], np.ndarray]) -> np.ndarray:
        return np.float32(self.scale) * (_f32(self.up) @ _f32(self.down))


@dataclass(frozen=True)
class Diff:
    """``scale * a``, a matrix or a vector."""

    a: np.ndarray
    scale: float

    @property
    def shape(self) -> tuple[int, ...]:
        return self.a.shape

    def rows(self, a: int, b: int) -> Diff:
        return replace(self, a=self.a[a:b])

    def delta(self, w: Callable[[], np.ndarray]) -> np.ndarray:
        return np.float32(self.scale) * _f32(self.a)


@dataclass(frozen=True)
class Kron:
    """``scale * w1 (x) w2`` (fp32 matrices), its rows from ``first`` on, ``count`` of them (None: all)."""

    w1: np.ndarray
    w2: np.ndarray
    scale: float
    first: int = 0
    count: int | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        rows = self.w1.shape[0] * self.w2.shape[0] if self.count is None else self.count
        return rows, self.w1.shape[1] * self.w2.shape[1]

    def rows(self, a: int, b: int) -> Kron:
        return replace(self, first=self.first + a, count=min(b, self.shape[0]) - a)

    def delta(self, w: Callable[[], np.ndarray]) -> np.ndarray:
        (n, cols), r2 = self.shape, self.w2.shape[0]
        i0, i1 = self.first // r2, -(-(self.first + n) // r2)
        out = (np.float32(self.scale) * self.w1[i0:i1])[:, None, :, None] * self.w2[None, :, None, :]
        return out.reshape(-1, cols)[self.first - i0 * r2:][:n]


@dataclass(frozen=True)
class Hadamard:
    """``scale * (a1 @ b1) * (a2 @ b2)``."""

    a1: np.ndarray
    b1: np.ndarray
    a2: np.ndarray
    b2: np.ndarray
    scale: float

    @property
    def shape(self) -> tuple[int, ...]:
        return self.a1.shape[0], self.b1.shape[1]

    def rows(self, a: int, b: int) -> Hadamard:
        return replace(self, a1=self.a1[a:b], a2=self.a2[a:b])

    def delta(self, w: Callable[[], np.ndarray]) -> np.ndarray:
        out = _f32(self.a1) @ _f32(self.b1)
        out *= np.float32(self.scale) * (_f32(self.a2) @ _f32(self.b2))
        return out


@dataclass(frozen=True)
class Dora:
    """``strength * (m / |W| (W + change) - W)``: magnitudes m of W's rows, |W| their norms."""

    change: Pair | Kron | Hadamard
    magnitude: np.ndarray  # (R, 1)
    strength: float

    @property
    def shape(self) -> tuple[int, ...]:
        return self.change.shape

    def rows(self, a: int, b: int) -> Dora:
        return replace(self, change=self.change.rows(a, b), magnitude=self.magnitude[a:b])

    def delta(self, w: Callable[[], np.ndarray]) -> np.ndarray:
        base = w()
        norm = np.sqrt(np.einsum("ij,ij->i", base, base))[:, None] + np.finfo(np.float32).eps
        out = self.change.delta(w)
        out += base
        out *= _f32(self.magnitude) / norm
        out -= base
        out *= np.float32(self.strength)
        return out


Change = Pair | Diff | Kron | Hadamard | Dora


def parse(text: str, find: Callable[[str], str] = model_path) -> list[tuple[str, float]]:
    """``--lora``'s ``FILE[:STRENGTH][,FILE[:STRENGTH]...]`` -> each file's path (``find``: of a name as given) and
    strength (default 1)."""
    out = []
    for item in filter(None, (s.strip() for s in text.split(","))):
        name, colon, number = item.rpartition(":")
        try:
            strength = float(number) if colon else 1.0
        except ValueError:  # (a colon of the path: C:\...)
            name, strength = item, 1.0
        if not colon:
            name = item
        if not name or not math.isfinite(strength):
            raise ValueError(f"LoRA {item!r}: FILE or FILE:STRENGTH")
        out.append((find(name), strength))
    return out


def spell(files: Iterable[tuple[str, float]]) -> str:
    """``parse``'s text of its result."""
    return ",".join(path if strength == 1 else f"{path}:{strength:g}" for path, strength in files)


def _tensors(path: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """A safetensors file's tensors, read in place (BF16 as uint16), and its metadata."""
    data = np.memmap(path, np.uint8, "r")
    n = struct.unpack_from("<Q", data, 0)[0] if data.size >= 8 else data.size
    if n > data.size - 8:
        raise ValueError(f"{path}: not a safetensors file")
    _native.page_hint(data, "willneed", np.zeros(1, np.int64), data.size)  # (read ahead: the merge reads it all)
    header = json.loads(bytes(data[8:8 + n]))
    meta = header.pop("__metadata__", None) or {}
    out = {}
    for name, e in header.items():
        if e["dtype"] not in _DTYPES:
            raise NotImplementedError(f"{path}: {name}: {e['dtype']} tensors")
        begin, end = e["data_offsets"]
        out[name] = data[8 + n + begin:8 + n + end].view(_DTYPES[e["dtype"]]).reshape(e["shape"])
    return out, meta


def _config(path: str, meta: dict[str, str]) -> dict | None:
    """The PEFT configuration a file comes with: diffusers' in its header, PEFT's own in its directory."""
    if text := meta.get("lora_adapter_metadata"):
        return {k.removeprefix("transformer."): v for k, v in json.loads(text).items()}
    config = os.path.join(os.path.dirname(path), "adapter_config.json")
    if os.path.basename(path).startswith("adapter_model") and os.path.exists(config):
        with open(config) as f:
            return json.load(f)
    return None


def _peft_scale(config: dict, module: str, rank: int) -> float:
    """A module's scale by its PEFT configuration (``alpha_pattern``'s keys end or match a module's name)."""
    alpha = next((v for k, v in (config.get("alpha_pattern") or {}).items() if re.fullmatch(rf"(.*\.)?({k})", module)),
                 config.get("lora_alpha"))
    if alpha is None:
        return 1.0
    return float(alpha) / (math.sqrt(rank) if config.get("use_rslora") else rank)


def module_name(name: str, modules: Mapping[str, str]) -> str | None:
    """The model's module that a file calls ``name`` (``modules``: the model's names by their form with underscores),
    None: none."""
    for flat in _FLAT:
        if name.startswith(flat):
            return modules.get(name.removeprefix(flat))
    for prefix in _PREFIXES:
        name = name.removeprefix(prefix)
    return name if modules.get(name.replace(".", "_")) == name else None


def _change(p: dict[str, np.ndarray], *, strength: float, where: str, config: dict | None, module: str) -> Change | None:
    """A module's change of its weight from its parts (None: only an alpha or a bias's)."""
    def product(name: str) -> tuple[np.ndarray, int | None]:
        """LoKr's matrix ``name``, whole or a product (then its rank)."""
        if name in p:
            return _f32(p[name]), None
        a, b = part(f"{name}_a"), part(f"{name}_b")
        return _f32(a) @ _f32(b), b.shape[0]

    def part(name: str) -> np.ndarray:
        if name not in p:
            raise ValueError(f"{where}: no {name} matrix")
        if p[name].ndim != 2:
            raise ValueError(f"{where}: {name} {p[name].shape}: a matrix expected")
        return p[name]

    def scale(rank: int) -> float:
        if "alpha" in p:
            return float(_f32(p["alpha"]).reshape(-1)[0]) / rank
        return 1.0 if config is None else _peft_scale(config, module, rank)

    kinds = [k for k in ("lora", "lokr", "hada", "diff") if any(n in p for n in _KINDS[k])]
    if len(kinds) > 1:
        raise ValueError(f"{where}: both {kinds[0]} and {kinds[1]} tensors")
    out: Change
    if not kinds:
        if "dora_scale" in p:
            raise ValueError(f"{where}: a dora_scale without a LoRA's matrices")
        return None
    k = 1.0 if "dora_scale" in p else strength
    if kinds == ["lora"]:
        up, down = part("up"), part("down")
        if up.shape[1] != down.shape[0]:
            raise ValueError(f"{where}: up {up.shape} and down {down.shape} matrices")
        out = Pair(up, down, k * scale(down.shape[0]))
    elif kinds == ["lokr"]:
        (w1, r1), (w2, r2) = product("lokr_w1"), product("lokr_w2")
        if w1.ndim != 2 or w2.ndim != 2:
            raise ValueError(f"{where}: lokr_w1 {w1.shape} and lokr_w2 {w2.shape}: matrices expected")
        rank = r2 or r1
        out = Kron(w1, w2, k * (scale(rank) if rank else 1.0))
    elif kinds == ["hada"]:
        m = [part(f"hada_{n}") for n in ("w1_a", "w1_b", "w2_a", "w2_b")]
        if m[0].shape[1] != m[1].shape[0] or m[2].shape[1] != m[3].shape[0] or \
                (m[0].shape[0], m[1].shape[1]) != (m[2].shape[0], m[3].shape[1]):
            raise ValueError(f"{where}: LoHa matrices of {', '.join(str(a.shape) for a in m)}")
        out = Hadamard(*m, k * scale(m[1].shape[0]))
    else:
        out = Diff(p["diff"], k)
    if "dora_scale" in p:
        m = p["dora_scale"]
        if isinstance(out, Diff) or m.shape != (out.shape[0], 1):
            raise NotImplementedError(f"{where}: a dora_scale of {m.shape} for weights of {out.shape} (one per output)")
        return Dora(out, m, strength)
    return out


_KINDS = {"lora": ("up", "down"), "lokr": [n for n in _PARTS if n.startswith("lokr")],
          "hada": [n for n in _PARTS if n.startswith("hada")], "diff": ("diff",)}


def read(path: str, strength: float, modules: Iterable[str], *, fused: Mapping[str, Sequence[str]] | None = None,
         training: Sequence[str] = ()) -> dict[str, list[Change]]:
    """A file's changes at ``strength`` by the tensors they change: ``<module>.weight`` and ``<module>.bias`` of the
    model's ``modules`` (their dotted names). ``fused``: names of matrices that hold several modules' rows, equally many
    each, by those modules (a file's change of one is theirs). ``training``: modules a trainer saves that the model does
    not run (left out). ValueError: a module the model does not have, a change without all its matrices;
    NotImplementedError: tensors of anything else."""
    fused = fused or {}
    tensors, meta = _tensors(path)
    config = _config(path, meta)
    parts: dict[str, dict[str, np.ndarray]] = {}
    for name, a in tensors.items():
        m = _NAME.fullmatch(name)
        if m is None:
            if module_name(name, {t.replace(".", "_"): name for t in training}) or \
                    any(f".{name}".find(f".{t}.") >= 0 for t in training):
                continue
            raise NotImplementedError(f"{path}: {name}: neither a LoRA's tensor nor a LoKr's, a LoHa's, a DoRA's or a "
                                      f"difference of weights")
        parts.setdefault(m[1], {})[_PARTS[m[2]]] = a
    if not parts:
        raise ValueError(f"{path}: no LoRA tensors")
    if config and config.get("use_dora") and not any("dora_scale" in p for p in parts.values()):
        raise NotImplementedError(f"{path}: a DoRA adapter without its dora_scale tensors")
    flat = {m.replace(".", "_"): m for m in (*modules, *fused)}
    named: dict[str, tuple[str, dict[str, np.ndarray]]] = {}  # (module -> the file's name of it, its parts)
    unknown = []
    for name, p in parts.items():
        module = module_name(name, flat)
        if module is None:
            unknown.append(name)
        else:
            _, held = named.setdefault(module, (name, {}))
            if both := held.keys() & p.keys():
                raise ValueError(f"{path}: {name}: {', '.join(sorted(both))} under two names")
            held.update(p)
    for module, own in fused.items():  # (a fused matrix' magnitudes, its LoRAs its parts')
        if module in named and set(named[module][1]) == {"dora_scale"}:
            m = named.pop(module)[1]["dora_scale"]
            if any(o not in named or "dora_scale" in named[o][1] for o in own) or m.shape[0] % len(own):
                raise ValueError(f"{path}: {module}: a dora_scale without its LoRAs")
            n = m.shape[0] // len(own)
            for i, o in enumerate(own):
                named[o][1]["dora_scale"] = m[i * n:(i + 1) * n]
    out: dict[str, list[Change]] = {}
    for module, (name, p) in named.items():
        change = _change(p, strength=strength, where=f"{path}: {name}", config=config, module=module)
        if change is not None and module in fused:
            own = fused[module]
            if change.shape[0] % len(own):
                raise ValueError(f"{path}: {name}: a change of {change.shape} of {len(own)} matrices")
            n = change.shape[0] // len(own)
            for i, o in enumerate(own):
                out.setdefault(f"{o}.weight", []).append(change.rows(i * n, (i + 1) * n))
        elif change is not None:
            out.setdefault(f"{module}.weight", []).append(change)
        if "diff_b" in p:
            out.setdefault(f"{module}.bias", []).append(Diff(p["diff_b"], strength))
    if unknown:
        raise ValueError(f"{path}: {len(unknown)} of its {len(parts)} modules are not this model's: "
                         f"{', '.join(unknown[:3])}{', ...' if len(unknown) > 3 else ''}")
    return out


def apply(w: np.ndarray, changes: Sequence[Change]) -> np.ndarray:
    """Weights on the host (fp32) with the changes, one after another (a DoRA's from what the earlier ones left)."""
    for c in changes:
        base = w
        w = base + c.delta(lambda base=base: base)
    return w


def merge(raw: np.ndarray, changes: Sequence[Change], name: str) -> np.ndarray:
    """The bf16 matrix ``raw`` (R, C) (uint16) with the changes merged (module docstring), as uint16; ``name``: the
    weights' (their random rounding's seed: a model loads the same weights every time)."""
    raw = np.require(raw, np.uint16, ["C", "A"])
    pairs = [c for c in changes if isinstance(c, Pair)]
    dense = None
    if any(isinstance(c, Dora) for c in changes):
        w = _f32(raw)
        pairs, dense = [], apply(w, changes) - w
    else:
        for c in changes:
            if not isinstance(c, Pair):
                d = c.delta(lambda: _f32(raw))
                dense = d if dense is None else dense + d
    out = np.empty(raw.shape, np.uint16)
    _native.lora_merge(out, raw, [(_f32(p.up), _f32(p.down), p.scale) for p in pairs], zlib.crc32(name.encode()),
                       dense=None if dense is None else np.ascontiguousarray(dense))
    return out
