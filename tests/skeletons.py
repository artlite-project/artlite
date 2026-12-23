"""Model skeletons: model files without their weights (their metadata, their tensors' names, types and shapes), committed
in ``skeletons/`` so that the apps' designs build without the model files (``apps.py``: ``test_app_designs.py`` and
``schedule_ledger.py`` build every app from them).

``skeletons/`` is laid out as the models dir (``model_config.MODELS_DIR``): ``<org>/<repo>/<file>.json`` holds the GGUF
file ``<org>/<repo>/<file>`` (its header: the metadata in order with their GGUF types, the tensors with their types,
dims and offsets, the data section's size; the values of ``VALUED``'s tensors), ``<org>/<repo>/checkpoint.json`` the
checkpoint directory ``<org>/<repo>`` (its JSON files, its safetensors files' headers). Left out: the vocabulary (the
``tokenizer.*`` arrays: their lengths and their control and user-defined tokens; tokenizer.json's vocabulary: its ids,
its merges), the chat templates, and a safetensors index's map past each shard's first tensor.

``tree()`` writes them once into the cache, laid out as the models dir (``path``: a models dir path's file there):
GGUF and safetensors files of their headers and a hole as their data (a sparse file of the model's size), the
checkpoints' JSON files, a tokenizer.json whose vocabulary is a placeholder per id. The readers (``GGUFFile``,
``HfModel``), the drafter lookups (``model_config``'s ``*_of``, which list the directories) and the builders run on it
unchanged, every weight reading as zero but ``VALUED``'s and a PARO checkpoint's rotations (the identity: zero pairs
are none). The designs depend on the shapes, types and metadata, on ``VALUED``'s values, and on checks of the data
that zeros pass as the files do (Flint's Q4_1 blocks in pairs of equal scales): the ledger of the apps built from the
model files and from their skeletons is the same (``schedule_ledger record --model-files``); ``test_skeletons.py``
compares the readers' views.

    python -m tests.skeletons add PATH ...    # PATH: <org>/<repo>/<file> or a checkpoint <org>/<repo>, as in the models
                                              # dir: from there, else from Hugging Face (headers by range requests)
"""

import argparse
import collections
import functools
import hashlib
import itertools
import json
import os
import re
import shutil
import struct
import tempfile
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from artlite import cache
from artlite.gguf_model import _GGML_NAMES, _GGML_TYPES
from artlite.model_config import MODELS_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
SKELETONS = os.path.join(HERE, "skeletons")
CHECKPOINT = "checkpoint.json"  # (a checkpoint directory's skeleton; a GGUF file's: <file>.json)
HUB = "https://huggingface.co"

# GGUF metadata value types: id -> (name, struct format); strings and arrays apart
_VALUES = {0: ("UINT8", "<B"), 1: ("INT8", "<b"), 2: ("UINT16", "<H"), 3: ("INT16", "<h"), 4: ("UINT32", "<I"),
           5: ("INT32", "<i"), 6: ("FLOAT32", "<f"), 7: ("BOOL", "<?"), 10: ("UINT64", "<Q"), 11: ("INT64", "<q"),
           12: ("FLOAT64", "<d")}
_STRING, _ARRAY = 8, 9
_VALUE_IDS = {name: i for i, (name, _) in _VALUES.items()}
# ggml tensor types by the reader's names (``gguf_model``'s)
_TENSOR_NAMES = {i: name for i, (name, _, _) in _GGML_TYPES.items()} | _GGML_NAMES
_TENSOR_IDS = {name: i for i, name in _TENSOR_NAMES.items()}
_SPECIAL = (3, 4)  # (token types kept with their strings: control, user-defined)
_SPARSE = 256  # (a tokenizer array longer than this keeps its length and its special tokens' entries)
_INT = re.compile(r"(?<!\d)(0|[1-9]\d*)(?!\d)")  # (a tensor name's numbers: its template's fields)
VALUED = ("rope_freqs.weight",)  # (tensors whose values a design takes: Gemma 4's RoPE factors, 1e30 where no rotation)
_ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


# Reading model files ------------------------------------------------------------------------------------------------

class _Short(Exception):
    """A GGUF header that goes on past the bytes read."""


class _Source:
    """The files to read of a directory of the models dir, or (``hub``) of a Hugging Face repository (by range
    requests): ``where`` the directory or the repository (<org>/<repo>)."""

    def __init__(self, where: str, *, hub: bool = False):
        self.where, self.hub = where, hub

    def names(self) -> list[str]:
        """The files of the directory (or the repository's top directory)."""
        if not self.hub:
            return sorted(n for n in os.listdir(self.where) if os.path.isfile(os.path.join(self.where, n)))
        with urllib.request.urlopen(f"{HUB}/api/models/{self.where}/tree/main") as r:
            return sorted(e["path"] for e in json.load(r) if e["type"] == "file")

    def read(self, name: str, start: int = 0, n: int = -1) -> tuple[bytes, int]:
        """Bytes [start, start + n) of a file (n -1: to its end) and the file's size."""
        if not self.hub:
            with open(os.path.join(self.where, name), "rb") as f:
                f.seek(start)
                return f.read(n), os.fstat(f.fileno()).st_size
        req = urllib.request.Request(f"{HUB}/{self.where}/resolve/main/{name}")
        if start or n >= 0:
            req.add_header("Range", f"bytes={start}-{'' if n < 0 else start + n - 1}")
        with urllib.request.urlopen(req) as r:
            data = r.read()
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
        return data, int(total) if total.isdigit() else len(data)


def _f32(v: float) -> float:
    """A float32 value as the shortest decimal that reads back as it."""
    return float(str(np.float32(v)))


def gguf_skeleton(src: _Source, name: str) -> dict:
    """A GGUF file's skeleton (module docstring) from its header's bytes."""
    n = 1 << 24
    while True:
        buf, size = src.read(name, 0, n)
        try:
            skel = _parse_gguf(memoryview(buf), size)
            break
        except _Short:
            if len(buf) >= size:
                raise ValueError(f"{name}: a GGUF header past the file's end") from None
            n *= 4
    for t in skel["tensors"]:
        if t[0] in VALUED:
            assert t[1] == "F32", t
            raw = src.read(name, size - skel["data"] + t[3], 4 * int(np.prod(t[2])))[0]
            t.append([_f32(v) for v in np.frombuffer(raw, "<f4").tolist()])
    return skel


def _parse_gguf(buf: memoryview, size: int) -> dict:
    pos = 0

    def take(k: int) -> memoryview:
        nonlocal pos
        if pos + k > len(buf):
            raise _Short
        pos += k
        return buf[pos - k:pos]

    def string() -> str:
        return bytes(take(struct.unpack("<Q", take(8))[0])).decode("utf-8", errors="replace")

    if bytes(take(4)) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = struct.unpack("<IQQ", take(20))
    meta: list[list] = []
    for _ in range(n_kv):
        key = string()
        (vt,) = struct.unpack("<I", take(4))
        if vt == _ARRAY:
            et, count = struct.unpack("<IQ", take(12))
            if et == _STRING:
                meta.append([key, "STRING[]", [string() for _ in range(count)]])
            else:
                kind, fmt = _VALUES[et]
                values = np.frombuffer(take(count * struct.calcsize(fmt)), np.dtype(fmt)).tolist()
                meta.append([key, kind + "[]", [_f32(v) for v in values] if kind == "FLOAT32" else values])
        elif vt == _STRING:
            meta.append([key, "STRING", string()])
        else:
            kind, fmt = _VALUES[vt]
            (v,) = struct.unpack(fmt, take(struct.calcsize(fmt)))
            meta.append([key, kind, _f32(v) if kind == "FLOAT32" else v])
    tensors = []
    for _ in range(n_tensors):
        tname = string()
        (nd,) = struct.unpack("<I", take(4))
        dims = list(struct.unpack(f"<{nd}Q", take(8 * nd)))
        ttype, off = struct.unpack("<IQ", take(12))
        tensors.append([tname, _TENSOR_NAMES.get(ttype, ttype), dims, off])
    align = next((int(v) for k, _, v in meta if k == "general.alignment"), 32)
    base = -(-pos // align) * align
    return {"version": version, "data": size - base, "meta": _thin(meta), "tensors": tensors}


def _thin(meta: list[list]) -> list[list]:
    """The metadata without the chat templates, a long tokenizer array as its length, the value most of it holds and
    the special tokens' entries (an array of the vocabulary's length)."""
    by = {k: v for k, _, v in meta}
    types = by.get("tokenizer.ggml.token_type")
    special = [i for i, t in enumerate(types) if t in _SPECIAL] if isinstance(types, list) else []
    vocab = len(by.get("tokenizer.ggml.tokens") or ())
    out = []
    for key, kind, value in meta:
        if key.startswith("tokenizer.chat_template"):
            continue
        if key.startswith("tokenizer.") and kind.endswith("[]") and len(value) > _SPARSE:
            fill = "" if kind == "STRING[]" else collections.Counter(value).most_common(1)[0][0]
            at = {str(i): value[i] for i in special if value[i] != fill} if len(value) == vocab else {}
            value = {"count": len(value), "fill": fill, "at": at}
        out.append([key, kind, value])
    return out


def checkpoint_skeleton(src: _Source) -> dict:
    """A checkpoint directory's skeleton (module docstring)."""
    names = src.names()
    files: dict[str, Any] = {}
    for n in names:
        if not n.endswith(".json") or n == "vocab.json":
            continue
        data = json.loads(src.read(n)[0])
        if n == "tokenizer.json":
            data = _thin_tokenizer(data)
        elif n == "tokenizer_config.json":
            data.pop("chat_template", None)
        elif n.endswith(".safetensors.index.json"):
            first = {}
            for t, shard in data["weight_map"].items():
                first.setdefault(shard, t)
            data["weight_map"] = {t: shard for shard, t in first.items()}
        files[n] = data
    shards = {}
    for n in names:
        if n.endswith(".safetensors"):
            (h,) = struct.unpack("<Q", src.read(n, 0, 8)[0])
            shards[n] = _compact(json.loads(src.read(n, 8, h)[0]))
    return {"files": files, "safetensors": shards}


def _compact(header: dict) -> dict:
    """A safetensors header as its tensors' name templates (numbers as "{}"), each with its dtype, shape and the
    numbers' ranges (``_products``), when its order and offsets are those that ``_header`` gives (safetensors' own: by
    dtype, then by name, the data contiguous); else as it is (``header``)."""
    keys = [k for k in header if k != "__metadata__"]
    groups: dict[tuple, list[tuple[int, ...]]] = {}
    for k in keys:
        t = _INT.sub("{}", k.replace("{", "{{").replace("}", "}}"))
        groups.setdefault((t, header[k]["dtype"], tuple(header[k]["shape"])), []).append(
            tuple(int(x) for x in _INT.findall(k)))
    out = {"metadata": header.get("__metadata__"), "dtypes": list(dict.fromkeys(header[k]["dtype"] for k in keys)),
           "tensors": [[t, dt, list(shape), r] for (t, dt, shape), nums in groups.items() for r in _products(nums)]}
    return out if _header(out) == header and list(_header(out)) == list(header) else {"header": header}


def _products(nums: list[tuple[int, ...]]) -> list[list[list[int]]]:
    """A set of tuples of integers as products of ranges: per product, [start, stop) per field."""
    if not nums[0]:
        return [[]]
    by: dict[int, list[tuple[int, ...]]] = collections.defaultdict(list)
    for t in nums:
        by[t[0]].append(t[1:])
    runs: list[tuple[int, int, list]] = []  # (first values with the same products of the other fields)
    for v in sorted(by):
        sub = _products(sorted(set(by[v])))
        if runs and runs[-1][1] == v and runs[-1][2] == sub:
            runs[-1] = (runs[-1][0], v + 1, sub)
        else:
            runs.append((v, v + 1, sub))
    return [[[a, b], *p] for a, b, sub in runs for p in sub]


def _header(c: dict) -> dict:
    """A safetensors header of its ``_compact`` form."""
    if "header" in c:
        return c["header"]
    rows = [(t.format(*nums), dt, shape) for t, dt, shape, ranges in c["tensors"]
            for nums in itertools.product(*(range(a, b) for a, b in ranges))]
    rows.sort(key=lambda r: (c["dtypes"].index(r[1]), r[0]))
    out: dict[str, Any] = {} if c["metadata"] is None else {"__metadata__": c["metadata"]}
    pos = 0
    for name, dt, shape in rows:
        n = int(np.prod(shape, dtype=np.int64)) * _ITEMSIZE[dt]
        out[name] = {"dtype": dt, "shape": shape, "data_offsets": [pos, pos + n]}
        pos += n
    return out


def _thin_tokenizer(tj: dict) -> dict:
    """tokenizer.json without its merges and with its vocabulary as the ranges [first, last + 1) of its ids."""
    model = dict(tj["model"])
    vocab = model.get("vocab")
    if not isinstance(vocab, dict):
        raise NotImplementedError(f"a {model.get('type')} tokenizer's vocabulary")
    ids, ranges = sorted(vocab.values()), []
    for i in ids:
        if ranges and ranges[-1][1] == i:
            ranges[-1][1] = i + 1
        else:
            ranges.append([i, i + 1])
    model["vocab"] = ranges
    if "merges" in model:
        model["merges"] = []
    return {**tj, "model": model}


# Writing skeletons as model files -----------------------------------------------------------------------------------

def _string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _expand(value: list | dict) -> list:
    """A metadata array (``_thin``'s)."""
    if isinstance(value, list):
        return value
    out = [value["fill"]] * value["count"]
    for i, v in value["at"].items():
        out[int(i)] = v
    return out


def write_gguf(path: str, skel: dict) -> None:
    """A GGUF file of a skeleton's header and a hole of its data section's size."""
    parts = [b"GGUF", struct.pack("<IQQ", skel["version"], len(skel["tensors"]), len(skel["meta"]))]
    for key, kind, value in skel["meta"]:
        parts.append(_string(key))
        if kind.endswith("[]"):
            et, values = kind[:-2], _expand(value)
            if et == "STRING":
                parts.append(struct.pack("<IIQ", _ARRAY, _STRING, len(values)))
                parts += [_string(s) for s in values]
            else:
                fmt = _VALUES[_VALUE_IDS[et]][1]
                parts.append(struct.pack("<IIQ", _ARRAY, _VALUE_IDS[et], len(values)))
                parts.append(np.asarray(values, np.dtype(fmt)).tobytes())
        elif kind == "STRING":
            parts += [struct.pack("<I", _STRING), _string(value)]
        else:
            parts.append(struct.pack("<I", _VALUE_IDS[kind]) + struct.pack(_VALUES[_VALUE_IDS[kind]][1], value))
    for name, ttype, dims, off, *_ in skel["tensors"]:
        tid = _TENSOR_IDS[ttype] if isinstance(ttype, str) else ttype
        parts += [_string(name), struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, tid, off)]
    head = b"".join(parts)
    align = next((int(v) for k, _, v in skel["meta"] if k == "general.alignment"), 32)
    base = -(-len(head) // align) * align
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(base + skel["data"])
        for t in skel["tensors"]:
            if len(t) > 4:  # (``VALUED``)
                f.seek(base + t[3])
                f.write(np.asarray(t[4], "<f4").tobytes())


def write_checkpoint(path: str, skel: dict) -> None:
    """A checkpoint directory of a skeleton: its JSON files (tokenizer.json's vocabulary a placeholder per id), its
    safetensors files of their headers and a hole of their data's size."""
    os.makedirs(path, exist_ok=True)
    for name, data in skel["files"].items():
        if name == "tokenizer.json":
            vocab = {f"[{i}]": i for a, b in data["model"]["vocab"] for i in range(a, b)}
            data = {**data, "model": {**data["model"], "vocab": vocab}}
        with open(os.path.join(path, name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    config = skel["files"].get("config.json", {})
    qc = config.get("quantization_config") or config.get("text_config", {}).get("quantization_config") or {}
    for name, compact in skel["safetensors"].items():
        header = _header(compact)
        head = json.dumps(header).encode()
        head += b" " * (-len(head) % 8)
        end = max((e["data_offsets"][1] for k, e in header.items() if k != "__metadata__"), default=0)
        with open(os.path.join(path, name), "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head)
            f.truncate(8 + len(head) + end)
            if qc.get("quant_method") == "paroquant":
                _identity_rotations(f, header, 8 + len(head), int(qc.get("group_size", 128)))


def _identity_rotations(f: Any, header: dict, base: int, group: int) -> None:
    """A PARO checkpoint's rotations as the identity (``paro.Rotation.identity``: zero angles, as the hole reads, and
    each round's pairs in order, the channel scales 1; zero pairs and scales are no rotation)."""
    for name, e in header.items():
        if name.endswith("pairs"):
            krot, K = e["shape"]
            data = np.tile(np.arange(K, dtype=np.int16) % group, (krot, 1))
        elif name.endswith("channel_scales"):
            data = np.ones(e["shape"], np.float16)
        else:
            continue
        assert data.nbytes == e["data_offsets"][1] - e["data_offsets"][0] and e["dtype"] in ("I16", "F16"), name
        f.seek(base + e["data_offsets"][0])
        f.write(data.tobytes())


def skeletons() -> Iterator[tuple[str, str]]:
    """The committed skeletons: (their file, the models dir path they stand for)."""
    for d, _, names in sorted(os.walk(SKELETONS)):
        rel = os.path.relpath(d, SKELETONS)
        for n in sorted(names):
            if n.endswith(".json"):
                yield os.path.join(d, n), os.path.normpath(rel if n == CHECKPOINT else os.path.join(rel, n[:-5]))


def written_once(key: str, label: str, write: Callable[[str], None]) -> str:
    """The cache's directory ``common/skeletons/<key>`` (an ``artlite.cache`` entry), which ``write`` (given a directory)
    fills on the first use. (Files with holes: they take no disk space, and the pages read from them are the page cache's,
    not memory a tmpfs keeps.)"""
    root = cache.common("skeletons", key)
    if not os.path.isdir(root):
        os.makedirs(os.path.dirname(root), exist_ok=True)
        tmp = tempfile.mkdtemp(dir=os.path.dirname(root))  # (tmp*: a killed writer's leftover is a temp entry)
        try:
            write(tmp)
            cache.write_entry(tmp, "skeletons", label)
            os.rename(tmp, root)
        except OSError:
            if not os.path.isdir(root):  # (else another process wrote it first)
                raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    cache.touch_entry(root)
    return root


@functools.cache
def tree() -> str:
    """The skeletons as model files (module docstring), written once per content (the skeletons' and this module's) into
    the cache (``written_once``)."""
    h = hashlib.sha256()
    with open(__file__, "rb") as f:
        h.update(f.read())
    for file, rel in skeletons():
        with open(file, "rb") as f:
            h.update(rel.encode() + b"\0" + f.read())

    def write(directory: str) -> None:
        for file, rel in skeletons():
            with open(file, encoding="utf-8") as f:
                skel = json.load(f)
            (write_checkpoint if os.path.basename(file) == CHECKPOINT else write_gguf)(os.path.join(directory, rel), skel)

    return written_once(h.hexdigest()[:16], "model skeletons", write)


def path(model: str) -> str:
    """A models dir path (``model_config``'s helpers') in the skeletons' tree (``tree``); "" stays ""."""
    if not model:
        return model
    out = os.path.join(tree(), os.path.relpath(model, MODELS_DIR))
    if not os.path.exists(out):
        raise FileNotFoundError(f"no skeleton of {model}: python -m tests.skeletons add "
                                f"{os.path.relpath(model, MODELS_DIR)}")
    return out


# The committed files ------------------------------------------------------------------------------------------------

def dumps(skel: dict) -> str:
    """A skeleton's JSON text: an entry per line (metadata, tensors, a safetensors header's tensors)."""
    def lines(items: list[str]) -> str:
        return "[\n" + ",\n".join(items) + "\n]" if items else "[]"

    one = functools.partial(json.dumps, ensure_ascii=False)
    if "tensors" in skel:
        return ("{" + f'"version": {skel["version"]}, "data": {skel["data"]},\n'
                f'"meta": {lines([one(m) for m in skel["meta"]])},\n'
                f'"tensors": {lines([one(t) for t in skel["tensors"]])}' + "}\n")
    files = ",\n".join(f"{one(n)}: {one(d)}" for n, d in skel["files"].items())
    shards = ",\n".join(f"{one(n)}: " + "{\n" + ",\n".join(f"{one(k)}: {lines([one(t) for t in v])}" if k == "tensors"
                                                         else f"{one(k)}: {one(v)}" for k, v in h.items()) + "\n}"
                        for n, h in skel["safetensors"].items())
    return "{" + f'"files": {{\n{files}\n}},\n"safetensors": {{\n{shards}\n}}' + "}\n"


def capture(rel: str) -> dict:
    """The skeleton of the models dir path ``rel`` (<org>/<repo>/<file> or a checkpoint <org>/<repo>): from the models
    dir, else from the Hugging Face repository <org>/<repo>."""
    local = os.path.join(MODELS_DIR, rel)
    if os.path.isdir(local):
        return checkpoint_skeleton(_Source(local))
    if os.path.isfile(local):
        return gguf_skeleton(_Source(os.path.dirname(local)), os.path.basename(local))
    parts = rel.split("/")
    repo, inner = "/".join(parts[:2]), "/".join(parts[2:])
    return gguf_skeleton(_Source(repo, hub=True), inner) if inner else checkpoint_skeleton(_Source(repo, hub=True))


def file_of(rel: str) -> str:
    """The skeleton file of a models dir path."""
    return os.path.join(SKELETONS, rel + ".json") if rel.endswith(".gguf") else os.path.join(SKELETONS, rel, CHECKPOINT)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m tests.skeletons", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="write the skeletons of model files (or refresh them)")
    a.add_argument("paths", nargs="+", help="<org>/<repo>/<file>.gguf or a checkpoint directory <org>/<repo>")
    args = ap.parse_args(argv)
    for rel in args.paths:
        rel = os.path.normpath(os.path.relpath(rel, MODELS_DIR) if os.path.isabs(rel) else rel)
        out = file_of(rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(dumps(capture(rel)))
        print(f"{os.path.relpath(out, HERE)}: {os.path.getsize(out)} bytes")


if __name__ == "__main__":
    main()
