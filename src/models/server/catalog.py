"""The router's models (``router``): the GGUF files of a models directory that Artlite runs, each with the vision or
speech encoder of its directory that it takes, its image pipelines, and the options and models of a preset file.

A model's id is ``<directory>:<quantization>`` - ``lmstudio-community/Llama-3.2-1B-Instruct-GGUF:Q4_0``, as
llama-server names the files of its Hugging Face cache, which the web UI groups by repository - with the file name's
last ``-`` / ``.`` part as the quantization when it names one, else the file's type (``general.file_type``:
``Occamy-1.0.APEX-I-MiniPlus-V2.1-Abliterated.gguf`` is ``:IQ3_XXS``); ``<directory>:<file name>`` when the directory
has two of one quantization, the file name alone at the directory's top. The directory is the repository's: a folder of
one quantization in it (unsloth's ``UD-IQ4_XS/``, bartowski's ``Qwen4-35B-A3B-Q8_0/``: ``Catalog._repository``) is left
out, unless two files would then have one id. Its path in the directory (what ``-m`` takes) and its file name (when no
other file has it) resolve to it too.

A model split into several files (gguf-split's ``<name>-00001-of-0000N.gguf``) is one model, its first file, named
without the files' numbers; one with a file missing is skipped with a log line that names it. Its other files are
passed over, under another name too (the n-gram table in ``ngram/`` of ISTA-DASLab's Qwen4 repository, which the user
links beside a build).

A file is served when Artlite has its architecture (``models.ARCHITECTURES``) and a tile format for the type of each
of its matrices (``formats.has_tile_format``), and nothing in it that Artlite would compute wrong
(``model_config.refusal``); a file Artlite cannot run is skipped with a log line that says why.

A diffusers directory (``model_index.json``) is one image model, named by its path (and by the directory's own name when
no other model has it), if its pipeline is one of ``models.PIPELINES`` and takes the directory's configurations (the
pipeline's class is constructed to check them; else it is skipped with a log line). The walk does not go into it, and a
component of it (a directory ``model_index.json`` names, which may link elsewhere, one two pipelines share too) is no
model of its own. An image model takes its server's options only (``cli_options.IMAGE``): the command line's and
``[*]``'s others are a chat model's and are left out of its command line.

Drafters (``mtp-``, ``dspark-``, ``dflash-``, ``eagle3-``: their models find them themselves) and vision or speech
encoders (architecture ``clip``) are not separate models. An encoder goes with a model of its directory, or of a folder
of one quantization in it, whose class takes its projector type (``Model.projectors``) and its width; of several, the
one of the shortest name (``mmproj-model-f16.gguf``, not ``mmproj-model-f16-4x.gguf``); a checkpoint directory with a
vision tower (``hf_model.has_vision_tower``) is its own. A Qwen4 paired with its encoder drafts with its MTP block: the
DFlash2 drafter takes no images (a preset's empty ``mmproj`` gives it back). Reading a header takes ~0.1 s (its
vocabulary's strings are skipped one by one): the headers are cached in ``<cache>/server/models.json`` by path and the
size and modification time of each of the model's files (``stamp``), with each model's last load time (the web UI's
loading bar).

The preset file is llama-server's (``--models-preset``): an INI file whose ``[*]`` section holds options of every
model, a section named by a model's id or alias the options of that model, and any other section a separate model,
named by the section, whose ``model`` key is its file (absolute, else relative to the working directory or the models
directory). Keys are the options' long names without the dashes (``ctx-size``), their short ones (``c``) or their
environment variables (``ARTLITE_ARG_CTX_SIZE``), with ``true`` / ``false`` for switches; ``mmproj`` chooses the vision
or speech encoder (empty: none) and ``spec-draft-model`` the drafter (both paths as ``model``'s), ``alias`` adds names
(comma-separated), ``load-on-startup`` loads the model when the router starts. A model's options: the command line's,
else its section's, else ``[*]``'s."""

import argparse
import configparser
import json
import logging
import math
import os
import re
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from artlite import cache as cache_dir
from artlite import lora, settings
from artlite.formats import has_tile_format
from artlite.gguf_model import SPLIT_NAME, NotFirstFileError, split_paths
from artlite.hf_model import has_vision_tower, is_checkpoint, open_weights
from artlite.model_config import refusal

from .. import ARCHITECTURES, is_diffusers, model_class, pipeline_class
from ..benchmark import file_type_name
from .cli_options import FILES, IMAGE, IMAGE_ONLY, MODEL, ROUTER, env_name

log = logging.getLogger("artlite.server")

VERSION = 7  # of the cache file (a header's fields)
DRAFTERS = ("mtp-", "dspark-", "dflash-", "eagle3-")
TAG = re.compile(r"[-.]([A-Za-z0-9_]+)$")
QUANT = re.compile(r"[IPT]?Q\d|B?F(16|32|64)|MXFP\d|NVFP\d", re.IGNORECASE)  # (a quantization's name)
QUANT_FOLDER = re.compile(rf"(UD-)?({QUANT.pattern})\w*", re.IGNORECASE)
PRESET_KEYS = ("model", "alias", "load-on-startup")  # a preset's keys that are no options of a model's server
TRUE, FALSE = ("1", "true", "on", "yes", "enabled"), ("0", "false", "off", "no", "disabled")
# what reading a model's header raises for one Artlite cannot run
HEADER_ERRORS = (OSError, ValueError, AssertionError, KeyError, TypeError, AttributeError, NotImplementedError)


@dataclass
class Entry:
    """A model the router serves: its ``id`` in the API, its file and what the router reads of it (``header``), its
    vision or speech encoder's file (None: text only) and what it takes and gives (``media``: ``image``, ``audio``,
    ``video``, ``speech``), the other names that resolve to it (``names``, ``aliases``), its server's options (dest ->
    value) and where it comes from (``models_dir``, ``preset``). An image model's ``path`` is its diffusers
    directory, and its ``header`` holds its pipeline's class (``image_header``)."""

    id: str
    path: str
    header: dict[str, Any]
    mmproj: str | None = None
    media: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)  # its path in the models directory, its file name
    aliases: list[str] = field(default_factory=list)  # a preset's (the API lists them)
    options: dict[str, Any] = field(default_factory=dict)
    source: str = "models_dir"
    load_on_startup: bool = False
    load_s: float = 0.0  # its last load's seconds (0: none yet)

    @property
    def image(self) -> bool:
        """An image model."""
        return "pipeline" in self.header

    @property
    def name(self) -> str:
        """The file's name without .gguf and a split model's file numbers."""
        name = os.path.basename(self.path)
        return m[1] if (m := SPLIT_NAME.match(name)) else name.removesuffix(".gguf")

    @property
    def tag(self) -> str:
        """The quantization of the id: the file name's, else the file's type, else ""."""
        m = TAG.search(self.name)
        if m and QUANT.match(m[1]):
            return m[1].upper()
        ftype = self.header.get("ftype", "unknown")
        return "" if ftype == "unknown" else re.sub(r"_K - ([SML])[a-z]*$", r"_K_\1", ftype)


def image_header(path: str) -> dict[str, Any]:
    """What the router reads of a diffusers directory: its pipeline's class (``pipeline``), once the class has taken its
    configurations (NotImplementedError, OSError, ValueError, ...: what it cannot run)."""
    cls = pipeline_class(path)
    cls(path)
    with open(os.path.join(path, "model_index.json")) as f:
        return {"pipeline": json.load(f)["_class_name"]}


def stamp(path: str) -> list[list[int] | None]:
    """What tells that a model changed: the size and modification time of its path, of each file of a split model, or of
    an image model's model_index.json (None: not there)."""
    m = SPLIT_NAME.match(os.path.basename(path))
    paths = ([os.path.join(path, "model_index.json")] if is_diffusers(path) else
             split_paths(path, int(m[3])) if m and int(m[2]) == 1 else [path])
    out: list[list[int] | None] = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append([st.st_size, st.st_mtime_ns])
        except OSError:
            out.append(None)
    return out


def components(path: str) -> list[str]:
    """The component directories of a diffusers directory (``model_index.json``'s), links followed."""
    try:
        with open(os.path.join(path, "model_index.json")) as f:
            index = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(index, dict):
        return []
    dirs = (os.path.join(path, n) for n in index if not n.startswith("_"))
    return [os.path.realpath(d) for d in dirs if os.path.isdir(d)]


def header(path: str) -> dict[str, Any]:
    """What the router reads of a GGUF file: its architecture; an encoder's projector types (vision's, speech's), width
    and whether it holds a speech generator; a model's
    context, sizes and file type, its decision type (``{arch}.decision.type``, or None) and the types of its matrices
    that have no tile format (``unsupported``); of both, why Artlite refuses it (``refused``:
    ``model_config.refusal``)."""
    g = open_weights(path)
    meta, arch, refused = g.meta, g.arch, refusal(g)
    if arch == "clip":
        vision = str(meta.get("clip.vision.projector_type", meta.get("clip.projector_type", "")))
        if not meta.get("clip.has_vision_encoder", bool(vision)):
            vision = ""
        audio = str(meta.get("clip.audio.projector_type", "")) if meta.get("clip.has_audio_encoder") else ""
        return {"arch": arch, "refused": refused, "projector": vision, "audio": audio,
                "speech": bool(meta.get("clip.has_gen_audio_encoder")),
                "projection_dim": int(meta.get("clip.vision.projection_dim", meta.get("clip.audio.projection_dim", 0)))}
    tensors = g.tensor_info.values()
    return {"arch": arch, "refused": refused, "n_ctx_train": int(meta.get(f"{arch}.context_length", 0)),
            "n_embd": int(meta.get(f"{arch}.embedding_length", 0)),
            "n_vocab": g.string_count("tokenizer.ggml.tokens") if g.has_strings("tokenizer.ggml.tokens") else 0,
            "n_params": sum(math.prod(dims) for dims, _, _, _ in tensors), "size": sum(n or 0 for _, _, _, n in tensors),
            "ftype": file_type_name(meta.get("general.file_type")),
            "size_label": str(meta.get("general.size_label", "")),
            "decision": None if (t := meta.get(f"{arch}.decision.type")) is None else str(t),
            "unsupported": sorted({t for dims, t, _, _ in tensors if len(dims) >= 2 and t != "F32"
                                   and not has_tile_format(t)})}


def skip_reason(h: dict[str, Any]) -> str | None:
    """Why Artlite cannot run a model file of this header, or None (an image model: ``image_header`` has checked it)."""
    if "pipeline" in h:
        return None
    if h["arch"] not in ARCHITECTURES:
        return f"architecture {h['arch']!r} (Artlite runs {', '.join(ARCHITECTURES)})"
    if h["unsupported"]:
        return f"{', '.join(h['unsupported'])} tensors: no tile format"
    return h["refused"]


def preset_keys(parser: argparse.ArgumentParser) -> dict[str, tuple[argparse.Action, bool]]:
    """A preset's keys of model options: key -> (the option, whether the key negates it: ``no-warmup``)."""
    keys: dict[str, tuple[argparse.Action, bool]] = {}
    for a in parser._actions:
        if a.dest == "help" or a.dest in ROUTER or a.dest in MODEL - FILES:
            continue
        for s in a.option_strings:
            keys[s.lstrip("-")] = (a, isinstance(a, argparse.BooleanOptionalAction) and s.startswith("--no-"))
        keys[a.dest] = (a, False)
        if (name := env_name(a)) is not None:
            keys[name] = (a, False)
    return keys


def boolean(text: str) -> bool:
    if text.lower() in TRUE:
        return True
    if text.lower() in FALSE:
        return False
    raise ValueError(f"{text!r} is not true or false")


def read_preset(path: str, parser: argparse.ArgumentParser) -> dict[str, dict[str, Any]]:
    """A preset file's sections: name -> {dest: value}, with ``model`` (a path), ``alias`` (a list of names) and
    ``load_on_startup`` as they are (``Catalog`` applies them). ValueError for what it cannot read."""
    keys = preset_keys(parser)
    routers = {k.lstrip("-") for a in parser._actions if a.dest in ROUTER for k in a.option_strings}
    cp = configparser.ConfigParser(interpolation=None, default_section="\0", comment_prefixes=("#", ";"),
                                   inline_comment_prefixes=None, strict=True)
    cp.optionxform = str  # ty: ignore[invalid-assignment]  # (keys keep their case: ARTLITE_ARG_...)
    try:
        with open(path) as f:
            cp.read_string("[\0top]\n" + f.read(), source=path)  # (a version = 1 line before the first section)
    except configparser.Error as e:
        raise ValueError(f"{path}: {e}") from None
    out: dict[str, dict[str, Any]] = {}
    for section in cp.sections():
        if section == "\0top":
            if set(cp[section]) - {"version"}:
                raise ValueError(f"{path}: keys before the first section: {', '.join(set(cp[section]) - {'version'})}")
            continue
        opts: dict[str, Any] = {}
        for key, text in cp[section].items():
            where = f"{path}: [{section}] {key}"
            if key in PRESET_KEYS:
                opts[key.replace("-", "_")] = (boolean(text) if key == "load-on-startup" else
                                               [n.strip() for n in text.split(",") if n.strip()] if key == "alias" else
                                               text.strip())
                continue
            if key in routers or settings.ARG.owns(key) and settings.arg_option(key) in ROUTER:
                raise ValueError(f"{where}: the router's option, not a model's")
            if key not in keys:
                names = sorted({k for k in keys if not settings.ARG.owns(k) and "_" not in k})
                raise ValueError(f"{where}: no such option (a model's: {', '.join(names)})")
            action, negated = keys[key]
            try:
                if action.nargs == 0:  # (a switch)
                    value: Any = boolean(text) != negated
                elif action.dest in FILES:
                    value = text.strip() or None  # (a path as ``model``'s; empty: none, no vision encoder)
                    if action.dest == "lora" and value:
                        lora.parse(value, str)  # (its strengths; ``Catalog.scan`` finds the files)
                else:
                    convert = action.type
                    assert not isinstance(convert, str)  # (a name of argparse's registry: no option here has one)
                    value = convert(text) if convert is not None else text
                    if action.choices is not None and value not in action.choices:
                        raise ValueError(f"{text!r} (one of {', '.join(action.choices)})")
            except (ValueError, TypeError, argparse.ArgumentTypeError) as e:
                raise ValueError(f"{where}: {e}") from None
            opts[action.dest] = value
        out[section] = opts
    return out


def render(options: dict[str, Any], parser: argparse.ArgumentParser) -> list[str]:
    """The command line of options (dest -> value) for a model's server."""
    actions = {a.dest: a for a in parser._actions}
    argv: list[str] = []
    for dest, value in options.items():
        a = actions[dest]
        long = max((s for s in a.option_strings if s.startswith("--") and not s.startswith("--no-")), key=len,
                   default=a.option_strings[-1])
        if isinstance(a, argparse.BooleanOptionalAction):
            argv.append(long if value else "--no-" + long[2:])
        elif a.nargs == 0:
            if value:
                argv.append(long)
        elif value is not None:
            argv += [long, json.dumps(value) if isinstance(value, dict | list) else str(value)]
    return argv


class Catalog:
    """The models of a directory (``models_dir``) and a preset file (``preset``): ``scan`` reads them (a thread's
    work: it reads files), ``find`` resolves a name. ``options``: the command line's options of the models' servers
    (dest -> value), over a preset's; ``cache``: the directory of the model index (default: the cache's
    ``common/server``)."""

    def __init__(self, models_dir: str, *, parser: argparse.ArgumentParser, preset: str | None = None,
                 options: dict[str, Any] | None = None, cache: str | None = None):
        self.models_dir = os.path.abspath(models_dir)
        self.parser, self.preset, self.options = parser, preset, dict(options or {})
        self.cache_file = (os.path.join(cache, "models.json") if cache is not None
                           else cache_dir.common("server", "models.json"))
        self.entries: dict[str, Entry] = {}
        self._names: dict[str, Entry] = {}
        self._cache: dict[str, Any] = {}
        self._lock = threading.Lock()  # (the cache: a scan's thread, a load's record)
        self._dirty = False
        self._told: set[str] = set()  # (files whose skipping was logged)

    # ------------------------------------------------------------------
    # The header cache
    # ------------------------------------------------------------------

    def _read_cache(self) -> None:
        try:
            with open(self.cache_file) as f:
                data = json.load(f)
            files = data["files"] if data.get("version") == VERSION else {}
        except (OSError, ValueError, KeyError, TypeError):
            files = {}
        with self._lock:
            self._cache = files

    def _write_cache(self) -> None:
        with self._lock:
            text = json.dumps({"version": VERSION, "files": self._cache})
            self._dirty = False
        try:
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.cache_file), prefix=".models.")
            with os.fdopen(fd, "w") as f:
                f.write(text)
            os.replace(tmp, self.cache_file)
        except OSError as e:
            log.debug("the models cache %s: %s", self.cache_file, e)

    def _header(self, path: str) -> dict[str, Any]:
        """A model's header, from the cache when its files' sizes and modification times are the cached ones."""
        now = stamp(path)
        key = os.path.realpath(path)
        c: dict[str, Any] | None = self._cache.get(key)
        if c is None or c.get("stamp") != now:
            c = {"stamp": now, "header": image_header(path) if is_diffusers(path) else header(path)}
            with self._lock:
                self._cache[key] = c
                self._dirty = True
        return c["header"]

    def record_load(self, entry: Entry, seconds: float) -> None:
        """A model's load time (its next load's loading bar)."""
        entry.load_s = seconds
        with self._lock:
            c = self._cache.get(os.path.realpath(entry.path))
            if c is not None:
                c["load_s"] = round(seconds, 2)
        if c is not None:
            self._write_cache()

    def _skip(self, rel: str, reason: object) -> None:
        if rel not in self._told:
            self._told.add(rel)
            log.info("not served: %s (%s)", rel, reason)

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def files(self) -> list[str]:
        """The GGUF files, Hugging Face checkpoint directories (``artlite.hf_model``) and diffusers directories under
        the models directory (symbolic links followed, each directory once; a diffusers directory not gone into, and
        its components left out wherever else the walk meets them)."""
        out, seen = [], set()
        parts: dict[str, str] = {}  # a component's directory -> its pipeline's path
        for root, dirs, names in os.walk(self.models_dir, followlinks=True):
            real = os.path.realpath(root)
            if real in seen:
                dirs[:] = []
                continue
            seen.add(real)
            if is_diffusers(root):
                if root == self.models_dir:
                    self._skip(root, "the models directory is an image pipeline: serve it with -m")
                else:
                    out.append(root)
                    parts |= dict.fromkeys(components(root), self.rel(root))
                dirs[:] = []
                continue
            dirs.sort()
            if root != self.models_dir and is_checkpoint(root):
                out.append(root)
            out += [os.path.join(root, n) for n in sorted(names) if n.endswith(".gguf")]
        served = []
        for path in out:
            real = os.path.realpath(path)
            owner = next((p for d, p in parts.items() if real == d or real.startswith(d + os.sep)), None)
            if owner is None or is_diffusers(path):
                served.append(path)
            else:
                self._skip(self.rel(path), f"a component of the image pipeline {owner}")
        return served

    def scan(self) -> dict[str, Entry]:
        """Read the directory and the preset file (again): ``entries`` by id. ValueError: the preset file's."""
        self._read_cache()
        models: list[tuple[str, dict[str, Any]]] = []  # (path, header)
        encoders: dict[str, list[tuple[str, dict[str, Any]]]] = {}  # directory -> its vision encoders
        for path in self.files() if os.path.isdir(self.models_dir) else []:
            rel = self.rel(path)
            stem = os.path.basename(path).removesuffix(".gguf")
            if stem.startswith(DRAFTERS) or "-mtp-" in stem:  # (an uploader's prefixed drafter: occamy-1.0-mtp-Q8_0)
                continue
            if (m := SPLIT_NAME.match(os.path.basename(path))) and int(m[2]) != 1:  # (its first file is the model)
                first = f"{m[1]}-00001-of-{m[3]}.gguf"
                if not os.path.exists(os.path.join(os.path.dirname(path), first)):
                    self._skip(rel, f"a split model's file without its first one, {first}")
                continue
            try:
                h = self._header(path)
            except NotFirstFileError:  # (a split model's file under a name of its own: module docstring)
                continue
            except HEADER_ERRORS as e:
                self._skip(rel, e)
                continue
            if h.get("arch") == "clip":
                if h["refused"]:
                    self._skip(rel, h["refused"])
                    continue
                encoders.setdefault(os.path.dirname(path), []).append((path, h))
            elif (reason := skip_reason(h)) is not None:
                self._skip(rel, reason)
            else:
                models.append((path, h))
        entries = self._ids(models)
        sections = read_preset(self.preset, self.parser) if self.preset else {}
        for opts in sections.values():
            for f in FILES & opts.keys():
                if opts[f]:
                    opts[f] = lora.spell(lora.parse(opts[f], self.path)) if f == "lora" else self.path(opts[f])
        common = sections.pop("*", {})
        for name, opts in sections.items():
            if "model" in opts:
                path = self.path(opts["model"])
                try:
                    h = self._header(path)
                except HEADER_ERRORS as e:
                    log.warning("preset [%s]: %s: %s", name, path, e)
                    continue
                clip = h.get("arch") == "clip"
                if clip or (reason := skip_reason(h)) is not None:
                    log.warning("preset [%s]: %s: %s", name, path, "a vision encoder" if clip else reason)
                    continue
                entries[name] = Entry(id=name, path=path, header=h, source="preset")
            elif (entry := self._lookup(entries, name)) is None:
                log.warning("preset [%s]: no such model (a section of another model needs a 'model' key)", name)
                continue
            else:
                name = entry.id
            entry = entries[name]
            entry.aliases += opts.pop("alias", [])
            entry.load_on_startup = opts.pop("load_on_startup", False)
            opts.pop("model", None)
            entry.options = opts
        for entry in entries.values():
            if entry.image:  # (its own section's options as they are: its server refuses a chat model's)
                opts = {**{d: v for d, v in common.items() if d in IMAGE}, **entry.options,
                        **{d: v for d, v in self.options.items() if d in IMAGE}}
            else:
                opts = {**{d: v for d, v in common.items() if d not in IMAGE_ONLY}, **entry.options, **self.options}
                if "mmproj" in opts:
                    entry.mmproj = opts.pop("mmproj")
                elif os.path.isdir(entry.path) and has_vision_tower(entry.path) \
                        and "qwen3vl_merger" in model_class(entry.header["arch"]).projectors:
                    entry.mmproj = entry.path  # (its own tower)
                else:
                    folders = dict.fromkeys([os.path.dirname(entry.path), self._repository(entry.path)])
                    found = (self._encoder(entry, encoders.get(d, [])) for d in folders)
                    entry.mmproj = next((m for m in found if m is not None), None)
                # (an encoder file's, else what the model's own files take, such as a built-in tower)
                entry.media = self._media(entry.mmproj) if entry.mmproj else self._own_media(entry)
            entry.options = opts
            entry.load_s = float(self._cache.get(os.path.realpath(entry.path), {}).get("load_s", 0.0))
        if self._dirty:
            self._write_cache()
        names: dict[str, Entry] = {}
        for entry in entries.values():
            for n in [entry.id, *entry.aliases, *entry.names]:
                if n in names and names[n] is not entry:
                    log.warning("%s names both %s and %s: it resolves to the first", n, names[n].id, entry.id)
                else:
                    names[n] = entry
        entries = dict(sorted(entries.items()))
        self.entries, self._names = entries, names  # (the event loop's ``find`` meanwhile: the old ones)
        return entries

    def path(self, path: str) -> str:
        """A preset's file: absolute, else relative to the working directory or the models directory."""
        return os.path.abspath(path if os.path.isabs(path) or os.path.exists(path) else
                               os.path.join(self.models_dir, path))

    def rel(self, path: str) -> str:
        """A path relative to the models directory, with / (as ``-m`` takes it), or the path outside it."""
        rel = os.path.relpath(path, self.models_dir)
        return path if rel.startswith("..") else rel.replace(os.sep, "/")

    def _repository(self, path: str) -> str:
        """The directory of a file's repository: the file's, or the one above when the file's is a folder of one
        quantization, named by it (``Q8_0``, ``UD-IQ4_XS``) or as the split model in it."""
        folder, name = os.path.split(path)
        m, own = SPLIT_NAME.match(name), os.path.basename(folder)
        if folder != self.models_dir and (QUANT_FOLDER.fullmatch(own) or m is not None and m[1] == own):
            return os.path.dirname(folder)
        return folder

    def _ids(self, models: list[tuple[str, dict[str, Any]]]) -> dict[str, Entry]:
        """The entries of the directory's models, by id (module docstring)."""
        entries = [Entry(id="", path=path, header=h) for path, h in models]
        names = Counter(os.path.basename(e.path) for e in entries)

        def ids(e: Entry) -> list[str]:
            """A file's possible ids, by preference; the last one is no other file's."""
            repo, d = ("" if x == self.models_dir else self.rel(x)
                       for x in (self._repository(e.path), os.path.dirname(e.path)))
            tag = [f"{repo}:{e.tag}"] if repo and e.tag else []
            file = os.path.basename(e.path).removesuffix(".gguf")
            return [*tag, f"{repo}:{e.name}" if repo else e.name, f"{d}:{file}" if d else file]

        files = [e for e in entries if not os.path.isdir(e.path)]
        taken = Counter(i for e in files for i in set(ids(e)))
        out: dict[str, Entry] = {}
        for e in entries:
            rel, base = self.rel(e.path), os.path.basename(e.path)
            nested = names[base] == 1 and rel != base
            if os.path.isdir(e.path):  # (a checkpoint or diffusers directory: its repository)
                e.id, e.names = rel, [rel] + ([base] if e.image and nested else [])
            else:
                own = ids(e)
                e.id, e.names = next((i for i in own if taken[i] == 1), own[-1]), [rel] + ([base] if nested else [])
            out[e.id] = e
        return out

    @staticmethod
    def _encoder(entry: Entry, encoders: list[tuple[str, dict[str, Any]]]) -> str | None:
        """The encoder of the model's directory that its class takes (module docstring), or None."""
        if not encoders:
            return None
        projectors = model_class(entry.header["arch"]).projectors
        fit = [p for p, h in encoders if ({h["projector"], h["audio"]} & set(projectors))
               and h["projection_dim"] in (0, entry.header["n_embd"])]
        return min(fit, key=lambda p: (len(os.path.basename(p)), p)) if fit else None

    @staticmethod
    def _own_media(entry: Entry) -> list[str]:
        try:
            return list(model_class(entry.header["arch"]).media)
        except NotImplementedError:
            return []

    def _media(self, mmproj: str) -> list[str]:
        """What an encoder file takes and gives: ``image``, ``audio``, ``video`` (LFM3-VL's and Qwen3-VL's towers),
        ``speech`` (a speech generator: audio out); ``image`` when its header cannot be read (and a checkpoint
        directory's tower)."""
        if os.path.isdir(mmproj):
            return ["image"]
        try:
            h = self._header(mmproj)
        except (OSError, ValueError, AssertionError, KeyError):
            return ["image"]
        return ["image"] * bool(h.get("projector")) + ["audio"] * bool(h.get("audio")) + \
            ["video"] * (h.get("projector") in ("lfm3vl", "qwen3vl_merger")) + ["speech"] * bool(h.get("speech"))

    # ------------------------------------------------------------------
    # Names
    # ------------------------------------------------------------------

    @staticmethod
    def _lookup(entries: dict[str, Entry], name: str) -> Entry | None:
        return entries.get(name) or next((e for e in entries.values() if name in e.aliases + e.names), None)

    def find(self, name: str) -> Entry | None:
        """The model of an id, an alias or its file's path."""
        if name in self._names:
            return self._names[name]
        real = os.path.realpath(name if os.path.isabs(name) else os.path.join(self.models_dir, name))
        return next((e for e in self.entries.values() if os.path.realpath(e.path) == real), None)

    def argv(self, entry: Entry) -> list[str]:
        """The command line of a model's server (``main``'s), but the router's own options (``Router``'s)."""
        argv = ["-m", entry.path, "-a", entry.id]
        if entry.mmproj:
            argv += ["--mmproj", entry.mmproj]
        return argv + render(entry.options, self.parser)
