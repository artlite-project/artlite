"""What every llama.cpp golden shares: a dump tool compiled on first use against the llama.cpp tree of
``model_config.LLAMA_CPP_DIR`` (into the cache's ``common/goldens``, named by a hash of its source and of the libraries it
links), and a run's output folder cached under ``tests/refs/<model>/<prefix>_<hash>_<hash>/`` (``--refresh-refs``
recomputes): the hashes of a key (the model files' identity, the inputs) and of the tool's source and the libraries; a
run writes into a temporary folder that replaces the cached one (and its earlier versions) only when it succeeded.

A rebuilt llama.cpp recomputes every golden on its next use, and a test may then fail with no change of Artlite: each
golden records the build that computed it, when, and the records of the versions it replaced (``computed.json``), and the
goldens a test used (``USED``) are listed with those records in its failure report (``tests/conftest.py``)."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable

from artlite import cache
from artlite.model_config import LLAMA_CPP_DIR

from .. import common
from ..llama_cpp import build_info, lib_identity, llama_cpp_bin, loads_weights

PROVENANCE = "computed.json"  # (a golden's: the llama.cpp build that computed it, when, what it replaced)
USED: list[tuple[str, bool]] = []  # (the goldens the running test used: their folders, whether it computed them)


def build_tool(name: str, src: str, *, mtmd: bool = False, build: str = "build") -> str:
    """The path of the dump tool ``name`` (``src``: its C++ file), compiled on first use; ``mtmd``: it links libmtmd
    (llama.cpp's media library) and includes its headers; ``build``: the llama.cpp build it links (``llama_cpp_bin``)."""
    ident = lib_identity(build=build) + (lib_identity("libmtmd.so", build) if mtmd else "")
    with open(src, "rb") as f:
        key = hashlib.sha256(f.read() + ident.encode()).hexdigest()[:16]
    path = cache.common("goldens", f"{name}_{key}")
    if os.path.exists(path):
        cache.touch(path)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        bindir = os.path.dirname(llama_cpp_bin("libllama.so", build))
        tmp = f"{path}.{os.getpid()}.tmp"
        cmd = ["g++", "-O2", "-std=c++17", "-Wno-deprecated-declarations"]
        if mtmd:
            cmd += [f"-I{LLAMA_CPP_DIR}/include", f"-I{LLAMA_CPP_DIR}/ggml/include", f"-I{LLAMA_CPP_DIR}/tools/mtmd"]
        else:
            cmd += [f"-I{LLAMA_CPP_DIR}/include", f"-I{LLAMA_CPP_DIR}/src", f"-I{LLAMA_CPP_DIR}/ggml/include"]
        cmd += [src, "-o", tmp, f"-L{bindir}", *(["-lmtmd"] if mtmd else []), "-lllama", "-lggml", "-lggml-base",
                f"-Wl,-rpath,{bindir}"]
        subprocess.run(cmd, check=True)
        os.replace(tmp, path)
    return path


def run_tool(cmd: list[str]) -> None:
    """Run a dump tool; a failure raises with its command and the end of its stderr."""
    loads_weights()
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}: exit {r.returncode}\n{r.stderr[-4000:]}")


def cached_golden(model: str, prefix: str, key: object, src: str, run: Callable[[str], None], *,
                  version: object = (), marker: str = "meta.json", build: str = "build") -> str:
    """The folder of a golden (``common.ref_entry``): ``tests/refs/<model>/<prefix>_<hash of key>_<hash of the tool's
    source and version>`` (``version``: the llama.cpp libraries' identity); where it lacks its ``marker`` file (or
    ``--refresh-refs``) ``run(folder)`` fills a temporary folder, which then replaces it and the golden's other versions
    (``build``: the llama.cpp build ``run`` runs, recorded in its ``PROVENANCE``)."""
    path = common.ref_entry(model, prefix, key, common.source_version([src], version))
    if common.hit(os.path.join(path, marker)):
        os.utime(path)
        USED.append((path, False))
        return path
    common.computing()
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=folder, prefix=".tmp_")
    try:
        run(tmp)
        replaced = [_line(old) for old in (path, *common.other_versions(path)) if os.path.exists(os.path.join(old, marker))]
        with open(os.path.join(tmp, PROVENANCE), "w") as f:
            json.dump({"llama.cpp": build_info(build), "computed": time.strftime("%Y-%m-%d %H:%M"), "replaced": replaced},
                      f)
        if common.hit(os.path.join(path, marker)):  # (another process stored it meanwhile: its readers keep it)
            shutil.rmtree(tmp)
            return path
        shutil.rmtree(path, ignore_errors=True)
        try:
            os.replace(tmp, path)
        except OSError:  # (another process stored it between the check and the replace)
            if not common.hit(os.path.join(path, marker)):
                raise
            shutil.rmtree(tmp)
            return path
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    common.stored(path)
    USED.append((path, True))
    return path


def _record(path: str) -> dict:
    try:
        with open(os.path.join(path, PROVENANCE)) as f:
            return json.load(f)
    except OSError:
        return {}


def _line(path: str) -> str:
    p = _record(path)
    return f"computed {p['computed']} by {p['llama.cpp']}" if p else "computed before goldens recorded their build"


def provenance(path: str) -> str:
    """What computed a golden, and the goldens of its key it replaced (its ``PROVENANCE``): a test that passed against
    those and fails against it may fail for llama.cpp's change, not Artlite's."""
    return "; it replaced one ".join([_line(path), *_record(path).get("replaced", [])])
