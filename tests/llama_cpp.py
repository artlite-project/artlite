"""llama.cpp's CPU build (``model_config.LLAMA_CPP_DIR``, ``ARTLITE_LLAMA_CPP_DIR``) for the references: its files
(a test without the build skips), the identity of its library (a rebuild invalidates what it computed), its
tokenizer (``llama-tokenize``), its embeddings (``llama-embedding``) and a decision model's answers (``llama-server``'s
``/v1/systemone``)."""

import functools
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request

import pytest

from artlite import planning
from artlite.model_config import LLAMA_CPP_DIR


def llama_cpp_bin(name: str, build: str = "build") -> str:
    """A file of the llama.cpp CPU build (``build/bin/<name>``; ``build``: another build of the tree, such as its Vulkan
    one, ``build-vulkan``), or skip the test without one."""
    path = os.path.join(LLAMA_CPP_DIR, build, "bin", name)
    if not os.path.exists(path):
        pytest.skip(f"{path} missing: no llama.cpp {build} build (ARTLITE_LLAMA_CPP_DIR)")
    return path


QWEN4 = ("qwen4", "Qwen4-35B-A3B (PR #33626)")  # (``require_name``: its pre-tokenizer, which came with the model)


def require_name(name: tuple[str, str]) -> None:
    """Skip the test unless the llama.cpp build knows a name (a string of libllama: ``(text, what it came with)``, e.g.
    ``QWEN4``)."""
    if b"\0" + name[0].encode() + b"\0" not in _lib_bytes(os.path.realpath(llama_cpp_bin("libllama.so"))):
        pytest.skip(f"the llama.cpp build of {LLAMA_CPP_DIR} predates {name[1]} (ARTLITE_LLAMA_CPP_DIR: a newer one)")


@functools.cache
def _lib_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def lib_identity(name: str = "libllama.so", build: str = "build") -> str:
    """The identity of one of the llama.cpp build's libraries (``libmtmd.so``: its media library; ``build``:
    ``llama_cpp_bin``'s): what the goldens come from (a rebuild invalidates them)."""
    lib = os.path.realpath(llama_cpp_bin(name, build))
    return f"{lib}:{os.path.getsize(lib)}:{int(os.path.getmtime(lib))}"


@functools.cache
def build_info(build: str = "build") -> str:
    """The build's commit as a tool of it reports it (``--version``: the commit it was built from, wherever its checkout
    is now) and its library's date: what a golden records of the build that computed it."""
    lib = os.path.realpath(llama_cpp_bin("libllama.so", build))
    tools = [p for t in ("llama-tokenize", "llama-cli", "llama-server")
             if os.path.exists(p := os.path.join(LLAMA_CPP_DIR, build, "bin", t))]
    r = subprocess.run([tools[0], "--version"], capture_output=True, text=True, check=False) if tools else None
    version = next((line for line in (r.stdout + r.stderr).splitlines() if line.startswith("version:")), "version: ?") \
        if r else "version: ?"
    return f"{LLAMA_CPP_DIR}/{build} {version[9:]}, {os.path.basename(lib)} of " \
           f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(lib)))}"


def llama_tokenize(model: str, text: str) -> list[int]:
    """llama.cpp's token ids of a text (``llama-tokenize``: special tokens parsed, no BOS)."""
    exe = llama_cpp_bin("llama-tokenize")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        out = subprocess.run([exe, "-m", model, "-f", path, "--ids", "--log-disable", "--no-bos", "--no-escape"],
                             capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(path)
    return json.loads(out.strip().splitlines()[-1])


def loads_weights() -> None:
    """Before llama.cpp loads a model's weights: the tests' planning processes (``artlite.planning``: one per CPU, each
    running tests at the same time) stop the test here, since a model in each of them does not fit the memory."""
    if planning.planning_active():
        raise planning.PlanStop("planning: llama.cpp runs a model in the test run")


def llama_embeddings(model: str, texts: list[str], pooling: str) -> list[list[float]]:
    """llama.cpp's embeddings of texts on the CPU (``llama-embedding``: tokens with the vocabulary's BOS / EOS, the
    pooling's rows of the output-normed hidden states, not normalized), one per text."""
    loads_weights()
    exe = llama_cpp_bin("llama-embedding")
    sep = "<#artlite#>"
    out = subprocess.run([exe, "-m", model, "-ngl", "0", "--pooling", pooling, "--embd-normalize", "-1",
                          "--embd-output-format", "json", "-c", "4096", "-b", "4096", "-ub", "4096",
                          "--embd-separator", sep, "-p", sep.join(texts)],
                         capture_output=True, text=True, check=True).stdout
    return [d["embedding"] for d in json.loads(out[out.index("{"):])["data"]]


def llama_server_decisions(model: str, mmproj: str, bodies: list[dict], args: tuple[str, ...] = ()) -> list[dict]:
    """llama-server's ``/v1/systemone`` responses to request bodies on the CPU (``-ngl 0``, the vision encoder ``mmproj``
    on the CPU too; one slot: each question alone, as it reads them); ``args``: more options."""
    return llama_server_requests(model, "/v1/systemone", bodies, ("--mmproj", mmproj, "--no-mmproj-offload", *args))


def llama_server_requests(model: str, route: str, bodies: list[dict], args: tuple[str, ...] = ()) -> list[dict]:
    """llama-server's responses of ``route`` to request bodies on the CPU (``-ngl 0``, one slot); ``args``: more
    options (``--rerank``, a vision encoder's ``--mmproj``)."""
    loads_weights()
    exe = llama_cpp_bin("llama-server")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    p = subprocess.Popen([exe, "-m", model, "--port", str(port), "-np", "1", "-c", "8192", "-b", "8192", "-ub", "8192",
                          "-ngl", "0", "--no-webui", *args],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(url + "/health") as r:
                    if json.load(r).get("status") == "ok":
                        break
            except OSError:
                pass
            if p.poll() is not None:
                raise RuntimeError(f"llama-server exited ({p.returncode})")
            time.sleep(0.5)
        out = []
        for body in bodies:
            req = urllib.request.Request(url + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                out.append(json.load(r))
        return out
    finally:
        p.terminate()
        p.wait(60)
