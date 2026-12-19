#!/usr/bin/env python3
"""Bump the mlir-aie / llvm-aie pins in pyproject.toml to the newest published wheels.

Steps: fetch the find-links release pages, pick the highest version of each package that publishes wheels for Linux
and Windows and every Python version of requires-python, rewrite the pins, `uv lock`, `uv sync`, then verify the
installed versions and that `artlite._native` imports.

Usage (from anywhere inside the repo):
    python .claude/skills/update-deps/update_deps.py            # update + install + verify
    python .claude/skills/update-deps/update_deps.py --check    # only report available updates
    python .claude/skills/update-deps/update_deps.py --no-sync  # update pins + uv.lock only
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from packaging.version import Version

REPO = Path(__file__).resolve().parents[3]
PYPROJECT = REPO / "pyproject.toml"

# package name as written in pyproject -> (release page, wheel-filename version regex)
SOURCES: dict[str, tuple[str, str]] = {
    "mlir_aie": (
        "https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-5",
        r"mlir_aie-(\d+\.\d+\.\d+\.dev\d+\+g[0-9a-f]+)-",
    ),
    "llvm_aie": (
        "https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly",
        r"llvm_aie-(\d+\.\d+\.\d+\.\d+\+[0-9a-f]+)-",
    ),
}


def pin_pattern(name: str) -> re.Pattern[str]:
    # Accept either mlir_aie / mlir-aie spelling in pyproject.
    alt = name.replace("_", "[-_]")
    return re.compile(rf'"({alt})==([^"]+)"')


def current_pin(text: str, name: str) -> str:
    m = pin_pattern(name).search(text)
    if not m:
        sys.exit(f"error: no '{name}==...' pin found in {PYPROJECT}")
    return m.group(2)


# Platforms every pinned version must publish wheels for (Artlite runs on Linux and on Windows): the tag regex each
# matches. A nightly whose build failed on one platform publishes only the other's wheels.
PLATFORMS: dict[str, str] = {
    "Linux x86_64": r"((many|musl)linux_\d+_\d+|linux)_x86_64",
    "Windows amd64": r"win_amd64",
}


def pythons(text: str) -> list[str]:
    """The CPython tags of pyproject's ``requires-python`` range (``>=3.12,<3.15`` -> cp312, cp313, cp314)."""
    m = re.search(r'requires-python = ">=3\.(\d+),\s*<3\.(\d+)"', text)
    if not m:
        sys.exit(f"error: no requires-python = \">=3.X,<3.Y\" in {PYPROJECT}")
    return [f"cp3{i}" for i in range(int(m.group(1)), int(m.group(2)))]


def missing(wheels: set[str], cps: list[str]) -> list[str]:
    """The platforms and Python versions that ``wheels`` (one version's file names) have no wheel for."""
    tags = [w.removesuffix(".whl").split("-")[-3:] for w in wheels]  # (python, abi, platform) of each wheel

    def has(plat: str, cp: str) -> bool:
        return any((py == cp or py.startswith("py3")) and any(re.fullmatch(plat, t) for t in pl.split("."))
                   for py, _, pl in tags)

    return [f"{name} {cp}" for name, plat in PLATFORMS.items() for cp in cps if not has(plat, cp)]


def latest_version(url: str, regex: str, cps: list[str]) -> str:
    """The newest version on ``url`` that publishes a wheel for every platform and Python version."""
    with urllib.request.urlopen(url, timeout=60) as resp:
        html = resp.read().decode()
    by_version: dict[str, set[str]] = {}
    for w in set(re.findall(r"[\w.+-]+\.whl", html)):
        if m := re.match(regex, w):
            by_version.setdefault(m.group(1), set()).add(w)
    if not by_version:
        sys.exit(f"error: no wheels matched on {url} (page layout changed?)")
    # Local segment (+hash) doesn't order meaningfully; compare the public part.
    # For llvm-aie the 4th component is YYYYMMDDNN, so the newest nightly wins.
    ordered = sorted(by_version, key=lambda v: Version(v.split("+")[0]), reverse=True)
    for v in ordered:
        if not (gaps := missing(by_version[v], cps)):
            return v
        print(f"skipping {v}: no wheel for {', '.join(gaps)}")
    sys.exit(f"error: no version on {url} has wheels for every platform")


def newer_release(url: str) -> str | None:
    """The next numbered release page after ``url`` (``latest-wheels-5`` -> ``-6``) when it exists: mlir-aie moves its
    rolling wheels to a new tag now and then, and the old page then stops getting builds."""
    m = re.fullmatch(r"(.*-)(\d+)", url)
    if not m:
        return None
    nxt = f"{m.group(1)}{int(m.group(2)) + 1}"
    try:
        with urllib.request.urlopen(nxt, timeout=60) as resp:
            return nxt if ".whl" in resp.read().decode() else None
    except urllib.error.HTTPError:
        return None


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def verify(expected: dict[str, str]) -> None:
    py = REPO / ".venv" / "bin" / "python"
    env = {**os.environ, "PATH": f"{REPO / '.venv' / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"}
    code = (
        "import importlib.metadata as m, json, artlite, artlite._native;"
        f"print(json.dumps({{n: m.version(n) for n in {list(expected)!r}}}))"
    )
    out = subprocess.run([str(py), "-c", code], cwd=REPO, env=env, check=True,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1]
    installed: dict[str, str] = json.loads(out)
    bad = {n: (installed[n], v) for n, v in expected.items() if installed[n] != v}
    for n, v in installed.items():
        print(f"installed {n} {v}")
    if bad:
        sys.exit(f"error: installed versions differ from pins: {bad}")
    print("artlite._native imports OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report available updates, change nothing")
    ap.add_argument("--no-sync", action="store_true", help="update pins and uv.lock, skip uv sync/verify")
    args = ap.parse_args()

    for n, (url, _) in SOURCES.items():
        if nxt := newer_release(url):
            sys.exit(f"error: {n} publishes wheels on {nxt}: point SOURCES here and [tool.uv] find-links there")

    text = PYPROJECT.read_text()
    pins = {n: current_pin(text, n) for n in SOURCES}
    latest = {n: latest_version(*SOURCES[n], pythons(text)) for n in SOURCES}

    changed = False
    for n in SOURCES:
        status = "up to date" if pins[n] == latest[n] else "UPDATE"
        print(f"{n}: pinned {pins[n]}  latest {latest[n]}  [{status}]")
        if pins[n] != latest[n]:
            text = pin_pattern(n).sub(lambda m, v=latest[n]: f'"{m.group(1)}=={v}"', text)
            changed = True

    if args.check:
        sys.exit(0)
    if not changed:
        print("nothing to update")
        return

    PYPROJECT.write_text(text)
    print(f"updated {PYPROJECT.relative_to(REPO)}")
    run(["uv", "lock"])
    if args.no_sync:
        return
    run(["uv", "sync"])
    verify(latest)


if __name__ == "__main__":
    main()
