"""The host environment the tools check at start: whether the install is the checkout's (``stale_install``) and, on
Windows, the NPU's power mode (``xrt-smi``); the process's memory for their line of a loaded model (``memory_note``); and
what their reports read of the host: a system file (``read_text``), the checkout (``git``), the CPU (``cpu_name``)."""

import importlib.metadata
import os
import platform
import re
import subprocess
import threading
import tomllib
from collections.abc import Callable

from artlite import backend, portable


def memory_note() -> str:
    """The RAM the process holds and the most it held, for the tools' line of a loaded model ("17.2 GB of RAM, 17.5 at
    most": a load that needed much more than the model keeps shows here); '' when the system does not tell."""
    held = portable.process_memory()
    return f"; {held[0] / 1e9:.1f} GB of RAM, {held[1] / 1e9:.1f} at most" if held else ""


def read_text(path: str, prefix: str = "") -> str:
    """A system file's text, or with ``prefix`` the value after a colon of its first line that starts with it; "" where
    the file cannot be read or has no such line."""
    try:
        with open(path, errors="replace") as f:
            if not prefix:
                return f.read().strip()
            line = next((s for s in f if s.startswith(prefix)), "")
    except OSError:
        return ""
    return line.split(":", 1)[1].strip() if line else ""


def git(*args: str) -> str:
    """git's output in the checkout Artlite runs from, or "" when it fails."""
    try:
        r = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), *args], capture_output=True,
                           text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def cpu_name() -> str:
    """The CPU's model name."""
    if portable.WINDOWS:
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return read_text("/proc/cpuinfo", "model name") or platform.processor()


def stale_toolchain() -> str | None:
    """What differs when the installed AIE toolchain (mlir_aie, llvm_aie) is not the one the checkout's pyproject.toml
    pins (a ``git pull`` without updating the venv: designs compile with another toolchain, and a measurement is not
    this commit's), else None. Without a checkout (an installed wheel): the pins of the installed artlite."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "pyproject.toml")
    try:
        with open(path, "rb") as f:
            deps = tomllib.load(f)["project"]["dependencies"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        deps = importlib.metadata.requires("artlite") or []
    stale = []
    for dep in deps:
        if pin := re.match(r"(mlir_aie|llvm_aie)\s*==\s*([^\s;]+)", dep.strip()):
            try:
                have = importlib.metadata.version(pin[1])
            except importlib.metadata.PackageNotFoundError:
                have = "not installed"
            if have != pin[2]:
                stale.append(f"{pin[1]} {have} (pyproject.toml: {pin[2]})")
    if not stale:
        return None
    return (f"the installed AIE toolchain is not this checkout's: {', '.join(stale)}; update the venv: "
            "uv sync --no-dev (a development venv: uv sync; docs/install.md)")


def stale_install() -> str | None:
    """What of the install is not this checkout's (``stale_toolchain``, ``backend.stale_native``), else None."""
    return "; ".join(s for s in (stale_toolchain(), backend.stale_native()) if s) or None


def xrt_smi(*args: str) -> str | None:
    """Windows: the output of ``xrt-smi`` with ``args`` (the driver's copy, else XRT's); None without one, or when it
    fails."""
    smi = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "AMD", "xrt-smi.exe")
    smi = smi if os.path.exists(smi) else backend.xrt_tool("xrt-smi")
    try:  # (no ``xrt-smi``, smi None: the TypeError)
        return subprocess.run([smi, *args], capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, TypeError, subprocess.SubprocessError):
        return None


def windows_power_mode() -> str:
    """Windows: the NPU's power mode as ``xrt-smi`` tells it (``default``, ``performance``, ...; '' unknown)."""
    mode = re.search(r"Power Mode\s*:\s*(\w+)", xrt_smi("examine", "-r", "platform") or "")
    return mode[1].lower() if mode else ""


def performance_mode(report: Callable[[str], None]) -> None:
    """Windows: raise the NPU's power mode from ``default`` to ``performance`` (``xrt-smi configure --pmode``, as
    FastFlowLM does at its start), in a thread while the model loads; ``report``: told the change. A mode set by hand
    stays (``turbo`` among them). Not on Linux: its driver takes a power mode from root only, and in ``default`` it runs
    a context at the top DPM level."""
    if not portable.WINDOWS:
        return

    def run() -> None:  # (no xrt-smi, or it failed: the mode stays)
        if windows_power_mode() == "default" and xrt_smi("configure", "--pmode", "performance") is not None:
            report("NPU power mode: default -> performance (xrt-smi)")

    threading.Thread(target=run, name="power-mode", daemon=True).start()
