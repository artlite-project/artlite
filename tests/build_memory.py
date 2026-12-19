"""The build memory model's calibration (``artlite.parallel_compile.build_memory``): aiecc on designs of the build
cache of several sizes, each in a scratch copy of its directory (its design.mlir and kernel.o), at ``-j`` 1 and at
the CPU count, the peak memory of aiecc's process tree (its RSS summed, sampled every 50 ms), and the model's
estimate beside it. Run it after a toolchain bump (the update-deps skill) on a quiet machine and refit the constants
where the estimates fall below the peaks.

    python -m tests.build_memory [--designs N] [--jobs J ...]
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import threading
import time

from artlite import cache
from artlite.operators import toolchain
from artlite.operators.build import CORE_LLC_FLAGS
from artlite.parallel_compile import build_memory


def tree_rss(pid: int) -> int:
    """The RSS of a process and its descendants, summed (Linux /proc; a child is listed under the thread that started
    it)."""
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        try:
            with open(f"/proc/{p}/statm") as f:
                total += int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            for tid in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{tid}/children") as f:
                    todo += [int(x) for x in f.read().split()]
        except OSError:
            pass
    return total


def run(work: str, *, fused: bool, jobs: int) -> tuple[int, float]:
    """aiecc on ``work``'s design.mlir with ``jobs`` threads: (its tree's peak RSS, seconds). A cache directory keeps
    no build command: every fused build expands its PDI loads, and --allow-deadlock-prone-routing (the decode
    overlays' packet flows) only lifts a refusal."""
    cmd = [toolchain.aiecc(), f"-j{jobs}", "--unified", f"--peano={toolchain.peano_dir()}",
           *(f"-Xllc={flag}" for flag in CORE_LLC_FLAGS), "--allow-deadlock-prone-routing"]
    cmd += (["--expand-load-pdis", "--get-full-elf", "--get-scratchpad-parameters", "--full-elf-name",
             os.path.join(work, "out.elf")]
            if fused else ["--get-pdi", "--get-npu-insts", "--pdi-name=main.pdi", "--npu-insts-name=insts.bin"])
    t0 = time.perf_counter()
    proc = subprocess.Popen([*cmd, os.path.join(work, "design.mlir")], cwd=work, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True)
    peak = [0]

    def sample() -> None:
        while proc.poll() is None:
            peak[0] = max(peak[0], tree_rss(proc.pid))
            time.sleep(0.05)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    _, err = proc.communicate()
    t.join()
    if proc.returncode:
        raise RuntimeError(f"aiecc failed in {work}: {err[-2000:]}")
    return peak[0], time.perf_counter() - t0


def designs(n: int) -> list[str]:
    """n cached design directories spread over the sizes of their design.mlir (the largest included)."""
    root = cache.toolchain_dir("")
    found = []
    for name in os.listdir(root):
        d = os.path.join(root, name)
        if name.startswith(("rtc_", "fused_")) and all(os.path.exists(os.path.join(d, f)) for f in ("design.mlir",
                                                                                                  "kernel.o")):
            found.append((os.path.getsize(os.path.join(d, "design.mlir")), d))
    found.sort()
    if len(found) <= n:
        return [d for _, d in found]
    return [found[round(i * (len(found) - 1) / (n - 1))][1] for i in range(n)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--designs", type=int, default=8, help="designs measured (default 8)")
    p.add_argument("--jobs", type=int, nargs="+", default=[1, os.cpu_count() or 1], help="aiecc -j values")
    args = p.parse_args()
    print(f"{'design':<24} {'mlir MB':>8} {'-j':>3} {'peak GiB':>9} {'model GiB':>10} {'s':>7}")
    for d in designs(args.designs):
        fused = os.path.basename(d).startswith("fused_")
        mlir = os.path.getsize(os.path.join(d, "design.mlir"))
        for j in args.jobs:
            with tempfile.TemporaryDirectory(dir=os.path.dirname(d)) as work:
                for f in ("design.mlir", "kernel.o"):
                    shutil.copy(os.path.join(d, f), work)
                peak, secs = run(work, fused=fused, jobs=j)
            print(f"{os.path.basename(d):<24} {mlir / 1e6:8.2f} {j:3d} {peak / 2**30:9.2f} "
                  f"{build_memory(mlir, j) / 2**30:10.2f} {secs:7.1f}", flush=True)


if __name__ == "__main__":
    main()
