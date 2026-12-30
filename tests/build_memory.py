"""The build memory model's calibration (``artlite.admission.build_memory``): builds of designs of the build cache of
several sizes, each in a process and a scratch directory of its own from its design.json, kernel.cc and kernel.o, with
one link at once and with the CPU count, the peak memory of the process tree (its RSS summed, sampled every 50 ms), and
the model's estimate beside it. Run it after a toolchain bump (the update-deps skill) on a quiet machine and refit the
constants where the estimates fall below the peaks.

    python -m tests.build_memory [--designs N] [--jobs J ...]
"""

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from artlite import cache
from artlite.admission import build_memory
from artlite.build_dir import DESIGN, KERNEL, NAME, Build

_BUILD = """
import sys
from artlite.array import build, model
from artlite.operators import toolchain
with open("design.json", encoding="utf-8") as f:
    text = f.read()
fused = "main" if model.loads(text).main is not None else None
build.build(text, path=".", clang=toolchain.clangpp(), run=toolchain.run, kernels=lambda: None, fused=fused,
            threads=int(sys.argv[1]))
"""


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


def run(work: str, *, jobs: int) -> tuple[int, float]:
    """The build of ``work``'s design.json with ``jobs`` links at once: (its tree's peak RSS, seconds)."""
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-c", _BUILD, str(jobs)], cwd=work, stdout=subprocess.DEVNULL,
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
        raise RuntimeError(f"the build failed in {work}: {err[-2000:]}")
    return peak[0], time.perf_counter() - t0


def designs(n: int) -> list[Build]:
    """n cached builds spread over the sizes of their design.json (the largest included)."""
    names = sorted(filter(NAME.fullmatch, os.listdir(cache.toolchain_dir())))
    builds = [b for b in (Build(cache.toolchain_dir(name)) for name in names) if b.done]

    def size(build: Build) -> int:
        with build.files(DESIGN) as temps:
            return os.path.getsize(temps.design)

    with ThreadPoolExecutor() as pool:  # (each unpacks its build)
        found = sorted(zip(pool.map(size, builds), builds), key=lambda x: x[0])
    if len(found) <= n:
        return [b for _, b in found]
    return [found[round(i * (len(found) - 1) / (n - 1))][1] for i in range(n)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--designs", type=int, default=8, help="designs measured (default 8)")
    p.add_argument("--jobs", type=int, nargs="+", default=[1, os.cpu_count() or 1], help="links at once")
    args = p.parse_args()
    print(f"{'design':<24} {'text MB':>8} {'-j':>3} {'peak GiB':>9} {'model GiB':>10} {'s':>7}")
    for build in designs(args.designs):
        for j in args.jobs:
            with build.scratch() as work:
                with build.files(KERNEL, DESIGN) as temps:
                    for f in (temps.design, temps.object):
                        shutil.copy(f, work)
                size = os.path.getsize(os.path.join(work, "design.json"))
                peak, secs = run(work, jobs=j)
            print(f"{build.name:<24} {size / 1e6:8.2f} {j:3d} {peak / 2**30:9.2f} "
                  f"{build_memory(size, j) / 2**30:10.2f} {secs:7.1f}", flush=True)


if __name__ == "__main__":
    main()
