---
name: update-deps
description: Upgrade Artlite's pinned mlir-aie and llvm-aie (Peano) toolchain wheels to the latest nightly builds, relock with uv, reinstall, and verify. Use when asked to update/bump/upgrade the toolchain, mlir-aie, llvm-aie, Peano, aiecc, or nightly wheels, or when a fix is known to exist only in a newer toolchain build.
---

# Update toolchain dependencies

One command performs the whole upgrade (fetch the latest wheels → rewrite the pins in `pyproject.toml` → `uv lock` →
`uv sync` → verify the installed versions and `import artlite._native`):

```bash
python .claude/skills/update-deps/update_deps.py
```

Run it from the repo root. Useful flags:
- `--check` — only print pinned vs. latest versions; changes nothing. Use this first if the user only asked whether
  updates exist.
- `--no-sync` — update the pins and `uv.lock` but do not install.

The script exits non-zero on any failure (no wheels matched, `uv lock` / `uv sync` failed, installed version
mismatch, import failure). Report its output to the user; do not retry blindly.

## After a successful update

- No cache clearing is needed: the new wheels get a new toolchain directory in the cache (`tc-<id>/`, named by the
  wheels' contents), so kernels recompile automatically. `artlite-cache clean --other-toolchains` removes the old
  wheels' directories.
- `requires-python` in `pyproject.toml` ends below the first Python version without an `mlir_aie` wheel (uv picks the
  newest allowed Python). Raise it when the new wheels add a Python version, then run `uv lock`.
- Run the survey: `python -m tests.schedule_ledger record` builds every app's designs with the new wheels (~12 minutes
  cold with `-j 10`) and prints what changed against the committed baseline, worst first: loops that lost pipelining,
  higher II / NS / spills, function cycles and bytes, and cores with less than 256 B free. A design that does not build
  stops no other build, but the run then ends with an error that names each failed app and its cause, and prints and
  writes no comparison: fix those designs and run again (the finished builds are cached), or name the other apps
  (`record APP ...`). Act on each entry: fix a kernel (first compile the loop without its pragmas, each alone and all
  together: a pragma chosen for the old compiler can be what costs cycles with the new one; then run `variant_search`
  for a hint the new compiler needs) or a design that the new mlir-aie refuses; `rank APP` tells whether a slower loop
  carries weight in a prefill chunk. In the cores with little room left, weigh every function that grew (the
  comparison's "bytes up" entries; `python -m tests.program_memory APP --row R` lists what a core row holds, by size)
  against the cycles it won. Then run `record --update` and commit the refreshed baseline together with the pins; its
  diff shows the bump's effect on every shipped kernel. Run benchmarks only for the models whose ranked loops changed.
- Run `pytest tests -m smoke` (one NPU case per component, plus the apps' full designs and ledgers), not the full
  suite unless asked.
- Refit the build memory model, which admits builds by the free memory when `ARTLITE_COMPILE_JOBS` is unset: run
  `python -m tests.build_memory` (aiecc on cached designs of several sizes, at `-j 1` and at the CPU count) and raise
  `artlite/admission.py`'s `AIECC_BASE`, `AIECC_PER_MLIR_BYTE`, `CORE_COMPILE` and `CORE_PER_MLIR_BYTE` wherever a
  measured peak exceeds the model's estimate (the -j 1 peaks fit aiecc's terms, the growth to the CPU count the core
  compiles').
- Regenerate the issue-slot and shared-port tables of `variant_search` and the `ARTLITE_MEASURE_II` report from the
  new llvm-aie commit: `python -m artlite.gen_isa_tables`. It reads the `.td` files of the wheel's commit from the
  `../llvm-aie` checkout (run `git -C ../llvm-aie fetch` when the checkout lacks that commit) and uses its
  `build/bin/llvm-tblgen`.
- `variant_search --why` traces come from the debug build in `../llvm-aie/build`; its report warns when that build's
  commit differs from the wheel's. Tell the user if the build should be rebuilt.
- Commit. The diff should usually contain `pyproject.toml`, `uv.lock` and `tests/schedule_ledger.jsonl` (plus
  `src/artlite/aie2p_isa.py`).

## Gotchas

- Wheels come from the GitHub release pages listed in `[tool.uv] find-links` (`mlir-aie` `latest-wheels-5`,
  `llvm-aie` `nightly`). mlir-aie occasionally moves its rolling wheels to the next numbered tag, and the old tag stops
  getting builds. The script stops when that next tag exists; point `SOURCES` and `find-links` at it. If the script
  finds no matches, the page layout has changed.
- llvm-aie's 4th version component is `YYYYMMDDNN`. It advances nightly even when the commit hash does not, so a "new"
  version may contain no compiler changes.
- A pin held below the newest wheel states the reason on its `pyproject.toml` line. Before the script moves it, check
  that the reason no longer applies (the upstream fix is in the newer wheel).
- Only a version with wheels for Linux and Windows and every Python version of `requires-python` counts: a nightly
  whose build job failed on one platform publishes the other's wheels alone, and Artlite builds on both. The script
  names each version it skips and why. A failed `uv sync` leaves no `.venv`.
- `uv lock` and `uv sync` read the wheels from GitHub's release pages, whose downloads offer no range requests: uv
  fetches whole wheels for their metadata, and a slow connection to GitHub stalls it for many minutes. Download the
  wheels with a faster client, serve their directory with a page of links over local HTTP, point `find-links` at it for
  the lock and the sync, then restore the GitHub URLs in `pyproject.toml` and `uv.lock` (`uv lock --check` passes).
- A toolchain bump can change kernel schedules (II) or break compilation of RTC templates. If a test regresses,
  compare against the previous pin (`git diff pyproject.toml`) before debugging the operator.
- A wheel with an llvm-aie fix that Artlite works around retires the workaround in the same commit, with its notes (in
  aie2p-coding section 9, in the skills that give op counts, and in the comment at each site). The notes name no PR:
  compile a probe of a few lines per note with both wheels to see which still hold.
- Check that every flag Artlite passes still exists: `toolchain.CORE_LLC_FLAGS`, the designs' `AIECC_FLAGS`, and the
  loop hints in `include/operators.h`. These are llc options, except `aie-loop-versioning`, which belongs to an IR pass;
  they are documented in llvm-aie's PERF_OPT_GUIDE.md, whose "Changes" section lists what a newer Peano reads
  differently.
- mlir-aie moves passes between anchors (for example, `aie-place-tiles` runs per module, not per device). Artlite's
  own pass pipelines are in `operators/l1_layout.py` and `profiling.py`.
