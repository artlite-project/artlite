---
name: update-deps
description: Upgrade Artlite's pinned llvm-aie (Peano) toolchain wheel to the latest nightly build, relock with uv, reinstall, and verify. Use when asked to update/bump/upgrade the toolchain, llvm-aie, Peano or the nightly wheel, or when a fix is known to exist only in a newer toolchain build.
---

# Update toolchain dependencies

One command performs the whole upgrade (fetch the latest wheel → rewrite the pin in `pyproject.toml` → `uv lock` →
`uv sync` → verify the installed version and `import artlite._native`):

```bash
python .claude/skills/update-deps/update_deps.py
```

Run it from the repo root. Useful flags:
- `--check` — only print the pinned vs. the latest version; changes nothing. Use this first if the user only asked
  whether updates exist.
- `--no-sync` — update the pin and `uv.lock` but do not install.

The script exits non-zero on any failure (no wheels matched, `uv lock` / `uv sync` failed, installed version
mismatch, import failure). Report its output to the user; do not retry blindly.

## After a successful update

- No cache clearing is needed: the new wheel gets a new toolchain directory in the cache (`tc-<id>/`, named by the
  wheel's contents), so kernels recompile automatically. `artlite-cache clean --other-toolchains` removes the old
  wheels' directories.
- `requires-python` in `pyproject.toml` ends below the first Python version not tried (uv picks the newest allowed
  Python). To raise it, try the version and run `uv lock`.
- Run `pytest tests/test_app_lowering.py` (no NPU): every app's designs through the array builder's stages but the
  compiler's.
- Run the survey: `python -m tests.schedule_ledger record` builds every app's designs with the new wheel (minutes when
  cold) and prints what changed against the committed baseline, worst first: loops that lost pipelining,
  higher II / NS / spills, function cycles and bytes, and cores with less than 256 B free. A design that does not build
  stops no other build, but the run then ends with an error that names each failed app and its cause, and prints and
  writes no comparison: fix those designs and run again (the finished builds are cached), or name the other apps
  (`record APP ...`). Act on each entry: fix a kernel (first compile the loop without its pragmas, each alone and all
  together: a pragma chosen for the old compiler can be what costs cycles with the new one; then run `variant_search`
  for a hint the new compiler needs); `rank APP` tells whether a slower loop
  carries weight in a prefill chunk. In the cores with little room left, weigh every function that grew (the
  comparison's "bytes up" entries; `python -m tests.program_memory APP --row R` lists what a core row holds, by size)
  against the cycles it won. Then run `record --update` and commit the refreshed baseline together with the pin; its
  diff shows the bump's effect on every shipped kernel. Run benchmarks only for the models whose ranked loops changed.
- Run `pytest tests -m smoke` (one NPU case per component, plus the apps' full designs and ledgers), not the full
  suite unless asked.
- Refit the build memory model, which admits builds by the free memory when `ARTLITE_COMPILE_JOBS` is unset: run
  `python -m tests.build_memory` (builds of cached designs of several sizes, at one link and at the CPU count) and raise
  `artlite/admission.py`'s `BUILD_BASE`, `BUILD_PER_DESIGN_BYTE` and `LINK` wherever a measured peak exceeds the
  model's estimate (the one-link peaks fit `BUILD_BASE` and `BUILD_PER_DESIGN_BYTE`, the growth to the CPU count
  `LINK`).
- Regenerate the issue-slot and shared-port tables of `variant_search` and the `ARTLITE_MEASURE_II` report from the
  new llvm-aie commit: `python -m artlite.gen_isa_tables`. It reads the `.td` files of the wheel's commit from the
  `../llvm-aie` checkout (run `git -C ../llvm-aie fetch` when the checkout lacks that commit) and uses its
  `build/bin/llvm-tblgen`.
- `variant_search --why` traces come from the debug build in `../llvm-aie/build`; its report warns when that build's
  commit differs from the wheel's. Tell the user if the build should be rebuilt.
- Commit. The diff should usually contain `pyproject.toml`, `uv.lock` and `tests/schedule_ledger.jsonl` (plus
  `src/artlite/aie2p_isa.py`).

## The AIE API headers

`src/artlite/include/aie_api/` is a copy of Xilinx/aie_api (the commit: `docs/development.md` "References"), only the
files that `operators.h` includes for AIE2P. A new Peano rarely needs another one. To take one (a fix, a builtin that
Peano renamed): copy the same files from the new commit, add the files that `clang++ -M` then misses,
write the commit into `docs/development.md`, and run the survey above.

## Gotchas

- The wheels come from the GitHub release page listed in `[tool.uv] find-links` (`llvm-aie` `nightly`). If the script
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
- Check that every flag Artlite passes still exists: the `-mllvm` flags of `clang_flags`, `array.cores.BRANCH_LOOP`
  and the loop hints in `include/operators.h`. These are llc options, except `aie-loop-versioning`, which belongs to an
  IR pass; they are documented in llvm-aie's PERF_OPT_GUIDE.md, whose "Changes" section lists what a newer Peano reads
  differently.
- The cores' control code (`array.cores`) includes no header, so it calls Peano's lock builtins by name
  (`__builtin_aie2p_acquire`, `_release`) and is compiled with `-mno-vitis-headers`. A renamed builtin fails every build;
  a driver that ignores the flag only makes each one a second slower (`clang++ -###` shows the forced include).
