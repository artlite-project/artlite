# Artlite

Artlite is an inference engine for the NPU of AMD Ryzen AI processors: language, vision and speech models and image
generators, served through `artlite-cli`, `artlite-bench` and `artlite-server`. Each operator renders Jinja2 C++
kernel templates specialized for its shapes plus an array design (`artlite.iron`), which Peano and Artlite's array
builder (`artlite.array`) compile at run time ("RTC"). Python packages: `artlite` (the bindings `artlite._native`, the
operator framework, the subsystems the models share) and `models` (`src/models/`). The C++ runtime (`csrc/`) talks to
the `amdxdna` driver directly (no xclbin), or through XRT on Windows (`ARTLITE_BACKEND=xrt` on Linux:
`docs/install.md`). Target: AIE2P (NPU2) only (Strix Point, Strix Halo, Krackan), all znver5: `csrc/` may use AVX-512.

## Rules

- **Never write a nonzero shim BD AxQoS.** 1 and 15 hung the NPU until a reboot; 8 changes nothing.
- **Kernel names**: every namespace-scope name of a kernel source (entry points, helpers, tables, types, macros) is
  `{{ p }}_<name>` with `p = kernel_prefix(stem)`, and the design declares its kernels under the same names. A name
  written out in full collides as soon as two configurations meet in one fused program (`operators/kernel_source.py`).
- **Weights stay at their quantization's size, and no file holds a copy of them.** Never expand them on the host:
  prefill and decode read one weight image in place, which every load packs from the model's files. Lossless,
  same-size re-layouts are fine; caches keep only what the code builds (`docs/development.md` "Conventions").
- Operators are self-contained: never import IRON operators.
- Layers: `models` -> `artlite`'s subsystems (`decode`, `prefill`, `moe`, `vision`, `dit`, `gemm`, `formats`) -> the
  framework (`artlite.operators`, `artlite.overlay`) -> the runtime. Code that two models share lives in `artlite`, in
  its subsystem, never in one model's package for another to import (a model package imports another only to run that
  model); `artlite` never imports `models`.
- `src/` holds what the apps and tools run. Test harnesses, CPU references and other test-only code live in
  `tests/<subsystem or model>/test_<module>.py`; layout inverses and readbacks stay next to the code they mirror.
- No absolute paths in code, tests or scripts: derive them from `__file__` or package constants. Model files only
  through `artlite.model_config`'s helpers (`llama_gguf`, `qwen3_gguf`, `gemma_gguf`, ...), in tests and research
  scripts too; `model_config.MODELS_DIR` is the only place that spells the models dir.
- `ARTLITE_*` switches are declared once in `artlite/settings.py` (and `docs/development.md`'s table): read one only
  through its object (`settings.PACE.get()`), never `os.environ`.
- Python: annotate all parameters and return types; functions with more than 3 parameters take keyword-only
  arguments. Code runs on Python 3.12 and newer with no compatibility code; `from __future__ import annotations` only
  where 3.12 needs it (`docs/development.md` "Conventions").
- `src/` runs on numpy and ml_dtypes, never torch (a dev dependency for the tests' CPU references). Host work numpy
  does badly goes to `csrc/` (AVX-512), the rest to the NPU.
- Use `uv`, never `pip`.
- Tests: run the test file of what you changed, not the whole suite, and no long LLM measuring sessions unless asked.
- Style: match the surrounding code (lines up to ~120 columns) and don't reformat code you are not changing
  (`ruff format` is off).
- Commit whenever it helps.
- User documentation lives in `docs/`, and README.md stays an overview that links there. A change to a tool's
  options, a model's files or a requirement updates its page.
- Code from another project keeps its notices (`docs/development.md` "Conventions"); Artlite's own files carry no
  license header.
- Comments, docstrings and skills describe the present: no dates, commit ids, removed code, fixed bugs or "was / now"
  stories. A rejected alternative stays only as a comparison that justifies the current code. Design notes go in
  module docstrings, reusable lessons in `.claude/skills/` (condensed: each fact in one place); research and
  measurements stay out of the repo. Fix or remove a stale fact wherever you find it.
- This file holds only what most tasks need: the rules, the everyday commands, a short map and pointers.

## Commands

```bash
source .venv/bin/activate                                    # in every shell
uv pip install --no-build-isolation --no-deps -ve .          # rebuild after csrc/ changes or added / moved modules
artlite-cli -m <org>/<repo>/<file>.gguf -p "..." -n 100      # run a model (NPU)
artlite-bench -m <org>/<repo>/<file>.gguf -p 512,4096 -n 128 # its speeds, as llama-bench (NPU)
artlite-server -m <org>/<repo>/<file>.gguf                   # OpenAI API + web chat on :8080 (NPU)
ARTLITE_SAVE_TEMPS=1 CMD                                     # keep the kernels, designs, ELFs and logs of CMD plain
artlite-cache unpack BUILD                                   # the same for one build of the cache (rtc_<key>, fused_<key>)
pytest tests/<package>/test_<module>.py -k <config-id>       # needs the NPU; whole-model tests need --run-slow
pytest tests -m smoke                                        # after a change: ~1 min with cached designs (NPU)
ARTLITE_BACKEND=xrt pytest tests -m smoke                    # the same on the XRT backend (Windows' code path)
ruff check <changed files>                                   # the tree passes: fix all it reports
ty check                                                     # the types of src/, a few seconds: the same
```

First setup, the other tools (router mode, `artlite-probe`, `artlite-cache`), the build notes and the toolchain:
`docs/development.md` "Conventions"; design dumps and the C++ gtests: its "Tests".

## Map

Module by module, with how the models run on the NPU: `docs/code-map.md` (a new or moved module updates its row).

| path | what |
|---|---|
| `csrc/` | the C++ runtime and the host's hot code (weight packers, dequantization, sampling, BPE); `bindings/`, `shim_xrt/` |
| `src/artlite/` | the runtime's Python side: `settings.py`, `backend.py`, transactions and overlays, model files, `coredump.py`, `measure_ii/`, `variant_search/` |
| `src/artlite/operators/` | the operator framework, `kmath/`, `paging.py` (code pages), `fused/` (several designs in one ELF) |
| `src/artlite/{iron,array}/` | the front end the array designs are written in; the array builder that compiles them |
| `src/artlite/include/` | the kernels' headers over Peano's intrinsics (namespace `al`), all through `operators.h` |
| `src/artlite/{formats,gemm,decode,prefill,moe,vision,dit}/` | the subsystems the models share |
| `src/models/<model>/` | a package per language model (GGUF architecture), media encoder, speech or image model |
| `src/models/server/`, `src/models/*.py` | `artlite-server`; what the models share and the commands |
| `tests/` | a directory per package of `src/`, the shared helpers, goldens, CPU references, the C++ gtests (`csrc/`) |
| `docs/` | the user documentation (index: `docs/README.md`) |

## Where the rest is

- Before writing or changing an operator, a kernel template or an array design: `docs/development.md` "Operators";
  before a kernel, a design, a dispatch or a transaction: its "NPU pitfalls".
- One NPU dispatch must finish within the driver's hang detection (2 s): split long work into pieces well under it.
  A hang (`DispatchError ... TIMEOUT (state 8)`) or wrong output: the npu-debugging skill.
- Load a task's skill before starting it: a kernel loop, `aie-kernel-loops`; a host-built transaction or an overlay
  op, `npu-overlay`; speed or numerics, `aie-kernel-perf-optimization`, `measure-ii`, `profiling`; hardware facts and
  toolchain traps, `aie2p-coding`; a prefill, `npu-prefill`; an IRON port, `iron-porting`; a model's charts,
  `artlite-bench`.
- Measure one NPU job at a time: each variant in its own process, processes alternated, median and p10 over several
  reps, an idle CPU.
- A change that keeps the per-element arithmetic order must produce bit-identical output, not just pass the
  tolerance test.
- A change of kernel code or of the toolchain refreshes `tests/schedule_ledger.jsonl` in the same commit
  (`python -m tests.schedule_ledger record APP ... --update`); refactoring checks: `docs/development.md` "Checking a
  change".
- Long prompts use the essay corpus (`tests/datasets/`): the essays concatenated in file-name order.
- References (MLIR-AIE's examples, Peano, the AMD manuals by number): `docs/development.md`
  "References".
