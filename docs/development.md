# Development

The rules every change follows and the everyday commands are in [AGENTS.md](../AGENTS.md), their details in
[Conventions](#conventions), the map of the code in [Code map](code-map.md); contributions are accepted under the
agreement in [CONTRIBUTING.md](../CONTRIBUTING.md). Building: [Installation](install.md), the development venv:
[Installation: Development](install.md#development).

## Conventions

The details behind [AGENTS.md](../AGENTS.md)'s rules, and the commands it leaves out:

```bash
uv venv --managed-python && uv sync && uv pip install --no-build-isolation --no-deps -ve .  # first setup (uv sync: with the dev group)
artlite-server                                   # router mode: the models dir's models, one process each
artlite-probe                                    # NPU clock, dispatch, DRAM rates: [Probe](probe.md)
artlite-cache [list | clean -n]                  # the build cache: sizes, cleaning (no NPU)
```

- **Build**: rebuild with `--no-deps`, or uv reinstalls `llvm_aie` every time (its wheel's tags). The cached designs
  survive a rebuild: the cache is keyed by the toolchain wheel's contents (`artlite/cache.py`). `build/` is
  scikit-build's editable-install tree: configure standalone CMake builds elsewhere (`build-tests/`, [Tests](#tests));
  libdrm and gtest are installed system-wide. The toolchain is Peano, pinned in `pyproject.toml` (`llvm_aie`): its
  `clang++` is `artlite.operators.toolchain.clangpp()`, and the `update-deps` skill upgrades it.
- **Python**: `from __future__ import annotations` only where 3.12 needs it: an annotation naming a class defined
  later in the module or imported only under `TYPE_CHECKING`, an attribute of a package still loading (such as
  `artlite.Device` in a module that `import artlite` loads), or a module the class body rebinds (a dataclass field
  `np: int = 8` before `-> np.ndarray`). ruff refuses a torch import outside `tests/`, and `tests/test_no_torch.py`
  imports every module without it.
- **Types**: `ty check` runs the rules of `pyproject.toml`'s `[tool.ty.rules]`, which says what it leaves out and why.
  A report is fixed by the annotation that says what the code passes (the class, not `object`); `# ty: ignore[rule]`,
  with its reason, only where the code is right and no annotation can say so. A cached value of a class that others
  extend is a property over a private attribute, not a `functools.cached_property`: a subclass that uses the name
  for something else then fails at once, instead of hiding it.
- **Layers** (AGENTS.md): `tests/test_layers.py` reads the imports of `src/` and fails on one against the layers'
  order, its few exceptions named in it.
- **Weights**: every load converts them from the model's files on the fly with the native AVX-512 packers
  (`csrc/artlite/tile_pack.cpp`: the GGUF tile formats; `slot_pack.cpp`: the vision and DiT overlays' B slots; both
  on `pack_run.h`'s threads and read-ahead, `memory.h`'s direct stores). Preprocessing them (padding,
  permutations, scales, folded normalizations) happens at load, never into a file. Caches keep only what the code
  builds: designs, transactions, and a vision network's commands, which carry its biases and norm parameters.
- **What a file holds**: every configuration's `from_gguf` (`artlite/model_config.py`) starts with `check_file`, which
  refuses a file Artlite would compute wrong (`refusal`) and warns about the tensors missing from the configuration's
  `TENSORS`, the names its model's code reads. A new model lists its own; code that reads another tensor adds it.
- **Licenses**: Artlite is LGPL-2.1-or-later and its own files carry no license header. Code from another project
  keeps its copyright and license notices plus a "Modified for Artlite" line, and is listed with its license in a
  LICENSE next to it (`csrc/shim_xdna/LICENSE`).

## Tests

```bash
pytest tests/<package>/test_<module>.py -k <config-id>   # one module's tests (NPU)
pytest tests -m smoke                                    # after a change: about a minute with the designs cached (NPU)
pytest tests --run-slow ...                              # also the whole-model tests
pytest tests --dump-designs DIR                          # render every design, no NPU
ruff check <changed files>                               # the tree passes: fix whatever it reports
ty check                                                 # the types of src/ (seconds): the tree passes too
```

GitHub runs `ruff check` and `ty check` on each push to `main` and each pull request, and imports every module on
Python 3.12 (`requires-python`'s oldest, which evaluates annotations as it defines a function or class, where 3.14
defers them: `tests/test_no_torch.py`); the tests need an NPU, so they run on your machine. The full suite is slow: run
the test file of what you changed, and the smoke set after a shared change. The
tests need no compile plumbing: pytest plans the selected tests' designs in a subprocess and builds them in the
background while the tests run. Whole-model tests (`slow`) need the model files; the long-prompt tests need the essay
corpus (`python tests/datasets/fetch_datasets.py`); the reference tests need a llama.cpp CPU build
(`ARTLITE_LLAMA_CPP_DIR`; Inkling 2's: one with `inkling2_loop`, master of 2026-11-22 on; MiniCPM5's: one with
`minicpm5_moe`, master of 2026-11-30 on; Qwen4's: master of 2026-12-03 on) and skip without one. Their
references (llama.cpp's runs, the CPU models' logits) are cached in `tests/refs/` (gitignored), keyed by their inputs;
a new llama.cpp build or reference source replaces an entry's older version. A llama.cpp run's entry records the build
that computed it and the versions it replaced (`computed.json`), and a failing test's report lists the runs it read
with those records ("llama.cpp goldens"): a test that fails right after a rebuild of llama.cpp may fail for llama.cpp's
change, not Artlite's. Model files stay out of it: the tests'
files are in the models dir, and a model a reference computes on (a PARO checkpoint's pseudo-quantized GGUF) is written
into a temporary folder only while that reference is computed. An entry no test reads any more stays
until deleted; a read marks it used, so
`find tests/refs -mindepth 2 -maxdepth 2 -mtime +30 -exec rm -rf {} +` removes those unused for 30 days.

Production (the apps, the documented tools and the designs they build) decides what a test covers. A test covers a
design or a path that production runs; code that only tests run lives in `tests/` (CPU references, layout inverses,
harnesses), and code that nothing runs goes with its tests. A test goes in the same commit as the code it covers. A test
of a live path is deleted only as an exact repeat, when a kept test covers the same production design and path.
Production signatures take no parameter for a test alone: a test monkeypatches a module constant or takes the production
path (the `ablate` switches of the skills' timing method stay).

The C++ runtime's tests (gtest: `tests/csrc/npu_test.cpp` on the NPU, the other files host-only) build in a separate
tree, with the venv active (`build/` belongs to the editable install):

```bash
cmake -S . -B build-tests -DARTLITE_BUILD_TESTS=ON
cmake --build build-tests -j
ctest --test-dir build-tests --output-on-failure
```

## Operators

How they compile and load: [Design](design.md#kernel-compilation-pipeline); where the framework's modules are:
[Code map](code-map.md).

- One module per operator: an `ArtcOperator` subclass implementing
  - `get_kernel_src()`: C++ from a Jinja2 template (`JINJA_ENV`: undefined variables are errors) with shapes, trip
    counts and strides as compile-time constants, its names under `kernel_prefix` (AGENTS.md's Rules). Kernel
    templates are files next to their module, `<module>.cc.jinja` (several: `<module>.<part>.cc.jinja`), named by
    their path from `src/` in Python (`templating.load`, `templating.source`) and in `{% include %}` (on a line of its
    own: whole lines), never C++ in Python strings;
  - `get_design()`: the array design, written with `artlite.iron` (ObjectFifos, Workers, runtime sequence);
  - `get_arg_spec()`: buffer directions, shapes, dtypes (read through `arg_specs`, which calls it once).
- Reuse the shared pieces instead of copying (`artlite/operators/`, the headers in `artlite/include/`): `kmath/`
  (exp2, recip, sigmoid, SiLU, GELU, ...: `km.exp2(...)` in a template; arrays through the gather LUT:
  `km.act(km.SILU)`, `km.table_pass`; a head's norm and rope: `km.rms_norm`, `km.rope`; a softmax's P:
  `km.p_pass1`, `km.p_pass2`), the headers (next item), `design.py` (`COLS`, `ROWS`, the shim DMA's limits,
  `linear_tap`, `stream_walk`, a core's loop over a chunk's steps: `steps`), `bfp16.py` (host bfp16ebs8 conversions
  and panels), `l1_layout.py` (`pin_l1_buffers`; a memtile object as a ring: `ring_pools`), `util.py` (template `Attr`,
  workspace `regions` and their C++ structs `region_struct`, bf16 constants, `arg_bytes`).
- Kernels are written against the headers in `artlite/include/` (namespace `al`; every kernel gets all of them through
  `operators.h`), which wrap the intrinsics of Peano's `aie2p` headers:
  - The types: `al::vec<T, N>` (one register of 128 to 512 bits, or several of 512), `al::acc<N>` / `al::iacc<N>` (fp32 /
    int32 lanes in an accumulator), `al::mask<N>` (a bit per lane). Vectors and accumulators convert from and to
    Peano's native types, so an intrinsic takes and gives them (a mask goes in as `m.bits` and comes back as
    `al::mask<N>(word)`): call one directly where no helper names the op.
  - Free functions that deduce the element type and the sizes from their arguments; a size in `<>` is the result's
    (`al::extract<16>(v, i)`, `al::srs<int8>(acc, shift)`, `al::mulff(a, b)`). Only access to a vector's lanes is a member
    (`v[i]`, `v.set(i, x)`, `v.insert(i, part)`).
  - A function is one op per 512-bit register (or accumulator) unless its comment says otherwise. Narrower vectors go
    through the low lanes of a register at no cost; a shape without an instruction (a transpose of other sizes,
    `al::addsub` of less than a register, an integer product of other than 64 bytes) is a compile error. Only
    `al::inv` / `al::invsqrt` of a vector are a scalar op per lane. fp32 has no vector multiplier and no compare:
    `al::mulff` and `al::split2` multiply through bf16 hi / lo parts, and compares, `max` / `min` and powers of two
    (`al::ldexp`) come from the bits, one op against a constant.
  - `panels.h`: bfp16 panels (`al::BV` in registers, `al::panel` arrays in memory) and their streams `al::BIn` / `al::BInR` /
    `al::BOut`, whose pops can name their memory bank one by one; two products on a loop's accumulator in one instruction
    (`al::mac2`, `al::addmac`). `mem.h`: copies, pitched rows, banks, addresses (`al::copy`, `al::load_rows`, `al::bank`,
    `al::step`). `shuffles.h`: lane permutations, named by what the lanes become (the scheme is in its header comment).
    `lookup.h`: parallel table reads (`al::table_bases`, `al::lookup`). `attn.h`, `intmac.h`: what several kernels share.
  - A new helper states its op count, keeps to one register width, and is measured in the loops that use it (the
    schedule ledger): a form with fewer ops can lose where it holds a register longer.
  A kernel reads its buffers through types, never through byte offsets cast to pointers. A workspace is a
  `region_struct` (`ws->sc`), an object of mixed contents is a small struct or union (a record that holds its panels
  and then its gates), and a buffer of panels is an `al::panel` array. A parameter takes the type its buffer holds;
  kernel arguments are plain pointers, so the element type the design declares need not match. A step of C elements
  of a type whose size is not a power of 2 (a panel) is `al::step<C>(p, n)`, not `p + C * n`, which Peano compiles
  to two multiplications. In a loop over n, Peano strength-reduces the forms differently: `p + C * n`, `al::step` or a
  pointer stepped by C each iteration can be the faster one, so compare them (the schedule ledger, `measure_ii`).
  One of two structs picked by a bit is a select (`(g & 1) ? a->g + 1 : a->g`), because `a->g + (g & 1)` multiplies
  by the struct's size. The aligned block that holds an address, and the address's lane in it, are
  `al::down<A>(p)` and `al::lane<A>(p)`.
  Words a kernel and the host share (metadata, state, command words, flags) are declared in `words.py` layouts and
  reach a template as that layout's `consts()`, never by a name prefix of a module's globals.
- A new operator lives with what it serves (an `artlite` subsystem, or its model's package: AGENTS.md's Layers) and is
  tested in `tests/<package>/test_<module>.py`. Tests need no compile plumbing: pytest plans the selected tests in
  `ARTLITE_COMPILE_JOBS` subprocesses (rendering is Python: one thread per process) and builds their designs in the
  background.
- `compile()` = render (`build_spec()`, in the calling thread; a fused ELF of many operators renders their designs in
  processes first: `render_designs`) + build (Peano: `kernel.cc` -> `kernel.o`; the array builder, `artlite.array`:
  `design.json` -> `main.pdi` + `insts.bin`, the cores' control code as C++ that Peano compiles). `kernel.cc` has a
  section per operator (a fused ELF's: each definition in the first section that uses it, a later one lists what it
  shares). `compile_all(ops)` builds many in parallel: use it wherever several designs are compiled before anything runs
  (`parallel_map` for other compile work). `ARTLITE_COMPILE_JOBS` bounds the builds and the processes that render at
  once (the tests' planning, `--dump-designs`, the ledger's apps); `python -m artlite.precompile CMD ...` fills the
  cache for any command, the manifest of its renders included.
- Every compile runs `operators/checks.py`: each core's deepest kernel call against its Worker `stack_size`, kernel
  signatures against the design, rounding kernels that do not set the rounding mode, runtime-library arithmetic
  (`ARTLITE_SKIP_CHECKS=1` skips them).
- Builds are cached per content hash in `rtc_<hash>/` or `fused_<hash>/` of the toolchain's cache directory
  (`artlite-cache path`; `ARTLITE_CACHE_DIR` moves the cache, `ARTLITE_IGNORE_CACHE=1` rebuilds; the layout, last use
  and cleaning: `artlite/cache.py`, a build's files: `artlite/build_dir.py`). The outputs lie there compressed; the
  files of the compile (`kernel.cc`, `kernel.o`, `design.json`, `cores.cc`, the core programs in `cores/`, `build.log`,
  ...) are packed once the build is done. To look at them: `ARTLITE_SAVE_TEMPS=1 CMD` leaves those of every design CMD
  uses plain in `<build>/temps/`, `artlite-cache unpack BUILD` those of one. A failed build leaves them too, and its
  error says where. A tool reads them through `Build.files`, which finds them packed or plain, and the outputs through
  `Build.read`. What the runtime needs from the compile's files is an output or is kept beside them when the build is
  made (`neighbour_locks.py`): starting a model never opens the archive. A change of what a build directory holds raises
  `cache.FORMAT`.
- A render manifest (`render_cache.py`, keyed by class, constructor arguments and the sources' hash) skips rendering
  cached designs; a module global changed at runtime is not in that key, so a monkeypatched test needs distinct operator
  names.
- First use (`op.device` or the first dispatch) opens a HW context and uploads the program. `dispatch(*buffers)`
  submits in sequence order and waits, without host <-> device syncs; `run(*tensors)` is the one-shot wrapper;
  `artlite.from_numpy` / `artlite.empty(..., device=)` give device buffers (`Tensor.numpy()`: a zero-copy view); `compile(device=)` chains operators
  on one device.
- NPU2: 8 columns of compute rows 2-5, a memtile (row 1, 512 KB) and a shim (row 0). A core has 64 KB of data
  memory in four 16 KB regions (budget ~63 KB with the stack) and 16 KB of program memory.

## NPU pitfalls

- A runtime-sequence argument stays below 4 GB (ELF relocation addends are 32-bit).
- An ELF's control code goes into the process's device heap (64 MB heap BOs up to 512 MB; one before Linux 7.2, where
  `Library`'s pieces shrink to fit, the least recently used step transactions release their buffers for room
  (`overlay.Transactions`: their words then copied into the stream buffer at each run), a transaction that still finds
  none keeps its words on the host and runs from the device's stream buffer (`OverlayDevice.transaction`,
  `overlay.Streamed`), and a heap without room even for that raises `HeapFullError`); every change of design in an
  ELF inlines that design's configuration. Long programs: `fused.Library` + `Library.run`.
- `FusedOperator` refuses to run while a buffer read before it is written was never written by the host (declare
  intentionally empty ones `uninitialized`). The host writes only input and scratch buffers: output BOs are never
  flushed, so cached host writes land over the NPU's (garbage in 64-byte runs).
- The NPU reads DRAM, not the CPU's caches: a host write it reads goes through the caches and a clflush (`flush`), or
  through `memory::stream_copy` (MOVDIR64B direct stores: the packers', and Python's through
  `_native.stream_copy`; a weight image packed so needs no flush). Non-temporal stores are not
  enough: on Zen 5 one into a line the CPU caches stays in the cache, and lines of a destination get cached while it is
  packed (an item's first line; the prefetchers, most likely), so the NPU read single 64-byte lines of a repacked
  image's old weights. Test a missed flush on the xdna backend: the XRT backend flushes all of a buffer when it pins it
  (at its first dispatch, or once its device address is asked for), which is often after the host's writes.
- No kernel statics in fused or overlay designs (rewritten on every reconfiguration; they also collide with pinned
  L1 buffers): scratch and tables are worker `Buffer`s. Every kernel entry that rounds sets
  `set_rnd(rnd_conv_even)` before it rounds (the default is floor, and the mode is per-core state).
- Multiplier configurations: only the modes of Peano's header (`aie2p_vmult.h`), through its intrinsics or
  `aie2p_compute_control`. Others compute what they seem to on one chip and something else on another (configuration 0,
  bytes times nibbles: right on Strix Halo, wrong on Krackan Point); `tests/operators/test_kernel_source.py` checks it.
- 128-byte vector loads need 64-byte alignment: an unaligned `al::load<64>` of bf16 silently rounds the address down.
- Shim BDs: innermost dimension <= 1023 words (`array.sequence` rewrites a runtime sequence's longer walk as another
  one over the same words, and raises where none exists); at most 4 queued tasks per shim channel.
- Host-built transactions (overlays): read the npu-overlay skill before writing or changing one, or adding an op to an
  overlay. Its rules (push order or the queues deadlock, a fence between an op and the drains it reads, BD reuse at a
  stale iteration step, no size-1 memtile walks, polls rather than tokens) each broke a new op, mostly at sizes or in
  orders that its first tests did not run.
- On XRT (Windows' only backend) a command reaches at most 5 buffers: buffers allocated one by one can exceed it where
  the xdna backend runs (`docs/design.md` "Backends"; allocate together with `Device.alloc_host_buffers`). Run
  `ARTLITE_BACKEND=xrt pytest tests -m smoke` after a change that allocates buffers.
- A core's `acquire(n)` of an ObjectFifo where it already holds n objects is refused (`array.lower`): it would be a lock
  acquire of 0, which AIE2P reads as "equal to 0". Read a held object through a pointer kept in state instead
  (`decode.cores`' `tiles16`).
- A FIFO end's pool has one object more than its core holds, but some keep the declared depth (`iron.split`: a memory
  two cores share, a link's pool, FIFOs whose handles have different depths): declare 3 there where a core holds two.

## Hangs and wrong output

A dispatch the driver's hang detection stopped raises `DispatchError` with state `TIMEOUT` (8). Its notes say where
the firmware was in the transaction (`txn_op_idx`) and what the array was doing (`artlite.coredump`): per core its
status (lock, stream or memory stall, done), its PC and caller as functions of its ELF or code page and its stack use;
per DMA channel that is not idle its state and stalls, its BD and the lock that BD waits for with the lock's value.
The state comes from registers read while the dispatch was still running (`ARTLITE_HANG_DUMP` ms into the wait, 1000
by default) or, with xdna-driver's module, from the driver's dump at its hang detection:

```bash
sudo scripts/npu-coredump on       # until the driver reloads; status / off; then the notes compare program memory
                                   # with the ELFs too, and the saved state holds the data memories
python -m artlite.coredump FILE    # the report of a saved state (the note names FILE: the cache's hangs/, the last 8)
python -m artlite.coredump FILE --buffer NAME    # a design buffer's words on every core (a dump)
```

The method, from these notes down to a core's instruction, and the traps of debug builds: the
[npu-debugging](../.claude/skills/npu-debugging/SKILL.md) skill.

## Kernel tools

```bash
# the files of the compiles of a test's designs, cached or not: kernels, designs, core ELFs, commands (build.log)
ARTLITE_SAVE_TEMPS=1 pytest tests/operators/test_fused.py -v -s

# their kernels' assembly (kernel.cc.s, the path printed)
ARTLITE_GENERATE_ASM=1 pytest tests/operators/test_fused.py -v -s

# the final schedule of each loop of a kernel: II, stages, trip counts, spills, the resource bound
ARTLITE_MEASURE_II=1 python <<EOF
from tests.decode.mmv import MmvOperator
MmvOperator(fmt="Q4_K", n_tiles=4).compile()
EOF

# variants of an operator's functions (pragmas, rewrites, parameters) ranked per loop
python -m artlite.variant_search --help

# every shipped kernel's schedules and every core's program memory against the committed baseline, no NPU
python -m tests.schedule_ledger record [APP ...]            # the differences, worst first
python -m tests.schedule_ledger record [APP ...] --update   # refresh tests/schedule_ledger.jsonl (commit it)
python -m tests.schedule_ledger rank APP                    # a prefill chunk's loops by weight and slack
python -m tests.schedule_ledger measure FILE.cc --fn RE     # one rendered source's functions (a --dump-designs file)
                                                            # beside --variant 'OLD=>NEW' rewrites or --include DIR
python -m tests.program_memory APP [--row R]                # its cores' program memory: resident code, pages, room
python -m tests.build_memory                                # a build's peak memory against admission.py's model
python -m tests.skeletons add ORG/REPO/FILE.gguf | ORG/REPO   # a model file's skeleton (tests/skeletons/)

# build everything a script compiles, ARTLITE_COMPILE_JOBS at a time, then run it
python -m artlite.precompile python script.py
```

`tests/test_app_designs.py` checks each app's ledger: a change to kernel code or a toolchain update refreshes the
baseline in the same commit, whose diff of `tests/schedule_ledger.jsonl` shows what it did to the kernels' loops
(pipelined or not, II, spills), cycles, code bytes, stack and the cores' program memory.
The apps build from their model files' skeletons (`tests/skeletons/`: the files' headers, their metadata and tensor
shapes, without the weights), so every app's rows refresh on any machine; a new app's files need theirs (`add`: from
the models dir, else from the Hugging Face repository by range requests, a few MB), its drafters' too.
`record --model-files` builds the apps present from their files instead (the same rows).
`record` alone prints the differences worst first (lost pipelining, II / spills up, cores below 256 B free): a
toolchain bump's survey; loops that only moved (lines above them in their function changed) come last, as "loops moved".
A function that loops a run-time number of times has no cycles in the ledger: what a change did to it shows only in its
loops' II, stages and spills, and in its bytes.
`rank APP` (`-p 1024`: the chunk's length): a prefill chunk's kinds of items by their busiest
cores' static cycles and its loops by weight and by slack (II above the resource bound): which kernel work a
session can win back.

On-NPU profiling (hardware counters between a kernel's `event0()` / `event1()` markers, as Chromium JSON for
Perfetto) is switched on by `ARTLITE_PROFILE` (below). The overlays' dispatches bypass it:
`python -m artlite.timeline [options] -- COMMAND [ARGS]` runs a command (`artlite-cli ...`) with their transactions
instrumented and prints where each kind of dispatch spends its time, phase by phase, with the bytes each phase pushes;
it also counts the cores' stalls, cycles in functions and calls of functions (`--cores`, `--pc`, `--calls`), and the
shims' channel stalls (`--shim`). Production code carries none of it.

## Checking a change

- Refactoring check: `pytest tests --dump-designs DIR` before and after, then
  `python tests/design_diff.py BEFORE AFTER --asm` (identical designs; changed kernel sources compile to the same
  asm). The apps' full designs are dumped too (`test_app_designs.py`); the slow tests are not (`--run-slow`: they
  are), and the tests marked `npu_subprocess` (the NPU in a subprocess, no design in the test's process) never are. A
  change of shared kernel code (`kmath/`, `include/`) re-renders only the tests it touches: `--affected
  REGEX --compile` on BEFORE before the change, `--partial --asm` after (`design_diff.py`'s docstring); on the NPU then only the tests of
  the designs whose code changed. A dump renders in `ARTLITE_COMPILE_JOBS` processes (default: one per CPU) of up to a
  few GB each: put DIR on a disk, not a tmpfs, and lower the jobs on a machine with less memory; where available memory
  falls below 4 GB the processes are stopped and the run fails. A process's tests stay listed in `DIR/shards/<k>.txt`
  until it passes: after a failure, a crash or a reboot, `pytest --dump-designs DIR @DIR/shards/<k>.txt ...` (with the
  first run's options) dumps just the rest into the same DIR.
- Host-side refactoring check (the overlays' step building and patching, metadata and command writes, weight
  packing): `python tests/txn_dump.py DIR` before and after, then `python tests/txn_dump.py --diff BEFORE AFTER` (every
  app's decode overlay and media encoder on a fake device, no NPU: per dispatch the transaction's words and the host
  buffers' digests must be identical). The prefill libraries' side (the cut of a library's control program, the
  assembler): `--libraries` (each library app's skeleton, its library from the build cache: every entry's block, and
  per chunk size a program at two positions, piece by piece). Each app runs in a process of its own,
  `ARTLITE_COMPILE_JOBS` at a time, with numpy's BLAS on one thread each.
- Data layouts (shim taps, memtile walks, joins) are tested on the host with `tests/dma_model.py`
  (`tests/gemm/test_dma.py` is the pattern).

## Environment variables

Every `ARTLITE_*` variable is declared in `artlite/settings.py` (its kind, default and how its value is read); nothing
else reads one. `import artlite` warns about a variable that is set but not declared, naming the closest one. This
table is the registry's (`tests/test_settings.py` compares it).

<!-- settings -->
| variable | effect | default |
|---|---|---|
| `ARTLITE_MODELS_DIR` | the models directory. Read at import. | ~/.artlite/models |
| `ARTLITE_LLAMA_CPP_DIR` | the llama.cpp CPU build the reference tests load. Read at import. | /src/llama.cpp |
| `ARTLITE_CACHE_DIR` | the build cache. Read at import. | ~/.cache/artlite |
| `ARTLITE_CACHE_GC` | the build cache's automatic cleaning, at the exit of a process that used the cache, once an hour: `auto` (`superseded=1d,unused=30d,failed=1w,pack=1h`), `off`, or rules that replace some of these (`superseded=4h,pack=off,size=30G`; also `interval`); `artlite-cache clean` applies them too. | auto |
| `ARTLITE_BACKEND` | the NPU backend: `xdna` (the amdxdna driver) or `xrt` (XRT). Read at import. | the platform's own (xdna on Linux, xrt on Windows) |
| `ARTLITE_COMPILE_JOBS` | concurrent design builds and rendering processes (1: serial; unset: each build waits until the free memory holds its estimate, `admission.build_memory`, and links as many programs at once as fit); either way the links and render processes of every Artlite process share the machine's CPUs, `admission.cpus`. | auto: the CPU count, as many as the free memory holds |
| `ARTLITE_IGNORE_CACHE` | rebuild every design instead of loading it from the cache. | off; `1` turns it on |
| `ARTLITE_LOG_COMMANDS` | print every Peano command line. | off; `1` turns it on |
| `ARTLITE_SAVE_TEMPS` | the files of the compile of every design the process uses, cached ones too, plain in its build's `temps/` (the kernels, the design, the core ELFs, `build.log`), the directory printed; without it they are packed (`artlite-cache unpack`). `ARTLITE_LOG_COMMANDS` turns it on. | off; `1` turns it on |
| `ARTLITE_GENERATE_ASM` | write the assembly of every kernel the process uses, cached ones too, into its build's `asm/`, the path printed. | off; `1` turns it on |
| `ARTLITE_MEASURE_II` | print the per-loop schedule report of every kernel the process uses, cached ones too, and keep the assembly it read (`ARTLITE_GENERATE_ASM`; measure-ii skill). | off; `1` turns it on |
| `ARTLITE_SKIP_CHECKS` | skip the build-time design checks (stack depth, kernel signatures, rounding mode). | off; `1` turns it on |
| `ARTLITE_DEBUG_CLANG` | an assertions build of llvm-aie's `clang++`, for `variant_search`'s post-pipeliner traces. | llvm-aie's build directory next to the checkout |
| `ARTLITE_PLANNING` | a planning process: `compile()` hands its spec to the precompiler instead of building (set by `python -m artlite.precompile`). | off; `1` turns it on |
| `ARTLITE_PLAN_SINK` | `<key>:<address>` of the precompiler's listener that planning processes send to (set with `ARTLITE_PLANNING`). | none |
| `ARTLITE_PLAN_PARENT` | the pid of the process that started this planning process, which ends when that process has (set with `ARTLITE_PLANNING`; each planning process sets its own for its subprocesses). | none |
| `ARTLITE_VERIFY_TXN` | check every host-built transaction where it is built or loaded (`txn.verify`: AxQoS 0, valid BDs, token controllers, the shim channels' queues; the tests turn it on). | off; `1` turns it on |
| `ARTLITE_PAGE_CHECK` | the decode overlays' main and helper cores check each call of a code page's entry: a call of an entry the loaded page lacks is skipped and recorded, and the host raises after the dispatch (`paging.traps`; Linux driver only), instead of a jump to address 0 that hangs the NPU. | off; `1` turns it on |
| `ARTLITE_HANG_DUMP` | a dispatch still running after this many ms of its wait has every tile's state read (DMA channels, locks, BD locks; a core's status, PC, SP and LR; ~0.15 s of register reads beside the running dispatch, cut short when it ends; Linux): the DispatchError of a hang reports it (`artlite.coredump`; 0: never). With the driver's auto coredump on (`sudo scripts/npu-coredump on`) the error carries the whole array's memory instead. Read at import. | 1000 |
| `ARTLITE_PACE` | the prefill GEMMs' pace levels: `auto` (calibrated per machine and cached), `off`, `recalibrate`, or levels (`gu=3,qkv=2`, or one level for every class). | auto |
| `ARTLITE_LM_SCREEN` | a Q6_K LM head is screened: the NPU reads its high plane (39% of its bytes; F16 / BF16 heads: a Q4_0 plane, 28%; a Q8_0 head where a model asks: its high plane, 53%), the host computes the logits that matter exactly (`decode.screen`; off: the NPU reads the whole head). | on; `0` turns it off |
| `ARTLITE_DIRECT_IO` | an expert pool's experts (`--moe-slots`) read from the model file past the system's file cache: `auto` (Linux: where the file's experts exceed 1.2 times the available memory, llama.cpp's rule; a decode step's misses and a short prompt's only where the experts that no slot holds exceed it too; Windows: never, by reads through the file cache), `1` (always), `0` (never: through the file's mapping). | auto |
| `ARTLITE_LARGE_PAGES` | Windows: host buffers of 2 MB and more on 2 MB pages (`MEM_LARGE_PAGES`) where the account holds the "Lock pages in memory" right, else 4 KB pages (`artlite-probe --pages` reports which). Read at first use. | off; `1` turns it on |
| `ARTLITE_NB_LEAK_WARNINGS` | nanobind's leak warnings at exit (set to anything to show them). | off; any value turns it on |
| `ARTLITE_ROUTER_MODELS` | a router's model server: the router's `--models-max`, which divides the default prompt cache's part of the RAM (set by the router). | 1 |
| `ARTLITE_ARG_<OPTION>` | `artlite-server`'s options, one variable per option (`ARTLITE_ARG_CTX_SIZE`). | the option's own |
| `ARTLITE_PROFILE` | on-NPU profiling: `1` / `counters` (event-window counters); `0`, `off`, `false`, `no` or empty: off (profiling skill). Read at first use. | 0 |
| `ARTLITE_PROFILE_DIR` | profiling: the output directory. Read at first use. | ./artlite_profile |
| `ARTLITE_PROFILE_COUNTERS` | profiling: counter event pairs, `[module:]start:stop` comma-separated (modules `m`, `mt`, `sh`). Read at first use. | core 33:34, 34:33, 33:33, 34:34 |
| `ARTLITE_PROFILE_SAMPLE_EVERY` | profiling: sample every Nth dispatch (at least 1). Read at first use. | 1 |
| `ARTLITE_DIAGNOSE_ROOT` | `artlite-probe --diagnose`: the file of the root readings that the sudo user's run continues with (set by the tool). | none |
<!-- /settings -->

`OMP_WAIT_POLICY` is not Artlite's: the tests set `PASSIVE` unless it is set (the idle OpenMP threads of torch, which
only the tests' CPU references load, sleep instead of spinning ~1.2 CPUs while the NPU works).

## Skills

[`.claude/skills/`](../.claude/skills/) holds the AIE2P knowledge Artlite's coding agents work from, in plain
Markdown that people can read too; each skill's description says when to load it.

## References

- Design idioms (`artlite.iron` keeps the names of MLIR-AIE's IRON): mlir-aie's
  `{programming_guide,programming_examples,mlir_exercises}` (large; grep).
- Peano backend (scheduler, pipeliners): llvm-aie's `llvm/lib/Target/AIE/`; the `__builtin_aie2p_*`
  intrinsics: its `clang/include/clang/Basic/BuiltinsAIE2P.def`.
- AMD manuals, cited by number: AM027 / AM029 (AIE-ML v2 = AIE2P architecture manual / register reference), AM020 /
  AM025 (AIE-ML v1 = AIE2), UG1079 / UG1076 (AI Engine kernel and graph programming, tools and flows; chess /
  Vitis, AIE1-oriented). AM029 is Versal's register layout: its memory-module and memtile offsets are the NPU's, its
  shim (NOC / PL module) and core register-file, debug and counter offsets are not (Core_Status: 0x38004 there,
  0x32004 here). The NPU's map: mlir-aie's `third_party/aie-codegen/aie-regdb/globalparams/xaie2pgbl_params.h`.
