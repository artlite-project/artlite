# Design

A C++ / Python runtime for AMD Ryzen AI NPUs that talks to the `amdxdna` kernel driver directly, without XRT; on
Windows (and on Linux where XRT is installed) the same runtime runs over XRT's API ([Backends](#backends)).

Components:
- **artlite** - C++ library (Device, Buffer, HwContext, Kernel)
- **artlite._native** - Python bindings via nanobind (C++ extension)
- **artlite.operators** - Python AIE runtime compiler (JIT compilation, HIP RTC style)
- **artlite.iron**, **artlite.array** - the front end the array designs are written in, and the array builder that
  compiles them
- **artlite**'s subsystems - what the models share: tile formats, GEMMs, the decode overlay, the prefill, MoE layers,
  the vision overlay, the DiT overlay
- **models** - the models on the NPU ([Models](models/README.md)) and the tools `artlite-cli`, `artlite-server`,
  `artlite-bench`

Building: [Installation](install.md); tests and kernel tools: [Development](development.md).

---

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/design/architecture-dark.svg">
  <img alt="Artlite's layers, top to bottom: the commands; the models; the subsystems they share; the overlay runtime and the operator framework, which builds with Artlite's array builder and Peano; the Python API; its C++ extension, beside which a C++ application uses the same C++ library; the library; its shim over the amdxdna driver, or over XRT, which runs on the amdxdna driver on Linux and on the MCDM driver on Windows; the NPU" src="images/design/architecture.svg">
</picture>

A layer uses the ones under it, not only the next: the models build and dispatch operators themselves too. The dashed
boxes are not Artlite's: the compiler, an application on the C++ library, XRT and Windows' driver.

**Layer separation:**
- **artlite namespace**: High-level wrappers for kernel dispatch
- **shim_xdna namespace**: Low-level DRM shim for device management, buffer allocation, and hardware contexts

**Supported hardware**: AIE2P (NPU2) only - AMD Strix Point, Strix Halo, Krackan (4 rows x 8 cols).

### Backends

`artlite._native` is one of two builds of the bindings and the C++ library, on one of two shims with the same
`shim_xdna` interface: Artlite's own on the `amdxdna` ioctls (Linux) and `csrc/shim_xrt` on XRT's API (Windows' only
one; on Linux a second module, `artlite._native_xrt`, where XRT is installed). `ARTLITE_BACKEND` picks one per
process (`artlite.backend`, which also lists what the Python side does differently on XRT); `artlite.portable` holds
the operating system's part of the Python side (file locks, process groups). On XRT a context opens from an xclbin
that `shim_xrt/xclbin.cpp` builds around the PDI, a command lists at most 5 buffers (data buffers are ranges of
regions, each one XRT buffer: the buffers allocated together, `Device.alloc_host_buffers`, have one of exactly their
size), a buffer's device address exists once a context does, and a fused ELF's control program runs as a transaction
(`txn.without_ddr_patches`). On Linux the two are level but for that last point: the firmware runs a control program
slower as a transaction than as an ELF (a small fused ELF ~30 us more per dispatch, prefill 2-6% slower).

---

## C++ API

```cpp
#include "shim_xdna/device.h"
#include "shim_xdna/bo.h"
#include "shim_xdna/hwctx.h"
#include "artlite/kernel.h"
#include <fstream>
#include <iterator>

static std::vector<uint8_t> read_file(const char* name) {
  std::ifstream f(name, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

// 1. Open device (shim_xdna namespace)
shim_xdna::device dev(/*device_index=*/0);
// n_rows and n_cols are auto-detected from hardware

// 2. Load PDI and NPU instructions
const std::vector<uint8_t> pdi = read_file("main.pdi"), insts = read_file("insts.bin");

// 3. Create hardware context
std::unique_ptr<shim_xdna::hw_ctx> ctx = dev.create_hw_context(pdi);

// 4. Allocate buffers (alloc_bo returns std::unique_ptr<shim_xdna::bo>)
auto buf_in  = dev.alloc_bo(size, static_cast<uint32_t>(XCL_BO_FLAGS_HOST_ONLY));
auto buf_out = dev.alloc_bo(size, static_cast<uint32_t>(XCL_BO_FLAGS_HOST_ONLY));
auto ctrl = dev.alloc_bo(insts.size(), static_cast<uint32_t>(XRT_BO_FLAGS_CACHEABLE));

// 5. Fill buffers
auto* in_span = static_cast<int32_t*>(buf_in->map());
for (int i = 0; i < N; ++i) in_span[i] = i;
buf_in->sync(shim_xdna::direction::host2device);

// Write NPU instructions into ctrl buffer
std::memcpy(ctrl->map(), insts.data(), insts.size());
ctrl->sync(shim_xdna::direction::host2device);

// 6. Dispatch (waits for completion)
artlite::Kernel kern(dev, *ctx);
const std::reference_wrapper<shim_xdna::bo> bufs[] = {*buf_in, *buf_out};
kern.dispatch(*ctrl, bufs, /*spin_after_us=*/-1, /*spin_cpu=*/0, /*instr_bytes=*/0);

// 7. Read results
buf_out->sync(shim_xdna::direction::device2host);
auto* out_span = static_cast<int32_t*>(buf_out->map());
```

### Key classes

**shim_xdna namespace (low-level DRM shim):**

- **`device`** - Opens `/dev/accel/accel0`, allocates buffers, creates contexts.
  Auto-detects `n_rows` and `n_cols` from hardware metadata.
- **`bo` (buffer object)** - DRM buffer object with `map()`, `sync()`, and `get_properties()`.
  Two allocation modes: `alloc_bo(size, XCL_BO_FLAGS_HOST_ONLY)` (a data buffer in host memory) and
  `alloc_bo(size, XRT_BO_FLAGS_CACHEABLE)` (an instruction or PDI buffer in the driver's device heap); the CPU caches
  both, so `sync()` them. `alloc_user_bo` is a host-only BO in the process's own memory: faulted in by several threads,
  pinned by the driver (a userptr BO), then flushed by them (not before the pin: until then the kernel moves pages, and
  a moved page's lines are dirty again); 16 GB in ~0.3 s, where the driver allocates a SHMEM BO's pages in one thread
  (1.7 s). Python uses it for
  - the host buffers of 2 MB and more (`Device.alloc_host_buffer`, `alloc_host_buffers`), on 2 MB pages: a SHMEM BO has
    4 KB pages, and the NPU translates each page a DMA row touches (rows on separate pages are written at a fifth of the
    rate, `docs/probe.md`; Qwen4's prefill is 4% slower with every buffer on 4 KB pages). Where no 2 MB block is free,
    the kernel moves other pages to make one, milliseconds each, so buffers allocated together are faulted in together,
    by up to 8 threads.
  - a weight image (`overlay.alloc_weights`), on 2 MB pages too, but on Strix Halo on 4 KB pages where the memory
    lacks the free 2 MB blocks for it (`overlay.weights_in_small_pages`). Once file cache fills the memory, as on any
    machine after some use, 2 MB pages for 20 GB take the kernel 10-20 s, most of them tried in vain. Strix Halo's DDR
    port bounds the weight streams at the same rate on both (4 KB pages cost the 27B's prefill 0.3% and MOSS-Image's
    GEMMs 1.8% at 512x512, nothing at 1024x1024; the other language models' prompts and every decode are as fast). On
    Krackan Point a decode's weight streams read 13% less over 4 KB pages.

  The buffer a decode step's phases write their outputs to is a SHMEM BO at any size (`overlay.SMALL_PAGES`): writes
  into a 2 MB page slow the weights' streams by up to 2.5%. The weight packers write into a BO with MOVDIR64B direct
  stores (`memory::stream_copy`: the tiles, the slots, and a decode image's data regions through
  `_native.stream_copy`), so a packed image needs no sync (a whole-buffer one of 4.2 GB: 34 ms).
- **`hw_ctx` (hardware context)** - Bound to one PDI configuration.
  Created via `device::create_hw_context()`.

**artlite namespace (high-level wrappers):**

- **`Kernel`** - Dispatches commands: writes the ERT command packet into a pooled
  exec buffer, submits it (one EXEC_CMD ioctl) and waits for completion.
  Takes `shim_xdna::device&` and `shim_xdna::hw_ctx&` in constructor.
  `dispatch_elf` runs a patched ELF instruction buffer (`FusedOperator`); `dispatch_elf_async`
  returns at once (several may be pending), then `dispatch_poll` (no syscall) /
  `dispatch_wait`. The caller keeps a pending dispatch's buffers alive (the driver does not;
  the Python binding holds references until the wait).
- **`turn`** - The NPU's turn between processes (`artlite/turn.h`): a process holds it while any of its commands is
  pending (a `Kernel`'s submit takes it, the wait that retires the command gives it back), so another process's commands
  never run between two of its commands; `turn::foreign()` counts the turns other processes took in between (Python:
  `artlite.overlay.npu_turn`, `_native.turn_foreign`). A switch to another process's hardware context loses what a
  design keeps on the array beyond its configuration: an overlay with code pages loads its page store again after one.
  Creating a hardware context loses it too, without a dispatch, so a creation takes the turn as well
  (`turn::NewContext`) and counts in the creating process's own `foreign()`; a process creates its contexts between its
  dispatches, never while one of them runs. A pipelined run of pieces (`Library.run`) lets a waiting process in between
  its pieces; while another process uses the NPU (`turn::peers()`: each process holds a slot byte of the file) it queues
  no piece ahead and a prefill's pieces are shorter (`prefill.chunks.PEER_PIECE_S`), so a waiter waits for one piece at
  most. `turn::waited()` counts the time a process waited for another's turn, and code that times the process's own work
  subtracts it (the drafts' planner, the pace calibration). A lock file every user's processes share
  (`/dev/shm/artlite-npu.lock`; Windows: the temp directory).

---

## Python API

### Low-level bindings (`artlite._native`)

Direct nanobind bindings to the C++ API:

```python
from artlite import _native as al
import numpy as np

dev = al.Device()
ctx = dev.create_context(np.fromfile("main.pdi", np.uint8))

# Instructions buffer
insts = np.fromfile("insts.bin", np.uint8)
ctrl = dev.alloc_insts_buffer(insts.nbytes)
ctrl.map()[:] = insts
ctrl.sync_to_device()

# Data buffers (zero-copy: .map() returns a numpy view)
buf_in = dev.alloc_host_buffer(N * 4)
buf_out = dev.alloc_host_buffer(N * 4)
buf_in.map().view(np.int32)[:] = np.arange(N, dtype=np.int32)
buf_in.sync_to_device()

kern = al.Kernel(dev, ctx)
kern.dispatch(ctrl, [buf_in, buf_out])
buf_out.sync_from_device()

result = buf_out.map().view(np.int32)
```

### High-level API (`artlite`)

Python AIE runtime compiler for just-in-time kernel compilation (HIP RTC style):

```python
import artlite

# Simple usage (auto-sync)
prog = SomeOperator(...).compile()
output = prog.run(input_array)  # numpy arrays in and out (bf16: ml_dtypes.bfloat16)

# Pipeline usage (explicit sync, tensor reuse)
dev = artlite.Device()
op_a = OpA(...).compile(device=dev)
op_b = OpB(...).compile(device=dev)

x = artlite.from_numpy(x_np, dev)
tmp = artlite.empty(x.shape, dtype=x.dtype, device=dev)
y = artlite.empty(x.shape, dtype=x.dtype, device=dev)

op_a.dispatch(x, tmp)  # no host sync
op_b.dispatch(tmp, y)  # tmp stays on device
result = y.numpy()  # one sync at the end
```

**Key classes**:
- **`Device`** - Shared NPU device context for tensor allocation and program dispatch
- **`Tensor`** - Device-resident tensor with explicit sync control
- **`Program`** - Compiled AIE program ready for dispatch

**Operators**, in layers (`src/artlite/`, then `src/models/`): the framework (``operators/``: ``base``, ``toolchain``,
``build``, ``design``, ``checks``, ``render_cache``, ``l1_layout``, `FusedOperator` in ``fused``, which links several
operators into one program and checks that the host initializes every buffer the program reads; ``kmath``, ``bfp16``;
the kernels' headers in ``include/``), and the runtime of the designs run by host-built transactions (``overlay.py``);
the subsystems the models share: the GGUF tile formats (``formats/``, one slot per format family: Q4_0, Q4_1, Q5_0,
Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, Q2_K, Q2_0, Q3_K, IQ1_S / IQ1_M, IQ2_XXS / IQ2_XS / IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL /
IQ4_XS, BFP16 for BF16 / F16 tensors), the GEMMs on the decode tiles (``gemm/``: GemmQ, GemmQd, their MAC loop), the
decode overlay (``decode/``: GEMV cores, the weight image, the KV record format, the attention core of Gemma and Llama,
the models' shared host side), the prefill's chunk programs, GEMM planner, norms and attention (``prefill/``), MoE
layers (``moe/``), the vision overlay (``vision/``: an image network per dispatch), the DiT overlay (``dit/``: a
diffusion transformer and its VAE decoder); then each model's own (``models/llama/``: weight image, decode design,
prefill; ``models/qwen35/``; ``models/gemma4/``; ``models/minicpmv/``; ``models/sd15/``).

Build-time checks (``operators/checks.py``, every compile): kernel stack depth vs
each core's ``stack_size``, kernel signatures vs the design's declarations, and a
warning for rounding kernels that do not set the rounding mode. Data layouts can be
tested without an NPU with the host DMA model ``tests/dma_model.py`` (``tests/gemm/test_dma.py``).

---

## Kernel compilation pipeline

Kernels are compiled at run time, as with NVRTC and HIPRTC, from sources generated for the task: each operator renders
C++ specialized for its shapes, data formats and place on the array, plus a design of the array's data movement.
oneDNN generates such kernels (brgemm, fused graph partitions) as machine code with xbyak; Artlite generates C++ and
lets Peano optimize it, steered by hints chosen per loop.

`ArtcOperator.compile()` (`src/artlite/operators/base.py`) builds two
artifacts that Artlite loads directly, cached per content hash in
`~/.cache/artlite/tc-<toolchain>/rtc_<hash>/` (`artlite-cache path` prints the directory):

- **PDI binary** (`main.pdi`) - the device image (the configuration's CDOs in a PDI)
- **NPU instructions** (`insts.bin`) - shim DMA programming (uint32 arrays)

They lie there compressed (`main.pdi.zst`), beside an archive of the compile's other files (`artlite-cache unpack`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/design/compilation-dark.svg">
  <img alt="An operator renders kernel.cc, which Peano compiles to kernel.o, and design.json; the array builder lowers the design and links the kernel into main.pdi and insts.bin, or a fused program's designs into one ELF" src="images/design/compilation.svg">
</picture>

1. `get_kernel_src()` renders `kernel.cc`: C++ from the Jinja2 templates, each name resolved to
   `<stem>_<name>_<hash of its code>`, `operators.h` as a precompiled header. Peano compiles it to `kernel.o`:
   `clang++ -O2 -std=c++20 --target=aie2p-none-unknown-elf`.
2. `get_design()` writes the design with `artlite.iron`, saved as `design.json`. While the kernel compiles, the array
   builder (`artlite.array`) lowers its FIFOs to locks, buffer descriptors and channels, routes the switches and writes
   the cores' control code (`cores.cc`, which Peano compiles). Then, with the sizes of the static data in `kernel.o`,
   it places the buffers, links each core's program and writes both artifacts.

`artlite.Program` loads them.

A fused program (`FusedOperator`, `Library`) builds its designs into one ELF the same way, its operators' kernels as
one `kernel.cc`: a section per operator, each definition once (a name is a hash of its code, so the same helper of two
operators, or of two configurations of one, is one function; a section lists what it shares with earlier ones). The
C++ test build (`tests/csrc/CMakeLists.txt`) builds its design with `tests/csrc/data/addone.py`.

The first run of a model compiles its designs, from seconds to a few minutes per model (Stable Diffusion's UNet
program: about 2 minutes); later runs load them from the cache (`ARTLITE_CACHE_DIR` moves it; its layout and
`artlite-cache`: [Installation](install.md#build-cache)). Uncached designs build in parallel, `ARTLITE_COMPILE_JOBS` at a
time (default: the CPU count, as many as the free memory holds; a model whose weights the free memory holds but not a
cold build beside them builds its designs before it packs them).

The map of the code: [Code map](code-map.md).

---

## Error handling

All errors are C++ exceptions inheriting from `artlite::Error` (`std::runtime_error`):

- `artlite::DispatchError` - command failures: `state` (the ert command
  state: ERROR 5, ABORT 6 = cancelled by a stall recovery, TIMEOUT 8 = stopped by the driver's
  hang detection) and on TIMEOUT `health`, the
  firmware's report (`txn_op_idx`: the last control-code operation it ran, `ctx_pc`, fatal
  error fields)

Low-level DRM errors from the `shim_xdna` layer are thrown as `std::system_error` (with the
errno) with descriptive messages.

In Python, these map to `artlite.Error` and `artlite.DispatchError`
(attributes `state`, `health`: a dict or None; a hang's array state: `dump`, the driver's dump of every
tile as uint32 words, or `registers`, rows of column, row, address and value, and `dump_note`, where it comes from or
why there is none). The runtimes of the overlays, fused ELFs and libraries add a note: the transaction's operations at
`txn_op_idx` and the last sync before them (a library: the item and operator that hold it; the code pages' prologue
gets a separate note); `0xFFFFFFFF` means the firmware reports no operation. Every runtime (`Program` too) adds the
array state's report (`artlite.coredump`; [Development: hangs](development.md#hangs-and-wrong-output)). `HwContext.status()`
queries the firmware through the management mailbox: use it after
a clean failure, never while a job may be hung (a mailbox timeout destroys the channel).

---

## Driver behaviour (amdxdna, AIE2P)

- A context runs at most 4 commands at a time; a 5th submit blocks until one completes. The
  driver writes a command's state before it signals its timeline point, so polling the state
  word is safe; it resets the state to NEW only when the job starts, so the runtime writes NEW
  before each submit. After any failure the driver overwrites the packet with 0xff (the health
  record on TIMEOUT): the runtime rewrites every packet word per dispatch.
- EXEC_CMD's argument BOs: xdna-driver's module ignores them (it neither pins them nor keeps them
  alive for the job); Linux's own driver looks up, pins and locks each one in the DRM file the
  command is submitted to. So the runtime lists each BO once, and a process opens one DRM file
  per device: every `Device` of an index shares it (`pdev::open`), as does XRT.
- DEV BOs (control code, PDIs) are ranges of the DRM file's device heap: heap BOs of 64 MB,
  contiguous in the NPU's and the CPU's addresses, added while a DEV BO does not fit, up to
  512 MB. The driver places each DEV BO at 32 KB and takes 128 KB per hardware context from the
  heap (`Device.heap_free` counts both). The runtime asks the driver only for what fits by that
  count and, for a DEV BO, has a hole in its map of the process's DEV BOs (the driver places one
  at the start of the smallest hole that holds it), making room first as below: the driver logs a
  DEV BO it cannot place as an error (`Failed to alloc dev bo memory, ret -28`), which then marks
  only a hole that a context's command buffers took, or that a finished job still held (Linux's
  driver frees a range at the job's cleanup). Linux's driver before 7.2 allows one heap BO: 64 MB per
  process (`Device.heap_fixed` once it refused one). There a prefill's instruction pieces
  (`fused.library.Pieces`: two per process) take what the heap has left but 8 MB instead of 24 MB
  each (only more dispatches), and a DEV BO, or a new context's command buffers, that does not fit
  makes the process give up what it can build again (`overlay.heap_spare`): the pieces between two programs, then the models' step
  transactions, the least recently used first (`overlay.Transactions`: a model's kinds of steps
  take up to ~250 MB; a decode step's buffer is released, its words kept on the host and copied
  into the stream buffer at each run, ~0.1 ms; another owner's is built again at its next use).
  A transaction that still finds no room keeps its words on the host and is copied into one
  stream buffer before each run (`overlay.Streamed`: MOSS-Image's DiT and VAE programs, 45 MB at
  1M pixels, 185 MB at 4M); `HeapFullError` once not even that buffer fits. On XRT (whose
  plugin places instruction buffers in the same heap, out of the process's sight) an instruction
  buffer is made at its allocation, so that one without room fails there and the same steps
  follow (`shim_xrt/bo.h`).
- Reading AIE tiles (`HwContext.read_aie_reg`: counter profiling, the paging probes) and a
  context's status are xdna-driver requests; Linux's driver serves neither (NotImplementedError).
- In PASID mode the NPU addresses BOs by user VA through MMU notifiers: a `munmap`,
  `mprotect` or `fork` of a BO range while a job runs blocks until the client is idle. Allocate
  BOs before dispatching, and don't free buffers or spawn processes during an async dispatch.
- The device runtime-suspends 5 s after the last job or ioctl, open contexts or not (the
  driver's default, `power/control` `auto`); a resume re-creates every context in the firmware,
  and its next command loads its configuration again. `FusedOperator` and `Program` create
  their context at the first dispatch. What a design keeps on the array beyond its configuration
  (a paged decode overlay's code pages) is gone after a suspend: an overlay's prologue writes it
  again before a dispatch that follows the device's last one by a second or more
  (`OverlayDevice.set_prologue`; without it the next step ends in `TIMEOUT (state 8)`).
- Hang detection is device-wide (a hang aborts every context's work: ABORT) and nothing can
  cancel a submitted command.

Measured and rejected:

- Weights in place in the file's page cache (no copy, 2 GB loaded in 70 ms instead of 430 ms): decode 0.6% slower.
- One hardware context for the prefill and decode ELFs: no gain. The ~1.8 ms of the first
  decode step after a prefill is the decode design's reconfiguration, not the context switch. (Overlay designs that
  alternate every few ms do share one: control packets reconfigure the array in 0.1 to 0.2 ms, `artlite.swap`.)
- Command chains, queues, fences: every dispatch depends on host results of the previous one;
  the driver rejects fences.
- CLFLUSHOPT instead of CLFLUSH: same speed on Zen 5 (~92 GB/s dirty, ~120 GB/s clean).
- Configuration as control packets over a control overlay (the ELF's `.ctrldata` patched like a
  data buffer): runs correctly on a small design, but the overlay takes shim MM2S channels the
  prefill operators use (it needs 3), and it streams the configuration on every dispatch where an
  unchanged PDI load is skipped. What works instead: a route of our own only while a library
  configuration loads
  (`fused.ctrlpkt`), the design's own ports written after it.
- The decode overlay's transactions as ELF commands on the prefill library's context:
  no PDI reload before them (the 2.2 ms after a prefill: the firmware reloads a context's PDI before a
  transaction command that follows another PDI load), the overlay set up by its expanded configuration
  instead. Rejected: a fresh context's first ELF command finds no configuration, and with another
  process's context in between the overlay's steps hung (nothing restores an ELF context's array).
