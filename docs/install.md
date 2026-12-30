# Installation

## Hardware

An AMD processor with an XDNA 2 NPU, whose AI Engine array is AIE2P: Strix Point and Krackan Point (Ryzen AI 300),
Strix Halo (Ryzen AI Max). Artlite is developed and measured on a Ryzen AI Max+ 395. The XDNA 1 NPUs of Phoenix and
Hawk Point (AIE2) are not supported: Artlite's kernels and designs are written for AIE2P only.

The NPU reads the weights from system memory, so a model needs about its file's size of RAM plus its KV cache
(Qwen3.6 27B Q4_K_M: 16 GB of weights). A load needs no more than the model then keeps: the weights are converted
from the file a window at a time, and the tools' load line ends with both figures ("19.4 GB of RAM, 19.6 at most").

## Software (Linux)

| | |
|---|---|
| Linux with the `amdxdna` driver | AMD's [xdna-driver](https://github.com/amd/xdna-driver) builds the driver module and installs the NPU firmware; Artlite is developed with it. Linux has its own `amdxdna` since 6.14, with the same ioctls (tested with Linux 7.2, and with Linux 7.0's driver: before 7.2 it gives a process one 64 MB device heap, where Artlite runs a prompt's control code in smaller pieces and streams an image model's dispatches through one buffer) |
| access to `/dev/accel/accel0` | the device node belongs to the `render` group: `sudo usermod -aG render $USER`, then log in again |
| the locked-memory limit unlimited | the driver pins the NPU's buffers (a model's weights: GBs) within `ulimit -l`, which is 8 MB on many distributions: below |
| libdrm | the runtime's build links it (`pkg-config libdrm`; the package `libdrm-dev`, on Fedora `libdrm-devel`) |
| CMake 3.20 or newer, a C++23 compiler that knows Zen 5 (`-march=znver5`: GCC 14+, Clang 19+) | the runtime and its Python bindings |
| Python 3.12 to 3.14 (the toolchain wheels' versions), [uv](https://docs.astral.sh/uv/) | uv downloads this Python and installs everything else into a venv |
| FFmpeg (optional) | videos in prompts ([LFM3-VL, LFM3-Omni](models/lfm3.md#videos)): `ffmpeg` and `ffprobe` on PATH read their frames and soundtrack, with llama.cpp's commands (llama.cpp's video input needs them too); without them a video is an error that names them |

`uv sync` installs the AIE toolchains (mlir-aie, Peano) into the venv; XRT and Vitis are not needed. llguidance
(structured output) comes as a wheel for Linux and Windows: no Rust toolchain.

If `ulimit -l` prints a number, not `unlimited`, raise the limit (Artlite raises its soft limit up to the hard limit,
which only root can raise), then log in again:

```bash
printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-memlock.conf
```

A shell or tmux server started before keeps the old limit. A systemd service (such as `artlite-server`) sets a separate
limit: put `LimitMEMLOCK=infinity` in its unit.

Optional: the driver's `turbo` power mode turns the array's clock gating off: the clock keeps running between
dispatches (more power). Only root can set it, and Artlite keeps the driver's `default`; where XRT is installed,
`sudo xrt-smi configure --pmode turbo` sets it until the next reboot. On Strix Halo it made Llama 3.2 1B Q4_K_M's
decode 0.5% faster and its prefill 0.25% faster (each dispatch ~5 us shorter, ~15 us for a full ELF).

## Build (Linux)

```bash
git clone https://github.com/artlite-project/artlite && cd artlite
uv venv --managed-python && source .venv/bin/activate   # activate it in every shell
uv sync --no-dev                            # Artlite (scikit-build-core builds csrc/ in build/) and what it runs on
```

`--managed-python` takes a Python that uv downloads. The distribution's works too where it is 3.12 to 3.14 and its
headers are installed (`python3-dev`, on Fedora `python3-devel`).

After a `git pull`, run `uv sync --no-dev` again: a commit may pin other toolchain wheels, and uv rebuilds the native
module when `csrc/` changed. `artlite-cli`, `artlite-server`, `artlite-bench`, `artlite-probe` and the tests warn when
the venv's `mlir_aie` or `llvm_aie` is not the version `pyproject.toml` pins; the tools warn, and the tests do not
start, when the native module is not built from the checkout's `csrc/` (a build records the hash of its sources).

### Development

`uv sync` without `--no-dev` also installs the `dev` group: pytest, ruff, ty, the API clients the server's tests use,
torch (CPU: the tests' references) and the build's own tools, for the rebuild after changing `csrc/` or after adding or
moving Python modules:

```bash
uv sync
uv pip install --no-build-isolation --no-deps -ve .   # the rebuild
```

- `--no-deps`: without it uv reinstalls `llvm_aie` every time (its wheel's tags make uv take it for outdated). The
  cached designs survive a reinstall: the cache is keyed by the wheels' contents ([Build cache](#build-cache)).
- `--no-build-isolation`: builds against the venv's nanobind, so its headers stay for IDEs (an isolated build
  removes them afterwards).

### NixOS

The checkout's `flake.nix` is a shell with CMake, pkg-config, libdrm and uv; in it the build is the one above:

```bash
git clone https://github.com/artlite-project/artlite && cd artlite
nix develop                                 # in the checkout, in every shell
uv venv --managed-python && source .venv/bin/activate
uv sync --no-dev
```

The Python that uv installs and the toolchain wheels' programs (Peano's `clang`, `aie-opt`) are built for other
distributions: NixOS runs them through nix-ld, `programs.nix-ld.enable = true;` in the system's configuration. The
device's group and the locked-memory limit are set there too: `users.users.<name>.extraGroups = [ "render" ];`,
`security.pam.loginLimits = [ { domain = "*"; type = "-"; item = "memlock"; value = "unlimited"; } ];`.

## Windows

Artlite runs on Windows 11 through XRT instead of the driver's ioctls (the XRT backend, `csrc/shim_xrt/`). What
differs from Linux:

| | |
|---|---|
| NPU driver | the Ryzen AI driver 32.0.203.304 or newer (Task Manager > Performance > NPU shows it) |
| XRT | its headers, `xrt_coreutil.lib` and `aiebu-asm.exe` in one directory (usually `C:\Xilinx\XRT`): an XRT 2.21 build or SDK, version 2.21 or newer (`xrt_windows_sdk.zip` of [XRT's release 2.21.75](https://github.com/Xilinx/XRT/releases/tag/2.21.75) holds them in `xrt_sdk\xrt`) |
| C++ compiler | MSVC 2022 (Build Tools, "Desktop development with C++"), C++23 (`/std:c++latest`) |
| CMake, Python, uv | as above |

The build finds XRT through `XILINX_XRT`, and the module it builds remembers that directory for `aiebu-asm` (aiecc
packs fused ELFs with it; mlir-aie's Windows wheels lack it). Set `XILINX_XRT` for the build only: while it is set,
XRT looks for its driver library there, and every run fails with `No such library '...\xrt_core.dll'`.

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # once: PowerShell then runs the venv's activate script
git clone https://github.com/artlite-project/artlite; cd artlite
uv venv --managed-python; .venv\Scripts\activate
$env:XILINX_XRT = "C:\Xilinx\XRT"   # XRT's directory, usually this one
uv sync --no-dev
Remove-Item Env:XILINX_XRT
```

The documentation's other commands are written for bash. In PowerShell, put a command that continues after a `\` on one
line, write `$HOME` for `~`, and call `curl.exe`, from PowerShell 7.3 or newer: Windows PowerShell 5.1 drops the quotes
inside a request's JSON.

- Power mode: `artlite-cli` and `artlite-server` raise the NPU's power mode from `default` to `performance` at their
  start (`xrt-smi configure --pmode performance`, as FastFlowLM does), and keep any other mode set by hand;
  `artlite-bench` measures the mode that is set. On a Strix Point laptop (driver 32.0.20102.3930) `default` and
  `performance` ran the array at its top clock alike; `turbo` cut the dispatch round trip from 94 to 58 us;
  `balanced` runs the array at 1267 MHz, `powersaver` at 800 (`artlite-probe`).
- A hardware context opens from an xclbin that the runtime builds around the program's PDI in memory (aiecc's
  sections): programs are built as on Linux.
- A fused ELF's control program (fused operators, the prefill's library programs) runs as a transaction of the
  context's kernel: its addresses are resolved on the host as on Linux, PDI loads included, and its DDR patches become
  no-ops (the firmware would take their addresses from the command's buffers).
- The NPU reaches only the data buffers a command lists, at most 5. A program of more buffers lists the XRT buffers
  ("regions") they lie in. Buffers allocated together are one region of exactly their size: a model's buffers on its
  overlay with its prefill's, a drafter's, a fused operator's (`Device.alloc_host_buffers`), so a model costs a command
  a region for its weights and one for the rest, whatever their sizes and the context length. A buffer allocated alone
  shares a 1 GB region of the process when it is under 256 MB (pinned whole, used or not); from 256 MB on, it gets a
  separate region. A command also lists the process's other regions while it has room: when a model's context and its
  drafter's context each listed only their own buffers, the model's steps ran a third slower on Windows (Krackan Point,
  Qwen3.8 27B with DFlash2 and 131072 positions). Instruction buffers (control code, PDIs, the scratchpad) need not be
  listed.
- A data buffer's region is one XRT buffer of the device, at one device address in every context, made once a
  context exists in the process (XRT's rule): a program opens its context before it resolves addresses. An instruction
  buffer is made at its allocation, in the newest context (every context has the same memory groups), or at its first
  use where the process has no context yet. Where XRT has no room for one (on Linux XRT places them in the driver's
  device heap: 64 MB before Linux 7.2), the process gives up the programs it kept to run again, the least recently
  used first, and a program that still does not fit runs from one shared buffer, as on the default backend
  ([MOSS-Image](models/moss-image.md)'s at 1M pixels and more).
- Windows' own services hold hardware contexts on all of the NPU's columns (WorkloadsSessionHost.exe, in
  `xrt-smi examine -r aie-partitions`) and run between Artlite's dispatches, which loses the state an overlay keeps on
  the array (its code pages). Its prologue therefore reloads that state before each of its dispatches, queued right
  ahead of the dispatch (~1 ms each on Krackan Point); on Linux it runs only after another context or an idle gap.
- Not available: the profiler's register reads (counters; traces work) and `Device.clocks()`, `busy_ns()`
  (they return 0).
- The planning step of the tests and `python -m artlite.precompile` work as on Linux.

### The XRT backend on Linux

Where XRT (2.21 or newer) and its NPU plugin (xdna-driver's `libxrt_driver_xdna`) are installed, the Linux build also
makes the XRT backend, `artlite._native_xrt` (`-DARTLITE_XRT=OFF` skips it). `ARTLITE_BACKEND=xrt` selects it for a
process: the tests and the tools then run Windows' code path on Linux, but for the register reads above. Prefill is a
few percent slower there than on the default backend: the firmware runs a control program slower as a transaction
than as an ELF.

## Models directory

`-m` takes a model file or directory, or a path relative to the models directory: `ARTLITE_MODELS_DIR`, by default
`~/.artlite/models`. Inside it, models follow Hugging Face's names, `<account>/<repository>/<file>`:

```bash
uvx --from huggingface_hub hf download lmstudio-community/Llama-3.2-1B-Instruct-GGUF \
    Llama-3.2-1B-Instruct-Q4_K_M.gguf --local-dir ~/.artlite/models/lmstudio-community/Llama-3.2-1B-Instruct-GGUF
artlite-cli -m lmstudio-community/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf -p "Hello"
```

Which files run: [Models](models/README.md).

## Build cache

The first run of a model compiles its NPU designs into the build cache, `~/.cache/artlite` (`ARTLITE_CACHE_DIR` moves
it); later runs load them. Stable Diffusion's UNet and VAE decoder and the vision encoders (MiniCPM-V's, Qwen3-VL's) also
keep their built dispatches there (a few MB per model, the latest build only). No weights are cached: every load converts
them from the model's files.

The cache holds a directory per toolchain, `tc-<id>/`, named by the contents of the installed llvm-aie and mlir-aie
wheels, and `common/` for what no toolchain builds (math tables, the server's model index and web UI, the prefill's
pace calibration). A design's build is keyed by its content only, so reinstalling the same wheels or moving the cache
keeps every build. A build directory holds the design's compressed outputs and, packed in one archive (`temps.tar.zst`),
every file of its compile: the kernels, the MLIR, the cores' ELFs and `build.log`. The largest, a prefill program's,
takes 5 MB. `artlite-cache unpack BUILD` restores the files; `ARTLITE_SAVE_TEMPS=1` keeps those of every design a
command uses plain and prints where they are.

When a build fails, its files stay for a week, and the error names their directory. `artlite-cache bundle BUILD` writes
the ones that repeat it (the log, the kernels, the design and the flags, your home directory in them as `~`) into a
`.tgz` to attach to an issue.

`artlite-cache` shows and cleans the cache:

| command | what it does |
|---|---|
| `artlite-cache` | each toolchain directory (wheel versions, size, last use) and what a cleaning would remove |
| `artlite-cache list [--kind K] [--sort size]` | one line per entry: last use, size, kind (`plain`: a build whose files are not packed), label (an ELF's or operator's name), path |
| `artlite-cache clean [-n]` | runs the automatic cleaning's rules now (below); `-n` only prints what would go |
| `artlite-cache clean --unused-for 2d` | also entries not used during the last two days (`30m`, `12h`, `1d`, `2w`) |
| `artlite-cache clean --superseded-for 2h` | superseded entries once unused for two hours |
| `artlite-cache clean --other-toolchains` | every toolchain directory except the current venv's |
| `artlite-cache clean --max-size 20G` | then the least recently used entries until the cache fits (never one used in the last hour) |
| `artlite-cache clean --all` | everything Artlite owns, the pace calibration and the server's model index included |
| `artlite-cache pack [--plain-for 0]` | packs the files of compiles that are plain for an hour (`0`: all) |
| `artlite-cache unpack BUILD` | restores the files of a build's compile and prints their directory (`BUILD`: a name such as `rtc_<key>`, or a path in its directory) |
| `artlite-cache bundle BUILD [-o FILE]` | a build's log, kernels, design and flags in a `.tgz`, for a report |
| `artlite-cache path` | the current toolchain's directory |

A process that used the cache cleans it when it exits, at most once an hour, in a separate low-priority process. It
removes superseded entries (an older version of a design that was built again since, after an Artlite update, an
edit or a new toolchain) once they have not been used for a day, failed builds after a week, and every entry not used
for 30 days, and packs compile files that are plain for an hour. `ARTLITE_CACHE_GC` changes the rules: `off`, or the
rules to replace (`superseded=4h,unused=2w,failed=1d,pack=off,size=30G`; `size` also removes the least recently used
entries while the cache is larger). `artlite-cache` shows the last automatic cleaning.

A cleaning removes only Artlite's own entries, so the cache may share its directory with other files. It touches only
directories named `tc-<id>` or `common` that hold Artlite's `CACHEDIR.TAG` (which also makes backup tools skip them),
and in them only the names of Artlite's entries. It never follows or removes a link, and it leaves an entry whose
build is running. `artlite-cache` opens no NPU context; only `--all`, `--unused-for 0` and `--other-toolchains`
(another venv's Artlite may be running) can remove designs a running process uses.

## Troubleshooting

| symptom | cause |
|---|---|
| no `/dev/accel/accel0` | the driver is not loaded: `sudo modprobe amdxdna`; `dmesg \| grep amdxdna` shows why (firmware not found, unsupported device) |
| `Permission denied` on `/dev/accel/accel0` | your user is not in the `render` group (above) |
| `Cannot allocate memory` / `Operation not permitted` from a user BO, "as ulimit -l is 8192 KB" | the locked-memory limit (above) |
| `artlite.DispatchError` with state `TIMEOUT` | the driver's hang detection stopped a command; its notes say where the firmware and the array's cores and DMA channels stopped (attach them to an issue; [Development: hangs](development.md#hangs-and-wrong-output)) |
| `Command failed` with "the build's files" in its notes | a design did not compile: a defect of Artlite or its toolchain; attach what the `artlite-cache bundle` command in the message writes to an issue ([Build cache](#build-cache)) |
| Strix Halo: the machine resets during NPU work while the iGPU is busy too (a browser, a video call, llama.cpp); the next boot's kernel log says `Previous system reset reason [0x08000800]: an uncorrected error caused a data fabric sync flood event` | an AMD bug in Strix Halo's data fabric under GPU and NPU load at once, not Artlite's ([ROCm/TheRock#8709](https://github.com/ROCm/TheRock/issues/8709)); holding FCLK avoided it in Artlite's tests, though not on every board ([below](#strix-halo-resets-under-npu-and-igpu-load)) |
| opening `/dev/accel/accel0` fails; `dmesg` says `SVA bind device failed` | the IOMMU is off (`amd_iommu=off` on the kernel command line, a common iGPU tuning tip): the NPU needs it. Remove the parameter; `iommu=pt` keeps the NPU working |
| `uv sync` stops with `Could NOT find Python (missing: Development.Module)` | the venv has a distribution's Python without its headers: `uv venv --clear --managed-python`, then `uv sync` again |
| `artlite-probe` says `host buffers: 4 KB pages` on Linux | transparent huge pages are off (`/sys/kernel/mm/transparent_hugepage/enabled` reads `[never]`): the NPU then translates a page per short DMA row, and its write rows run at a fifth of their rate. `madvise` (most distributions' default) or `always` gives Artlite's buffers 2 MB pages |

### Strix Halo: resets under NPU and iGPU load

As far as known only Strix Halo is affected: other machines can skip this. Before a reset the kernel log
(`journalctl -k`) usually has deferred errors: `[Hardware Error]: Deferred error, no action required.`, with
`MC28_STATUS` and `Syndrome: 0x000000005b000000`. In a stress test (an NPU prefill beside llama.cpp on the iGPU) the
errors and the resets stopped with the data fabric's clock (FCLK) held at its top level, 2000 MHz, and came back when
it was released. `scripts/fclk-hold` holds it:

```bash
sudo scripts/fclk-hold hold      # held within ~7 s
sudo scripts/fclk-hold status    # held or not, and the SMU firmware's (PMFW) version
sudo scripts/fclk-hold release   # back to the level the hold found (auto); refused while a process has the NPU open
```

It writes the SoC GPU's own controls (`manual` to its `power_dpm_force_performance_level`, the top level's index to
its `pp_dpm_fclk`) and leaves a discrete GPU or an eGPU alone. A reboot releases the hold; to hold it at every boot
and after every resume, install the script with its systemd unit:

```bash
sudo install -m 755 scripts/fclk-hold /usr/local/sbin/
sudo install -m 644 scripts/fclk-hold.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now fclk-hold.service
```

The NPU's own work runs FCLK at its top level, so the hold costs power when the NPU is idle: on the ROG Flow Z13
measured, an idle desktop drew ~2 W more with it (package power 9.9-11.5 W without the hold vs. 11.5-13.9 W with it, on
mains power).

On some other boards the hold was not enough ([ROCm/TheRock#8709](https://github.com/ROCm/TheRock/issues/8709)):
there the BIOS's "Eco Mode" disabled, or no NPU work while the iGPU computes, stopped the resets. AMD names a BIOS
with AGESA 1.0.0.2b as the fix, from a passing run with PMFW 100.9.0; boards with AGESA 1.0.0.2b and PMFW 100.7.0
(ROG Flow Z13 BIOS 314, Bosgame M5 BIOS 3.11) still reset on Linux. On Windows 11, AMD's driver 26.10.1 with a
1.0.0.2b BIOS stopped them on a ROG Flow Z13.
