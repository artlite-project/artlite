---
name: iron-porting
description: Port an IRON operator (XRT / xclbin, several files - op.py, design.py, aie_kernels/*.cc) to an Artlite RTC operator (one ArtcOperator file - Jinja kernel source, artlite.iron design, arg spec - plus its test). Use when porting or re-implementing an operator from IRON or an mlir-aie example, or when writing a new standalone Artlite operator modelled on one.
---

# Porting an IRON operator to Artlite

| | IRON | Artlite |
|---|---|---|
| files | `iron/operators/<name>/` in IRON: `op.py`, `design.py`, `reference.py`, `test.py` | one file in the package of what it serves (`src/artlite/<subsystem>/` or `src/models/<model>/`) + `tests/<package>/test_<module>.py` |
| base classes | `MLIROperator`, `ChanneledUnaryOperator`, `BinaryElementwiseOperator` | `ArtcOperator` |
| kernel | a C++ file in `aie_kernels/{aie2,aie2p,generic}/` | `get_kernel_src()`: a Jinja template rendered per shape (one `str`) |
| design | `design.py` via `PythonGeneratedMLIRArtifact` | `get_design()`, `artlite.iron` (names follow IRON's) |
| build | `XclbinArtifact`, `KernelObjectArtifact`, `SourceArtifact` | `compile()`: Peano `kernel.cc` -> `kernel.o`, `artlite.array` -> PDI + insts (a single operator) or one ELF (fused operators, libraries) |
| runtime | XRT via `aie.utils.NPUKernel` | artlite (`Device`, `Program`, buffers) |

`docs/development.md` "Operators" defines the contract (rendering and building, the shared helpers, tests without
compile plumbing, exports). Never import IRON components; use only `artlite.iron`, the kernel headers of `artlite/include/` and the
artlite runtime.

## 1. The operator class

```python
from ml_dtypes import bfloat16

from ..array.model import Module
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.design import COLS


class MyOperator(ArtcOperator):
    def __init__(self, *, size: int, tile_size: int, num_columns: int = 1):
        # IRON's __post_init__ validation goes here, before super().__init__()
        assert 1 <= num_columns <= COLS, f"num_columns must be 1-{COLS}"
        assert size % (tile_size * num_columns) == 0, "size must be divisible by tile_size * num_columns"
        self.size, self.tile_size, self.num_columns = size, tile_size, num_columns
        super().__init__()

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.size,), bfloat16), ArgSpec("out", (self.size,), bfloat16)]

    def get_kernel_src(self) -> str:
        return _KERNEL.render(name=self.kernel_name, ts=self.tile_size)

    def get_design(self) -> Module:
        from ..iron import Kernel, ObjectFifo, Program, Runtime, Worker
        from ..iron.device import Tile
        ...
        return Program(rt, workers).resolve_program()
```

A standalone 1-D elementwise operator is a test harness, not an Artlite operator. Subclass `StreamOperator` in
`tests/operators/elementwise.py`, which provides validation, the arg spec and the whole design; the subclass supplies
only `kernel_name` and `get_kernel_src()` (examples: `SiluOperator`, `GeluOperator`; with two inputs, `AddOperator` in
`tests/operators/test_fused.py`).

## 2. The kernel

Write the kernel as a template file next to the operator's module (`my_op.cc.jinja` for `my_op.py`). Build it from
the headers in `artlite/include/` (namespace `al`: vectors and accumulators, `inv_rms`, bfp16 panels, lane shuffles) and the
math functions in `kmath/` (available as `km` in every template: exp2, recip, SiLU and GELU per contract; write
`{% set e = km.exp2(32) %}{{ e.src }}`, then call `{{ e }}(x)`). Most of IRON's and mlir-aie's kernels are
written against AMD's `aie_api` (`aie::` types), which Artlite does not have: port their loops to `al` and turn their
runtime sizes into template parameters. Rendering shapes, trip counts and strides as constants lets Peano fold, unroll
and pipeline the loops (zero-overhead loops with no runtime trip counts); use `constexpr` for derived values.

```cpp
{# my_op.cc.jinja #}
{% set gelu = km.act(km.GELU) %}
{{ gelu.src }}
extern "C"
void {{ p }}_gelu(bfloat16 *__restrict input, bfloat16 *__restrict output)
{
    {{ gelu }}<{{ ts }}>(input, output);  // (two pipelined passes over a constant count)
}
```

```python
from ..operators.kernel_source import kernel_prefix
from ..operators.templating import load

_KERNEL = load("artlite/<subsystem>/my_op.cc.jinja")  # StrictUndefined: a misspelled variable is an error, not ""
```

- `operators.h` (and with it every `al` header) is prepended to every kernel, so write no includes.
- Every namespace-scope name, helpers included, is `{{ p }}_<name>` with `p = kernel_prefix("<stem>")` (a class
  attribute; the stem names the operator in `kernel.cc`), and the design declares the kernels under the same names
  (`Kernel(f"{self.p}_gelu", ...)`). The build names each definition by its code, so a fused ELF or library
  (one translation unit) holds identical code only once and never mixes up two configurations (AGENTS.md "Rules").
- The speed rules (512-bit vectors, bank qualifiers, `__restrict` parameters, no division or branches in loop bodies)
  are in aie-kernel-loops section 2.
- IRON's and mlir-aie's kernels annotate their loops for AMD's Vitis compiler (`chess_prepare_for_pipelining`,
  `chess_loop_range`, `chess_flatten_loop`, `chess_unroll_loop`). Peano defines these as empty macros, so a copied
  loop loses them without an error. Write the `AIE_*` macros of aie-kernel-loops `reference/loop-hints.md` instead
  (`AIE_LOOP_RANGE`, `AIE_LOOP_UNROLL_FULL`, `AIE_LOOP_UNROLL(N)`).

## 3. The design

- Copy the ObjectFifo, Worker, Kernel and Runtime logic from IRON's `design.py` into `artlite.iron`:

| IRON | `artlite.iron` |
|---|---|
| `aie.iron`: `Program`, `Worker`, `ObjectFifo`, `Runtime`, `Flow`, `TileDma`, `Buffer`, `Lock`, `PacketFlow`, `ScratchpadParameter` | the same names |
| `aie.iron.controlflow.range_` | `controlflow`: `range_`, `forever_`, `if_` / `else_` |
| `aie.helpers.taplib.TensorAccessPattern` | `taplib.TensorAccessPattern` |
| `np.ndarray[(n,), np.dtype[t]]` | `types.array((n,), t)` |
| `Kernel(name, "kernel.o", types)` | `Kernel(name, types)`: every core links the one `kernel.o` |
| `Program(NPU2(), rt)` and a placer | `Program(rt, workers)`; the design places everything: `Worker(tile=Tile(c, r))`, `forward` / `split` / `join(tile=)`, the runtime's ends `prod` / `cons(tile=Tile(c, 0))` |
| the runtime sequence, its `fill` / `drain` | `Runtime(seq_fn, [array types, FIFO ends])`; in `seq_fn` `end.fill(buf, tap, group=)` / `end.drain(.., wait=True)`, `TaskGroup().finish()` |

- A core function runs once, when the design is built: a Python `for` over `range()` unrolls; a loop of the core is
  `range_()` (its variable is an i32 a body computes with), and a Python `if` or `==` on a core's value raises (`if_`,
  `arith`). A `Worker` runs its function for ever (`while_true=False`: once; aie-kernel-perf-optimization
  `reference/program-memory.md`). Kernels take buffers and `np.int32` scalars.
- Not there: `aie.iron.kernels` / external objects, cascade, a placer, npu1 devices (Artlite targets AIE2P only),
  out-of-order DMA, compression, event tracing, runtime writes beyond `registers` (`npu_write32`, `npu_maskwrite32`,
  `npu_maskpoll`, `npu_sync`). What the builder (`artlite.array`) cannot lower raises `NotImplementedError`.
- Shared design pieces (`COLS`, `ROWS`, `linear_tap`, `stream_walk`, `steps`, `ceildiv_i32`, `packet_flow`) live in
  `operators/design.py`. Copy the `TensorAccessPattern`s of a multi-column distribution.

```python
matvec = Kernel(f"my_op_matvec_bf16_{params}", [np.int32, np.int32, L1_A_ty, L1_B_ty, np.int32])
silu_mul = Kernel(f"my_op_silu_mul_bf16_{params}", [L1_C_ty, np.int32])
```

- AIE2P has hardware `vtanh` / `vexp2` and the gather LUTs of `kmath/` (`km.act`), so drop IRON's `lut_based_ops.o`.

## 4. The test

```python
import pytest
import torch

from artlite.operators import MyOperator
from ..common import to_numpy
from ..numerics import verify_close


@pytest.mark.parametrize("size,tile_size", [(1024, 256), (2048, 512)])
def test_my_op(size: int, tile_size: int):
    op = MyOperator(size=size, tile_size=tile_size).compile()
    x = torch.randn(size, dtype=torch.bfloat16)
    verify_close(op.run(to_numpy(x)), reference(x), rel_tol=0.04, abs_tol=1e-6)
```

- The runtime takes and returns numpy arrays (bf16 as `ml_dtypes.bfloat16`); convert to and from a torch reference
  with `to_numpy` / `to_torch` from `tests/common.py`.
- Parametrize over the sizes and tile sizes that IRON tests, edge cases included. Use `torch.equal` for bit-identical
  results and `verify_close` from `tests/numerics.py` for floating point. Keep the test body before `compile()` cheap:
  the planning pass runs it up to the first use of the NPU.

## Patterns

- **Elementwise** (GELU, SiLU, add, mul): fuse it, using the activations of `kmath/`, into the kernel that produces
  or consumes the data (GemmQ / GemmQd's gate/up epilogue, the decode overlay's `F_PLI` epilogue). Test accuracy over
  the bf16 domain with a `StreamOperator` harness (`tests/operators/elementwise.py`).
- **GEMV / GEMM** on the GGUF tile formats (`formats/`, one slot per format): the decode overlay's GEMV kernels
  (`decode/gemv.py`, with the harness `MmvOperator` in `tests/decode/mmv.py`) and the prefill GEMMs `GemmQOperator` /
  `GemmQdOperator` (MAC loop in `gemm/mac.py`).
- **Several operators in one dispatch**: `FusedOperator` (a runlist in one ELF) or `fused.Library` (programs assembled
  on the host), both in `operators/fused/`.

## Constraints

- `num_columns` is 1-8; a shim tile has 2 MM2S + 2 S2MM channels.
- Use 32 bf16 lanes (512 bits) per vector op; choose other widths only after checking the loop's II (the
  **measure-ii** skill).
- Elementwise tile sizes are multiples of 32; operators may add further constraints.
- Toolchain: Peano's `clang++` is `artlite.operators.toolchain.clangpp()` (target `aie2p-none-unknown-elf`).
  `ArtcOperator.compile` / `FusedOperator` build with `operators.build`: the kernels, then the array builder
  (`artlite.array`), which compiles the cores' control code (`cores.cc`), links one program per distinct core
  (`cores/<program>.{ld,elf}`, `cores.json`) and writes `main.pdi` + `insts.bin` or the ELF. `artlite-cache unpack
  BUILD` shows a build's files (`design.json`: the design).
