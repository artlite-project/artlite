# The GEMM papers

The two GEMM papers cited: [ATB] "Can Asymmetric Tile Buffering Be Beneficial?" (BFP16 GEMM on XDNA2: microkernel and
tiling model) and [GEMM-gen] "Striking the Balance: GEMM Performance Optimization Across Generations of Ryzen AI
NPUs" (GEMM design and evaluation on XDNA / XDNA2).

## L1 capacity and tiling

- In a GEMM, each output tile is fully accumulated in L1 before write-back, because memory tiles have no accumulators.
  [ATB]
- Arithmetic intensity favours a small `T_K` and a large asymmetry ratio `rho`; compute efficiency favours a large
  `T_K` and a small `rho`. [ATB]
- Asymmetric tile buffering: keep the buffered `M` dimension of A (`T_MA`) smaller than the C tile (`T_MC`), with
  `rho = T_MC / T_MA`. ATB's whole-array L1 constraint is `2a/rho*T_MC*T_K + 2b*T_K*T_N + c*T_MC*T_N <= 63 KB`. [ATB]
- Whole-array tiling for NPU2 (4 rows, 8 columns): `T^L2_M = 4*T^L1_MC`, `T^L2_N = 8*T^L1_N`, `T^L2_K = T^L1_K`.
  [ATB]
- GEMM mapping is output-stationary: the C tile stays in L1 for the whole K reduction while A and B stream in. A single
  L1 C buffer with double-buffered A / B frees L1 for a larger `m_ct x k_ct x n_ct`, which is up to ~18% faster on XDNA2
  than a double-buffered C. [GEMM-gen]
- On XDNA2, store B column-major when possible: A and B then both traverse `k_mt` contiguous bytes, which gives ~19%
  higher int8-int8 throughput, ~25% higher int8-int16 and ~8.7% higher bf16-bf16 than row-major B, with less
  variability. [GEMM-gen]

## Performance reference points

- Whole-array BFP16-BF16 mixed GEMM on Strix Point: up to 24.6 TFLOPS with the `128x64x128` asymmetric tile. [ATB]
- Single-core balanced kernels on XDNA2: bf16-bf16 `112x48x96` (137.2 MACs per cycle, 60 KB L1, 61% L2), int8-int8
  `144x72x144` (343 MACs per cycle). XDNA2 `k_mt`: int8-int8 432, int8-int32 384, bf16-bf16 384. [GEMM-gen]
- Whole-array GEMM peak TOPS on XDNA2 (column-major B): int8-int8 38.05, int8-int16 31.52, int8-int32 25.31,
  bf16-bf16 14.71. [GEMM-gen]
- A full xclbin reconfiguration costs ~4.9 ms on XDNA2, about as much as a 4K GEMM; overlapping reconfiguration with
  DMA gains ~28% on int8-int16 in GEMM-gen's design. [GEMM-gen]
