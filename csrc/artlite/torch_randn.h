#pragma once

#include <cstddef>
#include <cstdint>

namespace artlite {

/// torch.randn(n, generator=torch.Generator("cpu").manual_seed(seed)) as fp32 bit for bit (n >= 16): the
/// generator's mt19937 seeded with the seed's low 32 bits, n uniforms (x & (2^24 - 1)) 2^-24 of its draws, then
/// PyTorch's normal_fill: Box-Muller per 16 values (lane j's radius from 1 - u[j], its angle from u[j + 8]; cosines
/// into the first 8, sines into the last 8), and n % 16 != 0: the last 16 values again from 16 fresh uniforms. The
/// transform is normal_fill_16_AVX2, which every x86 build of torch dispatches (an AVX-512 CPU's too), with
/// avx_mathfun.h's log256_ps / sincos256_ps as GCC compiles them into it (its fused multiply-adds placed as PyTorch's
/// binaries have them: torch_randn.cpp).
void torch_randn(uint64_t seed, float* out, size_t n);

}  // namespace artlite
