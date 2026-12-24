#pragma once

// The host memory operations both shims and the packers share: cache-line write-back for the device, fresh memory
// made ready for DMA, copies into DRAM.

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "artlite/platform.h"

namespace artlite::memory {

/// Write back and invalidate the cache lines of [p, p + len). CLFLUSH is not ordered against younger loads: without
/// the fences a read right after a device->host sync can still hit the stale line (the kernel's clflush_cache_range
/// fences the same way). CLFLUSHOPT is no faster on Zen 5.
void flush_lines(const void* p, size_t len);

/// The same for the 64-byte lines at the byte offsets ``offsets[0 .. count)`` of ``base``.
void flush_line_offsets(const void* base, const int64_t* offsets, size_t count);

/// Fresh memory [mem, mem + n) (anonymous or just committed) faulted in, zeroed, by several threads (up to 8, a thread
/// per 256 MB): the driver's pin would fault the pages in one thread (Linux, 16 GB: ~1.7 s; this: ~0.3 s). In pieces of
/// 32 MB: a populate holds mmap_lock, which other threads' mmap / brk wait for.
void fault_in(void* mem, size_t n);

/// ``flush_lines`` by as many threads, for memory the driver has just pinned: the NPU must not read the DRAM under the
/// zeroing's dirty lines, nor may they land later over what it wrote. Only after the pin: until then the kernel moves
/// pages (compaction on a full or fragmented machine), and the lines of a moved page's copy are dirty again.
void flush_pinned(const void* mem, size_t n);

#ifndef _WIN32
/// Advice for memory the driver pins: 2 MB pages where the kernel has them (fewer page walks for the IOMMU and the
/// CPU), no copy of it in a forked child (pinned pages must not turn copy-on-write). The errno of a refused
/// MADV_DONTFORK, else 0.
int advise_pinned(void* mem, size_t n);
#endif

/// len (1 .. 63) bytes inside one 64-byte line, through a masked store and CLFLUSH: the line's other bytes may be
/// another thread's, so it is not merged and written whole.
ARTLITE_STREAM_FN inline void stream_part(uint8_t* dst, const uint8_t* src, size_t len) {
  const __mmask64 m = ~0ull >> (64 - len);
  _mm512_mask_storeu_epi8(dst, m, _mm512_maskz_loadu_epi8(m, src));
  _mm_clflush(dst);
}

/// dst gets the n bytes of src in DRAM, where the device reads them (no flush needed after it): its whole 64-byte lines
/// through MOVDIR64B, the partial ones at the ends through ``stream_part``. A direct store first writes back and
/// invalidates a destination line the CPU caches. A non-temporal store does not: on Zen 5 it stays in the cache, and
/// lines of a destination get cached while it is written (an item's first line; the prefetchers, most likely), so the
/// NPU read single lines of an image's old contents. No fence: the caller issues ``_mm_sfence`` after its last copy,
/// before the device may read dst.
ARTLITE_STREAM_FN inline void stream_copy(void* dst_, const void* src_, size_t n) {
  auto* dst = static_cast<uint8_t*>(dst_);
  auto* src = static_cast<const uint8_t*>(src_);
  const size_t head = std::min(n, (64 - reinterpret_cast<uintptr_t>(dst) % 64) % 64);
  if (head) stream_part(dst, src, head);
  size_t i = head;
  for (; i + 64 <= n; i += 64) _movdir64b(dst + i, src + i);
  if (i < n) stream_part(dst + i, src + i, n - i);
}

}  // namespace artlite::memory
