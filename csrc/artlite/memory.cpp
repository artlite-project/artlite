#include "artlite/memory.h"
#include "platform.h"

#include <emmintrin.h>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include <atomic>
#include <cerrno>
#include <exception>
#include <system_error>
#include <thread>
#include <vector>

namespace artlite::memory {

void flush_lines(const void* p, size_t len) {
  if (!len) return;
  constexpr uintptr_t line = 64;
  uintptr_t cur = reinterpret_cast<uintptr_t>(p) & ~(line - 1);
  const uintptr_t end = reinterpret_cast<uintptr_t>(p) + len;
  _mm_mfence();
  for (; cur < end; cur += line) _mm_clflush(reinterpret_cast<const void*>(cur));
  _mm_mfence();
}

void flush_line_offsets(const void* base, const int64_t* offsets, size_t count) {
  _mm_mfence();
  for (size_t i = 0; i < count; i++) _mm_clflush(static_cast<const char*>(base) + offsets[i]);
  _mm_mfence();
}

namespace {

constexpr size_t kPage = 4096;

void fault_in_piece(char* p, size_t n) {
#ifndef _WIN32
  if (!::madvise(p, n, MADV_POPULATE_WRITE)) return;
#endif
  for (size_t o = 0; o < n; o += kPage) p[o] = 0;  // (Windows, Linux before 5.14)
}

// fn(piece) over the ranges in pieces of 8 MB, by up to 8 threads (one per 32 MB of them).
template <typename Fn>
void in_pieces(std::span<const std::span<char>> ranges, Fn fn) {
  constexpr size_t kPiece = size_t(8) << 20;
  std::vector<std::span<char>> pieces;
  size_t total = 0;
  for (const std::span<char>& r : ranges) {
    total += r.size();
    for (size_t a = 0; a < r.size(); a += kPiece) pieces.push_back(r.subspan(a, std::min(kPiece, r.size() - a)));
  }
  const unsigned threads = static_cast<unsigned>(std::clamp<size_t>(total / (size_t(32) << 20), 1, 8));
  std::atomic<size_t> next{0};
  std::vector<std::exception_ptr> errors(threads);
  auto work = [&](unsigned t) {
    try {
      for (size_t i; (i = next.fetch_add(1)) < pieces.size();) fn(pieces[i]);
    } catch (...) {
      errors[t] = std::current_exception();
    }
  };
  std::vector<std::thread> pool;
  try {
    for (unsigned t = 1; t < threads; t++) pool.emplace_back(platform::unpinned(work), t);
  } catch (const std::system_error&) {  // (at a limit on threads: those started and this one take all the pieces)
  }
  work(0);
  for (auto& th : pool) th.join();
  for (auto& e : errors)
    if (e) std::rethrow_exception(e);
}

}  // namespace

void fault_in(std::span<const std::span<char>> ranges) {
  in_pieces(ranges, [](std::span<char> p) { fault_in_piece(p.data(), p.size()); });
}

void fault_in(void* mem, size_t n) {
  const std::span<char> range(static_cast<char*>(mem), n);
  fault_in({&range, 1});
}

void flush_pinned(void* mem, size_t n) {
  const std::span<char> range(static_cast<char*>(mem), n);
  in_pieces({&range, 1}, [](std::span<char> p) { flush_lines(p.data(), p.size()); });
}

#ifndef _WIN32
int advise_pinned(void* mem, size_t n, bool small_pages) {
  ::madvise(mem, n, small_pages ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);  // (no THP: 4 KB pages)
  return ::madvise(mem, n, MADV_DONTFORK) ? errno : 0;
}
#endif

}  // namespace artlite::memory
