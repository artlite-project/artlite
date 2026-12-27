// Reads of a model's files at scattered offsets and a mapping's page hints (file_reads.h).

#include "artlite/file_reads.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <mutex>
#include <semaphore>
#include <system_error>
#include <thread>

#include "artlite/error.h"
#include "artlite/platform.h"

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace artlite {

namespace {

constexpr size_t kPiece = size_t(1) << 20;  // (a read's pieces: an expert's tensor of 0.56 MB is one; a run of several
                                            // experts spreads over the threads)
constexpr size_t kRowItem = 256;            // (n-gram rows a thread reads at a time)

#ifdef _WIN32
using Native = HANDLE;
#else
using Native = int;
#endif

}  // namespace

struct FileReads::Impl {
  struct File {
    Native h;
    uint64_t size;
    bool direct;  // (opened past the file cache: its reads aligned)
#ifdef _WIN32
    const uint8_t* view;  // (of a buffered file, unless empty: what read_rows copies from)
#endif
  };

  struct Piece {
    const File* f;
    uint64_t offset;
    size_t bytes, need;
    uint8_t* dst;
    uint32_t group;
  };

  struct Thread {
    std::atomic<int> go{0};  // (0: idle, 1: wakeup pending, -1: stop)
    std::thread thread;
    explicit Thread(Impl& im)
        : thread([this, &im] {
            platform::start_cpus();
            for (;;) {
              go.wait(0, std::memory_order_acquire);
              const int state = go.exchange(0, std::memory_order_acq_rel);
              if (state < 0) return;
              if (state == 0) continue;  // (wakeup taken back before we woke)
              im.work();
              im.done_.release();
            }
          }) {}
  };

  std::vector<File> files;
  bool direct = true;  // (every file's reads past the file cache)

  // the threads: one run or stream at a time (run_m), waking only as many workers as the run has extra pieces
  std::mutex run_m, err_m;
  std::vector<std::unique_ptr<Thread>> threads;
  const std::function<void(size_t)>* job = nullptr;
  size_t n = 0;
  std::atomic<size_t> next{0};
  std::counting_semaphore<> done_{0};
  std::exception_ptr error;

  ~Impl() {
    for (auto& t : threads) {
      t->go.store(-1, std::memory_order_release);
      t->go.notify_one();
    }
    for (auto& t : threads) t->thread.join();
    for (File& f : files) {
#ifdef _WIN32
      if (f.view) platform::File::unmap(const_cast<uint8_t*>(f.view), f.size);
      ::CloseHandle(f.h);
#else
      ::close(f.h);
#endif
    }
  }

  /// Wake up to `count` workers to claim pieces from `next` while `< n`.
  size_t wake(size_t count) {
    const size_t w = std::min(count, threads.size());
    for (size_t i = 0; i < w; i++) {
      threads[i]->go.store(1, std::memory_order_release);
      threads[i]->go.notify_one();
    }
    return w;
  }

  /// Take back un-woken workers of `w` woken and wait for those that started.
  void reap(size_t w) {
    size_t running = 0;
    for (size_t i = 0; i < w; i++) running += threads[i]->go.exchange(0, std::memory_order_acq_rel) == 0;
    while (running--) done_.acquire();
  }

  void run(size_t count, const std::function<void(size_t)>& f) {
    if (count == 0) return;
    std::lock_guard one(run_m);
    job = &f;
    n = count;
    next.store(0, std::memory_order_relaxed);
    error = nullptr;
    const size_t w = count > 1 ? wake(count - 1) : 0;
    work();
    reap(w);
    job = nullptr;
    if (error) std::rethrow_exception(error);
  }

  void work() {
    for (;;) {
      const size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= n) return;
      try {
        (*job)(i);
      } catch (...) {
        std::lock_guard lock(err_m);
        if (!error) error = std::current_exception();
      }
    }
  }

  std::vector<Piece> make_pieces(std::span<const Read> reads, std::span<const uint32_t> groups) const {
    std::vector<Piece> pieces;
    pieces.reserve(reads.size());
    for (size_t ri = 0; ri < reads.size(); ri++) {
      const Read& r = reads[ri];
      const uint32_t g = groups.empty() ? 0 : groups[ri];
      if (r.file >= files.size()) throw Error(std::format("FileReads: file {} of {}", r.file, files.size()));
      const File& f = files[r.file];
      if (f.direct && (r.offset % kAlign || r.bytes % kAlign || reinterpret_cast<uintptr_t>(r.dst) % kAlign))
        throw Error("FileReads: a direct read's offset, length and buffer are multiples of 4096");
      if (r.offset > f.size || (r.bytes > f.size - r.offset && r.bytes - (f.size - r.offset) >= kAlign))
        throw Error(std::format("FileReads: {} bytes at {} past the end of a file of {}", r.bytes, r.offset, f.size));
      for (size_t d = 0; d < r.bytes; d += kPiece) {
        const size_t b = std::min(kPiece, r.bytes - d);
        pieces.push_back({&f, r.offset + d, b, static_cast<size_t>(std::min<uint64_t>(b, f.size - (r.offset + d))),
                          r.dst + d, g});
      }
    }
    return pieces;
  }

  /// Up to `bytes` at `offset` into dst; returns what was read (less at the end of the file).
  size_t read_at(const File& f, uint8_t* dst, size_t bytes, uint64_t offset) const {
    size_t got = 0;
    while (got < bytes) {
#ifdef _WIN32
      OVERLAPPED ov{};
      const uint64_t at = offset + got;
      ov.Offset = static_cast<DWORD>(at);
      ov.OffsetHigh = static_cast<DWORD>(at >> 32);
      ov.hEvent = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
      if (!ov.hEvent) throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "CreateEvent");
      DWORD r = 0;
      const BOOL ok = (::ReadFile(f.h, dst + got, static_cast<DWORD>(bytes - got), nullptr, &ov) ||
                       ::GetLastError() == ERROR_IO_PENDING) &&
                      ::GetOverlappedResult(f.h, &ov, &r, TRUE);
      const DWORD err = ok ? 0 : ::GetLastError();
      ::CloseHandle(ov.hEvent);
      if (!ok && err != ERROR_HANDLE_EOF) throw std::system_error(static_cast<int>(err), std::system_category(), "read");
#else
      const ssize_t r = ::pread(f.h, dst + got, bytes - got, static_cast<off_t>(offset + got));
      if (r < 0) {
        if (errno == EINTR) continue;
        throw std::system_error(errno, std::generic_category(), "read");
      }
#endif
      if (r == 0) break;
      got += static_cast<size_t>(r);
      if (f.direct && got % kAlign) break;  // (a direct read ends short only at the end of the file)
    }
    return got;
  }
};

struct FileReads::Stream::State {
  Impl& im;
  std::unique_lock<std::mutex> run_lock;
  std::vector<Impl::Piece> pieces;
  std::unique_ptr<std::atomic<uint32_t>[]> group_left;
  size_t total_groups = 0;
  size_t returned_groups = 0;
  size_t active_workers = 0;
  bool finished = false;
  std::atomic<bool> stop{false};
  std::mutex ready_m;
  std::condition_variable ready_cv;
  std::vector<uint32_t> ready;
  std::exception_ptr error;
  std::function<void(size_t)> worker_fn;

  State(Impl& impl, std::span<const Read> reads, std::span<const uint32_t> groups) : im(impl) {
    if (groups.size() != reads.size())
      throw Error(std::format("FileReads.stream: {} groups for {} reads", groups.size(), reads.size()));
    pieces = im.make_pieces(reads, groups);
    if (pieces.empty()) {
      finished = true;
      return;
    }
    uint32_t max_g = 0;
    for (const auto& p : pieces) max_g = std::max(max_g, p.group);
    const size_t ng = size_t(max_g) + 1;
    group_left = std::make_unique<std::atomic<uint32_t>[]>(ng);
    for (size_t g = 0; g < ng; g++) group_left[g].store(0, std::memory_order_relaxed);
    for (const auto& p : pieces) {
      if (group_left[p.group].fetch_add(1, std::memory_order_relaxed) == 0) total_groups++;
    }
    ready.reserve(total_groups);
    run_lock = std::unique_lock<std::mutex>(im.run_m);
    worker_fn = [this](size_t i) { run_piece(i); };
    im.job = &worker_fn;
    im.n = pieces.size();
    im.next.store(0, std::memory_order_relaxed);
    im.error = nullptr;
    active_workers = im.wake(pieces.size());
  }

  void run_piece(size_t i) {
    if (stop.load(std::memory_order_acquire)) return;
    const Impl::Piece& p = pieces[i];
    try {
      if (im.read_at(*p.f, p.dst, p.bytes, p.offset) < p.need)
        throw Error(std::format("FileReads: a short read of {} bytes at {}", p.bytes, p.offset));
    } catch (...) {
      {
        std::lock_guard lock(ready_m);
        if (!error) error = std::current_exception();
        stop.store(true, std::memory_order_release);
      }
      ready_cv.notify_one();
      return;
    }
    if (group_left[p.group].fetch_sub(1, std::memory_order_acq_rel) == 1) {
      {
        std::lock_guard lock(ready_m);
        ready.push_back(p.group);
      }
      ready_cv.notify_one();
    }
  }

  void finish() {
    if (finished) return;
    stop.store(true, std::memory_order_release);
    im.reap(active_workers);
    im.job = nullptr;
    active_workers = 0;
    finished = true;
    if (run_lock.owns_lock()) run_lock.unlock();
  }

  std::vector<uint32_t> next() {
    if (finished || returned_groups >= total_groups) {
      finish();
      if (error) std::rethrow_exception(error);
      return {};
    }
    std::vector<uint32_t> out;
    for (;;) {
      {
        std::unique_lock lock(ready_m);
        if (error) {
          lock.unlock();
          finish();
          std::rethrow_exception(error);
        }
        if (!ready.empty()) {
          out.swap(ready);
          break;
        }
        if (active_workers > 0) {
          ready_cv.wait(lock, [&] { return !ready.empty() || error != nullptr || stop.load(std::memory_order_acquire); });
          continue;
        }
      }
      // Single-threaded FileReads (no background workers): caller runs pieces until a group completes.
      const size_t i = im.next.fetch_add(1, std::memory_order_relaxed);
      if (i >= pieces.size()) break;
      run_piece(i);
    }
    returned_groups += out.size();
    if (returned_groups >= total_groups) {
      finish();
      if (error) std::rethrow_exception(error);
    }
    return out;
  }

  ~State() { finish(); }
};

FileReads::Stream::Stream(FileReads& parent, std::span<const Read> reads, std::span<const uint32_t> groups)
    : state_(std::make_unique<State>(*parent.impl_, reads, groups)) {}

FileReads::Stream::~Stream() = default;

std::vector<uint32_t> FileReads::Stream::next() { return state_->next(); }

void FileReads::Stream::finish() { state_->finish(); }

FileReads::FileReads(const std::vector<std::string>& paths, bool direct, unsigned threads) : impl_(new Impl) {
  Impl& im = *impl_;
  im.direct = direct;
  im.files.reserve(paths.size());  // (no throw between a file's open and its place in the list, which closes it)
  for (const std::string& path : paths) {
    Impl::File f{};
    f.direct = direct;
#ifdef _WIN32
    const DWORD flags = FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_RANDOM_ACCESS);
    f.h = ::CreateFileW(platform::wide_path(path).c_str(), GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, flags, nullptr);
    if (f.h == INVALID_HANDLE_VALUE && direct) {  // (a file system without unbuffered reads: buffered)
      f.direct = false;
      f.h = ::CreateFileW(platform::wide_path(path).c_str(), GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                          FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    }
    if (f.h == INVALID_HANDLE_VALUE)
      throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "cannot open '" + path + "'");
    Impl::File& kept = im.files.emplace_back(f);
    LARGE_INTEGER size;
    if (!::GetFileSizeEx(f.h, &size))
      throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "GetFileSizeEx");
    kept.size = static_cast<uint64_t>(size.QuadPart);
    if (!kept.direct && kept.size)  // (the view outlives the File's handles)
      kept.view = static_cast<const uint8_t*>(platform::File(path, true).map(0, kept.size));
#else
    f.h = direct ? ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
    if (f.h < 0) {  // (a file system without O_DIRECT, tmpfs: buffered)
      f.direct = false;
      f.h = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (f.h < 0) throw std::system_error(errno, std::generic_category(), "cannot open '" + path + "'");
    if (!f.direct) ::posix_fadvise(f.h, 0, 0, POSIX_FADV_RANDOM);  // (no read-ahead around a row)
    Impl::File& kept = im.files.emplace_back(f);
    struct stat st;
    if (::fstat(f.h, &st) != 0) throw std::system_error(errno, std::generic_category(), "fstat");
    kept.size = static_cast<uint64_t>(st.st_size);
#endif
    im.direct = im.direct && f.direct;
  }
  for (unsigned i = 1; i < std::max(1u, threads); i++) im.threads.push_back(std::make_unique<Impl::Thread>(im));
}

FileReads::~FileReads() = default;

bool FileReads::direct() const { return impl_->direct; }

void FileReads::read(std::span<const Read> reads) {
  Impl& im = *impl_;
  const std::vector<Impl::Piece> pieces = im.make_pieces(reads, {});
  im.run(pieces.size(), [&](size_t i) {
    const Impl::Piece& p = pieces[i];
    if (im.read_at(*p.f, p.dst, p.bytes, p.offset) < p.need)
      throw Error(std::format("FileReads: a short read of {} bytes at {}", p.bytes, p.offset));
  });
}

void FileReads::read_rows(uint32_t file, uint64_t base, uint64_t stride, size_t row_bytes,
                          std::span<const int32_t> rows, uint8_t* out) {
  Impl& im = *impl_;
  if (file >= im.files.size()) throw Error(std::format("FileReads: file {} of {}", file, im.files.size()));
  const Impl::File& f = im.files[file];
  if (f.direct) throw Error("FileReads: rows are buffered reads (a FileReads opened without direct)");
  // (every row checked before any is read: those from 0 to `last` lie in the file, none of them unless row 0 does)
  const bool first = base <= f.size && row_bytes <= f.size - base;
  const uint64_t last = first && stride ? (f.size - base - row_bytes) / stride : UINT64_MAX;
  for (const int32_t row : rows)
    if (!first || row < 0 || static_cast<uint64_t>(row) > last)
      throw Error(std::format("FileReads: row {} ({} bytes at {} + row x {}) outside a file of {}", row, row_bytes,
                              base, stride, f.size));
  if (rows.empty() || row_bytes == 0) return;  // (posix_fadvise takes a length of 0 as the rest of the file)
  const auto at = [&](int32_t row) { return base + static_cast<uint64_t>(row) * stride; };
  im.run((rows.size() + kRowItem - 1) / kRowItem, [&](size_t k) {
    const size_t i0 = k * kRowItem;
    const auto item = rows.subspan(i0, std::min(kRowItem, rows.size() - i0));
    uint8_t* dst = out + i0 * row_bytes;
    // (the item's pages asked for at once first: the disk's reads issued together)
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY ranges[kRowItem];
    for (size_t i = 0; i < item.size(); i++) ranges[i] = {const_cast<uint8_t*>(f.view + at(item[i])), row_bytes};
    ::PrefetchVirtualMemory(::GetCurrentProcess(), item.size(), ranges, 0);
    for (size_t i = 0; i < item.size(); i++) std::memcpy(dst + i * row_bytes, ranges[i].VirtualAddress, row_bytes);
#else
    // (a 4096-token chunk's 65536 rows from a cold SSD in ~0.3 s instead of ~1 s read one by one; in the file cache the
    // hint costs less than 0.2 us a row)
    for (const int32_t row : item)
      ::posix_fadvise(f.h, static_cast<off_t>(at(row)), static_cast<off_t>(row_bytes), POSIX_FADV_WILLNEED);
    for (size_t i = 0; i < item.size(); i++)
      if (im.read_at(f, dst + i * row_bytes, row_bytes, at(item[i])) < row_bytes)
        throw Error(std::format("FileReads: a short read of {} bytes at {}", row_bytes, at(item[i])));
#endif
  });
#ifdef _WIN32
  // (the copied pages out of the working set. VirtualUnlock walks its whole range: a few rows, which may lie gigabytes
  // apart, one by one; more in one call over the span they lie in)
  if (rows.size() <= kRowItem) {
    for (const int32_t row : rows) platform::drop_pages(const_cast<uint8_t*>(f.view + at(row)), row_bytes);
  } else {
    const auto [lo, hi] = std::ranges::minmax(rows);
    platform::drop_pages(const_cast<uint8_t*>(f.view + at(lo)), at(hi) - at(lo) + row_bytes);
  }
#endif
}

void page_hint(const uint8_t* map, size_t size, PageHint hint, std::span<const int64_t> offsets, size_t nbytes) {
  for (int64_t at : offsets)
    if (at < 0 || static_cast<size_t>(at) > size || nbytes > size - static_cast<size_t>(at))
      throw Error("page_hint: a range outside the mapping");
  const uintptr_t ps = platform::page_size(), base = reinterpret_cast<uintptr_t>(map);
  const bool inside = hint == PageHint::dont_need;  // (a neighbour's bytes stay; else the pages around the range)
  for (int64_t at : offsets) {
    uintptr_t a = base + static_cast<uintptr_t>(at), b = a + nbytes;
    a = inside ? (a + ps - 1) / ps * ps : a / ps * ps;
    b = inside ? b / ps * ps : (b + ps - 1) / ps * ps;
    if (b <= a) continue;
    void* p = reinterpret_cast<void*>(a);
    if (hint == PageHint::dont_need)
      platform::drop_pages(p, b - a);
    else if (hint == PageHint::will_need)
      platform::will_need(p, b - a);
    else
      platform::populate(p, b - a);
  }
}

}  // namespace artlite
