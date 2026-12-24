// Reads of a model's files at scattered offsets and a mapping's page hints (file_reads.h).

#include "artlite/file_reads.h"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <mutex>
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
#ifdef _WIN32
    HANDLE mapping = nullptr;     // (for buffered row reads: mapped once, unlocked after each read_rows)
    const uint8_t* view = nullptr;
#endif
    uint64_t size;
    bool direct;  // (opened past the file cache: its reads aligned)
  };
  std::vector<File> files;
  bool direct = true;  // (every file's reads past the file cache)

  // the threads: a run's items taken by them and its caller, one run at a time
  std::mutex run_m, m;
  std::condition_variable cv, done_cv;
  std::vector<std::thread> threads;
  const std::function<void(size_t)>* job = nullptr;
  size_t n = 0, next = 0, done = 0;
  bool stop = false;
  std::exception_ptr error;

  void run(size_t count, const std::function<void(size_t)>& f) {
    if (count == 0) return;
    std::lock_guard one(run_m);
    {
      std::lock_guard lock(m);
      job = &f, n = count, next = 0, done = 0, error = nullptr;
    }
    cv.notify_all();
    work();
    std::unique_lock lock(m);
    done_cv.wait(lock, [&] { return done == n; });
    job = nullptr;
    if (error) std::rethrow_exception(error);
  }

  void work() {
    for (;;) {
      size_t i;
      {
        std::lock_guard lock(m);
        if (!job || next >= n) return;
        i = next++;
      }
      try {
        (*job)(i);
      } catch (...) {
        std::lock_guard lock(m);
        if (!error) error = std::current_exception();
      }
      std::lock_guard lock(m);
      if (++done == n) done_cv.notify_all();
    }
  }

  void loop() {
    platform::start_cpus();
    for (;;) {
      {
        std::unique_lock lock(m);
        cv.wait(lock, [&] { return stop || (job && next < n); });
        if (stop) return;
      }
      work();
    }
  }

  /// Up to `bytes` at `offset` into dst; returns what was read (less at the end of the file).
  size_t read_at(const File& f, uint8_t* dst, size_t bytes, uint64_t offset) const {
    size_t got = 0;
    while (got < bytes) {
#ifdef _WIN32
      struct Event {
        HANDLE h = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() {
          if (h) ::CloseHandle(h);
        }
      };
      thread_local Event ev;
      if (!ev.h) throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "CreateEvent");
      OVERLAPPED ov{};
      const uint64_t at = offset + got;
      ov.Offset = static_cast<DWORD>(at);
      ov.OffsetHigh = static_cast<DWORD>(at >> 32);
      ov.hEvent = ev.h;
      DWORD r = 0;
      const BOOL issued = ::ReadFile(f.h, dst + got, static_cast<DWORD>(bytes - got), nullptr, &ov);
      const BOOL ok = (issued || ::GetLastError() == ERROR_IO_PENDING) && ::GetOverlappedResult(f.h, &ov, &r, !issued);
      if (!ok) {
        const DWORD err = ::GetLastError();
        if (err != ERROR_HANDLE_EOF) throw std::system_error(static_cast<int>(err), std::system_category(), "read");
        break;
      }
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

FileReads::FileReads(const std::vector<std::string>& paths, bool direct, unsigned threads) : impl_(new Impl) {
  Impl& im = *impl_;
  im.direct = direct;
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
    LARGE_INTEGER size;
    if (!::GetFileSizeEx(f.h, &size)) {
      ::CloseHandle(f.h);
      throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "GetFileSizeEx");
    }
    f.size = static_cast<uint64_t>(size.QuadPart);
    if (!f.direct && f.size > 0) {
      f.mapping = ::CreateFileMappingW(f.h, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (f.mapping) f.view = static_cast<const uint8_t*>(::MapViewOfFile(f.mapping, FILE_MAP_READ, 0, 0, 0));
    }
#else
    f.h = direct ? ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
    if (f.h < 0) {  // (a file system without O_DIRECT, tmpfs: buffered)
      f.direct = false;
      f.h = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (f.h < 0) throw std::system_error(errno, std::generic_category(), "cannot open '" + path + "'");
    if (!f.direct) ::posix_fadvise(f.h, 0, 0, POSIX_FADV_RANDOM);  // (no read-ahead around a row)
    struct stat st;
    if (::fstat(f.h, &st) != 0) {
      ::close(f.h);
      throw std::system_error(errno, std::generic_category(), "fstat");
    }
    f.size = static_cast<uint64_t>(st.st_size);
#endif
    im.direct = im.direct && f.direct;
    im.files.push_back(f);
  }
  for (unsigned i = 1; i < std::max(1u, threads); i++) im.threads.emplace_back([&im] { im.loop(); });
}

FileReads::~FileReads() {
  Impl& im = *impl_;
  {
    std::lock_guard lock(im.m);
    im.stop = true;
  }
  im.cv.notify_all();
  for (auto& t : im.threads) t.join();
  for (Impl::File& f : im.files) {
#ifdef _WIN32
    if (f.view) ::UnmapViewOfFile(f.view);
    if (f.mapping) ::CloseHandle(f.mapping);
    ::CloseHandle(f.h);
#else
    ::close(f.h);
#endif
  }
}

bool FileReads::direct() const { return impl_->direct; }

void FileReads::read(std::span<const Read> reads) {
  Impl& im = *impl_;
  struct Piece {
    const Impl::File* f;
    uint64_t offset;
    size_t bytes, need;
    uint8_t* dst;
  };
  std::vector<Piece> pieces;
  for (const Read& r : reads) {
    if (r.file >= im.files.size()) throw Error(std::format("FileReads: file {} of {}", r.file, im.files.size()));
    const Impl::File& f = im.files[r.file];
    if (f.direct && (r.offset % kAlign || r.bytes % kAlign || reinterpret_cast<uintptr_t>(r.dst) % kAlign))
      throw Error("FileReads: a direct read's offset, length and buffer are multiples of 4096");
    if (r.offset > f.size || (r.bytes > f.size - r.offset && r.bytes - (f.size - r.offset) >= kAlign))
      throw Error(std::format("FileReads: {} bytes at {} past the end of a file of {}", r.bytes, r.offset, f.size));
    for (size_t d = 0; d < r.bytes; d += kPiece) {
      const size_t b = std::min(kPiece, r.bytes - d);
      pieces.push_back({&f, r.offset + d, b, static_cast<size_t>(std::min<uint64_t>(b, f.size - (r.offset + d))),
                        r.dst + d});
    }
  }
  im.run(pieces.size(), [&](size_t i) {
    const Piece& p = pieces[i];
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
  if (rows.empty()) return;
  const size_t items = (rows.size() + kRowItem - 1) / kRowItem;
#ifdef _WIN32
  // (read through the file's read-only view, prefetched in items of kRowItem rows, then dropped from the working set:
  // PrefetchVirtualMemory issues the disk's scattered reads together, copies cached rows without NTFS ReadFile lock
  // contention, and VirtualUnlock takes the touched pages out of the process working set while leaving them in the
  // system file cache)
  uint64_t lo = f.size, hi = 0;
  for (const int32_t row : rows) {
    const uint64_t urow = static_cast<uint64_t>(row);
    const uint64_t at = base + urow * stride;
    if (row < 0 || base > f.size || (stride > 0 && urow > (f.size - base) / stride) || row_bytes > f.size - at)
      throw Error(std::format("FileReads: row {} ({} bytes at {}) past the end of a file of {}", row, row_bytes, at,
                              f.size));
    lo = std::min(lo, at);
    hi = std::max(hi, at + row_bytes);
  }
  if (row_bytes == 0) return;
  if (f.view) {
    const HANDLE proc = ::GetCurrentProcess();
    im.run(items, [&](size_t k) {
      const size_t i0 = k * kRowItem, i1 = std::min(rows.size(), (k + 1) * kRowItem);
      WIN32_MEMORY_RANGE_ENTRY ranges[kRowItem];
      for (size_t i = i0; i < i1; i++) {
        const uint64_t at = base + static_cast<uint64_t>(rows[i]) * stride;
        ranges[i - i0] = {const_cast<uint8_t*>(f.view + at), row_bytes};
      }
      ::PrefetchVirtualMemory(proc, i1 - i0, ranges, 0);
      for (size_t i = i0; i < i1; i++) {
        const uint64_t at = base + static_cast<uint64_t>(rows[i]) * stride;
        std::memcpy(out + i * row_bytes, f.view + at, row_bytes);
      }
    });
    const size_t ps = platform::page_size();
    if (rows.size() <= 64) {
      for (const int32_t row : rows) {
        const uint64_t at = base + static_cast<uint64_t>(row) * stride;
        const uint64_t a = at / ps * ps, b = std::min(f.size, (at + row_bytes + ps - 1) / ps * ps);
        platform::drop_pages(const_cast<uint8_t*>(f.view + a), static_cast<size_t>(b - a));
      }
    } else {
      const uint64_t a = lo / ps * ps, b = std::min(f.size, (hi + ps - 1) / ps * ps);
      platform::drop_pages(const_cast<uint8_t*>(f.view + a), static_cast<size_t>(b - a));
    }
    return;
  }
#endif
  im.run(items, [&](size_t k) {
    const size_t i0 = k * kRowItem, i1 = std::min(rows.size(), (k + 1) * kRowItem);
#ifndef _WIN32
    // (the item's pages asked for at once first: the disk's reads issued together, a 4096-token chunk's 65536 rows from
    // a cold SSD in ~0.3 s instead of ~1 s read one by one; in the file cache it costs ~1 us a row)
    for (size_t i = i0; i < i1; i++)
      if (rows[i] >= 0)
        ::posix_fadvise(f.h, static_cast<off_t>(base + static_cast<uint64_t>(rows[i]) * stride),
                        static_cast<off_t>(row_bytes), POSIX_FADV_WILLNEED);
#endif
    for (size_t i = i0; i < i1; i++) {
      const uint64_t at = base + static_cast<uint64_t>(rows[i]) * stride;
      if (rows[i] < 0 || at + row_bytes > f.size || im.read_at(f, out + i * row_bytes, row_bytes, at) < row_bytes)
        throw Error(std::format("FileReads: row {} ({} bytes at {}) past the end of a file of {}", rows[i], row_bytes,
                                at, f.size));
    }
  });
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
