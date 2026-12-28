#pragma once

// The few operating-system calls of the host code (file reads and views, aligned memory, page hints, sleeps, CPU
// affinity), for Linux and Windows.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#endif

// A function that may use AVX-512 (BW) and MOVDIR64B although the file is not compiled for them (MSVC needs no
// attribute).
#if defined(_MSC_VER) && !defined(__clang__)
#define ARTLITE_STREAM_FN
#else
#define ARTLITE_STREAM_FN __attribute__((target("avx512f,avx512bw,movdir64b")))
#endif

namespace artlite::platform {

inline size_t page_size() {
#ifdef _WIN32
  SYSTEM_INFO si;
  ::GetSystemInfo(&si);
  return si.dwPageSize;
#else
  return static_cast<size_t>(::sysconf(_SC_PAGESIZE));
#endif
}

inline void* aligned_alloc(size_t align, size_t n) {
#ifdef _WIN32
  return ::_aligned_malloc(n, align);
#else
  return std::aligned_alloc(align, n);
#endif
}

struct AlignedFree {
  void operator()(void* p) const {
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
  }
};

template <typename T>
using AlignedPtr = std::unique_ptr<T, AlignedFree>;

template <typename T = char>
AlignedPtr<T> aligned_buffer(size_t align, size_t n) {
  return AlignedPtr<T>(static_cast<T*>(aligned_alloc(align, n)));
}

// The unit a file view's offset is a multiple of (File::map): the page size; on Windows the allocation granularity
// (64 KB).
inline size_t view_granularity() {
#ifdef _WIN32
  SYSTEM_INFO si;
  ::GetSystemInfo(&si);
  return si.dwAllocationGranularity;
#else
  return page_size();
#endif
}

// The pages [addr, addr + n) of a file mapping leave the process (they stay in the system's file cache and come back on
// the next access): MADV_DONTNEED; on Windows VirtualUnlock, which takes pages that are not locked out of the working
// set, and also takes a range of part pages (every page with a byte of it goes).
inline void drop_pages(void* addr, size_t n) {
#ifdef _WIN32
  ::VirtualUnlock(addr, n);
#else
  ::madvise(addr, n, MADV_DONTNEED);
#endif
}

// Ask for the pages of [addr, addr + n) of a file mapping at once, read ahead into the file cache (MADV_WILLNEED;
// Windows: PrefetchVirtualMemory): reads of scattered rows would fault them in from the disk one at a time. Linux reads
// at most a read-ahead window per call (the larger of the disk's read_ahead_kb and max_sectors_kb, 128 KB by default)
// and drops the rest of the range: a call per 128 KB.
inline void will_need(void* addr, size_t n) {
#ifdef _WIN32
  WIN32_MEMORY_RANGE_ENTRY range{addr, n};
  ::PrefetchVirtualMemory(::GetCurrentProcess(), 1, &range, 0);
#else
  constexpr size_t kWindow = 128 << 10;
  for (size_t at = 0; at < n; at += kWindow)
    ::madvise(static_cast<char*>(addr) + at, std::min(kWindow, n - at), MADV_WILLNEED);
#endif
}

// Map the pages of [addr, addr + n) of a file mapping that are in the page cache into the process ahead of its reads
// (MADV_POPULATE_READ, Linux 5.14: one call instead of a page fault per 64 KB; elsewhere, or on older kernels,
// nothing).
inline void populate([[maybe_unused]] void* addr, [[maybe_unused]] size_t n) {
#ifndef _WIN32
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
  ::madvise(addr, n, MADV_POPULATE_READ);
#endif
}

// Whether a read should bring [addr, addr + n) of a file mapping into memory: some page is not there (Linux: mincore;
// a failed query says no). Windows has no such query and always says yes.
inline bool needs_reading([[maybe_unused]] void* addr, [[maybe_unused]] size_t n, [[maybe_unused]] unsigned char* vec) {
#ifdef _WIN32
  return true;
#else
  return ::mincore(addr, n, vec) == 0 &&
         !std::all_of(vec, vec + n / page_size(), [](unsigned char r) { return r & 1; });
#endif
}

// How much later than asked a nap may end on Windows (its high-resolution timer has ticks of 0.5 ms: 0.54 ms late in
// the median, up to ~0.85); on Linux little enough for its callers' margins.
#ifdef _WIN32
inline constexpr int64_t kNapLateUs = 650;
#else
inline constexpr int64_t kNapLateUs = 0;
#endif

// Sleep about `d`. On Windows on a high-resolution waitable timer: Sleep() and std::this_thread::sleep_for wait for
// the system timer's ticks, 15.6 ms unless a process asked for finer ones.
inline void nap(std::chrono::microseconds d) {
  if (d.count() <= 0) return;
#ifdef _WIN32
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
  struct Timer {
    HANDLE h = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    ~Timer() {
      if (h) ::CloseHandle(h);
    }
  };
  thread_local Timer timer;
  LARGE_INTEGER due;
  due.QuadPart = -static_cast<LONGLONG>(d.count()) * 10;  // (100 ns units; negative: from now)
  if (timer.h && ::SetWaitableTimerEx(timer.h, &due, 0, nullptr, nullptr, nullptr, 0)) {
    ::WaitForSingleObject(timer.h, INFINITE);
    return;
  }
#endif
  std::this_thread::sleep_for(d);
}

// Nanoseconds since the system started, the time it slept included (Linux's steady_clock leaves that out).
inline int64_t uptime_ns() {
#ifdef _WIN32
  return std::chrono::nanoseconds(std::chrono::steady_clock::now().time_since_epoch()).count();
#else
  timespec t;
  ::clock_gettime(CLOCK_BOOTTIME, &t);
  return t.tv_sec * INT64_C(1'000'000'000) + t.tv_nsec;
#endif
}

// The calling thread runs on CPU `cpu` while this lives, if its affinity allows that CPU (`pinned()`; else nothing
// changes); the affinity is restored at the end.
class ThreadOnCpu {
 public:
  explicit ThreadOnCpu(int cpu) {
#ifdef _WIN32
    if (cpu < 0 || cpu >= 64) return;
    const DWORD_PTR one = DWORD_PTR(1) << cpu;
    old_ = ::SetThreadAffinityMask(::GetCurrentThread(), one);
    if (old_ && !(old_ & one)) {
      ::SetThreadAffinityMask(::GetCurrentThread(), old_);
      old_ = 0;
    }
#else
    cpu_set_t one;
    if (cpu < 0 || cpu >= CPU_SETSIZE || ::sched_getaffinity(0, sizeof old_, &old_) != 0 || !CPU_ISSET(cpu, &old_))
      return;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    pinned_ = ::sched_setaffinity(0, sizeof one, &one) == 0;
#endif
  }
  ~ThreadOnCpu() {
#ifdef _WIN32
    if (old_) ::SetThreadAffinityMask(::GetCurrentThread(), old_);
#else
    if (pinned_) ::sched_setaffinity(0, sizeof old_, &old_);
#endif
  }
  ThreadOnCpu(const ThreadOnCpu&) = delete;
  ThreadOnCpu& operator=(const ThreadOnCpu&) = delete;

  bool pinned() const {
#ifdef _WIN32
    return old_ != 0;
#else
    return pinned_;
#endif
  }

 private:
#ifdef _WIN32
  DWORD_PTR old_ = 0;
#else
  cpu_set_t old_;
  bool pinned_ = false;
#endif
};

#ifndef _WIN32
// The CPUs the process may run on as the library loads (the importing thread's, before any ThreadOnCpu).
inline const cpu_set_t kStartCpus = [] {
  cpu_set_t s;
  if (::sched_getaffinity(0, sizeof s, &s) != 0) CPU_ZERO(&s);
  return s;
}();
#endif

// The calling thread back on the CPUs the process started with. On Linux a thread inherits its creator's affinity: the
// workers that a thread on one CPU starts (ThreadOnCpu; Python's prefill runs its pieces' host work on the CPU of the
// NPU's interrupts, operators/fused/library.py) would all share that CPU. Windows starts a thread on the process's.
inline void start_cpus() {
#ifndef _WIN32
  if (CPU_COUNT(&kStartCpus) > 0) ::sched_setaffinity(0, sizeof kStartCpus, &kStartCpus);
#endif
}

// f with start_cpus first: a worker thread's function (std::thread(unpinned(f), args...)).
template <class F>
auto unpinned(F f) {
  return [f = std::move(f)](auto&&... a) mutable {
    start_cpus();
    return f(std::forward<decltype(a)>(a)...);
  };
}

// The Python side's paths are UTF-8, and Windows reads a narrow path in the ANSI code page (a model under a user
// directory with other letters would not open): the path for the standard library's streams, the wide string of the
// W functions, fopen.
inline std::filesystem::path fs_path(std::string_view path) {
#ifdef _WIN32
  return std::filesystem::path(std::u8string(path.begin(), path.end()));
#else
  return std::filesystem::path(path);
#endif
}

#ifdef _WIN32
inline std::wstring wide_path(std::string_view path) { return fs_path(path).wstring(); }
#endif

inline FILE* open_file(std::string_view path, const char* mode) {
#ifdef _WIN32
  return ::_wfopen(wide_path(path).c_str(), std::wstring(mode, mode + std::strlen(mode)).c_str());
#else
  return std::fopen(std::string(path).c_str(), mode);
#endif
}

// A file opened for reading at offsets from several threads, and for read-only views of its bytes. `scattered`: what is
// read of it lies apart (Windows: FILE_FLAG_RANDOM_ACCESS instead of FILE_FLAG_SEQUENTIAL_SCAN).
class File {
 public:
  explicit File(const std::string& path, [[maybe_unused]] bool scattered = false) {
#ifdef _WIN32
    const DWORD flags = scattered ? FILE_FLAG_RANDOM_ACCESS : FILE_FLAG_SEQUENTIAL_SCAN;
    h_ = ::CreateFileW(wide_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       nullptr, OPEN_EXISTING, flags, nullptr);
    if (h_ == INVALID_HANDLE_VALUE)
      throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "cannot open '" + path + "'");
    map_ = ::CreateFileMappingW(h_, nullptr, PAGE_READONLY, 0, 0, nullptr);  // (none of an empty file: map fails)
#else
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "cannot open '" + path + "'");
#endif
  }
  ~File() {
#ifdef _WIN32
    if (map_) ::CloseHandle(map_);
    ::CloseHandle(h_);
#else
    ::close(fd_);
#endif
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  // A view of the file's bytes [offset, offset + n), offset a multiple of view_granularity(): pages of the system's
  // file cache, in the process once touched and out of it again with unmap. Throws std::system_error.
  void* map(uint64_t offset, size_t n) const {
#ifdef _WIN32
    const DWORD high = static_cast<DWORD>(offset >> 32), low = static_cast<DWORD>(offset);
    void* p = map_ ? ::MapViewOfFile(map_, FILE_MAP_READ, high, low, n) : nullptr;
    if (!p) throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "MapViewOfFile");
    return p;
#else
    void* p = ::mmap(nullptr, n, PROT_READ, MAP_SHARED, fd_, static_cast<off_t>(offset));
    if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
    return p;
#endif
  }
  static void unmap(void* p, [[maybe_unused]] size_t n) {
#ifdef _WIN32
    ::UnmapViewOfFile(p);
#else
    ::munmap(p, n);
#endif
  }

  // Up to n bytes at `offset` (fewer at the end of the file; 0 past it). Throws std::system_error.
  size_t read_at(void* buf, size_t n, uint64_t offset) const {
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD got = 0;
    if (!::ReadFile(h_, buf, static_cast<DWORD>(std::min<size_t>(n, 1u << 30)), &got, &ov)) {
      const DWORD err = ::GetLastError();
      if (err == ERROR_HANDLE_EOF) return 0;
      throw std::system_error(static_cast<int>(err), std::system_category(), "read");
    }
    return got;
#else
    for (;;) {
      ssize_t r = ::pread(fd_, buf, n, static_cast<off_t>(offset));
      if (r >= 0) return static_cast<size_t>(r);
      if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "read");
    }
#endif
  }

 private:
#ifdef _WIN32
  HANDLE h_ = INVALID_HANDLE_VALUE;
  HANDLE map_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace artlite::platform
