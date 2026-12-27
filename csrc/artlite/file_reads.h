#pragma once

// Reads of a model's files at scattered offsets from a few threads at once (file_reads.cpp): an expert pool's experts
// (decode misses, a prefill's staging), past the system's file cache when the experts do not fit in it, and Qwen4's
// n-gram rows through it, none of the table's pages staying in the process. And the hints for the pages of a file
// mapping (page_hint).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace artlite {

class FileReads {
 public:
  /// An aligned read: an offset, a length and a destination that are multiples of it (a direct read's; the last read of
  /// a file may end past the file, its bytes past the end left as they are).
  static constexpr size_t kAlign = 4096;

  struct Read {
    uint32_t file;    // index into the paths
    uint64_t offset;  // in the file
    size_t bytes;
    uint8_t* dst;
  };

  /// The files of `paths`, read by `threads` threads (the caller among them). `direct`: past the system's file cache
  /// (Linux O_DIRECT; Windows FILE_FLAG_NO_BUFFERING, written after llama.cpp's MoE cache and untested) where the file
  /// system allows it (`direct()` says whether every file opened so), else buffered. Throws std::system_error for a
  /// file that does not open (Windows: or a buffered file that cannot be mapped, read_rows' view of it).
  FileReads(const std::vector<std::string>& paths, bool direct, unsigned threads);
  ~FileReads();
  FileReads(const FileReads&) = delete;
  FileReads& operator=(const FileReads&) = delete;

  bool direct() const;

  /// Read every range into its destination, in pieces of at most 1 MB over the threads (a direct read's offset, bytes
  /// and dst multiples of kAlign). Returns once all are read; throws std::system_error for a failed read, Error for a
  /// short one (past the end of its file but for the last bytes of its last page).
  void read(std::span<const Read> reads);

  /// An in-flight grouped read whose pieces run on the pool's workers while the caller drains completed groups (e.g.
  /// packing each group of an expert miss while the remaining tensors are still reading). Holds the pool's run lock
  /// until ``finish`` (or destruction), which waits for every worker to stop touching the caller's buffers.
  class Stream {
   public:
    Stream(FileReads& parent, std::span<const Read> reads, std::span<const uint32_t> groups);
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    /// Wait until at least one group not yet returned completes, returning all newly completed group ids; empty once
    /// every group has been returned. Rethrows the first read error after stopping and joining all workers.
    std::vector<uint32_t> next();

    /// Stop claiming new pieces, wait for all active workers to finish and release the pool's run lock (idempotent).
    void finish();

   private:
    struct State;
    std::unique_ptr<State> state_;
  };

  /// Rows `rows[0 .. n)` of `row_bytes` each, at file offset base + row * stride of file `file`, into out (n x
  /// row_bytes), through the system's file cache only (a direct read per row would read a page for a few bytes):
  /// Qwen4's n-gram rows. A thread asks for the pages of its rows at once, so that the disk reads them together, then
  /// copies them: Linux with pread, Windows from a view of the file (ReadFile row by row is several times slower
  /// there), whose pages leave the working set before the call returns. Throws Error for a row outside the file, before
  /// any is read, and on Linux for a short read (std::system_error for a failed one); on Windows a disk error while
  /// copying ends the process, as for every file mapping.
  void read_rows(uint32_t file, uint64_t base, uint64_t stride, size_t row_bytes, std::span<const int32_t> rows,
                 uint8_t* out);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// What the system should do with pages of a file mapping (page_hint): read them ahead into the file cache at once
/// (reads of scattered rows would fault them in from the disk one at a time), give the whole pages inside a range back
/// (they leave the process, stay in the file cache and come back on the next access), map cached ones into the process
/// ahead of its reads (Linux).
enum class PageHint { will_need, dont_need, populate };

/// The hint for the ranges [offset, offset + nbytes) of the mapping [map, map + size): Linux's madvise; on Windows
/// PrefetchVirtualMemory and, for dont_need, VirtualUnlock (which takes unlocked pages out of the working set).
/// Throws Error for a range outside the mapping.
void page_hint(const uint8_t* map, size_t size, PageHint hint, std::span<const int64_t> offsets, size_t nbytes);

}  // namespace artlite
