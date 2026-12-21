#pragma once

// Reads of a model's files at scattered offsets from a few threads at once (file_reads.cpp): an expert pool's experts
// (decode misses, a prefill's staging), past the system's file cache when the experts do not fit in it, and Qwen4's
// n-gram rows through it, so that no mapping of the file holds their pages in the process.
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
  /// file that does not open.
  FileReads(const std::vector<std::string>& paths, bool direct, unsigned threads);
  ~FileReads();
  FileReads(const FileReads&) = delete;
  FileReads& operator=(const FileReads&) = delete;

  bool direct() const;

  /// Read every range into its destination, in pieces of at most 1 MB over the threads (a direct read's offset, bytes
  /// and dst multiples of kAlign). Returns once all are read; throws Error for a failed or short read (one past the end
  /// of its file but for the last bytes of its last page).
  void read(std::span<const Read> reads);

  /// The same reads on the calling thread alone: no worker wake-up, no notification, no wait (a decode step's small
  /// batch of an expert pool: a few experts, where the threads' hand-over costs more than the reads). The caller's
  /// thread does every piece in turn. Same requirements and errors as read(); safe beside other calls to read (the
  /// run lock waits for a running batch), but not for concurrent read_sync calls.
  void read_sync(std::span<const Read> reads);

  /// Rows `rows[0 .. n)` of `row_bytes` each, at file offset base + row * stride of file `file`, into out (n x
  /// row_bytes), buffered reads only (a direct read per row would read a page for a few bytes): Qwen4's n-gram rows,
  /// from the file cache or the disk without a mapping. Throws Error for a failed or short read.
  void read_rows(uint32_t file, uint64_t base, uint64_t stride, size_t row_bytes, std::span<const int32_t> rows,
                 uint8_t* out);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace artlite
