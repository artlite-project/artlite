#pragma once

// Threads kept for short runs of host work (workers.cpp): a packing of an expert or two, the MoE prefill's routing
// and a screened head's choices (pack_run.h's run_kept), a few reads of a model file (file_reads.cpp).

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <semaphore>
#include <thread>
#include <vector>

namespace artlite {

/// A run has the caller and some of the kept threads execute the same f, which takes its work from what they share until
/// none is left. It starts no thread that is there already (starting threads took ~50 us of an expert's pack of ~0.2 ms)
/// and wakes only as many as it is to have, each by a flag of its own. A thread that has not woken when the caller's f
/// returns is not waited for, its wake-up taken back: the work is all claimed, and a wake-up takes tens of us, on a machine
/// whose every CPU is busy milliseconds.
///
/// The flag is no semaphore: one's try_acquire yields the CPU before it fails (libstdc++ 15), on such a machine for a time
/// slice per thread. A wake-up names its thread: on one condition variable with a predicate per thread, a thread that had
/// already run its part could take a later notify_one, and the run's last part was never taken.
class Workers {
 public:
  Workers() = default;
  ~Workers();
  Workers(const Workers&) = delete;
  Workers& operator=(const Workers&) = delete;

  /// f on the caller and on up to n - 1 threads (started at their first run), one run at a time (another caller's is
  /// waited for). Returns once every thread that runs f has returned from it. f must not throw.
  void run(unsigned n, const std::function<void()>& f);

  /// The same, but false, without running f, while another caller's run holds the threads.
  bool try_run(unsigned n, const std::function<void()>& f);

 private:
  struct Thread {
    std::atomic<int> go{0};  // (kWake: a wake-up nobody has taken; an int is what a futex waits on)
    std::thread thread;
  };
  static constexpr int kWake = 1, kStop = 2;

  void loop(std::atomic<int>& go);
  void run_held(unsigned n, const std::function<void()>& f);

  std::mutex busy_;  // (held by the run in progress)
  std::vector<std::unique_ptr<Thread>> threads_;
  const std::function<void()>* job_ = nullptr;  // (the run's f: set before a thread's go, read after it)
  std::counting_semaphore<> done_{0};           // (one release per thread that ran the run's f)
};

}  // namespace artlite
