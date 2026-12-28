// Threads kept for short runs of host work (workers.h).

#include "artlite/workers.h"

#include "artlite/platform.h"

namespace artlite {

Workers::~Workers() {
  for (auto& t : threads_) {
    t->go.store(kStop);
    t->go.notify_one();
  }
  for (auto& t : threads_) t->thread.join();
}

void Workers::run(unsigned n, const std::function<void()>& f) {
  std::lock_guard busy(busy_);
  run_held(n, f);
}

bool Workers::try_run(unsigned n, const std::function<void()>& f) {
  std::unique_lock busy(busy_, std::try_to_lock);
  if (busy) run_held(n, f);
  return busy.owns_lock();
}

void Workers::run_held(unsigned n, const std::function<void()>& f) {
  while (threads_.size() + 1 < n) {
    auto t = std::make_unique<Thread>();
    t->thread = std::thread([this, &go = t->go] { loop(go); });
    threads_.push_back(std::move(t));
  }
  job_ = &f;
  for (unsigned i = 0; i + 1 < n; i++) {
    threads_[i]->go.store(kWake);
    threads_[i]->go.notify_one();
  }
  f();
  unsigned running = 0;
  for (unsigned i = 0; i + 1 < n; i++) running += threads_[i]->go.exchange(0) == 0;
  while (running--) done_.acquire();
}

void Workers::loop(std::atomic<int>& go) {
  platform::start_cpus();
  for (;;) {
    go.wait(0);
    const int state = go.exchange(0);
    if (state == kStop) return;
    if (state != kWake) continue;  // (taken back)
    (*job_)();
    done_.release();
  }
}

}  // namespace artlite
