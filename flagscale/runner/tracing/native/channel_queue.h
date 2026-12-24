// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace flagscale_trace {
// NCCL owns the descriptors and may reuse them immediately. Copy only scalar
// values. The parent is an opaque task ID, never a borrowed context pointer.
struct ChannelUpdate {
  enum Kind { Begin, End, Release } kind;
  uintptr_t handle;
  uintptr_t parent;
  uint64_t timer;
  unsigned channel;
};

// Multiple NCCL threads may produce events. Only the event-lock owner consumes
// them, including the synchronous tail at context destruction and planned stop.
template <size_t Capacity>
class ChannelQueue {
 public:
  static_assert(Capacity > 0);
  static constexpr size_t kBatch = std::min<size_t>(128, Capacity);

  template <class Fail>
  bool push(ChannelUpdate update, Fail on_full) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return false;
    if (tail_ - head_ == Capacity) {
      closed_ = true;
      ready_.notify_one();
      on_full();
      return false;
    }
    ring_[tail_ % Capacity] = update;
    ++tail_;
    if (tail_ - head_ == 1 || tail_ - head_ == kBatch) ready_.notify_one();
    return true;
  }

  bool wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [&] { return head_ != tail_ || closed_; });
    // Coalesce bursts to avoid waking the worker for every GPU event.
    // A finalizer always takes the accepted prefix directly, without waiting.
    if (!closed_ && tail_ - head_ < kBatch)
      ready_.wait_for(lock, std::chrono::microseconds(100),
                      [&] { return closed_ || tail_ - head_ >= kBatch; });
    // A context finalizer can drain the queue while we coalesce.
    return !closed_ || head_ != tail_;
  }

  // Snapshot the accepted prefix. Other communicators can continue posting
  // while one communicator finalizes, without extending its wait indefinitely.
  uint64_t fence(bool close) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (close) {
      closed_ = true;
      ready_.notify_one();
    }
    return tail_;
  }

  size_t take(ChannelUpdate* batch, size_t limit, uint64_t through = UINT64_MAX) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto end = std::min(through, tail_);
    size_t n = 0;
    while (head_ < end && n < limit) batch[n++] = ring_[head_++ % Capacity];
    return n;
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::array<ChannelUpdate, Capacity> ring_;
  uint64_t head_ = 0, tail_ = 0;
  bool closed_ = false;
};
}  // namespace flagscale_trace
