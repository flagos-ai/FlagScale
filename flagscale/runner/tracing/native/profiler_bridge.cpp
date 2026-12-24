// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Built against the official NCCL Profiler v5 SDK. No vendor ABI is copied here.
#include <sys/types.h>
#include <unistd.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <cerrno>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <charconv>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include "profiler.h"
#include "retention_socket.h"
#include "channel_queue.h"

#ifdef FLAGSCALE_TRACE_WITH_CUPTI
void start_graph_trace(const std::string& hostname) noexcept;
void flush_graph_trace() noexcept;
#endif

namespace {
using Getter = uint64_t (*)(const char*, uint64_t, uint64_t*);
struct Context {
  void* delegate = nullptr;
  uint64_t comm = 0;
  int rank = -1, ranks = 0;
};
struct Event;
// Streaming channel callbacks need just the parent and original input.
// The direct delegate also uses this state, embedded in its full Event.
struct ChannelHandle {
  uintptr_t id = 0;
  std::shared_ptr<Event> task;
  unsigned channel = 0;
  uint64_t input_begin = 0;
};
struct Event : ChannelHandle {
  uint64_t type = 0, call = 0, token = 0, count = 0;
  uint64_t revision = 0;
  Context* context = nullptr;
  void* delegate = nullptr;
  std::string api, datatype;
  int peer = -1, expected = 0;
  bool captured = false, stopped = false, invalid = false;
  struct Channel {
    uint64_t begin = 0, end = 0;
    bool end_observed = false;
  };
  std::unordered_map<unsigned, Channel> channels;
};
using Clock = std::chrono::steady_clock;
constexpr auto kSnapshotInterval = std::chrono::milliseconds(50);
constexpr auto kFinishTimeout = std::chrono::milliseconds(250);
constexpr size_t kMaxPendingBytes = 8 * 1024 * 1024;
constexpr size_t kMaxPendingRows = 4096;
constexpr size_t kSnapshotsPerInterval = 128;
struct BridgeState {
  std::mutex mutex;
  std::unordered_map<uintptr_t, std::shared_ptr<Event>> events;
  std::unordered_map<uintptr_t, ChannelHandle> channels;
  std::unordered_set<uintptr_t> dirty;
  // CUDA callbacks enqueue without taking the NCCL event lock.
  std::mutex queue_mutex;
  bool snapshot_requested = false;
  // Transition under both locks. Readers hold either mutex or queue_mutex.
  bool cutoff = false;
  std::condition_variable changed;
  std::deque<std::string> pending;
  size_t pending_bytes = 0, pending_rows = 0, contexts = 0;
  uint64_t submitted = 0, published = 0;
  int fd = -1;
  const char* failure = nullptr;
};
// A publisher blocked in write() can outlive normal NCCL finalization.
BridgeState& bridge = *new BridgeState;
auto& mutex = bridge.mutex;
auto& events = bridge.events;
ncclProfiler_v5_t* delegate = nullptr;
Getter getter = nullptr;
std::atomic<uintptr_t> serial{0};
uint64_t process_token = 0;
size_t peak_events = 0;
static_assert(sizeof(uintptr_t) == sizeof(uint64_t), "Bridge requires 64-bit opaque handles");
constexpr uintptr_t kApiTag = uintptr_t{1} << 63;
constexpr uintptr_t kCapturedTag = uintptr_t{1} << 62;
constexpr uintptr_t kCallMask = kCapturedTag - 1;
std::atomic<bool> broken{false};
bool streaming = false;
using flagscale_trace::ChannelUpdate;
using Updates = flagscale_trace::ChannelQueue<65536>;
// Allocated once for socket collection. The direct Inspector delegate retains
// its original callback thread, synchronous return values and handle lifetime.
Updates* updates = nullptr;
char hostname[256] = {};
// Bound only live task/channel/delegate events. API identities are immutable
// integer tokens, never dereferenced, and do not allocate retained objects.
constexpr size_t kMaxEvents = 262144;
size_t live_events() { return events.size() + bridge.channels.size(); }

std::string quoted(const std::string& text) {
  std::string out = "\"";
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c < 32) out += '?';
    else out += c;
  }
  return out + '"';
}
void invalidate_locked(const char* reason) {
  if (broken) return;
  broken = true;
  bridge.failure = reason;
  bridge.changed.notify_all();
}
void invalidate(const char* reason = "bridge_invalid") {
  std::lock_guard<std::mutex> guard(bridge.queue_mutex);
  invalidate_locked(reason);
}
void schedule_snapshot() {
  std::lock_guard<std::mutex> guard(bridge.queue_mutex);
  bridge.snapshot_requested = true;
  bridge.changed.notify_all();
}
bool write_line(std::string line) {
  std::lock_guard<std::mutex> guard(bridge.queue_mutex);
  if (bridge.fd < 0 || broken || bridge.cutoff) return false;
  line += '\n';
  if (line.size() > kMaxPendingBytes - bridge.pending_bytes ||
      bridge.pending_rows == kMaxPendingRows) {
    invalidate_locked("publisher_queue_full");
    return false;
  }
  const size_t size = line.size();
  bridge.pending.push_back(std::move(line));
  bridge.pending_bytes += size;
  ++bridge.pending_rows;
  ++bridge.submitted;
  bridge.changed.notify_all();
  return true;
}
std::shared_ptr<Event> lookup(void* handle) {
  if (reinterpret_cast<uintptr_t>(handle) & kApiTag) return nullptr;
  auto it = events.find(reinterpret_cast<uintptr_t>(handle));
  return it == events.end() ? nullptr : it->second;
}
void* original(void* handle) {
  auto item = lookup(handle);
  return item ? item->delegate : nullptr;
}
void emit(const std::shared_ptr<Event>& e, const char* observation = nullptr) {
  if (!e || !e->call || broken) return;
  // Formatting holds the same lock as task creation. Reserve once and
  // append integer fields directly to keep this critical section short.
  std::string out;
  out.reserve(512 + 100 * e->channels.size());
  auto number = [&](const char* field, auto value, int base = 10) {
    out += field;
    char digits[32];  // All integer fields fit in 20 decimal or 16 hex digits.
    auto end = std::to_chars(digits, digits + sizeof(digits), value, base).ptr;
    out.append(digits, end);
  };
  out += "{\"record_type\":\"flagscale_profiler_v5_v1\",\"hostname\":";
  out += quoted(hostname);
  number(",\"pid\":", getpid());
  number(",\"process_token\":", e->token);
  number(",\"call_seq\":", e->call);
  number(",\"task_id\":", e->id);
  number(",\"revision\":", ++e->revision);
  number(",\"comm_id\":\"", e->context->comm, 16);
  number("\",\"rank\":", e->context->rank);
  number(",\"nranks\":", e->context->ranks);
  out += ",\"api\":";
  out += quoted(e->api);
  number(",\"count\":", e->count);
  out += ",\"datatype\":";
  out += quoted(e->datatype);
  number(",\"peer\":", e->peer);
  number(",\"expected_channels\":", e->expected);
  out += ",\"graph_captured\":";
  out += (e->captured ? "true" : "false");
  out += ",\"invalid\":";
  out += (e->invalid ? "true" : "false");
  out += ",\"channels\":[";
  bool first = true, invalid_timing = false;
  for (const auto& pair : e->channels) {
    const auto& ch = pair.second;
    if (ch.end_observed && (!ch.begin || ch.end < ch.begin)) invalid_timing = true;
    if (!first) out += ',';
    first = false;
    number("{\"channel_id\":", pair.first);
    number(",\"begin\":", pair.second.begin);
    number(",\"end\":", ch.end);
    if (ch.end_observed && (!ch.begin || ch.end < ch.begin))
      out += ",\"timing_invalid\":true";
    out += '}';
  }
  out += "]";
  if (invalid_timing) out += ",\"timing_invalid\":true";
  if (observation) out += ",\"observation\":" + quoted(observation);
  out += "}";
  write_line(std::move(out));
}
bool finished(const std::shared_ptr<Event>& e) {
  if (e->expected <= 0 || e->channels.size() != size_t(e->expected)) return false;
  for (const auto& p : e->channels)
    // Retire callback handles even when their timers cannot measure duration.
    // The reader independently verifies device completion and graph identity.
    if (!p.second.end_observed) return false;
  return true;
}

void begin_channel(ChannelHandle& e, void* parent, unsigned channel, uint64_t timer) {
  e.input_begin = timer;
  e.task = lookup(parent);
  e.channel = channel;
  if (e.task) {
    auto& channels = e.task->channels;
    auto entry = channels.try_emplace(e.channel);
    if (!entry.second) e.task->invalid = true;
    entry.first->second.begin = timer;
    if (e.task->call && bridge.dirty.insert(e.task->id).second) schedule_snapshot();
  }
}

void end_channel(ChannelHandle& e, uint64_t input_end) {
  if (e.task) {
    auto& channel = e.task->channels.at(e.channel);
    if (channel.end_observed || channel.begin != e.input_begin) e.task->invalid = true;
    channel.end = input_end;
    channel.end_observed = true;
    const bool complete = finished(e.task);
    if (complete || e.task->invalid) {
      bridge.dirty.erase(e.task->id);
      emit(e.task);
    } else if (e.task->call && !broken && bridge.dirty.insert(e.task->id).second) {
      schedule_snapshot();
    }
    if (e.task->stopped && complete) events.erase(e.task->id);
  }
}

// Only the channel path uses bit 62 without the API bit. A delayed stop can
// never match a different task, even after an event has been retired.
bool queued_channel(void* handle) {
  return (reinterpret_cast<uintptr_t>(handle) & (kApiTag | kCapturedTag)) == kCapturedTag;
}

bool post_channel(ChannelUpdate update) {
  if (broken) return false;
  try {
    return updates->push(update, [] { invalidate("channel_queue_full"); });
  } catch (...) {
    invalidate("channel_enqueue_failed");
    return false;
  }
}

// All consumers hold the event lock BEFORE taking a batch. Thus a finalizer
// cannot overtake an already dequeued channel or free its parent mid-update.
size_t process_channels(uint64_t through) {
  ChannelUpdate batch[Updates::kBatch];
  const size_t count = updates->take(batch, Updates::kBatch, through);
  for (size_t i = 0; i < count && !broken; ++i) {
    const auto& item = batch[i];
    if (item.kind == ChannelUpdate::Begin) {
      if (live_events() >= kMaxEvents) {
        invalidate("channel_event_limit");
        break;
      }
      auto& handle = bridge.channels[item.handle];
      handle.id = item.handle;
      begin_channel(handle, reinterpret_cast<void*>(item.parent), item.channel, item.timer);
      peak_events = std::max(peak_events, live_events());
    } else if (item.kind == ChannelUpdate::Release) {
      bridge.channels.erase(item.handle);
    } else {
      auto it = bridge.channels.find(item.handle);
      if (it != bridge.channels.end()) end_channel(it->second, item.timer);
    }
  }
  return count;
}

void channel_worker() noexcept {
  try {
    while (!broken && updates->wait()) {
      std::lock_guard<std::mutex> lock(mutex);
      process_channels(UINT64_MAX);
    }
  } catch (...) { invalidate("channel_worker_failed"); }
}

void drain_channels(bool close, Clock::time_point deadline) {
  if (!updates || broken) return;
  const auto target = updates->fence(close);
  while (!broken && process_channels(target)) {
    if (Clock::now() >= deadline) {
      invalidate("channel_flush_timeout");
      return;
    }
  }
}

bool write_all(int fd, const std::string& line) {
  const char* cursor = line.data();
  size_t remaining = line.size();
  while (remaining) {
    const ssize_t written = streaming ? ::send(fd, cursor, remaining, MSG_NOSIGNAL)
                                      : ::write(fd, cursor, remaining);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) return false;
    cursor += written;
    remaining -= static_cast<size_t>(written);
  }
  return true;
}

// The publisher owns the send order. Close admission under the event lock,
// then cover all dirty snapshots before publishing the cutoff marker.
// Graph rows linearize under queue_mutex; no device synchronization is needed.
void prepare_drain() {
  std::lock_guard<std::mutex> guard(mutex);
  drain_channels(true, Clock::now() + kFinishTimeout);
  if (broken) return;
  for (auto id : bridge.dirty) {
    auto it = events.find(id);
    if (it != events.end()) emit(it->second, "planned_stop_snapshot");
    if (broken) return;
  }
  bridge.dirty.clear();
  std::lock_guard<std::mutex> lock(bridge.queue_mutex);
  bridge.cutoff = true;
  bridge.snapshot_requested = false;
}

void publish() noexcept {
  try {
    flagscale_trace::DrainRequest drain;
    std::deque<std::string> batch;
    std::unique_lock<std::mutex> lock(bridge.queue_mutex);
    auto next_snapshot = Clock::now() + kSnapshotInterval;
    while (!broken) {
      if (!bridge.cutoff && Clock::now() >= drain.next()) {
        lock.unlock();
        if (drain.requested()) prepare_drain();
        lock.lock();
        if (broken) break;
      }
      if (bridge.cutoff && bridge.pending.empty()) {
        // Only a marker read on this same stream can attest to earlier sends.
        const auto rows = bridge.published;
        lock.unlock();
        const std::string marker =
            "{\"record_type\":\"flagscale_bridge_drain_v1\",\"hostname\":" + quoted(hostname)
            + ",\"pid\":" + std::to_string(getpid()) + ",\"rows\":" + std::to_string(rows) + "}\n";
        if (!write_all(bridge.fd, marker)) invalidate("drain_marker_write_failed");
        ::shutdown(bridge.fd, SHUT_WR);
        return;
      }
      if (bridge.snapshot_requested && Clock::now() >= next_snapshot) {
        bridge.snapshot_requested = false;
        lock.unlock();
        {
          std::lock_guard<std::mutex> event_lock(mutex);
          for (size_t n = 0; n < kSnapshotsPerInterval && !bridge.dirty.empty() && !broken; ++n) {
            auto item = bridge.dirty.begin();
            auto task = events.find(*item);
            bridge.dirty.erase(item);
            if (task != events.end()) emit(task->second, "periodic_partial_snapshot");
          }
          if (!bridge.dirty.empty()) schedule_snapshot();
        }
        lock.lock();
        next_snapshot = Clock::now() + kSnapshotInterval;
      }
      if (broken) break;
      if (bridge.pending.empty()) {
        const auto wake = bridge.snapshot_requested ? std::min(next_snapshot, drain.next()) : drain.next();
        if (wake == Clock::time_point::max()) bridge.changed.wait(lock);
        else bridge.changed.wait_until(lock, wake);
        continue;
      }
      batch.swap(bridge.pending);
      const int fd = bridge.fd;
      lock.unlock();
      size_t published_bytes = 0, published_rows = 0;
      for (const auto& line : batch) {
        if (!write_all(fd, line)) break;
        published_bytes += line.size();
        ++published_rows;
      }
      lock.lock();
      bridge.pending_bytes -= published_bytes;
      bridge.pending_rows -= published_rows;
      bridge.published += published_rows;
      if (published_rows != batch.size()) invalidate_locked("publisher_write_failed");
      batch.clear();
      bridge.changed.notify_all();
    }
    const char* failure = bridge.failure;
    bridge.pending.clear();
    lock.unlock();
    if (failure) {
      std::fprintf(stderr, "FlagScale bridge publication stopped: %s\n", failure);
      write_all(bridge.fd, "{\"record_type\":\"flagscale_bridge_error_v1\",\"hostname\":" +
                quoted(hostname) + ",\"pid\":" + std::to_string(getpid()) +
                ",\"reason\":" + quoted(failure) + "}\n");
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(mutex);
    invalidate("publisher_exception");
    std::fputs("FlagScale bridge publisher failed\n", stderr);
  }
}

ncclResult_t init(void** context, uint64_t comm, int* mask, const char* name,
                  int nodes, int ranks, int rank, ncclDebugLogger_t logger) {
  std::lock_guard<std::mutex> guard(mutex);
  try {
    if (broken) { *mask = 0; *context = nullptr; return ncclSuccess; }
    if (bridge.fd < 0) {
      const char* socket = flagscale_trace::collector_path();
      streaming = socket != nullptr;
      const char* path = std::getenv("FLAGSCALE_INSPECTOR_DELEGATE");
      void* lib = path && !streaming ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr;
      delegate = lib ? static_cast<ncclProfiler_v5_t*>(dlsym(lib, "ncclProfiler_v5")) : nullptr;
      getter = reinterpret_cast<Getter>(dlsym(RTLD_DEFAULT, "flagscale_trace_profiler_call_v1"));
      if ((!streaming && (!delegate || delegate->init == init)) || !getter) {
        delegate = nullptr;
        *mask = 0; *context = nullptr; return ncclSuccess;
      }
      gethostname(hostname, sizeof(hostname) - 1);
      const char* dir = std::getenv("NCCL_INSPECTOR_DUMP_DIR");
      if (!dir) { *mask = 0; *context = nullptr; return ncclSuccess; }
      std::string file = std::string(dir) + "/bridge-" + hostname + "-" + std::to_string(getpid()) + ".jsonl";
      bridge.fd = streaming ? flagscale_trace::connect_collector(socket) : ::open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
      if (bridge.fd < 0) { delegate = nullptr; *mask = 0; *context = nullptr; return ncclSuccess; }
      Dl_info library{};
      if (!dladdr(reinterpret_cast<void*>(publish), &library) ||
          !dlopen(library.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE)) {
        ::close(bridge.fd);
        bridge.fd = -1;
        delegate = nullptr;
        *mask = 0; *context = nullptr; return ncclSuccess;
      }
      try {
        if (streaming) {
          updates = new Updates;
          std::thread(channel_worker).detach();
        }
        std::thread(publish).detach();
      } catch (...) {
        if (updates) updates->fence(true);
        ::close(bridge.fd);
        bridge.fd = -1;
        delegate = nullptr;
        throw;
      }
#ifdef FLAGSCALE_TRACE_WITH_CUPTI
      const char* graph = std::getenv("FLAGSCALE_TRACE_CUDA_GRAPH");
      if (graph && std::strcmp(graph, "1") == 0) start_graph_trace(quoted(hostname));
#endif
    }
    auto c = std::make_unique<Context>();
    c->comm = comm; c->rank = rank; c->ranks = ranks;
    if (!delegate) *mask = 0;
    auto result = delegate ? delegate->init(&c->delegate, comm, mask, name, nodes, ranks, rank, logger)
                           : ncclSuccess;
    if (result != ncclSuccess) return result;
    *mask |= ncclProfileCollApi | ncclProfileP2pApi | ncclProfileColl |
             ncclProfileP2p | ncclProfileKernelCh;
    *context = c.release();
    ++bridge.contexts;
    return ncclSuccess;
  } catch (...) { invalidate(); *mask = 0; *context = nullptr; return ncclSuccess; }
}
ncclResult_t start(void* context, void** handle, ncclProfilerEventDescr_v5_t* descr) {
  *handle = nullptr;
  if (context && updates && descr->type == ncclProfileKernelCh) {
    const uintptr_t id = ++serial;
    if (id > kCallMask) { invalidate("channel_handle_limit"); return ncclSuccess; }
    const uintptr_t key = id | kCapturedTag;
    if (post_channel({ChannelUpdate::Begin, key, reinterpret_cast<uintptr_t>(descr->parentObj),
                      descr->kernelCh.pTimer, descr->kernelCh.channelId}))
      *handle = reinterpret_cast<void*>(key);
    return ncclSuccess;
  }
  std::lock_guard<std::mutex> guard(mutex);
  if (!context || broken || bridge.cutoff) return ncclSuccess;
  try {
    if (descr->type == ncclProfileCollApi || descr->type == ncclProfileP2pApi) {
      const bool coll = descr->type == ncclProfileCollApi;
      const char* api = coll ? descr->collApi.func : descr->p2pApi.func;
      const uint64_t count = coll ? descr->collApi.count : descr->p2pApi.count;
      const bool captured = coll ? descr->collApi.graphCaptured : descr->p2pApi.graphCaptured;
      uint64_t token = 0;
      const uint64_t call = getter(api, count, &token);
      if (!call || !token) return ncclSuccess;
      if (call > kCallMask || (process_token && process_token != token)) {
        invalidate(); return ncclSuccess;
      }
      process_token = token;
      // Profiler ABI handles are opaque tokens. Never forward these to the
      // delegate or reuse them; an async task can resolve its API even after
      // the API/group stop callback, without retaining per-API memory.
      *handle = reinterpret_cast<void*>(kApiTag | (captured ? kCapturedTag : 0) | call);
      return ncclSuccess;
    }
    if (live_events() >= kMaxEvents || serial >= kCallMask) {
      invalidate(); return ncclSuccess;
    }
    auto e = std::make_shared<Event>();
    e->context = static_cast<Context*>(context); e->type = descr->type; e->id = ++serial;
    bool task = e->type == ncclProfileColl || e->type == ncclProfileP2p;
    {
      if (task) {
        const auto parent = reinterpret_cast<uintptr_t>(descr->parentObj);
        if (parent & kApiTag) {
          e->call = parent & kCallMask;
          e->token = process_token;
          e->captured = (parent & kCapturedTag) != 0;
        }
        const bool coll = e->type == ncclProfileColl;
        e->api = coll ? descr->coll.func : descr->p2p.func;
        e->count = coll ? descr->coll.count : descr->p2p.count;
        e->datatype = coll ? descr->coll.datatype : descr->p2p.datatype;
        e->expected = coll ? descr->coll.nChannels : descr->p2p.nChannels;
        e->peer = coll ? -1 : descr->p2p.peer;
        // The reader checks these device parameters against the original
        // Probe API, including NCCL's byte encoding for copy collectives.
      }
      if (e->type == ncclProfileKernelCh)
        begin_channel(*e, descr->parentObj, descr->kernelCh.channelId, descr->kernelCh.pTimer);
      auto forwarded = *descr;
      forwarded.parentObj = original(descr->parentObj);
      if (e->type == ncclProfileColl) forwarded.coll.parentGroup = original(descr->coll.parentGroup);
      if (e->type == ncclProfileP2p) forwarded.p2p.parentGroup = original(descr->p2p.parentGroup);
      // The delegate may not implement P2P. Never pass a null P2P parent to
      // its channel callback; the bridge still collects that channel itself.
      if (delegate && (e->type != ncclProfileKernelCh || forwarded.parentObj)) {
        auto result = delegate->startEvent(e->context->delegate, &e->delegate, &forwarded);
        if (result != ncclSuccess) return result;
      }
    }
    *handle = reinterpret_cast<void*>(e->id);
    events.emplace(e->id, e);
    if (live_events() > peak_events) peak_events = live_events();
    if (task) emit(e);
    return ncclSuccess;
  } catch (...) { invalidate(); return ncclSuccess; }
}
ncclResult_t stop(void* handle) {
  if (updates && queued_channel(handle)) {
    post_channel({ChannelUpdate::Release, reinterpret_cast<uintptr_t>(handle), 0, 0, 0});
    return ncclSuccess;
  }
  std::lock_guard<std::mutex> guard(mutex);
  if (bridge.cutoff) return ncclSuccess;
  auto e = lookup(handle);
  if (!e) return ncclSuccess;
  auto result = e->delegate ? delegate->stopEvent(e->delegate) : ncclSuccess;
  e->stopped = true;
  if (e->type != ncclProfileColl && e->type != ncclProfileP2p) events.erase(e->id);
  else if (finished(e)) events.erase(e->id);
  return result;
}
ncclResult_t state(void* handle, ncclProfilerEventState_v5_t state,
                   ncclProfilerEventStateArgs_v5_t* args) {
  if (updates && queued_channel(handle)) {
    if (state == ncclProfilerKernelChStop && args)
      post_channel({ChannelUpdate::End, reinterpret_cast<uintptr_t>(handle), 0, args->kernelCh.pTimer, 0});
    return ncclSuccess;
  }
  std::lock_guard<std::mutex> guard(mutex);
  if (bridge.cutoff) return ncclSuccess;
  auto e = lookup(handle);
  if (!e) return ncclSuccess;
  const bool channel_stop = e->type == ncclProfileKernelCh && args &&
                            state == ncclProfilerKernelChStop;
  const uint64_t input_end = channel_stop ? args->kernelCh.pTimer : 0;
  auto result = e->delegate ? delegate->recordEventState(e->delegate, state, args) : ncclSuccess;
  try {
    if (channel_stop) end_channel(*e, input_end);
  } catch (...) { invalidate(); }
  return result;
}
ncclResult_t finalize(void* context) {
  if (!context) return ncclSuccess;
  auto c = static_cast<Context*>(context);
  // Delegate finalization may wait for callbacks; do not hold our mutex here.
  auto result = delegate ? delegate->finalize(c->delegate) : ncclSuccess;
#ifdef FLAGSCALE_TRACE_WITH_CUPTI
  flush_graph_trace();
#endif
  const auto deadline = Clock::now() + kFinishTimeout;
  std::unique_lock<std::mutex> guard(mutex);
  try {
    drain_channels(false, deadline);
    size_t incomplete = 0;
    for (const auto& item : events) {
      const auto& e = item.second;
      if (!bridge.cutoff && e->context == c && (e->type == ncclProfileColl || e->type == ncclProfileP2p) &&
          !finished(e)) {
        emit(e, "context_finalize");
        ++incomplete;
      }
    }
    write_line("{\"record_type\":\"flagscale_bridge_lifecycle_v1\",\"event\":\"context_finalize\","
               "\"hostname\":" + quoted(hostname) + ",\"pid\":" + std::to_string(getpid()) +
               ",\"incomplete_tasks\":" + std::to_string(incomplete) + "}");
  } catch (...) {
    invalidate("context_finalize_failed");
  }
  for (auto i = events.begin(); i != events.end();) {
    if (i->second->context == c) {
      bridge.dirty.erase(i->first);
      i = events.erase(i);
    } else {
      ++i;
    }
  }
  for (auto i = bridge.channels.begin(); i != bridge.channels.end();) {
    if (!i->second.task || i->second.task->context == c) i = bridge.channels.erase(i);
    else ++i;
  }
  delete c;
  if (--bridge.contexts == 0 && !broken) {
    guard.unlock();
    std::unique_lock<std::mutex> queue_lock(bridge.queue_mutex);
    const auto target = bridge.submitted;
    if (!bridge.changed.wait_until(queue_lock, deadline, [target] {
          return broken || bridge.published >= target;
        })) {
      const auto pending = target - bridge.published;
      invalidate_locked("publisher_flush_timeout");
      queue_lock.unlock();
      std::fprintf(stderr, "FlagScale bridge final publication timed out: %llu rows unconfirmed\n",
                   static_cast<unsigned long long>(pending));
    }
  }
  return result;
}
}  // namespace
#ifdef FLAGSCALE_TRACE_WITH_CUPTI
void publish_graph_row(std::string row) {
  write_line(std::move(row));
}
#endif
extern "C" {
// Read-only diagnostics for bounded-state acceptance and operational checks.
__attribute__((visibility("default"))) void flagscale_profiler_bridge_stats_v1(
    uint64_t* created, size_t* live, size_t* peak) {
  std::lock_guard<std::mutex> guard(mutex);
  if (created) *created = serial;
  if (live) *live = live_events();
  if (peak) *peak = peak_events;
}
__attribute__((visibility("default"))) ncclProfiler_v5_t ncclProfiler_v5 = {
    "FlagScale API-to-task bridge (v5)", init, start, stop, state, finalize};
}
