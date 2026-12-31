// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <nccl.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include "retention_socket.h"

namespace flagscale::tracing {

uint64_t ProfilerProcessToken();
bool ProfilerBridgeEnabled();

constexpr std::size_t kQueueCapacity = 16384;
constexpr std::size_t kMaxBatchSize = 512;

enum class EventKind : uint8_t {
  kProcessStart,
  kCommInit,
  kCommDestroy,
  kNcclCall,
};

struct Event {
  EventKind kind = EventKind::kNcclCall;
  uint64_t timestamp_unix_ns = 0;
  uint64_t timestamp_mono_ns = 0;
  uint64_t comm_seq = 0;
  int64_t comm_api_seq = -1;
  uint64_t call_seq = 0;
  uint64_t count = 0;
  uint64_t stream = 0;
  uint64_t group_id = 0;
  uint64_t group_op_index = 0;
  uint64_t p2p_op_index = 0;
  int comm_rank = -1;
  int comm_nranks = 0;
  int datatype = -1;
  int op = -1;
  int root = -1;
  int peer = -1;
  int result = 0;
  char api[32] = {};
  char phase[8] = {};
  char comm_uid_hash[17] = {};
  char comm_inspector_id[17] = {};
  char result_name[32] = {};
};

uint64_t clock_ns(clockid_t clock_id) {
  timespec value{};
  if (::clock_gettime(clock_id, &value) != 0) return 0;
  return static_cast<uint64_t>(value.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(value.tv_nsec);
}

int env_int(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  char* end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0') return fallback;
  return static_cast<int>(parsed);
}

bool env_enabled(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) return false;
  return std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 ||
         std::strcmp(value, "TRUE") == 0 || std::strcmp(value, "yes") == 0;
}

void copy_text(char* destination, std::size_t size, const char* source) {
  if (size == 0) return;
  if (source == nullptr) source = "";
  std::snprintf(destination, size, "%s", source);
}

std::string json_string(const char* value) {
  std::string output;
  output.push_back('"');
  if (value != nullptr) {
    for (const unsigned char ch : std::string(value)) {
      switch (ch) {
        case '"': output += "\\\""; break;
        case '\\': output += "\\\\"; break;
        case '\b': output += "\\b"; break;
        case '\f': output += "\\f"; break;
        case '\n': output += "\\n"; break;
        case '\r': output += "\\r"; break;
        case '\t': output += "\\t"; break;
        default:
          if (ch < 0x20) {
            char escaped[7] = {};
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", ch);
            output += escaped;
          } else {
            output.push_back(static_cast<char>(ch));
          }
      }
    }
  }
  output.push_back('"');
  return output;
}

const char* result_name(ncclResult_t result) {
  // NCCL keeps these public result values stable across the versions supported
  // by FlagScale. Avoid a direct ncclGetErrorString reference here because
  // PyTorch may load its bundled NCCL with RTLD_LOCAL.
  switch (static_cast<int>(result)) {
    case 0: return "ncclSuccess";
    case 1: return "ncclUnhandledCudaError";
    case 2: return "ncclSystemError";
    case 3: return "ncclInternalError";
    case 4: return "ncclInvalidArgument";
    case 5: return "ncclInvalidUsage";
    case 6: return "ncclRemoteError";
    case 7: return "ncclInProgress";
    default: return "ncclUnknownError";
  }
}

uint64_t hash_unique_id(const ncclUniqueId& unique_id) {
  constexpr uint64_t kOffset = 14695981039346656037ULL;
  constexpr uint64_t kPrime = 1099511628211ULL;
  uint64_t hash = kOffset;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&unique_id);
  for (std::size_t index = 0; index < sizeof(unique_id); ++index) {
    hash ^= bytes[index];
    hash *= kPrime;
  }
  return hash;
}

// NCCL 2.27/2.28 communicator IDs use this byte-mixing algorithm
// (src/include/bitops.h getHash). Keep the existing FNV identity unchanged.
uint64_t inspector_unique_id_hash(const ncclUniqueId& unique_id) {
  uint64_t first = 1 ^ sizeof(unique_id);
  uint64_t second = 1;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&unique_id);
  for (std::size_t offset = 0; offset < sizeof(unique_id); offset += sizeof(uint64_t)) {
    first += second;
    second ^= first;
    first ^= first >> 31;
    first *= 0x9de62bbc8cef3ce3ULL;
    second ^= second >> 32;
    second *= 0x485cd6311b599e79ULL;
    uint64_t word = 0;
    const std::size_t remaining = sizeof(unique_id) - offset;
    std::memcpy(&word, bytes + offset,
                remaining < sizeof(word) ? remaining : sizeof(word));
    first += word;
  }
  first ^= first >> 31;
  first *= 0xbac3bd562846de6bULL;
  first += second;
  first ^= first >> 32;
  return first * 0x995a187a14e7b445ULL;
}

void format_hash(uint64_t hash, char output[17]) {
  std::snprintf(output, 17, "%016llx", static_cast<unsigned long long>(hash));
}

// Inspector numbers collectives separately for each API on each communicator.
// The original mixed-API sequence remains the H1/H2 alignment key.
int InspectorApiIndex(const char* api) {
  if (std::strcmp(api, "ncclAllReduce") == 0) return 0;
  if (std::strcmp(api, "ncclAllGather") == 0) return 1;
  if (std::strcmp(api, "ncclReduceScatter") == 0) return 2;
  if (std::strcmp(api, "ncclBroadcast") == 0) return 3;
  if (std::strcmp(api, "ncclReduce") == 0) return 4;
  return -1;
}

struct CommState {
  uintptr_t handle = 0;
  int rank = -1;
  int nranks = 0;
  char uid_hash[17] = {};
  char inspector_uid_hash[17] = {};
  // P2P calls do not involve every communicator rank, so they must not shift the
  // collective sequence used for cross-rank collective alignment.
  std::atomic<uint64_t> next_collective_sequence{0};
  std::atomic<uint64_t> next_inspector_sequences[5];
  std::atomic<bool> inspector_sequence_valid[5];
  std::atomic<uint64_t> next_p2p_sequence{0};
  std::unique_ptr<std::atomic<uint64_t>[]> next_send_sequences;
  std::unique_ptr<std::atomic<uint64_t>[]> next_recv_sequences;
  std::atomic<bool> active{true};
};

class CommRegistry {
 public:
  CommState* Register(ncclComm_t comm, int rank, int nranks, const ncclUniqueId& unique_id) {
    if (comm == nullptr) return nullptr;
    auto state = std::make_unique<CommState>();
    state->handle = reinterpret_cast<uintptr_t>(comm);
    state->rank = rank;
    state->nranks = nranks;
    for (int index = 0; index < 5; ++index) {
      state->next_inspector_sequences[index].store(0);
      state->inspector_sequence_valid[index].store(true);
    }
    if (nranks > 0) {
      state->next_send_sequences = std::make_unique<std::atomic<uint64_t>[]>(nranks);
      state->next_recv_sequences = std::make_unique<std::atomic<uint64_t>[]>(nranks);
      for (int peer = 0; peer < nranks; ++peer) {
        state->next_send_sequences[peer].store(0);
        state->next_recv_sequences[peer].store(0);
      }
    }
    format_hash(hash_unique_id(unique_id), state->uid_hash);
    format_hash(inspector_unique_id_hash(unique_id), state->inspector_uid_hash);
    CommState* pointer = state.get();
    std::lock_guard<std::mutex> lock(mutex_);
    const auto existing = active_.find(state->handle);
    if (existing != active_.end()) existing->second->active.store(false);
    storage_.push_back(std::move(state));
    active_[pointer->handle] = pointer;
    return pointer;
  }

  CommState* Find(ncclComm_t comm) {
    if (comm == nullptr) return nullptr;
    const uintptr_t handle = reinterpret_cast<uintptr_t>(comm);
    thread_local uintptr_t cached_handle = 0;
    thread_local CommState* cached_state = nullptr;
    if (cached_handle == handle && cached_state != nullptr && cached_state->active.load()) {
      return cached_state;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = active_.find(handle);
    if (found == active_.end()) return nullptr;
    cached_handle = handle;
    cached_state = found->second;
    return cached_state;
  }

  CommState* Remove(ncclComm_t comm) {
    if (comm == nullptr) return nullptr;
    const uintptr_t handle = reinterpret_cast<uintptr_t>(comm);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = active_.find(handle);
    if (found == active_.end()) return nullptr;
    CommState* state = found->second;
    state->active.store(false);
    active_.erase(found);
    return state;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<uintptr_t, CommState*> active_;
  std::vector<std::unique_ptr<CommState>> storage_;
};

class Runtime {
 public:
  static Runtime& Instance() {
    // Deliberately keep the runtime alive until the process is reclaimed by the OS.
    // A normal static destructor would have to join the writer thread; if the trace
    // filesystem is unhealthy, that diagnostic join could delay training shutdown.
    static Runtime* runtime = new Runtime();
    return *runtime;
  }

  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  bool enabled() const { return enabled_; }
  int rank() const { return rank_; }
  CommRegistry& comms() { return comms_; }
  uint64_t NextCallSequence() { return next_call_sequence_.fetch_add(1); }
  uint64_t NextGroupId() { return next_group_id_.fetch_add(1) + 1; }

  void Enqueue(const Event& event) {
    if (!enabled_) return;
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      if (planned_cutoff_) return;
      if (stopping_.load() || queue_size_ == kQueueCapacity) {
        dropped_events_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      queue_[queue_tail_] = event;
      queue_tail_ = (queue_tail_ + 1) % kQueueCapacity;
      ++queue_size_;
    }
    queue_cv_.notify_one();
  }

 private:
  Runtime() noexcept {
    try {
      if (!env_enabled("FLAGSCALE_TRACE_ENABLE")) return;
      const char* rank_value = std::getenv("RANK");
      const char* trace_dir = std::getenv("FLAGSCALE_TRACE_DIR");
      const char* run_id = std::getenv("FLAGSCALE_TRACE_RUN_ID");
      // The torchrun parent also inherits LD_PRELOAD. Only worker processes have RANK.
      if (rank_value == nullptr || trace_dir == nullptr || run_id == nullptr) return;

      rank_ = env_int("RANK", -1);
      if (rank_ < 0) return;
      local_rank_ = env_int("LOCAL_RANK", -1);
      world_size_ = env_int("WORLD_SIZE", 0);
      run_id_ = run_id;
      trace_dir_ = trace_dir;
      char hostname[256] = {};
      if (::gethostname(hostname, sizeof(hostname) - 1) == 0) hostname_ = hostname;

      // The launch script creates the directory before LD_PRELOAD reaches workers.
      // Keep directory and file I/O off the loader thread.
      file_path_ = trace_dir_ + "/rank_" + std::to_string(rank_) + "_pid_" +
                   std::to_string(static_cast<long long>(::getpid())) + ".jsonl";
      enabled_ = true;

      // This process is the training rank selected by torchrun. Keep tracing active
      // in the current process, but do not let later exec'd helpers inherit the
      // activation flag. They also inherit RANK and LD_PRELOAD, and would otherwise
      // create empty per-rank trace files even though they never call NCCL.
      (void)::unsetenv("FLAGSCALE_TRACE_ENABLE");
      owner_ = ::getpid();
      worker_ = std::thread(&Runtime::WorkerLoop, this);
      // Use a process-exit hook, never a blocking static destructor. A forked
      // helper has no writer and may have inherited a locked queue.
      if (std::atexit([] { Runtime::Instance().DrainAtExit(); }) != 0)
        std::fprintf(stderr, "FlagScale trace exit hook unavailable\n");
    } catch (...) {
      // Tracing is diagnostic-only. Failure to allocate or start its worker must not
      // prevent the training process from loading.
      enabled_ = false;
    }
  }

  void DrainAtExit() noexcept {
    if (!enabled_ || ::getpid() != owner_) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    stopping_.store(true);
    queue_cv_.notify_one();
    // The worker may be blocked on a shared filesystem or a stalled recorder.
    // Never join it here. A missing final status is visible to the reader.
    while (!writer_done_.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      queue_cv_.notify_one();
    }
    if (!writer_done_.load())
      std::fprintf(stderr, "FlagScale probe exit deadline exceeded; trace may be incomplete\n");
  }

  Event MakeProcessStart() const {
    Event event;
    event.kind = EventKind::kProcessStart;
    event.timestamp_unix_ns = clock_ns(CLOCK_REALTIME);
    event.timestamp_mono_ns = clock_ns(CLOCK_MONOTONIC);
    return event;
  }

  void WorkerLoop() noexcept {
    try {
      WorkerLoopImpl();
    } catch (...) {
      // Never let a logging/allocation exception terminate the training process.
    }
    writer_done_.store(true);
  }

  void WorkerLoopImpl() {
    const char* socket = flagscale_trace::collector_path();
    streaming_ = socket != nullptr;
    const int fd = streaming_ ? flagscale_trace::connect_collector(socket)
                              : ::open(file_path_.c_str(), O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) {
      std::fprintf(stderr, "FlagScale trace source unavailable: errno=%d\n", errno);
      return;
    }
    WriteEvent(fd, MakeProcessStart());
    WriteProbeStatus(fd, 0);

    const auto sync_period = std::chrono::milliseconds(
        std::max(1, env_int("FLAGSCALE_TRACE_SYNC_INTERVAL_MS", 1000)));
    auto next_sync = std::chrono::steady_clock::now() + sync_period;
    std::vector<Event> batch;
    batch.reserve(kMaxBatchSize);
    uint64_t reported_drops = 0;

    flagscale_trace::DrainRequest drain;
    while (!stopping_.load()) {
      if (drain.requested()) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        planned_cutoff_ = true;
        stopping_.store(true);
        break;
      }
      batch.clear();
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_.wait_until(lock, std::min(next_sync, drain.next()),
                             [this] { return queue_size_ > 0 || stopping_.load(); });
        while (queue_size_ > 0 && batch.size() < kMaxBatchSize) {
          batch.push_back(queue_[queue_head_]);
          queue_head_ = (queue_head_ + 1) % kQueueCapacity;
          --queue_size_;
        }
      }
      for (const Event& event : batch) WriteEvent(fd, event);
      const uint64_t drops = dropped_events_.load(std::memory_order_relaxed);
      if (drops != reported_drops) {
        WriteProbeStatus(fd, drops);
        reported_drops = drops;
      }
      if (std::chrono::steady_clock::now() >= next_sync) {
        if (write_errors_ || sync_errors_) WriteProbeStatus(fd, drops);
        if (dirty_) Publish(fd);
        next_sync = std::chrono::steady_clock::now() + sync_period;
      }
    }

    while (true) {
      batch.clear();
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        while (queue_size_ > 0 && batch.size() < kMaxBatchSize) {
          batch.push_back(queue_[queue_head_]);
          queue_head_ = (queue_head_ + 1) % kQueueCapacity;
          --queue_size_;
        }
      }
      if (batch.empty()) break;
      for (const Event& event : batch) WriteEvent(fd, event);
    }
    Publish(fd);
    WriteProbeStatus(fd, dropped_events_.load(), true);
    if (planned_cutoff_) ::shutdown(fd, SHUT_WR);
    ::close(fd);
  }

  void Publish(int fd) {
    if (streaming_) { dirty_ = false; return; }
    int result;
    do { result = ::fsync(fd); } while (result < 0 && errno == EINTR);
    if (result < 0) {
      ++sync_errors_;
      last_sync_errno_ = errno;
      std::fprintf(stderr, "FlagScale trace fsync failed: errno=%d\n", last_sync_errno_);
    } else {
      dirty_ = false;
      last_sync_errno_ = 0;
    }
  }

  void WriteAll(int fd, const std::string& line) const {
    // A Unix stream cannot be resumed after a partial record. Report its first
    // failure once; repeated logging here would flood training stderr.
    if (streaming_ && write_errors_ != 0) return;
    const char* cursor = line.data();
    std::size_t remaining = line.size();
    while (remaining > 0) {
      const ssize_t written = streaming_ ? ::send(fd, cursor, remaining, MSG_NOSIGNAL)
                                         : ::write(fd, cursor, remaining);
      if (written < 0 && errno == EINTR) continue;
      if (written <= 0) {
        ++write_errors_;
        last_write_errno_ = written < 0 ? errno : EIO;
        std::fprintf(stderr, "FlagScale trace write failed: errno=%d\n", last_write_errno_);
        return;
      }
      dirty_ = true;
      cursor += written;
      remaining -= static_cast<std::size_t>(written);
    }
    ++written_rows_;
  }

  std::string CommonJsonPrefix(const char* event_name, uint64_t unix_ns,
                               uint64_t mono_ns) const {
    std::string line = "{\"schema_version\":1,\"event\":" + json_string(event_name);
    line += ",\"run_id\":" + json_string(run_id_.c_str());
    line += ",\"timestamp_unix_ns\":" + std::to_string(unix_ns);
    line += ",\"timestamp_mono_ns\":" + std::to_string(mono_ns);
    line += ",\"hostname\":" + json_string(hostname_.c_str());
    line += ",\"rank\":" + std::to_string(rank_);
    line += ",\"local_rank\":" + std::to_string(local_rank_);
    line += ",\"world_size\":" + std::to_string(world_size_);
    line += ",\"pid\":" + std::to_string(static_cast<long long>(::getpid()));
    return line;
  }

  void WriteProbeStatus(int fd, uint64_t dropped_events, bool finished = false) const {
    const uint64_t unix_ns = clock_ns(CLOCK_REALTIME);
    const uint64_t mono_ns = clock_ns(CLOCK_MONOTONIC);
    std::string line = CommonJsonPrefix("probe_status", unix_ns, mono_ns);
    line += finished ? ",\"producer_finished\":true" : ",\"producer_finished\":false";
    if (finished && planned_cutoff_) {
      line += ",\"planned_cutoff\":true,\"rows\":" + std::to_string(written_rows_);
    }
    line += ",\"dropped_events\":" + std::to_string(dropped_events);
    line += ",\"write_errors\":" + std::to_string(write_errors_);
    line += ",\"sync_errors\":" + std::to_string(sync_errors_);
    line += ",\"last_write_errno\":" + std::to_string(last_write_errno_);
    line += ",\"last_sync_errno\":" + std::to_string(last_sync_errno_);
    line += "}\n";
    WriteAll(fd, line);
  }

  void WriteEvent(int fd, const Event& event) const {
    const char* event_name = "nccl_call";
    if (event.kind == EventKind::kProcessStart) event_name = "process_start";
    if (event.kind == EventKind::kCommInit) event_name = "comm_init";
    if (event.kind == EventKind::kCommDestroy) event_name = "comm_destroy";

    std::string line =
        CommonJsonPrefix(event_name, event.timestamp_unix_ns, event.timestamp_mono_ns);
    if (event.kind == EventKind::kProcessStart) {
      line += ",\"producer_finished\":false";
    } else {
      line += ",\"api\":" + json_string(event.api);
      line += ",\"phase\":" + json_string(event.phase);
      line += ",\"comm_uid_hash\":" + json_string(event.comm_uid_hash);
      line += ",\"comm_inspector_id\":" + json_string(event.comm_inspector_id);
      line += ",\"comm_rank\":" + std::to_string(event.comm_rank);
      line += ",\"comm_nranks\":" + std::to_string(event.comm_nranks);
      line += ",\"comm_seq\":" + std::to_string(event.comm_seq);
      line += ",\"comm_api_seq\":" + std::to_string(event.comm_api_seq);
      line += ",\"call_seq\":" + std::to_string(event.call_seq);
      if (ProfilerBridgeEnabled()) {
        line += ",\"profiler_bridge\":true";
        line += ",\"profiler_process_token\":" + std::to_string(ProfilerProcessToken());
      }
      line += ",\"count\":" + std::to_string(event.count);
      line += ",\"datatype\":" + std::to_string(event.datatype);
      line += ",\"op\":" + std::to_string(event.op);
      line += ",\"root\":" + std::to_string(event.root);
      line += ",\"peer\":" + std::to_string(event.peer);
      line += ",\"stream\":" + std::to_string(event.stream);
      line += ",\"group_id\":" + std::to_string(event.group_id);
      line += ",\"group_op_index\":" + std::to_string(event.group_op_index);
      line += ",\"p2p_op_index\":" + std::to_string(event.p2p_op_index);
      if (std::strcmp(event.api, "ncclSend") == 0 ||
          std::strcmp(event.api, "ncclRecv") == 0) {
        line += ",\"p2p_op_index_scope\":\"peer_direction\"";
      }
      line += ",\"result\":" + std::to_string(event.result);
      line += ",\"result_name\":" + json_string(event.result_name);
    }
    line += "}\n";
    WriteAll(fd, line);
  }

  // Accessed exclusively by the background writer.
  bool streaming_ = false;
  mutable bool dirty_ = false;
  mutable uint64_t written_rows_ = 0;
  mutable uint64_t write_errors_ = 0;
  mutable int last_write_errno_ = 0;
  uint64_t sync_errors_ = 0;
  int last_sync_errno_ = 0;
  bool enabled_ = false;
  int rank_ = -1;
  int local_rank_ = -1;
  int world_size_ = 0;
  std::string run_id_;
  std::string trace_dir_;
  std::string file_path_;
  std::string hostname_;

  CommRegistry comms_;
  pid_t owner_ = 0;
  std::atomic<bool> writer_done_{false};
  std::atomic<bool> stopping_{false};
  std::thread worker_;
  std::atomic<uint64_t> next_call_sequence_{0};
  std::atomic<uint64_t> next_group_id_{0};
  std::atomic<uint64_t> dropped_events_{0};

  bool planned_cutoff_ = false;  // Set by the writer while holding queue_mutex_.
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  // Event initializes all fields. Extra braces make GCC 11 expand 16K initializers.
  Event queue_[kQueueCapacity];
  std::size_t queue_head_ = 0;
  std::size_t queue_tail_ = 0;
  std::size_t queue_size_ = 0;
};

// Versioned thread-local identity consumed synchronously by Profiler API callbacks.
struct ProfilerCall {
  uint64_t sequence = 0;
  uint64_t count = 0;
  const char* api = nullptr;
};
thread_local ProfilerCall profiler_call;
uint64_t ProfilerProcessToken() {
  static const uint64_t token = clock_ns(CLOCK_MONOTONIC);
  return token;
}
bool ProfilerBridgeEnabled() {
  const char* value = std::getenv("FLAGSCALE_TRACE_PROFILER_BRIDGE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}
class ScopedProfilerCall {
 public:
  ScopedProfilerCall(uint64_t sequence, const char* api, uint64_t count)
      : previous_(profiler_call) { profiler_call = {sequence, count, api}; }
  ~ScopedProfilerCall() { profiler_call = previous_; }
 private:
  ProfilerCall previous_;
};

thread_local uint64_t current_group_id = 0;
thread_local uint64_t current_group_op_index = 0;
thread_local unsigned int group_depth = 0;

Event MakeBaseEvent(EventKind kind, const char* api, const char* phase) {
  Event event;
  event.kind = kind;
  event.timestamp_unix_ns = clock_ns(CLOCK_REALTIME);
  event.timestamp_mono_ns = clock_ns(CLOCK_MONOTONIC);
  event.call_seq = Runtime::Instance().NextCallSequence();
  event.group_id = current_group_id;
  copy_text(event.api, sizeof(event.api), api);
  copy_text(event.phase, sizeof(event.phase), phase);
  return event;
}

struct CallContext {
  CommState* comm = nullptr;
  uint64_t comm_seq = 0;
  uint64_t call_seq = 0;
  uint64_t group_id = 0;
  uint64_t group_op_index = 0;
  uint64_t p2p_op_index = 0;
  int64_t comm_api_seq = -1;
};

CallContext BeginCall(const char* api, ncclComm_t comm, std::size_t count,
                      ncclDataType_t datatype, int op, int root, int peer,
                      cudaStream_t stream, bool is_p2p = false) noexcept {
  try {
    Runtime& runtime = Runtime::Instance();
    Event event = MakeBaseEvent(EventKind::kNcclCall, api, "enter");
    CommState* state = runtime.comms().Find(comm);
    if (state != nullptr) {
      event.comm_seq = is_p2p ? state->next_p2p_sequence.fetch_add(1)
                              : state->next_collective_sequence.fetch_add(1);
      const int api_index = InspectorApiIndex(api);
      // Group tasks may be reordered before profiler sequence assignment.
      // Invalidate inference for this API on this communicator, including
      // subsequent calls: a group failure/capture can also change consumption.
      // H1/H2's original counters remain independent and unchanged.
      if (current_group_id != 0 && api_index >= 0) {
        state->inspector_sequence_valid[api_index].store(false);
      }
      // Empty calls return before NCCL's profiler enqueue path. Single-rank
      // calls do not provide device work and must not borrow another record.
      if (!is_p2p && count > 0 && state->nranks > 1 && api_index >= 0 &&
          state->inspector_sequence_valid[api_index].load()) {
        event.comm_api_seq = static_cast<int64_t>(
            state->next_inspector_sequences[api_index].fetch_add(1));
      }
      event.comm_rank = state->rank;
      event.comm_nranks = state->nranks;
      copy_text(event.comm_uid_hash, sizeof(event.comm_uid_hash), state->uid_hash);
      copy_text(event.comm_inspector_id, sizeof(event.comm_inspector_id),
                state->inspector_uid_hash);
    }
    if (is_p2p) {
      event.p2p_op_index = event.comm_seq;
      if (state != nullptr && peer >= 0 && peer < state->nranks) {
        auto& peer_sequence = std::strcmp(api, "ncclSend") == 0
                                  ? state->next_send_sequences[peer]
                                  : state->next_recv_sequences[peer];
        event.p2p_op_index = peer_sequence.fetch_add(1);
      }
      if (current_group_id != 0) event.group_op_index = current_group_op_index++;
    }
    event.count = static_cast<uint64_t>(count);
    event.datatype = static_cast<int>(datatype);
    event.op = op;
    event.root = root;
    event.peer = peer;
    event.stream = reinterpret_cast<uintptr_t>(stream);
    runtime.Enqueue(event);
    return CallContext{state, event.comm_seq, event.call_seq, event.group_id,
                       event.group_op_index, event.p2p_op_index, event.comm_api_seq};
  } catch (...) {
    return {};
  }
}

void EndCall(const char* api, const CallContext& context, ncclResult_t result,
             std::size_t count, ncclDataType_t datatype, int op, int root,
             int peer, cudaStream_t stream) noexcept {
  try {
    Runtime& runtime = Runtime::Instance();
    Event event = MakeBaseEvent(EventKind::kNcclCall, api, "exit");
    event.call_seq = context.call_seq;
    event.comm_seq = context.comm_seq;
    event.comm_api_seq = context.comm_api_seq;
    event.group_id = context.group_id;
    event.group_op_index = context.group_op_index;
    event.p2p_op_index = context.p2p_op_index;
    if (context.comm != nullptr) {
      const int api_index = InspectorApiIndex(api);
      if (api_index >= 0 && result != ncclSuccess && static_cast<int>(result) != 7) {
        // A failed API may not consume a profiler sequence. Subsequent calls
        // stay unknown instead of guessing an offset after the failure.
        context.comm->inspector_sequence_valid[api_index].store(false);
      }
      event.comm_rank = context.comm->rank;
      event.comm_nranks = context.comm->nranks;
      copy_text(event.comm_uid_hash, sizeof(event.comm_uid_hash), context.comm->uid_hash);
      copy_text(event.comm_inspector_id, sizeof(event.comm_inspector_id),
                context.comm->inspector_uid_hash);
    }
    event.count = static_cast<uint64_t>(count);
    event.datatype = static_cast<int>(datatype);
    event.op = op;
    event.root = root;
    event.peer = peer;
    event.stream = reinterpret_cast<uintptr_t>(stream);
    event.result = static_cast<int>(result);
    copy_text(event.result_name, sizeof(event.result_name), result_name(result));
    runtime.Enqueue(event);
  } catch (...) {
  }
}

void RecordCommInit(const char* api, ncclComm_t comm, int nranks,
                    const ncclUniqueId& unique_id, int comm_rank,
                    ncclResult_t result) noexcept {
  try {
    Runtime& runtime = Runtime::Instance();
    Event event = MakeBaseEvent(EventKind::kCommInit, api, "exit");
    event.comm_rank = comm_rank;
    event.comm_nranks = nranks;
    event.result = static_cast<int>(result);
    copy_text(event.result_name, sizeof(event.result_name), result_name(result));
    format_hash(hash_unique_id(unique_id), event.comm_uid_hash);
    format_hash(inspector_unique_id_hash(unique_id), event.comm_inspector_id);
    if (result == ncclSuccess && comm != nullptr) {
      runtime.comms().Register(comm, comm_rank, nranks, unique_id);
    }
    runtime.Enqueue(event);
  } catch (...) {
  }
}

template <typename Function>
Function LoadNext(const char* name) {
  void* symbol = ::dlsym(RTLD_NEXT, name);
  if (symbol != nullptr) return reinterpret_cast<Function>(symbol);

  // PyTorch commonly opens its bundled NCCL with RTLD_LOCAL. Such symbols are not
  // visible through RTLD_NEXT even though libtorch can call our preloaded wrapper.
  // Resolve directly from the NCCL handle in that case.
  static void* nccl_handle = []() noexcept -> void* {
    void* handle = ::dlopen("libnccl.so.2", RTLD_LAZY | RTLD_NOLOAD);
    if (handle == nullptr) handle = ::dlopen("libnccl.so", RTLD_LAZY | RTLD_NOLOAD);
    if (handle == nullptr) handle = ::dlopen("libnccl.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (handle == nullptr) handle = ::dlopen("libnccl.so", RTLD_LAZY | RTLD_LOCAL);
    return handle;
  }();
  if (nccl_handle == nullptr) return nullptr;
  return reinterpret_cast<Function>(::dlsym(nccl_handle, name));
}

}  // namespace flagscale::tracing

__attribute__((constructor)) static void flagscale_nccl_probe_initialize() {
  // Initialize only NCCL event tracing. Rank liveness is provided by the independent
  // libflagscale_rank_heartbeat.so component when requested.
  try {
    (void)flagscale::tracing::Runtime::Instance();
  } catch (...) {
  }
}

#define FLAGSCALE_EXPORT extern "C" __attribute__((visibility("default")))

FLAGSCALE_EXPORT uint64_t flagscale_trace_graph_call_v1(uint64_t* process_token) {
  const auto& current = flagscale::tracing::profiler_call;
  if (!process_token || !current.api || !current.sequence ||
      !flagscale::tracing::ProfilerBridgeEnabled()) return 0;
  *process_token = flagscale::tracing::ProfilerProcessToken();
  return current.sequence;
}

// Returns zero when called outside the matching intercepted API.
FLAGSCALE_EXPORT uint64_t flagscale_trace_profiler_call_v1(
    const char* api, uint64_t count, uint64_t* process_token) {
  const auto& current = flagscale::tracing::profiler_call;
  if (!api || !process_token || !current.api || current.count != count ||
      std::strncmp(current.api, "nccl", 4) != 0 ||
      std::strcmp(current.api + 4, api) != 0 ||
      !flagscale::tracing::ProfilerBridgeEnabled()) return 0;
  *process_token = flagscale::tracing::ProfilerProcessToken();
  return current.sequence;
}

using flagscale::tracing::BeginCall;
using flagscale::tracing::CallContext;
using flagscale::tracing::EndCall;
using flagscale::tracing::Event;
using flagscale::tracing::EventKind;
using flagscale::tracing::LoadNext;
using flagscale::tracing::MakeBaseEvent;
using flagscale::tracing::RecordCommInit;
using flagscale::tracing::Runtime;

FLAGSCALE_EXPORT ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks,
                                               ncclUniqueId comm_id, int rank) {
  using Function = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int);
  static Function real_function = LoadNext<Function>("ncclCommInitRank");
  if (real_function == nullptr) return ncclInternalError;
  const ncclResult_t result = real_function(comm, nranks, comm_id, rank);
  RecordCommInit("ncclCommInitRank", comm != nullptr ? *comm : nullptr, nranks,
                 comm_id, rank, result);
  return result;
}

#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21400
FLAGSCALE_EXPORT ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks,
                                                     ncclUniqueId comm_id, int rank,
                                                     ncclConfig_t* config) {
  using Function = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int, ncclConfig_t*);
  static Function real_function = LoadNext<Function>("ncclCommInitRankConfig");
  if (real_function == nullptr) return ncclInternalError;
  const ncclResult_t result = real_function(comm, nranks, comm_id, rank, config);
  RecordCommInit("ncclCommInitRankConfig", comm != nullptr ? *comm : nullptr,
                 nranks, comm_id, rank, result);
  return result;
}
#endif

FLAGSCALE_EXPORT ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  using Function = ncclResult_t (*)(ncclComm_t);
  static Function real_function = LoadNext<Function>("ncclCommDestroy");
  if (real_function == nullptr) return ncclInternalError;
  const ncclResult_t result = real_function(comm);
  try {
    auto* state = Runtime::Instance().comms().Find(comm);
    Event event = MakeBaseEvent(EventKind::kCommDestroy, "ncclCommDestroy", "exit");
    event.result = static_cast<int>(result);
    flagscale::tracing::copy_text(
        event.result_name, sizeof(event.result_name),
        flagscale::tracing::result_name(result));
    if (state != nullptr) {
      event.comm_rank = state->rank;
      event.comm_nranks = state->nranks;
      std::snprintf(event.comm_uid_hash, sizeof(event.comm_uid_hash), "%s", state->uid_hash);
      flagscale::tracing::copy_text(event.comm_inspector_id, sizeof(event.comm_inspector_id),
                state->inspector_uid_hash);
    }
    Runtime::Instance().Enqueue(event);
    if (result == ncclSuccess) Runtime::Instance().comms().Remove(comm);
  } catch (...) {
  }
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclAllReduce(const void* send_buffer, void* receive_buffer,
                                            size_t count, ncclDataType_t datatype,
                                            ncclRedOp_t op, ncclComm_t comm,
                                            cudaStream_t stream) {
  using Function = ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t,
                                    ncclRedOp_t, ncclComm_t, cudaStream_t);
  static Function real_function = LoadNext<Function>("ncclAllReduce");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context = BeginCall("ncclAllReduce", comm, count, datatype,
                                        static_cast<int>(op), -1, -1, stream);
  flagscale::tracing::ScopedProfilerCall scope(context.call_seq, "ncclAllReduce", count);
  const ncclResult_t result =
      real_function(send_buffer, receive_buffer, count, datatype, op, comm, stream);
  EndCall("ncclAllReduce", context, result, count, datatype, static_cast<int>(op),
          -1, -1, stream);
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclAllGather(const void* send_buffer, void* receive_buffer,
                                            size_t send_count, ncclDataType_t datatype,
                                            ncclComm_t comm, cudaStream_t stream) {
  using Function = ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t,
                                    ncclComm_t, cudaStream_t);
  static Function real_function = LoadNext<Function>("ncclAllGather");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context =
      BeginCall("ncclAllGather", comm, send_count, datatype, -1, -1, -1, stream);
  flagscale::tracing::ScopedProfilerCall scope(context.call_seq, "ncclAllGather", send_count);
  const ncclResult_t result =
      real_function(send_buffer, receive_buffer, send_count, datatype, comm, stream);
  EndCall("ncclAllGather", context, result, send_count, datatype, -1, -1, -1,
          stream);
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclReduceScatter(const void* send_buffer,
                                                void* receive_buffer, size_t receive_count,
                                                ncclDataType_t datatype, ncclRedOp_t op,
                                                ncclComm_t comm, cudaStream_t stream) {
  using Function = ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t,
                                    ncclRedOp_t, ncclComm_t, cudaStream_t);
  static Function real_function = LoadNext<Function>("ncclReduceScatter");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context = BeginCall("ncclReduceScatter", comm, receive_count,
                                        datatype, static_cast<int>(op), -1, -1, stream);
  flagscale::tracing::ScopedProfilerCall scope(context.call_seq, "ncclReduceScatter", receive_count);
  const ncclResult_t result = real_function(send_buffer, receive_buffer, receive_count,
                                            datatype, op, comm, stream);
  EndCall("ncclReduceScatter", context, result, receive_count, datatype,
          static_cast<int>(op), -1, -1, stream);
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclBroadcast(const void* send_buffer, void* receive_buffer,
                                            size_t count, ncclDataType_t datatype, int root,
                                            ncclComm_t comm, cudaStream_t stream) {
  using Function = ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t, int,
                                    ncclComm_t, cudaStream_t);
  static Function real_function = LoadNext<Function>("ncclBroadcast");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context =
      BeginCall("ncclBroadcast", comm, count, datatype, -1, root, -1, stream);
  flagscale::tracing::ScopedProfilerCall scope(context.call_seq, "ncclBroadcast", count);
  const ncclResult_t result =
      real_function(send_buffer, receive_buffer, count, datatype, root, comm, stream);
  EndCall("ncclBroadcast", context, result, count, datatype, -1, root, -1, stream);
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclReduce(const void* send_buffer, void* receive_buffer,
                                         size_t count, ncclDataType_t datatype,
                                         ncclRedOp_t op, int root, ncclComm_t comm,
                                         cudaStream_t stream) {
  using Function = ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t,
                                    ncclRedOp_t, int, ncclComm_t, cudaStream_t);
  static Function real_function = LoadNext<Function>("ncclReduce");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context = BeginCall("ncclReduce", comm, count, datatype,
                                        static_cast<int>(op), root, -1, stream);
  flagscale::tracing::ScopedProfilerCall scope(context.call_seq, "ncclReduce", count);
  const ncclResult_t result =
      real_function(send_buffer, receive_buffer, count, datatype, op, root, comm, stream);
  EndCall("ncclReduce", context, result, count, datatype, static_cast<int>(op), root,
          -1, stream);
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclSend(const void* send_buffer, size_t count,
                                       ncclDataType_t datatype, int peer, ncclComm_t comm,
                                       cudaStream_t stream) {
  using Function = ncclResult_t (*)(const void*, size_t, ncclDataType_t, int,
                                    ncclComm_t, cudaStream_t);
  static Function real_function = LoadNext<Function>("ncclSend");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context =
      BeginCall("ncclSend", comm, count, datatype, -1, -1, peer, stream, true);
  flagscale::tracing::ScopedProfilerCall scope(context.call_seq, "ncclSend", count);
  const ncclResult_t result = real_function(send_buffer, count, datatype, peer, comm, stream);
  EndCall("ncclSend", context, result, count, datatype, -1, -1, peer, stream);
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclRecv(void* receive_buffer, size_t count,
                                       ncclDataType_t datatype, int peer, ncclComm_t comm,
                                       cudaStream_t stream) {
  using Function = ncclResult_t (*)(void*, size_t, ncclDataType_t, int, ncclComm_t,
                                    cudaStream_t);
  static Function real_function = LoadNext<Function>("ncclRecv");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context =
      BeginCall("ncclRecv", comm, count, datatype, -1, -1, peer, stream, true);
  flagscale::tracing::ScopedProfilerCall scope(context.call_seq, "ncclRecv", count);
  const ncclResult_t result = real_function(receive_buffer, count, datatype, peer, comm, stream);
  EndCall("ncclRecv", context, result, count, datatype, -1, -1, peer, stream);
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclGroupStart() {
  using Function = ncclResult_t (*)();
  static Function real_function = LoadNext<Function>("ncclGroupStart");
  if (real_function == nullptr) return ncclInternalError;
  bool tracing_group_started = false;
  try {
    if (flagscale::tracing::group_depth == 0) {
      flagscale::tracing::current_group_id = Runtime::Instance().NextGroupId();
      flagscale::tracing::current_group_op_index = 0;
    }
    ++flagscale::tracing::group_depth;
    tracing_group_started = true;
  } catch (...) {
  }
  const CallContext context = BeginCall("ncclGroupStart", nullptr, 0, ncclChar, -1,
                                        -1, -1, nullptr);
  const ncclResult_t result = real_function();
  EndCall("ncclGroupStart", context, result, 0, ncclChar, -1, -1, -1, nullptr);
  if (result != ncclSuccess && tracing_group_started &&
      flagscale::tracing::group_depth > 0 && --flagscale::tracing::group_depth == 0) {
    flagscale::tracing::current_group_id = 0;
    flagscale::tracing::current_group_op_index = 0;
  }
  return result;
}

FLAGSCALE_EXPORT ncclResult_t ncclGroupEnd() {
  using Function = ncclResult_t (*)();
  static Function real_function = LoadNext<Function>("ncclGroupEnd");
  if (real_function == nullptr) return ncclInternalError;
  const CallContext context = BeginCall("ncclGroupEnd", nullptr, 0, ncclChar, -1,
                                        -1, -1, nullptr);
  const ncclResult_t result = real_function();
  EndCall("ncclGroupEnd", context, result, 0, ncclChar, -1, -1, -1, nullptr);
  if (flagscale::tracing::group_depth > 0 && --flagscale::tracing::group_depth == 0) {
    flagscale::tracing::current_group_id = 0;
    flagscale::tracing::current_group_op_index = 0;
  }
  return result;
}
