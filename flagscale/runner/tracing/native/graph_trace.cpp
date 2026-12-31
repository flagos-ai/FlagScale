// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cupti.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iterator>
#include <memory>
#include <sstream>
#include <vector>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unistd.h>

void publish_graph_row(std::string row);

namespace {
struct Call {
  uint64_t sequence = 0;
  uint64_t token = 0;
  uint32_t graph = 0;
};

struct ReplayCall {
  Call call;
  std::vector<uint64_t> nodes, completed;
};
struct GraphTrace {
  using ProbeCall = uint64_t (*)(uint64_t*);
  ProbeCall probe_call = nullptr;
  CUpti_SubscriberHandle subscriber{};
  std::string host;
  std::mutex mutex;
  std::unordered_map<uint64_t, Call> nodes;
  std::unordered_multimap<uint32_t, uint64_t> graph_nodes;
  std::unordered_map<uint32_t, std::unordered_map<uint64_t, std::shared_ptr<ReplayCall>>> in_flight;
  size_t in_flight_nodes = 0;
  std::atomic<bool> active{false};
};

// CUPTI owns its activity thread for the lifetime of the process.
GraphTrace* trace = nullptr;
thread_local bool nccl_kernel_launch = false;

void node_list(std::ostream& out, const std::vector<uint64_t>& nodes) {
  out << '[';
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (i) out << ',';
    out << nodes[i];
  }
  out << ']';
}
void emit(uint32_t replay, const ReplayCall& call) {
  std::ostringstream out;
  out << "{\"record_type\":\"flagscale_graph_snapshot_v1\",\"hostname\":" << trace->host
      << ",\"pid\":" << getpid() << ",\"process_token\":" << call.call.token
      << ",\"call_seq\":" << call.call.sequence << ",\"graph_id\":" << call.call.graph
      << ",\"replay_id\":" << replay << ",\"observed_nodes\":";
  node_list(out, call.nodes);
  out << ",\"completed_nodes\":";
  node_list(out, call.completed);
  out << '}';
  publish_graph_row(out.str());
}
void fail(const char* reason) noexcept {
  trace->active = false;
  std::fprintf(stderr, "FlagScale CUDA Graph tracing: %s\n", reason);
  try {
    publish_graph_row("{\"record_type\":\"flagscale_bridge_error_v1\",\"hostname\":" + trace->host +
                      ",\"pid\":" + std::to_string(getpid()) + ",\"reason\":\"" + reason + "\"}");
  } catch (...) {}
}

void on_launch(const CUpti_CallbackData& api) {
  if (api.callbackSite != CUPTI_API_ENTER || !api.functionParams) return;
  const auto* params = static_cast<const cudaGraphLaunch_v10000_params*>(api.functionParams);
  uint32_t graph = 0;
  if (cuptiGetGraphExecId(params->graphExec, &graph) != CUPTI_SUCCESS || !graph) return;
  const std::lock_guard<std::mutex> lock(trace->mutex);
  const auto range = trace->graph_nodes.equal_range(graph);
  if (range.first == range.second) return;
  const auto count = static_cast<size_t>(std::distance(range.first, range.second));
  if (count > 65536 - trace->in_flight_nodes || trace->in_flight.count(api.correlationId)) {
    fail("graph_launch_capacity");
    return;
  }
  trace->in_flight_nodes += count;
  auto& replay = trace->in_flight[api.correlationId];
  std::unordered_map<uint64_t, std::shared_ptr<ReplayCall>> calls;
  for (auto item = range.first; item != range.second; ++item) {
    const auto& call = trace->nodes.at(item->second);
    auto& entry = calls[call.sequence];
    if (!entry) {
      entry = std::make_shared<ReplayCall>();
      entry->call = call;
    }
    entry->nodes.push_back(item->second);
    replay.emplace(item->second, entry);
  }
  for (const auto& entry : calls) emit(api.correlationId, *entry.second);
}

void on_resource(CUpti_CallbackId callback, const CUpti_ResourceData& resource) {
  const auto* graph = static_cast<const CUpti_GraphData*>(resource.resourceDescriptor);
  if (!graph || !graph->node) return;
  uint64_t node = 0;
  if (cuptiGetGraphNodeId(graph->node, &node) != CUPTI_SUCCESS || !node) return;
  const std::lock_guard<std::mutex> lock(trace->mutex);
  if (callback != CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING && trace->nodes.size() >= 8192) {
    fail("graph_node_capacity");
    return;
  }
  if (callback == CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED) {
    if (!nccl_kernel_launch || graph->nodeType != CU_GRAPH_NODE_TYPE_KERNEL) return;
    Call call;
    call.sequence = trace->probe_call(&call.token);
    if (!call.sequence || !call.token) return;
    trace->nodes.emplace(node, call);
  } else if (callback == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) {
    uint64_t original = 0;
    uint32_t graph_id = 0;
    if (!graph->originalNode || cuptiGetGraphNodeId(graph->originalNode, &original) != CUPTI_SUCCESS ||
        cuptiGetGraphId(graph->graph, &graph_id) != CUPTI_SUCCESS || !graph_id) return;
    const auto found = trace->nodes.find(original);
    if (found == trace->nodes.end()) return;
    Call call = found->second;
    call.graph = graph_id;
    if (trace->nodes.emplace(node, call).second) trace->graph_nodes.emplace(graph_id, node);
  } else {
    const auto found = trace->nodes.find(node);
    if (found == trace->nodes.end()) return;
    const auto range = trace->graph_nodes.equal_range(found->second.graph);
    for (auto entry = range.first; entry != range.second; ++entry) {
      if (entry->second == node) {
        trace->graph_nodes.erase(entry);
        break;
      }
    }
    trace->nodes.erase(found);
  }
}

void CUPTIAPI callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id,
                       const void* data) {
  if (!trace->active || !data) return;
  try {
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
      const auto& api = *static_cast<const CUpti_CallbackData*>(data);
      nccl_kernel_launch = api.callbackSite == CUPTI_API_ENTER && api.symbolName &&
                           std::strstr(api.symbolName, "nccl") != nullptr;
    } else if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
      on_launch(*static_cast<const CUpti_CallbackData*>(data));
    } else {
      on_resource(id, *static_cast<const CUpti_ResourceData*>(data));
    }
  } catch (...) {
    fail("graph_callback_failed");
  }
}

void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
  constexpr size_t capacity = 1024 * 1024;
  *buffer = static_cast<uint8_t*>(std::malloc(capacity));
  *size = *buffer ? capacity : 0;
  *max_records = 0;
}

void CUPTIAPI complete_buffer(CUcontext context, uint32_t stream, uint8_t* buffer,
                              size_t, size_t size) {
  try {
    if (trace->active && buffer) {
      const std::lock_guard<std::mutex> lock(trace->mutex);
      CUpti_Activity* row = nullptr;
      while (cuptiActivityGetNextRecord(buffer, size, &row) == CUPTI_SUCCESS) {
        if (row->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto& kernel = *reinterpret_cast<const CUpti_ActivityKernel9*>(row);
        if (!kernel.graphNodeId || !kernel.start || kernel.end < kernel.start || !kernel.correlationId)
          continue;
        const auto replay = trace->in_flight.find(kernel.correlationId);
        if (replay == trace->in_flight.end()) continue;
        const auto node = replay->second.find(kernel.graphNodeId);
        if (node != replay->second.end() && node->second->call.graph == kernel.graphId) {
          node->second->completed.push_back(kernel.graphNodeId);
          emit(kernel.correlationId, *node->second);
          const size_t call_nodes = node->second->nodes.size();
          const bool finished_call = node->second->completed.size() == call_nodes;
          replay->second.erase(node);
          if (finished_call) trace->in_flight_nodes -= call_nodes;
          if (replay->second.empty()) trace->in_flight.erase(replay);
        }
      }
      size_t dropped = 0;
      if (cuptiActivityGetNumDroppedRecords(context, stream, &dropped) == CUPTI_SUCCESS && dropped) {
        fail("graph_activity_dropped");
      }
    }
  } catch (...) { fail("graph_activity_failed"); }
  std::free(buffer);
}
}  // namespace

void flush_graph_trace() noexcept {
  if (trace && trace->active) cuptiActivityFlushAll(0);
}

void start_graph_trace(const std::string& hostname) noexcept {
  try {
    trace = new GraphTrace;
    trace->probe_call = reinterpret_cast<GraphTrace::ProbeCall>(
        dlsym(RTLD_DEFAULT, "flagscale_trace_graph_call_v1"));
    trace->host = hostname;
    if (!trace->probe_call) { fail("graph_probe_missing"); return; }
    const bool subscribed = cuptiSubscribe(&trace->subscriber, callback, nullptr) == CUPTI_SUCCESS;
    if (subscribed &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_RESOURCE,
                            CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED) == CUPTI_SUCCESS &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_RESOURCE,
                            CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) == CUPTI_SUCCESS &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_RESOURCE,
                            CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING) == CUPTI_SUCCESS &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_RUNTIME_API,
                            CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000) == CUPTI_SUCCESS &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                            CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel) == CUPTI_SUCCESS &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                            CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) == CUPTI_SUCCESS &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                            CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx) == CUPTI_SUCCESS &&
        cuptiEnableCallback(1, trace->subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                            CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) == CUPTI_SUCCESS &&
        cuptiActivityRegisterCallbacks(request_buffer, complete_buffer) == CUPTI_SUCCESS &&
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) == CUPTI_SUCCESS) {
      trace->active = true;
      std::thread([] {
        while (trace->active) {
          std::this_thread::sleep_for(std::chrono::milliseconds(250));
          flush_graph_trace();
        }
      }).detach();
    } else {
      if (subscribed) cuptiUnsubscribe(trace->subscriber);
      fail("graph_subscription_unavailable");
    }
  } catch (...) {
    std::fputs("FlagScale CUDA Graph capture initialization failed\n", stderr);
  }
}
