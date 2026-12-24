# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real channel queue on CPU-only builders without an NCCL SDK."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_SOURCE = r"""
#include "channel_queue.h"
#include <atomic>
#include <memory>
#include <cstdlib>
#include <cassert>
#include <thread>
#include <vector>
using namespace flagscale_trace;
using U = ChannelUpdate;

int main(int argc, char** argv) {
  const int mode = std::atoi(argv[1]);
  ChannelQueue<4> q;
  int failures = 0;
  auto add = [&](unsigned id) {
    return q.push({U::Begin, id, 0, 0, 0}, [&] { ++failures; });
  };
  U batch[9];
  if (mode == 0) {
    for (unsigned i=1;i<=4;++i) assert(add(i));
    assert(!add(5) && !add(6) && failures==1);
    assert(q.take(batch,9)==4);
    for (unsigned i=0;i<4;++i) assert(batch[i].handle==i+1);
    assert(!q.wait() && !add(7) && failures==1);
  } else if (mode == 1) {
    for (unsigned i=0;i<200;++i) {
      assert(add(i) && add(i+1));
      const auto accepted=q.fence(false);
      assert(add(i+2));
      assert(q.take(batch,9,accepted)==2);
      assert(batch[0].handle==i && batch[1].handle==i+1);
      assert(!q.take(batch,9,accepted));
      assert(q.take(batch,9)==1 && batch[0].handle==i+2);
    }
    assert(add(123));
    auto stop=q.fence(true);
    assert(!add(124) && failures==0 && q.wait());
    assert(q.take(batch,9,stop)==1 && batch[0].handle==123 && !q.wait());
  } else if (mode == 2) {
    std::thread worker([&]{assert(!q.wait());});
    q.fence(true);
    worker.join();
  } else if (mode == 4) {
    // A single entry must become observable without a second post or a close.
    assert(add(42) && q.wait());
    assert(q.take(batch,9)==1 && batch[0].handle==42);
  } else {
    constexpr unsigned producers=8, count=4096;
    auto queue=std::make_unique<ChannelQueue<producers*count>>();
    std::vector<std::thread> writers;
    std::atomic<bool> go{false};
    std::thread reader([&] {
      unsigned next[producers]={};
      while(queue->wait()){
        size_t n=queue->take(batch,9);
        for(size_t j=0;j<n;++j) {
          auto& item=batch[j];
          assert(item.parent<producers);
          assert(item.handle==next[item.parent]++);
          assert(item.timer==item.parent*count+item.handle);
        }
      }
      for(unsigned n:next) assert(n==count);
    });
    for(unsigned p=0;p<producers;++p) writers.emplace_back([&,p]{
      while(!go) std::this_thread::yield();
      for(unsigned i=0;i<count;++i)
        assert(queue->push({U::End,i,p,p*count+i,0},[]{std::abort();}));
    });
    go=true;
    for(auto& w:writers)w.join();
    queue->fence(true);
    reader.join();
  }
}
"""


@pytest.fixture(scope="module")
def channel_queue_binary(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    include = Path(__file__).resolve().parents[4] / "flagscale/runner/tracing/native"
    binary = tmp_path_factory.mktemp("channel-queue") / "exercise"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-O2",
            "-I",
            str(include),
            "-x",
            "c++",
            "-",
            "-o",
            str(binary),
        ],
        input=_SOURCE,
        text=True,
        check=True,
    )
    return binary


@pytest.mark.parametrize(
    "mode",
    range(5),
    ids=["overflow", "wrap_and_fence", "close_idle", "concurrent_writers", "sparse"],
)
def test_channel_queue(channel_queue_binary, mode):
    subprocess.run([str(channel_queue_binary), str(mode)], timeout=10, check=True)


# Include the implementation in a separate process to hold the consumer still.
# This forces a specific queue state without a sleep or a production test hook.
_SHUTDOWN = r"""
#include "profiler_bridge.cpp"
#include <cassert>

int main(int argc, char** argv) {
  assert(argc==2);
  int sv[2];
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv)==0);
  bridge.fd=sv[0];
  streaming=true;
  updates=new Updates;
  Context context;
  auto task=std::make_shared<Event>();
  context.comm=UINT64_MAX;
  task->count=UINT64_MAX;
  task->id=1;
  task->call=2;
  task->type=ncclProfileColl;
  task->context=&context;
  task->expected=1;
  task->stopped=true;
  events.emplace(task->id,task);
  const uintptr_t id=kCapturedTag|2;
  assert(post_channel({ChannelUpdate::Begin,id,1,15,3}));
  assert(post_channel({ChannelUpdate::End,id,0,27,0}));
  assert(post_channel({ChannelUpdate::Release,id,0,0,0}));
  if (!strcmp(argv[1],"channel_queue_full")) {
    while (post_channel({ChannelUpdate::Release,id,0,0,0})) {}
  } else if (!strcmp(argv[1],"channel_flush_timeout")) {
    for (int i=0;i<512;i++) assert(post_channel({ChannelUpdate::Release,id,0,0,0}));
    drain_channels(false, Clock::time_point::min());
  }
  prepare_drain();
  assert(!post_channel({ChannelUpdate::Begin,id+1,1,55,4}));
  publish();
  close(sv[0]);
  char buf[4096];
  ssize_t n;
  while ((n=read(sv[1],buf,sizeof(buf)))>0)
    assert(fwrite(buf,1,n,stdout)==static_cast<size_t>(n));
  assert(n==0);
  close(sv[1]);
  delete updates;
}
"""


@pytest.fixture(scope="module")
def shutdown_binary(tmp_path_factory):
    include = os.getenv("FLAGSCALE_PROFILER_SDK_INCLUDE")
    compiler = shutil.which("g++")
    if not include or not compiler or sys.platform != "linux":
        pytest.skip("requires official v5 SDK and Linux C++ compiler")
    native = Path(__file__).resolve().parents[4] / "flagscale/runner/tracing/native"
    binary = tmp_path_factory.mktemp("channel-stop") / "exercise"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-I",
            str(native),
            "-I",
            include,
            "-x",
            "c++",
            "-",
            "-ldl",
            "-o",
            str(binary),
        ],
        input=_SHUTDOWN,
        text=True,
        check=True,
        timeout=90,
    )
    return binary


@pytest.mark.parametrize("mode", ["complete", "channel_queue_full", "channel_flush_timeout"])
def test_channel_shutdown_accounts_for_pending_callbacks(shutdown_binary, mode):
    result = subprocess.run(
        [str(shutdown_binary), mode], capture_output=True, text=True, check=True, timeout=10
    )
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    if mode == "complete":
        task, marker = rows
        assert task["task_id"] == 1
        assert task["comm_id"] == "ffffffffffffffff"
        assert task["count"] == 2**64 - 1 and task["peer"] == -1
        assert task["channels"] == [{"channel_id": 3, "begin": 15, "end": 27}]
        assert marker["record_type"] == "flagscale_bridge_drain_v1" and marker["rows"] == 1
    else:
        (error,) = rows
        assert error["record_type"] == "flagscale_bridge_error_v1"
        assert error["reason"] == mode
        assert mode in result.stderr
