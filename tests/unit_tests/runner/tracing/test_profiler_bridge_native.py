# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real v5 bridge ABI without CUDA or live collectives."""

import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
from pathlib import Path

import pytest

_HARNESS = r"""
#include <sys/types.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <dlfcn.h>
#include <csignal>
#include <chrono>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include "profiler.h"
#ifdef FAKE_DELEGATE
static ncclResult_t init(void** c,uint64_t,int* mask,const char*,int,int,int,ncclDebugLogger_t) {
  *c=nullptr;*mask=0;return ncclSuccess;
}
static ncclResult_t start(void*,void** h,ncclProfilerEventDescr_v5_t*) {*h=nullptr;return ncclSuccess;}
static ncclResult_t stop(void*) {return ncclSuccess;}
static ncclResult_t state(void*,ncclProfilerEventState_v5_t,ncclProfilerEventStateArgs_v5_t*) {return ncclSuccess;}
extern "C" {ncclProfiler_v5_t ncclProfiler_v5={"test delegate",init,start,stop,state,stop};}
#else
static thread_local uint64_t current_call=0;
extern "C" uint64_t flagscale_trace_profiler_call_v1(const char*,uint64_t,uint64_t* token) {
  *token=999;return current_call;
}
#define CHECK(x) do {if(!(x)){std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(int argc,char** argv) {
  CHECK(argc==4);
  setenv("FLAGSCALE_INSPECTOR_DELEGATE",argv[2],1);
  setenv("NCCL_INSPECTOR_DUMP_DIR",argv[3],1);
  void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);CHECK(lib);
  auto* plugin=(ncclProfiler_v5_t*)dlsym(lib,"ncclProfiler_v5");CHECK(plugin);
  auto stats=(void(*)(uint64_t*,size_t*,size_t*))dlsym(lib,"flagscale_profiler_bridge_stats_v1");CHECK(stats);
  void* context=nullptr;int mask=0;
  CHECK(plugin->init(&context,0x1234,&mask,"test",1,2,0,nullptr)==ncclSuccess);
  CHECK(context && (mask&ncclProfileCollApi));
  if (std::getenv("BRIDGE_TEST_GROUPS")) {
    void* other=nullptr;
    CHECK(plugin->init(&other,0x5678,&mask,"other",1,2,1,nullptr)==ncclSuccess && other);
    auto run = [&](void* ctx, int worker) {
      for (int i=0;i<40;i++) {
        current_call=1000+worker*100+i;
        bool p2p=i&1;
        ncclProfilerEventDescr_v5_t group={}; group.type=ncclProfileGroup;
        void* hg=nullptr; CHECK(plugin->startEvent(ctx,&hg,&group)==ncclSuccess && hg);
        ncclProfilerEventDescr_v5_t api={};
        api.type=p2p?ncclProfileP2pApi:ncclProfileCollApi;
        if(p2p) {
          api.p2pApi.func="Send";api.p2pApi.count=16;api.p2pApi.graphCaptured=i&2;
        } else {
          api.collApi.func="ReduceScatter";api.collApi.count=16;api.collApi.graphCaptured=i&2;
        }
        void* ha=nullptr; CHECK(plugin->startEvent(ctx,&ha,&api)==ncclSuccess && ha);
        CHECK(plugin->stopEvent(ha)==ncclSuccess);
        ncclProfilerEventDescr_v5_t task={};task.type=p2p?ncclProfileP2p:ncclProfileColl;
        task.parentObj=ha;
        if(p2p) {
          task.p2p.func="Send";task.p2p.count=16;task.p2p.nChannels=24;task.p2p.peer=1;
          task.p2p.datatype="ncclFloat32";task.p2p.parentGroup=hg;
        } else {
          task.coll.func="ReduceScatter";task.coll.count=16;task.coll.nChannels=24;
          task.coll.datatype="ncclFloat32";task.coll.parentGroup=hg;
        }
        void* ht=nullptr; CHECK(plugin->startEvent(ctx,&ht,&task)==ncclSuccess && ht);
        CHECK(plugin->stopEvent(hg)==ncclSuccess);
        if(i&4) CHECK(plugin->stopEvent(ht)==ncclSuccess);
        void* handles[24]={};
        for(int c=0;c<24;++c) {
          ncclProfilerEventDescr_v5_t d={};d.type=ncclProfileKernelCh;d.parentObj=ht;
          d.kernelCh.channelId=c; d.kernelCh.pTimer=current_call*100+c;
          CHECK(plugin->startEvent(ctx,&handles[c],&d)==ncclSuccess && handles[c]);
          d.kernelCh.pTimer=0; d.parentObj=nullptr;
        }
        for(int c=23;c>=0;--c) {
          ncclProfilerEventStateArgs_v5_t a={};
          a.kernelCh.pTimer=current_call*100+c+(i==3 && c==2?-1:7);
          CHECK(plugin->recordEventState(handles[c],ncclProfilerKernelChStop,&a)==ncclSuccess);
          a.kernelCh.pTimer=0;
          CHECK(plugin->stopEvent(handles[c])==ncclSuccess);
        }
        if(!(i&4)) CHECK(plugin->stopEvent(ht)==ncclSuccess);
      }
      return 0;
    };
    int rc[4]={};
    std::thread workers[4];
    for(int w=0;w<4;w++) workers[w]=std::thread([&,w]{rc[w]=run(w<2?context:other,w);});
    workers[0].join();workers[1].join();
    CHECK(plugin->finalize(context)==ncclSuccess);
    workers[2].join();workers[3].join();
    for(int result:rc)CHECK(!result);
    CHECK(run(other,4)==0);
    CHECK(plugin->finalize(other)==ncclSuccess);
    uint64_t created=0;size_t live=0,peak=0;stats(&created,&live,&peak);
    CHECK(live==0);
    return 0;
  }

  void* first=nullptr;
  for(uint64_t i=1;i<=300000;++i) {
    current_call=i;ncclProfilerEventDescr_v5_t d={};
    d.type=ncclProfileCollApi;d.collApi.func="AllReduce";d.collApi.count=16;d.collApi.datatype="ncclFloat32";
    void* h=nullptr;CHECK(plugin->startEvent(context,&h,&d)==ncclSuccess && h);
    if(i==1)first=h;
    CHECK(plugin->stopEvent(h)==ncclSuccess);
  }
  uint64_t created=0;size_t live=0,peak=0;stats(&created,&live,&peak);
  CHECK(live==0 && created==0);
  // A delayed device task can still resolve API #1 after 300000 API stops.
  ncclProfilerEventDescr_v5_t task={};task.type=ncclProfileColl;task.parentObj=first;
  task.coll.func="AllReduce";task.coll.count=16;task.coll.datatype="ncclFloat32";task.coll.nChannels=2;
  void* htask=nullptr;CHECK(plugin->startEvent(context,&htask,&task)==ncclSuccess && htask);
  CHECK(plugin->stopEvent(htask)==ncclSuccess); // host task may stop before GPU evidence
  for(int ch=0;ch<2;++ch) {
    ncclProfilerEventDescr_v5_t channel={};channel.type=ncclProfileKernelCh;
    channel.parentObj=htask;channel.kernelCh.channelId=ch;channel.kernelCh.pTimer=100;
    void* h=nullptr;CHECK(plugin->startEvent(context,&h,&channel)==ncclSuccess && h);
    ncclProfilerEventStateArgs_v5_t args={};args.kernelCh.pTimer=200;
    CHECK(plugin->recordEventState(h,ncclProfilerKernelChStop,&args)==ncclSuccess);
    CHECK(plugin->stopEvent(h)==ncclSuccess);
  }
  // In streaming mode the worker retires handles asynchronously.
  for(int n=0;n<2000;++n) {
    stats(&created,&live,&peak);
    if(!live)break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(live==0 && peak<=3);
  // Missing Probe identity produces no candidate and consumes no state.
  current_call=0;ncclProfilerEventDescr_v5_t no_identity={};no_identity.type=ncclProfileCollApi;
  no_identity.collApi.func="AllReduce";no_identity.collApi.count=16;
  void* missing=nullptr;CHECK(plugin->startEvent(context,&missing,&no_identity)==ncclSuccess && !missing);
  if (std::getenv("BRIDGE_TEST_TIMING_INPUTS")) {
    task.coll.nChannels=1;
    for (int i=0;i<2;i++) {
      void* ht=nullptr;CHECK(plugin->startEvent(context,&ht,&task)==ncclSuccess && ht);
      ncclProfilerEventDescr_v5_t d={};d.type=ncclProfileKernelCh;d.parentObj=ht;
      d.kernelCh.channelId=0;d.kernelCh.pTimer=i ? 200 : 0;
      void* hc=nullptr;CHECK(plugin->startEvent(context,&hc,&d)==ncclSuccess && hc);
      ncclProfilerEventStateArgs_v5_t a={};a.kernelCh.pTimer=i ? 100 : 0;
      CHECK(plugin->recordEventState(hc,ncclProfilerKernelChStop,&a)==ncclSuccess);
      CHECK(plugin->stopEvent(hc)==ncclSuccess);
      CHECK(plugin->stopEvent(ht)==ncclSuccess);
    }
    CHECK(plugin->finalize(context)==ncclSuccess);
    return 0;
  }
  // Preserve an unfinished task with only one observed channel at finalization.
  void* unfinished=nullptr;
  CHECK(plugin->startEvent(context,&unfinished,&task)==ncclSuccess && unfinished);
  ncclProfilerEventDescr_v5_t partial={};partial.type=ncclProfileKernelCh;
  partial.parentObj=unfinished;partial.kernelCh.channelId=0;partial.kernelCh.pTimer=300;
  void* partial_channel=nullptr;
  CHECK(plugin->startEvent(context,&partial_channel,&partial)==ncclSuccess);
  if (std::getenv("BRIDGE_TEST_PLANNED_STOP")) {
    std::puts("ready");
    std::fflush(stdout);
    if (std::getchar()!='g') return 2;
    // After the marker new activity must not extend the confirmed prefix.
    void* late=nullptr;
    CHECK(plugin->startEvent(context,&late,&task)==ncclSuccess && !late);
    CHECK(plugin->finalize(context)==ncclSuccess);
    return 0;
  }
  if (std::getenv("BRIDGE_TEST_TERMINATE_PARTIAL")) {
    char hostname[256] = {};
    CHECK(gethostname(hostname, sizeof(hostname)-1)==0);
    const std::string path = std::string(argv[3]) + "/bridge-" + hostname + "-" +
                             std::to_string(getpid()) + ".jsonl";
    bool published = false;
    for (int i=0; i<200 && !published; ++i) {
      std::ifstream file(path);
      std::string line;
      while (std::getline(file, line)) {
        if (line.find("periodic_partial_snapshot") != std::string::npos) published = true;
      }
      if (!published) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(published);
    std::raise(SIGTERM);
  }
  CHECK(plugin->finalize(context)==ncclSuccess);
  stats(&created,&live,&peak);CHECK(live==0);
  std::printf("{\"api_calls\":300000,\"live\":%zu,\"peak\":%zu}\n",live,peak);
  return 0;
}
#endif
"""


@pytest.fixture
def native_bridge_harness(tmp_path):
    include = os.environ.get("FLAGSCALE_PROFILER_SDK_INCLUDE")
    library = os.environ.get("FLAGSCALE_PROFILER_BRIDGE_TEST_LIBRARY")
    compiler = shutil.which("g++")
    if not include or not library or not compiler:
        pytest.skip("requires official v5 SDK, built bridge, and Linux C++ compiler")
    source = tmp_path / "harness.cpp"
    source.write_text(_HARNESS)
    delegate = tmp_path / "delegate.so"
    harness = tmp_path / "harness"
    base = [compiler, "-std=c++17", "-pthread", "-I", include, str(source)]
    subprocess.run([*base, "-DFAKE_DELEGATE", "-fPIC", "-shared", "-o", str(delegate)], check=True)
    subprocess.run([*base, "-rdynamic", "-ldl", "-o", str(harness)], check=True)
    return [str(harness), library, str(delegate), str(tmp_path)]


def _read_bridge_rows(tmp_path):
    return [
        json.loads(line)
        for path in tmp_path.glob("bridge*.jsonl")
        for line in path.read_text().splitlines()
    ]


def test_native_bridge_records_original_abi_timers(tmp_path, native_bridge_harness):
    subprocess.run(
        native_bridge_harness,
        check=True,
        timeout=30,
        env=dict(os.environ, BRIDGE_TEST_TIMING_INPUTS="1"),
    )
    rows = [row for row in _read_bridge_rows(tmp_path) if row.get("timing_invalid")]
    assert len(rows) == 2
    channels = [row["channels"][0] for row in rows]
    assert all(channel["timing_invalid"] for channel in channels)
    assert [(ch["begin"], ch["end"]) for ch in channels] == [(0, 0), (200, 100)]


def test_native_bridge_reclaims_state_and_keeps_delayed_identity(tmp_path, native_bridge_harness):
    completed = subprocess.run(
        native_bridge_harness,
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert json.loads(completed.stdout)["live"] == 0
    rows = _read_bridge_rows(tmp_path)
    tasks = [row for row in rows if row["record_type"] == "flagscale_profiler_v5_v1"]
    assert all(row["call_seq"] == 1 and row["process_token"] == 999 for row in tasks)
    (completed,) = (
        row
        for row in tasks
        if len(row["channels"]) == 2 and all(channel["end"] == 200 for channel in row["channels"])
    )
    assert completed["expected_channels"] == 2
    assert all(channel["end"] == 200 for channel in completed["channels"])
    assert tasks[-1]["observation"] == "context_finalize"
    assert tasks[-1]["channels"] == [{"channel_id": 0, "begin": 300, "end": 0}]
    assert rows[-1]["event"] == "context_finalize"
    assert rows[-1]["incomplete_tasks"] == 1


def test_native_bridge_publishes_partial_callbacks_before_abrupt_stop(
    tmp_path, native_bridge_harness
):
    result = subprocess.run(
        native_bridge_harness,
        env=dict(os.environ, BRIDGE_TEST_TERMINATE_PARTIAL="1"),
        timeout=30,
    )
    assert result.returncode == -signal.SIGTERM
    rows = _read_bridge_rows(tmp_path)
    tasks = [row for row in rows if row["record_type"] == "flagscale_profiler_v5_v1"]
    (partial,) = (
        row
        for row in tasks
        if row.get("observation") == "periodic_partial_snapshot"
        and row["channels"][0]["begin"] == 300
    )
    assert partial["channels"] == [{"channel_id": 0, "begin": 300, "end": 0}]
    assert any(len(row["channels"]) == 2 for row in tasks)
    assert not any(row.get("event") == "context_finalize" for row in rows)


def test_native_bridge_finalization_does_not_wait_for_blocked_file(tmp_path, native_bridge_harness):
    source = tmp_path / "block_write.c"
    source.write_text(
        r"""
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

ssize_t write(int fd, const void* buf, size_t count) {
    char target[4096], name[64];
    snprintf(name, sizeof(name), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(name, target, sizeof(target) - 1);
    if (n > 0) {
        target[n] = 0;
        if (strstr(target, "/bridge-")) sleep(4);
    }
    return syscall(SYS_write, fd, buf, count);
}
"""
    )
    shim = tmp_path / "block_write.so"
    subprocess.run(["g++", "-x", "c", "-fPIC", "-shared", str(source), "-o", str(shim)], check=True)
    result = subprocess.run(
        native_bridge_harness,
        env=dict(os.environ, LD_PRELOAD=str(shim)),
        check=True,
        capture_output=True,
        text=True,
        timeout=2,
    )
    assert "final publication timed out" in result.stderr


def test_native_bridge_planned_stop_is_ordered_and_scoped(native_bridge_harness):
    token = "d" * 32
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as wd,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
    ):
        root = Path(wd)
        (root / "worker-0").mkdir()
        (root / ("drain-" + "e" * 32)).touch()
        server.bind(str(root / "worker-0" / "events"))
        server.listen()
        server.settimeout(5)
        env = dict(
            os.environ,
            BRIDGE_TEST_PLANNED_STOP="1",
            LOCAL_RANK="0",
            FLAGSCALE_TRACE_DRAIN_WORKERS="1",
            FLAGSCALE_TRACE_WORKER_SOCKET_DIR=wd,
            FLAGSCALE_TRAINING_PROCESS_TOKEN=token,
        )
        with subprocess.Popen(
            native_bridge_harness, env=env, stdout=subprocess.PIPE, stdin=subprocess.PIPE
        ) as child:
            try:
                conn, _ = server.accept()
                with conn:
                    conn.settimeout(5)
                    assert child.stdout.readline() == b"ready\n"
                    (root / ("drain-" + token)).touch()
                    data = b"".join(iter(lambda: conn.recv(65536), b""))
                rows = [json.loads(line) for line in data.splitlines()]
                marker = rows.pop()
                assert marker == dict(
                    record_type="flagscale_bridge_drain_v1",
                    hostname=socket.gethostname(),
                    pid=child.pid,
                    rows=len(rows),
                )
                assert rows[-1]["channels"] == [dict(channel_id=0, begin=300, end=0)]
                assert rows[-1]["observation"] in {
                    "planned_stop_snapshot",
                    "periodic_partial_snapshot",
                }
                child.communicate(input=b"g", timeout=5)
                assert child.returncode == 0
            finally:
                if child.poll() is None:
                    child.kill()


def test_streamed_channels_preserve_parent_timers_and_contexts(native_bridge_harness):
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as wd,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
    ):
        path = str(Path(wd) / "events")
        server.bind(path)
        server.listen()
        server.settimeout(10)
        env = dict(os.environ, BRIDGE_TEST_GROUPS="1", FLAGSCALE_TRACE_COLLECTOR_SOCKET=path)
        with subprocess.Popen(native_bridge_harness, env=env) as child:
            try:
                conn, _ = server.accept()
                with conn:
                    conn.settimeout(10)
                    raw = b"".join(iter(lambda: conn.recv(65536), b""))
                assert child.wait(timeout=10) == 0
            finally:
                if child.poll() is None:
                    child.kill()

    rows = [json.loads(line) for line in raw.splitlines()]
    assert not any(row.get("reason") for row in rows)
    final = [r for r in rows if r.get("event") == "context_finalize"]
    assert [r["incomplete_tasks"] for r in final] == [0, 0]
    complete = [
        r for r in rows if len(r.get("channels", [])) == 24 and all(c["end"] for c in r["channels"])
    ]
    assert len({r["task_id"] for r in complete}) == len(complete) == 200
    assert {r["call_seq"] for r in complete} == {
        1000 + w * 100 + i for w in range(5) for i in range(40)
    }
    for row in complete:
        call = row["call_seq"]
        worker, i = divmod(call - 1000, 100)
        assert row["comm_id"] == ("1234" if worker < 2 else "5678")
        assert row["graph_captured"] is bool(i & 2)
        assert row["api"] == ("Send" if i & 1 else "ReduceScatter")
        assert not row["invalid"]
        assert {ch["channel_id"] for ch in row["channels"]} == set(range(24))
        for channel in row["channels"]:
            c = channel["channel_id"]
            invalid = i == 3 and c == 2
            assert channel["begin"] == call * 100 + c
            assert channel["end"] == channel["begin"] + (-1 if invalid else 7)
            assert channel.get("timing_invalid", False) is invalid
