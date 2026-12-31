# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the real Probe writer with a CPU-only NCCL stub, without a GPU or torch."""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_HEADER = """
using ncclComm_t = void*;
using cudaStream_t = void*;
using ncclResult_t = int;
using ncclRedOp_t = int;
using ncclDataType_t = int;
struct ncclUniqueId {char internal[128];};
struct ncclConfig_t {};
constexpr int ncclSuccess=0, ncclInProgress=7, ncclInternalError=3, ncclChar=0;
#include <cstddef>
extern "C" int ncclAllReduce(const void*,void*,size_t,int,int,void*,void*);
extern "C" int ncclCommInitRank(void**,int,ncclUniqueId,int);
extern "C" int ncclCommDestroy(void*);
"""
_STUB = """
#include <nccl.h>
int ncclAllReduce(const void*,void*,size_t,int,int,void*,void*) { return 0; }
int ncclCommInitRank(void** c,int,ncclUniqueId,int) { *c=(void*)1; return 0; }
int ncclCommDestroy(void*) { return 0; }
"""
_RUN = """
#include <nccl.h>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
int main() {
  void* comm=nullptr;
  if (ncclCommInitRank(&comm,2,ncclUniqueId{},0)) return 2;
  for (int i=0;i<4096;i++)
    if (ncclAllReduce(nullptr,nullptr,1,7,0,comm,nullptr)) return 3;
  if (std::getenv("TEST_PLANNED_STOP")) {
    std::puts("ready");
    std::fflush(stdout);
    for (;;) pause();
  }
  return ncclCommDestroy(comm);  // no sleeps or explicit flushing
}
"""


@pytest.fixture(scope="module")
def probe_driver(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required")
    root = tmp_path_factory.mktemp("probe_exit")
    (root / "nccl.h").write_text(_HEADER)
    (root / "mock.cpp").write_text(_STUB)
    (root / "driver.cpp").write_text(_RUN)
    probe = Path(__file__).resolve().parents[4] / "flagscale/runner/tracing/native/nccl_probe.cpp"
    darwin = sys.platform == "darwin"
    shared = ["-dynamiclib"] if darwin else ["-fPIC", "-shared"]
    flags = ["-DSOCK_NONBLOCK=0", "-DSOCK_CLOEXEC=0"] if darwin else ["-ldl"]
    prefix = [compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root)]
    stub = root / "libnccl.so.2"
    lib = root / ("probe.dylib" if darwin else "probe.so")
    for output, args in (
        (stub, [*shared, "mock.cpp"]),
        (lib, [*shared, str(probe), *flags]),
        (root / "driver", ["driver.cpp", str(lib), str(stub)]),
    ):
        subprocess.run([*prefix, "-o", str(output), *args], check=True, cwd=root, timeout=300)
    return root / "driver"


@pytest.mark.parametrize("mode", ["file", "collector", "stalled", "planned"])
def test_probe_exit(probe_driver, tmp_path, mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLAGSCALE_TRACE_")}
    env["DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"] = str(
        probe_driver.parent
    )
    env.update(
        FLAGSCALE_TRACE_ENABLE="1",
        FLAGSCALE_TRACE_RUN_ID="exit",
        FLAGSCALE_TRACE_DIR=str(tmp_path),
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="2",
    )
    if mode == "file":
        subprocess.run([probe_driver], env=env, check=True, timeout=5)
        data = next(tmp_path.glob("rank*.jsonl")).read_bytes()
    else:
        # Keep the Unix socket path below the platform-specific size limit.
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as root,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
        ):
            path = str(Path(root) / "input")
            if mode == "planned":
                (Path(root) / "worker-0").mkdir()
                path = str(Path(root) / "worker-0" / "events")
                env.update(
                    FLAGSCALE_TRACE_WORKER_SOCKET_DIR=root,
                    FLAGSCALE_TRACE_DRAIN_WORKERS="1",
                    FLAGSCALE_TRAINING_PROCESS_TOKEN="c" * 32,
                    TEST_PLANNED_STOP="1",
                )
            server.bind(path)
            server.listen()
            server.settimeout(5)
            env["FLAGSCALE_TRACE_COLLECTOR_SOCKET"] = path
            with subprocess.Popen(
                [probe_driver], env=env, stderr=subprocess.PIPE, stdout=subprocess.PIPE
            ) as child:
                try:
                    conn, _ = server.accept()
                    with conn:
                        conn.settimeout(5)
                        if mode == "stalled":
                            _, stderr = child.communicate(timeout=4)
                            assert child.returncode == 0
                            assert b"exit deadline exceeded" in stderr
                            return
                        if mode == "planned":
                            assert child.stdout.readline() == b"ready\n"
                            (Path(root) / ("drain-" + "c" * 32)).touch()
                        data = b"".join(iter(lambda: conn.recv(65536), b""))
                    if mode == "planned":
                        assert child.poll() is None
                        child.terminate()
                    else:
                        assert child.wait(timeout=5) == 0
                finally:
                    if child.poll() is None:
                        child.kill()
    rows = [json.loads(line) for line in data.splitlines()]
    assert rows[0]["producer_finished"] is False
    if mode == "planned":
        assert rows[-1]["planned_cutoff"] is True and rows[-1]["rows"] == len(rows) - 1
    else:
        assert rows[-2]["event"] == "comm_destroy"
        assert "planned_cutoff" not in rows[-1]
    assert rows[-1]["producer_finished"] is True
    assert rows[-1]["dropped_events"] == rows[-1]["write_errors"] == rows[-1]["sync_errors"] == 0
    for phase in ("enter", "exit"):
        calls = [r["call_seq"] for r in rows if r["event"] == "nccl_call" and r["phase"] == phase]
        assert len(calls) == len(set(calls)) == 4096
