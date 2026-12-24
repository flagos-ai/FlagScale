# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import secrets
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from flagscale.runner import training_process as lifecycle


def _wait(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("Test process did not reach the requested state")


def _start(tmp_path, program):
    state = tmp_path / "training.json"
    completed = tmp_path / "exit-code"
    command = shlex.join(
        [
            sys.executable,
            lifecycle.__file__,
            "run",
            "--state-file",
            str(state),
            "--",
            sys.executable,
            "-c",
            program,
        ]
    )
    wrapper = subprocess.Popen(
        ["bash", "-c", f"{command}; echo $? > {shlex.quote(str(completed))}"],
        start_new_session=True,
    )
    _wait(
        lambda: (
            state.exists() and json.loads(state.read_text()).get("status") in {"running", "exited"}
        )
    )
    return wrapper, state, completed


@pytest.mark.parametrize("ignore_term", [False, True])
def test_bounded_stop_reaps_detached_workers_without_harming_other_jobs(tmp_path, ignore_term):
    ready = tmp_path / "ready"
    worker_ready = tmp_path / "worker-ready"
    worker = (
        "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(worker_ready)!r},'w').close(); time.sleep(120)"
    )
    program = (
        "import signal,subprocess,sys,time; "
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore_term else "")
        + f"subprocess.Popen([sys.executable,'-c',{worker!r}],start_new_session=True); "
        + f"open({str(ready)!r},'w').close(); time.sleep(120)"
    )
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(120)"], start_new_session=True
    )
    wrapper, state, completed = _start(tmp_path, program)
    try:
        _wait(ready.exists)
        _wait(worker_ready.exists)
        code = lifecycle.stop(state, term_timeout_s=0.4, kill_timeout_s=2)
        wrapper.wait(timeout=3)
        result = json.loads(Path(str(state) + ".stop.json").read_text())
        assert code == 0
        assert result["confirmed_stopped"]
        assert result["remaining"] == []
        assert result["status"] == "forced"  # Detached worker deliberately ignores TERM.
        assert result["elapsed_s"] < 6
        assert unrelated.poll() is None
        assert completed.read_text().strip() in {"137", "143"}
        assert lifecycle.stop(state, 0.2, 1) == 0  # Repeated stop is harmless.
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=3)
        if wrapper.poll() is None:
            lifecycle.stop(state, 0.1, 1)
            wrapper.wait(timeout=3)


@pytest.mark.parametrize("exit_code", [0, 7])
def test_normal_and_abnormal_exit_codes_are_preserved(tmp_path, exit_code):
    wrapper, state, completed = _start(tmp_path, f"raise SystemExit({exit_code})")
    wrapper.wait(timeout=5)
    assert completed.read_text().strip() == str(exit_code)
    assert json.loads(state.read_text())["training_exit_code"] == exit_code
    assert lifecycle.stop(state, 0.2, 1) == 0


def test_missing_ownership_fails_closed(tmp_path):
    assert lifecycle.stop(tmp_path / "missing.json", 0.1, 0.1) == 1


def test_runner_environment_assignments_reach_the_training_process(tmp_path):
    state = tmp_path / "environment.json"
    program = (
        "import os; "
        "assert os.environ['FLAGSCALE_TEST_VALUE'] == 'value with spaces=ok'; "
        f"assert os.environ[{lifecycle._TOKEN_ENV!r}] != 'untrusted'"
    )
    result = subprocess.run(
        [
            sys.executable,
            lifecycle.__file__,
            "run",
            "--state-file",
            str(state),
            "--",
            "FLAGSCALE_TEST_VALUE=value with spaces=ok",
            f"{lifecycle._TOKEN_ENV}=untrusted",
            sys.executable,
            "-c",
            program,
        ],
        timeout=10,
    )
    assert result.returncode == 0
    assert json.loads(state.read_text())["training_exit_code"] == 0


@pytest.mark.parametrize("command", [["/nonexistent/flagscale-training"], ["ONLY_ENV=value"]])
def test_startup_failure_records_a_terminal_state(tmp_path, command):
    state = tmp_path / "startup.json"
    result = subprocess.run(
        [sys.executable, lifecycle.__file__, "run", "--state-file", str(state), "--", *command],
        timeout=10,
    )
    assert result.returncode == 127
    actual = json.loads(state.read_text())
    assert actual["status"] == "exited"
    assert actual["training_exit_code"] == 127
    assert actual["startup_error"]


def test_reused_pid_identity_is_never_signalled(tmp_path):
    state = tmp_path / "stale.json"
    identity = lifecycle._identity(os.getpid())
    identity["start_ticks"] = "0"
    lifecycle._write(
        state,
        dict(
            version=1,
            hostname=os.uname().nodename,
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            token="0" * 32,
            supervisor=identity,
            wrapper=identity,
            status="exited",
        ),
    )
    assert lifecycle.stop(state, 0.1, 0.1) == 0


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_wait_time_is_rejected(value):
    with pytest.raises(ValueError):
        lifecycle._timeouts({"stop_timeout_s": value})


def test_drain_waits_for_distinct_owned_workers_on_one_deadline():
    directory = Path(f"/tmp/flagscale-trace-{os.getuid()}-{secrets.token_hex(12)}")
    directory.mkdir(mode=0o700)
    state = dict(trace_dir=str(directory), trace_workers="4", trace_run_id="run", token="a" * 32)
    request = directory / ("drain-" + state["token"])

    def reply():
        _wait(request.exists, timeout=1)
        for local, pid, name in [
            (0, 10, "run"),
            (1, 10, "run"),
            (2, 11, "other"),
            (3, 12, "run"),
        ]:
            lifecycle._write(
                directory / f"worker-{local}" / "drained.json",
                dict(pid=pid, run_id=name, local_rank=local, bridge_rows=1, probe_rows=2),
            )

    thread = threading.Thread(target=reply)
    try:
        thread.start()
        result = lifecycle._drain_trace(state, [dict(pid=10), dict(pid=11)], 0.25)
        assert result["status"] == "timeout"
        assert result["confirmed_pids"] == {0: 10}
        assert result["missing_local_ranks"] == [1, 2, 3]
        assert not request.exists()
    finally:
        thread.join()
        for path in directory.glob("worker-*/drained.json"):
            path.unlink()
            path.parent.rmdir()
        directory.rmdir()


def test_drain_disabled_or_unexpected_directory_is_safe(tmp_path):
    targets = [dict(pid=10)]
    assert lifecycle._drain_trace({}, targets, 0.1) is None
    state = dict(trace_dir=str(tmp_path), trace_workers="1", trace_run_id="run", token="b" * 32)
    assert lifecycle._drain_trace(state, targets, 0.1)["status"] == "unavailable"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stale", [True, False])
def test_drain_accepts_only_new_receipts(stale):
    directory = Path(f"/tmp/flagscale-trace-{os.getuid()}-{secrets.token_hex(12)}")
    directory.mkdir(mode=0o700)
    state = dict(trace_dir=str(directory), trace_workers="1", trace_run_id="run", token="c" * 32)
    request = directory / ("drain-" + state["token"])
    receipt = directory / "worker-0" / "drained.json"

    def reply():
        if not stale:
            _wait(request.exists, timeout=2)
        lifecycle._write(
            receipt, dict(pid=10, run_id="run", local_rank=0, bridge_rows=1, probe_rows=1)
        )

    thread = threading.Thread(target=reply)
    try:
        if stale:
            reply()
        else:
            thread.start()
        result = lifecycle._drain_trace(state, [dict(pid=10)], 1)
        assert result["status"] == ("unavailable" if stale else "confirmed")
        assert result["confirmed_pids"] == ({} if stale else {0: 10})
        assert not request.exists()
    finally:
        if thread.ident:
            thread.join()
        if receipt.exists():
            receipt.unlink()
            receipt.parent.rmdir()
        directory.rmdir()


def test_stop_confirms_worker_before_term_and_keeps_receipt_on_retry(tmp_path, monkeypatch):
    root = Path(f"/tmp/flagscale-trace-{os.getuid()}-{secrets.token_hex(12)}")
    root.mkdir(mode=0o700)
    receipt = root / "worker-0" / "drained.json"
    receipt.parent.mkdir()
    ready = tmp_path / "ready"
    monkeypatch.setenv("FLAGSCALE_TRACE_WORKER_SOCKET_DIR", str(root))
    monkeypatch.setenv("FLAGSCALE_TRACE_DRAIN_WORKERS", "1")
    monkeypatch.setenv("FLAGSCALE_TRACE_RUN_ID", "test")
    program = f"""
import os, json, time
from pathlib import Path
request = Path({str(root)!r}) / ("drain-" + os.environ["FLAGSCALE_TRAINING_PROCESS_TOKEN"])
Path({str(ready)!r}).touch()
while not request.exists():
    time.sleep(0.005)
Path({str(receipt)!r}).write_text(json.dumps(dict(run_id="test", pid=os.getpid(), local_rank=0, probe_rows=5, bridge_rows=3)))
time.sleep(60)
"""
    wrapper, state, completed = _start(tmp_path, program)
    try:
        _wait(ready.exists)
        assert lifecycle.stop(state, 4, 1) == 0
        wrapper.wait(timeout=3)
        result_file = Path(str(state) + ".stop.json")
        result = json.loads(result_file.read_text())
        assert result["confirmed_stopped"]
        assert result["trace_drain"]["status"] == "confirmed"
        assert result["trace_drain"]["confirmed_pids"] == {
            "0": json.loads(receipt.read_text())["pid"]
        }
        assert completed.read_text().strip() == "143"
        assert lifecycle.stop(state, 0.2, 1) == 0
        assert json.loads(result_file.read_text()) == result
    finally:
        if wrapper.poll() is None:
            lifecycle.stop(state, 0.1, 1)
            wrapper.wait(timeout=3)
        receipt.unlink(missing_ok=True)
        receipt.parent.rmdir()
        root.rmdir()
