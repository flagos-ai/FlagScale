# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise script generation and status aggregation without starting jobs."""

import shlex
import shutil
import subprocess
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from omegaconf import OmegaConf

from flagscale.runner import runner_train
from flagscale.runner.launcher import launcher_ssh
from flagscale.runner.runner_base import Runner


@pytest.fixture
def config(tmp_path):
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "train", "backend": "megatron", "entrypoint": "train.py"},
                "runner": {"type": "ssh", "ssh_port": 2222, "nproc_per_node": 4},
                "envs": {"CUDA_VISIBLE_DEVICES": "3,5"},
                "cmds": {"before_start": "source setup.sh", "after_stop": "echo cleanup"},
            },
            "train": {"system": {}, "model": {"num_layers": 8}, "data": {}},
        }
    )


@pytest.fixture(params=[runner_train, launcher_ssh], ids=["legacy", "launcher"])
def transport(request, monkeypatch):
    module = request.param
    commands = Mock()
    monkeypatch.setattr(module, "run_local_command", commands.local)
    monkeypatch.setattr(module, "run_ssh_command", commands.ssh)
    monkeypatch.setattr(module, "run_scp_command", commands.scp)
    monkeypatch.setattr(module, "get_free_port", lambda: 29780)

    # Execute each scheduled task in order, keeping command capture in this process.
    def starmap(function, tasks):
        return [function(*args) for args in tasks]

    pool = SimpleNamespace(starmap=starmap)
    monkeypatch.setattr(
        module, "multiprocessing", SimpleNamespace(Pool=lambda processes: nullcontext(pool))
    )
    return module, commands


def _runner(config, module):
    if module is runner_train:
        return runner_train.SSHTrainRunner(config)
    return Runner(config).launcher


def _hosts(tmp_path, config, extra=""):
    hosts = tmp_path / "hosts"
    hosts.write_text("head slots=4 type=A\nworker slots=1 type=B\n" + extra)
    config.experiment.runner.update(hostfile=str(hosts), nnodes=2, no_shared_fs=True)


def _command(script):
    assignment = next(line for line in script.read_text().splitlines() if line.startswith('cmd="'))
    return shlex.split(assignment.removeprefix('cmd="').removesuffix('"'))


def test_launch_and_shutdown_target_only_allocated_hosts(tmp_path, config, transport):
    module, commands = transport
    _hosts(tmp_path, config, "spare slots=4 type=A\n")
    runner = _runner(config, module)
    runner.run(background=False)
    runner.stop()

    scripts = tmp_path / "logs/scripts"
    assert not list(scripts.glob("*spare*"))
    commands.local.assert_not_called()
    expected = []
    for action in ("run", "stop"):
        for rank, host in enumerate(("head", "worker")):
            script = scripts / f"host_{rank}_{host}_{action}.sh"
            expected.append((host, str(script), str(scripts), 2222))
            if action == "stop":
                assert f"host_{rank}_{host}.pid" in script.read_text()
                commands.ssh.assert_any_call(host, f"bash {script}", 2222)
                assert script.read_text().rstrip().endswith("echo cleanup")
                continue
            commands.ssh.assert_any_call(
                host, f"bash {script}", 2222, False, stream_output=rank == 0
            )
            cmd = _command(script)
            assert cmd[cmd.index("--rdzv_endpoint") + 1] == "head:29780"
            assert cmd[cmd.index("--node_rank") + 1] == str(rank)
            assert cmd[cmd.index("--nproc_per_node") + 1] == ("2", "1")[rank]
            assert cmd.count("--hetero-current-device-type") == 1
            assert cmd[cmd.index("--hetero-current-device-type") + 1] == ("A", "B")[rank]
    assert [c.args[:4] for c in commands.scp.call_args_list] == expected


@pytest.mark.parametrize(
    "states, children, expected, alive",
    [
        (("R", "S"), ("23\n24", "17"), "RUNNING", True),
        (("Z", ""), ("", ""), "COMPLETED_OR_IDLE", False),
        (("S", "Z"), ("7", ""), "TRANSITIONAL", False),
        (("S", OSError("timeout")), ("7", OSError("timeout")), "TRANSITIONAL", False),
    ],
)
def test_cluster_requires_workers_on_every_host(
    tmp_path, config, transport, states, children, expected, alive
):
    module, commands = transport
    _hosts(tmp_path, config)
    runner = _runner(config, module)

    def remote(host, cmd, port, *, query):
        if cmd.startswith("mkdir"):
            return
        values = children if cmd.endswith("_query_sub_process.sh") else states
        value = values[("head", "worker").index(host)]
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(stdout=f"{value}\n")

    commands.ssh.side_effect = remote
    assert runner.query_once().name == expected
    assert runner._query_sub_process_status() is alive
    scripts = tmp_path / "logs/scripts"
    for rank, host in enumerate(("head", "worker")):
        for kind, probe in (("query", "ps -p $pid"), ("query_sub_process", "ppid=$pid")):
            script = scripts / f"host_{rank}_{host}_{kind}.sh"
            commands.scp.assert_any_call(host, str(script), str(scripts), 2222)
            commands.ssh.assert_any_call(host, f"bash {script}", 2222, query=True)
            assert f"host_{rank}_{host}.pid" in script.read_text()
            assert probe in script.read_text()


def test_local_monitor_stops_tailing_on_completion(tmp_path, config, transport, monkeypatch):
    module, commands = transport
    stop = Event()
    monkeypatch.setattr(module, "start_tail_log", lambda finder: (None, stop))
    clock = SimpleNamespace(sleep=Mock())
    monkeypatch.setattr(module, "time", clock)
    runner = _runner(config, module)
    commands.local.side_effect = [
        None,
        SimpleNamespace(stdout="R\n"),
        SimpleNamespace(stdout="Z\n"),
        SimpleNamespace(stdout="123\n"),
        None,
    ]
    runner.run(monitor=True, interval=7)
    assert stop.is_set()
    assert clock.sleep.call_args_list == [call(7), call(7)]
    assert runner._query_sub_process_status()
    runner.stop()
    prefix = tmp_path / "logs/scripts/host_0_localhost"
    commands.local.assert_called_with(f"bash {prefix}_stop.sh")
    commands.ssh.assert_not_called()
    commands.scp.assert_not_called()


def test_local_query_failures_do_not_report_running(config, transport):
    module, commands = transport
    runner = _runner(config, module)
    commands.local.side_effect = OSError("no such process")
    assert runner.query_once().name == "COMPLETED_OR_IDLE"
    assert not runner._query_sub_process_status()


@pytest.mark.parametrize("per_node", [False, True])
def test_cloud_uses_assigned_rank_or_independent_rendezvous(
    tmp_path, config, monkeypatch, per_node
):
    config.experiment.runner.update(
        type="cloud",
        nnodes=3,
        node_rank=2,
        master_addr="leader",
        master_port=29500,
        per_node_task=per_node,
    )
    execute = Mock()
    monkeypatch.setattr(runner_train, "get_host_name_or_ip", lambda: "worker")
    monkeypatch.setattr(runner_train, "run_local_command", execute)
    runner = runner_train.CloudTrainRunner(config)
    runner.run(dryrun=True)
    execute.assert_not_called()
    runner.run()
    script = tmp_path / "logs/scripts/host_2_worker_run.sh"
    execute.assert_called_once_with(f"bash {script}", False)
    cmd = _command(script)
    assert cmd[cmd.index("--nnodes") + 1] == ("1" if per_node else "3")
    assert cmd[cmd.index("--node_rank") + 1] == ("0" if per_node else "2")
    assert cmd[cmd.index("--rdzv_endpoint") + 1] == (
        "localhost:29500" if per_node else "leader:29500"
    )
    assert cmd[cmd.index("--nproc_per_node") + 1] == "2"
    assert "--per_node_task" not in cmd


@pytest.mark.parametrize("failure", [None, "exit", "disconnect"])
def test_health_check_uses_allocated_ranks_and_requires_all_hosts(
    config, tmp_path, monkeypatch, failure
):
    _hosts(tmp_path, config, "spare slots=4 type=A\n")
    config.experiment.envs = {"A": {"XPU_VISIBLE_DEVICES": "3,4"}}
    config.train.system.tensor_model_parallel_size = 2
    config.train.system.pipeline_model_parallel_size = 2
    launcher = Runner(config).launcher
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/torchrun")
    seen = {}

    def ssh(host, command, port, *, query, background):
        seen[host] = (command.split(), port, query, background)
        if host == "worker" and failure == "disconnect":
            raise OSError("disconnected")
        code = 1 if host == "worker" and failure == "exit" else 0
        return subprocess.CompletedProcess(command, code, stdout="report", stderr="diagnostic")

    monkeypatch.setattr(launcher_ssh, "run_ssh_command", ssh)
    assert launcher._run_gpu_health_check() is (failure is None)
    assert set(seen) == {"head", "worker"}
    for rank, host in enumerate(("head", "worker")):
        words, port, query, background = seen[host]
        assert (port, query, background) == (2222, True, False)
        assert words[:6] == [
            "/bin/torchrun",
            "--nnodes=2",
            f"--nproc_per_node={2 - rank}",
            f"--node_rank={rank}",
            "--master_addr=head",
            "--master_port=29500",
        ]
        assert words[6].endswith("/gpu_health_check.py")
        assert words[7:11] == [
            "--tensor-model-parallel-size",
            "2",
            "--pipeline-model-parallel-size",
            "2",
        ]


@pytest.mark.parametrize("outcome", [0, 1, OSError("unavailable")])
def test_local_gpu_preflight_gates_training_setup(config, tmp_path, monkeypatch, outcome):
    config.experiment.runner.enable_gpu_health_check = True
    config.experiment.envs = {"XPU_VISIBLE_DEVICES": "3"}
    launcher = Runner(config).launcher
    execute = Mock()
    monkeypatch.setattr(launcher_ssh, "run_local_command", execute)
    monkeypatch.setattr(launcher_ssh, "get_free_port", lambda: 29876)
    check = Mock(
        side_effect=[
            outcome if isinstance(outcome, Exception) else subprocess.CompletedProcess([], outcome)
        ]
    )
    monkeypatch.setattr(subprocess, "run", check)
    launcher.run(background=False)
    check.assert_called_once()
    assert check.call_args.args[0][:2] == ["python", launcher.gpu_health_check_path]
    script = tmp_path / "logs/scripts/host_0_localhost_run.sh"
    assert script.exists() is (outcome == 0)
    if outcome == 0:
        execute.assert_called_once_with(f"bash {script}", False, stream_output=True)
        assert "--enable_gpu_health_check" not in _command(script)
    else:
        execute.assert_not_called()
