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

import os
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from flagscale.runner.tracing.config import prepare_trace_launch_config


def _config(tmp_path, tracing):
    return OmegaConf.create(
        {
            "experiment": {
                "runner": {"tracing": tracing},
            },
            "train": {
                "system": {
                    "logging": {"log_dir": str(tmp_path / "logs")},
                }
            },
        }
    )


def test_disabled_tracing_is_a_noop(tmp_path):
    resolved = prepare_trace_launch_config(_config(tmp_path, {"enabled": False}), "run")
    assert resolved.enabled is False
    assert resolved.shell_setup_lines(0) == []
    assert resolved.command_body(0) == "$cmd; sync"


def test_enabled_tracing_renders_cpu_probe_and_analyzer_shell(tmp_path):
    probe = tmp_path / "probe.so"
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "probe_library": str(probe),
            "collective_timeout_s": 12,
            "p2p_timeout_s": 12,
            "p2p_match_window_s": 4,
            "missing_exit_timeout_s": 20,
            "failure_grace_period_s": 20,
            "inspector": {
                "enabled": True,
                "plugin_library": str(tmp_path / "inspector.so"),
                "dump_interval_us": 500,
                "min_size_bytes": 0,
            },
        },
    )

    heartbeat = SimpleNamespace(
        enabled=True,
        heartbeat_dir=str(tmp_path / "heartbeat"),
        process_timeout_s=30,
        checkpoint_timeout_s=300,
        hardware_health_enabled=True,
        hardware_health_stale_after_s=180,
    )
    resolved = prepare_trace_launch_config(config, "run-123", heartbeat)
    shell = "\n".join(resolved.shell_setup_lines(0))

    assert resolved.enabled is True
    assert resolved.trace_dir == os.path.join(str(tmp_path / "logs"), "tracing", "run-123")
    assert "FLAGSCALE_TRACE_ENABLE=1" in shell
    assert "FLAGSCALE_RANK_HEARTBEAT" not in shell
    assert "LD_PRELOAD=" in shell
    assert "flagscale.runner.tracing.monitor" in shell
    assert "--p2p-timeout 12" in shell
    assert "--p2p-match-window 4" in shell
    assert "--missing-exit-timeout 20" in shell
    assert "--checkpoint-timeout 300" in shell
    assert resolved.checkpoint_timeout_s == 300
    assert "--hardware-health" in shell
    assert "--hardware-health-stale-after 180" in shell
    assert "NCCL_PROFILER_PLUGIN=" in shell
    assert "NCCL_INSPECTOR_ENABLE=1" in shell
    assert "NCCL_INSPECTOR_DUMP_VERBOSE=1" in shell
    assert "NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500" in shell
    assert "NCCL_INSPECTOR_DUMP_MIN_SIZE_BYTES=0" in shell
    assert "--inspector-dir" in shell
    assert "rc=\\$?" in resolved.command_body(0)
    assert resolved.shell_setup_lines(1)
    assert "flagscale.runner.tracing.monitor" not in "\n".join(resolved.shell_setup_lines(1))


def test_heartbeat_settings_must_use_the_independent_component(tmp_path):
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "heartbeat_timeout_s": 5,
        },
    )
    with pytest.raises(ValueError, match="moved to experiment.runner.heartbeat"):
        prepare_trace_launch_config(config, "run")


def test_p2p_match_window_cannot_exceed_timeout(tmp_path):
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "p2p_timeout_s": 10,
            "p2p_match_window_s": 11,
        },
    )
    with pytest.raises(ValueError, match="p2p_match_window_s"):
        prepare_trace_launch_config(config, "run")


def test_checkpoint_timeout_cannot_be_shorter_than_normal_thresholds(tmp_path):
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "collective_timeout_s": 10,
            "delayed_enter_threshold_s": 5,
            "checkpoint_timeout_s": 9,
        },
    )
    with pytest.raises(ValueError, match="checkpoint_timeout_s"):
        prepare_trace_launch_config(config, "run")


def test_inspector_requires_an_explicit_plugin_library(tmp_path, monkeypatch):
    monkeypatch.delenv("NCCL_PROFILER_PLUGIN", raising=False)
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "inspector": {"enabled": True},
        },
    )
    with pytest.raises(ValueError, match="plugin_library"):
        prepare_trace_launch_config(config, "run")


def test_no_shared_filesystem_is_rejected_for_cross_rank_analysis(tmp_path):
    config = _config(tmp_path, {"enabled": True})
    config.experiment.runner.no_shared_fs = True
    with pytest.raises(ValueError, match="shared filesystem"):
        prepare_trace_launch_config(config, "run")


def test_profiler_bridge_is_explicit_and_keeps_delegate(tmp_path):
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "inspector": {
                "enabled": True,
                "plugin_library": str(tmp_path / "official.so"),
                "bridge_library": str(tmp_path / "bridge.so"),
            },
        },
    )
    resolved = prepare_trace_launch_config(config, "run")
    shell = "\n".join(resolved.shell_setup_lines(0))
    assert f"export FLAGSCALE_INSPECTOR_DELEGATE={tmp_path / 'official.so'}" in shell
    assert f"export NCCL_PROFILER_PLUGIN={tmp_path / 'bridge.so'}" in shell
    assert "export FLAGSCALE_TRACE_PROFILER_BRIDGE=1" in shell
    assert resolved.retention_window_bytes == 32 * 1024 * 1024
    assert "FLAGSCALE_TRACE_WORKER_SOCKET_DIR" in shell
    assert "FLAGSCALE_TRACE_CUDA_GRAPH" not in shell
    config.experiment.runner.tracing.inspector.cuda_graph = True
    graph = prepare_trace_launch_config(config, "run")
    assert "export FLAGSCALE_TRACE_CUDA_GRAPH=1" in graph.shell_setup_lines(0)
    assert graph.retention_window_bytes == resolved.retention_window_bytes
    config.experiment.runner.tracing.retention_window_bytes = 0
    assert prepare_trace_launch_config(config, "run").retention_window_bytes == 0


def test_bridge_cannot_delegate_to_itself(tmp_path):
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "inspector": {
                "enabled": True,
                "plugin_library": str(tmp_path / "same.so"),
                "bridge_library": str(tmp_path / "same.so"),
            },
        },
    )
    with pytest.raises(ValueError, match="different libraries"):
        prepare_trace_launch_config(config, "run")


def test_legacy_inspector_clears_inherited_bridge_marker(tmp_path):
    config = _config(
        tmp_path,
        {
            "enabled": True,
            "inspector": {
                "enabled": True,
                "plugin_library": str(tmp_path / "official.so"),
            },
        },
    )
    shell = "\n".join(prepare_trace_launch_config(config, "run").shell_setup_lines(0))
    assert "unset FLAGSCALE_TRACE_PROFILER_BRIDGE" in shell


def test_custom_log_root_is_scoped_to_each_launch(tmp_path):
    root = tmp_path / "shared"
    cfg = _config(tmp_path, {"enabled": True, "log_dir": str(root), "probe_library": "probe.so"})
    for run in ("first", "second"):
        launch = prepare_trace_launch_config(cfg, run)
        assert launch.trace_dir == str(root / run)
        assert launch.completion_file == str(root / run / "training.exit_code")
    cfg.experiment.runner.tracing.log_dir = str(root / "second")
    assert prepare_trace_launch_config(cfg, "second").trace_dir == str(root / "second")
