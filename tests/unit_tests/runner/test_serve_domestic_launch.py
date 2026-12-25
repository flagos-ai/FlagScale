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

"""Zero-mock CPU regression tests for domestic accelerator serve launch scripts."""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from flagscale.runner.backend.backend_native_serve import NativeServeBackend
from flagscale.runner.backend.backend_sglang import SglangBackend
from flagscale.runner.backend.backend_vllm import VllmBackend
from flagscale.runner.backend.serve_launch_utils import (
    count_visible_devices,
    format_envs_export_str,
    format_inline_env_assignments,
    format_ray_resources_arg,
    format_shell_single_quoted_arg,
    resolve_disagg_resource_type,
    resolve_visible_devices_env,
)
from flagscale.runner.launcher.launcher_cloud import CloudLauncher
from flagscale.runner.runner_serve import (
    CloudServeRunner,
    SSHServeRunner,
    _generate_cloud_run_script_serve,
    _generate_run_script_serve,
    _generate_stop_script,
)
from flagscale.runner.utils import ResourceManager, get_addr


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _install_shell_harness(tmp_path: Path) -> tuple[Path, Path]:
    """Install real executable stubs for ray/vllm/ssh/docker/pkill in tmp_path/bin.

    The ``ssh`` and ``docker`` stubs execute their received command strings through
    real ``/bin/bash -c`` so multi-layer shell quoting is exercised end-to-end.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    capture_log = tmp_path / "capture.jsonl"
    python_exe = sys.executable

    recorder_body = (
        f"#!{python_exe}\n"
        "import json, os, sys\n"
        "tool = os.path.basename(sys.argv[0])\n"
        "record = {\n"
        "    'tool': tool,\n"
        "    'argv': sys.argv[1:],\n"
        "    'ssh_host': os.environ.get('SIMULATED_SSH_HOST'),\n"
        "    'docker_ctr': os.environ.get('SIMULATED_DOCKER_CTR'),\n"
        "    'visible_envs': {\n"
        "        k: v for k, v in os.environ.items() if k.endswith('_VISIBLE_DEVICES')\n"
        "    },\n"
        "    'hccl_if_ip': os.environ.get('HCCL_IF_IP'),\n"
        "    'opt_with_space': os.environ.get('OPT_WITH_SPACE'),\n"
        "    'none_var_present': 'NONE_VAR' in os.environ,\n"
        "    'before_marker': os.environ.get('BEFORE_MARKER'),\n"
        "    'override_var': os.environ.get('OVERRIDE_VAR'),\n"
        "}\n"
        "with open(os.environ['CAPTURE_LOG'], 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(record) + '\\n')\n"
    )
    _write_executable(bin_dir / "ray", recorder_body)
    _write_executable(bin_dir / "vllm", recorder_body)
    _write_executable(bin_dir / "pkill", recorder_body)

    ssh_body = (
        f"#!{python_exe}\n"
        "import os, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "idx = 0\n"
        "while idx < len(args) and args[idx].startswith('-'):\n"
        "    if args[idx] == '-p':\n"
        "        idx += 2\n"
        "    else:\n"
        "        idx += 1\n"
        "host = args[idx]\n"
        "assert len(args) == idx + 2, f'unexpected split ssh command args: {args}'\n"
        "remote_cmd = args[idx + 1]\n"
        "env = os.environ.copy()\n"
        "env['SIMULATED_SSH_HOST'] = host\n"
        "env.pop('SIMULATED_DOCKER_CTR', None)\n"
        "subprocess.run(['/bin/bash', '-c', remote_cmd], env=env, check=True)\n"
    )
    _write_executable(bin_dir / "ssh", ssh_body)

    docker_body = (
        f"#!{python_exe}\n"
        "import os, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "assert len(args) == 5, f'unexpected docker argv length (quoting split?): {args}'\n"
        "assert args[0] == 'exec', f'unexpected docker args: {args}'\n"
        "ctr = args[1]\n"
        "assert args[2] == '/bin/bash' and args[3] == '-c', f'unexpected docker exec: {args}'\n"
        "container_cmd = args[4]\n"
        "env = os.environ.copy()\n"
        "env['SIMULATED_DOCKER_CTR'] = ctr\n"
        "subprocess.run(['/bin/bash', '-c', container_cmd], env=env, check=True)\n"
    )
    _write_executable(bin_dir / "docker", docker_body)

    return bin_dir, capture_log


def _run_generated_script(
    script_path: str,
    bin_dir: Path,
    capture_log: Path,
    *,
    expected_tool: str | None = None,
    expected_records: int | None = None,
) -> list[dict]:
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["CAPTURE_LOG"] = str(capture_log)
    for key in list(env):
        if key.endswith("_VISIBLE_DEVICES") or key in (
            "SIMULATED_SSH_HOST",
            "SIMULATED_DOCKER_CTR",
            "HCCL_IF_IP",
            "OPT_WITH_SPACE",
            "NONE_VAR",
            "BEFORE_MARKER",
            "OVERRIDE_VAR",
        ):
            env.pop(key, None)

    result = subprocess.run(
        ["/bin/bash", script_path],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    assert result.returncode == 0, (
        f"Generated script failed (rc={result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    deadline = time.monotonic() + 5.0
    records: list[dict] = []
    while True:
        if capture_log.exists():
            lines = [
                line
                for line in capture_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            records = [json.loads(line) for line in lines]
        matched = [r for r in records if r["tool"] == expected_tool] if expected_tool else records
        if expected_records is None or len(matched) >= expected_records:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)

    return records


def _extract_flag_value(argv: list[str], flag: str) -> str:
    prefix = f"{flag}="
    for idx, token in enumerate(argv):
        if token.startswith(prefix):
            return token[len(prefix) :]
        if token == flag and idx + 1 < len(argv):
            return argv[idx + 1]
    raise AssertionError(f"Flag {flag!r} not found in argv: {argv!r}")


def _make_base_config(
    tmp_path: Path,
    *,
    backend: str = "vllm",
    engine: str = "vllm",
    runner_type: str = "ssh",
    nodes: list | None = None,
    device_type: str | None = None,
    nproc_per_node: int | str | None = None,
    docker: str | None = None,
    envs: dict | None = None,
    envs_is_null: bool = False,
    deploy: dict | None = None,
    engine_args: dict | None = None,
    cmds: dict | None = None,
):
    exp_dir = tmp_path / "exp"
    log_dir = exp_dir / "logs"
    scripts_dir = log_dir / "scripts"
    pids_dir = log_dir / "pids"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    pids_dir.mkdir(parents=True, exist_ok=True)

    runner_cfg: dict = {
        "type": runner_type,
        "ssh_port": 22,
        "no_shared_fs": False,
        "deploy": deploy if deploy is not None else {"use_fs_serve": True},
    }
    if runner_type == "cloud":
        runner_cfg["master_addr"] = socket.gethostname()
        runner_cfg["master_port"] = 6379
    if device_type is not None:
        runner_cfg["device_type"] = device_type
    if nproc_per_node is not None:
        runner_cfg["nproc_per_node"] = nproc_per_node
    if docker is not None:
        runner_cfg["docker"] = docker

    serve_item: dict = {
        "serve_id": "test_model",
        "engine": engine,
        "engine_args": engine_args
        if engine_args is not None
        else {"model": "/models/qwen", "tensor_parallel_size": 2, "port": 8000},
    }

    cfg_dict: dict = {
        "experiment": {
            "exp_name": "domestic_serve_test",
            "exp_dir": str(exp_dir),
            "task": {"type": "serve", "backend": backend},
            "runner": runner_cfg,
            "envs": None if envs_is_null else (envs if envs is not None else {}),
            "cmds": cmds if cmds is not None else {},
        },
        "logging": {
            "log_dir": str(log_dir),
            "scripts_dir": str(scripts_dir),
            "pids_dir": str(pids_dir),
        },
        "serve": [serve_item],
    }
    if nodes is not None:
        cfg_dict["nodes"] = nodes

    return OmegaConf.create(cfg_dict)


def _generate_script_for_target(target: str, config) -> str:
    if target == "vllm":
        backend = VllmBackend.__new__(VllmBackend)
        backend.config = config
        backend.task_type = "serve"
        backend.launcher_type = "ssh"
        return backend.generate_run_script(config, "localhost", 0, "true", background=False)
    if target == "vllm_cloud":
        backend = VllmBackend.__new__(VllmBackend)
        backend.config = config
        backend.task_type = "serve"
        backend.launcher_type = "cloud"
        return backend.generate_run_script(config, "localhost", 0, "true", background=False)
    if target == "native":
        backend = NativeServeBackend.__new__(NativeServeBackend)
        backend.config = config
        backend.use_fs_serve = True
        return backend.generate_run_script(config, "localhost", 0, "true", background=False)
    if target == "runner_serve":
        return _generate_run_script_serve(config, "localhost", 0, "true", background=False)
    if target == "runner_serve_cloud":
        return _generate_cloud_run_script_serve(config, "localhost", 0, "true", background=False)
    raise ValueError(f"Unknown target: {target}")


@pytest.mark.parametrize(
    "mode", ["local", "local_in_single_quotes", "ssh_double_quotes", "ssh_docker_single_quotes"]
)
@pytest.mark.parametrize(
    "payload",
    [
        '{"NPU": 8}',
        '{"kv_connector": "P2pNcclConnector", "kv_port": "14579"}',
        """{"special": "a'b \\"c\\" $HOME `id` \\\\end"}""",
    ],
)
def test_shell_single_quoted_arg_roundtrip_real_bash(
    tmp_path: Path, mode: str, payload: str
) -> None:
    """Verify exact round-trip preservation across 1-, 2-, and 3-layer bash nesting."""
    echo_arg = tmp_path / "echo_arg"
    _write_executable(
        echo_arg,
        f"#!{sys.executable}\nimport sys\nsys.stdout.write(sys.argv[1])\n",
    )
    formatted = format_shell_single_quoted_arg(payload, mode=mode)
    cmd_prefix = str(echo_arg)

    if mode == "local":
        script = f"{cmd_prefix} {formatted}"
        out = subprocess.check_output(["/bin/bash", "-c", script], text=True)
    elif mode == "local_in_single_quotes":
        script = f"cmd='{cmd_prefix} {formatted}'\n/bin/bash -c \"$cmd\""
        out = subprocess.check_output(["/bin/bash", "-c", script], text=True)
    elif mode == "ssh_double_quotes":
        script = f'remote="{cmd_prefix} {formatted}"\n/bin/bash -c "$remote"'
        out = subprocess.check_output(["/bin/bash", "-c", script], text=True)
    elif mode == "ssh_docker_single_quotes":
        script = f'remote="/bin/bash -c \'{cmd_prefix} {formatted}\'"\n/bin/bash -c "$remote"'
        out = subprocess.check_output(["/bin/bash", "-c", script], text=True)
    else:
        raise AssertionError(mode)

    assert out == payload


@pytest.mark.parametrize(
    "target", ["vllm", "vllm_cloud", "native", "runner_serve", "runner_serve_cloud"]
)
@pytest.mark.parametrize(
    ("device_type", "slots", "expected_slots"),
    [("NPU", 8, 8), ("musa", "4", 4), ("gcu", 2, 2)],
)
def test_single_node_ray_resources_json_valid_real_bash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    device_type: str,
    slots: int | str,
    expected_slots: int,
) -> None:
    """Single-node SSH and Cloud scripts must pass valid numeric JSON to ray --resources."""
    bin_dir, capture_log = _install_shell_harness(tmp_path)
    monkeypatch.setenv("AIRS_ACCELERATOR_NUM", str(slots))
    config = _make_base_config(
        tmp_path,
        runner_type="cloud" if "cloud" in target else "ssh",
        device_type=device_type,
        nproc_per_node=slots,
    )
    script_path = _generate_script_for_target(target, config)
    records = _run_generated_script(
        script_path, bin_dir, capture_log, expected_tool="ray", expected_records=1
    )

    ray_starts = [r for r in records if r["tool"] == "ray" and "start" in r["argv"]]
    assert len(ray_starts) == 1
    parsed = json.loads(_extract_flag_value(ray_starts[0]["argv"], "--resources"))
    assert parsed == {device_type: expected_slots}
    assert isinstance(parsed[device_type], int)


@pytest.mark.parametrize(
    "target", ["vllm", "vllm_cloud", "native", "runner_serve", "runner_serve_cloud"]
)
@pytest.mark.parametrize(
    ("device_type", "expected_flag"), [("GPU", "--num-gpus=4"), ("CPU", "--num-cpus=4")]
)
def test_single_node_uppercase_gpu_cpu_uses_builtin_ray_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    device_type: str,
    expected_flag: str,
) -> None:
    """Uppercase GPU/CPU must use Ray's built-in --num-gpus/--num-cpus flags, never --resources."""
    bin_dir, capture_log = _install_shell_harness(tmp_path)
    monkeypatch.setenv("AIRS_ACCELERATOR_NUM", "4")
    config = _make_base_config(
        tmp_path,
        runner_type="cloud" if "cloud" in target else "ssh",
        device_type=device_type,
        nproc_per_node=4,
    )
    script_path = _generate_script_for_target(target, config)
    records = _run_generated_script(
        script_path, bin_dir, capture_log, expected_tool="ray", expected_records=1
    )
    ray_starts = [r for r in records if r["tool"] == "ray" and "start" in r["argv"]]
    assert len(ray_starts) == 1
    assert expected_flag in ray_starts[0]["argv"]
    assert all(not tok.startswith("--resources") for tok in ray_starts[0]["argv"])


@pytest.mark.parametrize("target", ["vllm", "native", "runner_serve"])
@pytest.mark.parametrize("docker_name", [None, "flagscale_ascend_ctr"])
def test_multinode_ray_worker_resources_json_valid_ssh_and_docker(
    tmp_path: Path, target: str, docker_name: str | None
) -> None:
    """Multi-node master + workers must pass valid JSON and quoted envs over SSH & Docker."""
    bin_dir, capture_log = _install_shell_harness(tmp_path)
    nodes = [
        ["10.0.0.1", {"slots": 8, "type": "NPU", "port": 6379}],
        ["10.0.0.2", {"slots": 8, "type": "NPU"}],
        ["10.0.0.3", {"slots": 4, "type": "musa"}],
    ]
    config = _make_base_config(
        tmp_path,
        nodes=nodes,
        docker=docker_name,
        envs={
            "GLOO_SOCKET_IFNAME": "eth0",
            "OPT_WITH_SPACE": "hello world",
            "NONE_VAR": None,
            "device_type_specific": {"NPU": {"X": 1}},
            "nodes_envs": {
                "10.0.0.2": {"HCCL_IF_IP": "10.0.0.2"},
                "10.0.0.3": {"HCCL_IF_IP": "10.0.0.3"},
            },
        },
    )
    script_path = _generate_script_for_target(target, config)
    script_text = Path(script_path).read_text(encoding="utf-8")
    assert "nodes_envs" not in script_text
    assert "device_type_specific" not in script_text

    records = _run_generated_script(script_path, bin_dir, capture_log)

    ray_starts = [r for r in records if r["tool"] == "ray" and "start" in r["argv"]]
    assert len(ray_starts) == 3

    master, worker_npu, worker_musa = ray_starts
    assert json.loads(_extract_flag_value(master["argv"], "--resources")) == {"NPU": 8}
    assert master["ssh_host"] is None
    assert master["opt_with_space"] == "hello world"
    assert master["none_var_present"] is False

    assert json.loads(_extract_flag_value(worker_npu["argv"], "--resources")) == {"NPU": 8}
    assert worker_npu["ssh_host"] == "10.0.0.2"
    assert worker_npu["docker_ctr"] == docker_name
    assert worker_npu["opt_with_space"] == "hello world"
    assert worker_npu["hccl_if_ip"] == "10.0.0.2"

    assert json.loads(_extract_flag_value(worker_musa["argv"], "--resources")) == {"musa": 4}
    assert worker_musa["ssh_host"] == "10.0.0.3"
    assert worker_musa["docker_ctr"] == docker_name
    assert worker_musa["opt_with_space"] == "hello world"
    assert worker_musa["hccl_if_ip"] == "10.0.0.3"


@pytest.mark.parametrize("target", ["vllm", "runner_serve"])
@pytest.mark.parametrize("docker_name", [None, "ascend_pd_ctr"])
def test_disagg_pd_ascend_npu_quotes_spaces_precedence_and_kv_json(
    tmp_path: Path, target: str, docker_name: str | None
) -> None:
    """Disaggregated PD on Ascend NPU must handle quotes in before_start, spaces/None/nested
    dicts in envs, JSON engine_args, strictest device-isolation precedence, and SSH/Docker quoting.
    """
    bin_dir, capture_log = _install_shell_harness(tmp_path)
    nodes = [
        ["10.0.0.1", {"slots": 4, "type": "NPU"}],
        ["10.0.0.2", {"slots": 4, "type": "NPU"}],
    ]
    config = _make_base_config(
        tmp_path,
        nodes=nodes,
        device_type="npu",  # lowercase vs uppercase NPU in hostfile (P1-2 regression)
        docker=docker_name,
        cmds={
            "before_start": (
                "export BEFORE_MARKER='single ok' && "
                'export OVERRIDE_VAR="from before" && '
                "export ASCEND_RT_VISIBLE_DEVICES=9,9"
            )
        },
        envs={
            "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
            "ASCEND_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
            "OPT_WITH_SPACE": "hello world",
            "OVERRIDE_VAR": "from envs",
            "NONE_VAR": None,
            "device_type_specific": {"NPU": {"A": 1}},
            "VLLM_USE_V1": "true",
            "nodes_envs": {
                "10.0.0.1": {"HCCL_IF_IP": "10.0.0.1", "OVERRIDE_VAR": "from node_1"},
                "10.0.0.2": {"HCCL_IF_IP": "10.0.0.2", "OVERRIDE_VAR": "from node_2"},
            },
        },
        deploy={
            "use_fs_serve": True,
            "prefill_decode_disaggregation": True,
            "prefill_num": 2,
            "decode_num": 2,
            "prefill_address": "auto",
            "decode_address": "auto",
            "pd_proxy_port": 30001,
        },
        engine_args={
            "model": "/models/qwen",
            "tensor_parallel_size": 2,
            "port": 8000,
            "additional_config": '{"ascend_scheduler_config": {"enabled": true}}',
        },
    )
    script_path = _generate_script_for_target(target, config)
    script_text = Path(script_path).read_text(encoding="utf-8")
    assert "nodes_envs" not in script_text
    assert "device_type_specific" not in script_text

    records = _run_generated_script(
        script_path, bin_dir, capture_log, expected_tool="vllm", expected_records=4
    )
    vllm_calls = [r for r in records if r["tool"] == "vllm"]
    assert len(vllm_calls) == 4

    producers = []
    consumers = []
    for rec in vllm_calls:
        kv_cfg = json.loads(_extract_flag_value(rec["argv"], "--kv-transfer-config"))
        add_cfg = json.loads(_extract_flag_value(rec["argv"], "--additional-config"))
        assert add_cfg == {"ascend_scheduler_config": {"enabled": True}}
        assert kv_cfg["kv_connector"] == "P2pNcclConnector"
        assert kv_cfg["kv_connector_extra_config"]["proxy_ip"] == "10.0.0.1"
        assert kv_cfg["kv_connector_extra_config"]["proxy_port"] == "30001"
        assert rec["opt_with_space"] == "hello world"
        assert rec["none_var_present"] is False
        assert rec["before_marker"] == "single ok"
        assert "CUDA_VISIBLE_DEVICES" not in rec["visible_envs"]
        if kv_cfg["kv_role"] == "kv_producer":
            producers.append(rec)
        else:
            consumers.append(rec)

    assert len(producers) == 2
    assert len(consumers) == 2

    assert sorted(r["visible_envs"]["ASCEND_RT_VISIBLE_DEVICES"] for r in producers) == [
        "0,1",
        "2,3",
    ]
    assert all(
        r["ssh_host"] is None
        and r["hccl_if_ip"] == "10.0.0.1"
        and r["override_var"] == "from node_1"
        for r in producers
    )

    assert sorted(r["visible_envs"]["ASCEND_RT_VISIBLE_DEVICES"] for r in consumers) == [
        "0,1",
        "2,3",
    ]
    assert all(
        r["ssh_host"] == "10.0.0.2"
        and r["docker_ctr"] == docker_name
        and r["hccl_if_ip"] == "10.0.0.2"
        and r["override_var"] == "from node_2"
        for r in consumers
    )


@pytest.mark.parametrize("target", ["vllm", "runner_serve"])
def test_disagg_pd_single_node_auto_and_heterogeneous_sku_names(
    tmp_path: Path, target: str
) -> None:
    """Single-node auto PD and heterogeneous SKU names (910B + A100) must isolate native devices."""
    # Case 1: single-node auto PD with envs: null (P1-6 + single-node PD)
    s1_dir = tmp_path / "single"
    bin_dir_1, capture_log_1 = _install_shell_harness(s1_dir)
    cfg_single = _make_base_config(
        s1_dir,
        nodes=[["10.0.0.1", {"slots": 4, "type": "NPU"}]],
        envs_is_null=True,
        deploy={
            "use_fs_serve": True,
            "prefill_decode_disaggregation": True,
            "prefill_num": 1,
            "decode_num": 1,
            "pd_proxy_port": 30011,
        },
        engine_args={"model": "/models/qwen", "tensor_parallel_size": 2, "port": 8000},
    )
    script_single = _generate_script_for_target(target, cfg_single)
    recs_single = _run_generated_script(
        script_single, bin_dir_1, capture_log_1, expected_tool="vllm", expected_records=2
    )
    vllm_single = [r for r in recs_single if r["tool"] == "vllm"]
    assert sorted(r["visible_envs"]["ASCEND_RT_VISIBLE_DEVICES"] for r in vllm_single) == [
        "0,1",
        "2,3",
    ]

    # Case 2: heterogeneous SKU names (910B Prefill + A100 Decode) with both env vars in global envs
    s2_dir = tmp_path / "hetero"
    bin_dir_2, capture_log_2 = _install_shell_harness(s2_dir)
    cfg_hetero = _make_base_config(
        s2_dir,
        nodes=[
            ["10.0.0.1", {"slots": 4, "type": "910B3"}],
            ["10.0.0.2", {"slots": 4, "type": "A100"}],
        ],
        device_type="910b3",
        envs={
            "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        },
        deploy={
            "use_fs_serve": True,
            "prefill_decode_disaggregation": True,
            "prefill_num": 1,
            "decode_num": 1,
            "prefill_address": "10.0.0.1",
            "decode_address": "10.0.0.2",
            "pd_proxy_port": 30012,
        },
        engine_args={"model": "/models/qwen", "tensor_parallel_size": 2, "port": 8000},
    )
    script_hetero = _generate_script_for_target(target, cfg_hetero)
    recs_hetero = _run_generated_script(
        script_hetero, bin_dir_2, capture_log_2, expected_tool="vllm", expected_records=2
    )
    vllm_hetero = [r for r in recs_hetero if r["tool"] == "vllm"]
    by_role = {
        json.loads(_extract_flag_value(r["argv"], "--kv-transfer-config"))["kv_role"]: r
        for r in vllm_hetero
    }
    assert by_role["kv_producer"]["visible_envs"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert by_role["kv_consumer"]["visible_envs"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert by_role["kv_consumer"]["ssh_host"] == "10.0.0.2"


@pytest.mark.parametrize("docker_name", [None, "flagscale_ctr"])
def test_stop_scripts_and_sglang_execute_real_bash_without_leaks(
    tmp_path: Path, docker_name: str | None
) -> None:
    """Stop scripts (vLLM/NativeServe/SGLang/runner_serve) and SGLang run cleanup must
    exclude nodes_envs/nested dicts, quote values with spaces, and execute cleanly in real bash.
    """
    bin_dir, capture_log = _install_shell_harness(tmp_path)
    nodes = [
        ["10.0.0.1", {"slots": 8, "type": "NPU"}],
        ["10.0.0.2", {"slots": 8, "type": "NPU"}],
    ]
    envs = {
        "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3",
        "OPT_WITH_SPACE": "hello world",
        "NONE_VAR": None,
        "nodes_envs": {"10.0.0.1": {"HCCL_IF_IP": "10.0.0.1"}},
    }
    config = _make_base_config(
        tmp_path,
        nodes=nodes,
        docker=docker_name,
        envs=envs,
        deploy={"use_fs_serve": True, "prefill_decode_disaggregation": False},
    )

    scripts: list[str] = []

    vllm_ssh = VllmBackend.__new__(VllmBackend)
    vllm_ssh.config = config
    vllm_ssh.task_type = "serve"
    vllm_ssh.launcher_type = "ssh"
    scripts.append(vllm_ssh.generate_stop_script(config, "localhost", 0))

    vllm_cloud = VllmBackend.__new__(VllmBackend)
    vllm_cloud.config = config
    vllm_cloud.task_type = "serve"
    vllm_cloud.launcher_type = "cloud"
    scripts.append(vllm_cloud.generate_stop_script(config, "cloudhost", 0))

    native = NativeServeBackend.__new__(NativeServeBackend)
    native.config = config
    native.use_fs_serve = True
    scripts.append(native.generate_stop_script(config, "nativehost", 0))

    sglang_cfg = _make_base_config(
        tmp_path / "sglang",
        backend="sglang",
        engine="sglang",
        nodes=nodes,
        docker=docker_name,
        envs=envs,
    )
    sglang_cfg.experiment.runner.nnodes = 2
    sglang_cfg.experiment.runner.master_addr = "10.0.0.1"
    sglang_cfg.experiment.runner.master_port = 30000
    sglang = SglangBackend.__new__(SglangBackend)
    sglang.config = sglang_cfg
    sglang_stop = sglang.generate_stop_script(sglang_cfg, "sglanghost", 0)
    sglang_run = sglang.generate_run_script(sglang_cfg, "sglanghost", 0, "true", background=False)
    scripts.append(sglang_stop)

    scripts.append(_generate_stop_script(config, "runnerhost", 0))

    for script in scripts:
        content = Path(script).read_text(encoding="utf-8")
        assert "nodes_envs" not in content, f"Leaked nodes_envs in {script}:\n{content}"
        if capture_log.exists():
            capture_log.unlink()
        records = _run_generated_script(script, bin_dir, capture_log)
        remote_recs = [r for r in records if r["ssh_host"] == "10.0.0.2"]
        assert remote_recs, f"Expected remote ssh execution in {script}"
        assert all(r["docker_ctr"] == docker_name for r in remote_recs)
        assert all(r["opt_with_space"] == "hello world" for r in remote_recs)

    for sglang_script in (sglang_run, sglang_stop):
        sglang_text = Path(sglang_script).read_text(encoding="utf-8")
        assert "nodes_envs" not in sglang_text
        assert "pkill -f 'sglang.launch_server' && pkill -f python" not in sglang_text
        syntax_check = subprocess.run(
            ["/bin/bash", "-n", sglang_script], capture_output=True, text=True
        )
        assert syntax_check.returncode == 0, syntax_check.stderr


def test_runners_and_cloud_launcher_envs_null_nodes_envs_and_visible_devices(
    tmp_path: Path,
) -> None:
    """SSHServeRunner, CloudServeRunner, and CloudLauncher must filter nodes_envs/mappings/None
    and count runtime domestic *_VISIBLE_DEVICES without container pass-through poisoning.
    """
    envs = {
        "MTHREADS_VISIBLE_DEVICES": "all",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "ASCEND_VISIBLE_DEVICES": "0,1",
        "CUDA_VISIBLE_DEVICES": None,
        "MUSA_VISIBLE_DEVICES": "0,1,2,3",
        "nodes_envs": {"10.0.0.1": {"HCCL_IF_IP": "10.0.0.1"}},
        "device_type_specific": {"musa": {"X": 1}},
    }
    assert count_visible_devices(envs, device_type="musa") == 4
    assert count_visible_devices(envs) == 4
    assert count_visible_devices({"MTHREADS_VISIBLE_DEVICES": "all"}) is None
    assert count_visible_devices({"NVIDIA_VISIBLE_DEVICES": "all"}) is None
    assert count_visible_devices({"MUSA_VISIBLE_DEVICES": 0}) == 1
    assert count_visible_devices({"MUSA_VISIBLE_DEVICES": True}) is None
    assert count_visible_devices(None) is None

    inline = format_inline_env_assignments(envs)
    assert all(not item.startswith("nodes_envs=") for item in inline)
    assert all(not item.startswith("device_type_specific=") for item in inline)
    assert all(not item.startswith("CUDA_VISIBLE_DEVICES=") for item in inline)
    assert "MUSA_VISIBLE_DEVICES=0,1,2,3" in inline

    # Verify CloudLauncher._run_each and run with dryrun=True (real script generation, zero mocks)
    cfg = _make_base_config(
        tmp_path,
        runner_type="cloud",
        device_type="musa",
        nproc_per_node=4,
        envs=envs,
    )
    vllm_cloud = VllmBackend.__new__(VllmBackend)
    vllm_cloud.config = cfg
    vllm_cloud.task_type = "serve"
    vllm_cloud.launcher_type = "cloud"
    vllm_cloud.user_args = ["--config-path=/tmp/serve.yaml"]
    vllm_cloud.user_envs = cfg.experiment.get("envs", None) or {}
    vllm_cloud.user_script = "flagscale/serve/run_fs_serve_vllm.py"

    launcher = CloudLauncher(cfg, vllm_cloud)
    launcher.run(background=True, dryrun=True)
    node_id = get_addr()
    generated = (
        Path(cfg.logging.scripts_dir) / node_id / "host_0_localhost_run.sh"
        if node_id
        else Path(cfg.logging.scripts_dir) / "host_0_localhost_run.sh"
    )
    content = generated.read_text(encoding="utf-8")
    assert "nodes_envs" not in content
    assert "device_type_specific" not in content
    assert "export MUSA_VISIBLE_DEVICES='0,1,2,3'" in content
    assert "MUSA_VISIBLE_DEVICES=0,1,2,3 python" in content

    # Verify CloudServeRunner and SSHServeRunner handle envs: null and MTHREADS_VISIBLE_DEVICES=all
    cfg_null = _make_base_config(
        tmp_path / "null_envs",
        runner_type="cloud",
        device_type="musa",
        nproc_per_node=4,
        envs_is_null=True,
    )
    cloud_runner = CloudServeRunner.__new__(CloudServeRunner)
    cloud_runner.config = cfg_null
    cloud_runner.user_envs = cfg_null.experiment.get("envs", None) or {}
    cloud_runner.user_script = "flagscale/serve/run_fs_serve_vllm.py"
    cloud_runner.user_args = []
    cloud_runner.run(background=True, dryrun=True)

    cfg_mthreads = _make_base_config(
        tmp_path / "mthreads_all",
        runner_type="ssh",
        device_type="musa",
        nproc_per_node=4,
        envs={"MTHREADS_VISIBLE_DEVICES": "all", "nodes_envs": {"h1": {"A": 1}}},
    )
    ssh_runner = SSHServeRunner.__new__(SSHServeRunner)
    ssh_runner.config = cfg_mthreads
    ssh_runner.user_envs = cfg_mthreads.experiment.get("envs", None) or {}
    ssh_runner.user_script = "flagscale/serve/run_fs_serve_vllm.py"
    ssh_runner.user_args = []
    ssh_runner.run(background=True, dryrun=True)
    ssh_script = Path(cfg_mthreads.logging.scripts_dir) / "host_0_localhost_run.sh"
    ssh_content = ssh_script.read_text(encoding="utf-8")
    assert "nodes_envs" not in ssh_content
    assert "--resources='{\"musa\": 4}'" in ssh_content


@pytest.mark.parametrize(
    ("resource_type", "expected_env"),
    [
        ("NPU", "ASCEND_RT_VISIBLE_DEVICES"),
        ("ascend910b", "ASCEND_RT_VISIBLE_DEVICES"),
        ("910B", "ASCEND_RT_VISIBLE_DEVICES"),
        ("910B3", "ASCEND_RT_VISIBLE_DEVICES"),
        ("910C", "ASCEND_RT_VISIBLE_DEVICES"),
        ("310P", "ASCEND_RT_VISIBLE_DEVICES"),
        ("musa", "MUSA_VISIBLE_DEVICES"),
        ("moore_s4000", "MUSA_VISIBLE_DEVICES"),
        ("S4000", "MUSA_VISIBLE_DEVICES"),
        ("gcu", "TOPS_VISIBLE_DEVICES"),
        ("enflame", "TOPS_VISIBLE_DEVICES"),
        ("xpu", "XPU_VISIBLE_DEVICES"),
        ("kunlunxin", "XPU_VISIBLE_DEVICES"),
        ("mlu", "MLU_VISIBLE_DEVICES"),
        ("cambricon", "MLU_VISIBLE_DEVICES"),
        ("dcu", "HIP_VISIBLE_DEVICES"),
        ("k100_ai", "HIP_VISIBLE_DEVICES"),
        ("rocm", "HIP_VISIBLE_DEVICES"),
        ("amd_gpu", "HIP_VISIBLE_DEVICES"),
        ("MI300X", "HIP_VISIBLE_DEVICES"),
        ("gfx942", "HIP_VISIBLE_DEVICES"),
        ("gpu", "CUDA_VISIBLE_DEVICES"),
        ("A100", "CUDA_VISIBLE_DEVICES"),
        ("A800", "CUDA_VISIBLE_DEVICES"),
        ("H100", "CUDA_VISIBLE_DEVICES"),
        ("metax", "CUDA_VISIBLE_DEVICES"),
        ("iluvatar", "CUDA_VISIBLE_DEVICES"),
        ("gpu_amd64", "CUDA_VISIBLE_DEVICES"),
        ("desktops_gpu", "CUDA_VISIBLE_DEVICES"),
    ],
)
def test_vendor_visible_devices_mapping(resource_type: str, expected_env: str) -> None:
    assert (
        resolve_visible_devices_env(
            resource_type,
            envs={"OTHER_VISIBLE_DEVICES": "0,1"},
        )
        == expected_env
    )


def test_visible_devices_container_vars_ignored_and_resource_type_case_handling(
    tmp_path: Path,
) -> None:
    # Container pass-through vars must NEVER hijack runtime visible-devices selection
    assert (
        resolve_visible_devices_env(
            "musa",
            node_envs={"MTHREADS_VISIBLE_DEVICES": "all", "MUSA_VISIBLE_DEVICES": "0,1"},
        )
        == "MUSA_VISIBLE_DEVICES"
    )
    assert (
        resolve_visible_devices_env("NPU", node_envs={"ASCEND_VISIBLE_DEVICES": "4,5"})
        == "ASCEND_RT_VISIBLE_DEVICES"
    )
    assert (
        resolve_visible_devices_env("gpu", node_envs={"NVIDIA_VISIBLE_DEVICES": "all"})
        == "CUDA_VISIBLE_DEVICES"
    )
    # Unanchored substring false positive ("npu" inside "input") must NOT match Ascend
    assert resolve_visible_devices_env("input_node") == "CUDA_VISIBLE_DEVICES"

    # Per-node runtime override wins over resource_type mapping
    assert (
        resolve_visible_devices_env(
            "NPU",
            envs={"CUDA_VISIBLE_DEVICES": "0"},
            node_envs={"CUSTOM_NPU_VISIBLE_DEVICES": "0,1"},
        )
        == "CUSTOM_NPU_VISIBLE_DEVICES"
    )
    # Unknown custom accelerator falls back to global runtime *_VISIBLE_DEVICES
    assert (
        resolve_visible_devices_env(
            "custom_chip",
            envs={"NVIDIA_VISIBLE_DEVICES": "all", "CUSTOM_CHIP_VISIBLE_DEVICES": "0"},
        )
        == "CUSTOM_CHIP_VISIBLE_DEVICES"
    )
    assert resolve_visible_devices_env("custom_chip", envs={"FOO": "bar"}) == "CUDA_VISIBLE_DEVICES"

    # format_envs_export_str quotes values and skips None / nested mappings
    assert (
        format_envs_export_str(
            {"A": 1, "B": None, "nodes_envs": {"h1": {"X": 2}}, "nested": {"k": "v"}, "C": "x y"}
        )
        == "export A='1' && export C='x y'"
    )
    assert format_envs_export_str(None) == ""

    # resolve_disagg_resource_type canonicalizes case against ResourceManager.nodes
    rm = ResourceManager(
        [["10.0.0.1", {"slots": 4, "type": "NPU"}], ["10.0.0.2", {"slots": 4, "type": "GPU"}]]
    )
    cfg = _make_base_config(tmp_path, device_type="npu")
    assert (
        resolve_disagg_resource_type(
            OmegaConf.create({"prefill_device_type": "npu"}),
            cfg,
            rm,
            "10.0.0.1",
            "prefill",
            2,
        )
        == "NPU"
    )
    assert (
        resolve_disagg_resource_type(
            OmegaConf.create({}),
            _make_base_config(tmp_path / "no_dev"),
            rm,
            "auto",
            "decode",
            2,
        )
        == "GPU"
    )
    assert format_ray_resources_arg("NPU", "8") == """--resources='{"NPU": 8}'"""
    with pytest.raises(ValueError, match="numeric"):
        format_ray_resources_arg("NPU", True)
