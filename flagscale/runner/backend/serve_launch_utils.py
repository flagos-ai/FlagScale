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

"""Shared shell-quoting and domestic accelerator launch helpers for serve runners."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

_CONTAINER_VISIBLE_DEVICES_VARS: frozenset[str] = frozenset(
    {
        "NVIDIA_VISIBLE_DEVICES",
        "MTHREADS_VISIBLE_DEVICES",
        "ASCEND_VISIBLE_DEVICES",
    }
)

_NON_INDEX_DEVICE_SENTINELS: frozenset[str] = frozenset({"all", "none", "void"})

# Token-level (boundary-anchored) vendor accelerator patterns -> runtime *_VISIBLE_DEVICES.
# Domestic / non-CUDA accelerators are matched before generic GPU/CUDA tokens so names like
# "amd_gpu" map to HIP_VISIBLE_DEVICES while "gpu_amd64" maps to CUDA_VISIBLE_DEVICES.
_VENDOR_VISIBLE_DEVICES_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^(?:npu\d*|ascend[a-z0-9]*|huawei[a-z0-9]*|910[a-z0-9]*|310[a-z0-9]*)$"),
        "ASCEND_RT_VISIBLE_DEVICES",
    ),
    (
        re.compile(
            r"^(?:musa\d*|moore[a-z0-9]*|mthreads[a-z0-9]*|mtt[a-z0-9]*|s[345]000[a-z0-9]*)$"
        ),
        "MUSA_VISIBLE_DEVICES",
    ),
    (
        re.compile(r"^(?:gcu\d*|enflame[a-z0-9]*|tops\d*)$"),
        "TOPS_VISIBLE_DEVICES",
    ),
    (
        re.compile(r"^(?:xpu\d*|kunlun[a-z0-9]*)$"),
        "XPU_VISIBLE_DEVICES",
    ),
    (
        re.compile(r"^(?:mlu\d*|cambricon[a-z0-9]*)$"),
        "MLU_VISIBLE_DEVICES",
    ),
    (
        re.compile(
            r"^(?:dcu\d*|hygon[a-z0-9]*|rocm[a-z0-9]*|amd|hip\d*|k100[a-z0-9]*|mi[23]\d{2}[a-z0-9]*|gfx[0-9a-f]+)$"
        ),
        "HIP_VISIBLE_DEVICES",
    ),
    (
        re.compile(
            r"^(?:gpu\d*|cuda[a-z0-9]*|nvidia[a-z0-9]*|metax[a-z0-9]*|maca[a-z0-9]*|iluvatar[a-z0-9]*|"
            r"a100[a-z0-9]*|a800[a-z0-9]*|a10[a-z0-9]*|a30[a-z0-9]*|a40[a-z0-9]*|"
            r"h100[a-z0-9]*|h800[a-z0-9]*|h200[a-z0-9]*|b100[a-z0-9]*|b200[a-z0-9]*|"
            r"v100[a-z0-9]*|l40[a-z0-9]*|l20[a-z0-9]*|t4|rtx[a-z0-9]*|geforce[a-z0-9]*)$"
        ),
        "CUDA_VISIBLE_DEVICES",
    ),
)


def _escape_for_double_quotes(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")


def format_shell_single_quoted_arg(value: str, *, mode: str = "local") -> str:
    """Format a literal string argument as a single-quoted token for a target shell nesting.

    Modes:
    - ``local``: Written directly in a bash script (single layer).
    - ``local_in_single_quotes``: Embedded inside ``var='...'`` and later executed by
      ``bash -c "$var"`` (two layers, outer single quotes).
    - ``ssh_double_quotes``: Embedded inside ``ssh ... "..."`` (two layers, outer double quotes).
    - ``ssh_docker_single_quotes``: Embedded inside
      ``ssh ... "docker exec <ctr> /bin/bash -c '...'"`` (three layers: local double quotes,
      remote single quotes, container bash).
    """
    inner = "'" + value.replace("'", "'\\''") + "'"
    if mode == "local":
        return inner
    if mode == "local_in_single_quotes":
        return inner.replace("'", "'\\''")
    if mode == "ssh_double_quotes":
        return _escape_for_double_quotes(inner)
    if mode == "ssh_docker_single_quotes":
        remote_single = inner.replace("'", "'\\''")
        return _escape_for_double_quotes(remote_single)
    raise ValueError(f"Unsupported shell quoting mode: {mode!r}")


def _coerce_numeric_slots(slots: int | float | str) -> int | float:
    if isinstance(slots, bool):
        raise ValueError(f"Resource slot count must be numeric, got bool: {slots!r}")
    if isinstance(slots, (int, float)):
        return slots
    if isinstance(slots, str):
        stripped = slots.strip()
        try:
            return int(stripped)
        except ValueError:
            try:
                return float(stripped)
            except ValueError as exc:
                raise ValueError(f"Resource slot count must be numeric, got {slots!r}") from exc
    raise ValueError(f"Resource slot count must be numeric, got {slots!r}")


def format_ray_resources_arg(
    resource_type: str,
    slots: int | float | str,
    *,
    remote_ssh: bool = False,
    in_docker: bool = False,
) -> str:
    """Build a shell-safe ``--resources=...`` flag for ``ray start``."""
    numeric_slots = _coerce_numeric_slots(slots)
    raw_json = json.dumps({resource_type: numeric_slots})
    if not remote_ssh:
        mode = "local"
    elif in_docker:
        mode = "ssh_docker_single_quotes"
    else:
        mode = "ssh_double_quotes"
    return f"--resources={format_shell_single_quoted_arg(raw_json, mode=mode)}"


def format_envs_export_str(envs: Mapping | None, *, mode: str = "local") -> str:
    """Format top-level scalar environment variables with shell quoting for ``mode``.

    Skips ``None`` values and nested mapping entries (such as ``nodes_envs`` or
    ``device_type_specific``) so dict representations never leak into bash scripts.
    """
    if not envs:
        return ""
    parts: list[str] = []
    for key, value in envs.items():
        if key == "nodes_envs" or value is None or isinstance(value, Mapping):
            continue
        quoted = format_shell_single_quoted_arg(str(value), mode=mode)
        parts.append(f"export {key}={quoted}")
    return " && ".join(parts)


def format_inline_env_assignments(envs: Mapping | None) -> list[str]:
    """Return ``KEY=VALUE`` items for ``shlex.join``, excluding ``None`` and nested mappings."""
    if not envs:
        return []
    assignments: list[str] = []
    for key, value in envs.items():
        if key == "nodes_envs" or value is None or isinstance(value, Mapping):
            continue
        assignments.append(f"{key}={value}")
    return assignments


def _match_vendor_visible_devices_env(resource_type: str | None) -> str | None:
    if not resource_type:
        return None
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", str(resource_type).lower()) if tok]
    for pattern, env_name in _VENDOR_VISIBLE_DEVICES_PATTERNS:
        if any(pattern.fullmatch(tok) for tok in tokens):
            return env_name
    return None


def _is_runtime_visible_devices_key(key: object, value: object) -> bool:
    return (
        isinstance(key, str)
        and key.endswith("_VISIBLE_DEVICES")
        and key not in _CONTAINER_VISIBLE_DEVICES_VARS
        and value is not None
        and not isinstance(value, Mapping)
    )


def _canonicalize_resource_type(
    candidate: str,
    nodes: list[dict],
    target_address: str,
) -> str:
    """Canonicalize ``candidate`` to the exact casing stored in ``ResourceManager.nodes``."""
    scoped_nodes = (
        [n for n in nodes if n["address"] == target_address] if target_address != "auto" else nodes
    )
    search_pools = (scoped_nodes, nodes) if target_address != "auto" else (nodes,)
    for pool in search_pools:
        for node in pool:
            if str(node["type"]) == candidate:
                return candidate
        lowered = candidate.lower()
        for node in pool:
            if str(node["type"]).lower() == lowered:
                return str(node["type"])
    return candidate


def resolve_disagg_resource_type(
    deploy_config,
    config,
    resource_manager,
    target_address: str,
    role: str,
    num: int,
) -> str:
    """Resolve the ResourceManager ``resource_type`` for disaggregated PD allocation."""
    role_device = deploy_config.get(f"{role}_device_type", None)
    if role_device:
        return _canonicalize_resource_type(str(role_device), resource_manager.nodes, target_address)

    if target_address != "auto":
        for node in resource_manager.nodes:
            if node["address"] == target_address:
                return str(node["type"])

    runner_cfg = config.experiment.get("runner", None)
    runner_device = runner_cfg.get("device_type", None) if runner_cfg else None
    if runner_device:
        return _canonicalize_resource_type(
            str(runner_device), resource_manager.nodes, target_address
        )

    if target_address != "auto":
        return "gpu"

    # Prefer legacy GPU nodes when available so mixed gpu+other hostfiles stay compatible.
    for node in resource_manager.nodes:
        if str(node["type"]).lower() == "gpu" and (node["slots"] - node["used"]) >= num:
            return str(node["type"])
    for node in resource_manager.nodes:
        if (node["slots"] - node["used"]) >= num:
            return str(node["type"])
    if resource_manager.nodes:
        return str(resource_manager.nodes[0]["type"])
    return "gpu"


def resolve_visible_devices_env(
    resource_type: str,
    envs: Mapping | None = None,
    node_envs: Mapping | None = None,
) -> str:
    """Resolve the runtime vendor visible-devices environment variable for a node/resource type."""
    if node_envs:
        for key, value in node_envs.items():
            if _is_runtime_visible_devices_key(key, value):
                return key

    vendor_env = _match_vendor_visible_devices_env(resource_type)
    if vendor_env is not None:
        return vendor_env

    if envs:
        for key, value in envs.items():
            if _is_runtime_visible_devices_key(key, value):
                return key

    return "CUDA_VISIBLE_DEVICES"


def _parse_visible_device_count(value: object) -> int | None:
    if value is None or isinstance(value, (bool, Mapping)):
        return None
    if isinstance(value, int):
        return 1
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in _NON_INDEX_DEVICE_SENTINELS:
            return None
        devices = [
            d.strip()
            for d in stripped.split(",")
            if d.strip() and d.strip().lower() not in _NON_INDEX_DEVICE_SENTINELS
        ]
        if devices:
            return len(devices)
    return None


def count_visible_devices(
    envs: Mapping | None,
    device_type: str | None = None,
) -> int | None:
    """Count runtime visible devices from ``envs``, ignoring container pass-through vars."""
    if not envs:
        return None

    preferred = _match_vendor_visible_devices_env(device_type)
    if preferred and preferred in envs:
        count = _parse_visible_device_count(envs.get(preferred))
        if count is not None:
            return count

    for key, value in envs.items():
        if _is_runtime_visible_devices_key(key, value):
            count = _parse_visible_device_count(value)
            if count is not None:
                return count
    return None


def build_disagg_vllm_command(
    vllm_serve_cmd: str,
    ids_env: str,
    *,
    envs_str: str = "",
    node_envs_str: str = "",
    before_start_cmd: str = "",
) -> str:
    """Assemble the 1-layer per-instance disaggregated vLLM command.

    Applies broadest-to-narrowest precedence: ``before_start_cmd`` -> ``envs_str`` ->
    ``node_envs_str`` -> ``ids_env`` -> ``vllm_serve_cmd``, so setup scripts and global or
    per-node environment exports cannot clobber per-instance device isolation.
    """
    parts = [
        part
        for part in (before_start_cmd, envs_str, node_envs_str, ids_env, vllm_serve_cmd)
        if part
    ]
    return " && ".join(parts)


def format_remote_ssh_command(
    raw_cmd: str,
    *,
    ssh_port: int | str,
    host: str,
    docker_name: str | None = None,
    background: bool = False,
) -> str:
    """Quote a complete 1-layer bash command safely for bare SSH or Docker-over-SSH."""
    ssh_flags = "-f -n" if background else "-n"
    if docker_name:
        docker_cmd = (
            f"docker exec {docker_name} /bin/bash -c "
            f"{format_shell_single_quoted_arg(raw_cmd, mode='local')}"
        )
        remote_arg = format_shell_single_quoted_arg(docker_cmd, mode="local")
    else:
        remote_arg = format_shell_single_quoted_arg(raw_cmd, mode="local")
    return f"ssh {ssh_flags} -p {ssh_port} {host} {remote_arg}"
