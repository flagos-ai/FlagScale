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
from datetime import datetime

from omegaconf import DictConfig, OmegaConf

from flagscale.runner.backend.backend_base import BackendBase
from flagscale.runner.diagnostics import (
    active_run_id_cleanup_lines,
    active_run_id_file,
    active_run_id_setup_lines,
    diagnostic_command_body,
    read_active_run_id,
)
from flagscale.runner.heartbeat.config import (
    HeartbeatLaunchConfig,
    prepare_heartbeat_launch_config,
)
from flagscale.runner.runner_train import (
    _get_args_megatron,
    _update_config_train,
)
from flagscale.runner.tracing.config import (
    TraceLaunchConfig,
    prepare_trace_launch_config,
)
from flagscale.runner.utils import get_pkg_dir, logger, parse_hostfile, resolve_path

PERF_MONITOR_RUNNER_KEYS = (
    "enable_perf_monitor",
    "perf_log_interval",
    "perf_log_dir",
    "perf_console_output",
    "perf_log_format",
    "perf_memory_tracking",
    "perf_breakdown",
    "perf_max_log_files",
    "perf_model_type",
)


class MegatronBackend(BackendBase):
    def __init__(self, config: DictConfig):
        super().__init__(config)
        self.task_type = getattr(self.config.experiment.task, "type", None)
        assert self.task_type == "train", f"Unsupported task type: {self.task_type}"
        self._prepare()

    def _prepare(self):
        _update_config_train(self.config)
        self._prepare_perf_monitor_config()
        self.user_args = _get_args_megatron(self.config)
        self.rdzv_id = datetime.now().strftime("%Y%m%d_%H%M%S.%f")
        self.diagnostics_run_id = self.rdzv_id
        logging_config = self.config.train.system.logging
        self.active_run_id_file = active_run_id_file(logging_config.pids_dir)
        self.heartbeat_config = prepare_heartbeat_launch_config(self.config, self.rdzv_id)
        self.trace_config = prepare_trace_launch_config(
            self.config, self.rdzv_id, self.heartbeat_config
        )
        action = str(self.config.get("action", "run")).lower()
        diagnostics_enabled = self.heartbeat_config.enabled or self.trace_config.enabled
        if action == "stop" and diagnostics_enabled:
            active_run_id = read_active_run_id(self.active_run_id_file)
            if active_run_id is not None:
                self.diagnostics_run_id = active_run_id
                self.heartbeat_config = prepare_heartbeat_launch_config(
                    self.config, self.diagnostics_run_id
                )
                self.trace_config = prepare_trace_launch_config(
                    self.config,
                    self.diagnostics_run_id,
                    self.heartbeat_config,
                )
            else:
                logger.warning(
                    "Diagnostics stop cannot locate a valid active run id at %s; "
                    "training workers will still be stopped",
                    self.active_run_id_file,
                )
                self.heartbeat_config = HeartbeatLaunchConfig(enabled=False)
                self.trace_config = TraceLaunchConfig(enabled=False)
        self.publish_active_run_id = diagnostics_enabled and action in {
            "run",
            "test",
        }
        self.user_envs = self.config.experiment.get("envs", {})
        self.user_script = self.config.experiment.task.entrypoint
        self.resources = parse_hostfile(self.config.experiment.runner.get("hostfile", None))
        self.device_type_specific = self.config.get("device_type_specific", None)
        self.node_specific = self.config.get("node_specific", None)
        logger.info("\n************** configuration **************")
        logger.info(f"\n{OmegaConf.to_yaml(self.config)}")

    def _prepare_perf_monitor_config(self):
        system_config = self.config.train.system
        runner_config = self.config.experiment.runner

        OmegaConf.set_struct(system_config, False)
        for key in PERF_MONITOR_RUNNER_KEYS:
            if runner_config.get(key, None) is not None and system_config.get(key, None) is None:
                system_config[key] = runner_config.get(key)

        if system_config.get("perf_log_dir", None) is not None:
            system_config.perf_log_dir = resolve_path(
                system_config.perf_log_dir, "system.perf_log_dir"
            )
        elif system_config.get("enable_perf_monitor", False):
            system_config.perf_log_dir = os.path.join(system_config.logging.log_dir, "perf_monitor")

    def generate_run_script(
        self,
        config,
        host,
        node_rank,
        cmd,
        background=False,
        pkg_dir=None,
        enable_monitoring=False,
    ):
        system_config = config.train.system
        logging_config = config.train.system.logging

        no_shared_fs = config.experiment.runner.get("no_shared_fs", False)
        if no_shared_fs:
            host_output_file = os.path.join(logging_config.log_dir, "host.output")
        else:
            host_output_file = os.path.join(
                logging_config.log_dir, f"host_{node_rank}_{host}.output"
            )
        host_run_script_file = os.path.join(
            logging_config.scripts_dir, f"host_{node_rank}_{host}_run.sh"
        )
        host_pid_file = os.path.join(logging_config.pids_dir, f"host_{node_rank}_{host}.pid")

        os.makedirs(logging_config.scripts_dir, exist_ok=True)
        pkg_dir = (
            get_pkg_dir()
            if pkg_dir is None
            else resolve_path(pkg_dir, "build_dir", raise_missing=True)
        )
        assert os.path.exists(pkg_dir), f"PKG_DIR {pkg_dir} does not exist."
        megatron_dir = os.path.join(pkg_dir, "flagscale", "train")
        cmds_config = config.experiment.get("cmds", None)
        if cmds_config:
            before_start = cmds_config.get("before_start", "")
        else:
            before_start = ""
        with open(host_run_script_file, "w") as f:
            f.write("#!/bin/bash\n\n")
            f.write(f"{before_start}\n")
            f.write(f"mkdir -p {system_config.checkpoint.load}\n")
            f.write(f"mkdir -p {system_config.checkpoint.save}\n")
            f.write(f"mkdir -p {system_config.logging.log_dir}\n")
            f.write(f"mkdir -p {system_config.logging.pids_dir}\n")
            f.write(f"mkdir -p {system_config.logging.details_dir}\n")
            f.write(f"mkdir -p {system_config.logging.tensorboard_dir}\n")
            f.write(f"mkdir -p {system_config.logging.wandb_save_dir}\n")
            f.write(f"mkdir -p {system_config.logging.straggler_dir}\n")
            if system_config.get("straggler_log_dir", None):
                f.write(f"mkdir -p {system_config.straggler_log_dir}\n")
            if system_config.get("perf_log_dir", None):
                f.write(f"mkdir -p {system_config.perf_log_dir}\n")
            if self.publish_active_run_id:
                for line in active_run_id_setup_lines(
                    self.active_run_id_file,
                    self.diagnostics_run_id,
                    node_rank,
                ):
                    f.write(f"{line}\n")
            f.write("\n")
            f.write(f"cd {pkg_dir}\n")
            f.write("\n")
            f.write(f"export PYTHONPATH={pkg_dir}:{megatron_dir}:${{PYTHONPATH}}\n")
            f.write("\n")
            exit_recorders = 0
            if self.trace_config.retention_window_bytes:
                exit_recorders = sum(self.trace_config.processes_per_node) or (
                    (self.trace_config.expected_nodes or 1)
                    * (self.trace_config.local_processes or 1)
                )
            for line in self.heartbeat_config.shell_setup_lines(
                node_rank,
                exit_recorders=exit_recorders,
                exit_timeout=self.trace_config.shutdown_timeout_s,
                planned_stop_file=os.path.join(self.trace_config.trace_dir, "stop.requested"),
            ):
                f.write(f"{line}\n")
            if self.heartbeat_config.enabled:
                f.write("\n")
            for line in self.trace_config.shell_setup_lines(node_rank):
                f.write(f"{line}\n")
            if self.trace_config.enabled:
                f.write("\n")
            f.write(f'cmd="{cmd}"\n')
            f.write("\n")
            if enable_monitoring:
                monitor_launcher_path = os.path.join(
                    pkg_dir, "flagscale", "runner", "elastic", "monitor_launcher.py"
                )
                ssh_port = config.experiment.runner.get("ssh_port", 22)
                f.write("# Start monitoring service in background\n")
                f.write(f"python {monitor_launcher_path} \\\n")
                f.write(f'  --log-dir "{logging_config.log_dir}" \\\n')
                f.write(f'  --pid-file "{host_pid_file}" \\\n')
                f.write(f'  --host "{host}" \\\n')
                f.write(f"  --node-rank {node_rank} \\\n")
                f.write(f"  {'--no-shared-fs' if no_shared_fs else ''} \\\n")
                f.write(f"  --ssh-port {ssh_port} \\\n")
                f.write("  --interval 5 \\\n")
                f.write("  --enable-log-collection \\\n")
                f.write("  --enable-diagnostic \\\n")
                f.write(f"  > /tmp/monitor_output_{node_rank}_{host}.log 2>&1 &\n")
                f.write(
                    f'echo "Monitor service started in background for {host} (node {node_rank})"\n'
                )
            f.write("\n")

            command_body = diagnostic_command_body(
                node_rank,
                self.heartbeat_config,
                self.trace_config,
                active_run_id_path=(self.active_run_id_file if self.publish_active_run_id else ""),
                active_run_id=(self.diagnostics_run_id if self.publish_active_run_id else ""),
            )
            if background:
                f.write(
                    f'nohup bash -c "{command_body}" >> {host_output_file} 2>&1 & echo $! > {host_pid_file}\n'
                )
            else:
                f.write("set -o pipefail\n")
                f.write(f'bash -c "{command_body}" 2>&1 | tee -a {host_output_file}\n')
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(host_run_script_file, 0o755)

        return host_run_script_file

    def generate_stop_script(self, host, node_rank):
        if getattr(self.config, "train", None):
            logging_config = self.config.train.system.logging
        else:
            logging_config = self.config.inference.system.logging

        host_stop_script_file = os.path.join(
            logging_config.scripts_dir, f"host_{node_rank}_{host}_stop.sh"
        )

        host_pid_file = os.path.join(logging_config.pids_dir, f"host_{node_rank}_{host}.pid")

        os.makedirs(logging_config.scripts_dir, exist_ok=True)

        cmds_config = self.config.experiment.get("cmds", None)
        if cmds_config:
            after_stop = cmds_config.get("after_stop", "")
        else:
            after_stop = ""
        with open(host_stop_script_file, "w") as f:
            f.write("#!/bin/bash\n\n")
            for line in self.heartbeat_config.stop_shell_lines(
                node_rank, defer_monitor=bool(self.trace_config.retention_window_bytes)
            ):
                f.write(f"{line}\n")
            for line in self.trace_config.before_worker_stop_lines(node_rank):
                f.write(f"{line}\n")
            f.write("if [ -f " + host_pid_file + " ]; then\n")
            f.write("    pid=$(cat " + host_pid_file + ")\n")
            f.write("    pkill -P $pid\n")
            f.write("else\n")
            # TODO: This is a temporary fix. We need to find a better way to stop the job.
            f.write("    pkill -f 'torchrun'\n")
            f.write("fi\n")
            if node_rank == 0 and self.diagnostics_run_id != self.rdzv_id:
                for line in active_run_id_cleanup_lines(
                    self.active_run_id_file,
                    self.diagnostics_run_id,
                ):
                    f.write(f"{line}\n")
            f.write(f"{after_stop}\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(host_stop_script_file, 0o755)

        return host_stop_script_file
