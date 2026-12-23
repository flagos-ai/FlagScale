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

import multiprocessing
import os
import shlex
import time
from datetime import datetime

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from flagscale.runner.diagnostics import diagnostic_command_body
from flagscale.runner.elastic.monitor_service import MonitorService
from flagscale.runner.heartbeat.config import (
    HeartbeatLaunchConfig,
    prepare_heartbeat_launch_config,
)
from flagscale.runner.runner_base_legacy import JobStatus, RunnerBase
from flagscale.runner.tracing.config import TraceLaunchConfig, prepare_trace_launch_config
from flagscale.runner.utils import (
    find_latest_stdout_log,
    flatten_dict_to_args,
    get_free_port,
    get_host_name_or_ip,
    get_nnodes,
    get_nproc_per_node,
    get_pkg_dir,
    logger,
    parse_hostfile,
    resolve_path,
    run_local_command,
    run_scp_command,
    run_ssh_command,
    setup_exp_dir,
    setup_logging_dirs,
    start_tail_log,
    update_cmd_with_node_specific_config,
    update_nodes_envs,
)

_MAX_CPU_COUNT = multiprocessing.cpu_count()


def _get_args_megatron(config: DictConfig):
    assert config.experiment.task.backend == "megatron", (
        "This function only supports megatron backend."
    )

    # Convert the DictConfig to a regular dictionary
    config_dict = OmegaConf.to_container(config, resolve=True)
    if config.experiment.get("disable_checkpoint_io", False):
        config_dict["train"]["system"].pop("checkpoint", None)
    elif config.experiment.get("disable_checkpoint_save", False):
        config_dict["train"]["system"].get("checkpoint", {}).pop("save", None)
    config_dict = config_dict["train"]

    new_config_dict = {}
    new_config_dict.update(config_dict["system"])
    new_config_dict.update(config_dict["model"])
    new_config_dict.update(config_dict["data"])

    ignore_keys = ["log_dir", "details_dir", "scripts_dir", "pids_dir", "straggler_dir"]
    # Flatten the dictionary to a list of arguments
    args = flatten_dict_to_args(new_config_dict, ignore_keys)

    return args


def _get_args_native(config: DictConfig):
    """
    Use Hydra-generated config.yaml for native backend.
    """
    assert config.experiment.task.backend in (
        "native",
        "native_train",
    ), "This function only supports native train backend."

    # Use Hydra's generated config.yaml (same pattern as backend_native_compress.py)
    # See: https://github.com/facebookresearch/hydra/discussions/2750

    hydra_config = HydraConfig.get()
    output_dir = hydra_config.runtime.output_dir
    output_subdir = hydra_config.output_subdir
    config_path = os.path.join(output_dir, f"{output_subdir}/config.yaml")
    config_path = resolve_path(config_path, "hydra.config_path", raise_missing=True)

    # Return the path to Hydra's config.yaml
    return [f"--config-file={config_path}"]


def _update_config_train(config: DictConfig):
    exp_dir = setup_exp_dir(config)

    OmegaConf.set_struct(config, False)

    if config.experiment.runner.get("no_shared_fs", False):
        config.train.system.no_shared_fs = True

    system = config.train.system

    if system.get("checkpoint", None) is None:
        system.checkpoint = DictConfig({})

    if system.get("logging", None) is None:
        system.logging = DictConfig({})

    # Checkpoint directories
    system.checkpoint.save = (
        resolve_path(system.checkpoint.save, "checkpoint.save")
        if system.checkpoint.get("save", None)
        else os.path.join(exp_dir, "checkpoints")
    )
    # MemRift streams the frozen base from its compressed directory. A default
    # --load would falsely request a checkpoint resume. Preserve explicit paths
    # so the training entrypoint can report incompatible options to the user.
    model = config.train.get("model", {})
    stream_weights = (
        config.experiment.get("task", {}).get("backend") == "megatron"
        and model.get("memrift_enable", system.get("memrift_enable", False))
        and model.get("memrift_weight_enable", system.get("memrift_weight_enable", False))
    )
    if system.checkpoint.get("load"):
        system.checkpoint.load = resolve_path(system.checkpoint.load, "checkpoint.load")
    elif stream_weights:
        system.checkpoint.pop("load", None)
    else:
        system.checkpoint.load = os.path.join(exp_dir, "checkpoints")

    # Logging directories
    log_dir = setup_logging_dirs(system.logging, exp_dir)
    system.logging.details_dir = os.path.join(log_dir, "details")
    system.logging.tensorboard_dir = (
        resolve_path(system.logging.tensorboard_dir, "logging.tensorboard_dir")
        if system.logging.get("tensorboard_dir", None)
        else os.path.join(exp_dir, "tensorboard")
    )
    system.logging.wandb_save_dir = (
        resolve_path(system.logging.wandb_save_dir, "logging.wandb_save_dir")
        if system.logging.get("wandb_save_dir", None)
        else os.path.join(exp_dir, "wandb")
    )

    system.logging.straggler_dir = (
        resolve_path(system.logging.straggler_dir, "logging.straggler_dir")
        if system.logging.get("straggler_dir", None)
        else os.path.join(log_dir, "straggler")
    )
    system.straggler_log_dir = (
        resolve_path(system.straggler_log_dir, "system.straggler_log_dir")
        if system.get("straggler_log_dir", None)
        else system.logging.straggler_dir
    )

    # Tokenizer file paths — resolve before passing to the training subprocess,
    # which may run with a different cwd (e.g. site-packages when pip-installed).
    data = config.train.get("data", None)
    if data:
        tokenizer = data.get("tokenizer", None)
        if tokenizer:
            _TOKENIZER_FILE_KEYS = (
                "vocab_file",
                "merge_file",
                "special_tokens_file",
                "tokenizer_model",
            )
            for key in _TOKENIZER_FILE_KEYS:
                val = tokenizer.get(key, None)
                if val is not None:
                    tokenizer[key] = resolve_path(val, f"data.tokenizer.{key}", raise_missing=True)

    OmegaConf.set_struct(system, False)


def _get_runner_cmd_train(
    host, master_addr, master_port, nnodes, node_rank, nproc_per_node, config: DictConfig
):
    runner_config = config.experiment.runner
    logging_config = config.train.system.logging

    if runner_config.get("per_node_task", False):
        nnodes = 1
        node_rank = 0
        master_addr = "localhost"

    rdzv_id = runner_config.get("rdzv_id", "default")
    log_dir = runner_config.get("log_dir", logging_config.details_dir)
    log_dir = resolve_path(log_dir, "runner.log_dir")
    no_shared_fs = runner_config.get("no_shared_fs", False)
    if no_shared_fs:
        log_dir = os.path.join(log_dir, "host")
    else:
        log_dir = os.path.join(log_dir, f"host_{node_rank}_{host}")
    log_dir = os.path.join(log_dir, datetime.now().strftime("%Y%m%d_%H%M%S.%f"))
    rdzv_backend = runner_config.get("rdzv_backend", "c10d")
    rdzv_endpoint = runner_config.get("rdzv_endpoint", f"{master_addr}:{master_port}")
    redirect = runner_config.get("redirects", "3")
    tee = runner_config.get("tee", "3")
    backend = runner_config.get("backend", "torchrun")

    runner_args = OmegaConf.to_container(runner_config, resolve=True)
    if "type" in runner_args:
        del runner_args["type"]
    if "backend" in runner_args:
        del runner_args["backend"]
    if "per_node_task" in runner_args:
        del runner_args["per_node_task"]
    if "hostfile" in runner_args:
        del runner_args["hostfile"]
    if "ssh_port" in runner_args:
        del runner_args["ssh_port"]
    if "master_addr" in runner_args:
        del runner_args["master_addr"]
    if "master_port" in runner_args:
        del runner_args["master_port"]
    if "enable_monitoring" in runner_args:
        del runner_args["enable_monitoring"]
    if "heartbeat" in runner_args:
        del runner_args["heartbeat"]
    if "tracing" in runner_args:
        del runner_args["tracing"]
    runner_args["rdzv_id"] = rdzv_id
    # runner_args["master_addr"] = master_addr
    # runner_args["master_port"] = master_port
    runner_args["nnodes"] = nnodes
    runner_args["node_rank"] = node_rank
    runner_args["nproc_per_node"] = nproc_per_node
    runner_args["rdzv_backend"] = rdzv_backend
    runner_args["rdzv_endpoint"] = rdzv_endpoint

    runner_args["log_dir"] = log_dir if backend == "torchrun" else os.path.join(log_dir, rdzv_id)
    runner_args["redirects"] = redirect
    runner_args["tee"] = tee

    runner_cmd = [backend]
    for key, value in runner_args.items():
        if isinstance(value, bool):
            if value:
                runner_cmd.append(f"--{key}")
        else:
            runner_cmd.append(f"--{key}")
            runner_cmd.append(f"{value}")
    return runner_cmd


def _generate_run_script_train(
    config,
    host,
    node_rank,
    cmd,
    background=False,
    pkg_dir=None,
    enable_monitoring=False,
    heartbeat_config=None,
    trace_config=None,
):
    heartbeat_config = heartbeat_config or HeartbeatLaunchConfig(enabled=False)
    trace_config = trace_config or TraceLaunchConfig(enabled=False)
    system_config = config.train.system
    logging_config = config.train.system.logging

    no_shared_fs = config.experiment.runner.get("no_shared_fs", False)
    if no_shared_fs:
        host_output_file = os.path.join(logging_config.log_dir, "host.output")
    else:
        host_output_file = os.path.join(logging_config.log_dir, f"host_{node_rank}_{host}.output")
    host_run_script_file = os.path.join(
        logging_config.scripts_dir, f"host_{node_rank}_{host}_run.sh"
    )
    host_pid_file = os.path.join(logging_config.pids_dir, f"host_{node_rank}_{host}.pid")

    os.makedirs(logging_config.scripts_dir, exist_ok=True)
    pkg_dir = (
        get_pkg_dir() if pkg_dir is None else resolve_path(pkg_dir, "build_dir", raise_missing=True)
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
        if system_config.checkpoint.get("load"):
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
        f.write("\n")
        f.write(f"cd {pkg_dir}\n")
        f.write("\n")
        f.write(f"export PYTHONPATH={pkg_dir}:{megatron_dir}:${{PYTHONPATH}}\n")
        f.write("\n")
        for line in heartbeat_config.shell_setup_lines(node_rank):
            f.write(f"{line}\n")
        if heartbeat_config.enabled:
            f.write("\n")
        for line in trace_config.shell_setup_lines(node_rank):
            f.write(f"{line}\n")
        if trace_config.enabled:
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
            f.write(f'echo "Monitor service started in background for {host} (node {node_rank})"\n')
        f.write("\n")

        command_body = diagnostic_command_body(node_rank, heartbeat_config, trace_config)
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


def _generate_stop_script_train(config, host, node_rank, heartbeat_config=None, trace_config=None):
    heartbeat_config = heartbeat_config or HeartbeatLaunchConfig(enabled=False)
    trace_config = trace_config or TraceLaunchConfig(enabled=False)
    if getattr(config, "train", None):
        logging_config = config.train.system.logging
    else:
        logging_config = config.inference.system.logging

    host_stop_script_file = os.path.join(
        logging_config.scripts_dir, f"host_{node_rank}_{host}_stop.sh"
    )

    host_pid_file = os.path.join(logging_config.pids_dir, f"host_{node_rank}_{host}.pid")

    os.makedirs(logging_config.scripts_dir, exist_ok=True)

    cmds_config = config.experiment.get("cmds", None)
    if cmds_config:
        after_stop = cmds_config.get("after_stop", "")
    else:
        after_stop = ""
    with open(host_stop_script_file, "w") as f:
        f.write("#!/bin/bash\n\n")
        f.write("if [ -f " + host_pid_file + " ]; then\n")
        f.write("    pid=$(cat " + host_pid_file + ")\n")
        f.write("    pkill -P $pid\n")
        f.write("else\n")
        # TODO: This is a temporary fix. We need to find a better way to stop the job.
        f.write("    pkill -f 'torchrun'\n")
        f.write("fi\n")
        for line in heartbeat_config.stop_shell_lines(node_rank):
            f.write(f"{line}\n")
        for line in trace_config.stop_shell_lines(node_rank):
            f.write(f"{line}\n")
        f.write(f"{after_stop}\n")
        f.flush()
        os.fsync(f.fileno())
    os.chmod(host_stop_script_file, 0o755)

    return host_stop_script_file


def run_node(
    func,
    node_rank,
    host,
    resource_info,
    user_envs,
    runner_config,
    nnodes,
    available_ip,
    available_port,
    background,
    dryrun,
):
    cur_envs = update_nodes_envs(user_envs, host, resource_info)
    # Get the number of visible devices from the environment variable, e.g. CUDA_VISIBLE_DEVICES, MLU_VISIBLE_DEVICES
    # visible_devices = cur_envs.get("CUDA_VISIBLE_DEVICES", None)
    visible_devices = next((v for k, v in cur_envs.items() if k.endswith("_VISIBLE_DEVICES")), None)
    if visible_devices is not None and isinstance(visible_devices, str):
        visible_devices = visible_devices.split(",")
        num_visible_devices = len(visible_devices)
    nproc_from_hostfile = resource_info["slots"]
    nproc_from_args = runner_config.get("nproc_per_node", None)
    nproc_per_node = get_nproc_per_node(nproc_from_hostfile, nproc_from_args, num_visible_devices)
    master_addr = runner_config.get("master_addr", available_ip)
    master_port = runner_config.get("master_port", available_port)
    func(
        host,
        master_addr,
        master_port,
        nnodes,
        node_rank,
        nproc_per_node,
        device_type=resource_info["type"],
        background=background,
        dryrun=dryrun,
        cur_envs=cur_envs,
    )


class SSHTrainRunner(RunnerBase):
    def __init__(self, config: DictConfig):
        super().__init__(config)
        self.task_type = getattr(self.config.experiment.task, "type", None)
        assert self.task_type == "train", f"Unsupported task type: {self.task_type}"
        self._prepare()

    def _prepare(self):
        _update_config_train(self.config)
        if self.config.experiment.task.backend == "megatron":
            self.user_args = _get_args_megatron(self.config)
        elif self.config.experiment.task.backend == "native":
            self.user_args = _get_args_native(self.config)
        else:
            raise ValueError(f"Unsupported backend: {self.config.experiment.task.backend}")
        self.rdzv_id = datetime.now().strftime("%Y%m%d_%H%M%S.%f")
        self.heartbeat_config = prepare_heartbeat_launch_config(self.config, self.rdzv_id)
        self.trace_config = prepare_trace_launch_config(
            self.config, self.rdzv_id, self.heartbeat_config
        )
        self.user_envs = self.config.experiment.get("envs", {})
        self.user_script = self.config.experiment.task.entrypoint
        self.resources = parse_hostfile(self.config.experiment.runner.get("hostfile", None))
        self.device_type_specific = self.config.get("device_type_specific", None)
        self.node_specific = self.config.get("node_specific", None)
        logger.info("\n************** configuration **************")
        logger.info(f"\n{OmegaConf.to_yaml(self.config)}")

    def _run_each(
        self,
        host,
        master_addr,
        master_port,
        nnodes,
        node_rank,
        nproc_per_node,
        device_type=None,
        background=True,
        dryrun=False,
        cur_envs=None,
        enable_monitoring=True,
    ):
        export_cmd = []

        for k, v in cur_envs.items():
            export_cmd += [f"{k}={v}"]

        runner_cmd = _get_runner_cmd_train(
            host, master_addr, master_port, nnodes, node_rank, nproc_per_node, self.config
        )
        # update hetero-current-device-type according to the device_type in hostfile
        if device_type is not None:
            if "--hetero-current-device-type" in self.user_args:
                idx = self.user_args.index("--hetero-current-device-type")
                self.user_args[idx + 1] = device_type
            else:
                self.user_args += ["--hetero-current-device-type", device_type]

        cmd = shlex.join(export_cmd + runner_cmd + [self.user_script] + self.user_args)
        # update cmd with node_specific_config
        node_specific_config = {}
        if device_type is not None:
            node_specific_config = (
                self.device_type_specific.get(device_type, {}) if self.device_type_specific else {}
            )
        node_specific_config.update(self.node_specific.get(host, {}) if self.node_specific else {})
        cmd = update_cmd_with_node_specific_config(cmd, node_specific_config)

        logging_config = self.config.train.system.logging
        host_run_script_file = _generate_run_script_train(
            self.config,
            host,
            node_rank,
            cmd,
            background=background,
            pkg_dir=node_specific_config.get("build_dir", None),
            enable_monitoring=enable_monitoring,
            heartbeat_config=self.heartbeat_config,
            trace_config=self.trace_config,
        )

        if host != "localhost":
            ssh_port = self.config.experiment.runner.get("ssh_port", 22)
            # Step 1: make sure the scripts_dir exists on the remote host
            run_ssh_command(host, f"mkdir -p {logging_config.scripts_dir}", ssh_port, dryrun)

            # Step 2: copy the host_run_script_file to the remote host
            no_shared_fs = self.config.experiment.runner.get("no_shared_fs", False)
            if no_shared_fs:
                run_scp_command(
                    host, host_run_script_file, logging_config.scripts_dir, ssh_port, dryrun
                )

            # Step 3: run the host_run_script_file on the remote host
            # For foreground + node 0, stream stdout through SSH to the login
            # node console so logs are visible without depending on shared FS.
            run_ssh_command(
                host,
                f"bash {host_run_script_file}",
                ssh_port,
                dryrun,
                stream_output=(not background and node_rank == 0),
            )
        else:
            run_local_command(
                f"bash {host_run_script_file}",
                dryrun,
                stream_output=(not background and node_rank == 0),
            )

    def run(
        self,
        background=True,
        dryrun=False,
        monitor=False,
        interval=10,
        enable_monitoring=None,
        **kwargs,
    ):
        # Read from config if not explicitly provided
        if enable_monitoring is None:
            enable_monitoring = self.config.experiment.runner.get("enable_monitoring", False)

        num_visible_devices = None
        runner_config = self.config.experiment.runner

        # In background mode, tail node 0's log file on the login node console.
        # In foreground mode, tee already streams stdout directly.
        _tail_stop = None
        if not dryrun and background:
            details_dir = self.config.train.system.logging.details_dir
            _, _tail_stop = start_tail_log(lambda: find_latest_stdout_log(details_dir))

        try:
            # If hostfile is provided, use the resources from the hostfile
            if self.resources is not None:
                nnodes_from_hostfile = len(self.resources.keys())
                nnodes_from_args = runner_config.get("nnodes", None)
                nnodes = get_nnodes(nnodes_from_hostfile, nnodes_from_args)
                available_ip = next(iter(self.resources.keys()))
                available_port = get_free_port()
                num_processes = min(nnodes, _MAX_CPU_COUNT)
                with multiprocessing.Pool(processes=num_processes) as pool:
                    tasks = []
                    for node_rank, (host, resource_info) in enumerate(self.resources.items()):
                        if node_rank >= nnodes:
                            break
                        args = (
                            self._run_each,
                            node_rank,
                            host,
                            resource_info,
                            self.user_envs,
                            runner_config,
                            nnodes,
                            available_ip,
                            available_port,
                            background,
                            dryrun,
                        )
                        tasks.append(args)
                    pool.starmap(run_node, tasks)
            else:
                # If hostfile is not provided, run the job on localhost
                visible_devices = self.user_envs.get("CUDA_VISIBLE_DEVICES", None)
                if visible_devices is not None and isinstance(visible_devices, str):
                    visible_devices = visible_devices.split(",")
                    num_visible_devices = len(visible_devices)
                nproc_from_args = runner_config.get("nproc_per_node", None)
                nproc_per_node = get_nproc_per_node(None, nproc_from_args, num_visible_devices)
                available_addr = runner_config.get("master_addr", "localhost")
                available_port = runner_config.get("master_port", get_free_port())
                self._run_each(
                    "localhost",
                    available_addr,
                    available_port,
                    1,
                    0,
                    nproc_per_node,
                    background=background,
                    dryrun=dryrun,
                    cur_envs=self.user_envs,
                    enable_monitoring=enable_monitoring,
                )

            # If need monitor, query status continually
            if monitor:
                # sleep to wait task already started
                time.sleep(interval)
                try:
                    while True:
                        status = self._query_status()
                        logger.info(f"Job Status: {status.name}")
                        if status == JobStatus.COMPLETED_OR_IDLE:
                            break
                        time.sleep(interval)
                    logger.info("Job Ended.")
                except Exception as e:
                    logger.info(e)
        finally:
            if _tail_stop:
                _tail_stop.set()

        return None

    def _stop_each(self, host, node_rank):
        host_stop_script_file = _generate_stop_script_train(
            self.config,
            host,
            node_rank,
            self.heartbeat_config,
            self.trace_config,
        )
        logging_config = self.config.train.system.logging

        if host != "localhost":
            ssh_port = self.config.experiment.runner.get("ssh_port", 22)
            # Step 1: make sure the scripts_dir exists on the remote host
            run_ssh_command(host, f"mkdir -p {logging_config.scripts_dir}", ssh_port)
            # Step 2: copy the host_run_script_file to the remote host
            no_shared_fs = self.config.experiment.runner.get("no_shared_fs", False)
            if no_shared_fs:
                run_scp_command(host, host_stop_script_file, logging_config.scripts_dir, ssh_port)
            # Step 3: run the host_run_script_file on the remote host
            run_ssh_command(host, f"bash {host_stop_script_file}", ssh_port)
        else:
            run_local_command(f"bash {host_stop_script_file}")

    def stop(self):
        if self.resources is None:
            self._stop_each("localhost", 0)
            return

        nnodes = get_nnodes(len(self.resources), self.config.experiment.runner.get("nnodes", None))

        num_processes = min(nnodes, _MAX_CPU_COUNT)
        with multiprocessing.Pool(processes=num_processes) as pool:
            tasks = []
            for node_rank, (host, _) in enumerate(self.resources.items()):
                if node_rank >= nnodes:
                    break
                args = (host, node_rank)
                tasks.append(args)
            pool.starmap(self._stop_each, tasks)

    def _generate_query_script(self, host, node_rank):
        """Genetrate the query script for each host."""
        logging_config = self.config.train.system.logging

        host_query_script_file = os.path.join(
            logging_config.scripts_dir, f"host_{node_rank}_{host}_query.sh"
        )

        host_pid_file = os.path.join(logging_config.pids_dir, f"host_{node_rank}_{host}.pid")

        os.makedirs(logging_config.scripts_dir, exist_ok=True)

        with open(host_query_script_file, "w") as f:
            f.write("#!/bin/bash\n\n")
            f.write("if [ -f " + host_pid_file + " ]; then\n")
            f.write("    pid=$(cat " + host_pid_file + ")\n")
            f.write("    ps -p $pid -o state --no-headers\n")
            f.write("else\n")
            # TODO: This is a temporary fix. We need to find a better way to query the job.
            f.write(
                "    pid=$(ps aux | grep 'torchrun' | grep -v grep | head -n 1 | awk '{print $2}')\n"
            )
            f.write("    ps -p $pid -o state --no-headers\n")
            f.write("fi\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(host_query_script_file, 0o755)

        return host_query_script_file

    def _generate_query_sub_process_script(self, host, node_rank):
        """Genetrate the query script for each host."""
        logging_config = self.config.train.system.logging

        host_query_sub_process_script_file = os.path.join(
            logging_config.scripts_dir, f"host_{node_rank}_{host}_query_sub_process.sh"
        )

        host_pid_file = os.path.join(logging_config.pids_dir, f"host_{node_rank}_{host}.pid")

        os.makedirs(logging_config.scripts_dir, exist_ok=True)

        with open(host_query_sub_process_script_file, "w") as f:
            f.write("#!/bin/bash\n\n")
            f.write("if [ -f " + host_pid_file + " ]; then\n")
            f.write("    pid=$(cat " + host_pid_file + ")\n")
            f.write("    ps -eo pid,ppid | awk -v ppid=$pid '$2 == ppid {print $1}'\n")
            f.write("else\n")
            # TODO: This is a temporary fix. We need to find a better way to query the job.
            f.write(
                "    pid=$(ps aux | grep 'torchrun' | grep -v grep | head -n 1 | awk '{print $2}')\n"
            )
            f.write("    ps -eo pid,ppid | awk -v ppid=$pid '$2 == ppid {print $1}'\n")
            f.write("fi\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(host_query_sub_process_script_file, 0o755)

        return host_query_sub_process_script_file

    def _query_each(self, host, node_rank):
        "Query each node status."
        host_query_script_file = self._generate_query_script(host, node_rank)
        logging_config = self.config.train.system.logging
        result = ""
        if host != "localhost":
            ssh_port = self.config.experiment.runner.get("ssh_port", 22)
            # Step 1: make sure the scripts_dir exists on the remote host
            run_ssh_command(host, f"mkdir -p {logging_config.scripts_dir}", ssh_port, query=True)
            # Step 2: copy the host_run_script_file to the remote host
            no_shared_fs = self.config.experiment.runner.get("no_shared_fs", False)
            if no_shared_fs:
                run_scp_command(host, host_query_script_file, logging_config.scripts_dir, ssh_port)
            # Step 3: run the host_run_script_file on the remote host
            try:
                result = run_ssh_command(
                    host, f"bash {host_query_script_file}", ssh_port, query=True
                )
            except Exception as e:
                logger.error(f"Failed to query job status on {host}: {e}")
        else:
            try:
                result = run_local_command(f"bash {host_query_script_file}", query=True)
            except Exception as e:
                logger.error(f"Failed to query job status on {host}: {e}")
        result = result.stdout.rstrip() if result else ""
        return result

    def _query_each_sub_process(self, host, node_rank):
        "Query each node sub process status."
        host_query_script_file = self._generate_query_sub_process_script(host, node_rank)
        logging_config = self.config.train.system.logging
        result = ""
        if host != "localhost":
            ssh_port = self.config.experiment.runner.get("ssh_port", 22)
            # Step 1: make sure the scripts_dir exists on the remote host
            run_ssh_command(host, f"mkdir -p {logging_config.scripts_dir}", ssh_port, query=True)
            # Step 2: copy the host_run_script_file to the remote host
            no_shared_fs = self.config.experiment.runner.get("no_shared_fs", False)
            if no_shared_fs:
                run_scp_command(host, host_query_script_file, logging_config.scripts_dir, ssh_port)
            # Step 3: run the host_run_script_file on the remote host
            try:
                result = run_ssh_command(
                    host, f"bash {host_query_script_file}", ssh_port, query=True
                )
            except Exception as e:
                logger.error(f"Failed to query sub process status on {host}: {e}")
        else:
            try:
                result = run_local_command(f"bash {host_query_script_file}", query=True)
            except Exception as e:
                logger.error(f"Failed to query sub process status on {host}: {e}")
        result = result.stdout.rstrip() if result else ""
        return result

    def _query_status(self):
        "Query Job status."
        results = []
        if self.resources is None:
            result = self._query_each("localhost", 0)
            results.append(result)

        else:
            host_list = list(self.resources.keys())
            for host, _ in self.resources.items():
                node_rank = host_list.index(host)
                result = self._query_each(host, node_rank)
                results.append(result)
        if all((status != "" and status != "Z") for status in results):
            job_status = JobStatus.RUNNING
        elif all((status == "" or status == "Z") for status in results):
            job_status = JobStatus.COMPLETED_OR_IDLE
        else:
            job_status = JobStatus.TRANSITIONAL
        return job_status

    def _query_sub_process_status(self):
        "Query sub process status."
        results = []
        if self.resources is None:
            result = self._query_each_sub_process("localhost", 0)
            results.append(result)

        else:
            host_list = list(self.resources.keys())
            for host, _ in self.resources.items():
                node_rank = host_list.index(host)
                result = self._query_each_sub_process(host, node_rank)
                results.append(result)
        if all(status for status in results):
            status = True
        else:
            status = False
        return status

    def query_once(self):
        """
        Query job status once (non-blocking).
        There are three kinds of status for a Job:
            RUNNING: The job is running.
            COMPLETED_OR_IDLE: The job is completed or idle.
            TRANSITIONAL: The job is starting or stopping.

        Returns:
            JobStatus: Current job status
        """
        return self._query_status()

    def start_monitoring_service(self, interval=10):
        """
        Start independent monitoring service (non-blocking).

        Args:
            interval (int): Monitor interval in seconds

        Returns:
            MonitorService: Monitor service instance
        """
        monitor_service = MonitorService(self.config, self, interval)
        monitor_service.start_monitoring()
        logger.info(f"Independent monitoring service started with interval={interval}s")
        return monitor_service

    def query(self, interval=10, timeout=None):
        """
        Query job status and log with optional timeout (blocking).
        There are three kinds of status for a Job:
            RUNNING: The job is running.
            COMPLETED_OR_IDLE: The job is completed or idle.
            TRANSITIONAL: The job is starting or stopping.

        Args:
            interval (int, optional): The interval of querying job status. Default: 10.
            timeout (float, optional): The timeout of query job status, if None, the query will keep indefinitely. Default: None.

        Returns:
            None

        Warning:
                    This method is blocking and should be used with caution.
                                Consider using query_once() or start_monitoring_service() for non-blocking alternatives.
        """
        logger.warning(
            "Using blocking query method. Consider using query_once() or start_monitoring_service()"
        )

        if timeout is None:
            logger.warning("Entering indefinite blocking query loop. Press Ctrl+C to exit.")
            try:
                while True:
                    job_status = self._query_status()
                    logger.info(f"Job status: {job_status.name}")
                    time.sleep(interval)
            except KeyboardInterrupt:
                logger.info("Query interrupted by user")
        else:
            start_time = time.time()
            cur_time = time.time()
            while cur_time - start_time < timeout:
                job_status = self._query_status()
                logger.info(f"Job status: {job_status.name}")
                time.sleep(interval)
                cur_time = time.time()
            logger.info(f"Query timeout reached ({timeout}s)")


class CloudTrainRunner(RunnerBase):
    def __init__(self, config: DictConfig):
        super().__init__(config)
        self.task_type = getattr(self.config.experiment.task, "type", None)
        assert self.task_type == "train", f"Unsupported task type: {self.task_type}"
        self._prepare()

    def _prepare(self):
        self.user_envs = self.config.experiment.get("envs", {})
        self.user_script = self.config.experiment.task.entrypoint
        _update_config_train(self.config)
        self.rdzv_id = datetime.now().strftime("%Y%m%d_%H%M%S.%f")
        self.heartbeat_config = prepare_heartbeat_launch_config(self.config, self.rdzv_id)
        self.trace_config = prepare_trace_launch_config(
            self.config, self.rdzv_id, self.heartbeat_config
        )
        if self.config.experiment.task.backend == "megatron":
            self.user_args = _get_args_megatron(self.config)
        logger.info("\n************** configuration ***********")
        logger.info(f"\n{OmegaConf.to_yaml(self.config)}")

    def _run_each(
        self,
        host,
        master_addr,
        master_port,
        nnodes,
        node_rank,
        nproc_per_node,
        background=False,
        dryrun=False,
    ):
        export_cmd = []
        for k, v in self.user_envs.items():
            export_cmd += [f"{k}={v}"]

        runner_cmd = _get_runner_cmd_train(
            host, master_addr, master_port, nnodes, node_rank, nproc_per_node, self.config
        )

        cmd = shlex.join(export_cmd + runner_cmd + [self.user_script] + self.user_args)

        host_run_script_file = _generate_run_script_train(
            self.config,
            host,
            node_rank,
            cmd,
            background=background,
            heartbeat_config=self.heartbeat_config,
            trace_config=self.trace_config,
        )

        run_local_command(f"bash {host_run_script_file}", dryrun)

    def run(self, background=False, dryrun=False):
        if dryrun:
            logger.info("Dryrun mode is not supported in CloudRunner.")
            return

        num_visible_devices = None
        visible_devices = self.user_envs.get("CUDA_VISIBLE_DEVICES", None)
        if visible_devices:
            visible_devices = visible_devices.split(",")
            num_visible_devices = len(visible_devices)

        runner_config = self.config.experiment.runner
        nnodes_from_args = runner_config.get("nnodes", None)
        nnodes = get_nnodes(None, nnodes_from_args)
        node_rank = runner_config.node_rank
        nproc_from_args = runner_config.get("nproc_per_node", None)
        nproc_per_node = get_nproc_per_node(None, nproc_from_args, num_visible_devices)
        master_addr = runner_config.master_addr
        master_port = runner_config.master_port
        host = get_host_name_or_ip()
        self._run_each(
            host,
            master_addr,
            master_port,
            nnodes,
            node_rank,
            nproc_per_node,
            background=background,
            dryrun=dryrun,
        )
