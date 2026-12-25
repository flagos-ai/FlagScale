"""Validate launcher command construction and per-node runtime selection."""

import shlex
from pathlib import Path

from omegaconf import OmegaConf

from flagscale.runner.launcher.launcher_ssh import SshLauncher, _get_runner_cmd_train, run_node


def _config(tmp_path):
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "train", "backend": "megatron"},
                "runner": {
                    "type": "ssh",
                    "rdzv_id": "job-7",
                    "tee": 1,
                    "rdzv_backend": "static",
                    "rdzv_endpoint": "head:29876",
                    "nproc_per_node": 8,
                    "enable_monitoring": True,
                    "heartbeat": {"enabled": True},
                    "tracing": {"enabled": True},
                    "nsys_bin_path": "/opt/nsys",
                    "nsys_rep_file_path": "/reports/",
                    "master_addr": "head",
                    "master_port": 29876,
                    "ssh_port": 2222,
                    "deploy": {"x": 1},
                },
            },
            "train": {
                "system": {"logging": {"details_dir": str(tmp_path / "details")}},
                "model": {},
                "data": {},
            },
        }
    )


def test_runner_command_removes_launcher_only_options_and_keeps_runtime_values(tmp_path):
    cfg = _config(tmp_path)
    words = _get_runner_cmd_train("worker", "head", 29876, 2, 1, 4, cfg)
    assert words[0] == "torchrun"
    assert words[words.index("--nnodes") + 1] == "2"
    assert words[words.index("--node_rank") + 1] == "1"
    assert words[words.index("--nproc_per_node") + 1] == "4"
    assert words[words.index("--rdzv_endpoint") + 1] == "head:29876"
    assert words[words.index("--rdzv_backend") + 1] == "static"
    assert "--ssh_port" not in words and "--enable_monitoring" not in words
    assert "--nsys_bin_path" not in words and "--heartbeat" not in words
    assert "--log_dir" in words and "--tee" in words


def test_per_node_runner_uses_device_and_node_environment_precedence(tmp_path):
    cfg = _config(tmp_path)
    seen = []

    def capture(*args, **kwargs):
        seen.append((args, kwargs))

    run_node(
        capture,
        1,
        "worker",
        {"slots": 8, "type": "PPU"},
        {
            "XPU_VISIBLE_DEVICES": "0,1,2",
            "device_type_specific": {"PPU": {"SITE": "ppu"}},
            "node_specific": {"worker": {"SITE": "worker", "EXTRA": "yes"}},
        },
        cfg.experiment.runner,
        2,
        "head",
        29876,
        True,
        True,
        None,
        True,
    )
    args, kwargs = seen[0]
    assert args[:6] == ("worker", "head", 29876, 2, 1, 3)
    assert kwargs["device_type"] == "PPU"
    assert kwargs["cur_envs"] == {"XPU_VISIBLE_DEVICES": "0,1,2", "SITE": "worker", "EXTRA": "yes"}
    assert kwargs["enable_monitoring"] is True


def test_ssh_launcher_dryrun_emits_device_and_node_specific_config(tmp_path):
    cfg = _config(tmp_path)
    cfg.device_type_specific = {"PPU": {"bf16": "true"}}
    cfg.node_specific = {"worker": {"seq_length": "true"}}
    cfg.train.system.logging = {
        "log_dir": str(tmp_path / "logs"),
        "scripts_dir": str(tmp_path / "scripts"),
        "pids_dir": str(tmp_path / "pids"),
        "details_dir": str(tmp_path / "details"),
    }

    class Backend:
        user_args = ["--hidden-size", "64"]
        user_envs = {}
        user_script = "train.py"
        device_type_specific = {"PPU": {"bf16": "true"}}
        node_specific = {"worker": {"seq_length": "true"}}

        def generate_run_script(self, config, host, node_rank, cmd, **kwargs):
            path = Path(config.train.system.logging.scripts_dir) / f"host_{node_rank}_{host}_run.sh"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'cmd="{cmd}"\n')
            return str(path)

    launcher = SshLauncher(cfg, Backend())
    launcher._run_each(
        "worker",
        "head",
        29876,
        2,
        1,
        2,
        device_type="PPU",
        background=True,
        dryrun=True,
        cur_envs={"XPU_VISIBLE_DEVICES": "0,1"},
    )
    script = (tmp_path / "scripts/host_1_worker_run.sh").read_text()
    cmd = shlex.split(script.split('cmd="', 1)[1].split('"', 1)[0])
    assert cmd[0] == "XPU_VISIBLE_DEVICES=0,1" and "--hetero-current-device-type" in cmd
    assert "--bf16" in cmd and "--seq-length" in cmd
