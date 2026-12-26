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

"""Exercise the runner through its dry-run interface without starting workers."""

import shlex

import pytest
from omegaconf import OmegaConf

from flagscale.runner.launcher.launcher_ssh import run_node
from flagscale.runner.runner_base import Runner
from flagscale.runner.runner_inference import SSHInferenceRunner
from flagscale.runner.runner_train import SSHTrainRunner


def _config(tmp_path, task, backend, entrypoint):
    return OmegaConf.create(
        {
            "action": "dryrun",
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": task, "backend": backend, "entrypoint": entrypoint},
                "runner": {"type": "ssh"},
                "envs": {"CUDA_VISIBLE_DEVICES": "1,3"},
            },
        }
    )


def _command(script):
    assignment = next(line for line in script.splitlines() if line.startswith('cmd="'))
    return shlex.split(assignment.removeprefix('cmd="').removesuffix('"'))


@pytest.mark.parametrize("runner_cls", [Runner, SSHTrainRunner])
def test_training_dryrun_limits_workers_and_preserves_resume_checkpoint(tmp_path, runner_cls):
    config = _config(tmp_path, "train", "megatron", "train.py")
    config.experiment.runner.update(
        nproc_per_node=8,
        master_addr="localhost",
        master_port=29501,
        enable_monitoring=True,
        ssh_port=2222,
    )
    config.experiment.disable_checkpoint_save = True
    config.train = {
        "system": {"checkpoint": {"load": str(tmp_path / "resume")}},
        "model": {"num_layers": 4, "bf16": True, "fp16": False},
        "data": {"data_path": ["training data", "second"]},
    }
    runner_cls(config).run(dryrun=True)

    script = (tmp_path / "logs/scripts/host_0_localhost_run.sh").read_text()
    cmd = _command(script)
    assert cmd[:2] == ["CUDA_VISIBLE_DEVICES=1,3", "torchrun"]
    assert cmd[cmd.index("--nproc_per_node") + 1] == "2"
    assert cmd[cmd.index("--rdzv_endpoint") + 1] == "localhost:29501"
    assert "--enable_monitoring" not in cmd and "--ssh_port" not in cmd
    assert "monitor_launcher.py" in script and "--ssh-port 2222" in script
    train = cmd[cmd.index("train.py") + 1 :]
    assert train[train.index("--load") + 1] == str(tmp_path / "resume")
    assert "--save" not in train
    assert "--bf16" in train and "--fp16" not in train
    start = train.index("--data-path") + 1
    assert train[start : start + 2] == ["training data", "second"]
    assert config.train.system.checkpoint.save == str(tmp_path / "checkpoints")


@pytest.mark.parametrize("runner_cls", [Runner, SSHInferenceRunner])
@pytest.mark.parametrize("distributed", [False, True])
def test_inference_dryrun_writes_resolved_config_for_selected_hosts(
    tmp_path, runner_cls, distributed
):
    config = _config(tmp_path, "inference", "vllm", "infer.py")
    config.inference = {"model": "${experiment.exp_dir}/model", "sampling": {"temperature": 0.3}}
    if distributed:
        hostfile = tmp_path / "hosts"
        hostfile.write_text("head slots=4\nworker slots=4\nspare slots=2\n")
        config.experiment.runner.update(hostfile=str(hostfile), nnodes=2, no_shared_fs=True)
    runner_cls(config).run(dryrun=True, background=distributed)

    logs = tmp_path / "inference_logs"
    scripts = logs / "scripts"
    config_path = scripts / "inference.yaml"
    assert OmegaConf.load(config_path) == {
        "model": str(tmp_path / "model"),
        "sampling": {"temperature": 0.3},
    }
    hosts = ["head", "worker"] if distributed else ["localhost"]
    assert sorted(path.name for path in scripts.glob("*_run.sh")) == [
        f"host_{rank}_{host}_run.sh" for rank, host in enumerate(hosts)
    ]
    for rank, host in enumerate(hosts):
        script = (scripts / f"host_{rank}_{host}_run.sh").read_text()
        assert _command(script) == [
            "CUDA_VISIBLE_DEVICES=1,3",
            "python",
            "infer.py",
            f"--config-path={config_path}",
        ]
        if distributed:
            assert f">> {logs}/host.output" in script
            assert f"{logs}/pids/host_{rank}_{host}.pid" in script
        else:
            assert f"tee -a {logs}/host_0_localhost.output" in script


def test_heterogeneous_worker_uses_node_overrides_before_building_command(tmp_path):
    config = _config(tmp_path, "train", "megatron", "train.py")
    hostfile = tmp_path / "hosts"
    hostfile.write_text("head slots=8 type=A100\nworker slots=4 type=V100\n")
    config.experiment.runner.update(
        hostfile=str(hostfile),
        nproc_per_node=4,
        no_shared_fs=True,
        nsys_bin_path="/opt/nsight",
        nsys_rep_file_path="/reports/",
    )
    config.experiment.envs = {
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "device_type_specific": {"V100": {"CUDA_VISIBLE_DEVICES": "1,2", "OMP_NUM_THREADS": "4"}},
        "node_specific": {"worker": {"CUDA_VISIBLE_DEVICES": "3"}},
    }
    config.device_type_specific = {"V100": {"bf16": "false", "fp16": "true"}}
    config.node_specific = {"worker": {"use_flash_attn": "false"}}
    config.train = {"system": {}, "model": {"bf16": True, "use_flash_attn": True}, "data": {}}
    runner = Runner(config)

    # Exercise the actual per-node entrypoint synchronously, outside the process pool.
    run_node(
        runner.launcher._run_each,
        node_rank=1,
        host="worker",
        resource_info=runner.resources["worker"],
        user_envs=config.experiment.envs,
        runner_config=config.experiment.runner,
        nnodes=2,
        available_ip="head",
        available_port=29502,
        background=True,
        dryrun=True,
        cur_envs=None,
        enable_monitoring=False,
    )

    script = (tmp_path / "logs/scripts/host_1_worker_run.sh").read_text()
    cmd = _command(script)
    assert set(cmd[:2]) == {"CUDA_VISIBLE_DEVICES=3", "OMP_NUM_THREADS=4"}
    assert cmd[2:4] == ["/opt/nsight/nsys", "profile"]
    assert cmd[cmd.index("-o") + 1] == "/reports/$HOSTNAME.nsys-rep"
    assert cmd[cmd.index("--nproc_per_node") + 1] == "1"
    assert cmd[cmd.index("--node_rank") + 1] == "1"
    assert cmd[cmd.index("--rdzv_endpoint") + 1] == "head:29502"
    assert cmd[cmd.index("--hetero-current-device-type") + 1] == "V100"
    assert "--fp16" in cmd and "--bf16" not in cmd and "--use-flash-attn" not in cmd
    assert config.experiment.envs.CUDA_VISIBLE_DEVICES == "0,1,2,3"


def test_verl_dryrun_starts_ray_in_hostfile_order_and_submits_one_job(tmp_path):
    config = _config(tmp_path, "rl", "verl", "verl.trainer.main_ppo")
    hostfile = tmp_path / "hosts"
    hostfile.write_text("z-head slots=4\na-worker slots=2\n")
    config.experiment.runner.update(
        hostfile=str(hostfile), ray_port=6381, ray_dashboard_port=8266, runtime_env="runtime.yaml"
    )
    config.experiment.cmds = {"before_start": "source activate.sh"}
    config.rl = {
        "config-path": "conf",
        "config-name": "ppo",
        "trainer": {"total_epochs": 2, "val_before_train": False},
        "append_kargs": {"custom": {"enabled": True}},
    }
    Runner(config).run(dryrun=True)

    scripts = tmp_path / "logs/scripts"
    assert [p.name for p in scripts.glob("*_run.sh")] == ["host_0_localhost_run.sh"]
    script = (scripts / "host_0_localhost_run.sh").read_text()
    assert (
        script.index("ray start --head")
        < script.index("ssh -f -n a-worker")
        < script.index("ray job submit")
    )
    assert "--port=6381 --dashboard-host=0.0.0.0 --dashboard-port=8266 --num-gpus=4" in script
    assert "source activate.sh;ray start --address=z-head:6381 --num-gpus=2" in script
    cmd = _command(script)
    assert "--address=http://localhost:8266" in cmd
    assert "--runtime-env=runtime.yaml" in cmd
    assert cmd[cmd.index("python3") :] == [
        "python3",
        "-m",
        "verl.trainer.main_ppo",
        "--config-path=conf",
        "--config-name=ppo",
        "trainer.total_epochs=2",
        "trainer.val_before_train=False",
        "+custom.enabled=True",
    ]


@pytest.mark.parametrize(
    ("task", "backend", "message"),
    [
        ("train", None, "backend_type is required"),
        ("rl", "megatron", "Unsupported backend type"),
        ("unknown", "native", "Unsupported task type"),
    ],
)
def test_incompatible_task_is_rejected_before_creating_experiment_files(
    tmp_path, task, backend, message
):
    exp_dir = tmp_path / "experiment"
    with pytest.raises(AssertionError, match=message):
        Runner(_config(exp_dir, task, backend, "task.py"))
    assert not exp_dir.exists()
