"""Parse realistic heterogeneous runner logs and preserve results in CSV."""

import csv

from omegaconf import OmegaConf

from flagscale.runner.auto_tuner.hetero.hetero_recorder import HeteroRecorder


def _run_logs(root, host, *, output, rank_lines):
    logs = root / "logs"
    details = logs / "details" / f"host_0_{host}" / "output" / "train" / "attempt_0" / "0"
    details.mkdir(parents=True)
    (details / "stdout.log").write_text("\n".join(rank_lines) + "\n")
    (logs / f"host_0_{host}.output").write_text(output)


def _config(tmp_path):
    hostfile = tmp_path / "hosts"
    hostfile.write_text("alpha slots=2 type=PPU\nbeta slots=4 type=PPU\ngamma slots=1 type=CPU\n")
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": str(tmp_path),
                "runner": {"hostfile": str(hostfile)},
                "auto_tuner": {
                    "hetero_memory_model": {
                        "memory_grep_patterns": {
                            "PPU": "reserved memory",
                            "CPU": "rss MB",
                        }
                    }
                },
            }
        }
    )


def _task(root):
    return OmegaConf.create({"experiment": {"exp_dir": str(root)}})


def test_recorder_aggregates_peak_by_device_and_averages_post_warmup(tmp_path):
    _run_logs(
        tmp_path,
        "alpha",
        output="step: elapsed time per iteration (ms): 99\nstep: elapsed time per iteration (ms): 21.5\nmax reserved: 999",
        rank_lines=[
            "elapsed time per iteration (ms): 99",
            "elapsed time per iteration (ms): 21.0",
            "elapsed time per iteration (ms): 22.0",
            "reserved memory: 420.5",
        ],
    )
    _run_logs(
        tmp_path,
        "beta",
        output="step: elapsed time per iteration (ms): 99\nstep: elapsed time per iteration (ms): 18.5\nmax reserved: 999",
        rank_lines=[
            "elapsed time per iteration (ms): 99",
            "elapsed time per iteration (ms): 20.0",
            "elapsed time per iteration (ms): 23.0",
            "reserved memory: 611",
            "reserved memory: 603",
        ],
    )
    _run_logs(
        tmp_path,
        "gamma",
        output="step: elapsed time per iteration (ms): 99\nstep: elapsed time per iteration (ms): 40",
        rank_lines=[
            "elapsed time per iteration (ms): 99",
            "elapsed time per iteration (ms): 21.0",
            "elapsed time per iteration (ms): 22.0",
            "rss MB: 128.25",
        ],
    )
    recorder = HeteroRecorder(_config(tmp_path))
    strategy = {"idx": 3, "hetero_device_types": ["PPU", "CPU"]}
    recorder.record(_task(tmp_path), strategy)
    assert recorder.host_to_type_map == {"alpha": "PPU", "beta": "PPU", "gamma": "CPU"}
    assert strategy["performance"] == 21.5
    assert strategy["max_mem_per_device"] == {"PPU": 611.0, "CPU": 128.25}
    assert strategy["error"] is None
    (tmp_path / "auto_tuner").mkdir()
    recorder.save([strategy, {"idx": 4, "pruned": True, "performance": 1.0}])
    with (tmp_path / "auto_tuner/history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["idx"] == "3"
    assert '"PPU": 611.0' in rows[0]["max_mem_per_device"]
    assert recorder.read()[0]["idx"] == 3


def test_recorder_marks_all_device_types_oom_and_keeps_reason(tmp_path):
    _run_logs(
        tmp_path,
        "alpha",
        output="RuntimeError: CUDA out of memory while allocating tensor",
        rank_lines=["max reserved: 321"],
    )
    recorder = HeteroRecorder(_config(tmp_path))
    strategy = {"idx": 9, "hetero_device_types": ["PPU", "CPU"]}
    recorder.record(_task(tmp_path), strategy)
    assert strategy["performance"] is None
    assert strategy["max_mem_per_device"] == {"PPU": "OOM", "CPU": "OOM"}
    assert strategy["error"].startswith("OOM|") or "OOM" in strategy["error"]


def test_recorder_ignores_malformed_and_empty_details_and_serializes_config_values(tmp_path):
    recorder = HeteroRecorder(_config(tmp_path))
    assert recorder.grep_max_memory(str(tmp_path / "missing")) == {}
    details = tmp_path / "logs/details/host_0_alpha/output/task/attempt_0/0"
    details.mkdir(parents=True)
    (details / "stdout.log").write_bytes(b"reserved memory: ??\n\xff\n")
    assert recorder.grep_max_memory(str(tmp_path / "logs")) == {}
    assert recorder._to_str(None) == ""
    assert recorder._to_str(float("inf")) == "inf"
    assert recorder._to_str(OmegaConf.create({"mesh": [1, 2]})) == '{"mesh": [1, 2]}'
    (tmp_path / "auto_tuner").mkdir()
    recorder.save([])
    assert (tmp_path / "auto_tuner/history.csv").exists()
    assert (tmp_path / "auto_tuner/history.csv").read_text() == "\n"
