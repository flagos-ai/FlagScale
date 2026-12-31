"""Check training configuration normalization and generated launch scripts."""

from pathlib import Path

from omegaconf import OmegaConf

from flagscale.runner.runner_train import (
    _generate_run_script_train,
    _get_args_megatron,
    _update_config_train,
)


def _cfg(tmp_path):
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": str(tmp_path / "exp"),
                "runner": {"no_shared_fs": True},
                "task": {"type": "train", "backend": "megatron"},
            },
            "train": {
                "system": {"checkpoint": {}, "logging": {}},
                "model": {"num_layers": 2, "bf16": True},
                "data": {"tokenizer": {}},
            },
        }
    )


def test_update_train_resolves_all_runtime_directories_and_tokenizer(tmp_path):
    cfg = _cfg(tmp_path)
    tok = tmp_path / "tokenizer.model"
    tok.write_text("tokenizer")
    cfg.train.data.tokenizer.tokenizer_model = str(tok)
    _update_config_train(cfg)
    assert cfg.train.system.no_shared_fs is True
    assert cfg.train.system.checkpoint.save == str(tmp_path / "exp/checkpoints")
    assert cfg.train.system.checkpoint.load == str(tmp_path / "exp/checkpoints")
    assert cfg.train.system.logging.details_dir.endswith("logs/details")
    assert cfg.train.system.logging.straggler_dir.endswith("logs/straggler")
    assert cfg.train.data.tokenizer.tokenizer_model == str(tok)


def test_megatron_args_exclude_checkpoint_io_when_disabled(tmp_path):
    cfg = _cfg(tmp_path)
    _update_config_train(cfg)
    cfg.experiment.disable_checkpoint_io = True
    args = _get_args_megatron(cfg)
    assert "--num-layers" in args and "--bf16" in args
    assert "--checkpoint" not in args and "--details-dir" not in args


def test_training_script_contains_monitor_and_foreground_or_background_sink(tmp_path):
    cfg = _cfg(tmp_path)
    _update_config_train(cfg)
    for background in (True, False):
        path = _generate_run_script_train(
            cfg,
            "localhost",
            0,
            "torchrun train.py --bf16",
            background=background,
            enable_monitoring=True,
        )
        text = Path(path).read_text()
        assert "monitor_launcher.py" in text and "--enable-diagnostic" in text
        if background:
            assert "nohup bash -c" in text and "host.output" in text
        else:
            assert "tee -a" in text and "nohup" not in text
