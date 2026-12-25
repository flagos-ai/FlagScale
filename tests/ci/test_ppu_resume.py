# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise the opt-in PPU experiment's launcher and evidence checks on CPU."""

import subprocess

import pytest

from tests.coverage_suites.functional.platforms.ppu import ppu_resume


def write_logs(directory, steps, load_event=""):
    attempt = directory / "logs/details/host_0_localhost/time/default_run/attempt_0"
    for rank in ("0", "1"):
        (attempt / rank).mkdir(parents=True)
    (attempt / "0/stdout.log").write_text(load_event)
    metrics = attempt / "1/stdout.log"

    # training_log does not clear accumulators on the first iteration of a run.
    def logged_loss(step):
        return 12 - (step - 0.5 if step == steps[0] + 1 else step) / 10

    metrics.write_text(
        "".join(
            f" [2026-12-01 00:00:00.000000] iteration {step:8d}/{10:8d} |"
            f" consumed samples: {step * 2:12d} | elapsed time per iteration (ms): 111.1 |"
            f" learning rate: {(11 - step) * 1e-6:.6E} | global batch size:     2 |"
            f" lm loss: {logged_loss(step):.6E} | number of skipped iterations:   0 |"
            " number of nan iterations:   0 |\n"
            for step in steps
        )
    )
    return metrics


def test_split_preserves_schedule_and_requests_full_state(tmp_path, monkeypatch):
    output = tmp_path.resolve() / "experiment"
    checkpoint = output / "prefix/checkpoints"
    calls = []

    def launch(cmd, *, cwd, env, check):
        assert "FLAGSCALE_PPU_FT_DIR" not in env
        assert check and (cwd / "flagscale/run.py").is_file()
        calls.append(cmd)
        if len(calls) == 1:
            write_logs(output / "baseline", range(1, 11))
        elif len(calls) == 2:
            write_logs(output / "prefix", range(1, 6))
            rank = checkpoint / "iter_0000005/mp_rank_00"
            rank.mkdir(parents=True)
            (rank / "model_optim_rng.pt").write_bytes(b"fixture")
            (checkpoint / "latest_checkpointed_iteration.txt").write_text("5\n")
        else:
            write_logs(
                output / "resume",
                range(6, 11),
                f"  successfully loaded checkpoint from {checkpoint} [ t 1/1, p 1/1 ] at iteration 5\n",
            )

    monkeypatch.setattr(subprocess, "run", launch)
    ppu_resume.run(output)
    baseline, prefix, resume = calls
    for cmd, name in zip(calls, ("baseline", "prefix", "resume"), strict=True):
        assert f"experiment.exp_dir={output / name}" in cmd
        assert "--config-name=0_6b_ppu" in cmd and "action=test" in cmd
        assert "train.model.train_iters=10" in cmd and "train.model.hidden_dropout=0.1" in cmd
        for flag in ("no_load_rng", "no_save_rng", "no_load_optim", "no_save_optim"):
            assert f"train.system.checkpoint.{flag}=false" in cmd
    assert "+train.system.exit_interval=5" in prefix
    assert "train.system.checkpoint.save_interval=5" in prefix
    assert "+experiment.disable_checkpoint_save=true" not in prefix
    assert f"+train.system.checkpoint.load={checkpoint}" in resume
    assert "+train.system.checkpoint.exit_on_missing_checkpoint=true" in resume
    assert not any("exit_interval" in arg for arg in baseline + resume)
    with pytest.raises(FileExistsError):
        ppu_resume.run(output)


@pytest.mark.parametrize("payload, tracker", [(b"", "5"), (b"fixture", "4")])
def test_rejects_incomplete_checkpoint_before_restart(tmp_path, monkeypatch, payload, tracker):
    def train(directory, *_):
        assert directory.name != "resume"
        write_logs(directory, range(1, 11 if directory.name == "baseline" else 6))
        if directory.name == "baseline":
            return
        checkpoint = directory / "checkpoints"
        rank = checkpoint / "iter_0000005/mp_rank_00"
        rank.mkdir(parents=True)
        (rank / "model_optim_rng.pt").write_bytes(payload)
        (checkpoint / "latest_checkpointed_iteration.txt").write_text(tracker)

    monkeypatch.setattr(ppu_resume, "train", train)
    with pytest.raises(ValueError, match="incomplete step 5"):
        ppu_resume.run(tmp_path / "experiment")


@pytest.mark.parametrize(
    "change, replacement, error",
    [
        ("1.120000E+01", "1.120500E+01", "step 8:"),
        ("3.000000E-06", "1.000000E-05", "step 8:"),
        ("1.120000E+01", "NaN", "invalid loss"),
        ("skipped iterations:   0", "skipped iterations:   1", "unexpected training progress"),
        ("nan iterations:   0", "nan iterations:   1", "unexpected training progress"),
        ("consumed samples:           12", "consumed samples: 2", "unexpected training progress"),
    ],
)
def test_rejects_bad_training_evidence(tmp_path, change, replacement, error):
    steps = range(6, 11)
    reference = tmp_path / "reference"
    write_logs(reference, steps)
    metrics = write_logs(tmp_path, steps)
    metrics.write_text(metrics.read_text().replace(change, replacement))
    with pytest.raises(ValueError, match=error):
        ppu_resume.compare(
            ppu_resume.read_steps(reference, steps), ppu_resume.read_steps(tmp_path, steps)
        )


def test_requires_load_from_correct_path_and_contiguous_resume(tmp_path):
    write_logs(
        tmp_path,
        [6, 7, 7, 9, 10],
        "successfully loaded checkpoint from /other [ t 1/1, p 1/1 ] at iteration 5",
    )
    with pytest.raises(ValueError, match="no confirmed load"):
        ppu_resume.read_steps(tmp_path, range(6, 11), loaded_from="/expected")
    with pytest.raises(ValueError, match="expected iterations"):
        ppu_resume.read_steps(tmp_path, range(6, 11), loaded_from="/other")


def test_second_log_after_restart_is_two_step_mean(tmp_path):
    metrics = write_logs(tmp_path, range(6, 11))
    # Observed on PPU: step 6 is a single loss, step 7 is the mean of steps 6 and 7.
    metrics.write_text(
        metrics.read_text()
        .replace("1.140000E+01", "1.162418E+01")
        .replace("1.135000E+01", "1.161983E+01")
    )
    actual = ppu_resume.read_steps(tmp_path, range(6, 11))
    assert actual[1][1] == pytest.approx(11.61548)
    assert actual[2][1] == pytest.approx(11.2)
    metrics.write_text(metrics.read_text().replace("1.161983E+01", "1.161999E+01"))
    with pytest.raises(ValueError, match="step 7:"):
        ppu_resume.compare(actual, ppu_resume.read_steps(tmp_path, range(6, 11)))


def test_opt_in_coverage_separates_training_stages(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append(kwargs))
    for stage in ("baseline", "prefix", "resume"):
        dest = tmp_path / "coverage" / stage
        ppu_resume.train(tmp_path / stage, coverage_dir=dest)
        env = calls[-1]["env"]
        assert env["FLAGSCALE_PPU_FT_DIR"] == str(dest) and dest.is_dir()
        assert str(ppu_resume.ROOT / ".github/scripts") in env["PYTHONPATH"].split(":")
