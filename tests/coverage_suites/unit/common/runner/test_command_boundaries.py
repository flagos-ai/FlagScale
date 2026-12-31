# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise CLI dispatch and dependency preparation without launching external tools."""

import io
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tools.install.utils import resolve_source_refs as refs

from flagscale import cli
from flagscale.runner.tracing import build


@pytest.mark.parametrize("failure", [0, 1, 2, None])
def test_pull_stops_on_first_failure(monkeypatch, tmp_path, failure):
    monkeypatch.chdir(tmp_path)
    run = Mock()
    monkeypatch.setattr(cli.subprocess, "run", run)
    target = tmp_path / "model_download"
    expected = [
        call(["docker", "pull", "engine:v1"], check=True),
        call(["git", "clone", "model.git", str(target)], check=True),
        call(["git", "lfs", "pull"], cwd=str(target), check=True),
    ]
    if failure is None:
        cli.pull("engine:v1", "model.git", None)
        assert run.call_args_list == expected
    else:
        run.side_effect = [None] * failure + [subprocess.CalledProcessError(9, "command")]
        with pytest.raises(cli.typer.Exit) as err:
            cli.pull("engine:v1", "model.git", None)
        assert err.value.exit_code == 1
        assert run.call_args_list == expected[: failure + 1]
    assert target.is_dir()


@pytest.mark.parametrize("install", [True, False])
def test_script_forwarding_and_exit_status(tmp_path, monkeypatch, install):
    monkeypatch.chdir(tmp_path)
    run = Mock(return_value=SimpleNamespace(returncode=17))
    monkeypatch.setattr(cli.subprocess, "run", run)
    if install:
        script = tmp_path / "tools/install/install.sh"
        command = cli.install
        options = dict(
            task="serve",
            pkg_mgr=cli.PkgManager.pip,
            no_system=True,
            no_dev=True,
            no_base=True,
            no_task=False,
            only_pip=True,
            debug=True,
        )
        expected = [
            "--task",
            "serve",
            "--pkg-mgr",
            "pip",
            "--no-system",
            "--only-pip",
            "--no-dev",
            "--no-base",
            "--debug",
        ]
    else:
        script = tmp_path / "tests/test_utils/runners/run_tests.sh"
        command = cli.run_tests
        options = dict(device="cpu", test_type="unit", task="train", model="qwen", test_list="a b")
        expected = [
            "--device",
            "cpu",
            "--type",
            "unit",
            "--task",
            "train",
            "--model",
            "qwen",
            "--list",
            "a b",
        ]
    with pytest.raises(cli.typer.Exit) as missing:
        command(platform=cli.Platform.metax, **options)
    assert missing.value.exit_code == 1
    run.assert_not_called()
    script.parent.mkdir(parents=True)
    script.touch()
    with pytest.raises(cli.typer.Exit) as failed:
        command(platform=cli.Platform.metax, **options)
    assert failed.value.exit_code == 17
    run.assert_called_once_with([str(script), "--platform", "metax", *expected])


def test_build_probe_resolves_includes_and_rejects_missing_compiler(tmp_path, monkeypatch, capsys):
    output = tmp_path / "lib" / "probe.so"
    monkeypatch.setattr(sys, "argv", ["build", "--output", str(output), "--nccl-home", "/custom"])
    monkeypatch.setenv("NCCL_HOME", "/ignored")
    monkeypatch.setenv("CUDA_HOME", "/toolkit")
    monkeypatch.setenv("CXX", "test-compiler")
    which = Mock(return_value=None)
    run = Mock()
    monkeypatch.setattr(build.shutil, "which", which)
    monkeypatch.setattr(build.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="compiler not found"):
        build.main()
    which.assert_called_once_with("test-compiler")
    run.assert_not_called()
    which.return_value = "/bin/test-compiler"
    assert build.main() == 0
    assert output.parent.is_dir() and capsys.readouterr().out.strip() == str(output)
    cmd = run.call_args.args[0]
    assert cmd[0] == which.return_value and "-shared" in cmd
    assert cmd[cmd.index("-o") + 1] == str(output)
    assert cmd[-4:] == ["-I", "/custom/include", "-I", "/toolkit/include"]
    run.assert_called_once_with(cmd, check=True)


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(refs, "time", SimpleNamespace(sleep=Mock()))
    monkeypatch.setattr(refs.subprocess, "run", Mock())
    monkeypatch.setattr(refs.urllib.request, "urlopen", Mock())
    repo = "https://github.com/example/runtime.git"
    return {"runtime": {"repository": repo, "policy": "latest_release"}}


def test_resolve_pinned_revision_after_retry_prefers_peeled_tag(catalog, monkeypatch, capsys):
    repo = catalog["runtime"]["repository"]
    catalog["dev"] = {"repository": repo, "policy": "branch", "branch": "main"}
    monkeypatch.setattr(sys, "argv", ["resolve"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(catalog)))
    refs.urllib.request.urlopen.side_effect = [
        OSError("temporary"),
        io.BytesIO(b'{"tag_name":"v1"}'),
    ]
    refs.subprocess.run.side_effect = [
        SimpleNamespace(stdout="a" * 40 + " refs/tags/v1\n" + "b" * 40 + " refs/tags/v1^{}\n"),
        SimpleNamespace(stdout="c" * 40 + " refs/heads/main\n"),
    ]
    assert refs.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["runtime"]["revision"] == "b" * 40
    assert output["dev"]["revision"] == "c" * 40
    refs.time.sleep.assert_called_once_with(2)
    assert refs.subprocess.run.call_args_list[0].args[0] == [
        "git",
        "ls-remote",
        repo,
        "refs/tags/v1",
        "refs/tags/v1^{}",
    ]


@pytest.mark.parametrize(
    "payload", [{"tag_name": "rc", "prerelease": True}, {"tag_name": "next", "draft": True}, {}]
)
def test_unstable_or_incomplete_release_is_never_resolved(catalog, payload):
    refs.urllib.request.urlopen.return_value = io.BytesIO(json.dumps(payload).encode())
    with pytest.raises(refs.SourceResolutionError, match="not stable|no tag"):
        refs.resolve_catalog(catalog)
    refs.subprocess.run.assert_not_called()


def test_git_retry_propagates_final_failure(catalog):
    catalog["runtime"].update(policy="branch", branch="missing")
    refs.subprocess.run.side_effect = subprocess.CalledProcessError(
        1, "git", stderr="remote unavailable"
    )
    with pytest.raises(refs.SourceResolutionError, match="remote unavailable"):
        refs.resolve_catalog(catalog)
    assert refs.subprocess.run.call_count == 3
    assert refs.time.sleep.call_args_list == [call(2), call(4)]


@pytest.mark.parametrize(
    "command,options,action",
    [
        (cli.train, dict(stop=False, dryrun=False, test=False, query=True, tune=False), "query"),
        (cli.inference, dict(stop=False, dryrun=True, test=False), "dryrun"),
        (cli.rl, dict(stop=False, dryrun=False, test=True), "test"),
        (cli.compress, dict(stop=True, dryrun=False), "stop"),
        (
            cli.serve,
            dict(
                stop=False,
                test=False,
                tune=False,
                port=8042,
                model_path="local/data",
                engine_args='{"tp":2}',
            ),
            "run",
        ),
    ],
)
def test_task_dispatch_preserves_overrides(monkeypatch, tmp_path, command, options, action):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [])
    main = Mock()
    monkeypatch.setitem(sys.modules, "flagscale.run", SimpleNamespace(main=main))
    conf = tmp_path / "examples/model/conf"
    conf.mkdir(parents=True)
    (conf / f"{command.__name__}.yaml").touch()
    command("model", None, **options)
    main.assert_called_once_with()
    assert sys.argv[:4] == [
        "run.py",
        f"--config-path={conf}",
        f"--config-name={command.__name__}",
        f"action={action}",
    ]
    if command == cli.serve:
        assert sys.argv[4:] == [
            "+experiment.runner.cli_args.port=8042",
            "+experiment.runner.cli_args.model_path=local/data",
            """+experiment.runner.cli_args.engine_args='{"tp":2}'""",
        ]
    else:
        assert sys.argv[4:] == []


def test_explicit_config_error_names_the_source(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", [])
    config = tmp_path / "custom.yaml"
    config.touch()
    monkeypatch.setitem(
        sys.modules, "flagscale.run", SimpleNamespace(main=Mock(side_effect=ValueError("bad data")))
    )
    with pytest.raises(cli.typer.Exit) as error:
        cli.inference("model", config, False, False, False)
    assert error.value.exit_code == 1
    err = capsys.readouterr().err
    assert str(config) in err and "bad data" in err


def test_robo_eval_forwards_multiple_datasets_without_starting_a_server(monkeypatch):
    monkeypatch.setattr(sys, "argv", [])
    evaluate = Mock()
    monkeypatch.setitem(sys.modules, "flagscale.eval.robo", SimpleNamespace(main=evaluate))
    cli.eval_robo(
        model_name="small",
        datasets=["a", "b"],
        server_host="localhost",
        server_port=8020,
        base_url="http://localhost",
        model_id="id",
        description="test run",
        attach=True,
        detach=False,
        poll_interval=3,
        server_timeout=50,
    )
    evaluate.assert_called_once_with()
    assert sys.argv == [
        "eval_online.py",
        "--model-name",
        "small",
        "--datasets",
        "a",
        "--datasets",
        "b",
        "--server-host",
        "localhost",
        "--server-port",
        "8020",
        "--base-url",
        "http://localhost",
        "--model-id",
        "id",
        "--description",
        "test run",
        "--attach",
        "--poll-interval",
        "3",
        "--server-timeout",
        "50",
    ]
