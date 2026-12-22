"""Contract checks for the FlagOS Runtime based Ascend training image."""

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE_IMAGE = "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c"
BASE_IMAGE_REF = (
    f"{BASE_IMAGE}@sha256:31c1774baa9cf98c6ae3838d587cb3d0d7e1a1811f56c488716c845db1305018"
)


def test_ascend_runtime_dockerfile_uses_runtime_base_and_three_stages():
    dockerfile = ROOT / "docker/ascend/Dockerfile.train"
    text = dockerfile.read_text()

    assert f"ARG BASE_IMAGE={BASE_IMAGE_REF}" in text
    assert "ARG BUILD_BASE_IMAGE=${BASE_IMAGE}" in text

    stages = re.findall(r"^FROM\s+(\S+)\s+AS\s+(\w+)\s*$", text, re.MULTILINE)
    assert stages == [
        ("${BUILD_BASE_IMAGE}", "base"),
        ("base", "dev"),
        ("base", "test"),
    ]
    commands = " ".join(text.replace("\\\n", "").split())
    assert commands.count("PYTHONPATH=/opt/triton") == 2
    assert commands.count("PYTHONPATH=/opt/triton python -m pip install") == 2
    assert "UV_PROJECT_ENVIRONMENT=/flagos" in text
    assert 'PATH="/flagos/bin:/root/.local/bin:${PATH}"' in text
    assert "command -v python3-config" in text


def test_ascend_profile_prefers_caller_torchrun_and_runtime_python(tmp_path):
    caller = tmp_path / "caller"
    runtime = tmp_path / "runtime"
    caller.mkdir()
    (runtime / "bin").mkdir(parents=True)
    for tool in (caller / "torchrun", runtime / "bin/torchrun", runtime / "bin/python"):
        tool.touch(mode=0o755)

    result = subprocess.run(
        [
            "bash",
            "-ec",
            """
            source ./capture_shell_paths.sh
            # Simulate CANN replacing PATH between the two profile scripts.
            PATH=/usr/bin:/bin
            source ./env.sh
            command -v torchrun
            command -v python
            """,
        ],
        cwd=ROOT / "tools/install/ascend",
        env={
            "PATH": f"{caller}:{runtime / 'bin'}:/usr/bin:/bin",
            "UV_PROJECT_ENVIRONMENT": str(runtime),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [str(caller / "torchrun"), str(runtime / "bin/python")]


def test_ascend_profile_preserves_runtime_pythonpath():
    runtime_pythonpath = "/opt/flagtree:/runtime/custom"
    result = subprocess.run(
        [
            "bash",
            "-ec",
            "source ./env.sh; printf '%s\\n' \"$PYTHONPATH\"",
        ],
        cwd=ROOT / "tools/install/ascend",
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": runtime_pythonpath,
            "UV_PROJECT_ENVIRONMENT": "/flagos",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == runtime_pythonpath
    assert "/opt/triton" not in (ROOT / "tools/install/ascend/env.sh").read_text()


def test_ascend_image_build_uses_train_dockerfile_and_runtime_base():
    config = yaml.safe_load((ROOT / ".github/configs/ascend.yml").read_text())
    train_build = config["image_build"]["tasks"]["train"]

    assert train_build["dockerfile"] == "docker/ascend/Dockerfile.train"
    assert train_build["base_image"] == BASE_IMAGE_REF
    assert config["image_build"]["target"] == "dev"
    assert train_build["build_args"] == {}
    assert train_build["source_refs"] == {}


def test_ascend_training_uses_runtime_image_and_prepared_dependencies():
    config = yaml.safe_load((ROOT / ".github/configs/ascend.yml").read_text())
    assert config["ci_train_image"] != config["ci_inference_image"]
    assert config["pkg_mgr"] == "pip"
    deps = config["dependencies"]
    assert deps["megatron_lm_fl"]["enabled"] and deps["te_fl"]["enabled"]
    env = deps["megatron_lm_fl"]["runtime"]["environment"]
    assert env["HCCL_HOST_SOCKET_PORT_RANGE"] == "auto"
    assert env["HCCL_NPU_SOCKET_PORT_RANGE"] == "auto"
    assert deps["te_fl"]["runtime"]["pip_packages"] == []


def test_ascend_base_requirements_do_not_repin_runtime_packages():
    requirements = (ROOT / "requirements/ascend/base.txt").read_text()

    for package in ("numpy", "scipy", "requests", "pyyaml", "einops"):
        assert package in requirements.lower().splitlines()
        assert not re.search(rf"(?im)^\s*{package}\s*(?:==|>=|<=|~=|!=)", requirements)


def test_ascend_training_and_ci_dependencies_are_installed_only_in_dev():
    text = (ROOT / "docker/ascend/Dockerfile.train").read_text()
    base, dev_and_test = text.split("FROM base AS dev", 1)
    dev, test = dev_and_test.split("FROM base AS test", 1)

    for package in (
        "pre-commit",
        "black",
        "isort",
        "flake8",
        "pylint",
        "pytest-asyncio",
        "pytest-mock",
        "pytest-random-order",
        "onnxscript",
        "nvdlfw-inspect",
    ):
        assert package in dev.split()
        assert not re.search(rf"(?m)^\s*{package}(?:\s|[=<>!~])", base + test)
        assert not re.search(rf"{package}[=<>!~]", dev)
    assert "pytest==8.3.2" in dev
    assert "pytest-xdist==3.6.1" in dev
    assert "megatron-energon[av_decode]~=7.0" in dev
    assert "-r /workspace/requirements/ascend/train.txt" in dev
    assert "NPU_WHEEL_URL" in base
    assert "pip install" not in test


def test_ascend_image_provides_node_only_in_dev_stage():
    text = (ROOT / "docker/ascend/Dockerfile.train").read_text()
    base, dev_and_test = text.split("FROM base AS dev", 1)
    dev, test = dev_and_test.split("FROM base AS test", 1)
    apt_install = r"apt-get install[^\n]*\bnodejs\b"

    assert "UBUNTU_PORTS_MIRROR" not in text
    assert re.search(apt_install, dev)
    assert not re.search(apt_install, base)
    assert not re.search(apt_install, test)


def test_ascend_build_preserves_runtime_constraints_without_source_installs():
    text = (ROOT / "docker/ascend/Dockerfile.train").read_text()
    dev = text.split("FROM base AS dev", 1)[1].split("FROM base AS test", 1)[0]

    before_install, install = dev.split("PYTHONPATH=/opt/triton python -m pip install", 1)
    for package in ("numpy", "psutil"):
        assert f"{package}_version=" in before_install
        assert f'version("{package}")' in before_install
        assert f'"{package}==${{{package}_version}}"' in install
    assert "PYTHONPATH=/opt/triton python -m pip check" not in install
    assert "python -m pip check" in install
    assert "PYTHONPATH=/opt/triton python -m pip uninstall" not in dev
    assert "python -m pip uninstall" in dev
    assert "opentelemetry-exporter-otlp-proto-grpc==1.33.1" in dev
    assert "opentelemetry-exporter-otlp-proto-http==1.33.1" in dev
    assert "git clone" not in text
    assert "FLAGSCALE_MEGATRON_REF" not in text
    assert "FLAGSCALE_TE_REF" not in text
    assert "./tools/install/install.sh" not in text


def test_ascend_public_ci_retains_megatron_python311_compatibility():
    workflow = (ROOT / ".github/workflows/prepare_dependencies.yml").read_text()
    installer = (ROOT / "tools/install/ascend/install_train.sh").read_text()
    before_megatron, megatron = installer.split("install_megatron_lm()", 1)

    assert 'if [[ "$python_version" < "3.12" ]]' in workflow
    assert 'requires-python = ">=3.12"' in workflow
    assert "--no-build-isolation --target" in workflow
    assert "--ignore-requires-python" not in before_megatron
    assert "--ignore-requires-python" in megatron
    assert "submodule update --init --recursive" in before_megatron
