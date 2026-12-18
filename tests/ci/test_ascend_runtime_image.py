"""Contract checks for the TE-FL based Ascend runtime image."""

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE_IMAGE = "harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-ascend-ci-202612101150"
BASE_IMAGE_REF = (
    f"{BASE_IMAGE}@sha256:2fde9aa1103a82b427c4844789d6dbce4bf8c84cf0c2065baccd31cfd568c983"
)


def test_ascend_runtime_dockerfile_uses_te_base_and_three_stages():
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
    assert 'PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}"' in text
    assert 'UV_PROJECT_ENVIRONMENT="${VIRTUAL_ENV:-/flagos}"' in text
    assert 'PATH="${VIRTUAL_ENV:-/flagos}/bin:/root/.local/bin:${PATH}"' in text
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


def test_ascend_image_build_uses_train_dockerfile_and_te_base():
    config = yaml.safe_load((ROOT / ".github/configs/ascend.yml").read_text())
    train_build = config["image_build"]["tasks"]["train"]

    assert train_build["dockerfile"] == "docker/ascend/Dockerfile.train"
    assert train_build["base_image"] == BASE_IMAGE_REF
    assert config["image_build"]["target"] == "dev"


def test_ascend_base_requirements_do_not_repin_te_runtime_packages():
    requirements = (ROOT / "requirements/ascend/base.txt").read_text()

    for package in ("numpy", "scipy", "requests", "pyyaml", "einops"):
        assert package in requirements.lower().splitlines()
        assert not re.search(rf"(?im)^\s*{package}\s*(?:==|>=|<=|~=|!=)", requirements)


def test_ascend_dev_requirements_do_not_reinstall_base_image_tools():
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
    ):
        assert f"{package}==" in dev
        assert f"{package}==" not in base + test
    assert "pytest==8.3.2" in base
    assert "pytest-xdist==3.6.1" in base

    for package in ("pytest", "pytest-cov", "coverage", "setuptools", "wheel", "pip", "pybind11"):
        assert not re.search(rf"(?im)^\s*{package}\s*(?:==|>=|<=|~=|!=)", dev)


def test_ascend_image_provides_node_only_in_dev_stage():
    text = (ROOT / "docker/ascend/Dockerfile.train").read_text()
    base, dev_and_test = text.split("FROM base AS dev", 1)
    dev, test = dev_and_test.split("FROM base AS test", 1)
    apt_install = r"apt-get install[^\n]*\bnodejs\b"

    assert "ARG UBUNTU_PORTS_MIRROR" in dev
    assert "UBUNTU_PORTS_MIRROR" not in base + test
    assert re.search(apt_install, dev)
    assert not re.search(apt_install, base)
    assert not re.search(apt_install, test)


def test_ascend_build_preserves_the_numpy_version_from_its_base():
    text = (ROOT / "docker/ascend/Dockerfile.train").read_text()
    base = text.split("FROM base AS dev", 1)[0]

    assert 'version("numpy")' in base
    assert base.index("export PIP_CONSTRAINT=") < base.index("./tools/install/install.sh")
    assert "--no-base" in base


def test_ascend_build_opts_in_to_the_megatron_python311_exception():
    config = yaml.safe_load((ROOT / ".github/configs/ascend.yml").read_text())
    train_args = config["image_build"]["tasks"]["train"]["build_args"]
    dockerfile = (ROOT / "docker/ascend/Dockerfile.train").read_text()
    installer = (ROOT / "tools/install/ascend/install_train.sh").read_text()
    before_megatron, megatron = installer.split("install_megatron_lm()", 1)

    assert train_args["FLAGSCALE_ALLOW_PYTHON311"] == "true"
    assert "ARG FLAGSCALE_ALLOW_PYTHON311=false" in dockerfile
    assert 'FLAGSCALE_ALLOW_PYTHON311="${FLAGSCALE_ALLOW_PYTHON311}"' in dockerfile
    assert "--ignore-requires-python" not in before_megatron
    assert "--ignore-requires-python" in megatron
    assert "submodule update --init --recursive" in before_megatron
