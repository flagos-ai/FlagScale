"""Guard the Ascend training image build and stage boundaries."""

import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c:2.3.0"


def test_ascend_training_image_uses_runtime_and_vendor_wheel():
    config = yaml.safe_load((ROOT / ".github/configs/ascend.yml").read_text())
    train = config["image_build"]["tasks"]["train"]
    dockerfile = (ROOT / train["dockerfile"]).read_text()

    assert train["image"] == "flagos-dev/flagscale"
    assert train["base_image"] == RUNTIME
    assert train["build_args"]["FLAGSCALE_ALLOW_PYTHON311"] == "true"
    assert f"ARG BASE_IMAGE={RUNTIME}" in dockerfile
    assert "ARG BUILD_BASE_IMAGE=${BASE_IMAGE}" in dockerfile
    assert "ARG FLAGSCALE_ALLOW_PYTHON311=false" in dockerfile
    assert "transformer_engine_npu-2.13.0-py3-none-any.whl#sha256=" in dockerfile


def test_ascend_training_image_separates_ci_tools_from_the_runtime():
    dockerfile = (ROOT / "docker/ascend/Dockerfile.train").read_text()

    assert [line for line in dockerfile.splitlines() if line.startswith("FROM ")] == [
        "FROM ${BUILD_BASE_IMAGE} AS base",
        "FROM base AS dev",
        "FROM base AS test",
    ]
    base, dev, test = dockerfile.split("FROM base AS")
    assert "PYTHONPATH=/opt/triton" in base
    assert "PYTHONPATH=/opt/triton" in dev
    assert "pytest" not in base
    assert "pytest" in dev
    assert "pip install" not in test


def test_ascend_runtime_versions_are_scoped_to_the_platform():
    requirements = ROOT / "requirements"
    shared = (requirements / "common.txt").read_text().lower().splitlines()
    ascend = (requirements / "ascend/base.txt").read_text().lower().splitlines()

    assert "pyyaml==6.0.3" in shared
    assert "numpy==1.26.4" in shared
    assert "pyyaml==6.0.1" in ascend
    assert "numpy==1.26.4" in ascend
    assert not any(line.startswith("-r ") for line in ascend)


def test_ascend_source_dependencies_use_git_and_scope_python311_override():
    installer = (ROOT / "tools/install/ascend/install_train.sh").read_text()
    te_install, megatron_install = installer.split("install_megatron_lm()", 1)

    assert "fetch --depth 1 origin" in installer
    assert "submodule update --init --recursive" in installer
    assert "codeload.github.com" not in installer
    assert "NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD" not in installer
    assert "--ignore-requires-python" not in te_install
    assert "${FLAGSCALE_ALLOW_PYTHON311:-false}" in megatron_install
    assert "sys.version_info[:2] != (3, 11)" in megatron_install
    assert '"${python_compat_args[@]}"' in megatron_install
    assert "python3-config shim" not in installer


def test_ascend_profiles_keep_callers_paths_through_vendor_reset():
    profiles = ROOT / "tools/install/ascend"
    env = os.environ.copy()
    env.pop("BASH_ENV", None)
    result = subprocess.run(
        [
            "bash",
            "-ec",
            """export PATH="/caller/bin:$PATH"
export PYTHONPATH=/work/overlay:/opt/flagtree:/sdk/python
source "$1/capture_shell_paths.sh"
export PATH=/sdk/bin:/usr/bin:/bin
export PYTHONPATH=/opt/flagtree:/sdk/python:
source "$1/env.sh"
printf '%s\\n' "$PATH" "$PYTHONPATH"
""",
            "bash",
            str(profiles),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    path, pythonpath = result.stdout.splitlines()
    path_entries = path.split(":")
    assert path_entries.index("/caller/bin") < path_entries.index("/sdk/bin")
    assert pythonpath == "/work/overlay:/opt/flagtree:/sdk/python"
