"""Guard the Ascend TE runtime image and its platform-local constraints."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "harbor.baai.ac.cn/flagos-dev/flagscale:ascend-runtime2.3-ci-202612081229"
TE_BASE = "harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-ascend-ci-20261201"


def test_ascend_training_image_uses_te_runtime_and_requested_ci_tag():
    config = (ROOT / ".github/configs/ascend.yml").read_text()
    dockerfile = (ROOT / "docker/ascend/Dockerfile.train").read_text()

    assert f"ci_train_image: {IMAGE}" in config
    assert "image: flagos-dev/flagscale" in config
    assert f"base_image: {TE_BASE}" in config
    assert f"ARG BASE_IMAGE={TE_BASE}" in dockerfile
    assert "apt-get install -y --no-install-recommends nodejs" in dockerfile
    assert "ci_inference_image: harbor.baai.ac.cn/flagos-dev/flagscale:manual-" in config


def test_ascend_constraints_cover_runtime_dependency_conflicts():
    train = (ROOT / "requirements/ascend/train.txt").read_text()
    constraints = (ROOT / "requirements/ascend/constraints.txt").read_text()
    installer = (ROOT / "tools/install/ascend/install_train.sh").read_text()
    dockerfile = (ROOT / "docker/ascend/Dockerfile.train").read_text()

    for requirement in (
        "PyYAML==6.0.1",
        "protobuf==5.29.6",
        "pyarrow==21.0.0",
        "megatron-energon[av_decode]==7.4.1",
        "loguru==0.8.0",
        "msguard==0.0.8",
        "openpyxl==3.1.5",
        "plotly==7.2.0",
        "opentelemetry-exporter-otlp-proto-grpc==1.33.1",
        "opentelemetry-exporter-otlp-proto-http==1.33.1",
    ):
        assert requirement in train
    assert "opentelemetry-exporter-otlp-common" not in constraints
    assert "opentelemetry-sdk==1.33.1" in constraints
    assert 'export PIP_CONSTRAINT="$CONSTRAINTS_FILE' in installer
    assert "opentelemetry-exporter-otlp-common" in installer
    assert "opentelemetry-exporter-http-transport" in installer
    assert "PIP_CONSTRAINT=${FLAGSCALE_HOME}/constraints-ascend.txt" in dockerfile
    assert '"$FLAGSCALE_DEPS/TransformerEngine-FL" true' in installer
    assert "NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD=1" in installer


def test_python_311_metadata_override_is_explicit_and_conditional():
    installer = (ROOT / "tools/install/ascend/install_train.sh").read_text()
    dockerfile = (ROOT / "docker/ascend/Dockerfile.train").read_text()

    assert "FLAGSCALE_ALLOW_PYTHON311:-false" in installer
    assert "--ignore-requires-python" in installer
    assert "FLAGSCALE_ALLOW_PYTHON311=true" in dockerfile
