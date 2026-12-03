import pytest
from omegaconf import OmegaConf

from flagscale.runner.tracing.config import prepare_trace_launch_config


@pytest.mark.parametrize("interval", [0, -1])
def test_publication_interval_rejects_nonpositive(tmp_path, interval):
    config = OmegaConf.create(
        {
            "experiment": {
                "runner": {
                    "tracing": {
                        "enabled": True,
                        "probe_library": str(tmp_path / "probe.so"),
                        "probe_sync_interval_s": interval,
                    }
                }
            },
            "train": {"system": {"logging": {"log_dir": str(tmp_path)}}},
        }
    )
    with pytest.raises(ValueError, match="probe_sync_interval_s"):
        prepare_trace_launch_config(config, "publication-test")


def test_publication_interval_reaches_worker_environment(tmp_path):
    config = OmegaConf.create(
        {
            "experiment": {
                "runner": {
                    "tracing": {
                        "enabled": True,
                        "probe_library": str(tmp_path / "probe.so"),
                        "probe_sync_interval_s": 0.25,
                    }
                }
            },
            "train": {"system": {"logging": {"log_dir": str(tmp_path)}}},
        }
    )
    resolved = prepare_trace_launch_config(config, "publication-test")
    assert "export FLAGSCALE_TRACE_SYNC_INTERVAL_MS=250" in resolved.shell_setup_lines(0)
