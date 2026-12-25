# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Check the local inputs for the PPU Qwen3 training case before launch."""

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


def local_path(config, key):
    value = config.get(key)
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"train.data requires an absolute local {key}, got {value!r}")
    return Path(value)


def check_resources(data):
    tokenizer = local_path(data.get("tokenizer") or {}, "tokenizer_path")
    prefix = local_path(data, "data_path")
    cache = local_path(data, "data_cache_path")

    # QwenTokenizerFS uses the slow tokenizer with local custom code.
    inputs = [
        tokenizer / "tokenizer_config.json",
        tokenizer / "tokenization_qwen.py",
        tokenizer / "qwen.tiktoken",
        Path(f"{prefix}.idx"),
        Path(f"{prefix}.bin"),
    ]
    for path in inputs:
        try:
            if not path.is_file():
                raise OSError("missing or not a regular file")
            with path.open("rb") as stream:
                if not stream.read(1):
                    raise OSError("empty file")
        except OSError as exc:
            raise ValueError(f"Check tokenizer and dataset mounts: {path}: {exc}") from exc

    # The input mounts are read-only. Megatron builds indices in a separate cache.
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache) as probe:
            probe.write(b"1")
    except OSError as exc:
        raise ValueError(f"data_cache_path must be writable: {cache}: {exc}") from exc


def main(config_file):
    # Hydra is part of the PPU training environment, not the CPU CI test suite.
    try:
        from hydra import compose, initialize_config_dir
        from hydra.errors import HydraException
        from omegaconf.errors import OmegaConfBaseException
    except ImportError as exc:
        sys.exit(f"PPU Qwen3 preflight requires hydra-core from requirements/ppu/base.txt: {exc}")

    try:
        with initialize_config_dir(config_dir=str(config_file.parent), version_base=None):
            config = compose(config_name=config_file.name)
            check_resources(config.train.data)
    except (HydraException, OmegaConfBaseException, ValueError) as exc:
        sys.exit(f"PPU Qwen3 preflight failed for {config_file}: {exc}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
