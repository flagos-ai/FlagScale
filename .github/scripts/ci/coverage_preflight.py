# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run only in the prepared worker interpreter, before distributed launch."""

import importlib
import json
import sys
from pathlib import Path


def check(requirements):
    for dep in requirements:
        try:
            if dep == "linux":
                if not sys.platform.startswith("linux"):
                    raise RuntimeError("Linux process tests require Linux")
            elif dep == "register_feature":
                from datasets.features import features

                if not hasattr(features, "register_feature"):
                    raise RuntimeError("Missing datasets.register_feature")
            elif dep == "local_cache":
                import fsspec
                from datasets.filesystems import is_remote_filesystem

                if is_remote_filesystem(fsspec.filesystem("file")):
                    raise RuntimeError("Local fsspec cache reported as remote")
            else:
                importlib.import_module(dep)
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(f"Coverage requirement {dep} failed: {exc}") from exc


if __name__ == "__main__":
    path, platform, device, ranks, report = sys.argv[1:]
    spec = json.loads(Path(path).read_text())["specs"][device]
    if (spec["platform"], spec["ranks"], spec["mode"]) != (platform, int(ranks), "coverage"):
        raise ValueError("Wrong coverage platform, topology or mode")
    for dep in spec["requires"]:
        try:
            check([dep])
        except Exception:
            Path(report).write_text(json.dumps(dict(requirement=dep, status="failed")))
            raise
    Path(report).write_text(json.dumps(dict(status="passed", requirements=spec["requires"])))
