# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run supplemental tests with an offline, process-local dependency overlay."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager

ALLOWED = {
    "datasets",
    "diffusers",
    "typing-inspect",
    "mypy-extensions",
    "draccus",
    "peft",
    "mergedeep",
    "pyyaml-include",
    "toml",
    "pyarrow",
    "fsspec",
    "s3fs",
    "dill",
    "multiprocess",
    "xxhash",
    "av",
}


def validate(lock):
    names = {}
    for line in lock.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(
            r"([a-z0-9-]+)==[0-9][a-zA-Z0-9.+-]*(?: --hash=sha256:[0-9a-f]{64})+", line
        )
        if not match or match[1] not in ALLOWED or match[1] in names:
            raise ValueError("Invalid overlay entry (use an approved, pinned, hashed wheel)")
        names[match[1]] = line.split("==")[1].split()[0]
    if not names:
        raise ValueError("Empty overlay lock")
    return names


def pip_problems(env):
    check = subprocess.run(
        [sys.executable, "-m", "pip", "--isolated", "check"],
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )
    if check.returncode == 0:
        return set()
    if check.returncode != 1 or not check.stdout.strip() or check.stderr.strip():
        raise RuntimeError(f"pip check failed: {check.stderr}")
    return set(check.stdout.strip().splitlines())


def check_delta(before, after, packages):
    # Match the requiring distribution as well as its dependencies.
    rejected = after - before
    for issue in after:
        # An extra such as coverage[toml] belongs to coverage. It does not
        # identify a conflict with the separate toml distribution.
        normalized = re.sub(r"(?<=[a-z0-9])\[[^\]]*\]", "", issue.lower().replace("_", "-"))
        if any(
            re.search(rf"(?<![a-z0-9-]){re.escape(pkg)}(?![a-z0-9-])", normalized)
            for pkg in packages
        ):
            rejected.add(issue)
    if rejected:
        raise RuntimeError(f"Incompatible overlay: {sorted(rejected)}")
    return sorted(after)


@contextmanager
def overlay(wheelhouse, lock, base):
    pins = validate(lock)
    if not wheelhouse.is_dir():
        raise ValueError("Missing wheel directory")
    with tempfile.TemporaryDirectory(prefix="unit-extra-") as directory:
        env = {**base, "PYTHONNOUSERSITE": "1", "PIP_CONFIG_FILE": os.devnull}
        # GCU startup patches import torch and log device initialization to stderr.
        # Only suppress them for package inspection/install, never in pytest.
        inspection = env.copy()
        if lock.name == "enflame-cp312.lock":
            inspection.update(ENFLAME_ENABLE_PATCHES="0", ENFLAME_ENABLE_AUTO_MIGRATION="0")
        before = pip_problems(inspection)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "--isolated",
                "install",
                "--no-index",
                "--find-links",
                str(wheelhouse.resolve()),
                "--target",
                directory,
                "--no-deps",
                "--no-cache-dir",
                "--require-hashes",
                "--only-binary=:all:",
                "-r",
                str(lock.resolve()),
            ],
            check=True,
            env=inspection,
        )
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [directory, env.get("PYTHONPATH")]))
        inspection["PYTHONPATH"] = env["PYTHONPATH"]
        versions = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import importlib.metadata as m,json,sys;"
                "print(json.dumps({p:m.version(p) for p in sys.argv[1:]}))",
                *pins,
            ],
            env=inspection,
            text=True,
        )
        if json.loads(versions) != pins:
            raise RuntimeError("Active distributions differ from the pinned overlay")
        remaining = check_delta(before, pip_problems(inspection), pins)
        yield (
            env,
            dict(
                pins=pins,
                lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
                preexisting_conflicts=remaining,
            ),
        )
