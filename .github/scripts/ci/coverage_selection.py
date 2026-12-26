# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve the optional product suites before importing any hardware packages."""

import re

import yaml
from flagcicd_contract import UniqueLoader, fingerprint, safe_path

BASE = "tests/coverage_suites/"
POLICY = ".flagcicd/coverage_suites.yaml"
FUNCTIONS = {"ppu_resume.py", "ppu_eval.py", "ppu_gradient_sync.py"}


def _names(values):
    return (
        isinstance(values, list)
        and bool(values)
        and all(isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9_.-]+", v) for v in values)
        and len(set(values)) == len(values)
    )


def registry(root):
    config = yaml.load((root / POLICY).read_text(), Loader=UniqueLoader)
    if config["version"] != 1 or set(config) != {"version", "pilots", "suites"}:
        raise ValueError("Unsupported coverage policy")
    registered = {}
    for name, group in config["suites"].items():
        if (
            not isinstance(group.get("paths"), list)
            or not group["paths"]
            or not _names(group.get("requires"))
            or ("platforms" in group and not _names(group["platforms"]))
            or (
                "world_size" in group
                and (type(group["world_size"]) is not int or group["world_size"] < 1)
            )
            or set(group) - {"paths", "requires", "platforms", "world_size"}
        ):
            raise ValueError(f"Invalid suite: {name}")
        for path in group["paths"]:
            if not safe_path(path) or path.split("/")[0] not in {
                "unit",
                "integration",
                "functional",
            }:
                raise ValueError(f"Unsafe coverage path: {path}")
            directory = root / BASE / path
            if directory.resolve() != directory or not directory.is_dir():
                raise ValueError(f"Missing or aliased coverage directory: {path}")
            found = []
            for file in sorted(directory.rglob("*.py")):
                rel = file.relative_to(root).as_posix()
                if path.startswith("functional/"):
                    if file.name not in FUNCTIONS:
                        raise ValueError(f"Unknown functional adapter: {rel}")
                elif not (file.name.startswith("test_") or file.name.endswith("_test.py")):
                    continue
                if (
                    not safe_path(rel)
                    or not re.fullmatch(r"tests/coverage_suites/[A-Za-z0-9_./-]+\.py", rel)
                    or rel in registered
                    or file.resolve() != file
                ):
                    raise ValueError(f"Duplicate or unsafe coverage file: {rel}")
                registered[rel] = name
                found.append(rel)
            if not found:
                raise ValueError(f"Empty coverage suite: {path}")
    for platform, pilot in config["pilots"].items():
        if not (
            _names(pilot.get("devices"))
            and _names(pilot.get("profiles"))
            and _names(pilot.get("base"))
            and ("validation" not in pilot or _names(pilot["validation"]))
            and (pilot.get("extended") == [] or _names(pilot.get("extended")))
        ):
            raise ValueError(f"Invalid coverage pilot: {platform}")
        groups = pilot["base"] + pilot.get("validation", []) + pilot["extended"]
        if (
            set(pilot) - {"validation"} != {"devices", "profiles", "base", "extended"}
            or len(set(groups)) != len(groups)
            or not set(groups) <= set(config["suites"])
            or not set(pilot["profiles"]) <= {"pr", "branch", "nightly", "requested"}
        ):
            raise ValueError(f"Invalid coverage pilot: {platform}")
    return config, registered


def select(root, platform, device, ranks, profile, environment):
    if environment not in {"base", "extended"}:
        raise ValueError("Unknown environment")
    config, files = registry(root)
    pilot = config["pilots"].get(platform)
    if not pilot or device not in pilot["devices"] or profile not in pilot["profiles"]:
        return {}
    enabled = set(pilot["base"])
    if profile in {"branch", "requested", "nightly"}:
        enabled.update(pilot.get("validation", []))
    if environment == "extended":
        enabled.update(pilot["extended"])
    selected = {}
    for path, name in sorted(files.items()):
        if name not in enabled:
            continue
        group = config["suites"][name]
        if platform not in group.get("platforms", [platform]):
            continue
        if group.get("world_size", ranks) != ranks:
            raise ValueError(f"Incorrect world size for {name}")
        kind = path[len(BASE) :].split("/")[0]
        if profile in {"pr", "branch"} and kind != "unit":
            continue
        selected.setdefault(kind, []).append(path)
    return selected


def selection(root, base, kind, profile, environment):
    if kind not in {"unit", "integration"}:
        raise ValueError("Expected a pytest suite")
    platform, device, ranks = base["platform"], base["device"], base["ranks"]
    groups = select(root, platform, device, ranks, profile, environment)
    paths = groups.get(kind)
    if not paths:
        raise ValueError("Coverage suite is disabled")
    config, files = registry(root)
    required = sorted({dep for path in paths for dep in config["suites"][files[path]]["requires"]})
    spec = dict(
        plan_hash=base["plan_hash"],
        source_sha=base["source_sha"],
        platform=platform,
        device=device,
        ranks=ranks,
        kind="unit",
        mode="coverage",
        id=f"unit:{device}:coverage:{kind}",
        suite=kind,
        profile=profile,
        environment=environment,
        requires=required,
        targets={device: paths},
        expected_files=paths,
        allowed_files=paths,
        command_targets=paths,
        deselect=[],
        policy=fingerprint(config),
    )
    return dict(
        plan_hash=spec["plan_hash"],
        source_sha=spec["source_sha"],
        mode="coverage",
        targets=spec["targets"],
        specs={device: spec},
    )
