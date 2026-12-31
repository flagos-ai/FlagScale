# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Audit coverage.py JSON against tracked product statements, including absent files.

Shared inventory for official Unit and diagnostic coverage reports.
"""

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / ".flagcicd/coverage_scope.yaml"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def product_analyzer(**kwargs):
    """Use the same statement exclusions for inventory, ranks and merged Unit data."""
    import coverage

    analyzer = coverage.Coverage(**kwargs)
    # Match the repository's coverage 7.6.10 policy. Newer versions also
    # exclude TYPE_CHECKING blocks and ellipses without an explicit pragma.
    analyzer.set_option(
        "report:exclude_lines", [r"#\s*(pragma|PRAGMA)[:\s]?\s*(no|NO)\s*(cover|COVER)"]
    )
    return analyzer


def inventory():
    import coverage
    import yaml

    config = yaml.safe_load(CONFIG.read_text())
    if config["primary_metric"] != "product" or config["product"] != ["core", "tools"]:
        raise ValueError("Product coverage requires core and tools")
    paths = {}
    for group in config["product"]:
        files = git("ls-files", "-z", "--", *config[group]).strip("\0").split("\0")
        for name in files:
            if not name.endswith(".py") or name in paths or (ROOT / name).is_symlink():
                raise ValueError(f"Invalid or overlapping product file: {name}")
            if not (
                name.startswith("tools/")
                if group == "tools"
                else name == "run.py" or name.startswith("flagscale/")
            ):
                raise ValueError(f"Unexpected product group for {name}")
            paths[name] = group
    analyzer = product_analyzer(config_file=False, data_file=None)
    analyzer.load()
    scope = {}
    excluded = {}
    digest = hashlib.sha256(CONFIG.read_bytes())
    for path in paths:
        file = ROOT / path
        digest.update(path.encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest())
        _, statements, exclusions, _, _ = analyzer.analysis2(str(file))
        scope[path] = set(statements)
        if exclusions:
            excluded[path] = sorted(exclusions)
    return scope, {
        "scope_version": config["version"],
        "excluded": excluded,
        "coverage_version": coverage.__version__,
        "product_digest": digest.hexdigest(),
        "commit": git("rev-parse", "HEAD"),
    }


def project(scope, files):
    """Reject stale statement maps instead of silently dropping unmatched lines."""
    result = set()
    for name, record in files.items():
        if Path(name).is_absolute() or Path(name).as_posix() != name or ".." in Path(name).parts:
            raise ValueError(f"Expected repository-relative filename: {name}")
        if name not in scope:
            if name.startswith(("flagscale/", "tools/")) or name == "run.py":
                raise ValueError(f"Untracked product source: {name}")
            continue
        # Trace events can include docstrings and line zero for empty modules.
        covered = set(record["executed_lines"]) & scope[name]
        missing = set(record["missing_lines"])
        totals = record["summary"]
        if (
            covered & missing
            or covered | missing != scope[name]
            or totals["covered_lines"] != len(covered)
            or totals["num_statements"] != len(scope[name])
        ):
            raise ValueError(f"Statements differ from checkout: {name}")
        result.update((name, line) for line in covered)
    return result


def rank_stats(hits, kind, ranks=2):
    """Require one non-empty fragment per planned worker, including eight-rank jobs."""
    if type(ranks) is not int or ranks < 1:
        raise ValueError("Invalid rank count")
    expected = {f"{kind}-{i}" for i in range(ranks)}
    actual = {k for k in hits if k.startswith(f"{kind}-")}
    if actual != expected:
        raise ValueError(f"Unexpected or missing workers: {sorted(actual ^ expected)}")
    pair = []
    for i in range(ranks):
        key = f"{kind}-{i}"
        if not hits[key]:
            raise ValueError(f"No product coverage for {key}")
        pair.append(hits[key])
    if ranks != 2:
        return {
            "workers": [len(x) for x in pair],
            "shared": len(set.intersection(*pair)),
            "union": len(set.union(*pair)),
        }
    left, right = pair
    return {
        "rank0_only": len(left - right),
        "rank1_only": len(right - left),
        "shared": len(left & right),
        "union": len(left | right),
    }


def summarize(scope, hits):
    all_hits = set().union(*hits.values())
    groups = defaultdict(set)
    covered = defaultdict(set)
    for name, line in all_hits:
        covered[name].add(line)
    for name, lines in scope.items():
        group = "tools" if name.startswith("tools/") else "core"
        module = "/".join(name.split("/")[:2]) if name.count("/") >= 2 else name
        for key in (group, "extended", module):
            groups[key].update((name, line) for line in lines)
    unique = {
        key: lines - set().union(*(v for k, v in hits.items() if k != key))
        for key, lines in hits.items()
    }

    def stats(group):
        size = len(group)
        count = len(group & all_hits)
        return {
            "statements": size,
            "covered": count,
            "percent": round(count * 100 / size, 6) if size else None,
            "by_source": {k: len(v & group) for k, v in hits.items()},
            "unique": {k: len(v & group) for k, v in unique.items()},
        }

    result = {name: stats(groups.pop(name, set())) for name in ("core", "tools", "extended")}
    result["product"] = result["extended"]  # Legacy consumers still use extended.
    result["modules"] = {k: stats(v) for k, v in sorted(groups.items())}
    result["missing"] = {
        k: sorted(lines - covered[k]) for k, lines in scope.items() if lines - covered[k]
    }
    return result


def read_report(path, scope, version):
    raw = path.read_bytes()
    doc = json.loads(raw)
    if doc["meta"]["branch_coverage"] or doc["meta"]["version"] != version:
        raise ValueError(f"{path}: expected line coverage.py {version}")
    hits = project(scope, doc["files"])
    if not hits:
        raise ValueError(f"{path}: no product evidence")
    absent = sorted(set(scope) - set(doc["files"]))
    return hits, {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "timestamp": doc["meta"]["timestamp"],
        "original_totals": doc["totals"],
        "absent_files": absent,
        "absent_statements": sum(len(scope[p]) for p in absent),
    }


def write_report(directory, scope, hits, metadata):
    result = summarize(scope, hits)
    missing = result.pop("missing")
    result["metadata"] = metadata

    def save(name, value):
        (directory / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

    save("missing.json", missing)
    save("summary.json", result)
    print(json.dumps(result["product"], indent=2))
