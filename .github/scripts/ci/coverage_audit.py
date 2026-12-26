# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Project coverage.py reports onto the tracked product inventory for offline review."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml
from product_coverage import CONFIG, ROOT, git, inventory, read_report, write_report


def audit(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Original coverage.py JSON")
    parser.add_argument(
        "--source-revision", required=True, help="Git revision producing the baseline"
    )
    parser.add_argument(
        "--supplement", type=Path, help="Optional local test JSON for an offline projection only"
    )
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args(argv)
    scope, meta = inventory()
    revision = git("rev-parse", "--verify", "--end-of-options", args.source_revision + "^{commit}")
    config = yaml.safe_load(CONFIG.read_text())
    if git(
        "diff",
        "--name-only",
        revision,
        "--",
        CONFIG.relative_to(ROOT).as_posix(),
        *config["core"],
        *config["tools"],
    ):
        raise ValueError("Tracked product source or coverage policy differs from baseline revision")
    hits = {}
    meta.update(mode="offline-projection", baseline_revision=revision)
    for key, path in [("baseline", args.baseline), ("supplement", args.supplement)]:
        if path:
            hits[key], meta[key] = read_report(path, scope, meta["coverage_version"])
    args.out.mkdir(parents=True)
    if args.supplement:
        added = defaultdict(list)
        for name, line in sorted(hits["supplement"] - hits["baseline"]):
            added[name].append(line)
        (args.out / "additional-lines.json").write_text(json.dumps(added, indent=2) + "\n")
    write_report(args.out, scope, hits, meta)


if __name__ == "__main__":
    audit()
