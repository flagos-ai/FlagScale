# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish fixed-scope line reports for verified Product Unit stages."""

import json
from datetime import datetime, timezone

from product_coverage import summarize


def line_report(scope, hits, version, excluded=None):
    files = {}
    total = {"covered_lines": 0, "num_statements": 0, "missing_lines": 0, "excluded_lines": 0}
    by_file = {}
    for path, line in hits:
        if path not in scope or line not in scope[path]:
            raise ValueError(f"Unrecognized product hit {path}:{line}")
        by_file.setdefault(path, set()).add(line)

    def percentages(row):
        n = row["num_statements"]
        pct = 100 * row["covered_lines"] / n if n else 100
        return dict(row, percent_covered=pct, percent_covered_display=f"{pct:.2f}")

    for path, statements in sorted(scope.items()):
        covered = by_file.get(path, set())
        exclusions = (excluded or {}).get(path, [])
        missing = statements - covered
        row = dict(
            covered_lines=len(covered),
            num_statements=len(statements),
            missing_lines=len(missing),
            excluded_lines=len(exclusions),
        )
        for key in total:
            total[key] += row[key]
        files[path] = dict(
            executed_lines=sorted(covered),
            missing_lines=sorted(missing),
            excluded_lines=exclusions,
            summary=percentages(row),
        )
    return dict(
        meta=dict(
            format=3,
            version=version,
            timestamp=datetime.now(timezone.utc).isoformat(),
            branch_coverage=False,
            show_contexts=False,
        ),
        files=files,
        totals=percentages(total),
    )


def publish(directory, scope, units, metadata):
    """Publish Unit evidence only. Preserve the summary schema for existing readers."""
    if not units or not all(units.values()):
        raise ValueError("Missing product evidence")
    if (directory / "coverage-combined.json").exists():
        raise ValueError("Refusing a stale combined report")
    report = line_report(
        scope,
        set().union(*units.values()),
        metadata.get("coverage_version"),
        metadata.get("excluded"),
    )
    summary = summarize(scope, units)
    result = {
        "metadata": metadata,
        "combined": None,
        "unit": {name: summary[name] for name in ("product", "core", "tools")},
    }
    (directory / "coverage-unit.json").write_text(json.dumps(report, sort_keys=True) + "\n")
    (directory / "coverage-summary.json").write_text(json.dumps(result, indent=2) + "\n")
