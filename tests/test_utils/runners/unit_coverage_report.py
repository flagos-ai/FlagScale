# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Report merged coverage without consuming rank evidence for Product Unit validation."""

import argparse
from pathlib import Path

import coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    directory = args.config.parent
    report = coverage.Coverage(config_file=str(args.config), data_suffix=False)
    report.load()
    # Newer coverage CLI reporting commands auto-combine again and can delete
    # the shards kept by the runner. Report directly from the merged data instead.
    report.json_report(outfile=str(directory / "coverage.json"))


if __name__ == "__main__":
    main()
