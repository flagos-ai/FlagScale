# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Report merged coverage without consuming rank evidence for Product Unit validation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".github/scripts/ci"))
from product_coverage import product_analyzer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    directory = args.config.parent
    report = product_analyzer(config_file=str(args.config), data_suffix=False)
    report.load()
    # Newer coverage CLI reporting commands auto-combine again and can delete
    # the shards kept by the runner. Report directly from the merged data instead.
    report.json_report(outfile=str(directory / "coverage.json"))


if __name__ == "__main__":
    main()
