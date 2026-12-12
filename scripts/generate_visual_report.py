# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Generate the final five-chart English visual report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ashare_nn.reporting.visual_report import generate_visual_report

DEFAULT_DATA_ROOT = Path("reports/data")
DEFAULT_IMAGE_ROOT = Path("reports/imagines")
DEFAULT_SUMMARY_PATH = Path("reports/visual_report_summary.md")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    args = parser.parse_args()
    result = generate_visual_report(args.data_root, args.image_root, args.summary_path)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
