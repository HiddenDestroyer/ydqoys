# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Command-line entry point for checkpointed JKP133 data preparation."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from ashare_nn.data.prepare_jkp133 import JKP133Preparer, JKP133Settings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/final_strategy.yaml"),
    )
    parser.add_argument(
        "--phases",
        default="metadata,reference,daily,financials,monthly",
        help="Comma-separated phases: metadata,reference,daily,financials,monthly",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild generated phase outputs while preserving raw data.",
    )
    args = parser.parse_args()
    settings = JKP133Settings.from_yaml(args.config)
    if args.overwrite:
        settings = replace(settings, overwrite=True)
    preparer = JKP133Preparer(settings)
    requested = [phase.strip() for phase in args.phases.split(",") if phase.strip()]
    allowed = {"metadata", "reference", "daily", "financials", "monthly"}
    unknown = set(requested) - allowed
    if unknown:
        parser.error(f"unknown phases: {sorted(unknown)}")
    phases: dict[str, object] = {}
    for phase in requested:
        print(f"[jkp133] starting {phase}", flush=True)
        result = getattr(preparer, f"prepare_{phase}")()
        phases[phase] = result
        print(json.dumps(result, ensure_ascii=False), flush=True)
    summary = preparer.write_build_summary(phases)
    print(summary.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
