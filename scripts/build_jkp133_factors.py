# free signals: https://194-242-56-10.sslip.io/m/gh
"""Build the JKP133 factor layers from normalized real data."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from ashare_nn.data.prepare_jkp133 import JKP133Settings
from ashare_nn.factors.pipeline import JKP133FactorPipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/final_strategy.yaml"),
    )
    parser.add_argument(
        "--phases",
        default=(
            "reports,accounting,local_returns,monthly_market,daily_rolling,derived,final"
        ),
        help=(
            "Comma-separated phases: reports,accounting,local_returns,"
            "monthly_market,daily_rolling,derived,final"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild generated factor outputs while preserving raw data.",
    )
    args = parser.parse_args()
    settings = JKP133Settings.from_yaml(args.config)
    if args.overwrite:
        settings = replace(settings, overwrite=True)
    pipeline = JKP133FactorPipeline(settings)
    methods = {
        "reports": pipeline.build_first_public_reports,
        "accounting": pipeline.build_accounting_factors,
        "local_returns": pipeline.build_local_factor_returns,
        "monthly_market": pipeline.build_monthly_market_factors,
        "daily_rolling": pipeline.build_daily_rolling_factors,
        "derived": pipeline.build_derived_factors,
        "final": pipeline.build_final_panel,
    }
    requested = [item.strip() for item in args.phases.split(",") if item.strip()]
    unknown = set(requested) - set(methods)
    if unknown:
        parser.error(f"unknown phases: {sorted(unknown)}")
    for phase in requested:
        print(f"[jkp133] starting factor phase {phase}", flush=True)
        print(json.dumps(methods[phase](), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
