"""Build the strict-v5 Phase 3 market proxy, historical beta and alpha labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ashare_nn.panels.phase3_labels import (
    Phase3LabelSettings,
    build_broad_market_proxy,
    build_historical_beta_panel,
    build_phase3_alpha_labels,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/final_strategy.yaml"),
    )
    parser.add_argument(
        "--phases",
        default="market,beta,labels",
        help="Comma-separated phases: market,beta,labels",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing Phase 3 outputs.",
    )
    args = parser.parse_args()
    settings = Phase3LabelSettings.from_yaml(args.config)
    methods = {
        "market": build_broad_market_proxy,
        "beta": build_historical_beta_panel,
        "labels": build_phase3_alpha_labels,
    }
    requested = [item.strip() for item in args.phases.split(",") if item.strip()]
    unknown = set(requested) - set(methods)
    if unknown:
        parser.error(f"unknown phases: {sorted(unknown)}")
    for phase in requested:
        print(f"[phase3] starting {phase}", flush=True)
        payload = methods[phase](settings, overwrite=args.overwrite)
        print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
