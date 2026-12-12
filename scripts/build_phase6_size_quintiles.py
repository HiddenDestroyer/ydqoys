# free signals: https://194-242-56-10.sslip.io/m/gh
"""Build strict-v5 Phase 6 point-in-time free-float size quintiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ashare_nn.model.selective_losses import SelectiveLossSettings
from ashare_nn.model.size_balancing import build_size_quintile_panel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/final_strategy.yaml"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    settings = SelectiveLossSettings.from_yaml(args.config)
    payload = build_size_quintile_panel(settings, overwrite=args.overwrite)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
