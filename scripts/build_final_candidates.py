# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Build final Top/Bottom 1% candidates and B nine-quantile mean alpha."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ashare_nn.model.selective_artifacts import atomic_json, atomic_parquet, file_sha256
from ashare_nn.portfolio.final_strategy import (
    NINE_QUANTILE_MEAN_WEIGHTS,
    B_nine_quantile_mean,
)
from ashare_nn.research.survivor_universe import optional_survivor_policy

RAW_QUANTILES = tuple(f"q{level}_alpha_raw" for level in range(10, 100, 10))


def stable_rank_percentile(frame: pd.DataFrame) -> pd.Series:
    """Return deterministic descending percentiles with security-id tie breaks."""

    if frame["security_id"].duplicated().any():
        raise ValueError("security_id must be unique within a signal month")
    score = pd.to_numeric(frame["rank_score"], errors="coerce")
    if score.isna().any() or not np.isfinite(score.to_numpy()).all():
        raise ValueError("rank_score must be finite")
    rows = len(frame)
    ordered = (
        frame.reset_index(drop=True)
        .assign(_position=np.arange(rows))
        .sort_values(
            ["rank_score", "security_id"],
            ascending=[False, True],
            kind="stable",
        )
    )
    ordinal = np.empty(rows, dtype=np.int64)
    ordinal[ordered["_position"].to_numpy()] = np.arange(1, rows + 1)
    percentile = 1.0 - (ordinal - 1) / max(rows - 1, 1)
    return pd.Series(percentile, index=frame.index, name="rank_percentile")


def run(config_path: Path, *, overwrite: bool = False) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["strategy"]["status"] != "user_confirmed_final":
        raise ValueError("candidate builder requires the final strategy config")
    if config["selection"]["long_rank_gate"] != 0.99:
        raise ValueError("final long gate must be 0.99")
    if config["selection"]["short_rank_gate"] != 0.01:
        raise ValueError("final short gate must be 0.01")
    source_root = Path(config["phase7"]["output_root"])
    output_root = Path(config["phase10"]["output_root"])
    survivor = optional_survivor_policy(config_path)
    rows: list[dict[str, object]] = []
    for source in sorted(
        source_root.glob("months/signal_month=*/raw_predictions.parquet")
    ):
        month = source.parent.name.split("=", 1)[-1]
        destination = (
            output_root / "months" / f"signal_month={month}" / "candidates.parquet"
        )
        if destination.exists() and not overwrite:
            rows.append(
                {
                    "month": month,
                    "status": "existing",
                    "candidate_sha256": file_sha256(destination),
                }
            )
            continue
        frame = pd.read_parquet(
            source,
            columns=[
                "security_id",
                "ts_code",
                "month",
                "month_end",
                "rank_score",
                *RAW_QUANTILES,
            ],
        )
        if survivor is not None:
            survivor.assert_only_survivors(frame, context=f"final_candidates_{month}")
        frame["rank_percentile"] = stable_rank_percentile(frame)
        frame["long_candidate"] = frame["rank_percentile"].ge(0.99)
        frame["short_candidate"] = frame["rank_percentile"].le(0.01)
        selected = frame.loc[frame["long_candidate"] | frame["short_candidate"]].copy()
        raw = selected[list(RAW_QUANTILES)].apply(pd.to_numeric, errors="coerce")
        if raw.isna().any().any() or not np.isfinite(raw.to_numpy()).all():
            raise RuntimeError(f"{month} has invalid q10-q90 outputs")
        selected["expected_alpha"] = [
            B_nine_quantile_mean(values) for values in raw.to_numpy(np.float64)
        ]
        selected = selected[
            [
                "ts_code",
                "month",
                "month_end",
                "rank_score",
                "rank_percentile",
                "long_candidate",
                "short_candidate",
                "expected_alpha",
            ]
        ].sort_values("ts_code", kind="stable")
        atomic_parquet(selected, destination)
        success = {
            "status": "complete",
            "month": month,
            "source_prediction_sha256": file_sha256(source),
            "candidate_sha256": file_sha256(destination),
            "candidate_alpha_model": "B_nine_quantile_distribution_mean",
            "quantile_crossing_repair": "pava_equal_weight",
            "distribution_mean_weights": NINE_QUANTILE_MEAN_WEIGHTS.tolist(),
            "rows": len(selected),
            "long_candidates": int(selected["long_candidate"].sum()),
            "short_candidates": int(selected["short_candidate"].sum()),
        }
        atomic_json(success, destination.parent / "_SUCCESS.json")
        rows.append({"month": month, **success})
    expected = list(map(str, pd.period_range("2018-01", "2025-12", freq="M")))
    months = [str(row["month"]) for row in rows]
    if months != expected:
        raise RuntimeError("candidate months are not exactly 2018-01 through 2025-12")
    manifest = {
        "status": "complete",
        "months": len(rows),
        "candidate_alpha_model": "B_nine_quantile_distribution_mean",
        "long_rank_gate": 0.99,
        "short_rank_gate": 0.01,
        "source_root": str(source_root),
        "output_root": str(output_root),
        "month_records": rows,
    }
    atomic_json(manifest, output_root / "_SUCCESS.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("config/final_strategy.yaml")
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.config, overwrite=args.overwrite), ensure_ascii=False, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
