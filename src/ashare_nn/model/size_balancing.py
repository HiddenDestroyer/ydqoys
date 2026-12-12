"""Strict-v5 Phase 6 point-in-time size quintiles and observation weights."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_nn.model.selective_losses import SelectiveLossSettings


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def assign_size_quintiles(
    frame: pd.DataFrame,
    *,
    market_cap_column: str = "free_float_market_equity_cny",
    groups: int = 5,
) -> pd.Series:
    """Assign deterministic equal-count PIT size bins Q1..Q5 within one month."""

    required = {"security_id", market_cap_column}
    if not required.issubset(frame):
        raise ValueError(f"size quintiles require columns {sorted(required)}")
    if len(frame) < groups:
        raise ValueError("a month needs at least one stock in every size group")
    market_cap = pd.to_numeric(frame[market_cap_column], errors="coerce")
    if (
        market_cap.isna().any()
        or not np.isfinite(market_cap).all()
        or not market_cap.gt(0).all()
    ):
        raise ValueError("historical free-float market cap must be finite and positive")
    if frame["security_id"].isna().any() or frame["security_id"].duplicated().any():
        raise ValueError("security_id must be nonmissing and unique within each month")
    ordered = (
        frame.assign(_market_cap=market_cap)
        .sort_values(["_market_cap", "security_id"], kind="stable")
        .index
    )
    bins = np.floor(np.arange(len(frame)) * groups / len(frame)).astype(int) + 1
    result = pd.Series(index=frame.index, dtype="Int8")
    result.loc[ordered] = bins
    return result


def month_size_balanced_weights(
    months: np.ndarray,
    size_quintile: np.ndarray,
    *,
    groups: int = 5,
    expected_months: int | None = None,
) -> np.ndarray:
    """Return exact ``1/(M*5*N_month,bin)`` observation weights."""

    month_values = np.asarray(months)
    bin_values = np.asarray(size_quintile)
    if month_values.ndim != 1 or bin_values.ndim != 1:
        raise ValueError("months and size_quintile must be vectors")
    if len(month_values) == 0 or len(month_values) != len(bin_values):
        raise ValueError("months and size_quintile must be nonempty and equally sized")
    unique_months = np.unique(month_values)
    if expected_months is not None and len(unique_months) != expected_months:
        raise ValueError(
            f"expected {expected_months} training months, got {len(unique_months)}"
        )
    expected_bins = set(range(1, groups + 1))
    weights = np.zeros(len(month_values), dtype=np.float64)
    for month in unique_months:
        month_mask = month_values == month
        observed_bins = set(np.unique(bin_values[month_mask]).tolist())
        if observed_bins != expected_bins:
            raise ValueError(
                f"{month} size bins {sorted(observed_bins)} do not match "
                f"{sorted(expected_bins)}"
            )
        for size_bin in range(1, groups + 1):
            selected = month_mask & (bin_values == size_bin)
            weights[selected] = 1.0 / (
                len(unique_months) * groups * int(selected.sum())
            )
    if not np.isclose(weights.sum(), 1.0):
        raise AssertionError("month-size weights do not sum to one")
    return weights.astype(np.float32)


def build_size_quintile_panel(
    settings: SelectiveLossSettings,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    """Build PIT size quintiles for every final-eligible Phase 2 observation."""

    output_root = settings.processed_root / "panels" / "phase6_size_quintiles"
    success = output_root / "_SUCCESS.json"
    if success.exists() and not overwrite:
        payload = json.loads(success.read_text(encoding="utf-8"))
        if payload.get("config_hash") != settings.config_hash:
            raise RuntimeError(
                f"stale Phase 6 artifact at {success}; rerun with --overwrite"
            )
        if payload.get("status") != "complete":
            raise RuntimeError(
                f"incomplete Phase 6 artifact at {success}; rerun with --overwrite"
            )
        return payload
    summaries: list[dict[str, object]] = []
    ranked_root = settings.processed_root / "factors" / "jkp133_ranked"
    base_root = settings.processed_root / "market" / "monthly_base"
    for ranked_path in sorted(ranked_root.glob("year=*/data.parquet")):
        year = int(ranked_path.parent.name.split("=", 1)[1])
        ranked = pd.read_parquet(
            ranked_path,
            columns=[
                "security_id",
                "ts_code",
                "month",
                "month_end",
                "is_eligible",
            ],
        )
        ranked = ranked.loc[ranked["is_eligible"].fillna(False)].drop(
            columns="is_eligible"
        )
        base = pd.read_parquet(
            base_root / f"year={year}" / "data.parquet",
            columns=[
                "security_id",
                "ts_code",
                "month",
                "free_float_market_equity_cny",
            ],
        )
        result = ranked.merge(
            base,
            on=["security_id", "ts_code", "month"],
            how="left",
            validate="one_to_one",
        )
        result["size_quintile"] = pd.Series(pd.NA, index=result.index, dtype="Int8")
        for _, current in result.groupby("month", sort=True, observed=True):
            result.loc[current.index, "size_quintile"] = assign_size_quintiles(
                current,
                groups=settings.size_groups,
            )
        output = output_root / f"year={year}" / "data.parquet"
        _atomic_parquet(result, output)
        summaries.append(
            {
                "year": year,
                "rows": len(result),
                "months": int(result["month"].nunique()),
                "missing_market_cap": int(
                    result["free_float_market_equity_cny"].isna().sum()
                ),
                "missing_size_quintile": int(result["size_quintile"].isna().sum()),
            }
        )
    payload: dict[str, object] = {
        "status": "complete",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config_hash": settings.config_hash,
        "size_metric": "historical_free_float_market_equity_cny",
        "size_bin_scope": "final_eligible_prediction_pool_each_month",
        "size_groups": settings.size_groups,
        "tie_breaker": "security_id ascending",
        "years": summaries,
        "row_count": int(sum(int(item["rows"]) for item in summaries)),
        "month_count": int(sum(int(item["months"]) for item in summaries)),
        "missing_market_cap": int(
            sum(int(item["missing_market_cap"]) for item in summaries)
        ),
        "missing_size_quintile": int(
            sum(int(item["missing_size_quintile"]) for item in summaries)
        ),
    }
    _atomic_json(payload, success)
    return payload
