"""Frozen-input implementation core for the final B-mean k-delta strategy.

The module intentionally contains only the data contract, PIT risk input build,
fixed-cost portfolio solve and performance calculations required by the final
strategy.  Parameter-search and alternative-optimizer code do not live here.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_nn.portfolio.equal_weight_anchored_optimizer import (
    equal_weight_base,
    minimum_variance_weights,
    optimize_anchored_weights,
)
from ashare_nn.portfolio.risk_model import PITRiskModel

NINE_QUANTILE_MEAN_WEIGHTS = np.asarray(
    [0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.15],
    dtype=np.float64,
)


@dataclass(frozen=True)
class MonthInput:
    """One signal month's immutable final-strategy inputs."""

    month: str
    codes: tuple[str, ...]
    long_mask: np.ndarray
    short_mask: np.ndarray
    alpha: np.ndarray
    realized_return: np.ndarray
    missing_realized: np.ndarray
    covariance: np.ndarray
    base: np.ndarray
    equal_weight_vol: float
    risk_method: str
    risk_input_hash: str
    candidate_hash: str
    risk_free_return: float


@dataclass
class PairRun:
    """Final solve result and its formal ledgers."""

    row: dict[str, object]
    monthly: pd.DataFrame
    allocations: pd.DataFrame


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pava_quantiles(values: np.ndarray) -> np.ndarray:
    """Return the equal-weight nondecreasing least-squares projection."""

    blocks: list[list[float | int]] = []
    for index, value in enumerate(np.asarray(values, dtype=np.float64)):
        blocks.append([float(value), 1, index, index + 1])
        while len(blocks) >= 2:
            left, right = blocks[-2], blocks[-1]
            if float(left[0]) / int(left[1]) <= float(right[0]) / int(right[1]):
                break
            blocks[-2:] = [
                [
                    float(left[0]) + float(right[0]),
                    int(left[1]) + int(right[1]),
                    int(left[2]),
                    int(right[3]),
                ]
            ]
    output = np.empty(len(values), dtype=np.float64)
    for total, weight, start, end in blocks:
        output[int(start) : int(end)] = float(total) / int(weight)
    return output


def B_nine_quantile_mean(values: np.ndarray) -> float:
    """Compute the final candidate alpha from one q10-q90 vector."""

    raw = np.asarray(values, dtype=np.float64)
    if raw.shape != (9,) or not np.isfinite(raw).all():
        raise ValueError("B nine-quantile mean requires nine finite values")
    return float(pava_quantiles(raw) @ NINE_QUANTILE_MEAN_WEIGHTS)


def cost_contract(config: dict[str, object]) -> dict[str, object]:
    """Return the frozen exogenous one-way cost used by the final strategy."""

    portfolio = config["portfolio"]
    rate = float(portfolio["linear_turnover_cost_rate"])
    if not np.isfinite(rate) or rate <= 0.0:
        raise ValueError("linear_turnover_cost_rate must be finite and positive")
    if portfolio["cost_rate_basis"] != "frozen_exogenous_one_way_all_in_cost":
        raise ValueError("final strategy cost basis changed")
    return {
        "linear_turnover_cost_rate": rate,
        "linear_turnover_cost_rate_bps": rate * 10_000.0,
        "cost_rate_basis": portfolio["cost_rate_basis"],
        "holding_cost": False,
        "round_trip_cost_deducted_upfront": False,
        "selected_by_backtest_performance": False,
    }


def _load_labels(root: Path) -> pd.DataFrame:
    frames = [
        pd.read_parquet(
            root / f"year={year}" / "data.parquet",
            columns=[
                "ts_code",
                "month",
                "executable_return",
                "execution_status",
                "risk_free_return_decimal",
            ],
        )
        for year in range(2018, 2026)
    ]
    labels = pd.concat(frames, ignore_index=True)
    labels["month"] = labels["month"].astype(str)
    return labels


def load_inputs(
    config: dict[str, object],
) -> tuple[list[MonthInput], dict[str, object]]:
    """Build all 96 PIT monthly inputs from final-only candidate files."""

    data = config["data"]
    frozen = config["frozen_inputs"]
    portfolio = config["portfolio"]
    phase10 = Path(frozen["phase10_root"])
    label_root = Path(frozen["label_root"])
    labels = _load_labels(label_root)
    label_files = sorted(label_root.glob("year=*/data.parquet"))
    risk_model = PITRiskModel(
        Path(data["processed_root"]),
        Path(data["raw_root"]),
        lookback_days=int(portfolio["covariance_lookback_exchange_days"]),
        minimum_observations=int(portfolio["covariance_minimum_observations"]),
        covariance_horizon_days=int(portfolio["covariance_horizon_exchange_days"]),
    )
    months: list[MonthInput] = []
    frozen_hashes: list[dict[str, object]] = []
    missing_rows: list[dict[str, str]] = []
    for path in sorted(phase10.glob("months/signal_month=*/candidates.parquet")):
        raw = pd.read_parquet(
            path,
            columns=[
                "ts_code",
                "month",
                "month_end",
                "rank_percentile",
                "long_candidate",
                "short_candidate",
                "expected_alpha",
            ],
        )
        if raw.empty or raw["ts_code"].duplicated().any():
            raise RuntimeError(f"invalid final candidates in {path}")
        if not (raw["long_candidate"] | raw["short_candidate"]).all():
            raise RuntimeError(f"{path} contains non-candidate rows")
        if (raw["long_candidate"] & raw["short_candidate"]).any():
            raise RuntimeError(f"{path} contains ambiguous candidate sides")
        if not raw.loc[raw["long_candidate"], "rank_percentile"].ge(0.99).all():
            raise RuntimeError(f"{path} long candidates are not Global Rank Top 1%")
        if not raw.loc[raw["short_candidate"], "rank_percentile"].le(0.01).all():
            raise RuntimeError(f"{path} short candidates are not Global Rank Bottom 1%")
        selected = raw.sort_values("ts_code", kind="stable").reset_index(drop=True)
        alpha = pd.to_numeric(selected["expected_alpha"], errors="coerce")
        if alpha.isna().any() or not np.isfinite(alpha.to_numpy()).all():
            raise RuntimeError(f"{path} has non-finite B nine-quantile means")
        month = str(selected["month"].iloc[0])
        if not selected["month"].astype(str).eq(month).all():
            raise RuntimeError(f"{path} mixes signal months")
        merged = selected.merge(
            labels.loc[labels["month"].eq(month)],
            on=["ts_code", "month"],
            how="left",
            validate="one_to_one",
        )
        realized = pd.to_numeric(merged["executable_return"], errors="coerce")
        missing = realized.isna().to_numpy(dtype=bool)
        for row in merged.loc[missing, ["ts_code", "execution_status"]].itertuples(
            index=False
        ):
            missing_rows.append(
                {
                    "month": month,
                    "ts_code": str(row.ts_code),
                    "execution_status": str(row.execution_status),
                }
            )
        realized_values = realized.fillna(0.0).to_numpy(dtype=np.float64)
        rf_values = pd.to_numeric(
            merged["risk_free_return_decimal"], errors="coerce"
        ).dropna()
        if rf_values.empty or not np.allclose(rf_values, rf_values.iloc[0], atol=1e-15):
            raise RuntimeError(f"{month} has non-unique risk-free return")
        codes = tuple(merged["ts_code"].astype(str))
        signal_date = pd.Timestamp(merged["month_end"].iloc[0])
        risk = risk_model.estimate_all_candidates(codes, signal_date)
        if risk.codes != codes:
            raise RuntimeError(f"{month} risk/candidate order differs")
        long_mask = merged["long_candidate"].to_numpy(dtype=bool)
        short_mask = merged["short_candidate"].to_numpy(dtype=bool)
        base = equal_weight_base(long_mask, short_mask)
        ew_vol = float(np.sqrt(max(base @ risk.covariance @ base, 0.0)))
        if ew_vol <= 0:
            raise RuntimeError(f"{month} equal-weight volatility is not positive")
        months.append(
            MonthInput(
                month=month,
                codes=codes,
                long_mask=long_mask,
                short_mask=short_mask,
                alpha=alpha.to_numpy(dtype=np.float64),
                realized_return=realized_values,
                missing_realized=missing,
                covariance=risk.covariance,
                base=base,
                equal_weight_vol=ew_vol,
                risk_method=risk.method,
                risk_input_hash=risk.input_sha256,
                candidate_hash=file_sha256(path),
                risk_free_return=float(rf_values.iloc[0]),
            )
        )
        frozen_hashes.append(
            {
                "month": month,
                "candidate_sha256": file_sha256(path),
                "risk_model_input_sha256": risk.input_sha256,
                "candidate_count": len(selected),
                "long_count": int(long_mask.sum()),
                "short_count": int(short_mask.sum()),
                "risk_method": risk.method,
            }
        )
    expected_months = list(map(str, pd.period_range("2018-01", "2025-12", freq="M")))
    if len(months) != 96 or [item.month for item in months] != expected_months:
        raise RuntimeError("final inputs are not exactly 2018-01 through 2025-12")
    count = int(sum(len(item.codes) for item in months))
    return months, {
        "months": 96,
        "candidate_stock_months": count,
        "missing_executable_return_count": len(missing_rows),
        "missing_executable_return_share": len(missing_rows) / count,
        "missing_executable_return_policy": "fill_zero_under_frozen_academic_contract",
        "missing_executable_returns": missing_rows,
        "frozen_monthly_hashes": frozen_hashes,
        "frozen_label_hashes": [
            {"path": str(path), "sha256": file_sha256(path)} for path in label_files
        ],
        "model_retraining_performed": False,
        "candidate_alpha_model": "B_nine_quantile_distribution_mean",
    }


def k_floor(months: list[MonthInput], delta: float) -> tuple[float, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for item in months:
        result = minimum_variance_weights(
            item.covariance,
            item.long_mask,
            item.short_mask,
            delta=delta,
        )
        ratio = result.optimizer_volatility / item.equal_weight_vol
        rows.append(
            {
                "delta": delta,
                "month": item.month,
                "minimum_exante_vol": result.optimizer_volatility,
                "equal_weight_exante_vol": item.equal_weight_vol,
                "minimum_risk_ratio": ratio,
                "solver_status": result.status,
                "max_constraint_violation": result.max_constraint_violation,
            }
        )
    frame = pd.DataFrame(rows)
    floor = float(frame["minimum_risk_ratio"].max())
    if delta == 0.0:
        floor = 1.0
    return min(max(floor, 0.0), 1.0), frame


def _calendar_returns(monthly: pd.DataFrame) -> pd.Series:
    return (
        monthly.assign(year=monthly["month"].str[:4])
        .groupby("year")["net_return"]
        .apply(lambda values: float((1.0 + values.astype(float)).prod() - 1.0))
    )


def metrics(monthly: pd.DataFrame) -> dict[str, object]:
    net = monthly["net_return"].astype(float)
    excess = monthly["excess_return"].astype(float)
    curve = (1.0 + net).cumprod()
    curve_with_start = pd.concat(
        [pd.Series([1.0]), curve.reset_index(drop=True)], ignore_index=True
    )
    drawdown = curve_with_start / curve_with_start.cummax() - 1.0
    annual = _calendar_returns(monthly)
    vol = float(net.std(ddof=1) * math.sqrt(12))
    excess_vol = float(excess.std(ddof=1) * math.sqrt(12))
    downside = excess.clip(upper=0.0)
    downside_dev = float(np.sqrt(np.mean(np.square(downside))) * math.sqrt(12))
    cagr = float(curve.iloc[-1] ** (12.0 / len(monthly)) - 1.0)
    mdd = float(drawdown.min())
    return {
        "cumulative_return": float(curve.iloc[-1] - 1.0),
        "CAGR": cagr,
        "mean_calendar_year_return": float(annual.mean()),
        "median_calendar_year_return": float(annual.median()),
        "Sharpe_rf": float(excess.mean() * 12 / excess_vol) if excess_vol else np.nan,
        "annualized_volatility": vol,
        "max_drawdown": mdd,
        "Sortino": float(excess.mean() * 12 / downside_dev) if downside_dev else np.nan,
        "Calmar": float(cagr / abs(mdd)) if mdd else np.nan,
        "monthly_win_rate": float(net.gt(0).mean()),
        "number_positive_years": int(annual.gt(0).sum()),
        "worst_year": str(annual.idxmin()),
        "best_year": str(annual.idxmax()),
        "std_yearly_returns": float(annual.std(ddof=1)),
    }


def run_final_pair(
    months: list[MonthInput],
    *,
    k: float,
    delta: float,
    floor: float,
    cost_rate: float,
) -> PairRun:
    """Run the single frozen final parameter pair for all months."""

    previous: dict[str, float] = {}
    monthly_rows: list[dict[str, object]] = []
    allocation_rows: list[dict[str, object]] = []
    for item in months:
        prior = np.asarray(
            [previous.get(code, 0.0) for code in item.codes], dtype=float
        )
        current = set(item.codes)
        exits = float(
            sum(abs(value) for code, value in previous.items() if code not in current)
        )
        result = optimize_anchored_weights(
            item.alpha,
            item.covariance,
            prior,
            item.long_mask,
            item.short_mask,
            linear_turnover_cost_rate=cost_rate,
            delta=delta,
            risk_multiplier=k,
        )
        weights = result.weights
        current_turnover = float(np.abs(weights - prior).sum())
        turnover = current_turnover + exits
        transaction_cost = cost_rate * turnover
        long_pnl = float(weights[item.long_mask] @ item.realized_return[item.long_mask])
        short_pnl = float(
            weights[item.short_mask] @ item.realized_return[item.short_mask]
        )
        cash_return = 0.5 * item.risk_free_return
        gross_return = long_pnl + short_pnl + cash_return
        net_return = gross_return - transaction_cost
        gross = float(np.abs(weights).sum())
        hhi = float(np.square(weights).sum() / gross**2)
        optimizer_volatility = float(
            np.sqrt(max(weights @ item.covariance @ weights, 0.0))
        )
        risk_limit = k * item.equal_weight_vol
        monthly_rows.append(
            {
                "month": item.month,
                "long_return": long_pnl,
                "short_return": short_pnl,
                "cash_return": cash_return,
                "gross_return": gross_return,
                "transaction_cost": transaction_cost,
                "net_return": net_return,
                "risk_free_return": item.risk_free_return,
                "excess_return": net_return - item.risk_free_return,
                "turnover": turnover,
                "current_candidate_turnover": current_turnover,
                "forced_exit_turnover": exits,
                "expected_portfolio_alpha": float(item.alpha @ weights),
                "gross": gross,
                "long_gross": float(weights[item.long_mask].sum()),
                "short_gross": float(-weights[item.short_mask].sum()),
                "net": float(weights.sum()),
                "cash": 0.5,
                "equal_weight_exante_vol": item.equal_weight_vol,
                "optimizer_exante_vol": optimizer_volatility,
                "risk_limit": risk_limit,
                "risk_slack": risk_limit - optimizer_volatility,
                "risk_binding": risk_limit - optimizer_volatility <= 5e-8,
                "max_weight": float(np.max(np.abs(weights))),
                "min_abs_weight": float(np.min(np.abs(weights))),
                "HHI": hhi,
                "effective_positions": 1.0 / hhi,
                "solver_status": result.status,
                "solver_iterations": result.solver_iterations,
                "solver_primal_residual": result.solver_primal_residual,
                "solver_dual_residual": result.solver_dual_residual,
                "max_constraint_violation": result.max_constraint_violation,
                "missing_realized_return_count": int(item.missing_realized.sum()),
            }
        )
        lower = np.where(
            item.long_mask,
            (1.0 - delta) * item.base,
            -(1.0 + delta) * np.abs(item.base),
        )
        upper = np.where(
            item.long_mask,
            (1.0 + delta) * item.base,
            -(1.0 - delta) * np.abs(item.base),
        )
        for index, code in enumerate(item.codes):
            allocation_rows.append(
                {
                    "month": item.month,
                    "ticker": code,
                    "side": "long" if item.long_mask[index] else "short",
                    "expected_alpha": item.alpha[index],
                    "realized_return": item.realized_return[index],
                    "realized_return_missing_filled_zero": bool(
                        item.missing_realized[index]
                    ),
                    "equal_weight": item.base[index],
                    "lower_bound": lower[index],
                    "target_weight": weights[index],
                    "upper_bound": upper[index],
                }
            )
        previous = dict(zip(item.codes, weights, strict=True))
    monthly = pd.DataFrame(monthly_rows)
    result_metrics = metrics(monthly)
    row = {
        "k": k,
        "delta": delta,
        "k_floor_for_delta": floor,
        "feasible_all_months": len(monthly) == len(months),
        "months_completed": len(monthly),
        **result_metrics,
        "avg_gross": float(monthly["gross"].mean()),
        "avg_long_gross": float(monthly["long_gross"].mean()),
        "avg_short_gross": float(monthly["short_gross"].mean()),
        "avg_net": float(monthly["net"].mean()),
        "avg_cash": float(monthly["cash"].mean()),
        "avg_monthly_turnover": float(monthly["turnover"].mean()),
        "total_transaction_cost": float(monthly["transaction_cost"].sum()),
        "mean_exante_vol": float(monthly["optimizer_exante_vol"].mean()),
        "max_weight": float(monthly["max_weight"].max()),
        "min_abs_weight": float(monthly["min_abs_weight"].min()),
        "mean_HHI": float(monthly["HHI"].mean()),
        "mean_effective_positions": float(monthly["effective_positions"].mean()),
        "long_pnl": float(monthly["long_return"].sum()),
        "short_pnl": float(monthly["short_return"].sum()),
        "cash_interest": float(monthly["cash_return"].sum()),
        "max_constraint_violation": float(monthly["max_constraint_violation"].max()),
        "zero_candidate_weights": int(
            (pd.DataFrame(allocation_rows)["target_weight"].abs() <= 1e-12).sum()
        ),
    }
    return PairRun(row, monthly, pd.DataFrame(allocation_rows))
