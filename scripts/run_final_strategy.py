"""Run the sole final JKP133 NN3 B-mean k-delta strategy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ashare_nn.model.selective_artifacts import (
    atomic_csv,
    atomic_json,
    atomic_parquet,
    atomic_text,
)
from ashare_nn.portfolio.final_strategy import (
    MonthInput,
    cost_contract,
    k_floor,
    load_inputs,
    run_final_pair,
)
from ashare_nn.reporting.visual_report import REPORT_CHARTS, generate_visual_report

DEFAULT_CONFIG = Path("config/final_strategy.yaml")


def _identity(months: list[MonthInput]) -> str:
    digest = hashlib.sha256()
    for item in months:
        digest.update(item.month.encode("ascii"))
        digest.update("\n".join(item.codes).encode("utf-8"))
        digest.update(item.long_mask.tobytes())
        digest.update(item.short_mask.tobytes())
        digest.update(item.alpha.tobytes())
        digest.update(item.risk_input_hash.encode("ascii"))
    return digest.hexdigest()


def _with_nav(monthly: pd.DataFrame) -> pd.DataFrame:
    output = monthly.copy()
    output["gross_value"] = (1.0 + output["gross_return"]).cumprod()
    output["net_value"] = (1.0 + output["net_return"]).cumprod()
    output["drawdown"] = output["net_value"] / output["net_value"].cummax() - 1.0
    return output


def _holding_schedule(config: dict[str, object], months: pd.Series) -> pd.DataFrame:
    label_root = Path(config["frozen_inputs"]["label_root"])
    requested = set(months.astype(str))
    frames: list[pd.DataFrame] = []
    for year in sorted({month[:4] for month in requested}):
        path = label_root / f"year={year}" / "data.parquet"
        frame = pd.read_parquet(path, columns=["month", "entry_date", "exit_date"])
        frames.append(frame.loc[frame["month"].isin(requested)].drop_duplicates())
    schedule = pd.concat(frames, ignore_index=True).drop_duplicates()
    counts = schedule.groupby("month", sort=False).size()
    invalid = counts.loc[counts != 1]
    if not invalid.empty or set(schedule["month"]) != requested:
        raise ValueError(
            "benchmark alignment requires exactly one entry/exit pair per month; "
            f"invalid={invalid.to_dict()}"
        )
    schedule["entry_date"] = pd.to_datetime(schedule["entry_date"])
    schedule["exit_date"] = pd.to_datetime(schedule["exit_date"])
    return schedule.set_index("month").loc[months.astype(str)].reset_index()


def _benchmark_metrics(frame: pd.DataFrame) -> dict[str, float]:
    returns = frame["benchmark_return"].to_numpy(dtype=float)
    risk_free = frame["risk_free_return"].to_numpy(dtype=float)
    excess = returns - risk_free
    nav = float(np.prod(1.0 + returns))
    volatility = float(np.std(returns, ddof=1) * np.sqrt(12.0))
    excess_std = float(np.std(excess, ddof=1))
    return {
        "CAGR": float(nav ** (12.0 / len(returns)) - 1.0),
        "Sharpe_rf": float(np.sqrt(12.0) * np.mean(excess) / excess_std),
        "annualized_volatility": volatility,
        "max_drawdown": float(frame["benchmark_drawdown"].min()),
        "cumulative_return": nav - 1.0,
    }


def _load_benchmark(
    config: dict[str, object], monthly: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], dict[str, float]]:
    benchmark = config["benchmark"]
    path = Path(benchmark["daily_path"])
    expected_sha = str(benchmark["source_sha256"])
    observed_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed_sha != expected_sha:
        raise ValueError(
            f"benchmark input hash mismatch: expected={expected_sha}, observed={observed_sha}"
        )
    daily = pd.read_csv(path)
    required = {"date", "open", "close", "high", "low", "volume"}
    if set(daily.columns) != required:
        raise ValueError(f"unexpected benchmark columns: {daily.columns.tolist()}")
    daily["date"] = pd.to_datetime(daily["date"])
    if daily["date"].duplicated().any():
        raise ValueError("benchmark daily dates must be unique")
    daily = daily.sort_values("date").reset_index(drop=True)
    schedule = _holding_schedule(config, monthly["month"])
    close = daily.set_index("date")["close"]
    required_dates = set(schedule["entry_date"]) | set(schedule["exit_date"])
    missing = sorted(required_dates - set(close.index))
    if missing:
        raise ValueError(f"benchmark missing exact strategy holding dates: {missing}")
    output = schedule.copy()
    output["entry_close"] = output["entry_date"].map(close).astype(float)
    output["exit_close"] = output["exit_date"].map(close).astype(float)
    output["benchmark_return"] = output["exit_close"] / output["entry_close"] - 1.0
    output["risk_free_return"] = monthly["risk_free_return"].to_numpy(dtype=float)
    output["benchmark_excess_return"] = (
        output["benchmark_return"] - output["risk_free_return"]
    )
    output["benchmark_net_value"] = (1.0 + output["benchmark_return"]).cumprod()
    output["benchmark_drawdown"] = (
        output["benchmark_net_value"] / output["benchmark_net_value"].cummax() - 1.0
    )
    output["strategy_net_return"] = monthly["net_return"].to_numpy(dtype=float)
    output["active_return"] = (1.0 + output["strategy_net_return"]) / (
        1.0 + output["benchmark_return"]
    ) - 1.0
    source = {
        "name": benchmark["name"],
        "code": benchmark["code"],
        "source_provider": benchmark["source_provider"],
        "source_symbol": benchmark["source_symbol"],
        "source_endpoint": benchmark["source_endpoint"],
        "methodology_url": benchmark["methodology_url"],
        "source_download_date": str(benchmark["source_download_date"]),
        "source_sha256": observed_sha,
        "price_field": benchmark["price_field"],
        "alignment": benchmark["alignment"],
        "daily_start": daily["date"].min().date().isoformat(),
        "daily_end": daily["date"].max().date().isoformat(),
        "daily_rows": len(daily),
        "aligned_months": len(output),
    }
    metrics = _benchmark_metrics(output)
    return output, daily, source, metrics


def _yearly(monthly: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    strategy = (
        monthly.assign(year=monthly["month"].str[:4])
        .groupby("year", sort=True)
        .agg(
            gross_return=("gross_return", lambda values: (1.0 + values).prod() - 1.0),
            net_return=("net_return", lambda values: (1.0 + values).prod() - 1.0),
            turnover=("turnover", "sum"),
            transaction_cost=("transaction_cost", "sum"),
        )
        .reset_index()
    )
    index = (
        benchmark.assign(year=benchmark["month"].str[:4])
        .groupby("year", sort=True)
        .agg(
            benchmark_return=(
                "benchmark_return",
                lambda values: (1.0 + values).prod() - 1.0,
            )
        )
        .reset_index()
    )
    output = strategy.merge(index, on="year", how="left", validate="one_to_one")
    output["active_return"] = (1.0 + output["net_return"]) / (
        1.0 + output["benchmark_return"]
    ) - 1.0
    return output


def _validate(
    monthly: pd.DataFrame,
    allocations: pd.DataFrame,
    result: dict[str, object],
    *,
    k: float,
    delta: float,
    floor: float,
) -> dict[str, object]:
    ledger_error = (
        monthly["long_return"]
        + monthly["short_return"]
        + monthly["cash_return"]
        - monthly["transaction_cost"]
        - monthly["net_return"]
    ).abs()
    lower_error = (allocations["lower_bound"] - allocations["target_weight"]).clip(
        lower=0.0
    )
    upper_error = (allocations["target_weight"] - allocations["upper_bound"]).clip(
        lower=0.0
    )
    risk_error = (monthly["optimizer_exante_vol"] - monthly["risk_limit"]).clip(
        lower=0.0
    )
    audit = {
        "status": "pass",
        "months": len(monthly),
        "k": k,
        "delta": delta,
        "k_floor_for_delta": floor,
        "k_minus_floor": k - floor,
        "feasible_all_months": bool(result["feasible_all_months"]),
        "maximum_ledger_identity_error": float(ledger_error.max()),
        "maximum_long_budget_error": float((monthly["long_gross"] - 0.5).abs().max()),
        "maximum_short_budget_error": float((monthly["short_gross"] - 0.5).abs().max()),
        "maximum_gross_error": float((monthly["gross"] - 1.0).abs().max()),
        "maximum_net_error": float(monthly["net"].abs().max()),
        "maximum_lower_bound_violation": float(lower_error.max()),
        "maximum_upper_bound_violation": float(upper_error.max()),
        "maximum_risk_limit_violation": float(risk_error.max()),
        "maximum_solver_constraint_violation": float(
            monthly["max_constraint_violation"].max()
        ),
        "risk_binding_months": int(monthly["risk_binding"].sum()),
        "zero_candidate_weight_count": int(
            (allocations["target_weight"].abs() <= 1e-12).sum()
        ),
        "candidate_stock_months": len(allocations),
        "minimum_absolute_weight": float(allocations["target_weight"].abs().min()),
        "maximum_absolute_weight": float(allocations["target_weight"].abs().max()),
    }
    failed = (
        audit["months"] != 96
        or not audit["feasible_all_months"]
        or audit["k_minus_floor"] < -1e-8
        or audit["maximum_ledger_identity_error"] > 1e-12
        or audit["maximum_long_budget_error"] > 2e-7
        or audit["maximum_short_budget_error"] > 2e-7
        or audit["maximum_gross_error"] > 2e-7
        or audit["maximum_net_error"] > 2e-7
        or audit["maximum_lower_bound_violation"] > 2e-7
        or audit["maximum_upper_bound_violation"] > 2e-7
        or audit["maximum_risk_limit_violation"] > 2e-7
        or audit["maximum_solver_constraint_violation"] > 2e-7
        or audit["zero_candidate_weight_count"] != 0
    )
    if failed:
        audit["status"] = "fail"
        raise RuntimeError(f"final strategy validation failed: {audit}")
    return audit


def _write_report(
    metrics: dict[str, object],
    benchmark_metrics: dict[str, float],
    validation: dict[str, object],
    benchmark_source: dict[str, object],
    charts: list[dict[str, str]],
    *,
    cost_rate: float,
    path: Path,
) -> None:
    lines = [
        "# Final Strategy Backtest Report",
        "",
        "## Frozen Strategy Contract",
        "",
        "- NN3: JKP133 plus coverage, loss weights 0.4/0.4/0.2, q10-q90, 10 epochs.",
        "- Universe: academic terminal-survivor universe as of 2025-12.",
        "- Candidates: global Rank Top 1% and Bottom 1%, with no Alpha hard gate.",
        "- Mu: B nine-quantile distribution mean.",
        "- Portfolio: equal-weight-anchored k-delta with `k=0.985` and `delta=0.35`.",
        "- Side budgets: Long `+0.50`, Short `-0.50`.",
        f"- Fixed one-way linear cost: `{cost_rate:.12f}` ({cost_rate * 10000:.4f} bp).",
        "",
        "## 2018-2025 Performance Comparison",
        "",
        "| Metric | Strategy | CSI 300 |",
        "|---|---:|---:|",
        f"| CAGR | {float(metrics['CAGR']):.4%} | {benchmark_metrics['CAGR']:.4%} |",
        f"| Sharpe (excess of risk-free rate) | {float(metrics['Sharpe_rf']):.4f} | {benchmark_metrics['Sharpe_rf']:.4f} |",
        f"| Annualized Volatility | {float(metrics['annualized_volatility']):.4%} | {benchmark_metrics['annualized_volatility']:.4%} |",
        f"| Maximum Drawdown | {float(metrics['max_drawdown']):.4%} | {benchmark_metrics['max_drawdown']:.4%} |",
        f"| Cumulative Return | {float(metrics['cumulative_return']):.4%} | {benchmark_metrics['cumulative_return']:.4%} |",
        "",
        "## Strategy Portfolio Metrics",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Average Monthly Turnover | {float(metrics['avg_monthly_turnover']):.4%} |",
        f"| Maximum Single-Stock Weight | {float(metrics['max_weight']):.4%} |",
        f"| Mean Effective Positions | {float(metrics['mean_effective_positions']):.2f} |",
        "",
        "## Integrity Validation",
        "",
        f"- Validated months: `{validation['months']}/96`.",
        f"- Risk-constraint binding months: `{validation['risk_binding_months']}/96`.",
        f"- Maximum ledger identity error: `{validation['maximum_ledger_identity_error']:.3e}`.",
        f"- Maximum constraint violation: `{validation['maximum_solver_constraint_violation']:.3e}`.",
        "",
        "## Research Limitations",
        "",
        "1. Hyperparameters were selected on the same 2018-2025 interval, so the performance is not a clean parameter out-of-sample result.",
        "2. The ledger uses target weights and a fixed linear cost; it does not simulate suspensions, price limits, board lots, or partial fills.",
        "3. The universe uses terminal survivors as of 2025-12 and therefore contains survivorship bias.",
        "4. Missing executable returns are set to zero under the frozen academic contract.",
        "",
        "## CSI 300 Comparison Method",
        "",
        f"- Code: `{benchmark_source['code']}`.",
        f"- Market data source: {benchmark_source['source_provider']}.",
        "- Return convention: exact strategy entry-date close to exit-date close; calendar month-end substitution is not used.",
        f"- Aligned months: `{benchmark_source['aligned_months']}`.",
        "",
        "## Chart Index",
        "",
    ]
    for chart in charts:
        lines.append(f"- [{chart['title']}]({chart['png']})")
    lines.extend([""])
    atomic_text("\n".join(lines), path)


def _remove_legacy_report_files(report_root: Path) -> None:
    legacy_names = {
        ".DS_Store",
        "_SUCCESS.json",
        "cost_contract.json",
        "FINAL_STRATEGY_REPORT.md",
        "input_audit.json",
        "monthly_ledger.csv",
        "net_value_curve.png",
        "net_value_curve.svg",
        "target_weights.csv",
        "validation.json",
        "yearly_returns.csv",
    }
    for name in legacy_names:
        path = report_root / name
        if path.is_file():
            path.unlink()


def run(config_path: Path) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    strategy = config["strategy"]
    portfolio = config["portfolio"]
    if strategy["status"] != "user_confirmed_final":
        raise ValueError("runner requires user_confirmed_final status")
    expected = {
        "candidate_alpha_model": "B_nine_quantile_distribution_mean",
        "construction_method": "equal_weight_anchored_k_delta",
        "solver": "clarabel_socp",
    }
    for key, value in expected.items():
        if portfolio.get(key) != value:
            raise ValueError(f"final portfolio.{key} must equal {value}")
    k = float(portfolio["risk_multiplier_k"])
    delta = float(portfolio["bounded_tilt_delta"])
    if not np.isclose(k, 0.985, atol=0.0) or not np.isclose(delta, 0.35, atol=0.0):
        raise ValueError("final strategy parameters must be k=0.985 and delta=0.35")

    cost = cost_contract(config)
    cost_rate = float(cost["linear_turnover_cost_rate"])
    months, input_audit = load_inputs(config)
    floor, _ = k_floor(months, delta)
    pair = run_final_pair(
        months,
        k=k,
        delta=delta,
        floor=floor,
        cost_rate=cost_rate,
    )
    monthly = _with_nav(pair.monthly)
    allocations = pair.allocations
    validation = _validate(
        monthly,
        allocations,
        pair.row,
        k=k,
        delta=delta,
        floor=floor,
    )

    benchmark, benchmark_daily, benchmark_source, benchmark_metrics = _load_benchmark(
        config, monthly
    )
    yearly = _yearly(monthly, benchmark)
    report_monthly = monthly.merge(
        benchmark[
            [
                "month",
                "entry_date",
                "exit_date",
                "entry_close",
                "exit_close",
                "benchmark_return",
                "benchmark_net_value",
                "benchmark_drawdown",
                "active_return",
            ]
        ],
        on="month",
        how="left",
        validate="one_to_one",
    )

    report_root = Path(config["output"]["report_root"])
    data_root = report_root / "data"
    backtest_root = Path(config["output"]["backtest_root"])
    visual_root = Path(config["output"]["visual_report_root"])
    visual_summary_path = Path(config["output"]["visual_report_summary"])
    report_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    _remove_legacy_report_files(report_root)
    atomic_parquet(monthly, backtest_root / "monthly_ledger.parquet")
    atomic_parquet(allocations, backtest_root / "target_weights.parquet")
    atomic_csv(report_monthly, data_root / "monthly_ledger.csv")
    atomic_csv(allocations, data_root / "target_weights.csv")
    atomic_csv(yearly, data_root / "yearly_returns.csv")
    benchmark_daily_output = benchmark_daily.copy()
    benchmark_daily_output["date"] = benchmark_daily_output["date"].dt.strftime(
        "%Y-%m-%d"
    )
    atomic_csv(benchmark_daily_output, data_root / "csi300_daily.csv")
    benchmark_output = benchmark.copy()
    benchmark_output["entry_date"] = benchmark_output["entry_date"].dt.strftime(
        "%Y-%m-%d"
    )
    benchmark_output["exit_date"] = benchmark_output["exit_date"].dt.strftime(
        "%Y-%m-%d"
    )
    atomic_csv(benchmark_output, data_root / "csi300_monthly_aligned.csv")
    performance_summary = pd.DataFrame(
        [
            {
                "series": "strategy",
                "CAGR": float(pair.row["CAGR"]),
                "Sharpe_rf": float(pair.row["Sharpe_rf"]),
                "annualized_volatility": float(pair.row["annualized_volatility"]),
                "max_drawdown": float(pair.row["max_drawdown"]),
                "cumulative_return": float(pair.row["cumulative_return"]),
            },
            {"series": "CSI300", **benchmark_metrics},
        ]
    )
    atomic_csv(performance_summary, data_root / "performance_summary.csv")
    atomic_json(validation, data_root / "validation.json")
    atomic_json(input_audit, data_root / "input_audit.json")
    atomic_json(cost, data_root / "cost_contract.json")
    atomic_json(benchmark_source, data_root / "csi300_source.json")
    visual_report = generate_visual_report(data_root, visual_root, visual_summary_path)
    relative_visual_root = Path(os.path.relpath(visual_root, data_root)).as_posix()
    charts = [
        {
            "title": title,
            "png": f"{relative_visual_root}/{stem}.png",
            "svg": f"{relative_visual_root}/{stem}.svg",
        }
        for stem, title in REPORT_CHARTS
    ]
    atomic_json({"charts": charts}, data_root / "chart_manifest.json")
    report_path = data_root / "FINAL_STRATEGY_REPORT.md"
    _write_report(
        pair.row,
        benchmark_metrics,
        validation,
        benchmark_source,
        charts,
        cost_rate=cost_rate,
        path=report_path,
    )

    summary = {
        "status": "complete",
        "strategy_status": "user_confirmed_final",
        "strategy_name": strategy["name"],
        "candidate_alpha_model": portfolio["candidate_alpha_model"],
        "optimizer": portfolio["construction_method"],
        "solver": portfolio["solver"],
        "k": k,
        "delta": delta,
        "k_floor": floor,
        "months": len(monthly),
        "CAGR": float(pair.row["CAGR"]),
        "Sharpe_rf": float(pair.row["Sharpe_rf"]),
        "annualized_volatility": float(pair.row["annualized_volatility"]),
        "max_drawdown": float(pair.row["max_drawdown"]),
        "cumulative_return": float(pair.row["cumulative_return"]),
        "avg_monthly_turnover": float(pair.row["avg_monthly_turnover"]),
        "max_weight": float(pair.row["max_weight"]),
        "mean_effective_positions": float(pair.row["mean_effective_positions"]),
        "benchmark": {
            "name": benchmark_source["name"],
            "code": benchmark_source["code"],
            **benchmark_metrics,
        },
        "candidate_identity_sha256": _identity(months),
        "report": report_path.as_posix(),
        "curve": (visual_root / "02_net_value_vs_csi300.png").as_posix(),
        "report_data_root": data_root.as_posix(),
        "report_image_root": visual_root.as_posix(),
        "visual_report_summary": visual_summary_path.as_posix(),
        "chart_count": len(charts),
        "visual_report_validation": visual_report["validation"],
        "validation": validation,
    }
    atomic_json(summary, data_root / "_SUCCESS.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(json.dumps(run(args.config), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
