"""Generate the five-figure English visual report from official backtest data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ashare_nn.model.selective_artifacts import atomic_text
from ashare_nn.reporting.visual_style import (
    COLORS,
    DASHBOARD_FIGSIZE,
    NAV_FORMATTER,
    WIDE_FIGSIZE,
    add_title,
    apply_visual_style,
    export_figure,
    style_time_axis,
)

REPORT_CHARTS = (
    ("01_performance_summary", "Performance summary"),
    ("02_net_value_vs_csi300", "Strategy net value vs CSI 300"),
    ("03_excess_return_vs_csi300", "Relative performance vs CSI 300"),
    ("04_drawdown_comparison", "Drawdown profile vs CSI 300"),
    ("05_risk_and_diversification", "Portfolio risk and diversification"),
)
REPORT_STEMS = tuple(stem for stem, _title in REPORT_CHARTS)


@dataclass(frozen=True)
class VisualReportData:
    """Validated real inputs and derived series for the five report figures."""

    monthly: pd.DataFrame
    allocations: pd.DataFrame
    performance: pd.DataFrame
    dates: pd.DatetimeIndex
    monthly_dates: pd.DatetimeIndex
    strategy_nav: np.ndarray
    benchmark_nav: np.ndarray
    strategy_drawdown: np.ndarray
    benchmark_drawdown: np.ndarray
    relative_wealth: np.ndarray
    breadth: pd.DataFrame
    metrics: dict[str, float]
    benchmark_metrics: dict[str, float]
    validation: dict[str, float | int | str]


def _require_columns(frame: pd.DataFrame, columns: set[str], source: Path) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{source.as_posix()} is missing required fields: {missing}")


def _series_metrics(returns: np.ndarray, risk_free: np.ndarray) -> dict[str, float]:
    nav = float(np.prod(1.0 + returns))
    excess = returns - risk_free
    excess_std = float(np.std(excess, ddof=1))
    return {
        "CAGR": float(nav ** (12.0 / len(returns)) - 1.0),
        "Sharpe_rf": float(np.sqrt(12.0) * np.mean(excess) / excess_std),
        "annualized_volatility": float(np.std(returns, ddof=1) * np.sqrt(12.0)),
        "cumulative_return": nav - 1.0,
    }


def _maximum_drawdown(nav: np.ndarray) -> tuple[np.ndarray, float]:
    drawdown = nav / np.maximum.accumulate(nav) - 1.0
    return drawdown, float(drawdown.min())


def _close(
    actual: float, expected: float, label: str, tolerance: float = 1e-10
) -> None:
    if not np.isclose(actual, expected, atol=tolerance, rtol=tolerance):
        raise ValueError(
            f"{label} failed validation: calculated={actual:.16g}, "
            f"official={expected:.16g}"
        )


def load_visual_report_data(data_root: Path) -> VisualReportData:
    """Load and validate the official realized ledger and portfolio weights."""

    monthly_path = data_root / "monthly_ledger.csv"
    allocation_path = data_root / "target_weights.csv"
    performance_path = data_root / "performance_summary.csv"
    for path in (monthly_path, allocation_path, performance_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"required visual-report input does not exist: {path}"
            )

    monthly = pd.read_csv(monthly_path)
    allocations = pd.read_csv(allocation_path)
    performance = pd.read_csv(performance_path).set_index("series")
    _require_columns(
        monthly,
        {
            "month",
            "entry_date",
            "exit_date",
            "net_return",
            "risk_free_return",
            "net_value",
            "benchmark_return",
            "benchmark_net_value",
            "transaction_cost",
            "turnover",
            "gross",
            "cash",
            "HHI",
            "effective_positions",
        },
        monthly_path,
    )
    _require_columns(
        allocations,
        {"month", "side", "target_weight"},
        allocation_path,
    )
    _require_columns(
        performance.reset_index(),
        {
            "series",
            "CAGR",
            "Sharpe_rf",
            "annualized_volatility",
            "max_drawdown",
            "cumulative_return",
        },
        performance_path,
    )
    if set(performance.index) != {"strategy", "CSI300"}:
        raise ValueError("performance summary must contain strategy and CSI300 rows")

    monthly = monthly.sort_values("month").reset_index(drop=True)
    if monthly.empty or monthly["month"].duplicated().any():
        raise ValueError("monthly ledger must contain unique nonempty month rows")
    monthly["entry_date"] = pd.to_datetime(monthly["entry_date"])
    monthly["exit_date"] = pd.to_datetime(monthly["exit_date"])
    if not monthly["exit_date"].is_monotonic_increasing:
        raise ValueError("monthly exit dates must be strictly ordered")

    numeric_fields = [
        "net_return",
        "risk_free_return",
        "net_value",
        "benchmark_return",
        "benchmark_net_value",
        "transaction_cost",
        "turnover",
        "gross",
        "cash",
        "HHI",
        "effective_positions",
    ]
    if not np.isfinite(monthly[numeric_fields].to_numpy(dtype=float)).all():
        raise ValueError("monthly ledger contains non-finite visual-report inputs")

    strategy_returns = monthly["net_return"].to_numpy(dtype=float)
    benchmark_returns = monthly["benchmark_return"].to_numpy(dtype=float)
    risk_free = monthly["risk_free_return"].to_numpy(dtype=float)
    strategy_nav = np.r_[1.0, np.cumprod(1.0 + strategy_returns)]
    benchmark_nav = np.r_[1.0, np.cumprod(1.0 + benchmark_returns)]
    dates = pd.DatetimeIndex(
        [monthly["entry_date"].iloc[0], *monthly["exit_date"].tolist()]
    )
    monthly_dates = pd.DatetimeIndex(monthly["exit_date"])
    strategy_drawdown, strategy_mdd = _maximum_drawdown(strategy_nav)
    benchmark_drawdown, benchmark_mdd = _maximum_drawdown(benchmark_nav)
    relative_wealth = strategy_nav / benchmark_nav

    strategy_metrics = _series_metrics(strategy_returns, risk_free)
    benchmark_metrics = _series_metrics(benchmark_returns, risk_free)
    strategy_metrics["max_drawdown"] = strategy_mdd
    benchmark_metrics["max_drawdown"] = benchmark_mdd
    for key in (
        "CAGR",
        "Sharpe_rf",
        "annualized_volatility",
        "max_drawdown",
        "cumulative_return",
    ):
        _close(
            strategy_metrics[key],
            float(performance.loc["strategy", key]),
            f"strategy {key}",
        )
        _close(
            benchmark_metrics[key],
            float(performance.loc["CSI300", key]),
            f"CSI 300 {key}",
        )
    _close(
        float(np.max(np.abs(monthly["net_value"].to_numpy() - strategy_nav[1:]))),
        0.0,
        "strategy official net value",
    )
    _close(
        float(
            np.max(
                np.abs(monthly["benchmark_net_value"].to_numpy() - benchmark_nav[1:])
            )
        ),
        0.0,
        "CSI 300 official net value",
    )
    if strategy_drawdown.max() > 1e-12 or benchmark_drawdown.max() > 1e-12:
        raise ValueError("drawdown series must not exceed zero")
    if not np.isclose(relative_wealth[0], 1.0, atol=1e-12):
        raise ValueError("relative wealth must start at 1.0")

    allocations = allocations.copy()
    allocations["side"] = allocations["side"].astype(str).str.lower()
    nonzero = allocations.loc[allocations["target_weight"].abs() > 1e-12]
    unknown_sides = sorted(set(nonzero["side"]) - {"long", "short"})
    if unknown_sides:
        raise ValueError(f"target weights contain unknown sides: {unknown_sides}")
    breadth = (
        nonzero.groupby(["month", "side"], sort=False)
        .size()
        .unstack(fill_value=0)
        .reindex(monthly["month"], fill_value=0)
        .rename(columns={"long": "Long Holdings", "short": "Short Holdings"})
    )
    for column in ("Long Holdings", "Short Holdings"):
        if column not in breadth:
            breadth[column] = 0
    breadth = breadth[["Long Holdings", "Short Holdings"]]
    breadth["Total Holdings"] = breadth.sum(axis=1)
    if (breadth.to_numpy() < 0).any():
        raise ValueError("holding counts must be non-negative")
    if (monthly["HHI"] <= 0.0).any():
        raise ValueError("HHI must be strictly positive")
    hhi_identity_error = float(
        np.max(np.abs(1.0 / monthly["HHI"] - monthly["effective_positions"]))
    )
    if hhi_identity_error > 1e-9:
        raise ValueError(
            "official HHI and effective-holdings fields are not mathematically compatible"
        )

    active_return = (1.0 + strategy_returns) / (1.0 + benchmark_returns) - 1.0
    tracking_error = float(np.std(active_return, ddof=1) * np.sqrt(12.0))
    information_ratio = float(
        np.sqrt(12.0) * np.mean(active_return) / np.std(active_return, ddof=1)
    )
    annualized_relative_return = float(
        relative_wealth[-1] ** (12.0 / len(monthly)) - 1.0
    )
    metrics = {
        **strategy_metrics,
        "monthly_win_rate": float(np.mean(strategy_returns > 0.0)),
        "average_monthly_turnover": float(monthly["turnover"].mean()),
        "average_gross_exposure": float(monthly["gross"].mean()),
        "average_cash_ratio": float(monthly["cash"].mean()),
        "average_holdings": float(breadth["Total Holdings"].mean()),
        "average_effective_holdings": float(monthly["effective_positions"].mean()),
        "total_transaction_cost": float(monthly["transaction_cost"].sum()),
        "final_relative_wealth": float(relative_wealth[-1]),
        "annualized_relative_return": annualized_relative_return,
        "tracking_error": tracking_error,
        "information_ratio": information_ratio,
    }
    validation: dict[str, float | int | str] = {
        "status": "pass",
        "monthly_observations": len(monthly),
        "strategy_normalized_start": float(strategy_nav[0]),
        "benchmark_normalized_start": float(benchmark_nav[0]),
        "relative_wealth_start": float(relative_wealth[0]),
        "strategy_max_drawdown_error": abs(
            strategy_mdd - float(performance.loc["strategy", "max_drawdown"])
        ),
        "benchmark_max_drawdown_error": abs(
            benchmark_mdd - float(performance.loc["CSI300", "max_drawdown"])
        ),
        "hhi_effective_holdings_max_error": hhi_identity_error,
        "comparison_start": dates.min().date().isoformat(),
        "comparison_end": dates.max().date().isoformat(),
    }
    return VisualReportData(
        monthly=monthly,
        allocations=allocations,
        performance=performance,
        dates=dates,
        monthly_dates=monthly_dates,
        strategy_nav=strategy_nav,
        benchmark_nav=benchmark_nav,
        strategy_drawdown=strategy_drawdown,
        benchmark_drawdown=benchmark_drawdown,
        relative_wealth=relative_wealth,
        breadth=breadth,
        metrics=metrics,
        benchmark_metrics=benchmark_metrics,
        validation=validation,
    )


def _period_label(data: VisualReportData) -> str:
    start = data.dates.min().strftime("%d %b %Y")
    end = data.dates.max().strftime("%d %b %Y")
    return f"{start} - {end}"


def _new_figure(figsize: tuple[float, float]) -> Figure:
    figure = Figure(figsize=figsize, facecolor=COLORS["background"])
    FigureCanvasAgg(figure)
    return figure


def draw_performance_summary(data: VisualReportData, output_root: Path) -> None:
    """Draw Chart 01 as a restrained typography-led dashboard."""

    fig = _new_figure(DASHBOARD_FIGSIZE)
    axis = fig.add_axes((0.055, 0.06, 0.89, 0.88))
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")
    axis.plot([0.0, 1.0], [0.975, 0.975], color=COLORS["strategy"], linewidth=3.0)
    axis.text(
        0.0,
        0.91,
        "Strategy Performance Summary",
        fontsize=24,
        fontweight="bold",
        ha="left",
        va="center",
    )
    axis.text(
        0.0,
        0.855,
        "Historical backtest | Monthly observations",
        fontsize=11,
        color=COLORS["secondary_text"],
        ha="left",
        va="center",
    )
    axis.text(
        1.0,
        0.855,
        _period_label(data),
        fontsize=11,
        color=COLORS["secondary_text"],
        ha="right",
        va="center",
    )

    primary = (
        ("CAGR", f"{data.metrics['CAGR']:.2%}", COLORS["strategy"]),
        ("Sharpe Ratio", f"{data.metrics['Sharpe_rf']:.3f}", COLORS["strategy"]),
        (
            "Annualized Volatility",
            f"{data.metrics['annualized_volatility']:.2%}",
            COLORS["text"],
        ),
        (
            "Maximum Drawdown",
            f"{data.metrics['max_drawdown']:.2%}",
            COLORS["drawdown"],
        ),
    )
    for index, (label, value, color) in enumerate(primary):
        x = index / 4.0
        axis.text(x, 0.72, label.upper(), fontsize=9.5, color=COLORS["secondary_text"])
        axis.text(x, 0.63, value, fontsize=26, fontweight="bold", color=color)
        if index < 3:
            axis.plot(
                [x + 0.225, x + 0.225],
                [0.59, 0.76],
                color=COLORS["grid"],
                linewidth=0.9,
            )
    axis.plot([0.0, 1.0], [0.53, 0.53], color=COLORS["grid"], linewidth=1.0)

    secondary = (
        ("Cumulative Net Return", f"{data.metrics['cumulative_return']:.2%}"),
        ("Monthly Win Rate", f"{data.metrics['monthly_win_rate']:.1%}"),
        ("Average Monthly Turnover", f"{data.metrics['average_monthly_turnover']:.1%}"),
        ("Average Holdings", f"{data.metrics['average_holdings']:.1f}"),
        (
            "Average Effective Holdings",
            f"{data.metrics['average_effective_holdings']:.1f}",
        ),
        ("Average Gross Exposure", f"{data.metrics['average_gross_exposure']:.1%}"),
    )
    for index, (label, value) in enumerate(secondary):
        row, column = divmod(index, 3)
        x = column / 3.0
        y = 0.41 - row * 0.18
        axis.text(x, y, label, fontsize=10, color=COLORS["secondary_text"])
        axis.text(x, y - 0.065, value, fontsize=18, fontweight="semibold")
    export_figure(fig, output_root, REPORT_STEMS[0])


def draw_net_value(data: VisualReportData, output_root: Path) -> None:
    """Draw Chart 02 with common-date normalized strategy and benchmark wealth."""

    fig = _new_figure(WIDE_FIGSIZE)
    axis = fig.add_subplot(111)
    axis.plot(
        data.dates,
        data.strategy_nav,
        color=COLORS["strategy"],
        linewidth=2.8,
        label="Strategy",
        zorder=3,
    )
    axis.plot(
        data.dates,
        data.benchmark_nav,
        color=COLORS["benchmark"],
        linewidth=1.9,
        label="CSI 300",
        zorder=2,
    )
    axis.set_ylabel("Normalized Net Value")
    axis.yaxis.set_major_formatter(NAV_FORMATTER)
    axis.set_ylim(bottom=0.0)
    style_time_axis(axis)
    axis.legend(loc="upper left", ncols=2)
    add_title(
        fig,
        "Strategy Net Value vs CSI 300",
        f"{_period_label(data)} | Normalized to 1.00 at inception",
        title_y=0.95,
    )
    axis.text(
        0.0,
        1.025,
        (
            f"CAGR {data.metrics['CAGR']:.2%}   |   "
            f"Sharpe {data.metrics['Sharpe_rf']:.2f}   |   "
            f"Vol {data.metrics['annualized_volatility']:.2%}   |   "
            f"Max DD {data.metrics['max_drawdown']:.2%}"
        ),
        transform=axis.transAxes,
        fontsize=10.5,
        color=COLORS["strategy"],
        fontweight="semibold",
        va="bottom",
    )
    axis.annotate(
        f"Strategy  {data.strategy_nav[-1]:.2f}x",
        xy=(data.dates[-1], data.strategy_nav[-1]),
        xytext=(-8, 10),
        textcoords="offset points",
        ha="right",
        color=COLORS["strategy"],
        fontsize=10,
        fontweight="semibold",
    )
    axis.annotate(
        f"CSI 300  {data.benchmark_nav[-1]:.2f}x",
        xy=(data.dates[-1], data.benchmark_nav[-1]),
        xytext=(-8, -18),
        textcoords="offset points",
        ha="right",
        color=COLORS["secondary_text"],
        fontsize=10,
    )
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.10, top=0.82)
    export_figure(fig, output_root, REPORT_STEMS[1], pad_inches=0.18)


def draw_relative_performance(data: VisualReportData, output_root: Path) -> None:
    """Draw Chart 03 as strategy-to-benchmark relative wealth."""

    fig = _new_figure(WIDE_FIGSIZE)
    axis = fig.add_subplot(111)
    axis.plot(
        data.dates,
        data.relative_wealth,
        color=COLORS["excess"],
        linewidth=2.7,
        label="Strategy / CSI 300",
    )
    axis.axhline(1.0, color=COLORS["benchmark"], linewidth=1.1, linestyle="--")
    axis.fill_between(
        data.dates,
        1.0,
        data.relative_wealth,
        where=data.relative_wealth >= 1.0,
        color=COLORS["excess"],
        alpha=0.08,
    )
    axis.set_ylabel("Relative Wealth")
    axis.yaxis.set_major_formatter(NAV_FORMATTER)
    axis.set_ylim(bottom=0.0)
    style_time_axis(axis)
    axis.legend(loc="upper left")
    add_title(
        fig,
        "Relative Performance vs CSI 300",
        "Strategy / CSI 300 relative wealth | Values above 1.00 indicate cumulative outperformance",
    )
    axis.text(
        0.0,
        1.025,
        (
            f"Final Relative Wealth {data.metrics['final_relative_wealth']:.2f}x   |   "
            f"Annualized Relative Return {data.metrics['annualized_relative_return']:.2%}   |   "
            f"Tracking Error {data.metrics['tracking_error']:.2%}   |   "
            f"Information Ratio {data.metrics['information_ratio']:.2f}"
        ),
        transform=axis.transAxes,
        fontsize=10.2,
        color=COLORS["excess"],
        fontweight="semibold",
        va="bottom",
    )
    axis.annotate(
        f"{data.relative_wealth[-1]:.2f}x",
        xy=(data.dates[-1], data.relative_wealth[-1]),
        xytext=(-8, 10),
        textcoords="offset points",
        ha="right",
        color=COLORS["excess"],
        fontsize=10,
        fontweight="semibold",
    )
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.10, top=0.82)
    export_figure(fig, output_root, REPORT_STEMS[2])


def draw_drawdown(data: VisualReportData, output_root: Path) -> None:
    """Draw Chart 04 using independently recomputed drawdowns."""

    fig = _new_figure(WIDE_FIGSIZE)
    axis = fig.add_subplot(111)
    axis.fill_between(
        data.dates,
        data.strategy_drawdown,
        0.0,
        color=COLORS["drawdown"],
        alpha=0.24,
        label="Strategy",
        zorder=2,
    )
    axis.plot(
        data.dates,
        data.strategy_drawdown,
        color=COLORS["drawdown"],
        linewidth=1.8,
        zorder=3,
    )
    axis.fill_between(
        data.dates,
        data.benchmark_drawdown,
        0.0,
        color=COLORS["benchmark"],
        alpha=0.11,
        zorder=1,
    )
    axis.plot(
        data.dates,
        data.benchmark_drawdown,
        color=COLORS["benchmark"],
        linewidth=1.6,
        label="CSI 300",
        zorder=2,
    )
    axis.axhline(0.0, color=COLORS["secondary_text"], linewidth=0.8)
    axis.set_ylabel("Drawdown")
    style_time_axis(axis, percent=True)
    axis.legend(loc="lower left", ncols=2)
    add_title(
        fig,
        "Drawdown Profile vs CSI 300",
        "Peak-to-trough decline from the running high-water mark",
    )
    strategy_index = int(np.argmin(data.strategy_drawdown))
    benchmark_index = int(np.argmin(data.benchmark_drawdown))
    axis.scatter(
        data.dates[strategy_index],
        data.strategy_drawdown[strategy_index],
        s=32,
        color=COLORS["drawdown"],
        zorder=4,
    )
    axis.annotate(
        f"Strategy max drawdown  {data.metrics['max_drawdown']:.2%}",
        xy=(data.dates[strategy_index], data.strategy_drawdown[strategy_index]),
        xytext=(10, -20),
        textcoords="offset points",
        color=COLORS["drawdown"],
        fontsize=10,
        fontweight="semibold",
    )
    axis.scatter(
        data.dates[benchmark_index],
        data.benchmark_drawdown[benchmark_index],
        s=28,
        color=COLORS["benchmark"],
        zorder=4,
    )
    axis.annotate(
        f"CSI 300 max drawdown  {data.benchmark_metrics['max_drawdown']:.2%}",
        xy=(data.dates[benchmark_index], data.benchmark_drawdown[benchmark_index]),
        xytext=(10, 12),
        textcoords="offset points",
        color=COLORS["secondary_text"],
        fontsize=10,
    )
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.10, top=0.84)
    export_figure(fig, output_root, REPORT_STEMS[3])


def draw_risk_and_diversification(data: VisualReportData, output_root: Path) -> None:
    """Draw Chart 05 as a three-panel concentration and breadth view."""

    fig = _new_figure((14.0, 10.0))
    breadth_axis, hhi_axis, effective_axis = fig.subplots(3, 1, sharex=True)
    breadth_axis.plot(
        data.monthly_dates,
        data.breadth["Total Holdings"],
        color=COLORS["text"],
        linewidth=2.2,
        label="Total Holdings",
    )
    breadth_axis.plot(
        data.monthly_dates,
        data.breadth["Long Holdings"],
        color=COLORS["long"],
        linewidth=1.7,
        label="Long Holdings",
    )
    breadth_axis.plot(
        data.monthly_dates,
        data.breadth["Short Holdings"],
        color=COLORS["short"],
        linewidth=1.7,
        linestyle="--",
        label="Short Holdings",
    )
    breadth_axis.set_title("Portfolio Breadth", loc="left", pad=8)
    breadth_axis.set_ylabel("Number of Holdings")
    breadth_axis.legend(loc="upper left", ncols=3)

    hhi_mean = float(data.monthly["HHI"].mean())
    hhi_axis.plot(
        data.monthly_dates,
        data.monthly["HHI"],
        color=COLORS["strategy"],
        linewidth=2.0,
    )
    hhi_axis.axhline(
        hhi_mean,
        color=COLORS["benchmark"],
        linewidth=1.1,
        linestyle="--",
        label=f"Average {hhi_mean:.3f}",
    )
    hhi_axis.set_title("Herfindahl-Hirschman Index", loc="left", pad=8)
    hhi_axis.set_ylabel("HHI")
    hhi_axis.legend(loc="upper right")

    effective_mean = float(data.monthly["effective_positions"].mean())
    effective_axis.plot(
        data.monthly_dates,
        data.monthly["effective_positions"],
        color=COLORS["excess"],
        linewidth=2.1,
    )
    effective_axis.axhline(
        effective_mean,
        color=COLORS["benchmark"],
        linewidth=1.1,
        linestyle="--",
        label=f"Average {effective_mean:.1f}",
    )
    effective_axis.set_title("Effective Number of Holdings", loc="left", pad=8)
    effective_axis.set_ylabel("Effective Holdings")
    effective_axis.legend(loc="upper left")

    for axis in (breadth_axis, hhi_axis, effective_axis):
        style_time_axis(axis)
    add_title(
        fig,
        "Portfolio Risk and Diversification",
        "Monthly target portfolio | Official nonzero weights, HHI, and effective holdings",
    )
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.075, top=0.86, hspace=0.38)
    export_figure(fig, output_root, REPORT_STEMS[4])


def _write_summary(
    data: VisualReportData,
    data_root: Path,
    image_root: Path,
    summary_path: Path,
) -> Path:
    period = _period_label(data)
    lines = [
        "# Visual Report Generation Summary",
        "",
        "## 01 Performance Summary",
        "",
        "**Data source:** `reports/data/monthly_ledger.csv`, `reports/data/target_weights.csv`, and `reports/data/performance_summary.csv`.",
        "",
        "**Fields:** `entry_date`, `exit_date`, `net_return`, `risk_free_return`, `turnover`, `gross`, `net_value`, `target_weight`, `CAGR`, `Sharpe_rf`, `annualized_volatility`, `max_drawdown`, and `cumulative_return`.",
        "",
        "**Transformations:** Monthly win rate is the share of strictly positive realized net returns. Average holdings counts nonzero official target weights. Average effective holdings uses the official ledger field.",
        "",
        f"**Validation checks:** Official performance metrics were independently recomputed from {len(data.monthly)} realized monthly observations and matched within numerical tolerance.",
        "",
        "**Status:** Pass.",
        "",
        "## 02 Net Value vs CSI 300",
        "",
        "**Data source:** `reports/data/monthly_ledger.csv`; CSI 300 prices originate from the frozen source documented in `reports/data/csi300_source.json`.",
        "",
        "**Fields:** `entry_date`, `exit_date`, `net_return`, `benchmark_return`, `net_value`, and `benchmark_net_value`.",
        "",
        "**Transformations:** Strategy and CSI 300 wealth are independently compounded from realized holding-period returns, use the same exact entry and exit dates, and are normalized to 1.00 at the common inception date.",
        "",
        f"**Validation checks:** Both series start at 1.00, contain no missing values, span {period}, and reproduce the official terminal net values.",
        "",
        "**Status:** Pass.",
        "",
        "## 03 Excess Return vs CSI 300",
        "",
        "**Data source:** `reports/data/monthly_ledger.csv`.",
        "",
        "**Fields:** `net_return` and `benchmark_return`.",
        "",
        "**Transformations:** Relative wealth equals compounded strategy net value divided by compounded CSI 300 net value. Annualized relative return is the geometric annual growth rate of relative wealth. Tracking error is the annualized sample standard deviation of monthly geometric active returns. Information ratio is annualized mean monthly geometric active return divided by its sample standard deviation.",
        "",
        "**Validation checks:** Relative wealth starts at 1.00 and exactly equals strategy wealth divided by benchmark wealth for every observation.",
        "",
        "**Status:** Pass.",
        "",
        "## 04 Drawdown Comparison",
        "",
        "**Data source:** `reports/data/monthly_ledger.csv` and `reports/data/performance_summary.csv`.",
        "",
        "**Fields:** `net_return`, `benchmark_return`, and official `max_drawdown` summary values.",
        "",
        "**Transformations:** Each drawdown series is independently recomputed as current normalized wealth divided by its running maximum minus one. No smoothing or interpolation is applied.",
        "",
        f"**Validation checks:** Drawdowns never exceed zero. Strategy maximum drawdown error is {float(data.validation['strategy_max_drawdown_error']):.3e}; CSI 300 maximum drawdown error is {float(data.validation['benchmark_max_drawdown_error']):.3e}.",
        "",
        "**Status:** Pass.",
        "",
        "## 05 Risk and Diversification",
        "",
        "**Data source:** `reports/data/target_weights.csv` and `reports/data/monthly_ledger.csv`.",
        "",
        "**Fields:** `month`, `side`, `target_weight`, `HHI`, and `effective_positions`.",
        "",
        "**Transformations:** Long and short breadth count official target weights with absolute value above 1e-12. Total holdings are the sum of long and short counts. HHI and effective holdings use the official ledger definitions without renormalization.",
        "",
        f"**Validation checks:** Holding counts are non-negative and finite. HHI and effective holdings are finite. The maximum absolute difference between `1 / HHI` and official effective holdings is {float(data.validation['hhi_effective_holdings_max_error']):.3e}.",
        "",
        "**Status:** Pass.",
        "",
        "## Missing Data / Limitations",
        "",
        "- Strategy results are available at monthly holding-period frequency, not daily frequency; all charts preserve the official monthly granularity.",
        "- Strategy performance is from a research-only terminal-survivor universe and is not an implementable real-world performance claim.",
        "- Strategy net returns deduct the frozen linear transaction-cost model. The CSI 300 comparison is a close-to-close price index return and does not include fees or dividends.",
        "- No strategy or benchmark values were smoothed, interpolated, backfilled, or forward-filled.",
        "",
        "## Generation Contract",
        "",
        f"- Input directory: `{data_root.as_posix()}`.",
        f"- Image directory: `{image_root.as_posix()}`.",
        "- Final figures: exactly five, each exported as high-resolution PNG and vector SVG.",
        "- Visible chart text: English only.",
        "",
    ]
    atomic_text("\n".join(lines), summary_path)
    return summary_path


def _clean_output(image_root: Path) -> None:
    image_root.mkdir(parents=True, exist_ok=True)
    allowed = {
        *(f"{stem}.png" for stem in REPORT_STEMS),
        *(f"{stem}.svg" for stem in REPORT_STEMS),
    }
    for path in image_root.iterdir():
        if path.is_file() and path.name not in allowed:
            path.unlink()


def _validate_outputs(image_root: Path, summary_path: Path) -> None:
    expected = {
        *(f"{stem}.png" for stem in REPORT_STEMS),
        *(f"{stem}.svg" for stem in REPORT_STEMS),
    }
    observed = {path.name for path in image_root.iterdir() if path.is_file()}
    if observed != expected:
        raise RuntimeError(
            f"visual report output contract failed: expected={sorted(expected)}, "
            f"observed={sorted(observed)}"
        )
    for stem in REPORT_STEMS:
        if (image_root / f"{stem}.png").stat().st_size == 0:
            raise RuntimeError(f"empty PNG output: {stem}")
        svg = (image_root / f"{stem}.svg").read_text(encoding="utf-8")
        if "<svg" not in svg or "</svg>" not in svg:
            raise RuntimeError(f"invalid SVG output: {stem}")
    if not summary_path.is_file() or summary_path.stat().st_size == 0:
        raise RuntimeError("visual report summary is missing or empty")


def generate_visual_report(
    data_root: Path, image_root: Path, summary_path: Path
) -> dict[str, object]:
    """Generate and validate the complete five-chart English visual report."""

    apply_visual_style()
    data = load_visual_report_data(data_root)
    _clean_output(image_root)
    draw_performance_summary(data, image_root)
    draw_net_value(data, image_root)
    draw_relative_performance(data, image_root)
    draw_drawdown(data, image_root)
    draw_risk_and_diversification(data, image_root)
    _write_summary(data, data_root, image_root, summary_path)
    _validate_outputs(image_root, summary_path)
    return {
        "status": "complete",
        "chart_count": len(REPORT_STEMS),
        "png_count": len(REPORT_STEMS),
        "svg_count": len(REPORT_STEMS),
        "summary": summary_path.as_posix(),
        "image_root": image_root.as_posix(),
        "validation": data.validation,
    }
