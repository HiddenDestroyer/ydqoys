# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Build strict-v5 executable market-adjusted alpha labels."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ashare_nn.panels.labels import (
    _raw_day,
    exchange_rebalance_schedule_by_month,
    rank_executable_returns,
)


@dataclass(frozen=True)
class Phase3LabelSettings:
    """Frozen paths and label rules for the selective long-short strategy."""

    config_path: Path
    raw_root: Path
    processed_root: Path
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    output_name: str
    beta_window: int
    beta_minimum: int
    market_proxy_name: str
    config_hash: str

    @classmethod
    def from_yaml(cls, path: Path) -> Phase3LabelSettings:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        data = payload["data"]
        labels = payload["phase3_labels"]
        proxy = labels["market_proxy"]
        risk_free = labels["risk_free"]
        rank = labels["rank"]
        required = {
            "entry_price": (
                labels.get("entry_price"),
                "next_trading_day_full_day_vwap",
            ),
            "exit_price": (
                labels.get("exit_price"),
                "next_rebalance_trading_day_full_day_vwap",
            ),
            "total_return_adjustment": (
                labels.get("total_return_adjustment"),
                "contemporaneous_adj_factor",
            ),
            "nonexecution_policy": (
                labels.get("nonexecution_policy"),
                "missing_label",
            ),
            "price_lock_rule": (
                labels.get("price_lock_rule"),
                "directional_one_price_ohlc_lock",
            ),
            "beta_intercept": (labels.get("beta_intercept"), True),
            "market_weight": (
                proxy.get("weight"),
                "prior_trading_observation_total_market_equity",
            ),
            "market_constituents": (
                proxy.get("constituent_rule"),
                "all ordinary RMB A shares present in the normalized daily archive",
            ),
            "suspended_return": (proxy.get("suspended_daily_return"), 0.0),
            "new_listing_weight": (proxy.get("new_listing_first_day_weight"), 0.0),
            "risk_free_source": (risk_free.get("source"), "shibor_overnight"),
            "risk_free_day_count": (risk_free.get("day_count"), "actual_365"),
            "risk_free_alignment": (
                risk_free.get("interval_alignment"),
                "previous_exchange_close_to_current_exchange_close",
            ),
            "rank_universe": (
                rank.get("universe"),
                "final_coverage_eligible_prediction_pool",
            ),
            "rank_method": (rank.get("method"), "average_percentile"),
            "rank_range": (rank.get("range"), [-1.0, 1.0]),
        }
        failures = [
            f"{name}: got {actual!r}, expected {expected!r}"
            for name, (actual, expected) in required.items()
            if actual != expected
        ]
        if failures:
            raise ValueError(
                "Invalid Phase 3 label configuration: " + "; ".join(failures)
            )
        beta_window = int(labels["beta_window_exchange_days"])
        beta_minimum = int(labels["beta_minimum_observations"])
        if beta_window != 252 or beta_minimum != 120:
            raise ValueError(
                "Phase 3 beta must use a 252-day window and 120 observations"
            )
        phase3_contract = {
            "data": {
                key: data[key]
                for key in ["raw_root", "processed_root", "start_date", "end_date"]
            },
            "phase3_labels": labels,
        }
        contract_bytes = json.dumps(
            phase3_contract, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
        return cls(
            config_path=path,
            raw_root=Path(data["raw_root"]),
            processed_root=Path(data["processed_root"]),
            start_date=pd.Timestamp(str(data["start_date"])),
            end_date=pd.Timestamp(str(data["end_date"])),
            output_name=str(labels["output_name"]),
            beta_window=beta_window,
            beta_minimum=beta_minimum,
            market_proxy_name=str(proxy["name"]),
            config_hash=hashlib.sha256(contract_bytes).hexdigest(),
        )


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


def _load_matching_success(
    success: Path, settings: Phase3LabelSettings
) -> dict[str, object] | None:
    """Return a completed artifact only when it matches the frozen config."""

    if not success.exists():
        return None
    payload = json.loads(success.read_text(encoding="utf-8"))
    if payload.get("config_hash") != settings.config_hash:
        raise RuntimeError(
            f"stale Phase 3 artifact at {success}; rerun with --overwrite"
        )
    if payload.get("status") != "complete":
        raise RuntimeError(
            f"incomplete Phase 3 artifact at {success}; rerun with --overwrite"
        )
    return payload


def _load_shibor(raw_root: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for path in sorted((raw_root / "rates" / "shibor").glob("year=*/data.parquet")):
        frame = pd.read_parquet(path)
        if not frame.empty and {"date", "on"}.issubset(frame):
            parts.append(frame[["date", "on"]])
    if not parts:
        raise RuntimeError("SHIBOR overnight history is unavailable")
    rates = pd.concat(parts, ignore_index=True)
    rates["trade_date"] = pd.to_datetime(rates["date"], format="%Y%m%d")
    rates["annual_rate_decimal"] = pd.to_numeric(rates["on"], errors="coerce").div(100)
    return rates.sort_values("trade_date").drop_duplicates("trade_date", keep="last")


def _supplemental_raw_day(
    raw_root: Path,
    trade_date: pd.Timestamp,
    prior_adjusted_close: dict[str, float],
) -> pd.DataFrame:
    day = _raw_day(raw_root, trade_date)
    if day.empty:
        return pd.DataFrame(
            columns=[
                "ts_code",
                "trade_date",
                "ret_total",
                "market_equity_cny",
                "adj_close",
            ]
        )
    key = trade_date.strftime("%Y%m%d")
    basic_path = (
        raw_root / "market" / "daily_basic" / f"trade_date={key}" / "data.parquet"
    )
    basics = pd.read_parquet(basic_path, columns=["ts_code", "total_mv"])
    frame = day.merge(basics, on="ts_code", how="left", validate="one_to_one")
    frame["adj_close"] = frame["close"] * frame["adj_factor"]
    previous = frame["ts_code"].map(prior_adjusted_close)
    frame["ret_total"] = frame["adj_close"].div(previous).sub(1)
    frame["ret_total"] = frame["ret_total"].where(
        frame["ret_total"].between(-0.8, 10.0)
    )
    frame["market_equity_cny"] = frame["total_mv"] * 10_000.0
    return frame[
        ["ts_code", "trade_date", "ret_total", "market_equity_cny", "adj_close"]
    ]


def _append_market_proxy_days(
    frames: list[pd.DataFrame],
    *,
    prior_caps: dict[str, float],
    prior_adjusted_close: dict[str, float],
    delistings: dict[str, pd.Timestamp],
    output_rows: list[dict[str, object]],
) -> None:
    for frame in frames:
        if frame.empty:
            continue
        frame = frame.sort_values(["trade_date", "ts_code"], kind="stable")
        for trade_date, day in frame.groupby("trade_date", sort=True, observed=True):
            date = pd.Timestamp(trade_date)
            expired = [
                code
                for code in prior_caps
                if code in delistings and date > delistings[code]
            ]
            for code in expired:
                prior_caps.pop(code, None)
                prior_adjusted_close.pop(code, None)
            positive_weights = {
                code: weight
                for code, weight in prior_caps.items()
                if np.isfinite(weight) and weight > 0
            }
            denominator = float(sum(positive_weights.values()))
            codes = day["ts_code"].astype(str)
            weights = codes.map(positive_weights).astype(float)
            returns = pd.to_numeric(day["ret_total"], errors="coerce")
            valid = weights.gt(0) & returns.notna() & np.isfinite(returns)
            numerator = float((weights.loc[valid] * returns.loc[valid]).sum())
            market_return = numerator / denominator if denominator > 0 else np.nan
            output_rows.append(
                {
                    "trade_date": date,
                    "market_return_decimal": market_return,
                    "lagged_weight_cny": denominator,
                    "constituent_count": len(positive_weights),
                    "contributor_count": int(valid.sum()),
                }
            )
            for code, cap, adjusted_close in day[
                ["ts_code", "market_equity_cny", "adj_close"]
            ].itertuples(index=False, name=None):
                if pd.notna(cap) and np.isfinite(cap) and cap > 0:
                    prior_caps[str(code)] = float(cap)
                if pd.notna(adjusted_close) and np.isfinite(adjusted_close):
                    prior_adjusted_close[str(code)] = float(adjusted_close)


def build_broad_market_proxy(
    settings: Phase3LabelSettings, overwrite: bool = False
) -> dict[str, object]:
    """Build a frozen all-ordinary-A-share lagged-cap-weighted daily proxy."""

    output = (
        settings.processed_root / "market" / "phase3_broad_market" / "daily.parquet"
    )
    success = output.with_name("_SUCCESS.json")
    if not overwrite:
        completed = _load_matching_success(success, settings)
        if completed is not None:
            return completed
    schedule = exchange_rebalance_schedule_by_month(settings.raw_root)
    final_month = settings.end_date.to_period("M").strftime("%Y-%m")
    following_month = str(pd.Period(final_month, freq="M") + 1)
    if following_month not in schedule:
        raise RuntimeError(f"missing next rebalance schedule for {final_month}")
    required_end = schedule[following_month][1]
    stock_master = pd.read_parquet(
        settings.processed_root / "reference" / "stock_master.parquet",
        columns=["ts_code", "delist_date"],
    )
    delistings = (
        stock_master.loc[stock_master["delist_date"].notna()]
        .set_index("ts_code")["delist_date"]
        .map(pd.Timestamp)
        .to_dict()
    )
    prior_caps: dict[str, float] = {}
    prior_adjusted_close: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    daily_root = settings.processed_root / "market" / "daily"
    processed_paths = sorted(daily_root.glob("year=*/data.parquet"))
    processed_end = pd.NaT
    for path in processed_paths:
        frame = pd.read_parquet(
            path,
            columns=[
                "ts_code",
                "trade_date",
                "ret_total",
                "market_equity_cny",
                "adj_close",
            ],
        )
        if not frame.empty:
            candidate_end = pd.Timestamp(frame["trade_date"].max())
            processed_end = (
                candidate_end
                if pd.isna(processed_end)
                else max(candidate_end, processed_end)
            )
        _append_market_proxy_days(
            [frame],
            prior_caps=prior_caps,
            prior_adjusted_close=prior_adjusted_close,
            delistings=delistings,
            output_rows=rows,
        )
    calendar_path = (
        settings.raw_root / "reference" / "trade_cal" / "exchange=SSE" / "data.parquet"
    )
    calendar = pd.read_parquet(calendar_path)
    calendar["cal_date"] = pd.to_datetime(calendar["cal_date"], format="%Y%m%d")
    supplemental_dates = calendar.loc[
        calendar["is_open"].eq(1)
        & calendar["cal_date"].gt(processed_end)
        & calendar["cal_date"].le(required_end),
        "cal_date",
    ].sort_values()
    for date in supplemental_dates:
        frame = _supplemental_raw_day(
            settings.raw_root, pd.Timestamp(date), prior_adjusted_close
        )
        _append_market_proxy_days(
            [frame],
            prior_caps=prior_caps,
            prior_adjusted_close=prior_adjusted_close,
            delistings=delistings,
            output_rows=rows,
        )
    proxy = pd.DataFrame(rows).drop_duplicates("trade_date", keep="last")
    proxy = proxy.sort_values("trade_date").reset_index(drop=True)
    rates = _load_shibor(settings.raw_root)
    proxy = pd.merge_asof(
        proxy,
        rates[["trade_date", "annual_rate_decimal"]],
        on="trade_date",
        direction="backward",
        tolerance=pd.Timedelta(days=7),
    )
    gap_days = proxy["trade_date"].diff().dt.days.fillna(1).clip(lower=1)
    proxy["risk_free_return_decimal"] = (1.0 + proxy["annual_rate_decimal"]).pow(
        gap_days / 365.0
    ) - 1.0
    proxy["market_excess_return_decimal"] = (
        proxy["market_return_decimal"] - proxy["risk_free_return_decimal"]
    )
    proxy["market_proxy_name"] = settings.market_proxy_name
    _atomic_parquet(proxy, output)
    payload: dict[str, object] = {
        "status": "complete",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config_hash": settings.config_hash,
        "market_proxy_name": settings.market_proxy_name,
        "methodology": "all ordinary SH/SZ A shares, prior-observation total-market-cap weights, suspended daily return zero",
        "risk_free": "SHIBOR overnight, actual/365 exchange-close intervals",
        "start": proxy["trade_date"].min().date().isoformat(),
        "end": proxy["trade_date"].max().date().isoformat(),
        "required_end": required_end.date().isoformat(),
        "row_count": len(proxy),
        "missing_market_returns": int(proxy["market_return_decimal"].isna().sum()),
        "missing_risk_free_returns": int(
            proxy["risk_free_return_decimal"].isna().sum()
        ),
        "supplemental_raw_days": len(supplemental_dates),
        "output": output.as_posix(),
    }
    _atomic_json(payload, success)
    return payload


def rolling_beta_on_exchange_calendar(
    stock_returns: pd.Series,
    market_excess: pd.Series,
    risk_free: pd.Series,
    *,
    window: int = 252,
    minimum: int = 120,
) -> pd.DataFrame:
    """Estimate historical CAPM beta with an intercept on an exchange calendar."""

    y = stock_returns - risk_free
    x = market_excess
    valid = y.notna() & x.notna() & np.isfinite(y) & np.isfinite(x)
    xv = x.where(valid, 0.0)
    yv = y.where(valid, 0.0)
    count = valid.astype(int).rolling(window, min_periods=1).sum()
    sx = xv.rolling(window, min_periods=1).sum()
    sy = yv.rolling(window, min_periods=1).sum()
    sxx = xv.pow(2).rolling(window, min_periods=1).sum()
    sxy = xv.mul(yv).rolling(window, min_periods=1).sum()
    covariance_numerator = sxy - sx.mul(sy).div(count.where(count.gt(0)))
    variance_numerator = sxx - sx.pow(2).div(count.where(count.gt(0)))
    beta = covariance_numerator.div(variance_numerator)
    beta = beta.where(count.ge(minimum) & variance_numerator.gt(0))
    return pd.DataFrame({"beta_252d": beta, "beta_observations": count.astype("Int64")})


def build_historical_beta_panel(
    settings: Phase3LabelSettings, overwrite: bool = False
) -> dict[str, object]:
    """Build one historical beta per final-eligible security and signal month."""

    proxy_path = (
        settings.processed_root / "market" / "phase3_broad_market" / "daily.parquet"
    )
    if not proxy_path.exists():
        build_broad_market_proxy(settings)
    proxy = pd.read_parquet(proxy_path).set_index("trade_date").sort_index()
    output_root = settings.processed_root / "panels" / "phase3_beta"
    success = output_root / "_SUCCESS.json"
    if not overwrite:
        completed = _load_matching_success(success, settings)
        if completed is not None:
            return completed
    summaries: list[dict[str, object]] = []
    start_year = settings.start_date.year
    end_year = settings.end_date.year
    daily_root = settings.processed_root / "market" / "daily"
    for year in range(start_year, end_year + 1):
        output = output_root / f"year={year}" / "data.parquet"
        ranked_path = (
            settings.processed_root
            / "factors"
            / "jkp133_ranked"
            / f"year={year}"
            / "data.parquet"
        )
        targets = pd.read_parquet(
            ranked_path,
            columns=["security_id", "ts_code", "month", "month_end", "is_eligible"],
        )
        targets = targets.loc[targets["is_eligible"].fillna(False)].copy()
        history_parts: list[pd.DataFrame] = []
        for history_year in range(max(start_year, year - 2), year + 1):
            path = daily_root / f"year={history_year}" / "data.parquet"
            if path.exists():
                history_parts.append(
                    pd.read_parquet(
                        path, columns=["ts_code", "trade_date", "ret_total"]
                    )
                )
        history = (
            pd.concat(history_parts, ignore_index=True)
            if history_parts
            else pd.DataFrame(columns=["ts_code", "trade_date", "ret_total"])
        )
        history_by_code = {
            str(code): frame.set_index("trade_date").sort_index()
            for code, frame in history.groupby("ts_code", sort=False, observed=True)
        }
        rows: list[pd.DataFrame] = []
        for code, code_targets in targets.groupby("ts_code", sort=False, observed=True):
            stock = history_by_code.get(
                str(code), pd.DataFrame(columns=["ts_code", "ret_total"])
            )
            last_signal = pd.Timestamp(code_targets["month_end"].max())
            first_signal = pd.Timestamp(code_targets["month_end"].min())
            calendar = proxy.loc[
                (proxy.index <= last_signal)
                & (proxy.index >= first_signal - pd.Timedelta(days=550))
            ]
            stock_returns = stock["ret_total"].reindex(calendar.index)
            rolling = rolling_beta_on_exchange_calendar(
                stock_returns,
                calendar["market_excess_return_decimal"],
                calendar["risk_free_return_decimal"],
                window=settings.beta_window,
                minimum=settings.beta_minimum,
            )
            current = code_targets.copy()
            current["beta_252d"] = current["month_end"].map(rolling["beta_252d"])
            current["beta_observations"] = current["month_end"].map(
                rolling["beta_observations"]
            )
            missing_signal_dates = pd.DatetimeIndex(
                current["month_end"].dropna().unique()
            ).difference(calendar.index)
            if len(missing_signal_dates):
                raise RuntimeError(
                    f"{year} beta signal dates are absent from the exchange calendar: "
                    + ", ".join(
                        date.date().isoformat() for date in missing_signal_dates
                    )
                )
            positions = pd.Series(np.arange(len(calendar)), index=calendar.index)
            current["beta_window_end"] = current["month_end"]
            signal_positions = current["month_end"].map(positions).astype(int)
            start_positions = (
                signal_positions.sub(settings.beta_window - 1).clip(lower=0).astype(int)
            )
            current["beta_window_start"] = [
                calendar.index[position] for position in start_positions
            ]
            rows.append(current)
        result = (
            pd.concat(rows, ignore_index=True)
            if rows
            else targets.assign(
                beta_252d=np.nan,
                beta_observations=pd.Series(dtype="Int64"),
                beta_window_start=pd.NaT,
                beta_window_end=pd.NaT,
            )
        )
        _atomic_parquet(result, output)
        summaries.append(
            {
                "year": year,
                "status": "success",
                "rows": len(result),
                "valid_beta_rows": int(result["beta_252d"].notna().sum()),
            }
        )
    payload: dict[str, object] = {
        "status": "complete",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config_hash": settings.config_hash,
        "window_exchange_days": settings.beta_window,
        "minimum_observations": settings.beta_minimum,
        "market_proxy_name": settings.market_proxy_name,
        "years": summaries,
        "row_count": int(sum(int(item["rows"]) for item in summaries)),
        "valid_beta_rows": int(sum(int(item["valid_beta_rows"]) for item in summaries)),
    }
    _atomic_json(payload, success)
    return payload


def _compound(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce")
    if clean.empty or clean.isna().any() or not np.isfinite(clean).all():
        return np.nan
    return float((1.0 + clean).prod() - 1.0)


def _holding_proxy_returns(
    proxy: pd.DataFrame,
    entry_date: pd.Timestamp,
    exit_date: pd.Timestamp,
) -> tuple[float, float, int]:
    holding = proxy.loc[
        proxy["trade_date"].gt(entry_date) & proxy["trade_date"].le(exit_date)
    ]
    return (
        _compound(holding["market_return_decimal"]),
        _compound(holding["risk_free_return_decimal"]),
        len(holding),
    )


def adjusted_vwap_return(
    entry_vwap: pd.Series,
    entry_adj_factor: pd.Series,
    exit_vwap: pd.Series,
    exit_adj_factor: pd.Series,
) -> pd.Series:
    """Return the corporate-action-adjusted VWAP holding-period return."""

    return exit_vwap.mul(exit_adj_factor).div(entry_vwap.mul(entry_adj_factor)).sub(1)


def market_adjusted_alpha(
    stock_return: pd.Series,
    risk_free_return: float,
    beta: pd.Series,
    market_return: float,
) -> pd.Series:
    """Compute raw decimal CAPM alpha for the executable holding interval."""

    return stock_return.sub(risk_free_return).sub(
        beta.mul(market_return - risk_free_return)
    )


def _empty_label_frame(universe: pd.DataFrame) -> pd.DataFrame:
    """Give an empty eligible universe the complete stable label schema."""

    result = universe.copy()
    datetime_columns = [
        "signal_time",
        "entry_date",
        "exit_date",
        "label_realization_time",
    ]
    float_columns = [
        "entry_vwap",
        "entry_adj_factor",
        "exit_vwap",
        "exit_adj_factor",
        "market_proxy_return_decimal",
        "risk_free_return_decimal",
        "executable_return",
        "alpha_return_decimal",
        "alpha_rank",
        "target_rank",
    ]
    for column in datetime_columns:
        result[column] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns]")
    for column in float_columns:
        result[column] = pd.Series(np.nan, index=result.index, dtype=float)
    result["entry_buyable"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["exit_sellable"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["holding_exchange_days"] = pd.Series(
        pd.NA, index=result.index, dtype="Int64"
    )
    result["execution_status"] = pd.Series(
        "missing_execution_schedule", index=result.index, dtype="string"
    )
    result["label_status"] = pd.Series(
        "missing_execution_schedule", index=result.index, dtype="string"
    )
    return result


def build_phase3_alpha_labels(
    settings: Phase3LabelSettings, overwrite: bool = False
) -> dict[str, object]:
    """Build executable stock returns, CAPM alpha and monthly alpha ranks."""

    proxy_path = (
        settings.processed_root / "market" / "phase3_broad_market" / "daily.parquet"
    )
    if not proxy_path.exists():
        build_broad_market_proxy(settings)
    beta_root = settings.processed_root / "panels" / "phase3_beta"
    if not (beta_root / "_SUCCESS.json").exists():
        build_historical_beta_panel(settings)
    proxy = pd.read_parquet(proxy_path)
    schedule = exchange_rebalance_schedule_by_month(settings.raw_root)
    output_root = settings.processed_root / "panels" / settings.output_name
    success = output_root / "_SUCCESS.json"
    if not overwrite:
        completed = _load_matching_success(success, settings)
        if completed is not None:
            return completed
    cache: dict[pd.Timestamp, pd.DataFrame] = {}
    summaries: list[dict[str, object]] = []
    start_year = settings.start_date.year
    end_year = settings.end_date.year
    for year in range(start_year, end_year + 1):
        ranked_path = (
            settings.processed_root
            / "factors"
            / "jkp133_ranked"
            / f"year={year}"
            / "data.parquet"
        )
        universe = pd.read_parquet(
            ranked_path,
            columns=[
                "security_id",
                "ts_code",
                "month",
                "month_end",
                "is_eligible",
                "factor_coverage",
            ],
        )
        universe = universe.loc[universe["is_eligible"].fillna(False)].copy()
        beta = pd.read_parquet(beta_root / f"year={year}" / "data.parquet")
        universe = universe.merge(
            beta[
                [
                    "security_id",
                    "ts_code",
                    "month",
                    "beta_252d",
                    "beta_observations",
                    "beta_window_start",
                    "beta_window_end",
                ]
            ],
            on=["security_id", "ts_code", "month"],
            how="left",
            validate="one_to_one",
        )
        signal_dates = pd.DatetimeIndex(universe["month_end"].dropna().unique())
        missing_signal_dates = signal_dates.difference(proxy["trade_date"])
        if len(missing_signal_dates):
            raise RuntimeError(
                "eligible signal dates are absent from the frozen market proxy: "
                + ", ".join(date.date().isoformat() for date in missing_signal_dates)
            )
        parts: list[pd.DataFrame] = []
        for month, current in universe.groupby("month", sort=True, observed=True):
            next_month = str(pd.Period(month, freq="M") + 1)
            current_schedule = schedule.get(month)
            next_schedule = schedule.get(next_month)
            if current_schedule is None or next_schedule is None:
                current = current.assign(
                    signal_time=pd.NaT,
                    entry_date=pd.NaT,
                    exit_date=pd.NaT,
                    label_realization_time=pd.NaT,
                    executable_return=np.nan,
                    alpha_return_decimal=np.nan,
                    alpha_rank=np.nan,
                    target_rank=np.nan,
                    execution_status="missing_execution_schedule",
                    label_status="missing_execution_schedule",
                )
                parts.append(current)
                continue
            signal_date, entry_date = current_schedule
            _, exit_date = next_schedule
            observed_signal_dates = (
                pd.to_datetime(current["month_end"]).dropna().unique()
            )
            if (
                len(observed_signal_dates) != 1
                or pd.Timestamp(observed_signal_dates[0]) != signal_date
            ):
                raise RuntimeError(
                    f"{month} panel month_end is not the actual exchange signal day"
                )
            if entry_date not in cache:
                cache[entry_date] = _raw_day(settings.raw_root, entry_date)
            if exit_date not in cache:
                cache[exit_date] = _raw_day(settings.raw_root, exit_date)
            while len(cache) > 6:
                oldest = min(cache)
                if oldest not in {entry_date, exit_date}:
                    cache.pop(oldest)
                else:
                    break
            entry = cache[entry_date][
                ["ts_code", "vwap", "adj_factor", "buyable"]
            ].rename(
                columns={
                    "vwap": "entry_vwap",
                    "adj_factor": "entry_adj_factor",
                    "buyable": "entry_buyable",
                }
            )
            exit_frame = cache[exit_date][
                ["ts_code", "vwap", "adj_factor", "sellable"]
            ].rename(
                columns={
                    "vwap": "exit_vwap",
                    "adj_factor": "exit_adj_factor",
                    "sellable": "exit_sellable",
                }
            )
            current = current.merge(
                entry, on="ts_code", how="left", validate="one_to_one"
            )
            current = current.merge(
                exit_frame, on="ts_code", how="left", validate="one_to_one"
            )
            current["signal_time"] = signal_date + pd.Timedelta(hours=15)
            current["entry_date"] = entry_date
            current["exit_date"] = exit_date
            current["label_realization_time"] = exit_date + pd.Timedelta(hours=15)
            market_return, risk_free_return, holding_days = _holding_proxy_returns(
                proxy, entry_date, exit_date
            )
            current["market_proxy_return_decimal"] = market_return
            current["risk_free_return_decimal"] = risk_free_return
            current["holding_exchange_days"] = holding_days
            entry_ok = (
                current["entry_buyable"].eq(True)
                & current["entry_vwap"].gt(0)
                & current["entry_adj_factor"].gt(0)
            )
            exit_ok = (
                current["exit_sellable"].eq(True)
                & current["exit_vwap"].gt(0)
                & current["exit_adj_factor"].gt(0)
            )
            executable = entry_ok & exit_ok
            current["execution_status"] = np.select(
                [~entry_ok, entry_ok & ~exit_ok],
                ["entry_not_executable", "exit_not_executable"],
                default="executable",
            )
            current["executable_return"] = np.nan
            current.loc[executable, "executable_return"] = adjusted_vwap_return(
                current.loc[executable, "entry_vwap"],
                current.loc[executable, "entry_adj_factor"],
                current.loc[executable, "exit_vwap"],
                current.loc[executable, "exit_adj_factor"],
            )
            usable = (
                executable
                & current["beta_252d"].notna()
                & np.isfinite(market_return)
                & np.isfinite(risk_free_return)
                & (holding_days > 0)
            )
            current["alpha_return_decimal"] = np.nan
            current.loc[usable, "alpha_return_decimal"] = market_adjusted_alpha(
                current.loc[usable, "executable_return"],
                risk_free_return,
                current.loc[usable, "beta_252d"],
                market_return,
            )
            current["alpha_rank"] = rank_executable_returns(
                current["alpha_return_decimal"]
            )
            current["target_rank"] = current["alpha_rank"]
            current["label_status"] = np.select(
                [
                    ~entry_ok,
                    entry_ok & ~exit_ok,
                    executable & current["beta_252d"].isna(),
                    executable
                    & current["beta_252d"].notna()
                    & (~np.isfinite(market_return) | ~np.isfinite(risk_free_return)),
                ],
                [
                    "entry_not_executable",
                    "exit_not_executable",
                    "missing_historical_beta",
                    "missing_market_or_risk_free_return",
                ],
                default="usable_alpha_label",
            )
            parts.append(current)
        result = (
            pd.concat(parts, ignore_index=True)
            if parts
            else _empty_label_frame(universe)
        )
        output = output_root / f"year={year}" / "data.parquet"
        _atomic_parquet(result, output)
        summaries.append(
            {
                "year": year,
                "status": "success",
                "rows": len(result),
                "execution_rows": int(result["executable_return"].notna().sum()),
                "usable_alpha_rows": int(result["alpha_return_decimal"].notna().sum()),
                "status_counts": {
                    str(key): int(value)
                    for key, value in result["label_status"].value_counts().items()
                },
            }
        )
    payload: dict[str, object] = {
        "status": "complete",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config_hash": settings.config_hash,
        "label_definition": "market-adjusted alpha from next-trading-day adjusted VWAP to next-rebalance adjusted VWAP",
        "alpha_formula": "(R_stock-R_f)-beta_252d*(R_market-R_f)",
        "market_proxy_name": settings.market_proxy_name,
        "beta_window_exchange_days": settings.beta_window,
        "beta_minimum_observations": settings.beta_minimum,
        "quantile_target": "alpha_return_decimal_unstandardized",
        "rank_target": "2*average_percentile_rank(alpha)-1 within final eligible pool",
        "total_return_adjustment": "unadjusted VWAP times contemporaneous adj_factor",
        "nonexecution_policy": "missing label",
        "years": summaries,
        "row_count": int(sum(int(item["rows"]) for item in summaries)),
        "execution_rows": int(sum(int(item["execution_rows"]) for item in summaries)),
        "usable_alpha_rows": int(
            sum(int(item["usable_alpha_rows"]) for item in summaries)
        ),
    }
    _atomic_json(payload, success)
    return payload
