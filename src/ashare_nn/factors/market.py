# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Market, liquidity, momentum and local risk-model factors for JKP133."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_monthly_base(processed_root: Path) -> pd.DataFrame:
    paths = sorted(
        (processed_root / "market" / "monthly_base").glob("year=*/data.parquet")
    )
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def load_accounting_columns(processed_root: Path, columns: list[str]) -> pd.DataFrame:
    paths = sorted(
        (processed_root / "factors" / "accounting_raw").glob("year=*/data.parquet")
    )
    keys = ["ts_code", "month", *columns]
    return pd.concat(
        [pd.read_parquet(path, columns=keys) for path in paths], ignore_index=True
    )


def _weighted_return(frame: pd.DataFrame, group_columns: list[str]) -> pd.Series:
    valid = frame["ret_total"].notna() & frame["formation_weight"].gt(0)
    subset = frame.loc[valid].copy()
    subset["weighted_return"] = subset["ret_total"] * subset["formation_weight"]
    grouped = subset.groupby(group_columns, observed=True, sort=False)
    return grouped["weighted_return"].sum().div(grouped["formation_weight"].sum())


def _portfolio_labels(formation: pd.DataFrame) -> pd.DataFrame:
    formation = formation.loc[formation["is_eligible"]].copy()
    labeled: list[pd.DataFrame] = []
    for _, month in formation.groupby("month", observed=True, sort=False):
        month = month.copy()
        size_median = month["market_equity_cny"].median()
        month["size_group"] = np.where(
            month["market_equity_cny"].le(size_median), "S", "B"
        )
        for source, target, reverse in (
            ("be_me", "bm_group", False),
            ("at_gr1", "inv_group", True),
            ("gp_at", "prof_group", False),
        ):
            low = month[source].quantile(0.30)
            high = month[source].quantile(0.70)
            labels = np.select(
                [month[source].le(low), month[source].ge(high)],
                ["L", "H"],
                default="M",
            )
            if reverse:
                labels = np.where(labels == "L", "C", np.where(labels == "H", "A", "N"))
            elif target == "prof_group":
                labels = np.where(labels == "L", "W", np.where(labels == "H", "R", "N"))
            month[target] = labels
        month["ff3_portfolio"] = month["size_group"] + month["bm_group"]
        month["inv_portfolio"] = month["size_group"] + month["inv_group"]
        month["prof_portfolio"] = month["size_group"] + month["prof_group"]
        month["formation_weight"] = month["market_equity_cny"]
        labeled.append(month)
    return pd.concat(labeled, ignore_index=True)


def _portfolio_spread(
    pivot: pd.DataFrame, positive: list[str], negative: list[str]
) -> pd.Series:
    positive_columns = [column for column in positive if column in pivot]
    negative_columns = [column for column in negative if column in pivot]
    if not positive_columns or not negative_columns:
        return pd.Series(np.nan, index=pivot.index)
    return pivot[positive_columns].mean(axis=1) - pivot[negative_columns].mean(axis=1)


def build_daily_local_factor_returns(processed_root: Path) -> pd.DataFrame:
    """Build China-local daily FF3 and q-style factors from lagged monthly sorts."""
    monthly = load_monthly_base(processed_root)
    accounting = load_accounting_columns(processed_root, ["be_me", "at_gr1", "gp_at"])
    formation = monthly.merge(
        accounting, on=["ts_code", "month"], how="left", validate="one_to_one"
    )
    formation = _portfolio_labels(formation)
    formation["holding_month"] = (
        pd.PeriodIndex(formation["month"], freq="M") + 1
    ).astype(str)
    labels = formation[
        [
            "ts_code",
            "holding_month",
            "formation_weight",
            "ff3_portfolio",
            "inv_portfolio",
            "prof_portfolio",
        ]
    ]
    yearly_results: list[pd.DataFrame] = []
    for path in sorted(
        (processed_root / "market" / "daily").glob("year=*/data.parquet")
    ):
        daily = pd.read_parquet(
            path,
            columns=["ts_code", "trade_date", "ret_total"],
        )
        daily["holding_month"] = daily["trade_date"].dt.to_period("M").astype(str)
        daily = daily.merge(
            labels,
            on=["ts_code", "holding_month"],
            how="inner",
            validate="many_to_one",
        )
        market = _weighted_return(daily, ["trade_date"]).rename("mkt")
        ff3 = _weighted_return(daily, ["trade_date", "ff3_portfolio"]).unstack()
        investment = _weighted_return(daily, ["trade_date", "inv_portfolio"]).unstack()
        profitability = _weighted_return(
            daily, ["trade_date", "prof_portfolio"]
        ).unstack()
        result = market.to_frame()
        result["smb_ff3"] = _portfolio_spread(
            ff3, ["SL", "SM", "SH"], ["BL", "BM", "BH"]
        )
        result["hml"] = _portfolio_spread(ff3, ["SH", "BH"], ["SL", "BL"])
        smb_investment = _portfolio_spread(
            investment, ["SC", "SN", "SA"], ["BC", "BN", "BA"]
        )
        smb_profitability = _portfolio_spread(
            profitability, ["SW", "SN", "SR"], ["BW", "BN", "BR"]
        )
        result["smb_hxz"] = pd.concat([smb_investment, smb_profitability], axis=1).mean(
            axis=1
        )
        result["inv"] = _portfolio_spread(investment, ["SC", "BC"], ["SA", "BA"])
        result["roe"] = _portfolio_spread(profitability, ["SR", "BR"], ["SW", "BW"])
        yearly_results.append(result.reset_index())
    factors = pd.concat(yearly_results, ignore_index=True).sort_values("trade_date")
    rates = []
    for path in sorted(
        (
            processed_root.parent.parent / "raw" / "jkp139_tushare" / "rates" / "shibor"
        ).glob("year=*/data.parquet")
    ):
        rate = pd.read_parquet(path)
        if not rate.empty:
            rates.append(rate[["date", "on"]])
    if rates:
        shibor = pd.concat(rates, ignore_index=True)
        shibor["trade_date"] = pd.to_datetime(shibor["date"], format="%Y%m%d")
        shibor = shibor.sort_values("trade_date").drop_duplicates(
            "trade_date", keep="last"
        )
        factors = pd.merge_asof(
            factors.sort_values("trade_date"),
            shibor[["trade_date", "on"]],
            on="trade_date",
            direction="backward",
            tolerance=pd.Timedelta(days=7),
        )
        factors["rf"] = factors["on"].div(100.0 * 365.0)
        factors = factors.drop(columns="on")
    else:
        factors["rf"] = np.nan
    factors["mkt_excess"] = factors["mkt"] - factors["rf"]
    # Dimson's lead and lag are defined inside the estimation month.  A global
    # shift would leak the first return of the following month into the last
    # signal-day observation.
    factor_month = factors["trade_date"].dt.to_period("M")
    factors["mkt_lag1"] = factors.groupby(factor_month, observed=True)[
        "mkt_excess"
    ].shift(1)
    factors["mkt_lead1"] = factors.groupby(factor_month, observed=True)[
        "mkt_excess"
    ].shift(-1)
    return factors


def compute_monthly_direct_factors(monthly: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly size, price, issuance, momentum and seasonality factors."""
    frame = monthly.sort_values(["ts_code", "month_end"], kind="stable").copy()
    groups = frame.groupby("ts_code", sort=False, observed=True)
    factor = pd.DataFrame(index=frame.index)
    market_start = pd.to_datetime(
        frame.get("first_valid_market_obs", pd.Series(pd.NaT, index=frame.index))
    )
    accounting_start = pd.to_datetime(
        frame.get("first_accounting_obs", pd.Series(pd.NaT, index=frame.index))
    ) - pd.DateOffset(months=12)
    strict_start = pd.concat([market_start, accounting_start], axis=1).min(axis=1)
    fallback_start = groups["stock_month_end_trade_date"].transform("min")
    strict_start = strict_start.fillna(fallback_start)
    start_period = pd.PeriodIndex(strict_start, freq="M")
    end_period = pd.PeriodIndex(frame["month_end"], freq="M")
    age = pd.Series(
        end_period.astype("int64") - start_period.astype("int64"),
        index=frame.index,
        dtype=float,
    ).div(12.0)
    factor["age"] = age.where(strict_start.notna() & frame["month_end"].notna())
    factor["market_equity"] = frame["market_equity_cny"]
    factor["prc"] = frame["close"]
    adjusted_shares = frame["total_share_shares"] * frame["adj_factor"]
    factor["chcsho_12m"] = (
        adjusted_shares.div(
            adjusted_shares.groupby(frame["ts_code"], sort=False).shift(12)
        )
        - 1
    )
    factor["ret_1_0"] = frame["ret_1_0_raw"]
    shifted = groups["ret_1_0_raw"].shift(1)
    for code, window in (
        ("ret_3_1", 2),
        ("ret_6_1", 5),
        ("ret_9_1", 8),
        ("ret_12_1", 11),
    ):
        factor[code] = shifted.groupby(frame["ts_code"], sort=False).transform(
            lambda values, size=window: (
                (1 + values).rolling(size, min_periods=size).apply(np.prod, raw=True)
                - 1
            )
        )
    shifted7 = groups["ret_1_0_raw"].shift(7)
    factor["ret_12_7"] = shifted7.groupby(frame["ts_code"], sort=False).transform(
        lambda values: (
            (1 + values).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1
        )
    )
    factor["seas_1_1an"] = groups["ret_1_0_raw"].shift(11)
    recent_nonannual = groups["ret_1_0_raw"].transform(
        lambda values: values.rolling(11, min_periods=11).mean()
    )
    factor["seas_1_1na"] = recent_nonannual.where(
        groups["ret_1_0_raw"].shift(11).notna()
    )
    market_lag = groups["market_equity_cny"].shift(12)
    return_12 = groups["ret_1_0_raw"].transform(
        lambda values: (
            (1 + values).rolling(12, min_periods=12).apply(np.prod, raw=True) - 1
        )
    )
    factor["eqnpo_12m"] = np.log1p(return_12) - np.log(
        frame["market_equity_cny"].div(market_lag)
    )
    return factor


def _ols_residual(
    y: np.ndarray, x: np.ndarray, minimum: int
) -> tuple[np.ndarray, np.ndarray] | None:
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    if valid.sum() < minimum:
        return None
    yv = y[valid]
    xv = np.column_stack([np.ones(valid.sum()), x[valid]])
    beta, *_ = np.linalg.lstsq(xv, yv, rcond=None)
    return yv - xv @ beta, beta


def _skew(values: np.ndarray) -> float:
    if len(values) < 3:
        return np.nan
    centered = values - values.mean()
    scale = np.sqrt(np.mean(centered**2))
    return float(np.mean(centered**3) / scale**3) if scale > 0 else np.nan


def _finite_sample_residual_std(residual: np.ndarray, parameter_count: int) -> float:
    """JKP residual volatility: sqrt(RMSE^2 * edf / (edf + 1))."""
    edf = len(residual) - parameter_count
    if edf <= 0:
        return np.nan
    return float(np.sqrt(np.sum(residual**2) / (edf + 1)))


def _window_metrics(window: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    last126 = window.tail(126)
    last21 = window.tail(21)
    last252 = window.tail(252)
    valid_ami = last126["ret_total"].notna() & last126["amount_cny"].gt(0)
    result["ami_126d"] = (
        float(
            (
                last126.loc[valid_ami, "ret_total"].abs()
                / last126.loc[valid_ami, "amount_cny"]
            ).mean()
            * 1e6
        )
        if valid_ami.sum() >= 60
        else np.nan
    )
    amount = last126["amount_cny"].dropna()
    result["dolvol_126d"] = float(amount.mean()) if len(amount) >= 60 else np.nan
    result["dolvol_var_126d"] = (
        float(amount.std(ddof=1) / amount.mean())
        if len(amount) >= 60 and amount.mean() > 0
        else np.nan
    )
    valid_excess21 = last21["ret_total"].notna() & last21["rf"].notna()
    ret21 = last21.loc[valid_excess21, "ret_total"]
    result["rmax1_21d"] = float(ret21.max()) if len(ret21) >= 15 else np.nan
    result["rmax5_21d"] = (
        float(ret21.nlargest(5).mean()) if len(ret21) >= 15 else np.nan
    )
    excess21 = (
        last21.loc[valid_excess21, "ret_total"] - last21.loc[valid_excess21, "rf"]
    )
    result["rskew_21d"] = _skew(excess21.to_numpy()) if len(excess21) >= 15 else np.nan
    result["rvol_21d"] = float(excess21.std(ddof=1)) if len(excess21) >= 15 else np.nan
    excess252 = (last252["ret_total"] - last252["rf"]).dropna()
    rvol252 = float(excess252.std(ddof=1)) if len(excess252) >= 120 else np.nan
    result["rmax5_rvol_21d"] = result["rmax5_21d"] / rvol252 if rvol252 > 0 else np.nan
    high = last252["adj_close"].max()
    result["prc_highprc_252d"] = (
        float(window["adj_close"].iloc[-1] / high)
        if len(excess252) >= 120 and high > 0
        else np.nan
    )
    turnover = last126["turnover"].dropna()
    result["turnover_126d"] = float(turnover.mean()) if len(turnover) >= 60 else np.nan
    result["turnover_var_126d"] = (
        float(turnover.std(ddof=1) / turnover.mean())
        if len(turnover) >= 60 and turnover.mean() > 0
        else np.nan
    )
    for days, minimum in ((21, 15), (126, 60), (252, 120)):
        subset = window.tail(days)
        if len(subset) >= minimum:
            result[f"zero_trades_{days}d"] = float(21 * subset["is_zero_volume"].mean())
            result[f"_mean_turnover_{days}d"] = float(subset["turnover"].mean())
        else:
            result[f"zero_trades_{days}d"] = np.nan
            result[f"_mean_turnover_{days}d"] = np.nan
    y21 = (last21["ret_total"] - last21["rf"]).to_numpy()
    capm21 = _ols_residual(y21, last21[["mkt_excess"]].to_numpy(), 15)
    if capm21:
        residual, _ = capm21
        result["iskew_capm_21d"] = _skew(residual)
        result["ivol_capm_21d"] = _finite_sample_residual_std(residual, 2)
        market = last21.loc[
            np.isfinite(y21) & last21["mkt_excess"].notna().to_numpy(), "mkt_excess"
        ].to_numpy()
        centered = market - market.mean()
        denominator = np.sqrt(np.mean(residual**2)) * np.mean(centered**2)
        result["coskew_21d"] = (
            float(np.mean(residual * centered**2) / denominator)
            if denominator > 0
            else np.nan
        )
    else:
        result.update(
            {"iskew_capm_21d": np.nan, "ivol_capm_21d": np.nan, "coskew_21d": np.nan}
        )
    dimson = _ols_residual(
        y21,
        last21[["mkt_lag1", "mkt_excess", "mkt_lead1"]].to_numpy(),
        14,
    )
    result["beta_dimson_21d"] = float(dimson[1][1:].sum()) if dimson else np.nan
    capm252 = _ols_residual(
        (last252["ret_total"] - last252["rf"]).to_numpy(),
        last252[["mkt_excess"]].to_numpy(),
        120,
    )
    result["ivol_capm_252d"] = (
        _finite_sample_residual_std(capm252[0], 2) if capm252 else np.nan
    )
    down = last252["mkt_excess"].lt(0)
    downside = _ols_residual(
        (last252.loc[down, "ret_total"] - last252.loc[down, "rf"]).to_numpy(),
        last252.loc[down, ["mkt_excess"]].to_numpy(),
        60,
    )
    result["betadown_252d"] = float(downside[1][1]) if downside else np.nan
    for suffix, columns in (
        ("ff3", ["mkt_excess", "smb_ff3", "hml"]),
        ("hxz4", ["mkt_excess", "smb_hxz", "roe", "inv"]),
    ):
        regression = _ols_residual(y21, last21[columns].to_numpy(), 15)
        result[f"iskew_{suffix}_21d"] = _skew(regression[0]) if regression else np.nan
        result[f"ivol_{suffix}_21d"] = (
            _finite_sample_residual_std(regression[0], len(columns) + 1)
            if regression
            else np.nan
        )
    return result


def compute_daily_rolling_snapshots(
    daily: pd.DataFrame, month_ends: pd.DataFrame, factor_returns: pd.DataFrame
) -> pd.DataFrame:
    """Evaluate rolling daily definitions only at actual stock month-ends."""
    factor_columns = [column for column in factor_returns if column != "trade_date"]
    factor_by_date = factor_returns.set_index("trade_date")
    market_calendar = pd.DatetimeIndex(np.sort(daily["trade_date"].dropna().unique()))
    calendar_frame = pd.DataFrame({"trade_date": market_calendar})
    calendar_frame["month"] = calendar_frame["trade_date"].dt.to_period("M").astype(str)
    month_end_by_month = calendar_frame.groupby("month", observed=True)[
        "trade_date"
    ].max()
    target_columns = ["ts_code", "month"]
    if "is_eligible" in month_ends:
        target_columns.append("is_eligible")
    month_ends = month_ends[target_columns].drop_duplicates().copy()
    if "is_eligible" not in month_ends:
        month_ends["is_eligible"] = False
    month_ends["target_trade_date"] = month_ends["month"].map(month_end_by_month)
    targets = {
        code: group[["month", "target_trade_date", "is_eligible"]]
        .dropna(subset=["target_trade_date"])
        .drop_duplicates()
        .sort_values("target_trade_date")
        for code, group in month_ends.groupby("ts_code", sort=False, observed=True)
    }
    rows: list[dict[str, object]] = []
    for code, stock in daily.groupby("ts_code", sort=False, observed=True):
        stock = stock.sort_values("trade_date", kind="stable").reset_index(drop=True)
        code_targets = targets.get(code)
        if code_targets is None or code_targets.empty:
            continue
        if not code_targets["is_eligible"].fillna(False).any():
            rows.extend(
                {
                    "ts_code": code,
                    "month": month,
                    "is_eligible": False,
                }
                for month in code_targets["month"]
            )
            continue
        last_target = code_targets["target_trade_date"].max()
        calendar = market_calendar[
            market_calendar.to_series()
            .between(stock["trade_date"].min(), last_target)
            .to_numpy()
        ]
        stock = stock.set_index("trade_date").reindex(calendar)
        missing_trade = stock["ts_code"].isna()
        stock["ts_code"] = code
        stock.loc[missing_trade, ["amount_cny", "turnover"]] = 0.0
        zero_volume = stock["is_zero_volume"].astype("boolean")
        stock["is_zero_volume"] = zero_volume.fillna(
            pd.Series(missing_trade, index=stock.index, dtype="boolean")
        ).astype(bool)
        stock["adj_close"] = stock["adj_close"].ffill()
        aligned_factors = factor_by_date.reindex(calendar)
        stock[factor_columns] = aligned_factors[factor_columns]
        stock = stock.rename_axis("trade_date").reset_index()
        positions = {
            date: position for position, date in enumerate(stock["trade_date"])
        }
        for month, date, is_eligible in code_targets[
            ["month", "target_trade_date", "is_eligible"]
        ].itertuples(index=False):
            row: dict[str, object] = {
                "ts_code": code,
                "month": month,
                "is_eligible": bool(is_eligible),
            }
            if not bool(is_eligible):
                rows.append(row)
                continue
            position = positions.get(date)
            if position is None:
                continue
            window = stock.iloc[max(0, position - 251) : position + 1]
            row.update(_window_metrics(window))
            rows.append(row)
    metric_columns = [
        "ami_126d",
        "dolvol_126d",
        "dolvol_var_126d",
        "rmax1_21d",
        "rmax5_21d",
        "rskew_21d",
        "rvol_21d",
        "rmax5_rvol_21d",
        "prc_highprc_252d",
        "turnover_126d",
        "turnover_var_126d",
        "iskew_capm_21d",
        "ivol_capm_21d",
        "coskew_21d",
        "beta_dimson_21d",
        "ivol_capm_252d",
        "betadown_252d",
        "iskew_ff3_21d",
        "ivol_ff3_21d",
        "iskew_hxz4_21d",
        "ivol_hxz4_21d",
        *[f"zero_trades_{days}d" for days in (21, 126, 252)],
        *[f"_mean_turnover_{days}d" for days in (21, 126, 252)],
    ]
    result = pd.DataFrame(rows).reindex(
        columns=["ts_code", "month", "is_eligible", *metric_columns]
    )
    for days in (21, 126, 252):
        code = f"zero_trades_{days}d"
        turnover_code = f"_mean_turnover_{days}d"
        tie_breaker = pd.Series(np.nan, index=result.index, dtype=float)
        eligible = result["is_eligible"]
        tie_breaker.loc[eligible] = (
            result.loc[eligible]
            .groupby("month", observed=True)[turnover_code]
            .rank(method="average", pct=True)
        )
        result[code] = result[code] + tie_breaker.div(100)
    return result.drop(
        columns=["is_eligible", *[f"_mean_turnover_{days}d" for days in (21, 126, 252)]]
    )
