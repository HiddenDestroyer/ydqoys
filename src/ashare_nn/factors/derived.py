# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Corporate-event, composite and residual-momentum factors for JKP133."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_corporate_monthly(raw_root: Path) -> pd.DataFrame:
    dividend_frames: list[pd.DataFrame] = []
    for path in sorted(
        (raw_root / "corporate" / "dividend").glob("ts_code=*/data.parquet")
    ):
        # Some successful Tushare partitions are legitimate empty tables with
        # no physical columns.  Read first, then project, so those partitions
        # do not make PyArrow reject the requested column list.
        frame = pd.read_parquet(path)
        required = ["ts_code", "div_proc", "cash_div", "cash_div_tax", "ex_date"]
        if not frame.empty and set(required).issubset(frame.columns):
            dividend_frames.append(frame[required])
    if dividend_frames:
        dividends = pd.concat(dividend_frames, ignore_index=True)
        dividends = dividends.loc[
            dividends["div_proc"].astype("string").eq("\u5b9e\u65bd")
        ].copy()
        dividends["event_date"] = pd.to_datetime(
            dividends["ex_date"], format="%Y%m%d", errors="coerce"
        )
        dividends["cash_div_per_share"] = dividends["cash_div"].fillna(
            dividends["cash_div_tax"]
        )
        dividends["month"] = dividends["event_date"].dt.to_period("M").astype(str)
        dividend_monthly = (
            dividends.loc[dividends["event_date"].notna()]
            .groupby(["ts_code", "month"], observed=True, as_index=False)[
                "cash_div_per_share"
            ]
            .sum()
        )
    else:
        dividend_monthly = pd.DataFrame(
            columns=["ts_code", "month", "cash_div_per_share"]
        )

    repurchase_frames = []
    for path in sorted(
        (raw_root / "corporate" / "repurchase_by_month").glob("month=*/data.parquet")
    ):
        frame = pd.read_parquet(path)
        if not frame.empty:
            repurchase_frames.append(frame)
    repurchases = (
        pd.concat(repurchase_frames, ignore_index=True)
        if repurchase_frames
        else pd.DataFrame(columns=["ts_code", "proc", "end_date", "ann_date", "amount"])
    )
    repurchases = repurchases.loc[
        repurchases["proc"].astype("string").str.contains("\u5b8c\u6210", na=False)
    ].copy()
    repurchases["event_date"] = pd.to_datetime(
        repurchases["end_date"].fillna(repurchases["ann_date"]),
        format="%Y%m%d",
        errors="coerce",
    )
    repurchases["month"] = repurchases["event_date"].dt.to_period("M").astype(str)
    repurchase_monthly = (
        repurchases.loc[repurchases["event_date"].notna()]
        .groupby(["ts_code", "month"], observed=True, as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "repurchase_amount_cny"})
    )
    return dividend_monthly.merge(
        repurchase_monthly, on=["ts_code", "month"], how="outer"
    )


def _compound(values: pd.Series) -> float:
    clean = values.dropna().to_numpy(dtype=float)
    return float(np.prod(1 + clean) - 1) if len(clean) else np.nan


def monthly_local_factor_returns(daily: pd.DataFrame) -> pd.DataFrame:
    daily = daily.copy()
    daily["month"] = daily["trade_date"].dt.to_period("M").astype(str)
    columns = ["mkt_excess", "smb_ff3", "hml", "rf"]
    monthly = (
        daily.groupby("month", observed=True)[columns].agg(_compound).reset_index()
    )
    return monthly


def _residual_momentum(
    monthly: pd.DataFrame, factor_returns: pd.DataFrame
) -> pd.DataFrame:
    frame = monthly[["ts_code", "month", "ret_1_0"]].merge(
        factor_returns, on="month", how="left", validate="many_to_one"
    )
    frame = frame.sort_values(["ts_code", "month"], kind="stable")
    output = frame[["ts_code", "month"]].copy()
    output["resff3_12_1"] = np.nan
    output["resff3_6_1"] = np.nan
    for code, stock in frame.groupby("ts_code", sort=False, observed=True):
        original_indexes = stock.index.to_numpy()
        periods = pd.PeriodIndex(stock["month"], freq="M")
        full_periods = pd.period_range(periods.min(), periods.max(), freq="M")
        stock = stock.assign(_period=periods).set_index("_period").reindex(full_periods)
        stock["ts_code"] = code
        y = (stock["ret_1_0"] - stock["rf"]).to_numpy(dtype=float)
        x = stock[["mkt_excess", "smb_ff3", "hml"]].to_numpy(dtype=float)
        output_index = pd.Series(original_indexes, index=periods)
        for position in range(24, len(stock)):
            current_period = full_periods[position]
            if current_period not in output_index.index:
                continue
            start = max(0, position - 36)
            sample_y = y[start:position]
            sample_x = x[start:position]
            valid = np.isfinite(sample_y) & np.isfinite(sample_x).all(axis=1)
            if valid.sum() < 24:
                continue
            design = np.column_stack([np.ones(valid.sum()), sample_x[valid]])
            beta, *_ = np.linalg.lstsq(design, sample_y[valid], rcond=None)
            residual = np.full(len(sample_y), np.nan, dtype=float)
            residual[valid] = sample_y[valid] - design @ beta
            destination = int(output_index.loc[current_period])
            for months, code in ((12, "resff3_12_1"), (6, "resff3_6_1")):
                tail = residual[-months:]
                if len(tail) != months or not np.isfinite(tail).all():
                    continue
                scale = tail.std(ddof=1)
                if scale > 0:
                    output.loc[destination, code] = tail.mean() / scale
    return output


def _zscore(values: pd.Series) -> pd.Series:
    scale = values.std(ddof=0)
    if not np.isfinite(scale) or scale == 0:
        return pd.Series(np.nan, index=values.index)
    return (values - values.mean()) / scale


def compute_derived_factors(
    monthly: pd.DataFrame,
    accounting: pd.DataFrame,
    corporate: pd.DataFrame,
    daily_factor_returns: pd.DataFrame,
) -> pd.DataFrame:
    frame = monthly.merge(
        accounting, on=["ts_code", "month"], how="left", validate="one_to_one"
    ).merge(corporate, on=["ts_code", "month"], how="left", validate="one_to_one")
    frame = frame.sort_values(["ts_code", "month_end"], kind="stable")
    frame["cash_div_per_share"] = frame["cash_div_per_share"].fillna(0)
    frame["repurchase_amount_cny"] = frame["repurchase_amount_cny"].fillna(0)
    frame["dividend_amount_cny"] = (
        frame["cash_div_per_share"] * frame["total_share_shares"]
    )
    groups = frame.groupby("ts_code", sort=False, observed=True)
    frame["dividend_ttm"] = groups["dividend_amount_cny"].transform(
        lambda values: values.rolling(12, min_periods=12).sum()
    )
    frame["repurchase_ttm"] = groups["repurchase_amount_cny"].transform(
        lambda values: values.rolling(12, min_periods=1).sum()
    )
    payout_me = (frame["dividend_ttm"] + frame["repurchase_ttm"]).div(
        frame["market_equity_cny"]
    )
    issuance_me = frame["eqnetis_at"] * frame["at_me"]
    result = frame[["ts_code", "month"]].copy()
    result["div12m_me"] = frame["dividend_ttm"].div(frame["market_equity_cny"])
    result["eqpo_me"] = payout_me
    # eqnetis is issuance minus repurchases, so dividends minus eqnetis equals
    # dividends + repurchases - issuance without double-counting repurchases.
    result["eqnpo_me"] = result["div12m_me"] - issuance_me

    roe = frame["ni_be"]
    growth = frame["sale_gr1"].clip(lower=-0.95, upper=1.0)
    be_to_me = frame["be_me"]
    duration_numerator = pd.Series(0.0, index=frame.index)
    present_value = pd.Series(0.0, index=frame.index)
    forecast_roe = roe.copy()
    forecast_growth = growth.copy()
    forecast_be_to_me = be_to_me.copy()
    for horizon in range(1, 11):
        forecast_roe = 0.12 * (1 - 0.57) + 0.57 * forecast_roe
        forecast_growth = 0.06 * (1 - 0.24) + 0.24 * forecast_growth
        distribution = forecast_be_to_me * (forecast_roe - forecast_growth)
        discounted = distribution / (1.12**horizon)
        present_value += discounted
        duration_numerator += horizon * discounted
        forecast_be_to_me = forecast_be_to_me * (1 + forecast_growth)
    terminal = (10 + 1.12 / 0.12) * (1 - present_value)
    equity_duration = duration_numerator + terminal
    result["eq_dur"] = equity_duration.where(
        forecast_be_to_me.gt(0) & equity_duration.gt(0)
    )

    dividend_me = result["div12m_me"]
    payout_income = frame["nix_me"]
    payout = dividend_me.div(payout_income).where(payout_income.gt(0))
    payout = payout.fillna(dividend_me.div(0.06 * frame["at_me"]))
    payout = payout.clip(lower=0, upper=1)
    roe_ival = frame["roe_ival"]
    be1_me = be_to_me * (1 + (1 - payout) * roe_ival)
    intrinsic_value = (
        be_to_me
        + (roe_ival - 0.12) / 1.12 * be_to_me
        + (roe_ival - 0.12) / (1.12 * 0.12) * be1_me
    )
    result["ival_me"] = intrinsic_value.where(intrinsic_value.gt(0))

    ni_at = frame["ni_me"].div(frame["at_me"])
    sales_at = frame["sale_me"].div(frame["at_me"])
    gp_sale = frame["gp_at"].div(sales_at)
    growth_inputs = {
        "gp_at": frame["gp_at"],
        "ni_be": frame["ni_be"],
        "ni_at": ni_at,
        "ocf_at": frame["ocf_at"],
        "gp_sale": gp_sale,
    }
    qmj_growth_parts: list[pd.Series] = []
    qmj_profit_parts: list[pd.Series] = []
    frame["ni_at_for_qmj"] = ni_at
    frame["gp_sale_for_qmj"] = gp_sale
    for indexes in (
        frame.loc[frame["is_eligible"]].groupby("month", observed=True).groups.values()
    ):
        profit_columns = [
            frame.loc[indexes, "gp_at"],
            frame.loc[indexes, "ni_be"],
            frame.loc[indexes, "ni_at_for_qmj"],
            frame.loc[indexes, "ocf_at"],
            frame.loc[indexes, "gp_sale_for_qmj"],
            -frame.loc[indexes, "oaccruals_at"],
        ]
        qmj_profit_parts.append(
            pd.concat([_zscore(values) for values in profit_columns], axis=1).mean(
                axis=1, skipna=False
            )
        )
    profit_mean = pd.concat(qmj_profit_parts).sort_index()
    result["qmj_prof"] = np.nan
    result.loc[profit_mean.index, "qmj_prof"] = profit_mean.groupby(
        frame.loc[profit_mean.index, "month"]
    ).transform(_zscore)
    for name, values in growth_inputs.items():
        frame[f"growth_{name}"] = values - values.groupby(
            frame["ts_code"], sort=False
        ).shift(60)
    for indexes in (
        frame.loc[frame["is_eligible"]].groupby("month", observed=True).groups.values()
    ):
        columns = [frame.loc[indexes, f"growth_{name}"] for name in growth_inputs]
        qmj_growth_parts.append(
            pd.concat([_zscore(values) for values in columns], axis=1).mean(
                axis=1, skipna=False
            )
        )
    growth_mean = pd.concat(qmj_growth_parts).sort_index()
    result["qmj_growth"] = np.nan
    result.loc[growth_mean.index, "qmj_growth"] = growth_mean.groupby(
        frame.loc[growth_mean.index, "month"]
    ).transform(_zscore)

    result["mispricing_perf"] = np.nan
    for indexes in (
        frame.loc[frame["is_eligible"]].groupby("month", observed=True).groups.values()
    ):
        favorable = pd.concat(
            [
                (-frame.loc[indexes, "o_score"]).rank(pct=True),
                frame.loc[indexes, "ret_12_1"].rank(pct=True),
                frame.loc[indexes, "gp_at"].rank(pct=True),
                frame.loc[indexes, "niq_at"].rank(pct=True),
            ],
            axis=1,
        )
        result.loc[indexes, "mispricing_perf"] = favorable.mean(axis=1, skipna=False)

    monthly_factors = monthly_local_factor_returns(daily_factor_returns)
    residual = _residual_momentum(
        frame[["ts_code", "month", "ret_1_0"]], monthly_factors
    )
    result = result.merge(
        residual, on=["ts_code", "month"], how="left", validate="one_to_one"
    )
    return result
