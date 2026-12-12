# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Exchange schedule and executable-price helpers for the final strategy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ashare_nn.data.prepare_jkp133 import _is_sh_sz


def exchange_rebalance_schedule_by_month(
    raw_root: Path,
) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Return exact signal day and following execution day for each month."""

    path = raw_root / "reference" / "trade_cal" / "exchange=SSE" / "data.parquet"
    calendar = pd.read_parquet(path)
    calendar["cal_date"] = pd.to_datetime(calendar["cal_date"], format="%Y%m%d")
    open_frame = calendar.loc[calendar["is_open"].eq(1), ["cal_date"]].sort_values(
        "cal_date"
    )
    open_frame["month"] = open_frame["cal_date"].dt.to_period("M").astype(str)
    opens = open_frame["cal_date"].to_numpy()
    signal_days = open_frame.groupby("month", observed=True)["cal_date"].last()
    result: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for month, signal_day in signal_days.items():
        position = int(np.searchsorted(opens, signal_day.to_datetime64(), side="right"))
        if position < len(opens):
            result[str(month)] = (
                pd.Timestamp(signal_day),
                pd.Timestamp(opens[position]),
            )
    return result


def _raw_day(raw_root: Path, trade_date: pd.Timestamp) -> pd.DataFrame:
    key = trade_date.strftime("%Y%m%d")
    market_root = raw_root / "market"
    price_root = market_root / (
        "daily_core" if trade_date.year <= 2013 else "daily_full"
    )
    price_path = price_root / f"trade_date={key}" / "data.parquet"
    adjustment_path = market_root / "adj_factor" / f"trade_date={key}" / "data.parquet"
    if not price_path.exists() or not adjustment_path.exists():
        return pd.DataFrame()
    prices = pd.read_parquet(
        price_path,
        columns=[
            "ts_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "vol",
            "amount",
        ],
    )
    prices = prices.loc[_is_sh_sz(prices["ts_code"])].copy()
    adjustments = pd.read_parquet(adjustment_path, columns=["ts_code", "adj_factor"])
    frame = prices.merge(adjustments, on="ts_code", how="left", validate="one_to_one")
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], format="%Y%m%d")
    frame["volume_shares"] = frame["vol"] * 100.0
    frame["amount_cny"] = frame["amount"] * 1000.0
    frame["vwap"] = frame["amount_cny"].div(frame["volume_shares"])
    frame["is_one_price"] = (
        frame["high"].eq(frame["low"])
        & frame["open"].eq(frame["close"])
        & frame["close"].gt(0)
    )
    frame["buyable"] = (
        frame["vwap"].gt(0)
        & frame["volume_shares"].gt(0)
        & ~(frame["is_one_price"] & frame["close"].gt(frame["pre_close"]))
    )
    frame["sellable"] = (
        frame["vwap"].gt(0)
        & frame["volume_shares"].gt(0)
        & ~(frame["is_one_price"] & frame["close"].lt(frame["pre_close"]))
    )
    return frame


def rank_executable_returns(values: pd.Series) -> pd.Series:
    """Map cross-sectional percentile ranks to [-1, 1], preserving missing values."""

    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.notna() & np.isfinite(values)
    result.loc[valid] = values.loc[valid].rank(method="average", pct=True).mul(2).sub(1)
    return result
