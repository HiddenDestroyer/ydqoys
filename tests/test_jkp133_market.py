# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import pandas as pd

from ashare_nn.factors.market import compute_daily_rolling_snapshots


def test_daily_rolling_retains_ineligible_merge_keys_without_computation() -> None:
    dates = pd.to_datetime(["2024-01-29", "2024-01-30", "2024-01-31"])
    daily = pd.DataFrame(
        {
            "ts_code": ["600000.SH"] * 3,
            "trade_date": dates,
            "adj_close": [10.0, 10.1, 10.2],
            "ret_total": [0.0, 0.01, 0.01],
            "amount_cny": [1_000_000.0] * 3,
            "turnover": [0.01] * 3,
            "is_zero_volume": [False] * 3,
        }
    )
    month_ends = pd.DataFrame(
        {
            "ts_code": ["600000.SH"],
            "month": ["2024-01"],
            "is_eligible": [False],
        }
    )
    factor_returns = pd.DataFrame(
        {
            "trade_date": dates,
            "rf": [0.0] * 3,
            "mkt_excess": [0.0] * 3,
            "smb_ff3": [0.0] * 3,
            "hml": [0.0] * 3,
            "smb_hxz": [0.0] * 3,
            "roe": [0.0] * 3,
            "inv": [0.0] * 3,
        }
    )

    result = compute_daily_rolling_snapshots(daily, month_ends, factor_returns)

    assert result[["ts_code", "month"]].to_dict("records") == [
        {"ts_code": "600000.SH", "month": "2024-01"}
    ]
    assert result.drop(columns=["ts_code", "month"]).isna().all(axis=None)
