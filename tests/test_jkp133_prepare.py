# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ashare_nn.data.prepare_jkp133 import (
    JKP133Preparer,
    _is_sh_sz,
    _ordinary_a_share_master_mask,
)
from ashare_nn.panels.labels import exchange_rebalance_schedule_by_month


def test_is_sh_sz_rejects_beijing_nonordinary_codes_and_nulls() -> None:
    values = pd.Series(
        [
            "000001.SZ",
            "600000.SH",
            "920001.BJ",
            "A21651.SH",
            "200002.SZ",
            "900901.SH",
            "510300.SH",
            "159919.SZ",
            "689009.SH",
            None,
        ]
    )

    assert _is_sh_sz(values).tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]


def test_ordinary_a_share_master_mask_fails_closed_on_currency_or_exchange() -> None:
    stocks = pd.DataFrame(
        {
            "ts_code": ["600000.SH", "600001.SH", "000001.SZ", "000002.SZ"],
            "exchange": ["SSE", "SSE", "SZSE", None],
            "curr_type": ["CNY", "USD", "CNY", "CNY"],
        }
    )

    assert _ordinary_a_share_master_mask(stocks).tolist() == [
        True,
        False,
        True,
        False,
    ]


def test_processed_market_unit_conventions_are_explicit() -> None:
    source = Path("src/ashare_nn/data/prepare_jkp133.py").read_text(encoding="utf-8")

    assert 'frame["volume_shares"] = frame["vol"] * 100.0' in source
    assert 'frame["amount_cny"] = frame["amount"] * 1000.0' in source
    assert 'frame["market_equity_cny"] = frame["total_mv"] * 10000.0' in source


def test_expand_intervals_obeys_both_endpoints() -> None:
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "start_date": [pd.Timestamp("2020-01-15")],
            "end_date": [pd.Timestamp("2020-03-02")],
        }
    )

    expanded = JKP133Preparer._expand_intervals(
        frame, "start_date", "end_date", "2019-01", "2021-01"
    )

    assert expanded["month"].tolist() == ["2020-01", "2020-02", "2020-03"]


def test_interval_snapshot_uses_exact_signal_day_not_calendar_month() -> None:
    monthly = pd.DataFrame(
        {
            "ts_code": ["600000.SH", "600001.SH"],
            "month": ["2020-01", "2020-01"],
            "month_end": [pd.Timestamp("2020-01-23")] * 2,
        }
    )
    intervals = pd.DataFrame(
        {
            "ts_code": ["600000.SH", "600000.SH", "600001.SH"],
            "in_date": pd.to_datetime(["2019-01-01", "2020-01-24", "2019-01-01"]),
            "out_date": pd.to_datetime(["2020-01-23", None, "2020-01-22"]),
            "industry": ["old-active", "future", "expired"],
        }
    )

    snapshot = JKP133Preparer._interval_snapshot_at_signal(
        monthly,
        intervals,
        "in_date",
        "out_date",
        ["industry"],
    )

    assert snapshot.loc[0, "industry"] == "old-active"
    assert bool(snapshot.loc[0, "has_interval"])
    assert pd.isna(snapshot.loc[1, "industry"])
    assert not bool(snapshot.loc[1, "has_interval"])


def test_rebalance_schedule_starts_after_actual_exchange_month_end(
    tmp_path: Path,
) -> None:
    path = tmp_path / "reference" / "trade_cal" / "exchange=SSE" / "data.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "cal_date": ["20200122", "20200123", "20200131", "20200203"],
            "is_open": [1, 1, 0, 1],
        }
    ).to_parquet(path, index=False)

    schedule = exchange_rebalance_schedule_by_month(tmp_path)

    assert schedule["2020-01"] == (
        pd.Timestamp("2020-01-23"),
        pd.Timestamp("2020-02-03"),
    )


def test_actual_exchange_month_end_used(tmp_path: Path) -> None:
    calendar_path = tmp_path / "reference" / "trade_cal" / "exchange=SSE" / "data.parquet"
    calendar_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "cal_date": ["20200122", "20200123", "20200124", "20200203"],
            "is_open": [1, 1, 0, 1],
        }
    ).to_parquet(calendar_path, index=False)

    schedule = exchange_rebalance_schedule_by_month(tmp_path)

    assert schedule["2020-01"][0] == pd.Timestamp("2020-01-23")


def test_no_bottom_30_market_cap_filter_in_v5() -> None:
    monthly = pd.DataFrame(
        {
            "month": ["2024-01"] * 4,
            "free_float_market_equity_cny": [1.0, 2.0, 3.0, 4.0],
        }
    )
    dense_eligible = pd.Series([True] * 4)

    result = JKP133Preparer._apply_market_cap_filter(
        monthly, dense_eligible, exclude_bottom_fraction=None
    )

    assert result["passes_size_filter"].all()
    assert result["free_float_market_cap_percentile"].notna().all()


def test_financial_sector_excluded() -> None:
    frame = pd.DataFrame(
        {
            "is_ordinary_rmb_a_share": [True, True],
            "has_supported_listing_status": [True, True],
            "is_listed": [True, True],
            "has_minimum_history": [True, True],
            "has_historical_industry": [True, True],
            "is_financial": [True, False],
            "has_historical_name_status": [True, True],
            "is_st": [False, False],
            "is_delisting_period": [False, False],
            "has_valid_month_end_trade": [True, True],
            "free_float_market_equity_cny": [100.0, 100.0],
        }
    )

    eligible = JKP133Preparer._dense_universe_eligibility(frame)

    assert eligible.tolist() == [False, True]
