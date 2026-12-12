# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_nn.factors.accounting import (
    _annual_characteristics_to_monthly,
    _kaplan_zingales_index,
    _piotroski_f_score,
    _standardize_flows,
    asof_reports_to_monthly,
)
from ashare_nn.factors.derived import _residual_momentum
from ashare_nn.factors.market import (
    _finite_sample_residual_std,
    compute_monthly_direct_factors,
)


def _series(*values: float) -> pd.Series:
    return pd.Series(values, dtype=float)


def test_same_day_announcement_without_time_is_not_available() -> None:
    monthly = pd.DataFrame(
        {"ts_code": ["000001.SZ"], "month_end": [pd.Timestamp("2024-01-31")]}
    )
    reports = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "availability_date": [pd.Timestamp("2024-01-31")],
            "book_equity": [100.0],
        }
    )

    result = asof_reports_to_monthly(monthly, reports)

    assert pd.isna(result.loc[0, "book_equity"])


def test_financial_record_after_signal_is_excluded() -> None:
    monthly = pd.DataFrame(
        {"ts_code": ["000001.SZ"], "month_end": [pd.Timestamp("2024-01-31")]}
    )
    reports = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "availability_date": [pd.Timestamp("2024-01-31 16:00:00")],
            "book_equity": [100.0],
        }
    )

    result = asof_reports_to_monthly(monthly, reports)

    assert pd.isna(result.loc[0, "book_equity"])


def test_single_quarter_flow_requires_exact_preceding_fiscal_quarter() -> None:
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 3,
            "end_date": pd.to_datetime(["2024-03-31", "2024-09-30", "2024-12-31"]),
            "fiscal_year": [2024] * 3,
            "fiscal_quarter": [1, 3, 4],
            "sales_ytd": [10.0, 35.0, 50.0],
        }
    )

    result = _standardize_flows(frame)

    assert result.loc[0, "q_sales"] == 10.0
    assert np.isnan(result.loc[1, "q_sales"])
    assert result.loc[2, "q_sales"] == 15.0
    assert result["ttm_sales"].isna().all()


def test_annual_earnings_statistics_use_only_consecutive_annual_filings() -> None:
    years = np.arange(2014, 2021)
    roa = np.array([0.01, 0.02, 0.03, 0.05, 0.04, 0.08, 0.07])
    cash_roa = np.array([0.01, 0.01, 0.015, 0.02, 0.018, 0.025, 0.03])
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * len(years),
            "end_date": pd.to_datetime([f"{year}-12-31" for year in years]),
            "availability_date": pd.to_datetime([f"{year + 1}-04-01" for year in years]),
            "month_end": pd.to_datetime([f"{year + 1}-04-30" for year in years]),
            "ttm_nix": 100.0 * roa,
            "ttm_ni": np.nan,
            "ttm_operating_cash_flow": 100.0 * cash_roa,
            "total_assets": 100.0,
        }
    )

    result = _annual_characteristics_to_monthly(frame)
    x = roa[1:6]
    y = roa[2:7]
    design = np.column_stack([np.ones(5), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta

    assert np.isclose(result.iloc[-1]["ni_ar1"], beta[1])
    assert np.isclose(result.iloc[-1]["ni_ivol"], np.sqrt(np.sum(residual**2) / 4))
    assert np.isclose(
        result.iloc[-1]["earnings_variability"],
        roa[-5:].std(ddof=1) / cash_roa[-5:].std(ddof=1),
    )
    assert result.iloc[:-1]["ni_ar1"].isna().all()


def test_piotroski_score_uses_long_term_leverage_and_fails_closed() -> None:
    score = _piotroski_f_score(
        roa=_series(0.10, 0.10),
        cfoa=_series(0.12, 0.12),
        prior_roa=_series(0.08, 0.08),
        leverage=_series(0.20, 0.20),
        prior_leverage=_series(0.30, 0.30),
        current_ratio=_series(2.0, 2.0),
        prior_current_ratio=_series(1.5, 1.5),
        equity_issuance=_series(np.nan, 0.0),
        gross_margin=_series(0.40, np.nan),
        prior_gross_margin=_series(0.30, 0.30),
        asset_turnover=_series(1.2, 1.2),
        prior_asset_turnover=_series(1.0, 1.0),
    )

    assert score.iloc[0] == 9.0
    assert np.isnan(score.iloc[1])


def test_kz_index_includes_dividends_and_fiscal_market_equity() -> None:
    result = _kaplan_zingales_index(
        income_plus_depreciation=_series(20.0),
        ppe_l12=_series(100.0),
        total_assets=_series(200.0),
        fiscal_market_equity=_series(300.0),
        book_equity=_series(80.0),
        debt=_series(50.0),
        shareholders_equity=_series(100.0),
        fiscal_dividends=_series(5.0),
        cash=_series(30.0),
    )
    expected = (
        -1.002 * 0.2
        + 0.283 * ((200.0 + 300.0 - 80.0) / 200.0)
        + 3.139 * (50.0 / 150.0)
        - 39.368 * 0.05
        - 1.315 * 0.3
    )

    assert np.isclose(result.iloc[0], expected)


def test_age_and_nonannual_seasonality_follow_frozen_month_boundaries() -> None:
    month_ends = pd.date_range("2020-01-31", periods=13, freq="ME")
    returns = np.arange(1, 14, dtype=float) / 100
    market_equity = np.linspace(1_000.0, 1_120.0, 13)
    shares = np.linspace(100.0, 112.0, 13)
    split_factor = np.linspace(1.0, 1.12, 13)
    monthly = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 13,
            "month_end": month_ends,
            "stock_month_end_trade_date": month_ends,
            "first_valid_market_obs": pd.Timestamp("1991-04-03"),
            "first_accounting_obs": pd.Timestamp("1990-12-31"),
            "market_equity_cny": market_equity,
            "close": 10.0,
            "total_share_shares": shares,
            "adj_factor": split_factor,
            "ret_1_0_raw": returns,
        }
    )

    factor = compute_monthly_direct_factors(monthly)

    expected_months = (
        pd.Period(month_ends[-1], freq="M").ordinal - pd.Period("1989-12", freq="M").ordinal
    )
    assert factor.iloc[-1]["age"] == expected_months / 12
    assert np.isclose(factor.iloc[-1]["seas_1_1na"], returns[-11:].mean())
    assert factor.iloc[:11]["seas_1_1na"].isna().all()
    assert factor.iloc[-1]["market_equity"] == market_equity[-1]
    assert factor.iloc[-1]["prc"] == 10.0
    assert np.isclose(
        factor.iloc[-1]["chcsho_12m"],
        (shares[-1] * split_factor[-1]) / (shares[0] * split_factor[0]) - 1,
    )
    assert factor.iloc[-1]["ret_1_0"] == returns[-1]
    for code, values in {
        "ret_3_1": returns[-3:-1],
        "ret_6_1": returns[-6:-1],
        "ret_9_1": returns[-9:-1],
        "ret_12_1": returns[-12:-1],
        "ret_12_7": returns[-12:-7],
    }.items():
        assert np.isclose(factor.iloc[-1][code], np.prod(1 + values) - 1)
    assert factor.iloc[-1]["seas_1_1an"] == returns[-12]
    assert np.isclose(
        factor.iloc[-1]["eqnpo_12m"],
        np.log(np.prod(1 + returns[-12:])) - np.log(market_equity[-1] / market_equity[0]),
    )


def test_residual_momentum_requires_consecutive_recent_residuals() -> None:
    periods = pd.period_range("2018-01", periods=40, freq="M")
    t = np.arange(40, dtype=float)
    factors = pd.DataFrame(
        {
            "month": periods.astype(str),
            "mkt_excess": np.sin(t / 3) / 100,
            "smb_ff3": np.cos(t / 5) / 100,
            "hml": ((t % 7) - 3) / 1000,
            "rf": 0.0,
        }
    )
    residual = ((t % 5) - 2) / 1000
    monthly = pd.DataFrame(
        {
            "ts_code": "000001.SZ",
            "month": periods.astype(str),
            "ret_1_0": (
                0.002
                + 0.8 * factors["mkt_excess"]
                + 0.4 * factors["smb_ff3"]
                - 0.2 * factors["hml"]
                + residual
            ),
        }
    )

    complete = _residual_momentum(monthly, factors)
    assert np.isfinite(complete.iloc[-1]["resff3_12_1"])
    assert np.isfinite(complete.iloc[-1]["resff3_6_1"])

    monthly.loc[38, "ret_1_0"] = np.nan
    missing_recent = _residual_momentum(monthly, factors)
    assert np.isnan(missing_recent.iloc[-1]["resff3_12_1"])
    assert np.isnan(missing_recent.iloc[-1]["resff3_6_1"])


def test_residual_volatility_uses_jkp_finite_sample_adjustment() -> None:
    residual = np.array([-2.0, -1.0, 0.5, 1.0, 1.5])

    assert np.isclose(
        _finite_sample_residual_std(residual, parameter_count=4),
        np.sqrt(np.sum(residual**2) / 2),
    )
