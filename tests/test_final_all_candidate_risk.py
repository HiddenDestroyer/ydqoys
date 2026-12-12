from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import LedoitWolf

from ashare_nn.portfolio.risk_model import PITRiskModel


def test_all_candidate_risk_is_ordered_beta_free_and_strictly_pit(
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "raw"
    processed_root = tmp_path / "processed"
    calendar_path = raw_root / "reference" / "trade_cal" / "exchange=SSE" / "data.parquet"
    daily_path = processed_root / "market" / "daily" / "year=2020" / "data.parquet"
    calendar_path.parent.mkdir(parents=True)
    daily_path.parent.mkdir(parents=True)

    dates = pd.bdate_range("2020-01-01", periods=260)
    signal_date = dates[251]
    pd.DataFrame(
        {
            "cal_date": dates.strftime("%Y%m%d").astype(int),
            "is_open": np.ones(len(dates), dtype=int),
        }
    ).to_parquet(calendar_path)

    index = np.arange(len(dates), dtype=np.float64)
    full_returns = {
        "A.SZ": 0.001 * np.sin(index / 9.0) + 0.00001 * index,
        "B.SZ": -0.0008 * np.cos(index / 11.0) + 0.000006 * index,
    }
    records: list[dict[str, object]] = []
    for code, returns in full_returns.items():
        records.extend(
            {
                "ts_code": code,
                "trade_date": date,
                "ret_total": value,
                "amount_cny": 1_000_000.0,
            }
            for date, value in zip(dates, returns, strict=True)
        )
    # This selected stock has no beta fields and only 60 pre-signal returns.
    # It must remain in the output and force the documented diagonal fallback.
    short_dates = dates[192:]
    records.extend(
        {
            "ts_code": "SHORT.SZ",
            "trade_date": date,
            "ret_total": 0.0015 * np.sin(position / 5.0),
            "amount_cny": 500_000.0,
        }
        for position, date in enumerate(short_dates)
    )
    pd.DataFrame(records).to_parquet(daily_path)

    model = PITRiskModel(
        processed_root,
        raw_root,
        lookback_days=252,
        minimum_observations=120,
        covariance_horizon_days=21,
    )

    # Full-history candidates reproduce Ledoit-Wolf exactly, in input order,
    # using exactly the 252 exchange dates through the signal date and x21.
    ordered_codes = ("B.SZ", "A.SZ")
    full = model.estimate_all_candidates(ordered_codes, signal_date)
    expected_panel = np.column_stack([full_returns[code][:252] for code in ordered_codes])
    expected_covariance = (
        LedoitWolf(assume_centered=False).fit(expected_panel).covariance_ * 21
    )
    assert full.codes == ordered_codes
    assert tuple(full.eligibility["ts_code"]) == ordered_codes
    assert full.method == "ledoit_wolf"
    assert full.observations == 252
    assert full.window_start == dates[0]
    assert full.window_end == signal_date
    np.testing.assert_allclose(full.covariance, expected_covariance, atol=1e-15)

    # Even an extreme mutation of already-loaded future rows cannot change the
    # current signal-date matrix or its input digest.
    cached = model._year_cache[2020]
    cached.loc[cached["trade_date"] > signal_date, "ret_total"] = 1000.0
    future_mutated = model.estimate_all_candidates(ordered_codes, signal_date)
    np.testing.assert_array_equal(future_mutated.covariance, full.covariance)
    assert future_mutated.input_sha256 == full.input_sha256

    # A frozen current candidate with short history is retained without beta
    # and triggers the same x21 univariate-variance diagonal fallback.
    fallback_codes = ("SHORT.SZ", "B.SZ", "A.SZ")
    beta_missing_rows = pd.DataFrame(
        {
            "ts_code": fallback_codes,
            "beta_252d": [np.nan] * len(fallback_codes),
            "beta_observations": [0] * len(fallback_codes),
            "beta_window_end": [pd.NaT] * len(fallback_codes),
        }
    )
    old_beta_gated = model.estimate(beta_missing_rows, signal_date)
    assert old_beta_gated.codes == ()
    fallback = model.estimate_all_candidates(fallback_codes, signal_date)
    expected_diagonal = np.diag(
        [
            np.var(
                full_returns.get(code, 0.0015 * np.sin(np.arange(60) / 5.0))[:252],
                ddof=1,
            )
            * 21
            for code in fallback_codes
        ]
    )
    assert fallback.codes == fallback_codes
    assert tuple(fallback.eligibility["ts_code"]) == fallback_codes
    assert fallback.eligibility["risk_input_eligible"].all()
    assert fallback.method == "volatility_diagonal_fallback_all_candidates"
    assert fallback.eligibility.iloc[0]["risk_input_status"] == (
        "all_candidate_diagonal_fallback_short_history"
    )
    assert int(fallback.eligibility.iloc[0]["daily_return_observations"]) == 60
    np.testing.assert_allclose(fallback.covariance, expected_diagonal, atol=1e-15)

    # One genuine observation followed by zero-filled suspension dates is not
    # enough to estimate even a univariate sample variance.
    cached = model._year_cache[2020]
    cached.loc[cached["ts_code"].eq("SHORT.SZ"), "ret_total"] = np.nan
    first_short_row = cached.index[cached["ts_code"].eq("SHORT.SZ")][0]
    cached.loc[first_short_row, "ret_total"] = 0.01
    with pytest.raises(RuntimeError, match="fewer than two observed PIT returns"):
        model.estimate_all_candidates(("SHORT.SZ", "A.SZ"), signal_date)
