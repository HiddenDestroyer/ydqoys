# free signals: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_nn.factors.accounting import _standardize_flows, safe_divide


def test_safe_divide_rejects_zero_and_infinite_results() -> None:
    numerator = pd.Series([2.0, 1.0, np.inf])
    denominator = pd.Series([1.0, 0.0, 2.0])

    result = safe_divide(numerator, denominator)

    assert result.iloc[0] == 2.0
    assert result.iloc[1:].isna().all()


def test_missing_equity_issuance_is_structural_zero_within_filing() -> None:
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 4,
            "fiscal_year": [2024] * 4,
            "fiscal_quarter": [1, 2, 3, 4],
            "end_date": pd.to_datetime(
                ["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31"]
            ),
            "equity_issuance_ytd": [np.nan] * 4,
        }
    )

    result = _standardize_flows(frame)

    assert result["q_equity_issuance"].eq(0).all()
    assert result["ttm_equity_issuance"].iloc[-1] == 0


def test_latest_annual_depreciation_is_carried_forward_for_annual_factors() -> None:
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 3,
            "fiscal_year": [2023, 2024, 2024],
            "fiscal_quarter": [4, 1, 2],
            "end_date": pd.to_datetime(["2023-12-31", "2024-03-31", "2024-06-30"]),
            "depreciation_ytd": [10.0, np.nan, np.nan],
            "intangible_amortization_ytd": [2.0, np.nan, np.nan],
            "deferred_amortization_ytd": [1.0, np.nan, np.nan],
        }
    )

    result = _standardize_flows(frame)

    assert result["annual_depreciation"].tolist() == [13.0, 13.0, 13.0]
