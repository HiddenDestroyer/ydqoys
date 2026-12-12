from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ashare_nn.panels.labels import rank_executable_returns
from ashare_nn.panels.phase3_labels import (
    Phase3LabelSettings,
    _append_market_proxy_days,
    _load_matching_success,
    adjusted_vwap_return,
    market_adjusted_alpha,
    rolling_beta_on_exchange_calendar,
)


def test_phase3_configuration_freezes_required_label_contract() -> None:
    settings = Phase3LabelSettings.from_yaml(Path("config/final_strategy.yaml"))

    assert settings.output_name == "selective_alpha_labels"
    assert settings.beta_window == 252
    assert settings.beta_minimum == 120
    assert settings.market_proxy_name == "all_ordinary_sh_sz_a_value_weighted"


def test_phase3_artifacts_cannot_silently_reuse_a_stale_config(
    tmp_path: Path,
) -> None:
    settings = Phase3LabelSettings.from_yaml(Path("config/final_strategy.yaml"))
    success = tmp_path / "_SUCCESS.json"
    success.write_text(
        json.dumps({"status": "complete", "config_hash": "stale"}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="stale Phase 3 artifact"):
        _load_matching_success(success, settings)


def test_market_proxy_uses_lagged_weights_and_suspended_zero_return() -> None:
    days = [
        pd.DataFrame(
            {
                "ts_code": ["A", "B"],
                "trade_date": [pd.Timestamp("2020-01-02")] * 2,
                "ret_total": [np.nan, np.nan],
                "market_equity_cny": [100.0, 300.0],
                "adj_close": [10.0, 20.0],
            }
        ),
        pd.DataFrame(
            {
                "ts_code": ["A", "C"],
                "trade_date": [pd.Timestamp("2020-01-03")] * 2,
                "ret_total": [0.10, 0.50],
                "market_equity_cny": [110.0, 100.0],
                "adj_close": [11.0, 5.0],
            }
        ),
        pd.DataFrame(
            {
                "ts_code": ["A", "B", "C"],
                "trade_date": [pd.Timestamp("2020-01-06")] * 3,
                "ret_total": [0.10, 0.20, 0.10],
                "market_equity_cny": [121.0, 360.0, 110.0],
                "adj_close": [12.1, 24.0, 5.5],
            }
        ),
    ]
    rows: list[dict[str, object]] = []

    _append_market_proxy_days(
        days,
        prior_caps={},
        prior_adjusted_close={},
        delistings={},
        output_rows=rows,
    )

    assert np.isnan(rows[0]["market_return_decimal"])
    assert rows[1]["lagged_weight_cny"] == pytest.approx(400.0)
    assert rows[1]["market_return_decimal"] == pytest.approx(0.025)
    assert rows[1]["contributor_count"] == 1
    assert rows[2]["lagged_weight_cny"] == pytest.approx(510.0)
    assert rows[2]["market_return_decimal"] == pytest.approx(81.0 / 510.0)


def test_rolling_beta_is_historical_with_252_day_window_and_120_minimum() -> None:
    index = pd.bdate_range("2020-01-01", periods=300)
    market_excess = pd.Series(np.linspace(-0.02, 0.02, len(index)), index=index)
    risk_free = pd.Series(0.0001, index=index)
    stock_returns = risk_free + 0.003 + 2.0 * market_excess

    result = rolling_beta_on_exchange_calendar(
        stock_returns,
        market_excess,
        risk_free,
        window=252,
        minimum=120,
    )

    assert pd.isna(result.iloc[118]["beta_252d"])
    assert result.iloc[119]["beta_252d"] == pytest.approx(2.0)
    assert result.iloc[-1]["beta_252d"] == pytest.approx(2.0)
    assert result.iloc[-1]["beta_observations"] == 252


def test_adjusted_vwap_return_includes_corporate_action_adjustment() -> None:
    result = adjusted_vwap_return(
        pd.Series([10.0]),
        pd.Series([1.0]),
        pd.Series([6.0]),
        pd.Series([2.0]),
    )

    assert result.iloc[0] == pytest.approx(0.20)


def test_alpha_is_raw_decimal_and_rank_is_separate_target() -> None:
    stock = pd.Series([0.02, 0.01, -0.01])
    beta = pd.Series([1.0, 0.5, 1.5])
    alpha = market_adjusted_alpha(stock, 0.001, beta, 0.011)
    ranks = rank_executable_returns(alpha)

    assert alpha.tolist() == pytest.approx([0.009, 0.004, -0.026])
    assert ranks.tolist() == pytest.approx([1.0, 1.0 / 3.0, -1.0 / 3.0])
    assert not alpha.equals(ranks)
