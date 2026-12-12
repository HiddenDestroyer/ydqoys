# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ashare_nn.portfolio.equal_weight_anchored_optimizer import (
    equal_weight_base,
    optimize_anchored_weights,
)
from ashare_nn.portfolio.final_strategy import (
    NINE_QUANTILE_MEAN_WEIGHTS,
    B_nine_quantile_mean,
    pava_quantiles,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "final_strategy.yaml"


def test_final_contract_is_frozen() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    strategy = config["strategy"]
    portfolio = config["portfolio"]
    loss = config["loss"]
    assert strategy["status"] == "user_confirmed_final"
    assert config["training"]["epochs"] == 10
    assert (loss["lambda_rank"], loss["lambda_quantile"], loss["lambda_huber"]) == (
        0.4,
        0.4,
        0.2,
    )
    assert loss["quantile_levels"] == pytest.approx(np.arange(0.1, 1.0, 0.1))
    assert config["selection"]["long_rank_gate"] == pytest.approx(0.99)
    assert config["selection"]["short_rank_gate"] == pytest.approx(0.01)
    assert portfolio["candidate_alpha_model"] == "B_nine_quantile_distribution_mean"
    assert portfolio["construction_method"] == "equal_weight_anchored_k_delta"
    assert portfolio["solver"] == "clarabel_socp"
    assert portfolio["risk_multiplier_k"] == pytest.approx(0.985)
    assert portfolio["bounded_tilt_delta"] == pytest.approx(0.35)


def test_csi300_benchmark_input_is_frozen_and_complete() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    benchmark = config["benchmark"]
    path = ROOT / benchmark["daily_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == benchmark["source_sha256"]
    frame = pd.read_csv(path, parse_dates=["date"])
    assert frame["date"].is_unique
    assert frame["date"].min() == pd.Timestamp("2018-02-01")
    assert frame["date"].max() == pd.Timestamp("2026-02-02")
    assert len(frame) == 1941


def test_B_mean_repairs_crossing_and_uses_frozen_weights() -> None:
    raw = np.array([0.1, 0.2, 0.05, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    repaired = pava_quantiles(raw)
    assert np.diff(repaired).min() >= 0.0
    assert NINE_QUANTILE_MEAN_WEIGHTS.sum() == pytest.approx(1.0)
    assert B_nine_quantile_mean(raw) == pytest.approx(0.475)


def test_final_optimizer_enforces_budgets_anchor_and_risk() -> None:
    long = np.array([True, True, False, False])
    short = ~long
    alpha = np.array([0.04, 0.02, -0.03, -0.01])
    covariance = np.diag([0.02, 0.03, 0.025, 0.018])
    base = equal_weight_base(long, short)
    result = optimize_anchored_weights(
        alpha,
        covariance,
        np.zeros(4),
        long,
        short,
        linear_turnover_cost_rate=0.0018799704900514334,
        delta=0.35,
        risk_multiplier=0.985,
    )
    assert result.weights[long].sum() == pytest.approx(0.5, abs=2e-8)
    assert result.weights[short].sum() == pytest.approx(-0.5, abs=2e-8)
    assert np.abs(result.weights).sum() == pytest.approx(1.0, abs=2e-8)
    lower = (1.0 - 0.35) * np.abs(base)
    upper = (1.0 + 0.35) * np.abs(base)
    assert np.all(np.abs(result.weights) >= lower - 2e-8)
    assert np.all(np.abs(result.weights) <= upper + 2e-8)
    assert result.optimizer_volatility <= result.risk_limit + 5e-8
