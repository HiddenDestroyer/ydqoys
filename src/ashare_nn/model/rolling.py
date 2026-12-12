"""Strict 72-month rolling windows with a one-month embargo."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RollingWindow:
    signal_month: str
    training_months: tuple[str, ...]
    embargo_month: str


def rolling_window(signal_month: str) -> RollingWindow:
    signal = pd.Period(signal_month, freq="M")
    training = tuple(str(signal - offset) for offset in range(73, 1, -1))
    window = RollingWindow(signal_month, training, str(signal - 1))
    validate_window(window)
    return window


def validate_window(window: RollingWindow) -> None:
    if len(window.training_months) != 72:
        raise AssertionError("training_months_count != 72")
    if window.embargo_month in window.training_months:
        raise AssertionError("embargo month appears in training")
    if window.signal_month in window.training_months:
        raise AssertionError("current month appears in training")
    expected_last = str(pd.Period(window.signal_month, freq="M") - 2)
    if window.training_months[-1] != expected_last:
        raise AssertionError("rolling window does not end at t-2")
