"""Point-in-time shrinkage covariance estimates for Phase 11."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


@dataclass(frozen=True)
class RiskEstimate:
    """A monthly covariance estimate and its complete PIT diagnostics."""

    codes: tuple[str, ...]
    covariance: np.ndarray
    observations: int
    method: str
    shrinkage: float | None
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    input_sha256: str
    eligibility: pd.DataFrame


class PITRiskModel:
    """Build 252-exchange-day risk inputs without future filling."""

    def __init__(
        self,
        processed_root: Path,
        raw_root: Path,
        *,
        lookback_days: int = 252,
        minimum_observations: int = 120,
        covariance_horizon_days: int = 21,
    ) -> None:
        self.processed_root = Path(processed_root)
        self.lookback_days = int(lookback_days)
        self.minimum_observations = int(minimum_observations)
        self.covariance_horizon_days = int(covariance_horizon_days)
        calendar_path = (
            Path(raw_root) / "reference" / "trade_cal" / "exchange=SSE" / "data.parquet"
        )
        calendar = pd.read_parquet(calendar_path, columns=["cal_date", "is_open"])
        calendar["cal_date"] = pd.to_datetime(calendar["cal_date"], format="%Y%m%d")
        self.open_dates = pd.DatetimeIndex(
            calendar.loc[calendar["is_open"].eq(1), "cal_date"].sort_values().unique()
        )
        self._year_cache: dict[int, pd.DataFrame] = {}

    def _year(self, year: int) -> pd.DataFrame:
        if year not in self._year_cache:
            path = (
                self.processed_root
                / "market"
                / "daily"
                / f"year={year}"
                / "data.parquet"
            )
            frame = pd.read_parquet(
                path,
                columns=["ts_code", "trade_date", "ret_total", "amount_cny"],
            )
            frame["trade_date"] = pd.to_datetime(frame["trade_date"])
            self._year_cache[year] = frame
            while len(self._year_cache) > 3:
                self._year_cache.pop(next(iter(self._year_cache)))
        return self._year_cache[year]

    def trailing_liquidity(
        self,
        codes: list[str] | tuple[str, ...],
        signal_date: pd.Timestamp,
        *,
        window: int = 20,
    ) -> pd.DataFrame:
        """Rebuild the exact Phase 9 ADV/volatility inputs for stale holdings."""

        unique_codes = tuple(sorted({str(code) for code in codes}))
        if not unique_codes:
            return pd.DataFrame(columns=["ts_code", "adv20_cny", "volatility20"])
        signal_date = pd.Timestamp(signal_date).normalize()
        dates = self.open_dates[self.open_dates <= signal_date][-window:]
        if len(dates) != window:
            raise RuntimeError("liquidity lookback has fewer than 20 exchange days")
        daily = pd.concat(
            [self._year(int(year)) for year in sorted({*dates.year})],
            ignore_index=True,
        )
        subset = daily.loc[
            daily["ts_code"].isin(unique_codes) & daily["trade_date"].isin(dates),
            ["ts_code", "trade_date", "amount_cny", "ret_total"],
        ]
        grid = pd.MultiIndex.from_product(
            [unique_codes, dates], names=["ts_code", "trade_date"]
        )
        panel = subset.set_index(["ts_code", "trade_date"])[
            ["amount_cny", "ret_total"]
        ].reindex(grid)
        panel["amount_cny"] = pd.to_numeric(
            panel["amount_cny"], errors="coerce"
        ).fillna(0.0)
        panel["ret_total"] = pd.to_numeric(panel["ret_total"], errors="coerce").fillna(
            0.0
        )
        grouped = panel.groupby(level="ts_code", observed=True)
        return pd.DataFrame(
            {
                "adv20_cny": grouped["amount_cny"].mean(),
                "volatility20": grouped["ret_total"].std(ddof=1),
            }
        ).reset_index()

    def estimate(self, rows: pd.DataFrame, signal_date: pd.Timestamp) -> RiskEstimate:
        """Estimate monthly covariance for rows with valid contemporaneous beta."""

        required = {"ts_code", "beta_252d", "beta_observations", "beta_window_end"}
        if not required.issubset(rows.columns):
            raise ValueError(f"risk inputs lack {sorted(required - set(rows.columns))}")
        if rows["ts_code"].duplicated().any():
            raise ValueError("risk inputs must contain one row per security")
        signal_date = pd.Timestamp(signal_date).normalize()
        dates = self.open_dates[self.open_dates <= signal_date][-self.lookback_days :]
        if len(dates) != self.lookback_days:
            raise RuntimeError(
                "risk lookback has fewer than the required exchange days"
            )
        years = sorted({int(value) for value in dates.year})
        daily = pd.concat([self._year(year) for year in years], ignore_index=True)
        codes = tuple(rows["ts_code"].astype(str))
        daily = daily.loc[
            daily["ts_code"].isin(codes) & daily["trade_date"].isin(dates)
        ].copy()
        daily["ret_total"] = pd.to_numeric(daily["ret_total"], errors="coerce")
        pivot = daily.pivot(index="trade_date", columns="ts_code", values="ret_total")
        pivot = pivot.reindex(index=dates, columns=list(codes))

        beta = pd.to_numeric(rows["beta_252d"], errors="coerce")
        beta_obs = pd.to_numeric(rows["beta_observations"], errors="coerce")
        beta_end = pd.to_datetime(rows["beta_window_end"], errors="coerce")
        records: list[dict[str, object]] = []
        filled: dict[str, pd.Series] = {}
        for index, code in enumerate(codes):
            series = pivot[code]
            valid_count = int(series.notna().sum())
            first_valid = series.first_valid_index()
            if first_valid is None:
                post_listing = series
            else:
                post_listing = series.loc[first_valid:].fillna(0.0)
            beta_valid = bool(
                np.isfinite(beta.iloc[index])
                and beta_obs.iloc[index] >= self.minimum_observations
                and pd.notna(beta_end.iloc[index])
                and beta_end.iloc[index] <= signal_date
            )
            return_valid = valid_count >= self.minimum_observations
            eligible = beta_valid and return_valid
            status = "eligible"
            if not beta_valid:
                status = "ineligible_beta"
            elif not return_valid:
                status = "ineligible_return_history"
            if eligible:
                filled[code] = post_listing
            records.append(
                {
                    "ts_code": code,
                    "risk_input_eligible": eligible,
                    "risk_input_status": status,
                    "daily_return_observations": valid_count,
                    "beta_observations": (
                        int(beta_obs.iloc[index])
                        if np.isfinite(beta_obs.iloc[index])
                        else 0
                    ),
                    "beta_window_end": beta_end.iloc[index],
                }
            )
        eligibility = pd.DataFrame(
            records,
            columns=[
                "ts_code",
                "risk_input_eligible",
                "risk_input_status",
                "daily_return_observations",
                "beta_observations",
                "beta_window_end",
            ],
        )
        eligible_codes = tuple(
            eligibility.loc[eligibility["risk_input_eligible"], "ts_code"].astype(str)
        )
        if not eligible_codes:
            covariance = np.empty((0, 0), dtype=np.float64)
            method = "no_eligible_risk_inputs"
            observations = 0
            shrinkage: float | None = None
            risk_frame = pd.DataFrame(index=dates)
        else:
            risk_frame = pd.concat(
                [filled[code].rename(code) for code in eligible_codes], axis=1
            )
            common = risk_frame.dropna(axis=0, how="any")
            use_shrinkage = (
                len(eligible_codes) > 1
                and len(common) >= self.minimum_observations
                and np.isfinite(common.to_numpy()).all()
            )
            if use_shrinkage:
                try:
                    model = LedoitWolf(assume_centered=False).fit(
                        common.to_numpy(dtype=np.float64)
                    )
                    covariance = np.asarray(model.covariance_, dtype=np.float64)
                    covariance *= self.covariance_horizon_days
                    method = "ledoit_wolf"
                    observations = len(common)
                    shrinkage = float(model.shrinkage_)
                except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                    use_shrinkage = False
            if not use_shrinkage:
                variances = []
                for code in eligible_codes:
                    values = risk_frame[code].dropna().to_numpy(dtype=np.float64)
                    variances.append(float(np.var(values, ddof=1)))
                covariance = np.diag(variances) * self.covariance_horizon_days
                method = "volatility_diagonal_fallback"
                observations = min(
                    int(risk_frame[code].notna().sum()) for code in eligible_codes
                )
                shrinkage = None
            covariance = (covariance + covariance.T) / 2.0
            minimum = float(np.linalg.eigvalsh(covariance).min())
            if minimum < 0.0:
                covariance += np.eye(len(covariance)) * (-minimum + 1e-14)

        digest = hashlib.sha256()
        digest.update("\n".join(eligible_codes).encode("utf-8"))
        digest.update(str(signal_date.date()).encode("ascii"))
        digest.update(np.ascontiguousarray(covariance).tobytes())
        if not risk_frame.empty:
            digest.update(
                np.nan_to_num(
                    risk_frame.to_numpy(dtype=np.float64), nan=np.inf
                ).tobytes()
            )
        return RiskEstimate(
            codes=eligible_codes,
            covariance=covariance,
            observations=observations,
            method=method,
            shrinkage=shrinkage,
            window_start=pd.Timestamp(dates[0]),
            window_end=pd.Timestamp(dates[-1]),
            input_sha256=digest.hexdigest(),
            eligibility=eligibility,
        )

    def estimate_all_candidates(
        self,
        codes: list[str] | tuple[str, ...],
        signal_date: pd.Timestamp,
    ) -> RiskEstimate:
        """Build the frozen PIT covariance for every V5.0.5 candidate.

        V5.0.5 removes beta from allocation.  Consequently beta availability
        must not act as an accidental second stock-selection gate.  This method
        uses the same 252-day return panel, zero-filled post-listing suspension
        treatment, Ledoit-Wolf estimator, 21-day horizon, and diagonal fallback
        as :meth:`estimate`, but never filters a frozen Top/Bottom candidate.
        """

        if self.lookback_days != 252:
            raise ValueError("V5.0.5 all-candidate risk requires 252 lookback days")
        if self.covariance_horizon_days != 21:
            raise ValueError(
                "V5.0.5 all-candidate covariance requires a 21-day horizon"
            )
        unique_codes = tuple(str(code) for code in codes)
        if not unique_codes or len(set(unique_codes)) != len(unique_codes):
            raise ValueError("candidate risk codes must be non-empty and unique")
        signal_date = pd.Timestamp(signal_date).normalize()
        dates = self.open_dates[self.open_dates <= signal_date][-self.lookback_days :]
        if len(dates) != self.lookback_days:
            raise RuntimeError("risk lookback has fewer than required exchange days")
        daily = pd.concat(
            [self._year(int(year)) for year in sorted({*dates.year})],
            ignore_index=True,
        )
        subset = daily.loc[
            daily["ts_code"].isin(unique_codes) & daily["trade_date"].isin(dates),
            ["ts_code", "trade_date", "ret_total"],
        ].copy()
        subset["ret_total"] = pd.to_numeric(subset["ret_total"], errors="coerce")
        pivot = subset.pivot(
            index="trade_date", columns="ts_code", values="ret_total"
        ).reindex(index=dates, columns=list(unique_codes))
        filled: dict[str, pd.Series] = {}
        valid_counts: dict[str, int] = {}
        records: list[dict[str, object]] = []
        for code in unique_codes:
            series = pivot[code]
            valid_count = int(series.notna().sum())
            valid_counts[code] = valid_count
            first_valid = series.first_valid_index()
            if first_valid is None:
                raise RuntimeError(
                    f"V5.0.5 candidate {code} has no PIT return history at "
                    f"{signal_date.date()}"
                )
            filled_series = series.loc[first_valid:].fillna(0.0)
            if valid_count < 2:
                raise RuntimeError(
                    f"V5.0.5 candidate {code} has fewer than two observed PIT returns"
                )
            filled[code] = filled_series
            records.append(
                {
                    "ts_code": code,
                    "risk_input_eligible": True,
                    "risk_input_status": "pending_covariance_method",
                    "daily_return_observations": valid_count,
                }
            )
        risk_frame = pd.concat(
            [filled[code].rename(code) for code in unique_codes], axis=1
        )
        common = risk_frame.dropna(axis=0, how="any")
        short_history = min(
            int(risk_frame[code].notna().sum()) for code in unique_codes
        )
        every_candidate_has_minimum_observations = all(
            valid_counts[code] >= self.minimum_observations for code in unique_codes
        )
        use_shrinkage = bool(
            len(unique_codes) > 1
            and every_candidate_has_minimum_observations
            and len(common) >= self.minimum_observations
            and np.isfinite(common.to_numpy()).all()
        )
        estimator_failed = False
        if use_shrinkage:
            try:
                model = LedoitWolf(assume_centered=False).fit(
                    common.to_numpy(dtype=np.float64)
                )
                covariance = np.asarray(model.covariance_, dtype=np.float64)
                covariance *= self.covariance_horizon_days
                method = "ledoit_wolf"
                observations = len(common)
                shrinkage: float | None = float(model.shrinkage_)
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                use_shrinkage = False
                estimator_failed = True
        if not use_shrinkage:
            variances = [
                float(
                    np.var(risk_frame[code].dropna().to_numpy(dtype=np.float64), ddof=1)
                )
                for code in unique_codes
            ]
            covariance = np.diag(variances) * self.covariance_horizon_days
            method = "volatility_diagonal_fallback_all_candidates"
            observations = short_history
            shrinkage = None
        eligibility = pd.DataFrame(records)
        if method == "ledoit_wolf":
            eligibility["risk_input_status"] = "all_candidate_ledoit_wolf"
        else:
            fallback_status = (
                "all_candidate_diagonal_fallback_estimator_failure"
                if estimator_failed
                else "all_candidate_diagonal_fallback_common_history"
            )
            eligibility["risk_input_status"] = [
                (
                    "all_candidate_diagonal_fallback_short_history"
                    if valid_counts[code] < self.minimum_observations
                    else fallback_status
                )
                for code in unique_codes
            ]
        covariance = (covariance + covariance.T) / 2.0
        minimum = float(np.linalg.eigvalsh(covariance).min())
        if minimum < 0:
            covariance += np.eye(len(covariance)) * (-minimum + 1e-14)
        digest = hashlib.sha256()
        digest.update("\n".join(unique_codes).encode("utf-8"))
        digest.update(str(signal_date.date()).encode("ascii"))
        digest.update(np.ascontiguousarray(covariance).tobytes())
        digest.update(
            np.nan_to_num(risk_frame.to_numpy(dtype=np.float64), nan=np.inf).tobytes()
        )
        return RiskEstimate(
            codes=unique_codes,
            covariance=covariance,
            observations=observations,
            method=method,
            shrinkage=shrinkage,
            window_start=pd.Timestamp(dates[0]),
            window_end=pd.Timestamp(dates[-1]),
            input_sha256=digest.hexdigest(),
            eligibility=eligibility,
        )
