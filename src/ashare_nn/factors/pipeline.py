# free signals: https://194-242-56-10.sslip.io/m/gh
"""Checkpointed factor-building pipeline for the frozen JKP133 set."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_nn.data.prepare_jkp133 import JKP133Settings
from ashare_nn.factors.accounting import (
    asof_reports_to_monthly,
    build_first_public_reports,
    compute_accounting_factors,
)
from ashare_nn.factors.derived import (
    build_corporate_monthly,
    compute_derived_factors,
)
from ashare_nn.factors.manifest import load_jkp133_manifest
from ashare_nn.factors.market import (
    build_daily_local_factor_returns,
    compute_daily_rolling_snapshots,
    compute_monthly_direct_factors,
    load_monthly_base,
)


def _atomic_parquet(frame: pd.DataFrame, path: Path, compression: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False, compression=compression)
    temporary.replace(path)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


class JKP133FactorPipeline:
    """Build auditable monthly factor layers without synthetic observations."""

    def __init__(self, settings: JKP133Settings):
        self.settings = settings
        self.manifest = load_jkp133_manifest(settings.source_manifest)

    def build_first_public_reports(self) -> dict[str, object]:
        output = (
            self.settings.processed_root
            / "financial"
            / "first_public_reports"
            / "data.parquet"
        )
        if output.exists() and not self.settings.overwrite:
            frame = pd.read_parquet(
                output,
                columns=[
                    "ts_code",
                    "end_date",
                    "availability_date",
                    "pit_version_quality",
                ],
            )
            status = "already_complete"
        else:
            frame = build_first_public_reports(self.settings.processed_root)
            _atomic_parquet(frame, output, self.settings.compression)
            status = "success"
        payload = {
            "phase": "first_public_reports",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "status": status,
            "rows": len(frame),
            "stocks": int(frame["ts_code"].nunique()),
            "period_start": frame["end_date"].min().date().isoformat(),
            "period_end": frame["end_date"].max().date().isoformat(),
            "updated_only_or_mixed_rows": int(
                frame["pit_version_quality"].eq("contains_updated_only_endpoint").sum()
            ),
        }
        _atomic_json(payload, self.settings.state_root / "first_public_reports.json")
        return payload

    def build_accounting_factors(self) -> dict[str, object]:
        reports_path = (
            self.settings.processed_root
            / "financial"
            / "first_public_reports"
            / "data.parquet"
        )
        if not reports_path.exists():
            self.build_first_public_reports()
        reports = pd.read_parquet(reports_path)
        corporate_path = (
            self.settings.processed_root
            / "corporate"
            / "monthly_events"
            / "data.parquet"
        )
        if corporate_path.exists():
            corporate = pd.read_parquet(corporate_path)
        else:
            corporate = build_corporate_monthly(self.settings.raw_root)
            _atomic_parquet(corporate, corporate_path, self.settings.compression)
        monthly_root = self.settings.processed_root / "market" / "monthly_base"
        monthly_paths = {
            int(path.parent.name.split("=", 1)[1]): path
            for path in monthly_root.glob("year=*/data.parquet")
        }
        # Fiscal-end market equity and dividends are accounting-period inputs,
        # not current signal-month inputs.  Attach them to each report before
        # the PIT as-of join.
        fiscal_market = pd.concat(
            [
                pd.read_parquet(
                    path,
                    columns=[
                        "ts_code",
                        "month",
                        "market_equity_cny",
                        "total_share_shares",
                    ],
                )
                for path in monthly_paths.values()
            ],
            ignore_index=True,
        ).drop_duplicates(["ts_code", "month"], keep="last")
        dividend_events = corporate[["ts_code", "month"]].copy()
        dividend_events["cash_div_per_share"] = corporate.get(
            "cash_div_per_share", pd.Series(np.nan, index=corporate.index)
        )
        fiscal_market = fiscal_market.merge(
            dividend_events,
            on=["ts_code", "month"],
            how="left",
            validate="one_to_one",
        ).sort_values(["ts_code", "month"], kind="stable")
        fiscal_market["dividend_amount_cny"] = (
            fiscal_market["cash_div_per_share"].fillna(0.0)
            * fiscal_market["total_share_shares"]
        )
        fiscal_market["fiscal_dividends_ttm_cny"] = fiscal_market.groupby(
            "ts_code", sort=False, observed=True
        )["dividend_amount_cny"].transform(
            lambda values: values.rolling(12, min_periods=12).sum()
        )
        fiscal_inputs = fiscal_market[
            [
                "ts_code",
                "month",
                "market_equity_cny",
                "fiscal_dividends_ttm_cny",
            ]
        ].rename(columns={"market_equity_cny": "fiscal_market_equity_cny"})
        reports = reports.copy()
        reports["month"] = reports["end_date"].dt.to_period("M").astype(str)
        reports = reports.merge(
            fiscal_inputs,
            on=["ts_code", "month"],
            how="left",
            validate="many_to_one",
        ).drop(columns="month")
        results: list[dict[str, object]] = []
        for year in sorted(monthly_paths):
            output = (
                self.settings.processed_root
                / "factors"
                / "accounting_raw"
                / f"year={year}"
                / "data.parquet"
            )
            if output.exists() and not self.settings.overwrite:
                existing = pd.read_parquet(
                    output, columns=["ts_code", "month_end", "is_eligible"]
                )
                results.append(
                    {
                        "year": year,
                        "status": "already_complete",
                        "rows": len(existing),
                    }
                )
                continue
            history_years = [
                candidate
                for candidate in sorted(monthly_paths)
                if year - 5 <= candidate <= year
            ]
            monthly = pd.concat(
                [
                    pd.read_parquet(monthly_paths[candidate])
                    for candidate in history_years
                ],
                ignore_index=True,
            )
            window_start = monthly["month_end"].min() - pd.DateOffset(years=1)
            window_reports = reports.loc[
                reports["availability_date"].le(monthly["month_end"].max())
                & reports["end_date"].ge(window_start)
            ].copy()
            panel = asof_reports_to_monthly(monthly, window_reports)
            panel = panel.merge(
                corporate,
                on=["ts_code", "month"],
                how="left",
                validate="one_to_one",
            )
            panel["repurchase_amount_cny"] = panel["repurchase_amount_cny"].fillna(0.0)
            panel["repurchase_ttm"] = panel.groupby(
                "ts_code", sort=False, observed=True
            )["repurchase_amount_cny"].transform(
                lambda values: values.rolling(12, min_periods=1).sum()
            )
            factor = compute_accounting_factors(panel)
            keys = [
                "security_id",
                "ts_code",
                "month",
                "month_end",
                "is_eligible",
                "availability_date",
                "end_date",
                "pit_version_quality",
            ]
            current = panel["month_end"].dt.year.eq(year)
            output_frame = pd.concat(
                [
                    panel.loc[current, keys].reset_index(drop=True),
                    factor.loc[current].reset_index(drop=True),
                ],
                axis=1,
            )
            _atomic_parquet(output_frame, output, self.settings.compression)
            coverage = (
                output_frame.loc[output_frame["is_eligible"]]
                .drop(columns=keys, errors="ignore")
                .notna()
                .mean()
            )
            results.append(
                {
                    "year": year,
                    "status": "success",
                    "rows": len(output_frame),
                    "factor_columns": len(factor.columns),
                    "median_eligible_coverage": float(coverage.median()),
                }
            )
        payload = {
            "phase": "accounting_factors",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "years": results,
            "year_count": len(results),
            "row_count": int(sum(int(item["rows"]) for item in results)),
        }
        _atomic_json(payload, self.settings.state_root / "accounting_factors.json")
        return payload

    def build_local_factor_returns(self) -> dict[str, object]:
        output = (
            self.settings.processed_root
            / "market"
            / "local_factor_returns"
            / "daily.parquet"
        )
        if output.exists() and not self.settings.overwrite:
            frame = pd.read_parquet(output)
            status = "already_complete"
        else:
            frame = build_daily_local_factor_returns(self.settings.processed_root)
            _atomic_parquet(frame, output, self.settings.compression)
            status = "success"
        factor_columns = [
            "mkt",
            "mkt_excess",
            "smb_ff3",
            "hml",
            "smb_hxz",
            "roe",
            "inv",
        ]
        payload = {
            "phase": "local_factor_returns",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "status": status,
            "rows": len(frame),
            "start": frame["trade_date"].min().date().isoformat(),
            "end": frame["trade_date"].max().date().isoformat(),
            "coverage": {
                column: float(frame[column].notna().mean()) for column in factor_columns
            },
        }
        _atomic_json(payload, self.settings.state_root / "local_factor_returns.json")
        return payload

    def build_monthly_market_factors(self) -> dict[str, object]:
        monthly = load_monthly_base(self.settings.processed_root)
        reports_path = (
            self.settings.processed_root
            / "financial"
            / "first_public_reports"
            / "data.parquet"
        )
        if not reports_path.exists():
            self.build_first_public_reports()
        report_dates = pd.read_parquet(reports_path, columns=["ts_code", "end_date"])
        first_accounting = (
            report_dates.groupby("ts_code", observed=True, as_index=False)["end_date"]
            .min()
            .rename(columns={"end_date": "first_accounting_obs"})
        )
        monthly = monthly.merge(
            first_accounting, on="ts_code", how="left", validate="many_to_one"
        )
        factors = compute_monthly_direct_factors(monthly)
        results: list[dict[str, object]] = []
        for year in sorted(monthly["month_end"].dt.year.unique()):
            output = (
                self.settings.processed_root
                / "factors"
                / "market_monthly_raw"
                / f"year={year}"
                / "data.parquet"
            )
            current = monthly["month_end"].dt.year.eq(year)
            frame = pd.concat(
                [
                    monthly.loc[
                        current,
                        [
                            "security_id",
                            "ts_code",
                            "month",
                            "month_end",
                            "is_eligible",
                        ],
                    ].reset_index(drop=True),
                    factors.loc[current].reset_index(drop=True),
                ],
                axis=1,
            )
            if not output.exists() or self.settings.overwrite:
                _atomic_parquet(frame, output, self.settings.compression)
                status = "success"
            else:
                status = "already_complete"
            results.append({"year": int(year), "status": status, "rows": len(frame)})
        payload = {
            "phase": "monthly_market_factors",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "factor_columns": len(factors.columns),
            "row_count": len(monthly),
            "years": results,
        }
        _atomic_json(payload, self.settings.state_root / "monthly_market_factors.json")
        return payload

    def build_daily_rolling_factors(self) -> dict[str, object]:
        factor_return_path = (
            self.settings.processed_root
            / "market"
            / "local_factor_returns"
            / "daily.parquet"
        )
        if not factor_return_path.exists():
            self.build_local_factor_returns()
        factor_returns = pd.read_parquet(factor_return_path)
        daily_paths = {
            int(path.parent.name.split("=", 1)[1]): path
            for path in (self.settings.processed_root / "market" / "daily").glob(
                "year=*/data.parquet"
            )
        }
        monthly_paths = {
            int(path.parent.name.split("=", 1)[1]): path
            for path in (self.settings.processed_root / "market" / "monthly_base").glob(
                "year=*/data.parquet"
            )
        }
        results: list[dict[str, object]] = []
        daily_columns = [
            "ts_code",
            "trade_date",
            "adj_close",
            "ret_total",
            "amount_cny",
            "turnover",
            "is_zero_volume",
        ]
        for year in sorted(daily_paths):
            output = (
                self.settings.processed_root
                / "factors"
                / "market_daily_rolling_raw"
                / f"year={year}"
                / "data.parquet"
            )
            if output.exists() and not self.settings.overwrite:
                rows = len(pd.read_parquet(output, columns=["ts_code"]))
                results.append(
                    {"year": year, "status": "already_complete", "rows": rows}
                )
                continue
            years = [
                candidate for candidate in (year - 1, year) if candidate in daily_paths
            ]
            daily = pd.concat(
                [
                    pd.read_parquet(daily_paths[candidate], columns=daily_columns)
                    for candidate in years
                ],
                ignore_index=True,
            )
            month_ends = pd.read_parquet(
                monthly_paths[year],
                columns=["ts_code", "month", "is_eligible"],
            )
            snapshots = compute_daily_rolling_snapshots(
                daily, month_ends, factor_returns
            )
            _atomic_parquet(snapshots, output, self.settings.compression)
            results.append({"year": year, "status": "success", "rows": len(snapshots)})
        payload = {
            "phase": "daily_rolling_factors",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "years": results,
            "row_count": int(sum(int(item["rows"]) for item in results)),
        }
        _atomic_json(payload, self.settings.state_root / "daily_rolling_factors.json")
        return payload

    def build_derived_factors(self) -> dict[str, object]:
        monthly = load_monthly_base(self.settings.processed_root)
        accounting_columns = [
            "eqnetis_at",
            "at_me",
            "be_me",
            "ni_be",
            "ni_me",
            "nix_me",
            "roe_ival",
            "sale_gr1",
            "sale_me",
            "gp_at",
            "ocf_at",
            "oaccruals_at",
            "o_score",
            "niq_at",
        ]
        accounting_paths = sorted(
            (self.settings.processed_root / "factors" / "accounting_raw").glob(
                "year=*/data.parquet"
            )
        )
        accounting = pd.concat(
            [
                pd.read_parquet(path, columns=["ts_code", "month", *accounting_columns])
                for path in accounting_paths
            ],
            ignore_index=True,
        )
        market_paths = sorted(
            (self.settings.processed_root / "factors" / "market_monthly_raw").glob(
                "year=*/data.parquet"
            )
        )
        market = pd.concat(
            [
                pd.read_parquet(
                    path, columns=["ts_code", "month", "ret_1_0", "ret_12_1"]
                )
                for path in market_paths
            ],
            ignore_index=True,
        )
        monthly = monthly.merge(
            market, on=["ts_code", "month"], how="left", validate="one_to_one"
        )
        corporate_path = (
            self.settings.processed_root
            / "corporate"
            / "monthly_events"
            / "data.parquet"
        )
        if corporate_path.exists() and not self.settings.overwrite:
            corporate = pd.read_parquet(corporate_path)
        else:
            corporate = build_corporate_monthly(self.settings.raw_root)
            _atomic_parquet(corporate, corporate_path, self.settings.compression)
        daily_factor_returns = pd.read_parquet(
            self.settings.processed_root
            / "market"
            / "local_factor_returns"
            / "daily.parquet"
        )
        derived = compute_derived_factors(
            monthly, accounting, corporate, daily_factor_returns
        )
        results: list[dict[str, object]] = []
        month_year = pd.PeriodIndex(derived["month"], freq="M").year
        for year in sorted(month_year.unique()):
            output = (
                self.settings.processed_root
                / "factors"
                / "derived_raw"
                / f"year={year}"
                / "data.parquet"
            )
            current = month_year == year
            frame = derived.loc[current].reset_index(drop=True)
            _atomic_parquet(frame, output, self.settings.compression)
            results.append({"year": int(year), "status": "success", "rows": len(frame)})
        payload = {
            "phase": "derived_factors",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "factor_columns": len(derived.columns) - 2,
            "row_count": len(derived),
            "years": results,
        }
        _atomic_json(payload, self.settings.state_root / "derived_factors.json")
        return payload

    def build_final_panel(self) -> dict[str, object]:
        codes = list(self.manifest.codes)
        roots = {
            "accounting": self.settings.processed_root / "factors" / "accounting_raw",
            "monthly": self.settings.processed_root / "factors" / "market_monthly_raw",
            "daily": self.settings.processed_root
            / "factors"
            / "market_daily_rolling_raw",
            "derived": self.settings.processed_root / "factors" / "derived_raw",
        }
        years = sorted(
            int(path.parent.name.split("=", 1)[1])
            for path in roots["accounting"].glob("year=*/data.parquet")
        )
        coverage_rows: list[dict[str, object]] = []
        year_rows: list[dict[str, object]] = []
        pit_violations = 0
        for year in years:
            monthly_path = (
                self.settings.processed_root
                / "market"
                / "monthly_base"
                / f"year={year}"
                / "data.parquet"
            )
            base = pd.read_parquet(
                monthly_path,
                columns=[
                    "security_id",
                    "ts_code",
                    "month",
                    "month_end",
                    "is_eligible",
                    "is_financial",
                    "is_st",
                    "has_minimum_history",
                    "passes_size_filter",
                ],
            )
            accounting_path = roots["accounting"] / f"year={year}" / "data.parquet"
            accounting = pd.read_parquet(accounting_path)
            pit_violations += int(
                accounting["availability_date"]
                .dt.normalize()
                .ge(accounting["month_end"].dt.normalize())
                .sum()
            )
            availability = accounting[
                [
                    "ts_code",
                    "security_id",
                    "month",
                    "availability_date",
                    "end_date",
                    "pit_version_quality",
                ]
            ]
            frame = base.merge(
                availability,
                on=["security_id", "ts_code", "month"],
                how="left",
                validate="one_to_one",
            )
            for root in roots.values():
                layer = pd.read_parquet(root / f"year={year}" / "data.parquet")
                layer_codes = [column for column in layer.columns if column in codes]
                frame = frame.merge(
                    layer[["ts_code", "month", *layer_codes]],
                    on=["ts_code", "month"],
                    how="left",
                    validate="one_to_one",
                )
            duplicated = frame.columns[frame.columns.duplicated()].tolist()
            if duplicated:
                raise ValueError(f"Duplicate final-panel columns: {duplicated}")
            missing = [code for code in codes if code not in frame]
            if missing:
                raise ValueError(f"Missing JKP133 factor columns: {missing}")
            clean_factors = frame[codes].replace([np.inf, -np.inf], np.nan)
            factor_coverage = (
                clean_factors.notna().mean(axis=1).rename("factor_coverage")
            )
            passes_universe_filters = (
                frame["is_eligible"].copy().rename("passes_universe_filters")
            )
            passes_factor_coverage = (
                passes_universe_filters & factor_coverage.ge(0.50)
            ).rename("passes_factor_coverage")
            frame = pd.concat(
                [
                    frame.drop(columns=codes + ["is_eligible"]),
                    clean_factors,
                    factor_coverage,
                    passes_universe_filters,
                    passes_factor_coverage,
                ],
                axis=1,
            )
            # The strategy's final eligible universe includes the fixed 50%
            # coverage gate.  Retain the pre-coverage flag for diagnostics but
            # never rank or train on rows that fail coverage.
            frame["is_eligible"] = frame["passes_factor_coverage"]
            raw_output = (
                self.settings.processed_root
                / "factors"
                / "jkp133_raw"
                / f"year={year}"
                / "data.parquet"
            )
            _atomic_parquet(frame, raw_output, self.settings.compression)

            ranked_metadata = frame[
                [
                    "security_id",
                    "ts_code",
                    "month",
                    "month_end",
                    "is_eligible",
                    "factor_coverage",
                    "passes_factor_coverage",
                ]
            ].copy()
            ranked_values = pd.DataFrame(np.nan, index=frame.index, columns=codes)
            eligible = frame["is_eligible"]
            eligible_ranks = (
                frame.loc[eligible, ["month", *codes]]
                .groupby("month", observed=True)[codes]
                .rank(method="average", pct=True)
                .mul(2)
                .sub(1)
            )
            ranked_values.loc[eligible, codes] = eligible_ranks.fillna(0).to_numpy()
            ranked = pd.concat([ranked_metadata, ranked_values], axis=1)
            ranked_output = (
                self.settings.processed_root
                / "factors"
                / "jkp133_ranked"
                / f"year={year}"
                / "data.parquet"
            )
            _atomic_parquet(ranked, ranked_output, self.settings.compression)
            eligible_frame = frame.loc[eligible]
            for code in codes:
                values = eligible_frame[code]
                coverage_rows.append(
                    {
                        "year": year,
                        "factor": code,
                        "eligible_rows": len(eligible_frame),
                        "non_null_rows": int(values.notna().sum()),
                        "coverage": float(values.notna().mean()),
                        "unique_non_null": int(values.nunique(dropna=True)),
                    }
                )
            year_rows.append(
                {
                    "year": year,
                    "rows": len(frame),
                    "pre_coverage_eligible_rows": int(
                        frame["passes_universe_filters"].sum()
                    ),
                    "eligible_rows": int(eligible.sum()),
                    "coverage_pass_rows": int(frame["passes_factor_coverage"].sum()),
                    "median_factor_coverage": float(
                        frame.loc[eligible, "factor_coverage"].median()
                    ),
                }
            )
        coverage = pd.DataFrame(coverage_rows)
        coverage_path = (
            self.settings.processed_root / "audit" / "factor_coverage_by_year.parquet"
        )
        _atomic_parquet(coverage, coverage_path, self.settings.compression)
        formal = coverage.loc[coverage["year"].between(2011, 2025)]
        all_empty = sorted(
            formal.groupby("factor", observed=True)["non_null_rows"]
            .sum()
            .loc[lambda values: values.eq(0)]
            .index.tolist()
        )
        constant = sorted(
            formal.groupby("factor", observed=True)["unique_non_null"]
            .max()
            .loc[lambda values: values.le(1)]
            .index.tolist()
        )
        payload = {
            "phase": "final_panel",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "real_data_only": True,
            "factor_count": len(codes),
            "model_input_dimension": len(codes) + 1,
            "years": year_rows,
            "row_count": int(sum(item["rows"] for item in year_rows)),
            "pit_violations": pit_violations,
            "all_empty_factors_2011_2025": all_empty,
            "constant_factors_2011_2025": constant,
            "coverage_audit": coverage_path.as_posix(),
        }
        _atomic_json(
            payload, self.settings.processed_root / "audit" / "final_panel.json"
        )
        _atomic_json(payload, self.settings.state_root / "final_panel.json")
        return payload
