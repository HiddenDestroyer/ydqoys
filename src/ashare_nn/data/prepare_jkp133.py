# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Build checkpointed, real-data input layers for the frozen JKP133 strategy."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ashare_nn.factors.manifest import FactorManifest, load_jkp133_manifest

PRICE_COLUMNS = (
    "ts_code",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "pct_chg",
    "vol",
    "amount",
)
DAILY_BASIC_COLUMNS = (
    "ts_code",
    "trade_date",
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "pe",
    "pe_ttm",
    "pb",
    "ps",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "free_share",
    "total_mv",
    "circ_mv",
)


@dataclass(frozen=True)
class JKP133Settings:
    """Paths and immutable processing choices."""

    source_manifest: Path
    raw_root: Path
    processed_root: Path
    state_root: Path
    start_date: str
    end_date: str
    overwrite: bool = False
    compression: str = "zstd"
    exclude_bottom_market_cap_fraction: float | None = 0.30

    @classmethod
    def from_yaml(cls, path: Path) -> JKP133Settings:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        data = payload["data"]
        processing = payload["processing"]
        universe = payload.get("universe", {})
        size_cut = universe.get("exclude_bottom_market_cap_fraction", 0.30)
        if size_cut is not None:
            size_cut = float(size_cut)
            if not 0 <= size_cut < 1:
                raise ValueError(
                    "exclude_bottom_market_cap_fraction must be null or in [0, 1)"
                )
        return cls(
            source_manifest=Path(payload["factor_definition"]["source_yaml"]),
            raw_root=Path(data["raw_root"]),
            processed_root=Path(data["processed_root"]),
            state_root=Path(data["state_root"]),
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            overwrite=bool(processing.get("overwrite", False)),
            compression=str(processing.get("parquet_compression", "zstd")),
            exclude_bottom_market_cap_fraction=size_cut,
        )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _read_nonempty(
    paths: Iterable[Path], columns: Iterable[str] | None = None
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    requested = list(columns) if columns is not None else None
    for path in paths:
        frame = pd.read_parquet(path, columns=requested)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=requested)
    return pd.concat(frames, ignore_index=True)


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


def _is_sh_sz(code: pd.Series) -> pd.Series:
    """Return only ordinary RMB A-share security codes on SSE/SZSE.

    A generic six-digit ``.SH``/``.SZ`` test also admits B shares, ETFs,
    bonds and other exchange instruments.  The frozen strategy is narrower:
    Shanghai main/STAR A shares and Shenzhen main/ChiNext A shares only.
    ``stock_basic.curr_type == CNY`` is checked separately when that metadata
    is available.
    """

    values = code.astype("string")
    return values.str.fullmatch(
        r"(?:(?:600|601|603|605|688)\d{3}\.SH|"
        r"(?:000|001|002|003|300|301)\d{3}\.SZ)",
        na=False,
    )


def _ordinary_a_share_master_mask(stocks: pd.DataFrame) -> pd.Series:
    """Fail closed when stock-master exchange/currency metadata is invalid."""

    valid = _is_sh_sz(stocks["ts_code"])
    if "exchange" in stocks:
        valid &= stocks["exchange"].astype("string").isin(["SSE", "SZSE"])
    else:
        valid &= False
    if "curr_type" in stocks:
        valid &= stocks["curr_type"].astype("string").eq("CNY")
    else:
        valid &= False
    return valid


class JKP133Preparer:
    """Create deterministic reference, daily, monthly and PIT financial layers."""

    def __init__(self, settings: JKP133Settings):
        self.settings = settings
        self.manifest: FactorManifest = load_jkp133_manifest(settings.source_manifest)

    def prepare_metadata(self) -> dict[str, object]:
        snapshot = self.settings.processed_root / "metadata" / "factor_manifest.json"
        self.manifest.write_snapshot(snapshot)
        factor_rows = pd.DataFrame(
            [
                {
                    "position": position,
                    "source_index": factor["index"],
                    "code": factor["code"],
                    "name_en": factor.get("name_en"),
                    "name_zh": factor.get("name_zh"),
                    "cluster": factor.get("official_cluster"),
                    "input_frequency": factor.get("input_frequency"),
                    "official_formula": factor.get("official_formula"),
                }
                for position, factor in enumerate(self.manifest.factors, start=1)
            ]
        )
        _atomic_parquet(
            factor_rows,
            self.settings.processed_root / "metadata" / "factors.parquet",
            self.settings.compression,
        )
        payload = {
            "phase": "metadata",
            "generated_at_utc": _utc_now(),
            "factor_count": len(factor_rows),
            "model_input_dimension": self.manifest.model_input_dimension,
            "excluded_factors": list(self.manifest.excluded),
            "factor_manifest": snapshot.as_posix(),
        }
        self._write_phase_state("metadata", payload)
        return payload

    def prepare_reference(self) -> dict[str, object]:
        output = self.settings.processed_root / "reference"
        stock_files = sorted(
            (self.settings.raw_root / "reference" / "stock_basic").rglob("*.parquet")
        )
        stocks = _read_nonempty(stock_files)
        stocks = stocks.loc[_ordinary_a_share_master_mask(stocks)].copy()
        stocks = stocks.sort_values(
            ["ts_code", "list_status"], kind="stable"
        ).drop_duplicates("ts_code", keep="first")
        for column in ("list_date", "delist_date"):
            stocks[column] = pd.to_datetime(
                stocks[column], format="%Y%m%d", errors="coerce"
            )
        # Tushare exposes one permanent issue code per listed security in this
        # raw snapshot, but supplies no historical code-change relationship.
        # Preserve an explicit internal key and a mapping artifact so all
        # downstream tables can join on a stable identifier without silently
        # mistaking display symbols for identity.
        stocks["security_id"] = stocks["ts_code"].astype("string")
        stocks["security_id_source"] = "tushare_ts_code_issue_id"
        _atomic_parquet(
            stocks, output / "stock_master.parquet", self.settings.compression
        )
        security_map = stocks[
            ["security_id", "ts_code", "symbol", "exchange", "list_date", "delist_date"]
        ].copy()
        security_map["mapping_quality"] = "one_to_one_no_code_history_in_source"
        _atomic_parquet(
            security_map,
            output / "security_id_map.parquet",
            self.settings.compression,
        )

        industry_files = sorted(
            (self.settings.raw_root / "reference" / "index_member_all").rglob(
                "*.parquet"
            )
        )
        industry = _read_nonempty(industry_files)
        if not industry.empty:
            industry = industry.loc[_is_sh_sz(industry["ts_code"])].copy()
            for column in ("in_date", "out_date"):
                industry[column] = pd.to_datetime(
                    industry[column], format="%Y%m%d", errors="coerce"
                )
            industry = industry.drop_duplicates(
                ["ts_code", "l3_code", "in_date", "out_date"]
            ).sort_values(["ts_code", "in_date", "l3_code"], kind="stable")
        _atomic_parquet(
            industry, output / "industry_history.parquet", self.settings.compression
        )

        name_files = sorted(
            (self.settings.raw_root / "corporate" / "namechange").rglob("*.parquet")
        )
        names = _read_nonempty(name_files)
        if not names.empty:
            names = names.loc[_is_sh_sz(names["ts_code"])].copy()
            names["is_st_name"] = (
                names["name"].astype("string").str.contains("ST", case=False, na=False)
            )
            for column in ("start_date", "end_date", "ann_date"):
                names[column] = pd.to_datetime(
                    names[column], format="%Y%m%d", errors="coerce"
                )
            names = names.sort_values(
                ["ts_code", "start_date", "ann_date"], kind="stable"
            ).drop_duplicates(
                ["ts_code", "name", "start_date", "end_date"], keep="last"
            )
        _atomic_parquet(
            names, output / "name_history.parquet", self.settings.compression
        )

        calendar_path = (
            self.settings.raw_root
            / "reference"
            / "trade_cal"
            / "exchange=SSE"
            / "data.parquet"
        )
        calendar = pd.read_parquet(calendar_path)
        calendar["cal_date"] = pd.to_datetime(
            calendar["cal_date"], format="%Y%m%d", errors="coerce"
        )
        calendar = calendar.loc[
            (calendar["is_open"] == 1)
            & calendar["cal_date"].between(
                pd.Timestamp(self.settings.start_date),
                pd.Timestamp(self.settings.end_date),
            )
        ].sort_values("cal_date")
        calendar["trading_day_number"] = np.arange(1, len(calendar) + 1)
        calendar["month"] = calendar["cal_date"].dt.to_period("M").astype(str)
        month_ends = calendar.groupby("month", as_index=False).tail(1).copy()
        _atomic_parquet(
            calendar,
            output / "trading_calendar.parquet",
            self.settings.compression,
        )
        _atomic_parquet(
            month_ends,
            output / "month_ends.parquet",
            self.settings.compression,
        )
        payload = {
            "phase": "reference",
            "generated_at_utc": _utc_now(),
            "stock_count": len(stocks),
            "security_id_count": int(stocks["security_id"].nunique()),
            "security_id_mapping_quality": "one_to_one_no_code_history_in_source",
            "industry_membership_rows": len(industry),
            "name_history_rows": len(names),
            "trading_days": len(calendar),
            "months": len(month_ends),
            "calendar_start": calendar["cal_date"].min().date().isoformat(),
            "calendar_end": calendar["cal_date"].max().date().isoformat(),
        }
        self._write_phase_state("reference", payload)
        return payload

    def prepare_daily(self) -> dict[str, object]:
        price_paths = self._price_paths()
        years = sorted(
            {
                int(path.parent.name.split("=", 1)[1][:4])
                for path in price_paths
                if self.settings.start_date
                <= path.parent.name.split("=", 1)[1]
                <= self.settings.end_date
            }
        )
        prior_adjusted_close: pd.Series | None = None
        results: list[dict[str, object]] = []
        for year in years:
            output_path = (
                self.settings.processed_root
                / "market"
                / "daily"
                / f"year={year}"
                / "data.parquet"
            )
            if output_path.exists() and not self.settings.overwrite:
                frame = pd.read_parquet(
                    output_path, columns=["ts_code", "trade_date", "adj_close"]
                )
                prior_adjusted_close = (
                    frame.sort_values(["ts_code", "trade_date"])
                    .groupby("ts_code", sort=False)["adj_close"]
                    .last()
                )
                results.append(
                    {"year": year, "status": "already_complete", "rows": len(frame)}
                )
                continue
            paths = [
                path
                for path in price_paths
                if path.parent.name.startswith(f"trade_date={year}")
                and self.settings.start_date
                <= path.parent.name.split("=", 1)[1]
                <= self.settings.end_date
            ]
            daily_frames: list[pd.DataFrame] = []
            for price_path in paths:
                trade_date = price_path.parent.name.split("=", 1)[1]
                prices = pd.read_parquet(price_path, columns=list(PRICE_COLUMNS))
                if prices.empty:
                    continue
                prices = prices.loc[_is_sh_sz(prices["ts_code"])].copy()
                adjustment_path = (
                    self.settings.raw_root
                    / "market"
                    / "adj_factor"
                    / f"trade_date={trade_date}"
                    / "data.parquet"
                )
                basic_path = (
                    self.settings.raw_root
                    / "market"
                    / "daily_basic"
                    / f"trade_date={trade_date}"
                    / "data.parquet"
                )
                adjustment = pd.read_parquet(
                    adjustment_path, columns=["ts_code", "adj_factor"]
                )
                basics = pd.read_parquet(basic_path, columns=list(DAILY_BASIC_COLUMNS))
                basics = basics.drop(columns=["trade_date"], errors="ignore")
                day = prices.merge(
                    adjustment, on="ts_code", how="left", validate="one_to_one"
                )
                day = day.merge(basics, on="ts_code", how="left", validate="one_to_one")
                daily_frames.append(day)
            if not daily_frames:
                continue
            frame = pd.concat(daily_frames, ignore_index=True)
            frame["trade_date"] = pd.to_datetime(
                frame["trade_date"], format="%Y%m%d", errors="raise"
            )
            frame = frame.sort_values(["ts_code", "trade_date"], kind="stable")
            frame["adj_close"] = frame["close"] * frame["adj_factor"]
            previous = frame.groupby("ts_code", sort=False)["adj_close"].shift(1)
            if prior_adjusted_close is not None:
                first = ~frame["ts_code"].duplicated()
                previous.loc[first] = frame.loc[first, "ts_code"].map(
                    prior_adjusted_close
                )
            frame["ret_total"] = frame["adj_close"].div(previous).sub(1)
            frame["ret_total"] = frame["ret_total"].where(
                frame["ret_total"].between(-0.8, 10.0)
            )
            frame["security_id"] = frame["ts_code"].astype("string")
            frame["volume_shares"] = frame["vol"] * 100.0
            frame["amount_cny"] = frame["amount"] * 1000.0
            frame["total_share_shares"] = frame["total_share"] * 10000.0
            frame["float_share_shares"] = frame["float_share"] * 10000.0
            frame["free_share_shares"] = frame["free_share"] * 10000.0
            frame["market_equity_cny"] = frame["total_mv"] * 10000.0
            frame["float_market_equity_cny"] = frame["circ_mv"] * 10000.0
            frame["turnover"] = frame["turnover_rate"].div(100.0)
            frame["turnover_free"] = frame["turnover_rate_f"].div(100.0)
            frame["is_zero_volume"] = frame["volume_shares"].fillna(0).eq(0)
            keep = [
                "security_id",
                "ts_code",
                "trade_date",
                "open",
                "high",
                "low",
                "close",
                "pre_close",
                "adj_factor",
                "adj_close",
                "ret_total",
                "volume_shares",
                "amount_cny",
                "turnover",
                "turnover_free",
                "volume_ratio",
                "pe",
                "pe_ttm",
                "pb",
                "ps",
                "ps_ttm",
                "dv_ratio",
                "dv_ttm",
                "total_share_shares",
                "float_share_shares",
                "free_share_shares",
                "market_equity_cny",
                "float_market_equity_cny",
                "is_zero_volume",
            ]
            frame = frame[keep]
            _atomic_parquet(frame, output_path, self.settings.compression)
            prior_adjusted_close = frame.groupby("ts_code", sort=False)[
                "adj_close"
            ].last()
            results.append({"year": year, "status": "success", "rows": len(frame)})
        payload = {
            "phase": "daily",
            "generated_at_utc": _utc_now(),
            "years": results,
            "year_count": len(results),
            "row_count": int(sum(int(item["rows"]) for item in results)),
        }
        self._write_phase_state("daily", payload)
        return payload

    def prepare_financials(self) -> dict[str, object]:
        results: dict[str, object] = {}
        for api in (
            "income_vip",
            "balancesheet_vip",
            "cashflow_vip",
            "fina_indicator_vip",
        ):
            output_path = (
                self.settings.processed_root
                / "financial"
                / "pit_statements"
                / f"endpoint={api}"
                / "data.parquet"
            )
            if output_path.exists() and not self.settings.overwrite:
                rows = len(pd.read_parquet(output_path, columns=["ts_code"]))
                results[api] = {"status": "already_complete", "rows": rows}
                continue
            endpoint_root = self.settings.raw_root / "financial" / api
            full_root = endpoint_root / "full"
            paths = sorted(
                (full_root if full_root.exists() else endpoint_root).rglob("*.parquet")
            )
            frame = _read_nonempty(paths)
            frame = frame.loc[_is_sh_sz(frame["ts_code"])].copy()
            if "report_type" in frame:
                frame = frame.loc[frame["report_type"].astype("string").eq("1")]
            if "comp_type" in frame:
                frame = frame.loc[frame["comp_type"].astype("string").eq("1")]
            for column in ("ann_date", "f_ann_date", "end_date"):
                if column in frame:
                    frame[column] = pd.to_datetime(
                        frame[column], format="%Y%m%d", errors="coerce"
                    )
            if "f_ann_date" in frame:
                frame["availability_date"] = frame["f_ann_date"].fillna(
                    frame["ann_date"]
                )
            else:
                frame["availability_date"] = frame["ann_date"]
            frame = frame.loc[
                frame["end_date"].between(
                    pd.Timestamp(self.settings.start_date),
                    pd.Timestamp(self.settings.end_date),
                )
                & frame["availability_date"].notna()
            ].copy()
            key = ["ts_code", "end_date", "availability_date"]
            if "report_type" in frame:
                key.append("report_type")
            frame["pit_version_quality"] = np.where(
                frame.get("update_flag", "0").astype("string").eq("0"),
                "original_flag",
                "updated_only",
            )
            frame["_prefer_original"] = (
                frame["pit_version_quality"].eq("original_flag").astype(int)
            )
            frame = frame.sort_values(key + ["_prefer_original"], kind="stable")
            frame = frame.drop_duplicates(key, keep="last").drop(
                columns=["_prefer_original"]
            )
            frame = frame.sort_values(
                ["ts_code", "availability_date", "end_date"], kind="stable"
            )
            _atomic_parquet(frame, output_path, self.settings.compression)
            results[api] = {
                "status": "success",
                "rows": len(frame),
                "stocks": int(frame["ts_code"].nunique()),
                "updated_only_rows": int(
                    frame["pit_version_quality"].eq("updated_only").sum()
                ),
                "availability_start": frame["availability_date"]
                .min()
                .date()
                .isoformat(),
                "availability_end": frame["availability_date"].max().date().isoformat(),
            }
        payload = {
            "phase": "financials",
            "generated_at_utc": _utc_now(),
            "endpoints": results,
        }
        self._write_phase_state("financials", payload)
        return payload

    def prepare_monthly(self) -> dict[str, object]:
        """Aggregate normalized daily data and apply historical universe gates."""
        daily_paths = sorted(
            (self.settings.processed_root / "market" / "daily").glob(
                "year=*/data.parquet"
            )
        )
        prior_observation_counts: dict[str, int] = {}
        prior_first_valid_market_obs: dict[str, pd.Timestamp] = {}
        exchange_month_ends = pd.read_parquet(
            self.settings.processed_root / "reference" / "month_ends.parquet",
            columns=["month", "cal_date"],
        )
        signal_date_by_month = exchange_month_ends.set_index("month")["cal_date"]
        yearly: list[dict[str, object]] = []
        for daily_path in daily_paths:
            year = int(daily_path.parent.name.split("=", 1)[1])
            output_path = (
                self.settings.processed_root
                / "market"
                / "monthly_base"
                / f"year={year}"
                / "data.parquet"
            )
            if output_path.exists() and not self.settings.overwrite:
                frame = pd.read_parquet(
                    output_path,
                    columns=[
                        "ts_code",
                        "listed_trading_observations",
                        "first_valid_market_obs",
                    ],
                )
                if not frame.empty:
                    prior_observation_counts.update(
                        frame.groupby("ts_code", sort=False)[
                            "listed_trading_observations"
                        ]
                        .last()
                        .astype(int)
                        .to_dict()
                    )
                    prior_first_valid_market_obs.update(
                        frame.dropna(subset=["first_valid_market_obs"])
                        .groupby("ts_code", sort=False)["first_valid_market_obs"]
                        .last()
                        .to_dict()
                    )
                yearly.append(
                    {"year": year, "status": "already_complete", "rows": len(frame)}
                )
                continue
            daily = pd.read_parquet(daily_path)
            daily = daily.sort_values(["ts_code", "trade_date"], kind="stable")
            within_year = daily.groupby("ts_code", sort=False).cumcount().add(1)
            prior = daily["ts_code"].map(prior_observation_counts).fillna(0).astype(int)
            daily["listed_trading_observations"] = within_year.add(prior)
            valid_market_obs = (
                daily["close"].gt(0)
                & daily["adj_close"].gt(0)
                & daily["adj_factor"].gt(0)
            )
            first_in_year = (
                daily["trade_date"]
                .where(valid_market_obs)
                .groupby(daily["ts_code"], sort=False)
                .transform("min")
            )
            prior_first = daily["ts_code"].map(prior_first_valid_market_obs)
            daily["first_valid_market_obs"] = prior_first.fillna(first_in_year)
            daily["month"] = daily["trade_date"].dt.to_period("M").astype(str)
            daily["log1p_ret"] = np.log1p(daily["ret_total"])
            groups = daily.groupby(["ts_code", "month"], sort=False, observed=True)
            totals = groups.agg(
                monthly_log_return=("log1p_ret", "sum"),
                trading_observations=("trade_date", "size"),
                valid_return_observations=("ret_total", "count"),
                monthly_volume_shares=("volume_shares", "sum"),
                monthly_amount_cny=("amount_cny", "sum"),
                zero_volume_days=("is_zero_volume", "sum"),
                high_1m=("adj_close", "max"),
            ).reset_index()
            totals["ret_1_0_raw"] = np.expm1(totals["monthly_log_return"])
            last = daily.drop_duplicates(["ts_code", "month"], keep="last").copy()
            last = last[
                [
                    "security_id",
                    "ts_code",
                    "month",
                    "trade_date",
                    "close",
                    "adj_close",
                    "adj_factor",
                    "free_share_shares",
                    "total_share_shares",
                    "float_share_shares",
                    "market_equity_cny",
                    "float_market_equity_cny",
                    "dv_ttm",
                    "volume_shares",
                    "amount_cny",
                    "listed_trading_observations",
                    "first_valid_market_obs",
                ]
            ].rename(columns={"trade_date": "stock_month_end_trade_date"})
            monthly = last.merge(
                totals,
                on=["ts_code", "month"],
                how="left",
                validate="one_to_one",
            )
            monthly["free_float_market_equity_cny"] = (
                monthly["free_share_shares"] * monthly["close"]
            )
            monthly["month_end"] = monthly["month"].map(signal_date_by_month)
            if monthly["month_end"].isna().any():
                missing = sorted(
                    monthly.loc[monthly["month_end"].isna(), "month"].unique()
                )
                raise RuntimeError(
                    f"missing exchange month-end dates for monthly rows: {missing}"
                )
            monthly = self._apply_universe_flags(monthly)
            monthly = monthly.sort_values(
                ["month_end", "ts_code"], kind="stable"
            ).reset_index(drop=True)
            _atomic_parquet(monthly, output_path, self.settings.compression)
            prior_observation_counts.update(
                monthly.groupby("ts_code", sort=False)["listed_trading_observations"]
                .last()
                .astype(int)
                .to_dict()
            )
            prior_first_valid_market_obs.update(
                monthly.dropna(subset=["first_valid_market_obs"])
                .groupby("ts_code", sort=False)["first_valid_market_obs"]
                .last()
                .to_dict()
            )
            yearly.append(
                {
                    "year": year,
                    "status": "success",
                    "rows": len(monthly),
                    "eligible_rows": int(monthly["is_eligible"].sum()),
                }
            )
        payload = {
            "phase": "monthly",
            "generated_at_utc": _utc_now(),
            "years": yearly,
            "year_count": len(yearly),
            "row_count": int(sum(int(item["rows"]) for item in yearly)),
            "eligible_rows": int(
                sum(int(item.get("eligible_rows", 0)) for item in yearly)
            ),
        }
        self._write_phase_state("monthly", payload)
        return payload

    def _apply_universe_flags(self, monthly: pd.DataFrame) -> pd.DataFrame:
        reference = self.settings.processed_root / "reference"
        stocks = pd.read_parquet(reference / "stock_master.parquet")
        monthly = monthly.merge(
            stocks[
                [
                    "ts_code",
                    "list_date",
                    "delist_date",
                    "list_status",
                    "exchange",
                    "curr_type",
                    "security_id",
                    "security_id_source",
                ]
            ].rename(columns={"security_id": "master_security_id"}),
            on="ts_code",
            how="left",
            validate="many_to_one",
        )
        if "security_id" not in monthly:
            monthly["security_id"] = monthly["master_security_id"]
        inconsistent_security_id = (
            monthly["security_id"].notna()
            & monthly["master_security_id"].notna()
            & monthly["security_id"].ne(monthly["master_security_id"])
        )
        if inconsistent_security_id.any():
            raise RuntimeError("daily and stock-master security_id mappings disagree")
        monthly["security_id"] = monthly["security_id"].fillna(
            monthly["master_security_id"]
        )
        monthly = monthly.drop(columns=["master_security_id"])
        observed_market_start = pd.to_datetime(monthly["first_valid_market_obs"])
        listed_start = pd.to_datetime(monthly["list_date"])
        use_listing_history = listed_start.notna() & (
            observed_market_start.isna() | listed_start.le(observed_market_start)
        )
        monthly["first_valid_market_obs"] = observed_market_start.where(
            ~use_listing_history, listed_start
        )
        monthly["first_valid_market_obs_source"] = np.select(
            [use_listing_history, observed_market_start.notna()],
            ["stock_master_list_date", "daily_market_observation"],
            default="missing",
        )
        monthly["is_ordinary_rmb_a_share"] = (
            _is_sh_sz(monthly["ts_code"])
            & monthly["exchange"].astype("string").isin(["SSE", "SZSE"])
            & monthly["curr_type"].astype("string").eq("CNY")
            & monthly["security_id"].notna()
        )
        monthly["has_supported_listing_status"] = (
            monthly["list_status"].astype("string").isin(["L", "D"])
        )
        monthly["is_listed"] = monthly["list_date"].le(monthly["month_end"]) & (
            monthly["delist_date"].isna()
            | monthly["delist_date"].gt(monthly["month_end"])
        )
        monthly["has_minimum_history"] = monthly["listed_trading_observations"].ge(252)

        industry = pd.read_parquet(reference / "industry_history.parquet")
        industry_columns = [
            "l1_code",
            "l1_name",
            "l2_code",
            "l2_name",
            "l3_code",
            "l3_name",
        ]
        industry_snapshot = self._interval_snapshot_at_signal(
            monthly,
            industry[["ts_code", "in_date", "out_date", *industry_columns]],
            "in_date",
            "out_date",
            industry_columns,
        )
        monthly[industry_columns] = industry_snapshot[industry_columns]
        monthly["has_historical_industry"] = industry_snapshot["has_interval"]
        monthly["is_financial"] = monthly["l1_name"].isin(
            ["\u94f6\u884c", "\u975e\u94f6\u91d1\u878d"]
        )
        monthly["industry_source"] = np.where(
            monthly["has_historical_industry"],
            "sw2021_history",
            "missing_excluded",
        )

        names = pd.read_parquet(reference / "name_history.parquet")
        name_snapshot = self._interval_snapshot_at_signal(
            monthly,
            names[["ts_code", "start_date", "end_date", "name"]],
            "start_date",
            "end_date",
            ["name"],
        )
        monthly["historical_name"] = name_snapshot["name"]
        monthly["has_historical_name_status"] = name_snapshot["has_interval"]
        historical_name = monthly["historical_name"].astype("string")
        monthly["is_st"] = historical_name.str.contains(
            r"(?:ST|PT)", case=False, regex=True, na=False
        )
        monthly["is_delisting_period"] = historical_name.str.contains(
            "\u9000", regex=False, na=False
        )
        monthly["st_source"] = np.where(
            monthly["has_historical_name_status"],
            "name_history_at_signal",
            "missing_excluded",
        )

        # There is no independent historical suspension-status endpoint in the
        # supplied raw files.  The only safe monthly signal universe is thus a
        # security with a positive-price, positive-volume observation on the
        # exchange's actual final trading day.  Missing/stale rows fail closed.
        monthly["has_valid_month_end_trade"] = (
            monthly["stock_month_end_trade_date"].eq(monthly["month_end"])
            & monthly["close"].gt(0)
            & monthly["adj_close"].gt(0)
            & monthly["adj_factor"].gt(0)
            & monthly["volume_shares"].gt(0)
            & monthly["amount_cny"].gt(0)
        )
        monthly["pause_status_source"] = "month_end_trade_observation_fail_closed"

        dense_eligible = self._dense_universe_eligibility(monthly)
        monthly = self._apply_market_cap_filter(
            monthly,
            dense_eligible,
            self.settings.exclude_bottom_market_cap_fraction,
        )
        monthly["is_eligible"] = dense_eligible & monthly["passes_size_filter"]
        return monthly

    @staticmethod
    def _dense_universe_eligibility(monthly: pd.DataFrame) -> pd.Series:
        """Return the non-size eligibility gate for the prediction universe."""
        return (
            monthly["is_ordinary_rmb_a_share"].fillna(False)
            & monthly["has_supported_listing_status"].fillna(False)
            & monthly["is_listed"].fillna(False)
            & monthly["has_minimum_history"].fillna(False)
            & monthly["has_historical_industry"].fillna(False)
            & ~monthly["is_financial"].fillna(True)
            & monthly["has_historical_name_status"].fillna(False)
            & ~monthly["is_st"].fillna(True)
            & ~monthly["is_delisting_period"].fillna(True)
            & monthly["has_valid_month_end_trade"].fillna(False)
            & monthly["free_float_market_equity_cny"].gt(0)
        )

    @staticmethod
    def _apply_market_cap_filter(
        monthly: pd.DataFrame,
        dense_eligible: pd.Series,
        exclude_bottom_fraction: float | None,
    ) -> pd.DataFrame:
        """Apply the strategy-specific size rule while retaining size diagnostics."""
        result = monthly.copy()
        result["free_float_market_cap_percentile"] = np.nan
        result.loc[dense_eligible, "free_float_market_cap_percentile"] = (
            result.loc[dense_eligible]
            .groupby("month", observed=True)["free_float_market_equity_cny"]
            .rank(method="average", pct=True)
        )
        if exclude_bottom_fraction is None:
            result["passes_size_filter"] = dense_eligible.astype(bool)
        else:
            result["passes_size_filter"] = result[
                "free_float_market_cap_percentile"
            ].gt(exclude_bottom_fraction)
        return result

    @classmethod
    def _interval_snapshot_at_signal(
        cls,
        monthly: pd.DataFrame,
        intervals: pd.DataFrame,
        start_column: str,
        end_column: str,
        value_columns: list[str],
    ) -> pd.DataFrame:
        """Select interval values active on the exact exchange signal date.

        Expanding by month alone is insufficient: a constituent can enter or
        leave mid-month.  This helper retains a value only when the interval
        contains the actual last exchange trading day, and otherwise returns a
        missing value so the caller can fail closed.
        """

        result = pd.DataFrame(index=monthly.index)
        if intervals.empty:
            for column in value_columns:
                result[column] = pd.NA
            result["has_interval"] = False
            return result

        left = monthly[["ts_code", "month", "month_end"]].copy()
        left["_monthly_row"] = np.arange(len(left))
        expanded = cls._expand_intervals(
            intervals,
            start_column,
            end_column,
            str(monthly["month"].min()),
            str(monthly["month"].max()),
        )
        candidates = left.merge(
            expanded,
            on=["ts_code", "month"],
            how="left",
            validate="one_to_many",
        )
        active = (
            candidates[start_column].notna()
            & candidates[start_column].le(candidates["month_end"])
            & (
                candidates[end_column].isna()
                | candidates[end_column].ge(candidates["month_end"])
            )
        )
        for column in value_columns:
            candidates.loc[~active, column] = pd.NA
        candidates["_active"] = active
        candidates = candidates.sort_values(
            ["_monthly_row", "_active", start_column], kind="stable"
        ).drop_duplicates("_monthly_row", keep="last")
        candidates = candidates.set_index("_monthly_row").reindex(range(len(monthly)))
        for column in value_columns:
            result[column] = candidates[column].to_numpy()
        result["has_interval"] = (
            candidates["_active"].fillna(False).to_numpy(dtype=bool)
        )
        return result

    @staticmethod
    def _expand_intervals(
        frame: pd.DataFrame,
        start_column: str,
        end_column: str,
        minimum_month: str,
        maximum_month: str,
    ) -> pd.DataFrame:
        if frame.empty:
            return frame.assign(month=pd.Series(dtype="string"))
        lower = pd.Period(minimum_month, freq="M")
        upper = pd.Period(maximum_month, freq="M")
        rows: list[dict[str, object]] = []
        for record in frame.to_dict("records"):
            start = record.get(start_column)
            end = record.get(end_column)
            if pd.isna(start):
                continue
            first = max(pd.Period(start, freq="M"), lower)
            last = upper if pd.isna(end) else min(pd.Period(end, freq="M"), upper)
            if first > last:
                continue
            for period in pd.period_range(first, last, freq="M"):
                expanded = dict(record)
                expanded["month"] = str(period)
                rows.append(expanded)
        return pd.DataFrame(rows)

    def _price_paths(self) -> list[Path]:
        paths: list[Path] = []
        for family in ("daily_core", "daily_full"):
            paths.extend(
                (self.settings.raw_root / "market" / family).rglob("*.parquet")
            )
        return sorted(paths, key=lambda path: path.parent.name)

    def _write_phase_state(self, phase: str, payload: dict[str, object]) -> None:
        _atomic_json(payload, self.settings.state_root / f"{phase}.json")

    def write_build_summary(self, phases: dict[str, object]) -> Path:
        stable = json.dumps(phases, ensure_ascii=False, sort_keys=True).encode("utf-8")
        payload = {
            "schema_version": 1,
            "generated_at_utc": _utc_now(),
            "build_id": hashlib.sha256(stable).hexdigest()[:16],
            "real_data_only": True,
            "factor_count": len(self.manifest.factors),
            "model_input_dimension": self.manifest.model_input_dimension,
            "excluded_factors": list(self.manifest.excluded),
            "date_range": [self.settings.start_date, self.settings.end_date],
            "phases": phases,
        }
        path = self.settings.processed_root / "metadata" / "build_summary.json"
        _atomic_json(payload, path)
        return path
