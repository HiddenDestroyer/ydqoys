# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Research-only survivor universe fixed with information from 2025-12-31.

This module intentionally uses future delisting information.  It must never be
described as point-in-time, investable, or unbiased.  The policy exists only to
study signal behaviour in the subset of companies that survived through the
user-selected cutoff date.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class SurvivorUniversePolicy:
    """An immutable future-informed stock whitelist for academic experiments."""

    as_of_date: pd.Timestamp
    included_codes: frozenset[str]
    excluded_delisted_codes: frozenset[str]
    excluded_not_yet_listed_codes: frozenset[str]
    excluded_missing_listing_date_codes: frozenset[str]
    stock_master_rows: int
    stock_master_hash: str
    policy_hash: str

    @classmethod
    def from_stock_master(
        cls,
        stock_master: pd.DataFrame,
        *,
        as_of_date: pd.Timestamp,
    ) -> SurvivorUniversePolicy:
        required = {"ts_code", "list_date", "delist_date"}
        if not required.issubset(stock_master.columns):
            raise ValueError(
                f"stock master lacks {sorted(required - set(stock_master.columns))}"
            )
        frame = stock_master.copy()
        frame["ts_code"] = frame["ts_code"].astype(str)
        if frame["ts_code"].duplicated().any():
            duplicates = sorted(
                frame.loc[frame["ts_code"].duplicated(False), "ts_code"].unique()
            )
            raise ValueError(f"stock master contains duplicate codes: {duplicates[:5]}")
        cutoff = pd.Timestamp(as_of_date).normalize()
        listed = pd.to_datetime(frame["list_date"], errors="coerce").dt.normalize()
        delisted = pd.to_datetime(frame["delist_date"], errors="coerce").dt.normalize()
        known_by_cutoff = listed.notna() & listed.le(cutoff)
        survives_cutoff = delisted.isna() | delisted.gt(cutoff)
        included = known_by_cutoff & survives_cutoff

        master_columns = [
            column
            for column in ("ts_code", "list_date", "delist_date", "list_status")
            if column in frame
        ]
        canonical = frame[master_columns].copy()
        for column in ("list_date", "delist_date"):
            if column in canonical:
                canonical[column] = pd.to_datetime(
                    canonical[column], errors="coerce"
                ).dt.strftime("%Y-%m-%d")
        canonical = canonical.fillna("").sort_values("ts_code", kind="stable")
        stock_master_hash = hashlib.sha256(
            canonical.to_csv(index=False).encode("utf-8")
        ).hexdigest()
        contract = {
            "as_of_date": cutoff.date().isoformat(),
            "inclusion_rule": (
                "list_date<=as_of_date and (delist_date is null or delist_date>as_of_date)"
            ),
            "future_information_used": True,
            "research_only": True,
            "survivorship_bias_acknowledged": True,
            "stock_master_hash": stock_master_hash,
        }
        policy_hash = hashlib.sha256(
            json.dumps(contract, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return cls(
            as_of_date=cutoff,
            included_codes=frozenset(frame.loc[included, "ts_code"]),
            excluded_delisted_codes=frozenset(
                frame.loc[delisted.notna() & delisted.le(cutoff), "ts_code"]
            ),
            excluded_not_yet_listed_codes=frozenset(
                frame.loc[listed.notna() & listed.gt(cutoff), "ts_code"]
            ),
            excluded_missing_listing_date_codes=frozenset(
                frame.loc[listed.isna(), "ts_code"]
            ),
            stock_master_rows=len(frame),
            stock_master_hash=stock_master_hash,
            policy_hash=policy_hash,
        )

    @classmethod
    def from_config(
        cls,
        config_path: Path,
        *,
        stock_master: pd.DataFrame | None = None,
    ) -> SurvivorUniversePolicy:
        path = Path(config_path)
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        section = payload.get("universe", {}).get("research_survivor_filter", {})
        if not section.get("enabled", False):
            raise ValueError("research survivor filter is not enabled")
        if not section.get("research_only", False) or not section.get(
            "survivorship_bias_acknowledged", False
        ):
            raise ValueError(
                "survivorship bias must be acknowledged and research_only must be true"
            )
        if str(section.get("future_information_policy")) != (
            "explicitly_allowed_for_academic_survivor_sample_only"
        ):
            raise ValueError("future-information policy is missing or invalid")
        if stock_master is None:
            processed_root = Path(payload["data"]["processed_root"])
            stock_master = pd.read_parquet(
                processed_root / "reference" / "stock_master.parquet"
            )
        return cls.from_stock_master(
            stock_master,
            as_of_date=pd.Timestamp(section["as_of_date"]),
        )

    def filter_frame(
        self,
        frame: pd.DataFrame,
        *,
        context: str,
        require_nonempty: bool = True,
    ) -> pd.DataFrame:
        if "ts_code" not in frame:
            raise ValueError(f"{context} lacks ts_code")
        output = frame.loc[
            frame["ts_code"].astype(str).isin(self.included_codes)
        ].copy()
        if require_nonempty and output.empty:
            raise RuntimeError(f"survivor filter emptied {context}")
        return output

    def assert_only_survivors(self, frame: pd.DataFrame, *, context: str) -> None:
        if "ts_code" not in frame:
            raise ValueError(f"{context} lacks ts_code")
        codes = set(frame["ts_code"].astype(str))
        invalid = sorted(codes - self.included_codes)
        if invalid:
            raise AssertionError(
                f"{context} contains non-survivor codes: {','.join(invalid[:20])}"
            )

    def audit_summary(self) -> dict[str, object]:
        return {
            "as_of_date": self.as_of_date.date().isoformat(),
            "research_only": True,
            "future_information_used": True,
            "survivorship_bias_acknowledged": True,
            "stock_master_rows": self.stock_master_rows,
            "included_code_count": len(self.included_codes),
            "excluded_delisted_code_count": len(self.excluded_delisted_codes),
            "excluded_not_yet_listed_code_count": len(
                self.excluded_not_yet_listed_codes
            ),
            "excluded_missing_listing_date_code_count": len(
                self.excluded_missing_listing_date_codes
            ),
            "stock_master_hash": self.stock_master_hash,
            "policy_hash": self.policy_hash,
            "inclusion_rule": (
                "list_date<=2025-12-31 and (delist_date is null or delist_date>2025-12-31)"
            ),
        }

    def membership_frame(self, stock_master: pd.DataFrame) -> pd.DataFrame:
        """Return a reviewable whitelist/exclusion table without mutating source data."""

        required = {"ts_code", "list_date", "delist_date"}
        if not required.issubset(stock_master.columns):
            raise ValueError(
                f"stock master lacks {sorted(required - set(stock_master.columns))}"
            )
        columns = [
            column
            for column in (
                "ts_code",
                "name",
                "list_status",
                "list_date",
                "delist_date",
            )
            if column in stock_master
        ]
        output = stock_master[columns].copy()
        output["ts_code"] = output["ts_code"].astype(str)
        output["survivor_included"] = output["ts_code"].isin(self.included_codes)
        output["exclusion_reason"] = np.select(
            [
                output["ts_code"].isin(self.excluded_delisted_codes),
                output["ts_code"].isin(self.excluded_not_yet_listed_codes),
                output["ts_code"].isin(self.excluded_missing_listing_date_codes),
            ],
            [
                "delisted_on_or_before_cutoff",
                "listed_after_cutoff",
                "missing_listing_date",
            ],
            default="included_survivor",
        )
        output["survivor_as_of_date"] = self.as_of_date
        output["research_only"] = True
        output["future_information_used"] = True
        return output.sort_values("ts_code", kind="stable").reset_index(drop=True)


def optional_survivor_policy(
    config_path: Path,
    *,
    stock_master: pd.DataFrame | None = None,
) -> SurvivorUniversePolicy | None:
    payload = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    section = payload.get("universe", {}).get("research_survivor_filter", {})
    if not section.get("enabled", False):
        return None
    return SurvivorUniversePolicy.from_config(
        config_path,
        stock_master=stock_master,
    )


def rerank_survivor_factor_panel(
    raw: pd.DataFrame,
    factor_codes: tuple[str, ...],
    policy: SurvivorUniversePolicy,
) -> pd.DataFrame:
    """Filter first, then recompute factor percentile ranks within survivors."""

    required = {"ts_code", "month", "is_eligible", *factor_codes}
    if not required.issubset(raw.columns):
        raise ValueError(
            f"raw factor panel lacks {sorted(required - set(raw.columns))}"
        )
    frame = policy.filter_frame(raw, context="raw_factor_panel")
    frame = frame.loc[frame["is_eligible"].fillna(False)].copy()
    # Early warm-up years can legitimately contain no coverage-eligible stocks.
    # Returning an empty, schema-preserving partition lets the rolling loader
    # continue to later months while still failing if the complete data store is
    # empty.  Non-survivors have already been removed fail-closed above.
    if frame.empty:
        return frame.reset_index(drop=True)
    clean = frame[list(factor_codes)].replace([np.inf, -np.inf], np.nan)
    ranked = (
        pd.concat([frame[["month"]], clean], axis=1)
        .groupby("month", observed=True)[list(factor_codes)]
        .rank(method="average", pct=True)
        .mul(2.0)
        .sub(1.0)
        .fillna(0.0)
    )
    frame.loc[:, list(factor_codes)] = ranked.to_numpy(dtype=float)
    policy.assert_only_survivors(frame, context="reranked_factor_panel")
    return frame.reset_index(drop=True)


def rerank_survivor_targets(
    labels: pd.DataFrame,
    policy: SurvivorUniversePolicy,
) -> pd.DataFrame:
    """Remove non-survivors and recompute the monthly training rank target."""

    required = {
        "ts_code",
        "month",
        "label_status",
        "alpha_return_decimal",
        "target_rank",
    }
    if not required.issubset(labels.columns):
        raise ValueError(f"label panel lacks {sorted(required - set(labels.columns))}")
    frame = policy.filter_frame(labels, context="training_labels")
    frame["target_rank"] = np.nan
    usable = frame["label_status"].eq("usable_alpha_label") & np.isfinite(
        pd.to_numeric(frame["alpha_return_decimal"], errors="coerce")
    )
    ranks = (
        frame.loc[usable]
        .groupby("month", observed=True)["alpha_return_decimal"]
        .rank(method="average", pct=True)
        .mul(2.0)
        .sub(1.0)
    )
    frame.loc[usable, "target_rank"] = ranks
    if "alpha_rank" in frame:
        frame["alpha_rank"] = frame["target_rank"]
    policy.assert_only_survivors(frame, context="reranked_training_labels")
    return frame.reset_index(drop=True)
