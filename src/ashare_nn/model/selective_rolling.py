# free signals: https://194-242-56-10.sslip.io/m/gh
"""Point-in-time rolling data store for strict-v5 Phase 7 training."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ashare_nn.model.rolling import RollingWindow, rolling_window
from ashare_nn.model.selective_losses import (
    PairSample,
    SelectiveLossSettings,
    sample_stratified_pairs,
)
from ashare_nn.model.size_balancing import (
    assign_size_quintiles,
    month_size_balanced_weights,
)
from ashare_nn.research.survivor_universe import (
    optional_survivor_policy,
    rerank_survivor_factor_panel,
    rerank_survivor_targets,
)


@dataclass(frozen=True)
class SelectiveMonth:
    """One final-eligible feature month with labels kept separate from features."""

    month: str
    features: np.ndarray
    metadata: pd.DataFrame
    alpha: np.ndarray
    target_rank: np.ndarray
    label_status: np.ndarray
    label_realization_time: np.ndarray
    signal_time: pd.Timestamp


@dataclass(frozen=True)
class SelectiveTrainingWindow:
    """All arrays needed for one strict 72-month Phase 7 refit."""

    window: RollingWindow
    signal_time: pd.Timestamp
    features: np.ndarray
    alpha: np.ndarray
    target_rank: np.ndarray
    months: np.ndarray
    size_quintile: np.ndarray
    observation_weight: np.ndarray
    security_id: np.ndarray
    pair_sample: PairSample
    maximum_label_realization_time: pd.Timestamp
    minimum_valid_months: int = 72


@dataclass(frozen=True)
class SelectiveEvaluationMonth:
    """Usable current-month observations for pre-2018 epoch scoring only."""

    month: str
    features: np.ndarray
    alpha: np.ndarray
    target_rank: np.ndarray
    size_quintile: np.ndarray
    observation_weight: np.ndarray
    security_id: np.ndarray
    pair_sample: PairSample
    maximum_label_realization_time: pd.Timestamp


class SelectiveRollingData:
    """In-memory strict-v5 feature/label/size partitions keyed by month."""

    def __init__(
        self,
        settings: SelectiveLossSettings,
        *,
        maximum_month: str | None = None,
    ) -> None:
        self.settings = settings
        self.maximum_month = maximum_month
        manifest_path = settings.processed_root / "metadata" / "factor_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.factor_codes = tuple(str(code) for code in manifest["factor_codes"])
        if len(self.factor_codes) != 133 or len(set(self.factor_codes)) != 133:
            raise RuntimeError("Phase 7 requires exactly 133 unique factor codes")
        self.survivor_policy = optional_survivor_policy(settings.config_path)
        self.months: dict[str, SelectiveMonth] = {}
        self._load()

    def _load(self) -> None:
        ranked_root = self.settings.processed_root / "factors" / "jkp133_ranked"
        label_root = self.settings.processed_root / "panels" / "selective_alpha_labels"
        size_root = self.settings.processed_root / "panels" / "phase6_size_quintiles"
        for ranked_path in sorted(ranked_root.glob("year=*/data.parquet")):
            year = ranked_path.parent.name
            if self.maximum_month is not None:
                numeric_year = int(year.split("=", 1)[1])
                if numeric_year > pd.Period(self.maximum_month, freq="M").year:
                    continue
            ranked_columns = [
                "security_id",
                "ts_code",
                "month",
                "month_end",
                "is_eligible",
                "factor_coverage",
                *self.factor_codes,
            ]
            if self.survivor_policy is None:
                ranked = pd.read_parquet(ranked_path, columns=ranked_columns)
                ranked = ranked.loc[ranked["is_eligible"].fillna(False)].drop(
                    columns="is_eligible"
                )
            else:
                raw_path = (
                    self.settings.processed_root
                    / "factors"
                    / "jkp133_raw"
                    / year
                    / "data.parquet"
                )
                raw = pd.read_parquet(raw_path, columns=ranked_columns)
                ranked = rerank_survivor_factor_panel(
                    raw,
                    self.factor_codes,
                    self.survivor_policy,
                ).drop(columns="is_eligible")
                # A complete early warm-up partition can predate the minimum
                # factor-coverage history.  It contributes no training or
                # prediction rows, so skip its equally empty label/size panels.
                if ranked.empty:
                    continue
            labels = pd.read_parquet(
                label_root / year / "data.parquet",
                columns=[
                    "security_id",
                    "ts_code",
                    "month",
                    "signal_time",
                    "label_realization_time",
                    "label_status",
                    "alpha_return_decimal",
                    "target_rank",
                ],
            )
            if self.survivor_policy is not None:
                labels = rerank_survivor_targets(labels, self.survivor_policy)
            size = pd.read_parquet(
                size_root / year / "data.parquet",
                columns=[
                    "security_id",
                    "ts_code",
                    "month",
                    "free_float_market_equity_cny",
                    "size_quintile",
                ],
            )
            if self.survivor_policy is not None:
                size = self.survivor_policy.filter_frame(
                    size,
                    context=f"phase6_size_quintiles_{year}",
                )
                size["size_quintile"] = pd.Series(
                    pd.NA,
                    index=size.index,
                    dtype="Int8",
                )
                for _, current_size in size.groupby("month", sort=True, observed=True):
                    size.loc[current_size.index, "size_quintile"] = (
                        assign_size_quintiles(
                            current_size,
                            groups=self.settings.size_groups,
                        )
                    )
            keys = ["security_id", "ts_code", "month"]
            frame = ranked.merge(labels, on=keys, how="left", validate="one_to_one")
            frame = frame.merge(size, on=keys, how="left", validate="one_to_one")
            if self.maximum_month is not None:
                frame = frame.loc[frame["month"].le(self.maximum_month)]
            frame = frame.sort_values(keys, kind="stable").reset_index(drop=True)
            if frame["size_quintile"].isna().any():
                raise RuntimeError(f"{year} has missing Phase 6 size quintiles")
            feature_matrix = frame[[*self.factor_codes, "factor_coverage"]].to_numpy(
                dtype=np.float32,
                copy=True,
            )
            if feature_matrix.shape[1] != 134 or not np.isfinite(feature_matrix).all():
                raise RuntimeError(f"{year} has invalid Phase 7 feature inputs")
            frame["_row"] = np.arange(len(frame))
            for month, current in frame.groupby("month", sort=True, observed=True):
                indexes = current["_row"].to_numpy(dtype=np.int64)
                signal_times = current["signal_time"].dropna().unique()
                if len(signal_times) != 1:
                    raise RuntimeError(f"{month} does not have exactly one signal_time")
                metadata = current[
                    [
                        "security_id",
                        "ts_code",
                        "month",
                        "month_end",
                        "signal_time",
                        "factor_coverage",
                        "free_float_market_equity_cny",
                        "size_quintile",
                    ]
                ].reset_index(drop=True)
                if self.survivor_policy is not None:
                    metadata["research_survivor_as_of_date"] = (
                        self.survivor_policy.as_of_date
                    )
                    metadata["research_survivor_policy_hash"] = (
                        self.survivor_policy.policy_hash
                    )
                    metadata["future_information_used"] = True
                    self.survivor_policy.assert_only_survivors(
                        metadata,
                        context=f"phase7_month_{month}",
                    )
                month_key = str(month)
                self.months[month_key] = SelectiveMonth(
                    month=month_key,
                    features=feature_matrix[indexes],
                    metadata=metadata,
                    alpha=current["alpha_return_decimal"].to_numpy(
                        dtype=np.float32, na_value=np.nan
                    ),
                    target_rank=current["target_rank"].to_numpy(
                        dtype=np.float32, na_value=np.nan
                    ),
                    label_status=current["label_status"]
                    .fillna("missing")
                    .to_numpy(dtype="U40"),
                    label_realization_time=current["label_realization_time"].to_numpy(
                        dtype="datetime64[ns]"
                    ),
                    signal_time=pd.Timestamp(signal_times[0]),
                )
        if not self.months:
            raise RuntimeError("no strict-v5 Phase 7 monthly data were loaded")

    def prediction_month(self, month: str) -> SelectiveMonth:
        """Return every final-eligible row in the requested signal month."""

        if month not in self.months:
            raise KeyError(f"missing Phase 7 prediction month {month}")
        return self.months[month]

    def training_window(self, signal_month: str) -> SelectiveTrainingWindow:
        """Build one exact 72-month, one-month-embargo training sample."""

        window = rolling_window(signal_month)
        current_signal_time = self.prediction_month(signal_month).signal_time
        feature_parts: list[np.ndarray] = []
        alpha_parts: list[np.ndarray] = []
        rank_parts: list[np.ndarray] = []
        month_parts: list[np.ndarray] = []
        size_parts: list[np.ndarray] = []
        security_parts: list[np.ndarray] = []
        realization_parts: list[np.ndarray] = []
        for month in window.training_months:
            current = self.prediction_month(month)
            usable = current.label_status == "usable_alpha_label"
            usable &= np.isfinite(current.alpha) & np.isfinite(current.target_rank)
            if not usable.any():
                raise RuntimeError(f"{month} has no usable Phase 7 training labels")
            realization = current.label_realization_time[usable]
            if np.isnat(realization).any() or not np.all(
                realization < np.datetime64(current_signal_time)
            ):
                raise RuntimeError(
                    f"{month} contains labels unavailable at {signal_month} signal time"
                )
            feature_parts.append(current.features[usable])
            alpha_parts.append(current.alpha[usable])
            rank_parts.append(current.target_rank[usable])
            month_parts.append(np.full(int(usable.sum()), month, dtype="U7"))
            size_parts.append(
                current.metadata.loc[usable, "size_quintile"].to_numpy(dtype=np.int8)
            )
            security_parts.append(
                current.metadata.loc[usable, "security_id"].astype(str).to_numpy()
            )
            realization_parts.append(realization)
        features = np.concatenate(feature_parts).astype(np.float32, copy=False)
        alpha = np.concatenate(alpha_parts).astype(np.float32, copy=False)
        target_rank = np.concatenate(rank_parts).astype(np.float32, copy=False)
        months = np.concatenate(month_parts)
        size_quintile = np.concatenate(size_parts).astype(np.int8, copy=False)
        security_id = np.concatenate(security_parts).astype("U16", copy=False)
        observation_weight = month_size_balanced_weights(
            months,
            size_quintile,
            groups=self.settings.size_groups,
            expected_months=72,
        )
        pair_sample = sample_stratified_pairs(
            months,
            alpha,
            target_rank,
            observation_weight,
            self.settings,
        )
        maximum_realization = pd.Timestamp(np.concatenate(realization_parts).max())
        return SelectiveTrainingWindow(
            window=window,
            signal_time=current_signal_time,
            features=features,
            alpha=alpha,
            target_rank=target_rank,
            months=months,
            size_quintile=size_quintile,
            observation_weight=observation_weight,
            security_id=security_id,
            pair_sample=pair_sample,
            maximum_label_realization_time=maximum_realization,
        )

    def evaluation_month(self, month: str) -> SelectiveEvaluationMonth:
        """Build the labeled current-month set used only by epoch calibration."""

        current = self.prediction_month(month)
        usable = current.label_status == "usable_alpha_label"
        usable &= np.isfinite(current.alpha) & np.isfinite(current.target_rank)
        if not usable.any():
            raise RuntimeError(f"{month} has no usable Phase 7 evaluation labels")
        months = np.full(int(usable.sum()), month, dtype="U7")
        size_quintile = current.metadata.loc[usable, "size_quintile"].to_numpy(
            dtype=np.int8
        )
        observation_weight = month_size_balanced_weights(
            months,
            size_quintile,
            groups=self.settings.size_groups,
            expected_months=1,
        )
        alpha = current.alpha[usable]
        target_rank = current.target_rank[usable]
        pair_sample = sample_stratified_pairs(
            months,
            alpha,
            target_rank,
            observation_weight,
            self.settings,
        )
        realization = current.label_realization_time[usable]
        if np.isnat(realization).any():
            raise RuntimeError(f"{month} has missing evaluation realization times")
        return SelectiveEvaluationMonth(
            month=month,
            features=current.features[usable],
            alpha=alpha,
            target_rank=target_rank,
            size_quintile=size_quintile,
            observation_weight=observation_weight,
            security_id=current.metadata.loc[usable, "security_id"]
            .astype(str)
            .to_numpy(),
            pair_sample=pair_sample,
            maximum_label_realization_time=pd.Timestamp(realization.max()),
        )
