# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Strict-v5 Phase 7 deterministic mini-batch trainer and settings."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ashare_nn.model.reproducibility import seed_everything
from ashare_nn.model.selective_losses import (
    SelectiveLossSettings,
    unbiased_minibatch_multitask_loss,
)
from ashare_nn.model.selective_nn3 import (
    SelectiveLongShortNN3,
    SelectiveNN3Output,
    SelectiveNN3Settings,
    validate_quantile_levels,
)
from ashare_nn.model.selective_rolling import SelectiveTrainingWindow


@dataclass(frozen=True)
class Phase7Settings:
    """Frozen Phase 7 rolling, optimizer, calibration and output contract."""

    config_path: Path
    strategy_name: str
    strategy_version: str
    processed_root: Path
    output_root: Path
    fixed_seed: int
    device: str
    rolling_months: int
    embargo_months: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    gradient_accumulation_steps: int
    epochs: int | None
    epochs_status: str
    epoch_selection_path: Path | None
    epoch_selection_sha256: str | None
    calibration_start_month: str
    calibration_end_month: str
    calibration_folds: int
    candidate_epochs: tuple[int, ...]
    maximum_validation_label_realization_date: pd.Timestamp
    formal_start_month: str
    formal_end_month: str
    calibration_hash: str
    config_hash: str

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        *,
        require_fixed_epochs: bool = False,
    ) -> Phase7Settings:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        training = payload["training"]
        calibration = payload["epoch_calibration"]
        phase7 = payload["phase7"]
        validate_quantile_levels(payload.get("loss", {}).get("quantile_levels", ()))
        prediction_content = "raw_rank_plus_nine_quantile_heads_only"
        epoch_lineage_mode = str(training.get("epoch_selection_lineage_mode"))
        if epoch_lineage_mode != "same_period_retrospective_epoch_search":
            raise ValueError(
                "final strategy requires same_period_retrospective_epoch_search"
            )
        calibration_expectations = {
            "calibration_start": "2018-01",
            "calibration_end": "2025-12",
            "calibration_folds": 1,
            "candidate_epochs": [
                1,
                2,
                4,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                24,
                32,
                48,
                64,
                80,
                96,
                112,
                128,
            ],
            "primary_metric": "explicit_user_strategy_decision",
            "secondary_metric": "detailed_equal_weight_net_cagr_sharpe_drawdown_review",
            "selection_rule": "explicit_user_epoch_10_after_full_period_search",
            "tie_breaker": "not_applicable_user_directed_decision",
            "maximum_validation_label_realization_date": "2025-12-31",
        }
        required = {
            "dtype": (training.get("dtype"), "float32"),
            "device": (training.get("device"), "cpu"),
            "deterministic_algorithms": (
                training.get("deterministic_algorithms"),
                True,
            ),
            "rolling_months": (training.get("rolling_months"), 72),
            "embargo_months": (training.get("embargo_months"), 1),
            "refit_frequency": (training.get("refit_frequency"), "monthly"),
            "reinitialize_each_month": (
                training.get("reinitialize_each_month"),
                True,
            ),
            "warm_start": (training.get("warm_start"), False),
            "ensemble": (training.get("ensemble"), False),
            "shuffle_each_epoch": (training.get("shuffle_each_epoch"), True),
            "batch_size": (training.get("batch_size"), 4096),
            "optimizer": (training.get("optimizer"), "adam"),
            "learning_rate": (training.get("learning_rate"), 0.001),
            "weight_decay": (training.get("weight_decay"), 0.0001),
            "gradient_accumulation_steps": (
                training.get("gradient_accumulation_steps"),
                1,
            ),
            "size_quintile_balancing": (
                training.get("size_quintile_balancing"),
                True,
            ),
            "calibration_start": (
                calibration.get("validation_start_month"),
                calibration_expectations["calibration_start"],
            ),
            "calibration_end": (
                calibration.get("validation_end_month"),
                calibration_expectations["calibration_end"],
            ),
            "calibration_folds": (
                calibration.get("time_block_folds"),
                calibration_expectations["calibration_folds"],
            ),
            "candidate_epochs": (
                calibration.get("candidate_epochs"),
                calibration_expectations["candidate_epochs"],
            ),
            "primary_metric": (
                calibration.get("primary_metric"),
                calibration_expectations["primary_metric"],
            ),
            "secondary_metric": (
                calibration.get("secondary_metric"),
                calibration_expectations["secondary_metric"],
            ),
            "selection_rule": (
                calibration.get("selection_rule"),
                calibration_expectations["selection_rule"],
            ),
            "tie_breaker": (
                calibration.get("tie_breaker"),
                calibration_expectations["tie_breaker"],
            ),
            "maximum_validation_label_realization_date": (
                str(calibration.get("maximum_validation_label_realization_date")),
                calibration_expectations["maximum_validation_label_realization_date"],
            ),
            "formal_start_month": (
                phase7.get("formal_start_month"),
                "2018-01",
            ),
            "formal_end_month": (phase7.get("formal_end_month"), "2025-12"),
            "prediction_content": (
                phase7.get("prediction_content"),
                prediction_content,
            ),
        }
        failures = [
            f"{name}: got {actual!r}, expected {expected!r}"
            for name, (actual, expected) in required.items()
            if actual != expected
        ]
        if failures:
            raise ValueError("Invalid Phase 7 configuration: " + "; ".join(failures))
        raw_epochs = training.get("epochs")
        if raw_epochs != 10:
            raise ValueError("final Phase 7 training requires exactly 10 epochs")
        epochs = 10
        expected_status = "frozen_2018_2025_expost_user_decision"
        epochs_status = str(training.get("epochs_status"))
        if epochs_status != expected_status:
            raise ValueError(
                f"epochs_status {epochs_status!r} does not match epochs {raw_epochs!r}"
            )
        if require_fixed_epochs and epochs != 10:
            raise RuntimeError("final Phase 7 training requires exactly 10 epochs")
        SelectiveNN3Settings.from_yaml(path)
        loss_settings = SelectiveLossSettings.from_yaml(path)
        calibration_contract = {name: actual for name, (actual, _) in required.items()}
        calibration_contract.update(
            {
                "fixed_seed": int(training["fixed_seed"]),
                "model_config_hash": SelectiveNN3Settings.from_yaml(path).config_hash,
                "phase5_6_config_hash": loss_settings.config_hash,
            }
        )
        survivor = payload.get("universe", {}).get("research_survivor_filter", {})
        if survivor.get("enabled", False):
            calibration_contract["research_survivor_filter"] = survivor
        calibration_bytes = json.dumps(
            calibration_contract,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        calibration_hash = hashlib.sha256(calibration_bytes).hexdigest()
        strategy = payload.get("strategy", {})
        strategy_name = str(strategy.get("name", "unspecified"))
        strategy_version = str(strategy.get("version", "unspecified"))
        formal_contract = dict(calibration_contract)
        formal_contract["strategy_name"] = strategy_name
        formal_contract["strategy_version"] = strategy_version
        formal_contract["strategy_variant"] = str(
            strategy.get("variant", "unspecified")
        )
        formal_contract["epochs"] = raw_epochs
        formal_contract["epochs_status"] = epochs_status
        epoch_selection_path = Path(str(training.get("epochs_source")))
        if not epoch_selection_path.exists():
            raise RuntimeError(
                f"Phase 7 epoch selection artifact is absent: {epoch_selection_path}"
            )
        selection_payload = json.loads(epoch_selection_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(epoch_selection_path.read_bytes()).hexdigest()
        epoch_selection_sha256 = str(training.get("epoch_selection_artifact_sha256"))
        selection = selection_payload.get("selection", {})
        source_artifacts = selection_payload.get("source_artifacts", {})

        def source_artifact_matches(name: str) -> bool:
            specification = source_artifacts.get(name, {})
            source_path = Path(str(specification.get("path", "")))
            return source_path.is_file() and hashlib.sha256(
                source_path.read_bytes()
            ).hexdigest() == specification.get("sha256")

        configured_weights = {
            "lambda_rank": loss_settings.lambda_rank,
            "lambda_quantile": loss_settings.lambda_quantile,
            "lambda_huber": loss_settings.lambda_huber,
        }
        selection_failures = {
            "selection_status": selection_payload.get("status") == "pass",
            "selected_epoch": selection.get("selected_global_epoch") == epochs,
            "artifact_sha256": digest == epoch_selection_sha256,
            "formal_period_used_is_disclosed": selection_payload.get(
                "formal_2018_2025_outputs_used_for_selection"
            )
            is True,
            "selection_cutoff": str(training.get("epoch_calibration_cutoff"))
            == "2025-12-31",
            "calibration_hash": training.get("epoch_calibration_hash")
            == calibration_hash,
            "loss_weights_match": selection.get("loss_weights") == configured_weights,
            "search_window_matches": selection_payload.get("search_window")
            == {"start_month": "2018-01", "end_month": "2025-12", "periods": 96},
            "summary_source_integrity": source_artifact_matches("summary"),
            "validation_source_integrity": source_artifact_matches("validation"),
            "research_warning_present": training.get("parameter_selection_warning")
            == "in_sample_hyperparameter_selection_not_clean_oos",
        }
        if not all(selection_failures.values()):
            failed = [name for name, passed in selection_failures.items() if not passed]
            raise RuntimeError(
                "invalid Phase 7 epoch selection lineage: " + ", ".join(failed)
            )
        formal_contract.update(
            {
                "epoch_selection_path": str(epoch_selection_path),
                "epoch_selection_sha256": epoch_selection_sha256,
                "epoch_calibration_hash": calibration_hash,
                "epoch_calibration_cutoff": str(
                    training.get("epoch_calibration_cutoff")
                ),
                "epoch_selection_lineage_mode": epoch_lineage_mode,
            }
        )
        formal_bytes = json.dumps(
            formal_contract,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        processed_root = Path(payload["data"]["processed_root"])
        return cls(
            config_path=path,
            strategy_name=strategy_name,
            strategy_version=strategy_version,
            processed_root=processed_root,
            output_root=Path(phase7["output_root"]),
            fixed_seed=int(training["fixed_seed"]),
            device=str(training["device"]),
            rolling_months=int(training["rolling_months"]),
            embargo_months=int(training["embargo_months"]),
            batch_size=int(training["batch_size"]),
            learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
            epochs=epochs,
            epochs_status=epochs_status,
            epoch_selection_path=epoch_selection_path,
            epoch_selection_sha256=epoch_selection_sha256,
            calibration_start_month=str(calibration["validation_start_month"]),
            calibration_end_month=str(calibration["validation_end_month"]),
            calibration_folds=int(calibration["time_block_folds"]),
            candidate_epochs=tuple(
                int(value) for value in calibration["candidate_epochs"]
            ),
            maximum_validation_label_realization_date=pd.Timestamp(
                calibration["maximum_validation_label_realization_date"]
            ),
            formal_start_month=str(phase7["formal_start_month"]),
            formal_end_month=str(phase7["formal_end_month"]),
            calibration_hash=calibration_hash,
            config_hash=hashlib.sha256(formal_bytes).hexdigest(),
        )

    @property
    def calibration_months(self) -> tuple[str, ...]:
        return tuple(
            str(period)
            for period in pd.period_range(
                self.calibration_start_month,
                self.calibration_end_month,
                freq="M",
            )
        )

    @property
    def formal_months(self) -> tuple[str, ...]:
        return tuple(
            str(period)
            for period in pd.period_range(
                self.formal_start_month,
                self.formal_end_month,
                freq="M",
            )
        )


@dataclass(frozen=True)
class EpochTrainingMetrics:
    epoch: int
    mean_step_total_loss: float
    mean_step_tail_rank_loss: float
    mean_step_quantile_loss: float
    mean_step_huber_loss: float


@dataclass(frozen=True)
class SelectiveTrainingResult:
    epoch_metrics: tuple[EpochTrainingMetrics, ...]
    training_rows: int
    month_count: int
    pair_rows: int
    batch_size: int
    batches_per_epoch: int
    epochs: int
    expected_optimizer_steps: int
    actual_optimizer_steps: int
    gradient_accumulation_steps: int
    backward_steps: int
    effective_parameter_updates: int
    initial_state_hash: str
    final_state_hash: str


def model_state_hash(model: torch.nn.Module) -> str:
    """Hash a model state deterministically by tensor name, dtype, shape and bytes."""

    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


class SelectiveNN3Trainer:
    """Fresh-model Phase 7 trainer with exact optimizer-step accounting."""

    def __init__(
        self,
        *,
        device: torch.device,
        seed: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        weight_decay: float,
        loss_settings: SelectiveLossSettings,
    ) -> None:
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        self.device = device
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.loss_settings = loss_settings

    def _validate(self, data: SelectiveTrainingWindow) -> None:
        rows = len(data.features)
        arrays = [
            data.alpha,
            data.target_rank,
            data.months,
            data.size_quintile,
            data.observation_weight,
            data.security_id,
        ]
        if data.features.ndim != 2 or data.features.shape[1] != 134:
            raise ValueError("Phase 7 training features must have shape [N, 134]")
        if rows == 0 or any(len(values) != rows for values in arrays):
            raise ValueError("Phase 7 training arrays are empty or misaligned")
        if data.features.dtype != np.float32:
            raise TypeError("Phase 7 training features must use float32")
        if not np.isfinite(data.features).all():
            raise ValueError("Phase 7 training features contain non-finite values")
        if not np.isfinite(data.alpha).all() or not np.isfinite(data.target_rank).all():
            raise ValueError("Phase 7 training targets contain non-finite values")
        observed_months = tuple(np.unique(data.months).astype(str))
        if len(observed_months) < data.minimum_valid_months:
            raise ValueError(
                "Phase 7 training sample has fewer valid months than required"
            )
        if not set(observed_months).issubset(data.window.training_months):
            raise ValueError(
                "Phase 7 training sample escapes the frozen 72-month window"
            )
        if (
            data.window.embargo_month in observed_months
            or data.window.signal_month in observed_months
        ):
            raise ValueError("Phase 7 training sample contains embargo/current month")
        if data.minimum_valid_months == 72 and len(observed_months) != 72:
            raise ValueError("Phase 7 pooled sample must contain exactly 72 months")
        if len(data.pair_sample) != rows:
            raise ValueError("Phase 7 pair budget must equal training rows")
        if not np.isclose(data.observation_weight.sum(), 1.0, atol=1e-6):
            raise ValueError("Phase 7 observation weights must sum to one")
        if np.any(data.pair_sample.left_index >= rows) or np.any(
            data.pair_sample.right_index >= rows
        ):
            raise ValueError("Phase 7 pair indexes exceed the training population")
        if not np.array_equal(
            data.months[data.pair_sample.left_index], data.pair_sample.month
        ) or not np.array_equal(
            data.months[data.pair_sample.right_index], data.pair_sample.month
        ):
            raise ValueError("Phase 7 pair sample contains a cross-month pair")

    def fit(
        self,
        data: SelectiveTrainingWindow,
        *,
        epoch_callback: Callable[[SelectiveLongShortNN3, int], None] | None = None,
    ) -> tuple[SelectiveLongShortNN3, torch.optim.Adam, SelectiveTrainingResult]:
        """Fit a fresh model; callers cannot inject a prior model or checkpoint."""

        self._validate(data)
        seed_everything(self.seed)
        model = SelectiveLongShortNN3(
            quantile_levels=self.loss_settings.quantile_levels
        ).to(self.device)
        initial_state_hash = model_state_hash(model)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        rows = len(data.features)
        pair_rows = len(data.pair_sample)
        batches_per_epoch = int(np.ceil(rows / self.batch_size))
        expected_optimizer_steps = batches_per_epoch * self.epochs
        actual_optimizer_steps = 0
        backward_steps = 0
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        feature_tensor = torch.from_numpy(data.features).to(self.device)
        alpha_tensor = torch.from_numpy(data.alpha).to(self.device)
        observation_weight_tensor = torch.from_numpy(data.observation_weight).to(
            self.device
        )
        left_index_tensor = torch.from_numpy(data.pair_sample.left_index)
        right_index_tensor = torch.from_numpy(data.pair_sample.right_index)
        direction_tensor = torch.from_numpy(data.pair_sample.direction).to(self.device)
        pair_weight_tensor = torch.from_numpy(data.pair_sample.pair_weight).to(
            self.device
        )
        pair_weight_total = float(data.pair_sample.pair_weight.astype(float).sum())
        observation_weight_total = float(data.observation_weight.astype(float).sum())
        epoch_metrics: list[EpochTrainingMetrics] = []
        for epoch_index in range(1, self.epochs + 1):
            model.train()
            observation_order = torch.randperm(rows, generator=generator)
            pair_order = torch.randperm(pair_rows, generator=generator)
            component_sums = np.zeros(4, dtype=np.float64)
            for start in range(0, rows, self.batch_size):
                observation_indexes = observation_order[start : start + self.batch_size]
                pair_indexes = pair_order[start : start + self.batch_size]
                left_indexes = left_index_tensor[pair_indexes]
                right_indexes = right_index_tensor[pair_indexes]
                optimizer.zero_grad(set_to_none=True)
                pair_count = len(pair_indexes)
                combined_indexes = torch.cat(
                    [observation_indexes, left_indexes, right_indexes]
                )
                combined_output = model(
                    feature_tensor[combined_indexes.to(self.device)]
                )
                observation_count = len(observation_indexes)
                observation_output = SelectiveNN3Output(
                    rank_score=combined_output.rank_score[:observation_count],
                    quantile_alpha=combined_output.quantile_alpha[:observation_count],
                    quantile_levels=combined_output.quantile_levels,
                )
                left_start = observation_count
                right_start = observation_count + pair_count
                breakdown = unbiased_minibatch_multitask_loss(
                    observation_output,
                    alpha_tensor[observation_indexes.to(self.device)],
                    observation_weight_tensor[observation_indexes.to(self.device)],
                    combined_output.rank_score[left_start:right_start],
                    combined_output.rank_score[right_start:],
                    direction_tensor[pair_indexes.to(self.device)],
                    pair_weight_tensor[pair_indexes.to(self.device)],
                    observation_population=rows,
                    pair_population=pair_rows,
                    observation_weight_total=observation_weight_total,
                    pair_weight_total=pair_weight_total,
                    settings=self.loss_settings,
                )
                breakdown.total.backward()
                backward_steps += 1
                optimizer.step()
                actual_optimizer_steps += 1
                component_sums += np.array(
                    [
                        float(breakdown.total.detach().cpu()),
                        float(breakdown.tail_rank.detach().cpu()),
                        float(breakdown.quantile.detach().cpu()),
                        float(breakdown.huber.detach().cpu()),
                    ]
                )
            if not all(
                torch.isfinite(parameter).all() for parameter in model.parameters()
            ):
                raise RuntimeError(
                    f"non-finite model parameter after epoch {epoch_index}"
                )
            means = component_sums / batches_per_epoch
            epoch_metrics.append(
                EpochTrainingMetrics(
                    epoch=epoch_index,
                    mean_step_total_loss=float(means[0]),
                    mean_step_tail_rank_loss=float(means[1]),
                    mean_step_quantile_loss=float(means[2]),
                    mean_step_huber_loss=float(means[3]),
                )
            )
            if epoch_callback is not None:
                model.eval()
                epoch_callback(model, epoch_index)
        if actual_optimizer_steps != expected_optimizer_steps:
            raise AssertionError(
                "optimizer step mismatch: "
                f"expected {expected_optimizer_steps}, got {actual_optimizer_steps}"
            )
        result = SelectiveTrainingResult(
            epoch_metrics=tuple(epoch_metrics),
            training_rows=rows,
            month_count=len(np.unique(data.months)),
            pair_rows=pair_rows,
            batch_size=self.batch_size,
            batches_per_epoch=batches_per_epoch,
            epochs=self.epochs,
            expected_optimizer_steps=expected_optimizer_steps,
            actual_optimizer_steps=actual_optimizer_steps,
            gradient_accumulation_steps=1,
            backward_steps=backward_steps,
            effective_parameter_updates=actual_optimizer_steps,
            initial_state_hash=initial_state_hash,
            final_state_hash=model_state_hash(model),
        )
        return model, optimizer, result

    def predict(
        self,
        model: SelectiveLongShortNN3,
        features: np.ndarray,
    ) -> np.ndarray:
        if features.ndim != 2 or features.shape[1] != 134:
            raise ValueError("Phase 7 prediction features must have shape [N, 134]")
        if features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError("Phase 7 prediction features must be finite float32")
        model.eval()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(features), self.batch_size):
                current = torch.from_numpy(
                    features[start : start + self.batch_size]
                ).to(self.device)
                outputs.append(model(current).as_tensor().detach().cpu().numpy())
        return np.concatenate(outputs).astype(np.float32, copy=False)

    @staticmethod
    def save_checkpoint(
        model: SelectiveLongShortNN3,
        optimizer: torch.optim.Adam,
        path: Path,
        metadata: dict[str, object],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save(
            {
                "format_version": 1,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metadata": metadata,
            },
            temporary,
        )
        temporary.replace(path)
