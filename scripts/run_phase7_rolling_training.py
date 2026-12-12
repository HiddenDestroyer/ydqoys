# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run strict-v5 Phase 7 monthly refits and write raw rank/quantile predictions."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ashare_nn.model.selective_artifacts import (
    atomic_csv,
    atomic_json,
    atomic_parquet,
    file_sha256,
    pair_sample_hash,
    training_input_hash,
)
from ashare_nn.model.selective_losses import SelectiveLossSettings
from ashare_nn.model.selective_nn3 import (
    quantile_output_name,
    trainable_parameter_count,
)
from ashare_nn.model.selective_rolling import SelectiveRollingData
from ashare_nn.model.selective_trainer import (
    Phase7Settings,
    SelectiveNN3Trainer,
)


def _month_root(root: Path, month: str) -> Path:
    return root / "months" / f"signal_month={month}"


def _valid_existing_success(
    success_path: Path,
    *,
    config_hash: str,
    input_hash: str,
) -> dict[str, object] | None:
    if not success_path.exists():
        return None
    payload = json.loads(success_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        return None
    if payload.get("phase7_config_hash") != config_hash:
        return None
    if payload.get("training_input_hash") != input_hash:
        return None
    for name, artifact in payload.get("artifacts", {}).items():
        path = Path(artifact["path"])
        if not path.exists() or file_sha256(path) != artifact["sha256"]:
            raise RuntimeError(
                f"stale Phase 7 {name} artifact for {success_path.parent.name}"
            )
    return payload


def _run_month(
    month: str,
    data_store: SelectiveRollingData,
    phase7_settings: Phase7Settings,
    loss_settings: SelectiveLossSettings,
    *,
    overwrite: bool,
) -> dict[str, object]:
    training = data_store.training_window(month)
    current = data_store.prediction_month(month)
    current_ids = current.metadata["security_id"].astype(str).to_numpy()
    input_hash = training_input_hash(
        training,
        prediction_features=current.features,
        prediction_ids=current_ids,
    )
    root = _month_root(phase7_settings.output_root, month)
    checkpoint_path = root / "checkpoint.pt"
    prediction_path = root / "raw_predictions.parquet"
    log_path = root / "training_log.json"
    success_path = root / "_SUCCESS.json"
    existing = _valid_existing_success(
        success_path,
        config_hash=phase7_settings.config_hash,
        input_hash=input_hash,
    )
    if existing is not None and not overwrite:
        return existing
    existing_artifacts = [checkpoint_path, prediction_path, log_path, success_path]
    if any(path.exists() for path in existing_artifacts) and not overwrite:
        raise RuntimeError(
            f"partial or stale Phase 7 artifacts exist for {month}; use --overwrite"
        )
    if phase7_settings.epochs is None or phase7_settings.epoch_selection_path is None:
        raise RuntimeError("formal Phase 7 training lacks a frozen epoch selection")
    trainer = SelectiveNN3Trainer(
        device=torch.device(phase7_settings.device),
        seed=phase7_settings.fixed_seed,
        epochs=phase7_settings.epochs,
        batch_size=phase7_settings.batch_size,
        learning_rate=phase7_settings.learning_rate,
        weight_decay=phase7_settings.weight_decay,
        loss_settings=loss_settings,
    )
    started = time.perf_counter()
    model, optimizer, result = trainer.fit(training)
    checkpoint_metadata: dict[str, object] = {
        "strategy": phase7_settings.strategy_name,
        "strategy_version": phase7_settings.strategy_version,
        "phase": 7,
        "backtest_identity": phase7_settings.strategy_name,
        "signal_month": month,
        "signal_time": current.signal_time.isoformat(),
        "training_months": list(training.window.training_months),
        "training_start": training.window.training_months[0],
        "training_end": training.window.training_months[-1],
        "training_months_count": len(training.window.training_months),
        "embargo_month": training.window.embargo_month,
        "maximum_training_label_realization_time": (
            training.maximum_label_realization_time.isoformat()
        ),
        "training_rows": result.training_rows,
        "pair_rows": result.pair_rows,
        "fixed_seed": phase7_settings.fixed_seed,
        "initial_state_hash": result.initial_state_hash,
        "final_state_hash": result.final_state_hash,
        "warm_start_source": None,
        "reinitialized_for_signal_month": True,
        "epochs": result.epochs,
        "epoch_selection_artifact": phase7_settings.epoch_selection_path.as_posix(),
        "epoch_selection_sha256": phase7_settings.epoch_selection_sha256,
        "batch_size": result.batch_size,
        "batches_per_epoch": result.batches_per_epoch,
        "expected_optimizer_steps": result.expected_optimizer_steps,
        "actual_optimizer_steps": result.actual_optimizer_steps,
        "gradient_accumulation_steps": result.gradient_accumulation_steps,
        "backward_steps": result.backward_steps,
        "effective_parameter_updates": result.effective_parameter_updates,
        "optimizer": "adam",
        "learning_rate": phase7_settings.learning_rate,
        "weight_decay": phase7_settings.weight_decay,
        "loss_weights": {
            "tail_rank": loss_settings.lambda_rank,
            "quantile": loss_settings.lambda_quantile,
            "huber": loss_settings.lambda_huber,
        },
        "loss_objective": loss_settings.objective,
        "quantile_levels": list(loss_settings.quantile_levels),
        "quantile_head_count": len(loss_settings.quantile_levels),
        "trainable_parameters": trainable_parameter_count(model),
        "phase7_config_hash": phase7_settings.config_hash,
        "phase5_6_config_hash": loss_settings.config_hash,
        "training_input_hash": input_hash,
        "pair_sample_hash": pair_sample_hash(training),
    }
    trainer.save_checkpoint(model, optimizer, checkpoint_path, checkpoint_metadata)
    checkpoint_sha256 = file_sha256(checkpoint_path)
    predictions = trainer.predict(model, current.features)
    expected_columns = 1 + len(loss_settings.quantile_levels)
    if predictions.shape != (len(current.features), expected_columns):
        raise RuntimeError(f"{month} prediction shape is not [N, {expected_columns}]")
    if not np.isfinite(predictions).all():
        raise RuntimeError(f"{month} raw predictions contain non-finite values")
    crossing_count = int((np.diff(predictions[:, 1:], axis=1) < 0).any(axis=1).sum())
    if crossing_count != 0:
        raise RuntimeError(f"{month} raw predictions contain quantile crossing")
    output = current.metadata.copy()
    output["rank_score"] = predictions[:, 0]
    for index, level in enumerate(loss_settings.quantile_levels, start=1):
        output[f"{quantile_output_name(level)}_raw"] = predictions[:, index]
    output["checkpoint_sha256"] = checkpoint_sha256
    forbidden = {
        "alpha_return_decimal",
        "target_rank",
        "executable_return",
        "candidate",
        "target_weight",
        "nav",
    }
    if forbidden.intersection(output.columns):
        raise RuntimeError(f"{month} prediction table contains a future-stage field")
    atomic_parquet(output, prediction_path)
    prediction_sha256 = file_sha256(prediction_path)
    elapsed_seconds = time.perf_counter() - started
    log: dict[str, object] = {
        **checkpoint_metadata,
        "status": "complete",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "prediction_rows": len(output),
        "prediction_columns": list(output.columns),
        "quantile_crossing_count": crossing_count,
        "rank_score_standard_deviation": float(predictions[:, 0].std()),
        "mean_raw_prediction_interval_width": float(
            (predictions[:, -1] - predictions[:, 1]).mean()
        ),
        "checkpoint_sha256": checkpoint_sha256,
        "prediction_sha256": prediction_sha256,
        "elapsed_seconds": elapsed_seconds,
        "training_loss_curve": [
            {
                "epoch": item.epoch,
                "mean_step_total_loss": item.mean_step_total_loss,
                "mean_step_tail_rank_loss": item.mean_step_tail_rank_loss,
                "mean_step_quantile_loss": item.mean_step_quantile_loss,
                "mean_step_huber_loss": item.mean_step_huber_loss,
            }
            for item in result.epoch_metrics
        ],
    }
    atomic_json(log, log_path)
    log_sha256 = file_sha256(log_path)
    success: dict[str, object] = {
        "status": "complete",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "signal_month": month,
        "phase7_config_hash": phase7_settings.config_hash,
        "training_input_hash": input_hash,
        "initial_state_hash": result.initial_state_hash,
        "final_state_hash": result.final_state_hash,
        "training_rows": result.training_rows,
        "pair_rows": result.pair_rows,
        "prediction_rows": len(output),
        "actual_optimizer_steps": result.actual_optimizer_steps,
        "expected_optimizer_steps": result.expected_optimizer_steps,
        "artifacts": {
            "checkpoint": {
                "path": checkpoint_path.as_posix(),
                "sha256": checkpoint_sha256,
            },
            "raw_predictions": {
                "path": prediction_path.as_posix(),
                "sha256": prediction_sha256,
            },
            "training_log": {
                "path": log_path.as_posix(),
                "sha256": log_sha256,
            },
        },
    }
    atomic_json(success, success_path)
    return success


def _build_run_outputs(
    phase7_settings: Phase7Settings,
    successes: list[dict[str, object]],
    report_root: Path,
) -> dict[str, object]:
    logs = [
        json.loads(
            (
                _month_root(phase7_settings.output_root, month) / "training_log.json"
            ).read_text(encoding="utf-8")
        )
        for month in phase7_settings.formal_months
    ]
    audit_rows = []
    loss_rows = []
    for log in logs:
        audit_rows.append(
            {
                "signal_month": log["signal_month"],
                "training_start": log["training_start"],
                "training_end": log["training_end"],
                "training_months_count": log["training_months_count"],
                "embargo_month": log["embargo_month"],
                "maximum_training_label_realization_time": log[
                    "maximum_training_label_realization_time"
                ],
                "training_rows": log["training_rows"],
                "pair_rows": log["pair_rows"],
                "batch_size": log["batch_size"],
                "batches_per_epoch": log["batches_per_epoch"],
                "epochs": log["epochs"],
                "expected_optimizer_steps": log["expected_optimizer_steps"],
                "actual_optimizer_steps": log["actual_optimizer_steps"],
                "gradient_accumulation_steps": log["gradient_accumulation_steps"],
                "backward_steps": log["backward_steps"],
                "effective_parameter_updates": log["effective_parameter_updates"],
                "step_count_match": log["actual_optimizer_steps"]
                == log["expected_optimizer_steps"],
                "seed": log["fixed_seed"],
                "dtype": "float32",
                "reinitialize_each_month": log["reinitialized_for_signal_month"],
                "warm_start": log["warm_start_source"] is not None,
                "initial_state_hash": log["initial_state_hash"],
                "final_state_hash": log["final_state_hash"],
                "training_input_hash": log["training_input_hash"],
                "phase7_config_hash": log["phase7_config_hash"],
                "device": phase7_settings.device,
                "prediction_rows": log["prediction_rows"],
                "quantile_crossing_count": log["quantile_crossing_count"],
                "status": log["status"],
            }
        )
        for item in log["training_loss_curve"]:
            loss_rows.append({"signal_month": log["signal_month"], **item})
    audit_frame = pd.DataFrame(audit_rows)
    loss_frame = pd.DataFrame(loss_rows)
    optimizer_path = report_root / "phase7_optimizer_step_audit.csv"
    loss_path = report_root / "phase7_training_loss_curves.csv"
    atomic_csv(audit_frame, optimizer_path)
    atomic_csv(loss_frame, loss_path)
    manifest: dict[str, object] = {
        "status": "complete",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "phase": 7,
        "backtest_identity": phase7_settings.strategy_name,
        "strategy_version": phase7_settings.strategy_version,
        "phase_boundary": "raw_predictions_only_stop_before_phase8_calibration",
        "formal_start_month": phase7_settings.formal_start_month,
        "formal_end_month": phase7_settings.formal_end_month,
        "formal_months": len(successes),
        "fixed_global_epochs": phase7_settings.epochs,
        "epoch_selection_sha256": phase7_settings.epoch_selection_sha256,
        "phase7_config_hash": phase7_settings.config_hash,
        "prediction_rows": int(audit_frame["prediction_rows"].sum()),
        "training_rows_minimum": int(audit_frame["training_rows"].min()),
        "training_rows_maximum": int(audit_frame["training_rows"].max()),
        "batches_per_epoch_minimum": int(audit_frame["batches_per_epoch"].min()),
        "batches_per_epoch_maximum": int(audit_frame["batches_per_epoch"].max()),
        "total_optimizer_steps": int(audit_frame["actual_optimizer_steps"].sum()),
        "all_step_counts_match": bool(audit_frame["step_count_match"].all()),
        "unique_initial_state_hashes": int(audit_frame["initial_state_hash"].nunique()),
        "quantile_crossing_count": int(audit_frame["quantile_crossing_count"].sum()),
        "checkpoints": len(successes),
        "prediction_partitions": len(successes),
        "training_logs": len(successes),
        "phase8_quantile_calibration_performed": False,
        "selection_or_portfolio_construction_performed": False,
        "backtest_or_nav_performed": False,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": phase7_settings.device,
        },
        "outputs": {
            "optimizer_step_audit": optimizer_path.as_posix(),
            "training_loss_curves": loss_path.as_posix(),
        },
    }
    atomic_json(manifest, phase7_settings.output_root / "_SUCCESS.json")
    return manifest


def run(
    phase7_settings: Phase7Settings,
    loss_settings: SelectiveLossSettings,
    report_root: Path,
    *,
    overwrite: bool,
) -> dict[str, object]:
    if len(phase7_settings.formal_months) != 96:
        raise RuntimeError("formal Phase 7 period must contain exactly 96 months")
    data_store = SelectiveRollingData(loss_settings)
    successes: list[dict[str, object]] = []
    for index, month in enumerate(phase7_settings.formal_months):
        print(
            f"formal refit {index + 1:02d}/{len(phase7_settings.formal_months)} "
            f"signal_month={month}",
            flush=True,
        )
        successes.append(
            _run_month(
                month,
                data_store,
                phase7_settings,
                loss_settings,
                overwrite=overwrite,
            )
        )
    return _build_run_outputs(phase7_settings, successes, report_root)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/final_strategy.yaml"),
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/final_strategy/training"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    phase7_settings = Phase7Settings.from_yaml(
        args.config,
        require_fixed_epochs=True,
    )
    loss_settings = SelectiveLossSettings.from_yaml(args.config)
    payload = run(
        phase7_settings,
        loss_settings,
        args.report_root,
        overwrite=args.overwrite,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0 if payload["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
