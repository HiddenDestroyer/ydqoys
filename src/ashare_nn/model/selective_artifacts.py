# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Hashes and atomic artifact writers for strict-v5 Phase 7."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_nn.model.selective_rolling import SelectiveTrainingWindow


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_array(digest: object, label: str, values: np.ndarray) -> None:
    array = np.ascontiguousarray(values)
    digest.update(label.encode("utf-8"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    if array.dtype.kind in {"O", "U"}:
        digest.update("\n".join(array.astype(str).ravel()).encode("utf-8"))
    else:
        digest.update(array.tobytes(order="C"))


def pair_sample_hash(data: SelectiveTrainingWindow) -> str:
    digest = hashlib.sha256()
    sample = data.pair_sample
    _update_array(digest, "left_index", sample.left_index)
    _update_array(digest, "right_index", sample.right_index)
    _update_array(digest, "month", sample.month)
    _update_array(digest, "pair_type", sample.pair_type)
    _update_array(digest, "direction", sample.direction)
    _update_array(digest, "rank_gap", sample.rank_gap)
    _update_array(digest, "pair_weight", sample.pair_weight)
    return digest.hexdigest()


def training_input_hash(
    data: SelectiveTrainingWindow,
    *,
    prediction_features: np.ndarray | None = None,
    prediction_ids: np.ndarray | None = None,
) -> str:
    digest = hashlib.sha256()
    _update_array(digest, "features", data.features)
    _update_array(digest, "alpha", data.alpha)
    _update_array(digest, "target_rank", data.target_rank)
    _update_array(digest, "months", data.months)
    _update_array(digest, "size_quintile", data.size_quintile)
    _update_array(digest, "observation_weight", data.observation_weight)
    _update_array(digest, "security_id", data.security_id)
    digest.update(pair_sample_hash(data).encode("ascii"))
    digest.update("\n".join(data.window.training_months).encode("ascii"))
    digest.update(data.window.embargo_month.encode("ascii"))
    digest.update(data.window.signal_month.encode("ascii"))
    if prediction_features is not None:
        _update_array(digest, "prediction_features", prediction_features)
    if prediction_ids is not None:
        _update_array(digest, "prediction_ids", prediction_ids)
    return digest.hexdigest()


def atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def atomic_text(content: str, path: Path) -> None:
    """Write a UTF-8 text artifact atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
