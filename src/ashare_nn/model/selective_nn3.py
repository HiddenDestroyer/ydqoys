# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Strict-v5 single-backbone NN3 with monotonic alpha quantile heads."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.nn import functional


def quantile_output_name(level: float) -> str:
    """Return the public NN3 output name for a decimal quantile level."""

    percentage = round(float(level) * 100)
    if not 0 < percentage < 100 or not abs(percentage / 100 - level) < 1e-9:
        raise ValueError("quantile levels must be whole percentages in (0, 1)")
    return f"q{percentage}_alpha"


def validate_quantile_levels(levels: Sequence[float]) -> tuple[float, ...]:
    """Validate the ordered quantile grid used by the monotonic output head."""

    values = tuple(float(value) for value in levels)
    if not values or any(not 0 < value < 1 for value in values):
        raise ValueError("quantile levels must be nonempty and lie in (0, 1)")
    if any(right <= left for left, right in pairwise(values)):
        raise ValueError("quantile levels must be strictly increasing")
    if not any(abs(value - 0.5) < 1e-9 for value in values):
        raise ValueError("quantile levels must include q50 for the Huber center")
    for value in values:
        quantile_output_name(value)
    return values


@dataclass(frozen=True)
class SelectiveNN3Settings:
    """Frozen Phase 4 architecture and initialization contract."""

    config_path: Path
    factor_manifest: Path
    processed_root: Path
    input_dim: int
    hidden_layers: tuple[int, ...]
    outputs: tuple[str, ...]
    quantile_levels: tuple[float, ...]
    fixed_seed: int
    dtype: str
    config_hash: str

    @classmethod
    def from_yaml(cls, path: Path) -> SelectiveNN3Settings:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        features = payload["features"]
        model = payload["model"]
        training = payload["training"]
        quantile_levels = validate_quantile_levels(
            payload.get("loss", {}).get("quantile_levels", [0.20, 0.50, 0.80])
        )
        data = payload["data"]
        factor_definition = payload["factor_definition"]
        required = {
            "factor_count": (features.get("factor_count"), 133),
            "coverage_feature": (features.get("coverage_feature"), True),
            "input_dim": (features.get("input_dim"), 134),
            "feature_transform": (
                features.get("transform"),
                "percentile_rank_to_minus1_plus1",
            ),
            "feature_range": (features.get("transform_range"), [-1.0, 1.0]),
            "missing_fill": (features.get("missing_fill_after_rank"), 0.0),
            "model_type": (model.get("type"), "single_multi_head_nn3"),
            "hidden_layers": (model.get("hidden_layers"), [32, 16, 8]),
            "activation": (model.get("activation"), "relu"),
            "normalization": (model.get("normalization"), "none"),
            "batch_normalization": (model.get("batch_normalization"), False),
            "dropout": (model.get("dropout"), 0.0),
            "outputs": (
                model.get("outputs"),
                ["rank_score"]
                + [quantile_output_name(level) for level in quantile_levels],
            ),
            "quantile_parameterization": (
                model.get("quantile_parameterization"),
                "monotonic_softplus",
            ),
            "dtype": (training.get("dtype"), "float32"),
            "reinitialize_each_month": (
                training.get("reinitialize_each_month"),
                True,
            ),
            "warm_start": (training.get("warm_start"), False),
            "ensemble": (training.get("ensemble"), False),
        }
        failures = [
            f"{name}: got {actual!r}, expected {expected!r}"
            for name, (actual, expected) in required.items()
            if actual != expected
        ]
        if failures:
            raise ValueError(
                "Invalid Phase 4 model configuration: " + "; ".join(failures)
            )
        fixed_seed = int(training["fixed_seed"])
        if fixed_seed <= 0:
            raise ValueError("fixed_seed must be a positive integer")
        phase4_contract = {name: actual for name, (actual, _) in required.items()}
        phase4_contract["fixed_seed"] = fixed_seed
        contract_bytes = json.dumps(
            phase4_contract, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
        return cls(
            config_path=path,
            factor_manifest=Path(factor_definition["source_yaml"]),
            processed_root=Path(data["processed_root"]),
            input_dim=int(features["input_dim"]),
            hidden_layers=tuple(int(value) for value in model["hidden_layers"]),
            outputs=tuple(str(value) for value in model["outputs"]),
            quantile_levels=quantile_levels,
            fixed_seed=fixed_seed,
            dtype=str(training["dtype"]),
            config_hash=hashlib.sha256(contract_bytes).hexdigest(),
        )


@dataclass(frozen=True)
class SelectiveNN3Output:
    """Rank plus the final ordered q10-q90 quantile matrix."""

    rank_score: torch.Tensor
    quantile_alpha: torch.Tensor
    quantile_levels: tuple[float, ...]

    def __post_init__(self) -> None:
        levels = validate_quantile_levels(self.quantile_levels)
        if self.rank_score.ndim != 1:
            raise ValueError("rank_score must be a vector")
        if self.quantile_alpha.ndim != 2 or self.quantile_alpha.shape != (
            len(self.rank_score),
            len(levels),
        ):
            raise ValueError("quantile_alpha must have shape [batch, quantile_count]")
        object.__setattr__(self, "quantile_levels", levels)

    def quantile(self, level: float) -> torch.Tensor:
        """Return the named quantile vector from the configured grid."""

        indexes = [
            index
            for index, configured in enumerate(self.quantile_levels)
            if abs(configured - level) < 1e-9
        ]
        if len(indexes) != 1:
            raise AttributeError(f"q{round(level * 100)} is not configured")
        return self.quantile_alpha[:, indexes[0]]

    @property
    def q50_alpha(self) -> torch.Tensor:
        return self.quantile(0.50)

    def as_tensor(self) -> torch.Tensor:
        """Return rank followed by all configured quantiles."""

        return torch.cat(
            [self.rank_score.unsqueeze(1), self.quantile_alpha],
            dim=1,
        )


class SelectiveLongShortNN3(nn.Module):
    """One shared NN3 backbone with rank and structured quantile heads."""

    def __init__(
        self,
        input_dim: int = 134,
        hidden_layers: Sequence[int] = (32, 16, 8),
        quantile_levels: Sequence[float] = (0.20, 0.50, 0.80),
    ) -> None:
        super().__init__()
        if input_dim != 134 or tuple(hidden_layers) != (32, 16, 8):
            raise ValueError("strict-v5 NN3 architecture must be 134 -> 32 -> 16 -> 8")
        self.input_dim = input_dim
        self.hidden_layers = tuple(hidden_layers)
        self.quantile_levels = validate_quantile_levels(quantile_levels)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.rank_head = nn.Linear(8, 1)
        self.quantile_head = nn.Linear(8, len(self.quantile_levels))

    def forward(self, features: torch.Tensor) -> SelectiveNN3Output:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError("strict-v5 NN3 input must have shape [batch, 134]")
        if features.dtype != torch.float32:
            raise TypeError("strict-v5 NN3 input dtype must be float32")
        if not torch.isfinite(features).all():
            raise ValueError("strict-v5 NN3 input contains non-finite values")
        latent = self.backbone(features)
        rank_score = self.rank_head(latent).squeeze(-1)
        raw_quantiles = self.quantile_head(latent)
        quantile_alpha = torch.cat(
            [
                raw_quantiles[:, :1],
                raw_quantiles[:, :1]
                + functional.softplus(raw_quantiles[:, 1:]).cumsum(dim=1),
            ],
            dim=1,
        )
        return SelectiveNN3Output(
            rank_score=rank_score,
            quantile_alpha=quantile_alpha,
            quantile_levels=self.quantile_levels,
        )
