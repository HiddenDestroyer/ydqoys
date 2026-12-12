# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Strict-v5 Phase 5 tail-ranking and alpha-distribution losses."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional

from ashare_nn.model.selective_nn3 import (
    SelectiveNN3Output,
    validate_quantile_levels,
)

PAIR_TYPES = (
    "top_vs_bottom",
    "top_vs_middle",
    "middle_vs_bottom",
    "random_minimum_gap",
)


@dataclass(frozen=True)
class SelectiveLossSettings:
    """Frozen Phase 5/6 loss, pair-sampling and balancing contract."""

    config_path: Path
    processed_root: Path
    fixed_seed: int
    objective: str
    lambda_rank: float
    lambda_quantile: float
    lambda_huber: float
    weight_decay: float
    quantile_levels: tuple[float, ...]
    huber_delta: float
    tail_kappa: float
    tail_gamma: float
    tail_fraction: float
    minimum_rank_gap: float
    pair_type_fractions: tuple[float, ...]
    size_groups: int
    config_hash: str

    @classmethod
    def from_yaml(cls, path: Path) -> SelectiveLossSettings:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        data = payload["data"]
        training = payload["training"]
        loss = payload["loss"]
        fractions = loss["pair_type_fractions"]
        objective = str(loss.get("objective"))
        final_objective = "tail_rank_quantile_huber_040402"
        if objective != final_objective:
            raise ValueError(
                "Invalid final loss configuration: objective: got "
                f"{objective!r}, expected {final_objective!r}"
            )
        raw_loss_weights = tuple(
            float(loss[name])
            for name in ("lambda_rank", "lambda_quantile", "lambda_huber")
        )
        expected_loss_weights = (0.40, 0.40, 0.20)
        quantile_levels = validate_quantile_levels(loss.get("quantile_levels", ()))
        final_quantile_grid = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
        if quantile_levels != final_quantile_grid:
            raise ValueError(
                "Invalid final loss configuration: quantile_levels must be q10 through q90"
            )
        required = {
            "objective": (objective, objective),
            "lambda_rank": (loss.get("lambda_rank"), expected_loss_weights[0]),
            "lambda_quantile": (
                loss.get("lambda_quantile"),
                expected_loss_weights[1],
            ),
            "lambda_huber": (loss.get("lambda_huber"), expected_loss_weights[2]),
            "l2_implementation": (
                loss.get("l2_implementation"),
                "adam_weight_decay",
            ),
            "quantile_levels": (loss.get("quantile_levels"), list(quantile_levels)),
            "huber_delta": (loss.get("huber_delta"), 1.0),
            "tail_kappa": (loss.get("tail_kappa"), 2.0),
            "tail_gamma": (loss.get("tail_gamma"), 2.0),
            "tail_fraction": (loss.get("tail_fraction"), 0.20),
            "minimum_rank_gap": (loss.get("minimum_rank_gap"), 0.20),
            "pair_budget_rule": (
                loss.get("pair_budget_rule"),
                "one_pair_per_usable_stock",
            ),
            "pair_sampling_with_replacement": (
                loss.get("pair_sampling_with_replacement"),
                True,
            ),
            "pair_type_fractions": (
                fractions,
                {
                    "top_vs_bottom": 0.40,
                    "top_vs_middle": 0.20,
                    "middle_vs_bottom": 0.20,
                    "random_minimum_gap": 0.20,
                },
            ),
            "size_groups": (loss.get("size_groups"), 5),
            "size_metric": (
                loss.get("size_metric"),
                "historical_free_float_market_equity_cny",
            ),
            "size_bin_scope": (
                loss.get("size_bin_scope"),
                "final_eligible_prediction_pool_each_month",
            ),
            "observation_weight_scope": (
                loss.get("observation_weight_scope"),
                "usable_training_labels_each_month_bin",
            ),
            "weight_decay": (training.get("weight_decay"), 0.0001),
            "size_quintile_balancing": (
                training.get("size_quintile_balancing"),
                True,
            ),
        }
        failures = [
            f"{name}: got {actual!r}, expected {expected!r}"
            for name, (actual, expected) in required.items()
            if actual != expected
        ]
        if failures:
            raise ValueError(
                "Invalid Phase 5/6 loss configuration: " + "; ".join(failures)
            )
        loss_weights = list(raw_loss_weights)
        if not np.isclose(sum(loss_weights), 1.0):
            raise ValueError("Phase 5 primary loss weights must sum to one")
        fraction_values = tuple(float(fractions[name]) for name in PAIR_TYPES)
        if not np.isclose(sum(fraction_values), 1.0):
            raise ValueError("Phase 5 pair type fractions must sum to one")
        contract = {name: actual for name, (actual, _) in required.items()}
        contract["fixed_seed"] = int(training["fixed_seed"])
        survivor = payload.get("universe", {}).get("research_survivor_filter", {})
        if survivor.get("enabled", False):
            contract["research_survivor_filter"] = survivor
        contract_bytes = json.dumps(
            contract, ensure_ascii=False, sort_keys=True, default=str
        ).encode("utf-8")
        return cls(
            config_path=path,
            processed_root=Path(data["processed_root"]),
            fixed_seed=int(training["fixed_seed"]),
            objective=objective,
            lambda_rank=loss_weights[0],
            lambda_quantile=loss_weights[1],
            lambda_huber=loss_weights[2],
            weight_decay=float(training["weight_decay"]),
            quantile_levels=quantile_levels,
            huber_delta=float(loss["huber_delta"]),
            tail_kappa=float(loss["tail_kappa"]),
            tail_gamma=float(loss["tail_gamma"]),
            tail_fraction=float(loss["tail_fraction"]),
            minimum_rank_gap=float(loss["minimum_rank_gap"]),
            pair_type_fractions=fraction_values,
            size_groups=int(loss["size_groups"]),
            config_hash=hashlib.sha256(contract_bytes).hexdigest(),
        )


@dataclass(frozen=True)
class PairSample:
    """Deterministic O(N) within-month pair sample and diagnostics."""

    left_index: np.ndarray
    right_index: np.ndarray
    month: np.ndarray
    pair_type: np.ndarray
    direction: np.ndarray
    rank_gap: np.ndarray
    pair_weight: np.ndarray

    def __len__(self) -> int:
        return len(self.left_index)


@dataclass(frozen=True)
class MultiTaskLossBreakdown:
    """Named components of the Phase 5 primary objective."""

    total: torch.Tensor
    tail_rank: torch.Tensor
    quantile: torch.Tensor
    huber: torch.Tensor


def _weighted_average(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if values.ndim != 1 or weights.ndim != 1 or values.shape != weights.shape:
        raise ValueError("values and weights must be identically shaped vectors")
    if not torch.isfinite(values).all() or not torch.isfinite(weights).all():
        raise ValueError("weighted loss inputs contain non-finite values")
    if (weights < 0).any() or not weights.sum().gt(0):
        raise ValueError("loss weights must be nonnegative with positive total")
    return values.mul(weights).sum().div(weights.sum())


def tail_weighted_ranknet_loss(
    rank_score: torch.Tensor,
    left_index: torch.Tensor,
    right_index: torch.Tensor,
    direction: torch.Tensor,
    pair_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute stable weighted RankNet loss for an already validated pair set."""

    if rank_score.ndim != 1:
        raise ValueError("rank_score must be a vector")
    shapes = {left_index.shape, right_index.shape, direction.shape, pair_weight.shape}
    if len(shapes) != 1 or left_index.ndim != 1:
        raise ValueError("pair arrays must be identically shaped vectors")
    if len(left_index) == 0:
        raise ValueError("tail RankNet requires at least one pair")
    if left_index.dtype != torch.long or right_index.dtype != torch.long:
        raise TypeError("pair indexes must use torch.long")
    if not torch.all(direction.abs().eq(1)):
        raise ValueError("pair direction must be either -1 or +1")
    score_difference = rank_score[left_index] - rank_score[right_index]
    losses = functional.softplus(-direction * score_difference)
    return _weighted_average(losses, pair_weight)


def weighted_pinball_loss(
    predictions: torch.Tensor,
    target_alpha: torch.Tensor,
    observation_weight: torch.Tensor,
    quantile_levels: tuple[float, ...] = (0.20, 0.50, 0.80),
) -> torch.Tensor:
    """Compute size/month-balanced mean pinball loss across configured quantiles."""

    losses = pinball_loss_per_observation(
        predictions,
        target_alpha,
        quantile_levels,
    )
    return _weighted_average(losses, observation_weight)


def pinball_loss_per_observation(
    predictions: torch.Tensor,
    target_alpha: torch.Tensor,
    quantile_levels: tuple[float, ...] = (0.20, 0.50, 0.80),
) -> torch.Tensor:
    """Return each row's equal-quantile pinball loss without aggregation."""

    if predictions.ndim != 2 or predictions.shape[1] != len(quantile_levels):
        raise ValueError("quantile predictions must have shape [batch, quantile_count]")
    if target_alpha.shape != predictions.shape[:1]:
        raise ValueError("target_alpha must have one value per prediction row")
    levels = torch.as_tensor(
        quantile_levels, dtype=predictions.dtype, device=predictions.device
    )
    residual = target_alpha.unsqueeze(1) - predictions
    return torch.maximum(levels * residual, (levels - 1.0) * residual).mean(dim=1)


def weighted_huber_loss(
    q50_alpha: torch.Tensor,
    target_alpha: torch.Tensor,
    observation_weight: torch.Tensor,
    *,
    delta: float = 1.0,
) -> torch.Tensor:
    """Compute the size/month-balanced Huber auxiliary loss around q50."""

    losses = huber_loss_per_observation(q50_alpha, target_alpha, delta=delta)
    return _weighted_average(losses, observation_weight)


def huber_loss_per_observation(
    q50_alpha: torch.Tensor,
    target_alpha: torch.Tensor,
    *,
    delta: float = 1.0,
) -> torch.Tensor:
    """Return the unaggregated q50 Huber loss for each observation."""

    if q50_alpha.shape != target_alpha.shape or q50_alpha.ndim != 1:
        raise ValueError(
            "q50_alpha and target_alpha must be identically shaped vectors"
        )
    if delta <= 0:
        raise ValueError("Huber delta must be positive")
    return functional.huber_loss(
        q50_alpha,
        target_alpha,
        reduction="none",
        delta=delta,
    )


def unbiased_minibatch_multitask_loss(
    observation_output: SelectiveNN3Output,
    target_alpha: torch.Tensor,
    observation_weight: torch.Tensor,
    left_rank_score: torch.Tensor,
    right_rank_score: torch.Tensor,
    direction: torch.Tensor,
    pair_weight: torch.Tensor,
    *,
    observation_population: int,
    pair_population: int,
    observation_weight_total: float,
    pair_weight_total: float,
    settings: SelectiveLossSettings,
) -> MultiTaskLossBreakdown:
    """Return unbiased uniform-mini-batch estimates of the frozen full loss."""

    observation_batch = len(target_alpha)
    pair_batch = len(direction)
    if observation_batch == 0 or pair_batch == 0:
        raise ValueError("Phase 7 mini-batches must contain observations and pairs")
    if observation_population < observation_batch or pair_population < pair_batch:
        raise ValueError("mini-batch population cannot be smaller than its batch")
    if observation_weight_total <= 0 or pair_weight_total <= 0:
        raise ValueError("full-window loss denominators must be positive")
    if (
        left_rank_score.shape != direction.shape
        or right_rank_score.shape != direction.shape
    ):
        raise ValueError("pair score and direction vectors must be identically shaped")
    if pair_weight.shape != direction.shape:
        raise ValueError("pair weights must align with pair directions")
    if observation_output.quantile_levels != settings.quantile_levels:
        raise ValueError("model and loss quantile grids do not match")
    quantile_predictions = observation_output.quantile_alpha
    quantile_rows = pinball_loss_per_observation(
        quantile_predictions,
        target_alpha,
        settings.quantile_levels,
    )
    huber_rows = huber_loss_per_observation(
        observation_output.q50_alpha,
        target_alpha,
        delta=settings.huber_delta,
    )
    observation_scale = observation_population / observation_batch
    quantile_loss = (
        quantile_rows.mul(observation_weight).sum()
        * observation_scale
        / observation_weight_total
    )
    huber_loss = (
        huber_rows.mul(observation_weight).sum()
        * observation_scale
        / observation_weight_total
    )
    pair_rows = functional.softplus(-direction * (left_rank_score - right_rank_score))
    pair_scale = pair_population / pair_batch
    rank_loss = pair_rows.mul(pair_weight).sum() * pair_scale / pair_weight_total
    total = (
        settings.lambda_rank * rank_loss
        + settings.lambda_quantile * quantile_loss
        + settings.lambda_huber * huber_loss
    )
    return MultiTaskLossBreakdown(
        total=total,
        tail_rank=rank_loss,
        quantile=quantile_loss,
        huber=huber_loss,
    )


def multitask_loss(
    output: SelectiveNN3Output,
    target_alpha: torch.Tensor,
    observation_weight: torch.Tensor,
    left_index: torch.Tensor,
    right_index: torch.Tensor,
    direction: torch.Tensor,
    pair_weight: torch.Tensor,
    settings: SelectiveLossSettings,
) -> MultiTaskLossBreakdown:
    """Combine rank, quantile and Huber terms; Adam supplies configured L2."""

    rank_loss = tail_weighted_ranknet_loss(
        output.rank_score,
        left_index,
        right_index,
        direction,
        pair_weight,
    )
    if output.quantile_levels != settings.quantile_levels:
        raise ValueError("model and loss quantile grids do not match")
    quantile_predictions = output.quantile_alpha
    quantile_loss = weighted_pinball_loss(
        quantile_predictions,
        target_alpha,
        observation_weight,
        settings.quantile_levels,
    )
    huber_loss = weighted_huber_loss(
        output.q50_alpha,
        target_alpha,
        observation_weight,
        delta=settings.huber_delta,
    )
    total = (
        settings.lambda_rank * rank_loss
        + settings.lambda_quantile * quantile_loss
        + settings.lambda_huber * huber_loss
    )
    return MultiTaskLossBreakdown(
        total=total,
        tail_rank=rank_loss,
        quantile=quantile_loss,
        huber=huber_loss,
    )


def allocate_pair_type_counts(
    pair_count: int,
    fractions: tuple[float, ...] = (0.40, 0.20, 0.20, 0.20),
) -> dict[str, int]:
    """Allocate an exact pair budget by deterministic largest remainder."""

    if pair_count <= 0:
        raise ValueError("pair_count must be positive")
    if len(fractions) != len(PAIR_TYPES) or not np.isclose(sum(fractions), 1.0):
        raise ValueError("pair type fractions must contain four values summing to one")
    raw = np.asarray(fractions, dtype=float) * pair_count
    counts = np.floor(raw).astype(int)
    remaining = pair_count - int(counts.sum())
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[:remaining]] += 1
    return dict(zip(PAIR_TYPES, counts.tolist(), strict=True))


def _normalized_probabilities(weights: np.ndarray) -> np.ndarray:
    values = np.asarray(weights, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("pair sampling weights must be finite and positive")
    return values / values.sum()


def _draw_disjoint_pairs(
    rng: np.random.Generator,
    left_candidates: np.ndarray,
    right_candidates: np.ndarray,
    base_weight: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    left = rng.choice(
        left_candidates,
        size=count,
        replace=True,
        p=_normalized_probabilities(base_weight[left_candidates]),
    )
    right = rng.choice(
        right_candidates,
        size=count,
        replace=True,
        p=_normalized_probabilities(base_weight[right_candidates]),
    )
    return left.astype(np.int64), right.astype(np.int64)


def _draw_random_gap_pairs(
    rng: np.random.Generator,
    candidates: np.ndarray,
    target_rank: np.ndarray,
    base_weight: np.ndarray,
    count: int,
    minimum_rank_gap: float,
) -> tuple[np.ndarray, np.ndarray]:
    if count == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    probabilities = _normalized_probabilities(base_weight[candidates])
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    accepted = 0
    attempts = 0
    while accepted < count and attempts < 100:
        draw_count = max(64, (count - accepted) * 2)
        left = rng.choice(candidates, size=draw_count, replace=True, p=probabilities)
        right = rng.choice(candidates, size=draw_count, replace=True, p=probabilities)
        valid = (left != right) & (
            np.abs(target_rank[left] - target_rank[right]) >= minimum_rank_gap
        )
        left = left[valid]
        right = right[valid]
        swap = target_rank[left] < target_rank[right]
        oriented_left = np.where(swap, right, left)
        oriented_right = np.where(swap, left, right)
        needed = count - accepted
        left_parts.append(oriented_left[:needed])
        right_parts.append(oriented_right[:needed])
        accepted += min(needed, len(oriented_left))
        attempts += 1
    if accepted != count:
        raise RuntimeError("unable to sample enough random minimum-gap pairs")
    return (
        np.concatenate(left_parts).astype(np.int64, copy=False),
        np.concatenate(right_parts).astype(np.int64, copy=False),
    )


def sample_stratified_pairs(
    months: np.ndarray,
    alpha: np.ndarray,
    target_rank: np.ndarray,
    base_weight: np.ndarray,
    settings: SelectiveLossSettings,
) -> PairSample:
    """Sample exact 40/20/20/20 O(N) pairs independently within each month."""

    arrays = [
        np.asarray(months),
        np.asarray(alpha, dtype=float),
        np.asarray(target_rank, dtype=float),
        np.asarray(base_weight, dtype=float),
    ]
    if len({len(values) for values in arrays}) != 1 or len(arrays[0]) == 0:
        raise ValueError("pair sampling arrays must be nonempty and equally sized")
    if not all(np.isfinite(values).all() for values in arrays[1:]):
        raise ValueError("pair sampling arrays contain non-finite values")
    if (arrays[3] <= 0).any():
        raise ValueError("base sampling weights must be positive")
    month_values, alpha_values, rank_values, weight_values = arrays
    if not np.all((rank_values >= -1) & (rank_values <= 1)):
        raise ValueError("target ranks must lie in [-1, 1]")
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    month_parts: list[np.ndarray] = []
    type_parts: list[np.ndarray] = []
    threshold = 1.0 - 2.0 * settings.tail_fraction
    for month in np.unique(month_values):
        candidates = np.flatnonzero(month_values == month)
        top = candidates[rank_values[candidates] > threshold]
        bottom = candidates[rank_values[candidates] <= -threshold]
        middle = candidates[
            (rank_values[candidates] > -threshold)
            & (rank_values[candidates] <= threshold)
        ]
        if min(len(top), len(middle), len(bottom)) == 0:
            raise RuntimeError(f"{month} lacks a required rank stratum")
        counts = allocate_pair_type_counts(
            len(candidates), settings.pair_type_fractions
        )
        month_seed = int.from_bytes(
            hashlib.sha256(f"{settings.fixed_seed}:{month}".encode()).digest()[:8],
            byteorder="little",
            signed=False,
        )
        rng = np.random.default_rng(month_seed)
        groups = {
            "top_vs_bottom": (top, bottom),
            "top_vs_middle": (top, middle),
            "middle_vs_bottom": (middle, bottom),
        }
        for pair_type, (left_candidates, right_candidates) in groups.items():
            left, right = _draw_disjoint_pairs(
                rng,
                left_candidates,
                right_candidates,
                weight_values,
                counts[pair_type],
            )
            left_parts.append(left)
            right_parts.append(right)
            month_parts.append(np.full(len(left), month, dtype=month_values.dtype))
            type_parts.append(np.full(len(left), pair_type, dtype="U24"))
        left, right = _draw_random_gap_pairs(
            rng,
            candidates,
            rank_values,
            weight_values,
            counts["random_minimum_gap"],
            settings.minimum_rank_gap,
        )
        left_parts.append(left)
        right_parts.append(right)
        month_parts.append(np.full(len(left), month, dtype=month_values.dtype))
        type_parts.append(np.full(len(left), "random_minimum_gap", dtype="U24"))
    left_index = np.concatenate(left_parts)
    right_index = np.concatenate(right_parts)
    sampled_months = np.concatenate(month_parts)
    pair_types = np.concatenate(type_parts)
    direction = np.sign(alpha_values[left_index] - alpha_values[right_index])
    if np.any(direction == 0):
        raise RuntimeError("sampled pair has identical raw alpha")
    rank_gap = np.abs(rank_values[left_index] - rank_values[right_index])
    pair_weight = rank_gap * (
        1.0
        + settings.tail_kappa
        * (
            np.abs(rank_values[left_index]) ** settings.tail_gamma
            + np.abs(rank_values[right_index]) ** settings.tail_gamma
        )
    )
    return PairSample(
        left_index=left_index.astype(np.int64, copy=False),
        right_index=right_index.astype(np.int64, copy=False),
        month=sampled_months,
        pair_type=pair_types,
        direction=direction.astype(np.float32, copy=False),
        rank_gap=rank_gap.astype(np.float32, copy=False),
        pair_weight=pair_weight.astype(np.float32, copy=False),
    )
