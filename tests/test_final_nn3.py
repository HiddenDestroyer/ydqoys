# free signals: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ashare_nn.model.selective_losses import SelectiveLossSettings, multitask_loss
from ashare_nn.model.selective_nn3 import (
    SelectiveLongShortNN3,
    SelectiveNN3Settings,
)
from ashare_nn.model.selective_trainer import Phase7Settings

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "final_strategy.yaml"
QUANTILES = tuple(round(level / 10, 1) for level in range(1, 10))


def test_final_nn3_training_contract_and_epoch_lineage() -> None:
    model_settings = SelectiveNN3Settings.from_yaml(CONFIG)
    loss_settings = SelectiveLossSettings.from_yaml(CONFIG)
    phase7_settings = Phase7Settings.from_yaml(CONFIG, require_fixed_epochs=True)

    assert model_settings.input_dim == 134
    assert model_settings.hidden_layers == (32, 16, 8)
    assert model_settings.quantile_levels == QUANTILES
    assert model_settings.outputs == ("rank_score",) + tuple(
        f"q{level}_alpha" for level in range(10, 100, 10)
    )
    assert loss_settings.quantile_levels == QUANTILES
    assert (
        loss_settings.lambda_rank,
        loss_settings.lambda_quantile,
        loss_settings.lambda_huber,
    ) == pytest.approx((0.4, 0.4, 0.2))
    assert phase7_settings.epochs == 10
    assert phase7_settings.epoch_selection_path is not None


def test_final_nn3_outputs_nine_ordered_quantiles_and_full_loss() -> None:
    loss_settings = SelectiveLossSettings.from_yaml(CONFIG)
    model = SelectiveLongShortNN3(quantile_levels=QUANTILES)
    output = model(torch.zeros((6, 134), dtype=torch.float32))

    assert output.rank_score.shape == (6,)
    assert output.quantile_alpha.shape == (6, 9)
    assert torch.all(output.quantile_alpha[:, 1:] >= output.quantile_alpha[:, :-1])

    breakdown = multitask_loss(
        output,
        target_alpha=torch.linspace(-0.03, 0.03, 6),
        observation_weight=torch.ones(6),
        left_index=torch.tensor([4, 5], dtype=torch.long),
        right_index=torch.tensor([0, 1], dtype=torch.long),
        direction=torch.ones(2),
        pair_weight=torch.ones(2),
        settings=loss_settings,
    )
    expected = 0.4 * breakdown.tail_rank + 0.4 * breakdown.quantile + 0.2 * breakdown.huber
    assert float(breakdown.total.detach()) == pytest.approx(float(expected.detach()))
    assert torch.isfinite(breakdown.total)
