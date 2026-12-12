# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ashare_nn.research.survivor_universe import (
    SurvivorUniversePolicy,
    rerank_survivor_factor_panel,
    rerank_survivor_targets,
)


def _master() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": ["A.SZ", "B.SZ", "C.SZ", "D.SZ", "E.SZ"],
            "list_date": pd.to_datetime(
                ["2010-01-01", "2010-01-01", "2010-01-01", "2010-01-01", "2026-01-01"]
            ),
            "delist_date": pd.to_datetime(
                [None, "2025-12-30", "2025-12-31", "2026-01-02", None]
            ),
            "list_status": ["L", "D", "D", "D", "L"],
        }
    )


def test_cutoff_boundary_excludes_delisting_on_or_before_cutoff() -> None:
    policy = SurvivorUniversePolicy.from_stock_master(
        _master(), as_of_date=pd.Timestamp("2025-12-31")
    )

    assert policy.included_codes == frozenset({"A.SZ", "D.SZ"})
    assert policy.excluded_delisted_codes == frozenset({"B.SZ", "C.SZ"})
    assert policy.excluded_not_yet_listed_codes == frozenset({"E.SZ"})


def test_filter_is_fail_closed_and_preserves_original_frame() -> None:
    policy = SurvivorUniversePolicy.from_stock_master(
        _master(), as_of_date=pd.Timestamp("2025-12-31")
    )
    original = pd.DataFrame({"ts_code": ["A.SZ", "B.SZ", "D.SZ"], "value": [1, 2, 3]})

    filtered = policy.filter_frame(original, context="candidate_universe")

    assert filtered["ts_code"].tolist() == ["A.SZ", "D.SZ"]
    assert original["ts_code"].tolist() == ["A.SZ", "B.SZ", "D.SZ"]
    policy.assert_only_survivors(filtered, context="orders")
    with pytest.raises(AssertionError, match="B.SZ"):
        policy.assert_only_survivors(original, context="orders")


def test_factor_ranks_are_recomputed_inside_survivor_cross_section() -> None:
    policy = SurvivorUniversePolicy.from_stock_master(
        _master(), as_of_date=pd.Timestamp("2025-12-31")
    )
    raw = pd.DataFrame(
        {
            "security_id": ["A", "B", "D"],
            "ts_code": ["A.SZ", "B.SZ", "D.SZ"],
            "month": ["2020-01"] * 3,
            "month_end": pd.to_datetime(["2020-01-31"] * 3),
            "is_eligible": [True, True, True],
            "factor_coverage": [1.0, 1.0, 1.0],
            "F1": [1.0, 100.0, 3.0],
            "F2": [np.nan, 2.0, 4.0],
        }
    )

    ranked = rerank_survivor_factor_panel(raw, ("F1", "F2"), policy)

    assert ranked["ts_code"].tolist() == ["A.SZ", "D.SZ"]
    assert ranked["F1"].tolist() == [0.0, 1.0]
    assert ranked["F2"].tolist() == [0.0, 1.0]


def test_empty_eligible_warmup_partition_is_preserved_without_non_survivors() -> None:
    policy = SurvivorUniversePolicy.from_stock_master(
        _master(), as_of_date=pd.Timestamp("2025-12-31")
    )
    raw = pd.DataFrame(
        {
            "ts_code": ["A.SZ", "B.SZ", "D.SZ"],
            "month": ["2005-01"] * 3,
            "is_eligible": [False, False, False],
            "F1": [1.0, 2.0, 3.0],
        }
    )

    ranked = rerank_survivor_factor_panel(raw, ("F1",), policy)

    assert ranked.empty
    assert ranked.columns.tolist() == raw.columns.tolist()


def test_training_target_rank_is_recomputed_after_survivor_filter() -> None:
    policy = SurvivorUniversePolicy.from_stock_master(
        _master(), as_of_date=pd.Timestamp("2025-12-31")
    )
    labels = pd.DataFrame(
        {
            "ts_code": ["A.SZ", "B.SZ", "D.SZ"],
            "month": ["2020-01"] * 3,
            "label_status": ["usable_alpha_label"] * 3,
            "alpha_return_decimal": [0.01, 9.0, 0.03],
            "target_rank": [-1.0, 1.0, 0.0],
        }
    )

    ranked = rerank_survivor_targets(labels, policy)

    assert ranked["ts_code"].tolist() == ["A.SZ", "D.SZ"]
    assert ranked["target_rank"].tolist() == [0.0, 1.0]


def test_config_requires_explicit_research_only_bias_acknowledgement(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """
universe:
  research_survivor_filter:
    enabled: true
    as_of_date: 2025-12-31
    research_only: false
    survivorship_bias_acknowledged: false
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="survivorship bias"):
        SurvivorUniversePolicy.from_config(config, stock_master=_master())
