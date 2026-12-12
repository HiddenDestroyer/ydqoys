# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MANIFEST = json.loads(
    Path("data/processed/jkp133_final_base/metadata/factor_manifest.json").read_text(
        encoding="utf-8"
    )
)
CODES = MANIFEST["factor_codes"]
RAW = pd.read_parquet(
    "data/processed/jkp133_final_base/factors/jkp133_raw/year=2018/data.parquet"
)
RANKED = pd.read_parquet(
    "data/processed/jkp133_final_base/factors/jkp133_ranked/year=2018/data.parquet"
)


@pytest.mark.parametrize("code", CODES)
def test_formal_factor_contract(code: str) -> None:
    assert code in RAW.columns
    assert code in RANKED.columns
    eligible = RAW["is_eligible"].fillna(False)
    expected = (
        RAW.loc[eligible, ["month", code]]
        .groupby("month", observed=True)[code]
        .rank(method="average", pct=True)
        .mul(2)
        .sub(1)
        .fillna(0)
        .to_numpy()
    )
    actual = RANKED.loc[eligible, code].to_numpy()
    assert np.isfinite(actual).all()
    assert np.allclose(expected, actual)
    assert RAW.loc[eligible, code].notna().any()
