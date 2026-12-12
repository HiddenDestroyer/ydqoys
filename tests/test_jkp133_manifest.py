# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

from pathlib import Path

import yaml

from ashare_nn.factors.manifest import (
    EXCLUDED_UNAVAILABLE_FACTORS,
    load_jkp133_manifest,
)


def test_manifest_removes_exactly_six_unavailable_factors(tmp_path: Path) -> None:
    source = tmp_path / "source.yaml"
    factors = [
        {"code": f"factor_{index}", "active_in_current_strategy": True}
        for index in range(133)
    ]
    factors.extend(
        {"code": code, "active_in_current_strategy": True}
        for code in EXCLUDED_UNAVAILABLE_FACTORS
    )
    source.write_text(
        yaml.safe_dump({"factors": factors}, allow_unicode=True),
        encoding="utf-8",
    )

    manifest = load_jkp133_manifest(source)

    assert len(manifest.codes) == 133
    assert manifest.model_input_dimension == 134
    assert not set(manifest.codes) & EXCLUDED_UNAVAILABLE_FACTORS
    assert set(manifest.excluded) == EXCLUDED_UNAVAILABLE_FACTORS


def test_snapshot_contains_hash_and_ordered_codes(tmp_path: Path) -> None:
    source = tmp_path / "source.yaml"
    factors = [
        {"code": f"factor_{index}", "active_in_current_strategy": True}
        for index in range(133)
    ]
    factors.extend(
        {"code": code, "active_in_current_strategy": True}
        for code in EXCLUDED_UNAVAILABLE_FACTORS
    )
    source.write_text(yaml.safe_dump({"factors": factors}), encoding="utf-8")
    manifest = load_jkp133_manifest(source)
    output = tmp_path / "manifest.json"

    manifest.write_snapshot(output)

    text = output.read_text(encoding="utf-8")
    assert manifest.source_sha256 in text
    assert '"active_factor_count": 133' in text
    assert '"model_input_dimension": 134' in text


def test_coverage_denominator_is_133() -> None:
    manifest = load_jkp133_manifest(Path("config/factor_manifest.yaml"))

    assert len(manifest.codes) == 133
    assert manifest.model_input_dimension == 134
