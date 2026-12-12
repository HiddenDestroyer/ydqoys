# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Validated 133-factor manifest derived from the frozen 139-factor definition."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

EXCLUDED_UNAVAILABLE_FACTORS = frozenset(
    {
        "emp_gr1",
        "sale_emp_gr1",
        "ppeinv_gr1a",
        "tangibility",
        "mispricing_mgmt",
        "bidaskhl_21d",
    }
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FactorManifest:
    """A validated, ordered factor manifest."""

    source_path: Path
    source_sha256: str
    factors: tuple[dict[str, Any], ...]
    excluded: tuple[str, ...]

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(str(factor["code"]) for factor in self.factors)

    @property
    def model_input_dimension(self) -> int:
        return len(self.factors) + 1

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "source_path": str(self.source_path),
            "source_sha256": self.source_sha256,
            "source_factor_count": len(self.factors) + len(self.excluded),
            "active_factor_count": len(self.factors),
            "model_input_dimension": self.model_input_dimension,
            "model_input_rule": (
                f"{len(self.factors)} factor ranks plus one stock-level "
                "factor coverage feature"
            ),
            "excluded_unavailable_factors": list(self.excluded),
            "factor_codes": list(self.codes),
            "factors": list(self.factors),
        }

    def write_snapshot(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_payload(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load_jkp133_manifest(source_path: Path) -> FactorManifest:
    """Load either the frozen 139-source manifest or the final 133 manifest."""
    payload = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    source_factors = [
        factor
        for factor in payload["factors"]
        if factor.get("active_in_current_strategy", True)
    ]
    source_codes = [str(factor["code"]) for factor in source_factors]
    if len(source_codes) not in {133, 139} or len(set(source_codes)) != len(
        source_codes
    ):
        raise ValueError(
            "The source manifest must contain exactly 133 or 139 unique active factors; "
            f"found {len(source_codes)} rows and {len(set(source_codes))} unique codes."
        )
    if len(source_codes) == 139:
        missing_exclusions = EXCLUDED_UNAVAILABLE_FACTORS - set(source_codes)
        if missing_exclusions:
            raise ValueError(
                "Unavailable factor exclusions were not found in the source manifest: "
                f"{sorted(missing_exclusions)}"
            )
    else:
        canonical = payload.get("canonical_factor_set", {})
        declared = set(canonical.get("excluded_data_unavailable_codes", []))
        if declared != EXCLUDED_UNAVAILABLE_FACTORS:
            raise ValueError(
                "The final manifest does not declare the frozen six exclusions."
            )
        if set(source_codes) & EXCLUDED_UNAVAILABLE_FACTORS:
            raise ValueError(
                "An excluded factor leaked into the final JKP133 manifest."
            )
    factors = tuple(
        factor
        for factor in source_factors
        if str(factor["code"]) not in EXCLUDED_UNAVAILABLE_FACTORS
    )
    codes = tuple(str(factor["code"]) for factor in factors)
    if len(codes) != 133 or len(set(codes)) != 133:
        raise ValueError(
            "The JKP133 manifest must contain exactly 133 unique factors; "
            f"found {len(codes)} rows and {len(set(codes))} unique codes."
        )
    if set(codes) & EXCLUDED_UNAVAILABLE_FACTORS:
        raise ValueError("An excluded factor leaked into the JKP133 factor set.")
    return FactorManifest(
        source_path=source_path,
        source_sha256=sha256_file(source_path),
        factors=factors,
        excluded=tuple(sorted(EXCLUDED_UNAVAILABLE_FACTORS)),
    )
