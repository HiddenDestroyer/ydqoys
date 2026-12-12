# free signals: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

import yaml


def test_user_approved_factor_registry_covers_all_133_implementations() -> None:
    manifest_path = Path("config/factor_manifest.yaml")
    registry_path = Path("config/factor_formula_verification.yaml")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    definition_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    approval = registry["definition_approval"]
    rows = registry["factors"]
    manifest_codes = [factor["code"] for factor in manifest["factors"]]
    registry_codes = [factor["code"] for factor in rows]

    assert approval["status"] == "user_approved"
    assert approval["scope"] == "all_133_active_factors"
    assert approval["approved_definition_sha256"] == definition_hash
    assert len(manifest_codes) == len(set(manifest_codes)) == 133
    assert registry_codes == manifest_codes

    for row in rows:
        assert row["definition_sha256"] == definition_hash
        module_name, attribute = row["implementation_function"].rsplit(".", 1)
        implementation = getattr(importlib.import_module(module_name), attribute)
        assert callable(implementation), row["code"]
