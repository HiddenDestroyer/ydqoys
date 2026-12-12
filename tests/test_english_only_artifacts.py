# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".md",
    ".py",
    ".svg",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
PROJECT_ROOTS = [
    ROOT / "config",
    ROOT / "scripts",
    ROOT / "src",
    ROOT / "tests",
    ROOT / "reports" / "final_strategy",
    ROOT / "data",
]


def test_project_owned_text_is_english_only() -> None:
    violations: list[str] = []
    for root in PROJECT_ROOTS:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            if HAN_PATTERN.search(content):
                violations.append(path.relative_to(ROOT).as_posix())
    assert not violations, f"Chinese characters found in: {violations}"
