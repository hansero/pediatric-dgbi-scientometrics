"""Open-science release verification tests (journal-agnostic, works on any public clone)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def test_open_science_csv_license_and_pii_safe() -> None:
    """Verify public analytic CSV has N = 728 rows and zero restricted publisher or email fields."""
    csv_path = PROJECT_ROOT / "outputs" / "open_science" / "analytic_corpus_public_release.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 728

    forbidden_cols = {
        "abstract",
        "funding_texts",
        "coi_statement",
        "affiliations",
        "authors",
        "emails",
        "corresponding_email",
    }
    assert set(df.columns).isdisjoint(forbidden_cols)
    assert not EMAIL_RE.search(csv_path.read_text(encoding="utf-8"))


def test_consistency_audit_report_ready() -> None:
    """Verify recorded Gate 5 single-denominator consistency audit passed cleanly."""
    audit_path = PROJECT_ROOT / "outputs" / "reports" / "phase5_consistency_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["gate_5_status"] == "READY"
    assert audit["fixed_denominator_n"] == 728
    assert audit["errors"] == []
    assert audit["checks_passed"]["open_science_license_safe"] is True


def test_public_tables_and_reports_zero_emails() -> None:
    """Ensure published tables, reports, and documentation contain zero email addresses."""
    excluded_local = {
        "network_institution_edges.csv",
        "phase5_scientific_writing_audit.json",
    }
    for subdir in ("open_science", "tables", "reports"):
        base = PROJECT_ROOT / "outputs" / subdir
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or fp.name in excluded_local:
                continue
            if fp.suffix.lower() in {".csv", ".json", ".md"}:
                text = fp.read_text(encoding="utf-8", errors="ignore")
                assert not EMAIL_RE.search(text), f"Unexpected email in {fp.relative_to(PROJECT_ROOT)}"
