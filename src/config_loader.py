"""Configuration loading and validation utilities for the DGBI pipeline."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_STUDY_PARAM_KEYS = (
    "time_window",
    "rome_eras",
    "analysis_windows",
    "dedup",
    "focus_rule",
    "disorder_groups",
    "validation",
    "prevalence_reference_ranges",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a UTF-8 YAML mapping file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_study_params(project_root: Path | None = None) -> dict[str, Any]:
    """Load `config/study_params.yaml`."""
    root = project_root or DEFAULT_PROJECT_ROOT
    return _load_yaml(root / "config" / "study_params.yaml")


def load_queries(project_root: Path | None = None) -> dict[str, Any]:
    """Load `config/queries.yaml`."""
    root = project_root or DEFAULT_PROJECT_ROOT
    return _load_yaml(root / "config" / "queries.yaml")


def load_lexicons(project_root: Path | None = None) -> dict[str, Any]:
    """Load `config/lexicons.yaml`."""
    root = project_root or DEFAULT_PROJECT_ROOT
    return _load_yaml(root / "config" / "lexicons.yaml")


def load_dedup_manual_decisions(project_root: Path | None = None) -> dict[str, Any]:
    """Load `config/dedup_manual_decisions.yaml`, returning empty defaults if absent."""
    root = project_root or DEFAULT_PROJECT_ROOT
    path = root / "config" / "dedup_manual_decisions.yaml"
    if not path.exists():
        return {"merge_pairs": [], "exclude_duplicate_stubs": [], "keep_separate_pairs": []}
    return _load_yaml(path)


def load_screening_manual_decisions(project_root: Path | None = None) -> dict[str, Any]:
    """Load `config/screening_manual_decisions.yaml`, returning empty defaults if absent."""
    root = project_root or DEFAULT_PROJECT_ROOT
    path = root / "config" / "screening_manual_decisions.yaml"
    if not path.exists():
        return {"exclude_records": []}
    return _load_yaml(path)


def load_gold_recall_set(project_root: Path | None = None) -> list[dict[str, str]]:
    """Load `config/gold_recall_set.csv` as a list of row dicts."""
    root = project_root or DEFAULT_PROJECT_ROOT
    csv_path = root / "config" / "gold_recall_set.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Gold recall CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _check_query_syntax(
    label: str,
    query_text: str,
    forbidden_op_regex: str,
) -> list[str]:
    """Check balanced quotes, balanced parentheses, and operator dialect."""
    errors: list[str] = []
    if not isinstance(query_text, str) or not query_text.strip():
        return [f"{label}: query string is empty"]

    in_quotes = False
    depth = 0
    for idx, ch in enumerate(query_text):
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    errors.append(f"{label}: unmatched ')' at index {idx}")
                    break

    if in_quotes:
        errors.append(f"{label}: unbalanced double quotes")
    if depth > 0:
        errors.append(f"{label}: {depth} unclosed '('")

    if re.search(forbidden_op_regex, query_text):
        errors.append(f"{label}: contains wrong-dialect proximity operator ({forbidden_op_regex})")
    return errors


def _validate_regex_sections(lexicons: dict[str, Any]) -> tuple[int, list[str]]:
    """Compile all regex patterns in `lexicons.yaml` and collect errors."""
    compiled_count = 0
    errors: list[str] = []

    nested_sections = (
        "disorders",
        "disorders_contextual",
        "context_rules",
        "exclusions",
        "themes",
        "funding",
        "evidence_tiers",
    )
    for section in nested_sections:
        block = lexicons.get(section)
        if not isinstance(block, dict):
            errors.append(f"lexicons.{section}: missing or invalid mapping")
            continue
        for subkey, patterns in block.items():
            if not isinstance(patterns, list) or not patterns:
                errors.append(f"lexicons.{section}.{subkey}: expected non-empty pattern list")
                continue
            for pattern in patterns:
                try:
                    re.compile(pattern, re.IGNORECASE)
                    compiled_count += 1
                except re.error as exc:
                    errors.append(f"lexicons.{section}.{subkey} invalid regex {pattern!r}: {exc}")

    trial_patterns = lexicons.get("trial_registry_patterns", [])
    if not isinstance(trial_patterns, list) or not trial_patterns:
        errors.append("lexicons.trial_registry_patterns: expected non-empty list")
    else:
        for pattern in trial_patterns:
            try:
                re.compile(pattern, re.IGNORECASE)
                compiled_count += 1
            except re.error as exc:
                errors.append(f"lexicons.trial_registry_patterns invalid regex {pattern!r}: {exc}")

    return compiled_count, errors


def _validate_gold_set(
    rows: list[dict[str, str]],
    valid_groups: set[str],
) -> tuple[dict[str, int], list[str]]:
    """Validate gold-standard recall rows for uniqueness and group coverage."""
    errors: list[str] = []
    group_counts: dict[str, int] = {grp: 0 for grp in valid_groups}
    seen_pmids: set[str] = set()
    seen_dois: set[str] = set()

    if not rows:
        return group_counts, ["gold_recall_set.csv contains no rows"]

    for row_idx, row in enumerate(rows, start=2):
        pmid = (row.get("pmid") or "").strip()
        doi = (row.get("doi") or "").strip().lower()
        group = (row.get("expected_group") or "").strip()
        title = (row.get("title") or "").strip()

        if not pmid or not doi or not title:
            errors.append(f"gold_recall_set.csv line {row_idx}: missing pmid, doi, or title")
        if pmid in seen_pmids:
            errors.append(f"gold_recall_set.csv line {row_idx}: duplicate pmid {pmid}")
        if doi in seen_dois:
            errors.append(f"gold_recall_set.csv line {row_idx}: duplicate doi {doi}")
        seen_pmids.add(pmid)
        seen_dois.add(doi)

        if group not in valid_groups:
            errors.append(f"gold_recall_set.csv line {row_idx}: invalid expected_group {group!r}")
        else:
            group_counts[group] += 1

    missing_groups = [grp for grp, cnt in group_counts.items() if cnt == 0]
    if missing_groups:
        errors.append(f"gold_recall_set.csv missing representation for groups: {missing_groups}")

    return group_counts, errors


def validate_all_configs(project_root: Path | None = None) -> dict[str, Any]:
    """Validate study parameters, queries, regex lexicons, and gold recall set."""
    root = project_root or DEFAULT_PROJECT_ROOT
    errors: list[str] = []

    study_params = load_study_params(root)
    for key in REQUIRED_STUDY_PARAM_KEYS:
        if key not in study_params:
            errors.append(f"study_params.yaml missing required key: {key}")

    if study_params.get("focus_rule", {}).get("use_keywords_plus") is not False:
        errors.append("study_params.focus_rule.use_keywords_plus must be false")

    rome_iii = study_params.get("rome_eras", {}).get("rome_iii")
    rome_iv = study_params.get("rome_eras", {}).get("rome_iv")
    if rome_iii != [2006, 2015] or rome_iv != [2016, 2025]:
        errors.append("study_params.rome_eras must define symmetric [2006, 2015] and [2016, 2025]")

    queries = load_queries(root)
    wos = queries.get("wos", {})
    for block_name, block_query in (wos.get("pilot_blocks") or {}).items():
        errors.extend(_check_query_syntax(f"wos.pilot_blocks.{block_name}", block_query, r"\bW/\d+"))
    errors.extend(_check_query_syntax("wos.exclusion_block", wos.get("exclusion_block", ""), r"\bW/\d+"))
    errors.extend(_check_query_syntax("wos.api_exclusion_block", wos.get("api_exclusion_block", ""), r"\bW/\d+"))
    errors.extend(_check_query_syntax("wos.full_query", wos.get("full_query", ""), r"\bW/\d+"))
    errors.extend(_check_query_syntax("wos.api_full_query", wos.get("api_full_query", ""), r"\bW/\d+"))

    scopus = queries.get("scopus", {})
    for block_name, block_query in (scopus.get("pilot_blocks") or {}).items():
        errors.extend(_check_query_syntax(f"scopus.pilot_blocks.{block_name}", block_query, r"\bNEAR/\d+"))
    errors.extend(_check_query_syntax("scopus.full_query", scopus.get("full_query", ""), r"\bNEAR/\d+"))
    errors.extend(_check_query_syntax("scopus.api_full_query", scopus.get("api_full_query", ""), r"\bNEAR/\d+"))

    pubmed_q = queries.get("pubmed", {}).get("baseline_pediatric_query", "")
    errors.extend(_check_query_syntax("pubmed.baseline_pediatric_query", pubmed_q, r"\b(?:NEAR|W)/\d+"))

    lexicons = load_lexicons(root)
    compiled_regex_count, lexicon_errors = _validate_regex_sections(lexicons)
    errors.extend(lexicon_errors)

    valid_groups = set(study_params.get("disorder_groups", []))
    gold_rows = load_gold_recall_set(root)
    group_counts, gold_errors = _validate_gold_set(gold_rows, valid_groups)
    errors.extend(gold_errors)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "compiled_regex_count": compiled_regex_count,
        "gold_recall_count": len(gold_rows),
        "gold_group_counts": group_counts,
        "wos_pilot_block_count": len(wos.get("pilot_blocks") or {}),
        "scopus_pilot_block_count": len(scopus.get("pilot_blocks") or {}),
    }
