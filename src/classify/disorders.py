"""Disorder classification implementing the Focus Rule and 5 mutually exclusive groups."""

from __future__ import annotations

import re
from typing import Any

from src.models import MergedRecord

DISORDER_KEYS = ("regurgitation", "colic_ids", "func_diarrhea", "dyschezia")

DISORDER_TO_LABEL = {
    "regurgitation": "Regurgitation",
    "colic_ids": "Colic",
    "func_diarrhea": "FuncDiarrhea",
    "dyschezia": "Dyschezia",
}

EARLY_LIFE_TITLE_RE = re.compile(
    r"\b(?:infant\w*|infancy|newborn\w*|neonat\w*|bab(?:y|ies)|toddler\w*|preschool\w*|"
    r"0\s*[-–]\s*(?:12|24|36|48)\s*[-]?\s*months?(?:[-]old)?|first\s+(?:year|\d+\s+months?))\b",
    re.IGNORECASE,
)

NEGATION_CONTEXT_RE = re.compile(
    r"\b(?:exclud\w*|without|no\s+history\s+of|absence\s+of|rule[sd]?\s+out|non-?preterm|free\s+of|neither)\b",
    re.IGNORECASE,
)


def has_unnegated_match(text: str, pattern: re.Pattern[str], window: int = 90) -> bool:
    """Return True if at least one match lacks exclusion/negation context nearby."""
    if not text:
        return False
    for match in pattern.finditer(text):
        left = max(0, match.start() - window)
        right = min(len(text), match.end() + window)
        snippet = text[left:right]
        if not NEGATION_CONTEXT_RE.search(snippet):
            return True
    return False


def compile_disorder_patterns(lexicons: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    """Compile one combined case-insensitive strict regex per core DGBI disorder."""
    disorder_cfg = lexicons.get("disorders") or {}
    compiled: dict[str, re.Pattern[str]] = {}
    for key in DISORDER_KEYS:
        patterns = disorder_cfg.get(key) or []
        if not patterns:
            raise ValueError(f"Missing disorder patterns for {key!r}")
        combined = "|".join(f"(?:{p})" for p in patterns)
        compiled[key] = re.compile(combined, re.IGNORECASE)
    return compiled


def compile_contextual_patterns(lexicons: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    """Compile pediatric-contextual regexes from `lexicons.disorders_contextual`."""
    ctx_cfg = lexicons.get("disorders_contextual") or {}
    compiled: dict[str, re.Pattern[str]] = {}
    for key in DISORDER_KEYS:
        patterns = ctx_cfg.get(key) or []
        if patterns:
            combined = "|".join(f"(?:{p})" for p in patterns)
            compiled[key] = re.compile(combined, re.IGNORECASE)
    return compiled


def compile_context_rules(lexicons: dict[str, Any]) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """Compile `pediatric_context` and `dgbi_umbrella` regexes from `lexicons.context_rules`."""
    rule_cfg = lexicons.get("context_rules") or {}
    ped_patterns = rule_cfg.get("pediatric_context") or []
    umb_patterns = rule_cfg.get("dgbi_umbrella") or []
    ped_re = re.compile("|".join(f"(?:{p})" for p in ped_patterns), re.IGNORECASE) if ped_patterns else None
    umb_re = re.compile("|".join(f"(?:{p})" for p in umb_patterns), re.IGNORECASE) if umb_patterns else None
    return ped_re, umb_re


def classify_disorders_focus_rule(
    record: MergedRecord,
    compiled_patterns: dict[str, re.Pattern[str]],
    min_abstract_mentions: int = 2,
    contextual_patterns: dict[str, re.Pattern[str]] | None = None,
    pediatric_context_re: re.Pattern[str] | None = None,
    dgbi_umbrella_re: re.Pattern[str] | None = None,
) -> MergedRecord:
    """Apply contextual Focus Rule (never KeyWords Plus) and plural DGBI umbrella routing."""
    title_text = record.title or ""
    title_kw_text = " | ".join(
        part
        for part in [title_text, *record.author_keywords, *record.pubmed_keywords]
        if part
    )
    mesh_text = " | ".join(part for part in record.mesh_terms if part)
    abstract_text = record.abstract or ""

    header_mesh_text = " | ".join(part for part in (title_kw_text, mesh_text) if part)
    has_pediatric = bool(pediatric_context_re.search(header_mesh_text)) if pediatric_context_re else False
    is_umbrella_header = has_pediatric and (bool(dgbi_umbrella_re.search(title_kw_text)) if dgbi_umbrella_re else False)
    is_umbrella_title = has_pediatric and (bool(dgbi_umbrella_re.search(title_text)) if dgbi_umbrella_re else False)

    flags: dict[str, bool] = {}
    for key in DISORDER_KEYS:
        strict_pat = compiled_patterns[key]
        ctx_pat = contextual_patterns.get(key) if contextual_patterns else None

        if strict_pat.search(title_kw_text) or strict_pat.search(mesh_text):
            flags[key] = True
            continue
        if has_pediatric and ctx_pat is not None and (ctx_pat.search(title_kw_text) or ctx_pat.search(mesh_text)):
            flags[key] = True
            continue
        if is_umbrella_header and ctx_pat is not None and has_unnegated_match(abstract_text, ctx_pat):
            flags[key] = True
            continue

        abstract_hits = sum(1 for _ in strict_pat.finditer(abstract_text))
        flags[key] = abstract_hits >= min_abstract_mentions

    title_has_specific_disorder = any(
        bool(compiled_patterns[key].search(title_text))
        or (
            has_pediatric
            and contextual_patterns is not None
            and key in contextual_patterns
            and bool(contextual_patterns[key].search(title_text))
        )
        for key in DISORDER_KEYS
    )

    active_labels = [DISORDER_TO_LABEL[k] for k in DISORDER_KEYS if flags[k]]
    if len(active_labels) == 0:
        group = "No_Core_Focus"
        overlap = ""
    elif len(active_labels) >= 2:
        group = "Multi_Disorder_Overlap"
        overlap = "+".join(sorted(active_labels))
    elif is_umbrella_title and not title_has_specific_disorder:
        group = "Multi_Disorder_Overlap"
        overlap = f"DGBI_Umbrella({active_labels[0]})"
    else:
        group = f"{active_labels[0]}_Only"
        overlap = active_labels[0]

    return record.model_copy(
        update={
            "has_regurgitation": flags["regurgitation"],
            "has_colic": flags["colic_ids"],
            "has_func_diarrhea": flags["func_diarrhea"],
            "has_dyschezia": flags["dyschezia"],
            "disorder_group": group,
            "overlap_pattern": overlap,
        }
    )
