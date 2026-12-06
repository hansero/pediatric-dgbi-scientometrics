"""Intervention theme, negation-safe funding, 2017+ CoI, and trial registry coding."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

THEME_KEYS = (
    "biotic_formula",
    "pharma",
    "pathophys_microbiome",
    "epidemiology_psychosocial",
)
THEME_LABELS = {
    "biotic_formula": "Biotic_Formula",
    "pharma": "Pharma",
    "pathophys_microbiome": "Pathophys_Microbiome",
    "epidemiology_psychosocial": "Epidemiology_Psychosocial",
}

CLAUSE_SPLIT_RE = re.compile(r"\s*\|\|\s*|;\s+|(?<=[.!?])\s+")
FUNDING_PREFIX_RE = re.compile(r"^Funding\s+text\s+\d+\s*:\s*", re.IGNORECASE)
LEFT_NEGATION_RE = re.compile(
    r"\b(?:no|not|none|without|neither|nor|absence\s+of|free\s+of|denies)\b",
    re.IGNORECASE,
)
BOILERPLATE_NON_FUNDING_RE = re.compile(
    r"\b(?:Institutional\s+Review\s+Board|Declaration\s+of\s+Helsinki|informed\s+consent|"
    r"Data\s+Availability|Ethics\s+Committee|ethical\s+approval|no\s+competing\s+interests?|"
    r"no\s+conflicts?\s+of\s+interests?)\b",
    re.IGNORECASE,
)
PUBLIC_PT_KEYWORDS = (
    "research support, n.i.h.",
    "research support, u.s. gov't",
    "research support, american recovery",
)
REGISTRY_TOKEN_RE = re.compile(
    r"(NCT\d{8}|ISRCTN\d{5,}|EudraCT\s*\d{4}-\d{6}-\d{2}|ChiCTR[\w-]*\d+|ACTRN\d+|DRKS\d+|NTR\d{4,}|NL\d{4,})",
    re.IGNORECASE,
)


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    return [str(val).strip()] if str(val).strip() else []


def _has_unnegated_left(text: str, pattern: re.Pattern[str], window: int = 45) -> bool:
    """Return True if at least one match is not negated immediately to its left."""
    if not text:
        return False
    for match in pattern.finditer(text):
        left = text[max(0, match.start() - window) : match.start()]
        if not LEFT_NEGATION_RE.search(left):
            return True
    return False


def compile_theme_funding_patterns(lexicons: dict[str, Any]) -> dict[str, Any]:
    """Compile theme, funding, CoI, and trial-registry patterns from `lexicons.yaml`."""
    themes_cfg = lexicons.get("themes") or {}
    funding_cfg = lexicons.get("funding") or {}
    reg_cfg = lexicons.get("trial_registry_patterns") or []

    compiled_themes = {
        key: re.compile("|".join(f"(?:{p})" for p in themes_cfg[key]), re.IGNORECASE)
        for key in THEME_KEYS
    }
    compiled_funding = {
        sub: re.compile("|".join(f"(?:{p})" for p in funding_cfg[sub]), re.IGNORECASE)
        for sub in (
            "industry_sponsors",
            "industry_phrases",
            "public_academic_keywords",
            "no_funding_patterns",
            "coi_positive_patterns",
            "coi_negative_patterns",
        )
    }
    compiled_registry = re.compile("|".join(f"(?:{p})" for p in reg_cfg), re.IGNORECASE)
    return {
        "themes": compiled_themes,
        "funding": compiled_funding,
        "trial_registry": compiled_registry,
    }


def _classify_funding(
    funding_texts: list[str],
    pubmed_grants: list[str],
    crossref_funders: list[str],
    openalex_grants: list[str],
    pub_types: list[str],
    f_pats: dict[str, re.Pattern[str]],
) -> tuple[str, bool, bool]:
    structured_items = [*pubmed_grants, *crossref_funders, *openalex_grants]
    structured_lower = {s.lower() for s in structured_items}

    raw_items = [*funding_texts, *structured_items]
    clauses: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for item in raw_items:
        is_struct = item.lower() in structured_lower
        for part in CLAUSE_SPLIT_RE.split(item):
            clean = FUNDING_PREFIX_RE.sub("", " ".join(part.split())).strip()
            if not clean:
                continue
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                clauses.append((clean, is_struct))

    has_industry = False
    has_public = any(
        any(pub_kw in pt.lower() for pub_kw in PUBLIC_PT_KEYWORDS)
        for pt in pub_types
    )
    has_other_funder = False

    for clause, is_struct in clauses:
        if f_pats["no_funding_patterns"].search(clause) and not (
            f_pats["industry_sponsors"].search(clause) or f_pats["public_academic_keywords"].search(clause)
        ):
            continue

        ind_sponsor = _has_unnegated_left(clause, f_pats["industry_sponsors"], window=40)
        ind_phrase = _has_unnegated_left(clause, f_pats["industry_phrases"], window=40)
        pub_kw = bool(f_pats["public_academic_keywords"].search(clause))

        if ind_sponsor or ind_phrase:
            has_industry = True
        if pub_kw and not ind_sponsor:
            has_public = True
        if not (ind_sponsor or ind_phrase or pub_kw):
            if is_struct or (len(clause) <= 120 and not BOILERPLATE_NON_FUNDING_RE.search(clause)):
                has_other_funder = True

    if has_industry and has_public:
        category = "Mixed_Public_Industry"
    elif has_industry:
        category = "Industry_Commercial"
    elif has_public or has_other_funder:
        category = "Public_Academic_NonProfit"
    else:
        category = "None_Declared_or_Missing"

    is_industry = category in {"Industry_Commercial", "Mixed_Public_Industry"}
    has_reported = category != "None_Declared_or_Missing"
    return category, is_industry, has_reported


def _classify_coi(
    coi_statement: str | None,
    f_pats: dict[str, re.Pattern[str]],
) -> tuple[str, bool, bool]:
    # Normalize Turkish dotless/dotted I characters (e.g. "Conflıcts of interest")
    # before regex matching so PubMed encoding quirks do not bypass CoI negations.
    normalized = str(coi_statement or "").replace("\u0131", "i").replace("\u0130", "I")
    text = " ".join(normalized.split()).strip()
    if not text:
        return "Not_Available", False, False

    sentences = [s.strip() for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]
    has_positive = False
    has_negative = False

    for sent in sentences:
        sent_neg = bool(f_pats["coi_negative_patterns"].search(sent))
        sponsor_hit = _has_unnegated_left(sent, f_pats["industry_sponsors"], window=45)
        pos_hit = _has_unnegated_left(sent, f_pats["coi_positive_patterns"], window=45)

        if sponsor_hit or (pos_hit and not sent_neg):
            has_positive = True
        elif sent_neg:
            has_negative = True

    if has_positive:
        return "Industry_or_Financial_COI", True, True
    if has_negative:
        return "Declared_No_COI", True, False
    return "Other_Declared_COI", True, False


def _extract_trial_registries(
    existing_ids: list[str],
    abstract: str,
    funding_texts: list[str],
    reg_pat: re.Pattern[str],
) -> list[str]:
    out: list[str] = []
    seen_tokens: set[str] = set()

    def _add(raw_val: str) -> None:
        m = REGISTRY_TOKEN_RE.search(raw_val)
        token_key = (m.group(1) if m else raw_val).upper().replace(" ", "")
        if token_key and token_key not in seen_tokens:
            seen_tokens.add(token_key)
            out.append(m.group(1).upper() if m else raw_val.strip())

    for eid in existing_ids:
        _add(eid)
    haystack = " | ".join([abstract, *funding_texts])
    for match in reg_pat.finditer(haystack):
        _add(match.group(0))
    return out


def classify_themes_and_funding(
    row: dict[str, Any],
    compiled: dict[str, Any],
) -> dict[str, Any]:
    """Compute intervention theme flags, primary theme, funding category, CoI, and trial registries."""
    title = str(row.get("title") or "")
    abstract = str(row.get("abstract") or "")
    author_kw = _as_list(row.get("author_keywords"))
    pubmed_kw = _as_list(row.get("pubmed_keywords"))
    mesh = _as_list(row.get("mesh_terms"))
    pub_types = _as_list(row.get("pubmed_pub_types"))
    funding_texts = _as_list(row.get("funding_texts"))
    pubmed_grants = _as_list(row.get("pubmed_grants"))
    crossref_funders = _as_list(row.get("crossref_funders"))
    openalex_grants = _as_list(row.get("openalex_grants"))
    existing_regs = _as_list(row.get("trial_registry_ids"))

    text_block = " | ".join(p for p in [title, *author_kw, *pubmed_kw, *mesh, abstract] if p)

    t_pats = compiled["themes"]
    theme_counts = {key: sum(1 for _ in t_pats[key].finditer(text_block)) for key in THEME_KEYS}
    theme_flags = {f"theme_{key}": theme_counts[key] > 0 for key in THEME_KEYS}

    best_theme = "Other_General"
    best_cnt = 0
    for key in THEME_KEYS:
        if theme_counts[key] > best_cnt:
            best_cnt = theme_counts[key]
            best_theme = THEME_LABELS[key]

    funding_category, is_industry_funded, has_funding_reported = _classify_funding(
        funding_texts=funding_texts,
        pubmed_grants=pubmed_grants,
        crossref_funders=crossref_funders,
        openalex_grants=openalex_grants,
        pub_types=pub_types,
        f_pats=compiled["funding"],
    )

    coi_raw = row.get("coi_statement")
    coi_str = None if (coi_raw is None or (isinstance(coi_raw, float) and pd.isna(coi_raw))) else str(coi_raw)
    coi_status, has_coi_statement, has_industry_coi = _classify_coi(coi_str, compiled["funding"])

    all_regs = _extract_trial_registries(existing_regs, abstract, funding_texts, compiled["trial_registry"])

    return {
        **theme_flags,
        "primary_theme": best_theme,
        "funding_category": funding_category,
        "is_industry_funded": is_industry_funded,
        "has_funding_reported": has_funding_reported,
        "coi_status": coi_status,
        "has_coi_statement": has_coi_statement,
        "has_industry_coi": has_industry_coi,
        "all_trial_registry_ids": all_regs,
        "has_trial_registry": len(all_regs) > 0,
    }


def apply_themes_and_funding(df: pd.DataFrame, lexicons: dict[str, Any]) -> pd.DataFrame:
    """Apply theme, funding, CoI, and trial registry feature engineering to a DataFrame."""
    compiled = compile_theme_funding_patterns(lexicons)
    rows = [classify_themes_and_funding(rec, compiled) for rec in df.to_dict(orient="records")]
    feat_df = pd.DataFrame(rows, index=df.index)
    out = df.copy()
    for col in feat_df.columns:
        out[col] = feat_df[col]
    return out
