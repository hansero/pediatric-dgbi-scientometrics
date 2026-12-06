"""Evidence hierarchy classification, Guideline flag, and Review Inflation (ROR) metrics."""

from __future__ import annotations

import re
from typing import Any, Literal

import pandas as pd

EVIDENCE_TIERS = (
    "Guideline_Consensus",
    "Systematic_Review_Meta",
    "RCT_Clinical_Trial",
    "Narrative_Review",
    "Prospective_Cohort_CrossSectional",
    "Retrospective_Other_Primary",
)

GUIDELINE_PUBTYPES = {"practice guideline", "guideline", "consensus development conference"}
SR_PUBTYPES = {"systematic review", "meta-analysis", "network meta-analysis", "scoping review"}
RCT_PUBTYPES = {
    "randomized controlled trial",
    "controlled clinical trial",
    "equivalence trial",
}
COHORT_PUBTYPES = {"observational study", "multicenter study"}

GUIDELINE_EVAL_SURVEY_RE = re.compile(
    r"\b(?:adherence\s+to|survey|implementation\s+of|review\s+of\s+(?:reviews\s+and\s+)?guidelines?|awareness\s+of)\b",
    re.IGNORECASE,
)
PROTOCOL_RE = re.compile(r"\bprotocol\b", re.IGNORECASE)
NARRATIVE_TITLE_RE = re.compile(r"\b(?:narrative|literature|clinical|updated)\s+review\b", re.IGNORECASE)
ROME_NEONATE_CONSENSUS_RE = re.compile(
    r"childhood\s+functional\s+gastrointestinal\s+disorders:\s+neonate/toddler",
    re.IGNORECASE,
)
COCHRANE_JOURNAL_RE = re.compile(r"\bcochrane\b", re.IGNORECASE)


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    return [str(val).strip()] if str(val).strip() else []


def normalize_doc_type(
    doc_type: str | None,
    wos_doc_type: str | None = None,
    scopus_doc_type: str | None = None,
) -> Literal["Review", "Article"]:
    """Collapse database document type variants to canonical `Review` vs `Article`."""
    for raw in (doc_type, wos_doc_type, scopus_doc_type):
        if raw and "review" in str(raw).lower():
            return "Review"
    return "Article"


def compile_evidence_patterns(lexicons: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    """Compile regex patterns from `lexicons.evidence_tiers`."""
    ev_cfg = lexicons.get("evidence_tiers") or {}
    compiled: dict[str, re.Pattern[str]] = {}
    for key in (
        "rct_patterns",
        "guideline_consensus_patterns",
        "systematic_review_patterns",
        "prospective_cohort_patterns",
    ):
        pats = ev_cfg.get(key) or []
        if not pats:
            raise ValueError(f"Missing lexicons.evidence_tiers.{key}")
        compiled[key] = re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)
    return compiled


def classify_evidence_tier(
    row: dict[str, Any],
    compiled_patterns: dict[str, re.Pattern[str]],
) -> dict[str, Any]:
    """Classify a single record into the 6-tier evidence hierarchy and review-inflation flags."""
    title = str(row.get("title") or "")
    abstract = str(row.get("abstract") or "")
    author_kw = _as_list(row.get("author_keywords"))
    pubmed_kw = _as_list(row.get("pubmed_keywords"))
    pub_types = _as_list(row.get("pubmed_pub_types"))
    pt_lower = {pt.lower() for pt in pub_types}
    pmid = str(row.get("pmid") or "").strip()
    disorder_group = str(row.get("disorder_group") or "No_Core_Focus")
    journal = str(row.get("journal") or "")
    is_cochrane_journal = bool(COCHRANE_JOURNAL_RE.search(journal))

    doc_type_norm = normalize_doc_type(
        row.get("doc_type"),
        row.get("wos_doc_type"),
        row.get("scopus_doc_type"),
    )
    if is_cochrane_journal:
        doc_type_norm = "Review"
    header_text = " | ".join(p for p in [title, *author_kw, *pubmed_kw] if p)
    full_text = f"{header_text} | {abstract}" if abstract else header_text

    # 1. Guideline / Consensus / Position Paper
    is_eval_of_guideline = bool(GUIDELINE_EVAL_SURVEY_RE.search(title)) or bool(pt_lower & SR_PUBTYPES)
    guideline_hit = (
        bool(pt_lower & GUIDELINE_PUBTYPES)
        or pmid in {"16678565", "27144631"}
        or bool(ROME_NEONATE_CONSENSUS_RE.search(title))
        or (bool(compiled_patterns["guideline_consensus_patterns"].search(header_text)) and not is_eval_of_guideline)
    )

    # 2. Systematic Review / Meta-Analysis
    sr_hit = (
        bool(pt_lower & SR_PUBTYPES)
        or is_cochrane_journal
        or bool(compiled_patterns["systematic_review_patterns"].search(header_text))
        or (doc_type_norm == "Review" and bool(compiled_patterns["systematic_review_patterns"].search(abstract)))
    )

    # 3. RCT / Clinical Trial (guard against trial protocols and Reviews)
    is_protocol = ("clinical trial protocol" in pt_lower) or bool(PROTOCOL_RE.search(title))
    rct_hit = (
        (not guideline_hit)
        and (not sr_hit)
        and (not is_protocol)
        and (
            (bool(pt_lower & RCT_PUBTYPES) and doc_type_norm != "Review" and "review" not in pt_lower)
            or (doc_type_norm == "Article" and bool(compiled_patterns["rct_patterns"].search(full_text)))
        )
    )

    # 4. Narrative Review
    narrative_hit = (
        doc_type_norm == "Review"
        or ("review" in pt_lower)
        or bool(NARRATIVE_TITLE_RE.search(title))
    )

    # 5. Prospective Cohort / Observational / Cross-Sectional
    cohort_hit = (
        bool(pt_lower & COHORT_PUBTYPES)
        or bool(compiled_patterns["prospective_cohort_patterns"].search(full_text))
    )

    if guideline_hit:
        tier = "Guideline_Consensus"
    elif sr_hit:
        tier = "Systematic_Review_Meta"
    elif rct_hit:
        tier = "RCT_Clinical_Trial"
    elif narrative_hit:
        tier = "Narrative_Review"
    elif cohort_hit:
        tier = "Prospective_Cohort_CrossSectional"
    else:
        tier = "Retrospective_Other_Primary"

    is_guideline = tier == "Guideline_Consensus"
    is_rct = tier == "RCT_Clinical_Trial"
    is_review_all = tier in {"Systematic_Review_Meta", "Narrative_Review"}
    is_primary = tier in {
        "RCT_Clinical_Trial",
        "Prospective_Cohort_CrossSectional",
        "Retrospective_Other_Primary",
    }

    is_overlap = disorder_group == "Multi_Disorder_Overlap"
    if is_primary:
        profile_bucket = "Overlap_Primary_Original" if is_overlap else "Single_Primary_Original"
    else:
        profile_bucket = (
            "Umbrella_Overlap_Review_or_Guideline" if is_overlap else "Single_Review_or_Guideline"
        )

    return {
        "doc_type_norm": doc_type_norm,
        "evidence_tier": tier,
        "is_guideline_consensus": is_guideline,
        "is_rct": is_rct,
        "is_review_all": is_review_all,
        "is_primary_original": is_primary,
        "evidence_profile_bucket": profile_bucket,
    }


def apply_evidence_classification(df: pd.DataFrame, lexicons: dict[str, Any]) -> pd.DataFrame:
    """Apply `classify_evidence_tier` across all rows of a corpus DataFrame."""
    compiled = compile_evidence_patterns(lexicons)
    rows = [classify_evidence_tier(rec, compiled) for rec in df.to_dict(orient="records")]
    feat_df = pd.DataFrame(rows, index=df.index)
    out = df.copy()
    for col in feat_df.columns:
        out[col] = feat_df[col]
    return out


def compute_review_inflation_summary(
    df: pd.DataFrame,
    disorder_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Compute per-group ROR, Narrative_ROR, and Review/RCT review-inflation indicators."""
    groups = disorder_groups or [
        "Colic_Only",
        "Regurgitation_Only",
        "Dyschezia_Only",
        "FuncDiarrhea_Only",
        "Multi_Disorder_Overlap",
    ]

    def _calc(sub: pd.DataFrame) -> dict[str, Any]:
        n_tot = int(len(sub))
        n_prim = int(sub["is_primary_original"].sum()) if n_tot else 0
        n_rct = int(sub["is_rct"].sum()) if n_tot else 0
        n_sr = int((sub["evidence_tier"] == "Systematic_Review_Meta").sum()) if n_tot else 0
        n_narr = int((sub["evidence_tier"] == "Narrative_Review").sum()) if n_tot else 0
        n_guide = int(sub["is_guideline_consensus"].sum()) if n_tot else 0
        n_rev = n_sr + n_narr
        return {
            "total": n_tot,
            "primary_original": n_prim,
            "rct": n_rct,
            "systematic_review_meta": n_sr,
            "narrative_review": n_narr,
            "all_reviews": n_rev,
            "guideline_consensus": n_guide,
            "ror": round(n_rev / n_prim, 3) if n_prim > 0 else None,
            "narrative_ror": round(n_narr / n_prim, 3) if n_prim > 0 else None,
            "review_to_rct": round(n_rev / n_rct, 3) if n_rct > 0 else None,
        }

    summary: dict[str, Any] = {grp: _calc(df[df["disorder_group"] == grp]) for grp in groups}
    summary["Overall"] = _calc(df)
    return summary
