"""Phase 4 Alt Grup 4.4.2: Journal canonicalization, Bradford zones, and specialty bridge (N=754)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.stats._utils import assert_single_denominator, monte_carlo_chi2_test

LOWER_WORDS = {"of", "and", "in", "for", "the", "on", "to", "with", "at", "by", "from", "an", "a"}
ACRONYMS = {
    "bmc": "BMC",
    "bmj": "BMJ",
    "jama": "JAMA",
    "plos": "PLoS",
    "mcn": "MCN",
    "jpgn": "JPGN",
    "pghn": "PGHN",
    "uk": "UK",
    "us": "US",
    "usa": "USA",
    "naspghan": "NASPGHAN",
    "espghan": "ESPGHAN",
    "j": "J",
}

EXACT_JOURNAL_ALIASES = {
    "acta paediatrica, international journal of paediatrics": "Acta Paediatrica",
    "acta paediatrica international journal of paediatrics": "Acta Paediatrica",
    "acta paediatrica": "Acta Paediatrica",
    "journal of pediatric nursing-nursing care of children and families": "Journal of Pediatric Nursing",
    "international journal of pediatrics-mashhad": "International Journal of Pediatrics (Mashhad)",
    "cochrane database of systematic reviews": "Cochrane Database of Systematic Reviews",
    "journal of pediatric gastroenterology and nutrition": "Journal of Pediatric Gastroenterology and Nutrition",
    "pediatric gastroenterology, hepatology and nutrition": "Pediatric Gastroenterology, Hepatology and Nutrition",
}

PED_GI_RE = re.compile(
    r"(?=.*\b(?:pediat|paediat|child))(?=.*\b(?:gastro|hepatol|nutri))",
    re.IGNORECASE,
)
ADULT_GI_RE = re.compile(
    r"\b(?:gastroenterol|neurogastro|hepatol|gut|digestive|alimentary|motility|coloproctol|bowel|helicobacter)\b",
    re.IGNORECASE,
)
NUTRI_MICRO_RE = re.compile(
    r"\b(?:nutri\w*|microb\w*|probiot\w*|dietet\w*|lactat\w*|breastfeed\w*|food\w*|microbiome\w*)\b",
    re.IGNORECASE,
)
NURS_CAM_RE = re.compile(
    r"\b(?:nurs\w*|acupunct\w*|chiropract\w*|complement\w*|alternat\w*|osteopath\w*|caring|midwif\w*|manual\s+therap\w*|homeopath\w*|herbal\w*|integrative\s+med\w*|manipulative|phytother\w*|ethnopharmacol\w*|traditional\s+medicine|chinese\s+med\w*)\b",
    re.IGNORECASE,
)
GEN_PED_RE = re.compile(
    r"\b(?:pediat\w*|paediat\w*|neonat\w*|child\w*|infant\w*|perinat\w*|adolesc\w*)\b|archives\s+of\s+disease\s+in\s+childhood",
    re.IGNORECASE,
)


def _smart_title_case(text: str) -> str:
    tokens = text.split()
    out: list[str] = []
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low in ACRONYMS:
            out.append(ACRONYMS[low])
        elif i > 0 and low in LOWER_WORDS:
            out.append(low)
        else:
            out.append(low.capitalize() if not any(c.isdigit() for c in low) else tok)
    return " ".join(out)


def normalize_journal_name(raw: str | None) -> str:
    """Canonicalize journal titles across WoSCC uppercase and Scopus title/suffix variations."""
    if not raw:
        return "Unknown Journal"
    cleaned = " ".join(str(raw).split()).strip()
    if not cleaned:
        return "Unknown Journal"

    cleaned = re.sub(r"\s*&\s*", " and ", cleaned)
    # Remove duplicate parenthetical repeat e.g. 'Paediatrica Indonesiana(Paediatrica Indonesiana)'
    cleaned = re.sub(r"(.+?)\s*\(\s*\1\s*\)\s*$", r"\1", cleaned, flags=re.IGNORECASE)
    # Strip trailing suffixes
    cleaned = re.sub(r"\s*-\s*basel\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\(\s*(?:united\s+kingdom|online|print)\s*\)\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,")

    low = cleaned.lower()
    if low.startswith("cochrane database of systematic reviews"):
        return "Cochrane Database of Systematic Reviews"
    if low in EXACT_JOURNAL_ALIASES:
        return EXACT_JOURNAL_ALIASES[low]

    if cleaned.isupper():
        return _smart_title_case(low)
    # Harmonize capital 'And' / 'Of' in mixed-case titles while keeping acronyms
    return _smart_title_case(cleaned) if low.replace(",", "") in EXACT_JOURNAL_ALIASES else _smart_title_case(cleaned)


def classify_journal_specialty(canonical_journal: str) -> str:
    """Assign each canonical journal to one of 6 mutually exclusive clinical specialties."""
    j = canonical_journal or ""
    if PED_GI_RE.search(j):
        return "Pediatric_GI_Nutrition"
    if ADULT_GI_RE.search(j):
        return "Adult_GI_Neurogastro"
    if NUTRI_MICRO_RE.search(j):
        return "Nutrition_Microbiome"
    if NURS_CAM_RE.search(j):
        return "Nursing_CAM_Allied"
    if GEN_PED_RE.search(j):
        return "General_Pediatrics"
    return "General_Medicine_Other"


def analyze_journal_ecosystem(df: pd.DataFrame, study_params: dict[str, Any]) -> dict[str, Any]:
    """Compute Bradford zones, 6-specialty disorder bridge, and Top-15 journal metrics (Table 4)."""
    n_total = assert_single_denominator(df)
    groups = list(study_params["disorder_groups"])

    work = df.copy()
    work["journal_canonical"] = work["journal"].map(normalize_journal_name)
    work["journal_specialty"] = work["journal_canonical"].map(classify_journal_specialty)

    # Aggregate per canonical journal for Bradford Law zones
    j_rows: list[dict[str, Any]] = []
    for j_name, gdf in work.groupby("journal_canonical", dropna=False):
        n_art = int(len(gdf))
        g_counts = {g: int((gdf["disorder_group"] == g).sum()) for g in groups}
        n_prim = int(gdf["is_primary_original"].astype(bool).sum())
        n_rev = int(gdf["is_review_all"].astype(bool).sum())
        n_rct = int(gdf["is_rct"].astype(bool).sum())
        j_rows.append(
            {
                "journal": str(j_name),
                "specialty": str(gdf["journal_specialty"].iloc[0]),
                "articles": n_art,
                "pct_of_corpus": round(100.0 * n_art / n_total, 2),
                **g_counts,
                "primary_original_n": n_prim,
                "all_reviews_n": n_rev,
                "rct_n": n_rct,
                "ror": round(n_rev / n_prim, 3) if n_prim > 0 else None,
                "total_citations": int(gdf["primary_citations"].sum()),
                "mean_citations": round(float(gdf["primary_citations"].mean()), 2),
                "median_nci": round(float(gdf["nci"].median()), 4),
            }
        )

    j_df = (
        pd.DataFrame(j_rows)
        .sort_values(["articles", "total_citations", "journal"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    j_df["rank"] = np.arange(1, len(j_df) + 1)

    target = float(n_total) / 3.0
    zones: list[str] = []
    cum = 0
    for art in j_df["articles"].tolist():
        if cum < target:
            zones.append("Zone_1_Core")
        elif cum < 2.0 * target:
            zones.append("Zone_2_Middle")
        else:
            zones.append("Zone_3_Peripheral")
        cum += int(art)
    j_df["bradford_zone"] = zones

    zone_summary: list[dict[str, Any]] = []
    zone_counts: dict[str, int] = {}
    for z_name in ("Zone_1_Core", "Zone_2_Middle", "Zone_3_Peripheral"):
        zdf = j_df[j_df["bradford_zone"] == z_name]
        nj = int(len(zdf))
        na = int(zdf["articles"].sum())
        zone_counts[z_name] = nj
        zone_summary.append(
            {
                "bradford_zone": z_name,
                "journals_n": nj,
                "journals_pct": round(100.0 * nj / max(1, len(j_df)), 2),
                "articles_n": na,
                "articles_pct": round(100.0 * na / n_total, 2),
            }
        )

    bradford_sum_art = sum(z["articles_n"] for z in zone_summary)
    if bradford_sum_art != n_total:
        raise ValueError(f"Bradford zone articles {bradford_sum_art} != fixed denominator {n_total}")

    z1_j = max(1, zone_counts["Zone_1_Core"])
    z2_j = zone_counts["Zone_2_Middle"]
    z3_j = zone_counts["Zone_3_Peripheral"]
    k1 = round(z2_j / z1_j, 3)
    k2 = round(z3_j / max(1, z2_j), 3)

    # Specialty bridge analysis
    spec_order = [
        "General_Pediatrics",
        "Pediatric_GI_Nutrition",
        "Nutrition_Microbiome",
        "Nursing_CAM_Allied",
        "Adult_GI_Neurogastro",
        "General_Medicine_Other",
    ]
    spec_rows: list[dict[str, Any]] = []
    ct_matrix: list[list[int]] = []
    for sp in spec_order:
        sdf = work[work["journal_specialty"] == sp]
        na = int(len(sdf))
        g_counts = {g: int((sdf["disorder_group"] == g).sum()) for g in groups}
        g_pcts = {f"{g}_pct": round(100.0 * g_counts[g] / na, 2) if na else 0.0 for g in groups}
        ct_matrix.append([g_counts[g] for g in groups])

        n_prim = int(sdf["is_primary_original"].astype(bool).sum())
        n_rev = int(sdf["is_review_all"].astype(bool).sum())
        n_rct = int(sdf["is_rct"].astype(bool).sum())
        s_2009 = sdf[sdf["is_funding_window_2009_plus"].astype(bool)]
        ind_pct = round(100.0 * float(s_2009["is_industry_funded"].mean()), 2) if len(s_2009) else 0.0

        spec_rows.append(
            {
                "journal_specialty": sp,
                "unique_journals_n": int(sdf["journal_canonical"].nunique()),
                "articles": na,
                "pct_of_corpus": round(100.0 * na / n_total, 2),
                **g_counts,
                **g_pcts,
                "primary_original_n": n_prim,
                "all_reviews_n": n_rev,
                "ror": round(n_rev / n_prim, 3) if n_prim > 0 else None,
                "rct_n": n_rct,
                "rct_pct": round(100.0 * n_rct / na, 2) if na else 0.0,
                "biotic_formula_pct": round(100.0 * float(sdf["theme_biotic_formula"].mean()), 2) if na else 0.0,
                "industry_funded_2009_pct": ind_pct,
                "median_nci": round(float(sdf["nci"].median()), 4) if na else 0.0,
            }
        )

    bridge_chi2 = monte_carlo_chi2_test(np.asarray(ct_matrix, dtype=int), n_sim=10000, seed=42)

    top15_df = j_df.head(15).copy()
    return {
        "fixed_denominator_n": n_total,
        "unique_canonical_journals": int(len(j_df)),
        "bradford_target_per_zone": round(target, 2),
        "bradford_multipliers": {"k1_z2_over_z1": k1, "k2_z3_over_z2": k2},
        "bradford_zones": zone_summary,
        "specialty_bridge_omnibus_test": bridge_chi2,
        "specialty_bridge": spec_rows,
        "top_15_journals": top15_df.to_dict(orient="records"),
        "top_15_df": top15_df,
        "all_journals_df": j_df,
        "specialty_bridge_df": pd.DataFrame(spec_rows),
        "bradford_df": pd.DataFrame(zone_summary),
    }
