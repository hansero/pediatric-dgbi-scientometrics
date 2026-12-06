"""Rule-based screening, PRISMA-S counts, Gold Recall evaluation, and manual validation export."""

from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Font

from src.classify.disorders import (
    EARLY_LIFE_TITLE_RE,
    NEGATION_CONTEXT_RE,
    classify_disorders_focus_rule,
    compile_context_rules,
    compile_contextual_patterns,
    compile_disorder_patterns,
    has_unnegated_match,
)
from src.models import MergedRecord, normalize_doi, normalize_pmid

ABSTRACT_SCOPED_CATEGORIES = {"cardiac", "urologic_biliary", "veterinary", "adult_pelvic"}
HEADER_ONLY_CATEGORIES = {
    "preterm_nicu",
    "neuro_congenital_surgical",
    "organic_gerd_primary",
    "animal_preclinical",
}
TITLE_ONLY_CATEGORIES = {"infectious_diarrhea"}

EXCLUDED_DOC_TYPE_RE = re.compile(
    r"\b(?:editorial|letter|erratum|correction|note|conference\s+paper|meeting\s+abstract|book\s+chapter|comment|news|short\s+survey)\b",
    re.IGNORECASE,
)

OLDER_CHILD_TITLE_RE = re.compile(
    r"\b(?:adolescen\w*|school[- ]?age\w*|teenager\w*|6\s*[-–]\s*1[5678]\s*years?|8\s*[-–]\s*18\s*years?)\b",
    re.IGNORECASE,
)
IN_VITRO_TITLE_RE = re.compile(r"\bin\s+(?:vitro|silico)\b", re.IGNORECASE)
BENCH_FERMENTATION_RE = re.compile(
    r"\b(?:in\s+vitro\s+fermentation|continuous\s+colonic\s+fermentation)\b",
    re.IGNORECASE,
)
CYRILLIC_BILINGUAL_TITLE_RE = re.compile(r";\s*\[[^\]]*[\u0400-\u04FF][^\]]*\]")

PUBMED_EXCLUDED_PUB_TYPES = {
    "editorial",
    "comment",
    "letter",
    "news",
    "historical article",
    "patient education handout",
    "biography",
    "published erratum",
    "retracted publication",
    "retraction of publication",
    "interview",
    "lecture",
    "congress",
    "book review",
    "newspaper article",
}

PUBMED_PRIMARY_PROTECT_TYPES = {
    "randomized controlled trial",
    "clinical trial",
    "controlled clinical trial",
    "meta-analysis",
    "systematic review",
    "practice guideline",
    "guideline",
    "multicenter study",
    "observational study",
    "comparative study",
}

OPENALEX_EXCLUDED_TYPES = {"editorial", "letter", "erratum", "book-chapter", "conference-paper"}


def compile_exclusion_patterns(lexicons: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    """Compile one combined regex per exclusion category in `lexicons.exclusions`."""
    excl_cfg = lexicons.get("exclusions") or {}
    compiled: dict[str, re.Pattern[str]] = {}
    for category, patterns in excl_cfg.items():
        if not patterns:
            continue
        combined = "|".join(f"(?:{p})" for p in patterns)
        compiled[str(category)] = re.compile(combined, re.IGNORECASE)
    return compiled


def _compile_mesh_organic_patterns(lexicons: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    """Compile MeSH-safe organic/surgical exclusion patterns (excluding G6 differential terms)."""
    excl_cfg = lexicons.get("exclusions") or {}
    out: dict[str, re.Pattern[str]] = {}
    for cat in ("organic_gerd_primary", "neuro_congenital_surgical"):
        pats = [
            p
            for p in (excl_cfg.get(cat) or [])
            if "hirschsprung" not in str(p).lower() and "anorectal" not in str(p).lower()
        ]
        if pats:
            out[cat] = re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)
    return out


def _is_non_english_multidb(rec: MergedRecord) -> bool:
    """Resolve non-English records across WoSCC, PubMed, OpenAlex, and unverified Cyrillic titles."""
    if rec.language and rec.language != "English":
        return True
    if rec.pubmed_language and rec.pubmed_language != "English":
        return True
    if any(pt.lower() == "english abstract" for pt in rec.pubmed_pub_types):
        return True
    if rec.pubmed_language is None and rec.openalex_language and rec.openalex_language != "English":
        return True
    if rec.pubmed_language is None and CYRILLIC_BILINGUAL_TITLE_RE.search(rec.title or ""):
        return True
    return False


def _is_excluded_doc_type(rec: MergedRecord) -> bool:
    for raw_dt in (rec.doc_type, rec.wos_doc_type, rec.scopus_doc_type):
        if raw_dt and EXCLUDED_DOC_TYPE_RE.search(raw_dt):
            return True
    pts_low = {pt.lower() for pt in rec.pubmed_pub_types}
    if "published erratum" in pts_low:
        return True
    has_primary_protect = bool(pts_low & PUBMED_PRIMARY_PROTECT_TYPES)
    if (pts_low & PUBMED_EXCLUDED_PUB_TYPES) and not has_primary_protect:
        return True
    if (rec.openalex_type or "").lower() in OPENALEX_EXCLUDED_TYPES and not has_primary_protect:
        return True
    return False


def screen_corpus(
    records: list[MergedRecord],
    lexicons: dict[str, Any],
    study_params: dict[str, Any],
    dedup_stats: dict[str, int] | None = None,
    manual_decisions: dict[str, Any] | None = None,
) -> tuple[list[MergedRecord], dict[str, Any]]:
    """Apply disorder Focus Rule and strict-priority exclusion screening."""
    start_year = int(study_params["time_window"]["start_year"])
    end_year = int(study_params["time_window"]["end_year"])
    min_abs_mentions = int(study_params["focus_rule"]["min_abstract_mentions"])

    disorder_patterns = compile_disorder_patterns(lexicons)
    contextual_patterns = compile_contextual_patterns(lexicons)
    pediatric_re, umbrella_re = compile_context_rules(lexicons)
    exclusion_patterns = compile_exclusion_patterns(lexicons)
    mesh_organic_patterns = _compile_mesh_organic_patterns(lexicons)

    manual_excl_by_uid: dict[str, str] = {}
    for item in (manual_decisions or {}).get("exclude_records") or []:
        m_reason = str(item.get("reason") or "manual_verified_exclusion").strip()
        for key_field in ("uid", "alt_uid", "doi", "pmid"):
            val = item.get(key_field)
            if val:
                manual_excl_by_uid[str(val).strip().lower()] = m_reason

    screened: list[MergedRecord] = []
    exclusion_counts: Counter[str] = Counter()
    included_group_counts: Counter[str] = Counter()

    for rec in records:
        classified = classify_disorders_focus_rule(
            rec,
            compiled_patterns=disorder_patterns,
            min_abstract_mentions=min_abs_mentions,
            contextual_patterns=contextual_patterns,
            pediatric_context_re=pediatric_re,
            dgbi_umbrella_re=umbrella_re,
        )

        is_retracted_meta = classified.is_retracted or any(
            "retracted" in str(dt).lower()
            for dt in (classified.doc_type, classified.wos_doc_type, classified.scopus_doc_type)
            if dt
        )

        title_text = classified.title or ""
        title_kw_text = " | ".join(
            p
            for p in [title_text, *classified.author_keywords, *classified.pubmed_keywords]
            if p
        )

        rec_id_keys = [
            str(v).strip().lower()
            for v in (classified.wos_uid, classified.scopus_eid, classified.doi, classified.pmid)
            if v
        ]
        manual_reason = next((manual_excl_by_uid[k] for k in rec_id_keys if k in manual_excl_by_uid), None)

        reason: str | None = None
        if is_retracted_meta:
            reason = "retracted_publication"
        elif classified.pub_year is None or not (start_year <= classified.pub_year <= end_year):
            reason = "out_of_year_window"
        elif manual_reason == "non_english_language" or _is_non_english_multidb(classified):
            reason = "non_english_language"
        elif _is_excluded_doc_type(classified):
            reason = "excluded_document_type"
        elif manual_reason is not None:
            reason = manual_reason
        else:
            mesh_text = " | ".join(p for p in classified.mesh_terms if p)
            abs_text = classified.abstract or ""
            title_has_pediatric = bool(pediatric_re.search(title_text)) if pediatric_re else False
            for category, pat in exclusion_patterns.items():
                if category == "adult_non_pediatric":
                    matched_excl = (not title_has_pediatric) and has_unnegated_match(title_text, pat)
                elif category in TITLE_ONLY_CATEGORIES:
                    matched_excl = has_unnegated_match(title_text, pat)
                elif category in HEADER_ONLY_CATEGORIES:
                    matched_excl = has_unnegated_match(title_kw_text, pat)
                    if not matched_excl and category in mesh_organic_patterns:
                        matched_excl = has_unnegated_match(mesh_text, mesh_organic_patterns[category])
                else:
                    matched_excl = (
                        has_unnegated_match(title_kw_text, pat)
                        or has_unnegated_match(mesh_text, pat)
                        or has_unnegated_match(abs_text, pat)
                    )
                if matched_excl:
                    reason = f"exclusion_{category}"
                    break

        if reason is None and "Animals" in classified.mesh_terms and "Humans" not in classified.mesh_terms:
            reason = "exclusion_animal_preclinical"

        if (
            reason is None
            and (
                IN_VITRO_TITLE_RE.search(classified.title or "")
                or BENCH_FERMENTATION_RE.search(classified.title or "")
                or BENCH_FERMENTATION_RE.search(classified.abstract or "")
            )
            and not ({pt.lower() for pt in classified.pubmed_pub_types} & {"randomized controlled trial", "clinical trial"})
        ):
            reason = "exclusion_animal_preclinical"

        if reason is None and classified.disorder_group == "No_Core_Focus":
            reason = "no_core_disorder_focus"

        if reason is None:
            mesh_set = set(classified.mesh_terms)
            has_early_mesh = bool(mesh_set & {"Infant", "Infant, Newborn", "Child, Preschool"})
            has_early_life = has_early_mesh or bool(EARLY_LIFE_TITLE_RE.search(title_kw_text))
            if (("Adolescent" in mesh_set) or OLDER_CHILD_TITLE_RE.search(title_text)) and not has_early_life:
                reason = "exclusion_older_child_category_h"

        included = reason is None
        if included:
            included_group_counts[classified.disorder_group] += 1
        else:
            exclusion_counts[reason] += 1

        screened.append(
            classified.model_copy(
                update={
                    "included": included,
                    "exclusion_reason": reason,
                    "is_retracted": is_retracted_meta,
                }
            )
        )

    prisma_counts = {
        "identification": dedup_stats or {},
        "total_unique_screened": len(screened),
        "total_excluded": sum(exclusion_counts.values()),
        "exclusion_reasons": dict(sorted(exclusion_counts.items())),
        "total_included": sum(included_group_counts.values()),
        "included_by_disorder_group": dict(sorted(included_group_counts.items())),
    }
    return screened, prisma_counts


def evaluate_gold_recall(
    records: list[MergedRecord],
    gold_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Compute pre- and post-screening Relative Recall against `gold_recall_set.csv`."""
    by_doi: dict[str, MergedRecord] = {r.doi: r for r in records if r.doi}
    by_pmid: dict[str, MergedRecord] = {r.pmid: r for r in records if r.pmid}

    details: list[dict[str, Any]] = []
    raw_found = 0
    post_included = 0
    exact_group_matches = 0
    group_hits: Counter[str] = Counter()
    group_totals: Counter[str] = Counter()

    for row in gold_rows:
        g_doi = normalize_doi(row.get("doi"))
        g_pmid = normalize_pmid(row.get("pmid"))
        exp_group = (row.get("expected_group") or "").strip()
        group_totals[exp_group] += 1

        matched = (by_doi.get(g_doi) if g_doi else None) or (by_pmid.get(g_pmid) if g_pmid else None)
        if matched is None:
            details.append(
                {
                    "pmid": g_pmid,
                    "doi": g_doi,
                    "expected_group": exp_group,
                    "title": row.get("title"),
                    "status": "NOT_IN_RAW_DISCOVERY",
                    "assigned_group": None,
                    "exact_group_match": False,
                    "exclusion_reason": None,
                }
            )
            continue

        raw_found += 1
        exact_match = False
        if matched.included:
            post_included += 1
            group_hits[exp_group] += 1
            exact_match = matched.disorder_group == exp_group
            if exact_match:
                exact_group_matches += 1
            status = "INCLUDED"
        else:
            status = "EXCLUDED_IN_SCREENING"

        details.append(
            {
                "pmid": g_pmid,
                "doi": g_doi,
                "expected_group": exp_group,
                "title": row.get("title"),
                "status": status,
                "assigned_group": matched.disorder_group,
                "exact_group_match": exact_match,
                "exclusion_reason": matched.exclusion_reason,
            }
        )

    total_gold = len(gold_rows)
    return {
        "gold_total": total_gold,
        "raw_discovery_found": raw_found,
        "raw_discovery_recall_pct": round(100.0 * raw_found / total_gold, 2) if total_gold else 0.0,
        "post_screening_included": post_included,
        "post_screening_recall_pct": round(100.0 * post_included / total_gold, 2) if total_gold else 0.0,
        "exact_group_matches": exact_group_matches,
        "exact_group_concordance_pct": (
            round(100.0 * exact_group_matches / post_included, 2) if post_included else 0.0
        ),
        "group_recall": {
            grp: {
                "included": group_hits[grp],
                "total": tot,
                "recall_pct": round(100.0 * group_hits[grp] / tot, 2) if tot else 0.0,
            }
            for grp, tot in sorted(group_totals.items())
        },
        "missed_or_excluded": [d for d in details if d["status"] != "INCLUDED"],
        "details": details,
    }


def _auto_fit_worksheet(ws: Any) -> None:
    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 2, 12), 55)


INCLUDED_AUDIT_HEADERS = [
    "master_id",
    "sampling_mode",
    "assigned_disorder_group",
    "overlap_pattern",
    "pub_year",
    "source_origin",
    "doi",
    "pmid",
    "title",
    "abstract",
    "author_keywords",
    "mesh_terms",
    "retest_20pct_flag",
    "reviewer1_relevant (1/0)",
    "reviewer1_correct_group (1/0)",
    "reviewer2_relevant (1/0)",
    "consensus_decision",
    "notes",
]

EXCLUDED_AUDIT_HEADERS = [
    "master_id",
    "auto_exclusion_reason",
    "pub_year",
    "doc_type",
    "source_origin",
    "doi",
    "pmid",
    "title",
    "abstract",
    "reviewer1_false_negative (1=should_include / 0=correctly_excluded)",
    "reviewer2_false_negative",
    "consensus_decision",
    "notes",
]


def _write_validation_sheets(
    output_xlsx: Path,
    sampled_included: list[tuple[str, MergedRecord]],
    retest_indices: set[int],
    sampled_excluded: list[MergedRecord],
    summary_rows: list[list[Any]],
    delta_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Write stratified validation sheets to an Excel workbook cleanly."""
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()

    ws_inc = wb.active
    ws_inc.title = "Included_Audit"
    ws_inc.append(INCLUDED_AUDIT_HEADERS)
    for idx, (mode, rec) in enumerate(sampled_included):
        ws_inc.append(
            [
                rec.master_id,
                mode,
                rec.disorder_group,
                rec.overlap_pattern,
                rec.pub_year,
                rec.source_origin,
                rec.doi or "",
                rec.pmid or "",
                rec.title,
                rec.abstract or "",
                "; ".join(rec.author_keywords),
                "; ".join(rec.mesh_terms),
                idx in retest_indices,
                "",
                "",
                "",
                "",
                "",
            ]
        )
    _auto_fit_worksheet(ws_inc)

    ws_excl = wb.create_sheet("Excluded_Boundary_Audit")
    ws_excl.append(EXCLUDED_AUDIT_HEADERS)
    for rec in sampled_excluded:
        ws_excl.append(
            [
                rec.master_id,
                rec.exclusion_reason or "",
                rec.pub_year,
                rec.doc_type or "",
                rec.source_origin,
                rec.doi or "",
                rec.pmid or "",
                rec.title,
                rec.abstract or "",
                "",
                "",
                "",
                "",
            ]
        )
    _auto_fit_worksheet(ws_excl)

    if delta_rows is not None:
        ws_delta = wb.create_sheet("v1_1_to_v1_2_Delta_Audit")
        delta_headers = [
            "master_id",
            "change_type",
            "v1_1_included",
            "v1_1_group",
            "v1_2_included",
            "v1_2_group",
            "v1_2_exclusion_reason",
            "wave1_r1_score",
            "wave1_r2_score",
            "pub_year",
            "source_origin",
            "pubmed_language",
            "openalex_language",
            "pubmed_pub_types",
            "openalex_type",
            "doi",
            "pmid",
            "title",
            "abstract",
            "reviewer1_confirm_delta (1/0)",
            "reviewer2_confirm_delta (1/0)",
            "notes",
        ]
        ws_delta.append(delta_headers)
        for drow in delta_rows:
            ws_delta.append([drow.get(col, "") for col in delta_headers])
        _auto_fit_worksheet(ws_delta)

    ws_sum = wb.create_sheet("Summary_Instructions")
    ws_sum.append(["Metric / Parameter", "Value"])
    for row in summary_rows:
        ws_sum.append(row)
    _auto_fit_worksheet(ws_sum)

    wb.save(output_xlsx)


def export_validation_workbook(
    records: list[MergedRecord],
    study_params: dict[str, Any],
    output_xlsx: Path,
) -> dict[str, Any]:
    """Create stratified manual audit workbook (100% small groups, 75 each large, 50 excluded)."""
    seed = int(study_params.get("random_seed", 42))
    rng = random.Random(seed)
    val_cfg = study_params["validation"]
    small_groups = set(val_cfg["small_groups_full_audit"])
    large_n = int(val_cfg["large_groups_sample_n"])
    excl_n = int(val_cfg["excluded_boundary_sample_n"])
    retest_frac = float(val_cfg.get("intra_rater_retest_fraction", 0.20))

    included_recs = [r for r in records if r.included]
    excluded_recs = [r for r in records if not r.included]

    by_group: dict[str, list[MergedRecord]] = {}
    for rec in included_recs:
        by_group.setdefault(rec.disorder_group, []).append(rec)

    sampled_included: list[tuple[str, MergedRecord]] = []
    group_sample_counts: dict[str, int] = {}

    for group_name in study_params["disorder_groups"]:
        pool = sorted(by_group.get(group_name, []), key=lambda r: r.master_id)
        if group_name in small_groups or len(pool) <= large_n:
            chosen = pool
            mode = "FULL_100PCT" if group_name in small_groups else "ALL_AVAILABLE"
        else:
            chosen = rng.sample(pool, large_n)
            mode = f"RANDOM_{large_n}"
        group_sample_counts[group_name] = len(chosen)
        for item in chosen:
            sampled_included.append((mode, item))

    retest_count = max(1, round(len(sampled_included) * retest_frac)) if sampled_included else 0
    retest_indices = set(rng.sample(range(len(sampled_included)), min(retest_count, len(sampled_included))))

    sorted_excl = sorted(excluded_recs, key=lambda r: r.master_id)
    boundary_pool = [
        r for r in sorted_excl if r.exclusion_reason not in {"out_of_year_window", "non_english_language"}
    ]
    if len(boundary_pool) >= excl_n:
        sampled_excluded = rng.sample(boundary_pool, excl_n)
    else:
        sampled_excluded = rng.sample(sorted_excl, min(excl_n, len(sorted_excl)))

    summary_rows = [
        ["Random Seed", seed],
        ["Total Included Sampled", len(sampled_included)],
        ["Intra-rater 20% Retest Count", len(retest_indices)],
        ["Excluded Boundary Sampled", len(sampled_excluded)],
        ["Target Group Precision", f">= {val_cfg['target_precision']:.0%}"],
        ["Max False Negative Rate", f"<= {val_cfg['max_false_negative_rate']:.0%}"],
        *[[f"Sample Count: {grp}", cnt] for grp, cnt in group_sample_counts.items()],
    ]
    _write_validation_sheets(
        output_xlsx=output_xlsx,
        sampled_included=sampled_included,
        retest_indices=retest_indices,
        sampled_excluded=sampled_excluded,
        summary_rows=summary_rows,
    )

    return {
        "output_path": str(output_xlsx),
        "total_included_sampled": len(sampled_included),
        "retest_20pct_count": len(retest_indices),
        "excluded_boundary_sampled": len(sampled_excluded),
        "group_sample_counts": group_sample_counts,
    }
