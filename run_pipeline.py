"""Command-line orchestrator for the pediatric DGBI scientometric pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from src.classify.evidence_tier import (
    apply_evidence_classification,
    compute_review_inflation_summary,
)
from src.classify.normalization import (
    assign_temporal_and_collab_features,
    compute_source_within_nci,
)
from src.classify.screening import (
    evaluate_gold_recall,
    export_validation_workbook,
    screen_corpus,
)
from src.classify.themes_funding import apply_themes_and_funding
from src.config_loader import (
    load_dedup_manual_decisions,
    load_gold_recall_set,
    load_lexicons,
    load_queries,
    load_screening_manual_decisions,
    load_study_params,
    validate_all_configs,
)
from src.dedup.deduplicator import deduplicate_records
from src.enrich.openalex_crossref import OpenAlexCrossrefClient, apply_enrichment
from src.enrich.pubmed_client import PubMedEnrichmentClient
from src.ingest.metadata_standardizer import standardize_record
from src.ingest.phase1_audit import record_pilot_hits, verify_raw_exports
from src.ingest.scopus_api import ScopusSearchClient
from src.ingest.scopus_parser import parse_scopus_csv, parse_scopus_jsonl
from src.audit.consistency_audit import run_consistency_audit
from src.ingest.wos_api import WosStarterClient
from src.ingest.wos_parser import parse_wos_jsonl, parse_wos_plain_text
from src.network.burst_detection import detect_top_keyword_bursts
from src.network.collab_networks import run_collaboration_networks
from src.network.journal_ecosystem import analyze_journal_ecosystem
from src.network.leiden_mapping import build_leiden_keyword_network
from src.stats._utils import assert_single_denominator, write_json_strict
from src.stats.citation_models import (
    compute_nonparametric_citation_tests,
    extract_top_cited_tables,
    run_sensitivity_suite,
)
from src.stats.descriptive_trends import (
    compute_pediatric_normalized_trends,
    compute_rome_era_comparison,
    compute_rrr_prevalence_comparison,
)
from src.stats.hypothesis_models import (
    compute_disorder_inclusive_evidence_profile,
    compute_group_summary_and_tests,
    fit_logistic_models,
)
from src.utils.http_client import RateLimitedHttpClient, SqliteResponseCache, load_env_settings
from src.viz.fig1_prisma import render_fig1_prisma
from src.viz.fig2_trends_upset import render_fig2_trends_upset
from src.viz.fig3_rrr_evidence_ror import render_fig3_rrr_evidence_ror
from src.viz.fig4_alluvial_forest import render_fig4_alluvial_forest
from src.viz.fig5_collab_journals import render_fig5_collab_journals
from src.viz.fig6_keywords_burst import render_fig6_keywords_burst

PROJECT_ROOT = Path(__file__).resolve().parent


def _cmd_phase1_check() -> int:
    report = validate_all_configs(PROJECT_ROOT)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["valid"]:
        print("\n[FAIL] Configuration validation errors detected.", file=sys.stderr)
        return 1
    print("\n[PASS] All Phase 1 configurations, regexes, queries, and gold recall set are valid.")
    return 0


def _cmd_phase1_record_pilot(args: argparse.Namespace) -> int:
    block_counts = {
        "block_1_colic_ids": args.b1,
        "block_2_regurgitation": args.b2,
        "block_3_dyschezia": args.b3,
        "block_4_functional_diarrhea": args.b4,
        "block_5_dgbi_umbrella": args.b5,
    }
    payload = record_pilot_hits(
        project_root=PROJECT_ROOT,
        db=args.db,
        block_counts=block_counts,
        final_hits=args.final,
        notes=args.note,
    )
    print(
        f"[OK] Recorded {args.db.upper()} pilot hits -> final={args.final}, "
        f"blocks={payload[f'{args.db.lower()}_pilot_blocks']}"
    )
    return 0


def _cmd_phase1_verify(args: argparse.Namespace) -> int:
    summary = verify_raw_exports(PROJECT_ROOT, update_log=not args.no_write)
    print(
        f"Phase 1 Raw Export Summary: "
        f"{summary['wos_file_count']} WoSCC ({summary['wos_total_records']} records), "
        f"{summary['scopus_file_count']} Scopus ({summary['scopus_total_records']} records)"
    )
    print(f"Same-calendar-day check: {summary['same_calendar_day_check']}")
    print(f"Gate 1 Status: {summary['gate_1_status']}")
    if summary["issues"]:
        print("\nNotes / Issues:")
        for issue in summary["issues"]:
            print(f"  - {issue}")
    return 0


def _cmd_phase1_fetch(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    validation = validate_all_configs(PROJECT_ROOT)
    if not validation["valid"]:
        print(json.dumps(validation, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1

    settings = load_env_settings(PROJECT_ROOT)
    if not settings.wos_api_key or not settings.scopus_api_key:
        print(
            "[FAIL] WOS_API_KEY and SCOPUS_API_KEY must be set in .env before running phase1-fetch.",
            file=sys.stderr,
        )
        return 1

    queries = load_queries(PROJECT_ROOT)
    study_params = load_study_params(PROJECT_ROOT)
    start_year = int(study_params["time_window"]["start_year"])
    end_year = int(study_params["time_window"]["end_year"])

    http_client = RateLimitedHttpClient(
        min_interval_sec=0.25,
        secrets=settings.active_secrets(),
    )
    wos_client = WosStarterClient(
        http_client=http_client,
        api_key=settings.wos_api_key,
        base_url=settings.wos_api_base,
        db=settings.wos_database,
        daily_limit=settings.wos_daily_request_limit,
    )
    scopus_client = ScopusSearchClient(
        http_client=http_client,
        api_key=settings.scopus_api_key,
        endpoint=settings.scopus_search_endpoint,
        inst_token=settings.scopus_inst_token,
        preferred_view=settings.scopus_search_view,
        max_retrievable_per_year=settings.scopus_max_retrievable_per_year,
    )

    wos_blocks, wos_total = wos_client.run_pilot_blocks(queries)
    record_pilot_hits(
        project_root=PROJECT_ROOT,
        db="wos",
        block_counts=wos_blocks,
        final_hits=wos_total,
        notes="Automated WoS Starter API v1 pilot",
    )

    sc_blocks, sc_total = scopus_client.run_pilot_blocks(queries)
    record_pilot_hits(
        project_root=PROJECT_ROOT,
        db="scopus",
        block_counts=sc_blocks,
        final_hits=sc_total,
        notes=f"Automated Scopus Search API pilot (view={scopus_client.effective_view})",
    )

    print(f"WoS Pilot Blocks: {wos_blocks} | API Full Total: {wos_total}")
    print(f"Scopus Pilot Blocks: {sc_blocks} | API Full Total ({scopus_client.effective_view}): {sc_total}")

    if args.pilot_only:
        print("[OK] Pilot-only mode complete; search_execution_log.json updated.")
        return 0

    wos_out = PROJECT_ROOT / "data" / "raw" / "wos" / "wos_api_export.jsonl"
    sc_out = PROJECT_ROOT / "data" / "raw" / "scopus" / "scopus_api_export.jsonl"

    wos_fetch_stats = wos_client.fetch_all_documents(
        query=queries["wos"]["api_full_query"],
        output_jsonl=wos_out,
        page_size=50,
    )
    sc_fetch_stats = scopus_client.fetch_all_documents(
        query=queries["scopus"]["api_full_query"],
        output_jsonl=sc_out,
        page_size=25,
        start_year=start_year,
        end_year=end_year,
    )
    print(f"WoS Fetch Complete: {wos_fetch_stats}")
    print(f"Scopus Fetch Complete: {sc_fetch_stats}")

    summary = verify_raw_exports(PROJECT_ROOT, update_log=True)
    print(
        f"\nPhase 1 Verify -> WoSCC={summary['wos_total_records']} | "
        f"Scopus={summary['scopus_total_records']} | "
        f"Same-Day={summary['same_calendar_day_check']['passed']} | "
        f"Gate 1={summary['gate_1_status']}"
    )
    if summary["gate_1_status"] != "READY":
        print(f"Issues: {summary['issues']}", file=sys.stderr)
        return 1
    return 0


def _load_phase1_records(lexicons: dict) -> tuple[list, list]:
    wos_dir = PROJECT_ROOT / "data" / "raw" / "wos"
    sc_dir = PROJECT_ROOT / "data" / "raw" / "scopus"

    wos_records = []
    wos_txt = sorted(wos_dir.glob("*.txt")) if wos_dir.exists() else []
    wos_jsonl = sorted(wos_dir.glob("*.jsonl")) if wos_dir.exists() else []
    if wos_txt:
        print(f"Loading WoSCC Plain Text full records ({len(wos_txt)} file(s): {[p.name for p in wos_txt]})")
        for p in wos_txt:
            wos_records.extend(parse_wos_plain_text(p))
    elif wos_jsonl:
        print(f"Loading WoSCC API JSONL records ({len(wos_jsonl)} file(s): {[p.name for p in wos_jsonl]})")
        for p in wos_jsonl:
            wos_records.extend(parse_wos_jsonl(p))

    sc_records = []
    sc_csv = sorted(sc_dir.glob("*.csv")) if sc_dir.exists() else []
    sc_jsonl = sorted(sc_dir.glob("*.jsonl")) if sc_dir.exists() else []
    if sc_csv:
        print(f"Loading Scopus CSV full records ({len(sc_csv)} file(s): {[p.name for p in sc_csv]})")
        for p in sc_csv:
            sc_records.extend(parse_scopus_csv(p))
    elif sc_jsonl:
        print(f"Loading Scopus API JSONL records ({len(sc_jsonl)} file(s): {[p.name for p in sc_jsonl]})")
        for p in sc_jsonl:
            sc_records.extend(parse_scopus_jsonl(p))

    return (
        [standardize_record(r, lexicons) for r in wos_records],
        [standardize_record(r, lexicons) for r in sc_records],
    )


def _write_csv_dicts(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        cols = fieldnames or ["empty"]
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _cmd_phase2_run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    validation = validate_all_configs(PROJECT_ROOT)
    if not validation["valid"]:
        print(json.dumps(validation, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1

    study_params = load_study_params(PROJECT_ROOT)
    lexicons = load_lexicons(PROJECT_ROOT)
    queries = load_queries(PROJECT_ROOT)
    gold_rows = load_gold_recall_set(PROJECT_ROOT)
    settings = load_env_settings(PROJECT_ROOT)

    wos_records, sc_records = _load_phase1_records(lexicons)
    if not wos_records or not sc_records:
        print("[FAIL] Raw WoSCC and Scopus records are required in data/raw/ before phase2-run.", file=sys.stderr)
        return 1

    dedup_cfg = study_params["dedup"]
    manual_decisions = load_dedup_manual_decisions(PROJECT_ROOT)
    merged_records, borderline_pairs, dedup_stats = deduplicate_records(
        wos_records=wos_records,
        scopus_records=sc_records,
        fuzzy_auto=int(dedup_cfg["fuzzy_auto_merge_threshold"]),
        fuzzy_min=int(dedup_cfg["fuzzy_manual_review_min"]),
        year_tol=int(dedup_cfg["early_access_year_tolerance"]),
        manual_decisions=manual_decisions,
    )
    borderline_csv = PROJECT_ROOT / "data" / "validation" / "dedup_borderline_review.csv"
    _write_csv_dicts(
        borderline_csv,
        borderline_pairs,
        fieldnames=[
            "similarity_score",
            "existing_id",
            "existing_source",
            "existing_year",
            "existing_doi",
            "existing_title",
            "incoming_source",
            "incoming_uid",
            "incoming_year",
            "incoming_doi",
            "incoming_title",
            "surname_match",
            "year_diff",
            "manual_decision",
        ],
    )
    print(f"Deduplication stats: {dedup_stats}")

    cache = SqliteResponseCache(PROJECT_ROOT / "data" / "raw" / "pubmed_cache" / "enrichment_cache.sqlite")
    pubmed_by_pmid: dict = {}
    pubmed_by_doi: dict = {}
    openalex_by_doi: dict = {}
    crossref_by_doi: dict = {}

    if not args.skip_network:
        pm_interval = 0.12 if settings.ncbi_api_key else 0.40
        pm_http = RateLimitedHttpClient(
            min_interval_sec=pm_interval,
            secrets=settings.active_secrets(),
            cache=cache,
        )
        pm_client = PubMedEnrichmentClient(
            http_client=pm_http,
            email=settings.ncbi_email,
            api_key=settings.ncbi_api_key,
            tool=settings.ncbi_tool,
        )
        oa_http = RateLimitedHttpClient(
            min_interval_sec=0.12,
            secrets=settings.active_secrets(),
            cache=cache,
        )
        oa_cr_client = OpenAlexCrossrefClient(
            http_client=oa_http,
            mailto=settings.ncbi_email,
            tool_name=settings.ncbi_tool,
        )

        all_dois = [r.doi for r in merged_records if r.doi]
        raw_pmids = {r.pmid for r in (*wos_records, *sc_records) if r.pmid}
        known_pmids = [r.pmid for r in merged_records if r.pmid]
        missing_pmid_dois = [r.doi for r in merged_records if r.doi and not r.pmid]

        print(f"Resolving PMIDs via PubMed for {len(missing_pmid_dois)} DOI-only records...")
        resolved_pmids = pm_client.resolve_pmids_from_dois(missing_pmid_dois)
        all_pmids = sorted(raw_pmids | set(known_pmids) | set(resolved_pmids))
        print(f"Fetching PubMed XML for {len(all_pmids)} unique PMIDs...")
        pubmed_by_pmid, pubmed_by_doi = pm_client.fetch_pubmed_metadata(all_pmids)

        mismatched_dois = sorted(
            {
                r.doi
                for r in merged_records
                if r.doi
                and r.doi not in pubmed_by_doi
                and r.pmid
                and r.pmid in pubmed_by_pmid
                and pubmed_by_pmid[r.pmid].get("doi")
                and pubmed_by_pmid[r.pmid].get("doi") != r.doi
            }
        )
        if mismatched_dois:
            print(f"Reconciling {len(mismatched_dois)} DOI-mismatched PMID records via PubMed...")
            extra_pmids = pm_client.resolve_pmids_from_dois(mismatched_dois)
            if extra_pmids:
                extra_by_pmid, extra_by_doi = pm_client.fetch_pubmed_metadata(extra_pmids)
                pubmed_by_pmid.update(extra_by_pmid)
                pubmed_by_doi.update(extra_by_doi)

        print(f"Fetching OpenAlex metadata for {len(all_dois)} unique DOIs...")
        openalex_by_doi = oa_cr_client.fetch_openalex_by_dois(all_dois)

        print(f"Fetching Crossref FundRef metadata for {len(all_dois)} unique DOIs...")
        crossref_by_doi = oa_cr_client.fetch_crossref_by_dois(all_dois)

        start_yr = int(study_params["time_window"]["start_year"])
        end_yr = int(study_params["time_window"]["end_year"])
        print(f"Fetching annual PubMed pediatric denominator ({start_yr}-{end_yr})...")
        baseline_rows = pm_client.fetch_annual_pediatric_baseline(
            start_year=start_yr,
            end_year=end_yr,
            base_query=queries["pubmed"]["baseline_pediatric_query"],
        )
        baseline_csv = PROJECT_ROOT / "data" / "processed" / "pubmed_pediatric_baseline.csv"
        _write_csv_dicts(baseline_csv, baseline_rows)

    enriched_records, coverage_report = apply_enrichment(
        records=merged_records,
        pubmed_by_pmid=pubmed_by_pmid,
        pubmed_by_doi=pubmed_by_doi,
        openalex_by_doi=openalex_by_doi,
        crossref_by_doi=crossref_by_doi,
        lexicons=lexicons,
    )
    coverage_path = PROJECT_ROOT / "outputs" / "reports" / "data_coverage_report.json"
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    coverage_path.write_text(json.dumps(coverage_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    screening_manual = load_screening_manual_decisions(PROJECT_ROOT)
    screened_records, prisma_counts = screen_corpus(
        records=enriched_records,
        lexicons=lexicons,
        study_params=study_params,
        dedup_stats=dedup_stats,
        manual_decisions=screening_manual,
    )

    parquet_path = PROJECT_ROOT / "data" / "processed" / "phase2_screened_corpus.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame([r.model_dump() for r in screened_records])
    df_out.to_parquet(parquet_path, engine="pyarrow", index=False)

    prisma_path = PROJECT_ROOT / "data" / "processed" / "prisma_counts.json"
    prisma_path.write_text(json.dumps(prisma_counts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    gold_report = evaluate_gold_recall(screened_records, gold_rows)
    gold_path = PROJECT_ROOT / "outputs" / "reports" / "gold_recall_report.json"
    gold_path.write_text(json.dumps(gold_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    wave1_locked = PROJECT_ROOT / "data" / "validation" / "validation_wave1_consensus_final.xlsx"
    val_xlsx = (
        PROJECT_ROOT / "data" / "validation" / "validation_stratified_manual_v1_4.xlsx"
        if wave1_locked.exists()
        else PROJECT_ROOT / "data" / "validation" / "validation_stratified_manual.xlsx"
    )
    val_summary = export_validation_workbook(screened_records, study_params, val_xlsx)

    print("\n=== PHASE 2 COMPLETE ===")
    print(f"PRISMA Counts: {json.dumps(prisma_counts, ensure_ascii=False)}")
    print(f"Coverage (%): {json.dumps(coverage_report.get('percentages', {}), ensure_ascii=False)}")
    print(
        f"Gold Recall: raw={gold_report['raw_discovery_found']}/{gold_report['gold_total']} "
        f"({gold_report['raw_discovery_recall_pct']}%), "
        f"post_screening={gold_report['post_screening_included']}/{gold_report['gold_total']} "
        f"({gold_report['post_screening_recall_pct']}%), "
        f"exact_group={gold_report['exact_group_matches']}/{gold_report['post_screening_included']} "
        f"({gold_report['exact_group_concordance_pct']}%)"
    )
    print(f"Validation Workbook: {val_summary}")
    return 0


def _cmd_phase3_run() -> int:
    validation = validate_all_configs(PROJECT_ROOT)
    if not validation["valid"]:
        print(json.dumps(validation, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1

    study_params = load_study_params(PROJECT_ROOT)
    lexicons = load_lexicons(PROJECT_ROOT)

    p2_path = PROJECT_ROOT / "data" / "processed" / "phase2_screened_corpus.parquet"
    if not p2_path.exists():
        print(f"[FAIL] {p2_path} not found. Run phase2-run first.", file=sys.stderr)
        return 1

    raw_df = pd.read_parquet(p2_path)
    df = raw_df[raw_df["included"] == True].copy().reset_index(drop=True)  # noqa: E712

    df = apply_evidence_classification(df, lexicons)
    df = apply_themes_and_funding(df, lexicons)
    df = assign_temporal_and_collab_features(df, study_params)
    df = compute_source_within_nci(df)

    # Gate 3 invariance checks on single fixed denominator N
    n_total = len(df)
    assert n_total == int(df["disorder_group"].value_counts().sum())
    required_non_null = [
        "disorder_group",
        "evidence_tier",
        "funding_category",
        "rome_era",
        "primary_citations",
        "nci",
    ]
    for col in required_non_null:
        if df[col].isna().any():
            raise ValueError(f"Phase 3 integrity failure: null values detected in {col!r}")

    master_path = PROJECT_ROOT / "data" / "processed" / "master_corpus.parquet"
    master_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(master_path, engine="pyarrow", index=False)

    df_2009 = df[df["is_funding_window_2009_plus"]]
    df_2017 = df[df["is_coi_window_2017_plus"]]
    df_rcts = df[df["is_rct"]]

    summary = {
        "gate_3_status": "READY",
        "fixed_denominator_n": n_total,
        "disorder_groups": {str(k): int(v) for k, v in df["disorder_group"].value_counts().items()},
        "rome_eras": {str(k): int(v) for k, v in df["rome_era"].value_counts().items()},
        "evidence_tiers": {str(k): int(v) for k, v in df["evidence_tier"].value_counts().items()},
        "evidence_profile_buckets": {
            str(k): int(v) for k, v in df["evidence_profile_bucket"].value_counts().items()
        },
        "review_inflation": compute_review_inflation_summary(df, study_params["disorder_groups"]),
        "primary_themes": {str(k): int(v) for k, v in df["primary_theme"].value_counts().items()},
        "theme_flags_true": {
            col: int(df[col].sum())
            for col in (
                "theme_biotic_formula",
                "theme_pharma",
                "theme_pathophys_microbiome",
                "theme_epidemiology_psychosocial",
            )
        },
        "funding_category_all": {str(k): int(v) for k, v in df["funding_category"].value_counts().items()},
        "funding_category_2009_plus": {
            str(k): int(v) for k, v in df_2009["funding_category"].value_counts().items()
        },
        "funding_2009_plus_n": int(len(df_2009)),
        "industry_funded_2009_plus_pct": (
            round(100.0 * float(df_2009["is_industry_funded"].sum()) / len(df_2009), 2)
            if len(df_2009)
            else 0.0
        ),
        "coi_2017_plus_n": int(len(df_2017)),
        "coi_status_2017_plus": {str(k): int(v) for k, v in df_2017["coi_status"].value_counts().items()},
        "industry_coi_2017_plus_pct": (
            round(100.0 * float(df_2017["has_industry_coi"].sum()) / len(df_2017), 2)
            if len(df_2017)
            else 0.0
        ),
        "trial_registry": {
            "all_with_registry": int(df["has_trial_registry"].sum()),
            "rct_count": int(len(df_rcts)),
            "rct_with_registry": int(df_rcts["has_trial_registry"].sum()),
            "rct_registry_pct": (
                round(100.0 * float(df_rcts["has_trial_registry"].sum()) / len(df_rcts), 2)
                if len(df_rcts)
                else 0.0
            ),
        },
        "citations_and_nci": {
            "citation_source_counts": {str(k): int(v) for k, v in df["citation_source"].value_counts().items()},
            "mature_window_2006_2024_n": int(df["is_mature_citation_window"].sum()),
            "median_primary_citations": float(df["primary_citations"].median()),
            "median_nci": round(float(df["nci"].median()), 4),
            "mean_nci": round(float(df["nci"].mean()), 4),
            "s3_wos_only_n": int(df["nci_wos_only"].notna().sum()),
            "s3_scopus_only_n": int(df["nci_scopus_only"].notna().sum()),
        },
    }

    summary_path = PROJECT_ROOT / "outputs" / "reports" / "phase3_feature_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== PHASE 3 COMPLETE ===")
    print(f"Master Corpus: {master_path} (N={n_total})")
    print(f"Evidence Tiers: {summary['evidence_tiers']}")
    print(f"Funding (2009+, n={summary['funding_2009_plus_n']}): {summary['funding_category_2009_plus']}")
    print(f"CoI (2017+, n={summary['coi_2017_plus_n']}): {summary['coi_status_2017_plus']}")
    print(f"RCTs with Registry: {summary['trial_registry']}")
    print(f"Citations / NCI: {summary['citations_and_nci']}")
    return 0


def _flatten_nb2_pair(pair: dict, scenario: str) -> list[dict]:
    rows: list[dict] = []
    for stage_key, stage_label in (("model_1_total", "Model_1_Total"), ("model_2_adjusted", "Model_2_Adjusted")):
        fit = pair[stage_key]
        for t in fit["main_terms"]:
            rows.append(
                {
                    "scenario": scenario,
                    "stage": stage_label,
                    "n": fit["n"],
                    "effective_weight_sum": fit["effective_weight_sum"],
                    "estimator": fit["estimator"],
                    "converged": fit["converged"],
                    "alpha": fit["alpha"],
                    "term": t["term"],
                    "coef": t["coef"],
                    "se": t["se"],
                    "irr": t["irr"],
                    "ci_low": t["ci_low"],
                    "ci_high": t["ci_high"],
                    "z": t["z"],
                    "p_value": t["p_value"],
                    "q_value_fdr": t["q_value_fdr"],
                }
            )
    return rows


def _cmd_phase4_run() -> int:
    master_path = PROJECT_ROOT / "data" / "processed" / "master_corpus.parquet"
    baseline_path = PROJECT_ROOT / "data" / "processed" / "pubmed_pediatric_baseline.csv"
    if not master_path.exists():
        print("[FAIL] Missing data/processed/master_corpus.parquet. Run phase3-run first.", file=sys.stderr)
        return 1
    if not baseline_path.exists():
        print("[FAIL] Missing data/processed/pubmed_pediatric_baseline.csv. Run phase2-run first.", file=sys.stderr)
        return 1

    df = pd.read_parquet(master_path)
    n_total = assert_single_denominator(df)
    if df["disorder_group"].isna().any():
        raise ValueError("Phase 4 integrity failure: null values in disorder_group.")

    baseline_df = pd.read_csv(baseline_path)
    study_params = load_study_params(PROJECT_ROOT)
    lexicons = load_lexicons(PROJECT_ROOT)

    reports_dir = PROJECT_ROOT / "outputs" / "reports"
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Alt Grup 4.1: Pediatric-normalized trends, RRR intervals, symmetric Rome III vs IV (+ S5)
    trends_res = compute_pediatric_normalized_trends(df, baseline_df, study_params)
    rrr_res = compute_rrr_prevalence_comparison(df, study_params)
    rome_res = compute_rome_era_comparison(df, study_params)
    trends_payload = {
        "fixed_denominator_n": n_total,
        "pediatric_normalized_trends": trends_res,
        "rrr_prevalence_h1": rrr_res,
        "rome_era_comparison": rome_res,
    }
    write_json_strict(reports_dir / "phase4_trends_rrr_rome.json", trends_payload)
    pd.DataFrame(trends_res["yearly_series"]).to_csv(
        tables_dir / "table_yearly_trends_pediatric_norm.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(rrr_res).to_csv(
        tables_dir / "table_rrr_prevalence_h1.csv", index=False, encoding="utf-8"
    )
    rome_tbl = pd.DataFrame(
        rome_res["primary"]["indicators"] + rome_res["s5_transition_buffer"]["indicators"]
    )
    rome_tbl.to_csv(tables_dir / "table_2_rome_era_comparison.csv", index=False, encoding="utf-8")

    # Alt Grup 4.2: Inclusive evidence profiles, Table 1, 5-group tests, Firth/MLE Logit L1 & L2
    inclusive_prof = compute_disorder_inclusive_evidence_profile(df)
    group_res = compute_group_summary_and_tests(df, study_params)
    logit_res = fit_logistic_models(df)
    hyp_payload = {
        "fixed_denominator_n": n_total,
        "disorder_inclusive_evidence_profile": inclusive_prof,
        "table_1_and_group_tests": group_res,
        "logistic_models": logit_res,
    }
    write_json_strict(reports_dir / "phase4_hypothesis_models.json", hyp_payload)
    pd.DataFrame(group_res["table_1_disorder_summary"]).to_csv(
        tables_dir / "table_1_disorder_summary.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(inclusive_prof).to_csv(
        tables_dir / "table_evidence_profile_inclusive.csv", index=False, encoding="utf-8"
    )

    # Alt Grup 4.3: Nonparametric citations, 2-stage NB2, S1-S5 sensitivity, Table 5
    nonparam_cit = compute_nonparametric_citation_tests(df, study_params)
    sens_res = run_sensitivity_suite(df, study_params)
    top5_res = extract_top_cited_tables(df, top_n=20)
    cit_payload = {
        "fixed_denominator_n": n_total,
        "nonparametric_citation_tests": nonparam_cit,
        "nb2_and_sensitivity_suite": sens_res,
        "table_5_top_cited_nci": top5_res,
    }
    write_json_strict(reports_dir / "phase4_citation_models.json", cit_payload)

    # Table 3: Unified regression summary (L1, L2, Primary NB2 Model 1 & Model 2)
    t3_rows: list[dict] = []
    for l_key, l_block in (
        ("L1_is_review", logit_res["model_l1_is_review"]["primary_symmetric"]),
        ("L2_biotic_formula", logit_res["model_l2_biotic_formula"]["primary_symmetric"]),
    ):
        for t in l_block["terms"]:
            t3_rows.append(
                {
                    "model_family": "Logistic_OR",
                    "model_label": l_key,
                    "outcome": l_block["outcome"],
                    "estimator": l_block["method"],
                    "n": l_block["n"],
                    "term": t["term"],
                    "coef": t["coef"],
                    "se": t["se"],
                    "effect_measure": "OR",
                    "effect_estimate": t["odds_ratio"],
                    "ci_low": t["ci_low"],
                    "ci_high": t["ci_high"],
                    "z": t["z"],
                    "p_value": t["p_value"],
                    "q_value_fdr": t["q_value_fdr"],
                }
            )
    prim_nb2 = sens_res["primary_mature_2006_2024"]
    for st_key, st_label in (("model_1_total", "NB2_Model1_Total"), ("model_2_adjusted", "NB2_Model2_Adjusted")):
        fit = prim_nb2[st_key]
        for t in fit["main_terms"]:
            t3_rows.append(
                {
                    "model_family": "NB2_IRR",
                    "model_label": st_label,
                    "outcome": "primary_citations",
                    "estimator": fit["estimator"],
                    "n": fit["n"],
                    "term": t["term"],
                    "coef": t["coef"],
                    "se": t["se"],
                    "effect_measure": "IRR",
                    "effect_estimate": t["irr"],
                    "ci_low": t["ci_low"],
                    "ci_high": t["ci_high"],
                    "z": t["z"],
                    "p_value": t["p_value"],
                    "q_value_fdr": t["q_value_fdr"],
                }
            )
    pd.DataFrame(t3_rows).to_csv(tables_dir / "table_3_regression_models.csv", index=False, encoding="utf-8")

    # Table S5 Sensitivity NB2 CSV
    s5_rows = (
        _flatten_nb2_pair(sens_res["primary_mature_2006_2024"], "Primary_2006_2024")
        + _flatten_nb2_pair(sens_res["s1_time_windows"]["window_2006_2025"], "S1_Complete_2006_2025")
        + _flatten_nb2_pair(sens_res["s1_time_windows"]["window_2006_2026"], "S1_Full_2006_2026")
        + _flatten_nb2_pair(sens_res["s2_excluding_guidelines"], "S2_Excl_Guidelines")
        + _flatten_nb2_pair(sens_res["s3_risk_a_single_db"]["wos_only_nb2"], "S3_RiskA_WoS_Only")
        + _flatten_nb2_pair(sens_res["s3_risk_a_single_db"]["scopus_only_nb2"], "S3_RiskA_Scopus_Only")
        + _flatten_nb2_pair(sens_res["s4_fractional_weighting"]["fractional_nb2_clustered"], "S4_Fractional_Weighted")
        + _flatten_nb2_pair(sens_res["s5_coi_2017_2024"], "S5_CoI_2017_2024")
        + _flatten_nb2_pair(sens_res["s6_funding_3level_2009_2024"], "S6_Funding3Level_2009_2024")
        + _flatten_nb2_pair(sens_res["s7_journal_clustered_se"], "S7_Journal_Clustered_SE")
        + _flatten_nb2_pair(sens_res["s8_bradford_zone_adjusted"], "S8_Bradford_Zone_2006_2024")
    )
    pd.DataFrame(s5_rows).to_csv(tables_dir / "table_s5_sensitivity_suite.csv", index=False, encoding="utf-8")

    t5_combined = [
        {"panel": "Panel_A_Guideline_Consensus", **r} for r in top5_res["panel_a_guideline_consensus"]
    ] + [
        {"panel": "Panel_B_Primary_and_SR_Meta_Top20", **r}
        for r in top5_res["panel_b_primary_and_sr_meta_top20"]
    ]
    pd.DataFrame(t5_combined).to_csv(tables_dir / "table_5_top_cited_nci.csv", index=False, encoding="utf-8")

    # Alt Grup 4.4: Single-denominator networks (Collab, Journal Ecosystem, Leiden Keywords, Burst)
    seed = int(study_params.get("random_seed", 42))
    collab_res = run_collaboration_networks(df, seed=seed)
    journal_res = analyze_journal_ecosystem(df, study_params)
    leiden_res = build_leiden_keyword_network(df, lexicons, min_freq=5, min_edge_weight=2, seed=seed)
    burst_res = detect_top_keyword_bursts(df, lexicons, min_freq=5, top_n=20)

    collab_res["country"]["top_df"].to_csv(tables_dir / "table_collab_countries_top25.csv", index=False, encoding="utf-8")
    collab_res["institution"]["top_df"].to_csv(tables_dir / "table_collab_institutions_top25.csv", index=False, encoding="utf-8")
    collab_res["author"]["top_df"].to_csv(tables_dir / "table_collab_authors_top25.csv", index=False, encoding="utf-8")
    collab_res["country"]["edges_df"].to_csv(tables_dir / "network_country_edges.csv", index=False, encoding="utf-8")
    collab_res["institution"]["edges_df"].to_csv(tables_dir / "network_institution_edges.csv", index=False, encoding="utf-8")
    collab_res["author"]["edges_df"].to_csv(tables_dir / "network_author_edges.csv", index=False, encoding="utf-8")

    journal_res["top_15_df"].to_csv(tables_dir / "table_4_journal_ecosystem_top15.csv", index=False, encoding="utf-8")
    journal_res["specialty_bridge_df"].to_csv(tables_dir / "table_journal_specialty_bridge.csv", index=False, encoding="utf-8")
    journal_res["bradford_df"].to_csv(tables_dir / "table_bradford_zones.csv", index=False, encoding="utf-8")

    leiden_res["nodes_df"].to_csv(tables_dir / "network_keyword_nodes.csv", index=False, encoding="utf-8")
    leiden_res["edges_df"].to_csv(tables_dir / "network_keyword_edges.csv", index=False, encoding="utf-8")
    burst_res["top_bursts_df"].to_csv(tables_dir / "table_keyword_bursts_top20.csv", index=False, encoding="utf-8")

    net_summary = {
        "fixed_denominator_n": n_total,
        "collaboration": {
            "country": collab_res["country"]["summary"],
            "institution": collab_res["institution"]["summary"],
            "author": collab_res["author"]["summary"],
        },
        "journal_ecosystem": {
            "unique_canonical_journals": journal_res["unique_canonical_journals"],
            "bradford_target_per_zone": journal_res["bradford_target_per_zone"],
            "bradford_multipliers": journal_res["bradford_multipliers"],
            "bradford_zones": journal_res["bradford_zones"],
            "specialty_bridge_omnibus_test": journal_res["specialty_bridge_omnibus_test"],
            "specialty_bridge": journal_res["specialty_bridge"],
            "top_15_journals": journal_res["top_15_journals"],
        },
        "leiden_keywords": leiden_res["summary"],
        "keyword_bursts": {
            k: v for k, v in burst_res.items() if k != "top_bursts_df"
        },
    }
    write_json_strict(reports_dir / "phase4_networks_summary.json", net_summary)

    # Gate 4 master summary & invariant checks
    all_converged = all(
        [
            logit_res["model_l1_is_review"]["primary_symmetric"]["converged"],
            logit_res["model_l2_biotic_formula"]["primary_symmetric"]["converged"],
            prim_nb2["model_1_total"]["converged"],
            prim_nb2["model_2_adjusted"]["converged"],
            sens_res["s3_risk_a_single_db"]["wos_only_nb2"]["model_2_adjusted"]["converged"],
            sens_res["s3_risk_a_single_db"]["scopus_only_nb2"]["model_2_adjusted"]["converged"],
            sens_res["s4_fractional_weighting"]["fractional_nb2_clustered"]["model_2_adjusted"]["converged"],
            sens_res["s7_journal_clustered_se"]["model_2_adjusted"]["converged"],
            sens_res["s8_bradford_zone_adjusted"]["model_2_adjusted"]["converged"],
        ]
    )
    gate_status = "READY" if all_converged else "ACTION_REQUIRED"
    master_summary = {
        "gate_4_status": gate_status,
        "fixed_denominator_n": n_total,
        "invariants": {
            "yearly_dgbi_sum": int(sum(r["dgbi_n"] for r in trends_res["yearly_series"])),
            "bradford_articles_sum": int(sum(z["articles_n"] for z in journal_res["bradford_zones"])),
            "s4_fractional_weight_sum_full": sens_res["s4_fractional_weighting"]["fractional_weight_sum_full"],
            "s4_fractional_weight_sum_mature": sens_res["s4_fractional_weighting"]["fractional_weight_sum_mature"],
            "all_core_models_converged": all_converged,
        },
        "headline_results": {
            "pediatric_normalized_trend_2006_2025": trends_res["overall_trend"],
            "rome_v_transition_2026": trends_res["rome_v_transition_2026"],
            "rrr_prevalence_h1": rrr_res,
            "rome_iii_vs_iv_disorder_omnibus": rome_res["primary"]["disorder_distribution_omnibus_5x2"],
            "review_omnibus_5_group": group_res["hypothesis_tests_5_group"]["is_review_all"]["omnibus_5_group_test"],
            "biotic_omnibus_5_group": group_res["hypothesis_tests_5_group"]["theme_biotic_formula"]["omnibus_5_group_test"],
            "industry_funding_2009_omnibus": group_res["hypothesis_tests_5_group"]["is_industry_funded_2009_plus"]["omnibus_5_group_test"],
            "model_l1_method": logit_res["model_l1_is_review"]["primary_symmetric"]["method"],
            "model_l2_method": logit_res["model_l2_biotic_formula"]["primary_symmetric"]["method"],
            "overdispersion_diag": sens_res["overdispersion_and_zinb_diagnostics"],
            "nb2_primary_model1_terms": prim_nb2["model_1_total"]["main_terms"],
            "nb2_primary_model2_terms": prim_nb2["model_2_adjusted"]["main_terms"],
            "networks": {
                "countries": collab_res["country"]["summary"]["unique_nodes"],
                "institutions": collab_res["institution"]["summary"]["unique_nodes"],
                "authors": collab_res["author"]["summary"]["unique_nodes"],
                "journals": journal_res["unique_canonical_journals"],
                "keyword_nodes": leiden_res["summary"]["network_nodes_n"],
                "keyword_clusters": leiden_res["summary"]["leiden_clusters_n"],
                "top_bursts_count": len(burst_res["top_bursts"]),
            },
        },
    }
    write_json_strict(reports_dir / "phase4_master_summary.json", master_summary)

    ov = trends_res["overall_trend"]
    print("\n=== PHASE 4 COMPLETE ===")
    print(f"Gate 4 Status: {gate_status} (Fixed Denominator N={n_total})")
    print(
        f"Pediatric-Normalized Trend (2006-2025): model={ov['primary_model']}, "
        f"ARR={ov['primary_arr']} ({ov['primary_arr_ci_low']}-{ov['primary_arr_ci_high']}), "
        f"APC={ov['primary_apc_pct']}%, p={ov['primary_p_value']:.4g}"
    )
    print(
        f"Models Converged: {all_converged} | L1={logit_res['model_l1_is_review']['primary_symmetric']['method']} | "
        f"L2={logit_res['model_l2_biotic_formula']['primary_symmetric']['method']}"
    )
    print(
        f"Networks (N={n_total}): {collab_res['country']['summary']['unique_nodes']} countries, "
        f"{collab_res['institution']['summary']['unique_nodes']} institutions, "
        f"{collab_res['author']['summary']['unique_nodes']} authors, "
        f"{journal_res['unique_canonical_journals']} journals, "
        f"{leiden_res['summary']['network_nodes_n']} keyword nodes "
        f"({leiden_res['summary']['leiden_clusters_n']} Leiden clusters), "
        f"{len(burst_res['top_bursts'])} top bursts."
    )
    return 0


def _cmd_phase5_run() -> int:
    summary_path = PROJECT_ROOT / "outputs" / "reports" / "phase4_master_summary.json"
    if not summary_path.exists():
        print("[FAIL] Missing phase4_master_summary.json. Run phase4-run first.", file=sys.stderr)
        return 1

    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    fig_results = [
        render_fig1_prisma(PROJECT_ROOT, figures_dir),
        render_fig2_trends_upset(PROJECT_ROOT, figures_dir),
        render_fig3_rrr_evidence_ror(PROJECT_ROOT, figures_dir),
        render_fig4_alluvial_forest(PROJECT_ROOT, figures_dir),
        render_fig5_collab_journals(PROJECT_ROOT, figures_dir),
        render_fig6_keywords_burst(PROJECT_ROOT, figures_dir),
    ]
    audit_report = run_consistency_audit(PROJECT_ROOT, check_figures=True)

    print("\n=== PHASE 5 COMPLETE ===")
    print(f"Gate 5 Status: {audit_report['gate_5_status']} (Fixed Denominator N={audit_report['fixed_denominator_n']})")
    print(f"Figures Rendered: {len(fig_results)} stems x 4 formats (PDF/SVG/600-DPI PNG/600-DPI TIFF)")
    print(f"Online Resources Workbook: {audit_report['online_resources_xlsx']}")
    print(f"Open Science Public CSV: {audit_report['open_science_csv']}")
    if audit_report["errors"]:
        print(f"Audit Errors: {audit_report['errors']}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser."""
    parser = argparse.ArgumentParser(description="Pediatric DGBI Scientometric Pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("phase1-check", help="Validate YAML configs, regex lexicons, queries, and gold set")

    pilot_parser = subparsers.add_parser(
        "phase1-record-pilot",
        help="Record WoSCC or Scopus pilot block hit counts to search_execution_log.json",
    )
    pilot_parser.add_argument("--db", required=True, choices=["wos", "scopus"], help="Database name")
    pilot_parser.add_argument("--b1", type=int, required=True, help="Block 1 (Colic/IDS) hit count")
    pilot_parser.add_argument("--b2", type=int, required=True, help="Block 2 (Regurgitation) hit count")
    pilot_parser.add_argument("--b3", type=int, required=True, help="Block 3 (Dyschezia) hit count")
    pilot_parser.add_argument("--b4", type=int, required=True, help="Block 4 (Func Diarrhea) hit count")
    pilot_parser.add_argument("--b5", type=int, required=True, help="Block 5 (DGBI Umbrella) hit count")
    pilot_parser.add_argument("--final", type=int, required=True, help="Full filtered query hit count")
    pilot_parser.add_argument("--note", type=str, default=None, help="Optional pilot note")

    verify_parser = subparsers.add_parser(
        "phase1-verify",
        help="Audit raw WoSCC and Scopus exports and evaluate Quality Gate 1",
    )
    verify_parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run inspection without modifying data/raw/search_execution_log.json",
    )

    fetch_parser = subparsers.add_parser(
        "phase1-fetch",
        help="Run automated WoSCC + Scopus API pilot counts and full same-day export",
    )
    fetch_parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="Only query pilot block counts without downloading full records",
    )

    p2_parser = subparsers.add_parser(
        "phase2-run",
        help="Run lossless 3-tier deduplication, triple enrichment, screening, recall, and validation export",
    )
    p2_parser.add_argument(
        "--skip-network",
        action="store_true",
        help="Skip live PubMed/OpenAlex/Crossref calls (offline testing)",
    )
    subparsers.add_parser(
        "phase3-run",
        help="Engineer evidence tiers, ROR, themes, funding/CoI, and source-within NCI into master_corpus.parquet",
    )
    subparsers.add_parser(
        "phase4-run",
        help="Run Phase 4 statistical models (trends, RRR, Logit/Firth, 2-stage NB2, S1-S5) and networks on N_final",
    )
    subparsers.add_parser(
        "phase5-run",
        help="Render publication figures (PDF/SVG/PNG/TIFF), S1-S6 Excel workbook, Open Science CSV, and Gate 5 consistency audit",
    )
    subparsers.add_parser(
        "export-submission-v3",
        help="Build local manuscript submission package from verified pipeline outputs (requires local manuscript templates)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "phase1-check":
        return _cmd_phase1_check()
    if args.command == "phase1-record-pilot":
        return _cmd_phase1_record_pilot(args)
    if args.command == "phase1-verify":
        return _cmd_phase1_verify(args)
    if args.command == "phase1-fetch":
        return _cmd_phase1_fetch(args)
    if args.command == "phase2-run":
        return _cmd_phase2_run(args)
    if args.command == "phase3-run":
        return _cmd_phase3_run()
    if args.command == "phase4-run":
        return _cmd_phase4_run()
    if args.command == "phase5-run":
        return _cmd_phase5_run()
    if args.command == "export-submission-v3":
        try:
            from src.audit.build_submission_v3 import build_submission_v3
        except ImportError as exc:
            print(
                f"Local manuscript submission builder is not included in the public release ({exc}).",
                file=sys.stderr,
            )
            return 1
        res = build_submission_v3(PROJECT_ROOT)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
