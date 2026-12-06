"""Phase 5 single-denominator consistency audit, Online Resources Excel workbook, and Open Science export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config_loader import load_gold_recall_set, load_lexicons
from src.stats._utils import write_json_strict

REQUIRED_FIGURE_STEMS = [
    "fig1_prisma_biblio_flow",
    "fig2_trends_rome_upset",
    "fig3_rrr_evidence_ror",
    "fig4_alluvial_forest",
    "fig_s1_collab_and_journal_bridge",
    "fig_s2_leiden_keywords_and_bursts",
]

OPEN_SCIENCE_COLUMNS = [
    "master_id",
    "doi",
    "pmid",
    "pub_year",
    "source_origin",
    "in_wos",
    "in_scopus",
    "dedup_tier",
    "doc_type_norm",
    "has_colic",
    "has_regurgitation",
    "has_dyschezia",
    "has_func_diarrhea",
    "disorder_group",
    "overlap_pattern",
    "evidence_tier",
    "is_guideline_consensus",
    "is_rct",
    "is_review_all",
    "is_primary_original",
    "evidence_profile_bucket",
    "theme_biotic_formula",
    "theme_pharma",
    "theme_pathophys_microbiome",
    "theme_epidemiology_psychosocial",
    "primary_theme",
    "funding_category",
    "is_industry_funded",
    "has_funding_reported",
    "coi_status",
    "has_coi_statement",
    "has_industry_coi",
    "has_trial_registry",
    "rome_era",
    "is_mature_citation_window",
    "is_transition_buffer_year",
    "is_funding_window_2009_plus",
    "is_coi_window_2017_plus",
    "author_count",
    "country_count",
    "international_collab",
    "is_open_access",
    "citation_source",
    "nci",
    "nci_wos_only",
    "nci_scopus_only",
]


def _write_excel_supplements(project_root: Path, n_master: int) -> Path:
    tables_dir = project_root / "outputs" / "tables"
    reports_dir = project_root / "outputs" / "reports"
    out_xlsx = tables_dir / "Online_Resources_S1_to_S6.xlsx"

    search_log = json.loads((project_root / "data" / "raw" / "search_execution_log.json").read_text(encoding="utf-8"))
    queries_cfg = yaml.safe_load((project_root / "config" / "queries.yaml").read_text(encoding="utf-8"))
    lexicons = load_lexicons(project_root)
    gold_df = load_gold_recall_set(project_root)
    gold_rep = json.loads((reports_dir / "gold_recall_report.json").read_text(encoding="utf-8"))
    net_json = json.loads((reports_dir / "phase4_networks_summary.json").read_text(encoding="utf-8"))

    # Sheet S1: PRISMA-S query blocks, raw export hashes & timing audit
    s1_rows = []
    for db_name, block_key in (("WoSCC", "wos_pilot_blocks"), ("Scopus", "scopus_pilot_blocks")):
        blocks = search_log.get(block_key) or {}
        for bname, bcnt in blocks.items():
            s1_rows.append({"category": "Pilot_Block", "database": db_name, "item": bname, "value": bcnt, "details": ""})
    for db_name, files in (("WoSCC", search_log["raw_files"]["wos"]), ("Scopus", search_log["raw_files"]["scopus"])):
        for fmeta in files:
            s1_rows.append(
                {
                    "category": "Raw_Full_Export",
                    "database": db_name,
                    "item": fmeta["file_name"],
                    "value": fmeta["record_count"],
                    "details": f"sha256={fmeta['sha256']} | utc={fmeta['modified_utc_iso']}",
                }
            )
    for db_k in ("wos", "scopus"):
        q_full = str(queries_cfg[db_k].get("full_query") or queries_cfg[db_k].get("final_query") or "")
        q_api = str(queries_cfg[db_k].get("api_full_query") or "")
        raw_cnt = ((search_log.get("raw_files") or {}).get(db_k) or [{}])[0].get("record_count")
        s1_rows.append(
            {
                "category": "Search_String_Full_Executed",
                "database": db_k.upper(),
                "item": "full_query_complete_untruncated",
                "value": raw_cnt if raw_cnt is not None else search_log.get(f"{db_k}_final_hits"),
                "details": q_full,
            }
        )
        if q_api and q_api != q_full:
            s1_rows.append(
                {
                    "category": "Search_String_API_Pilot",
                    "database": db_k.upper(),
                    "item": "api_full_query_complete_untruncated",
                    "value": search_log.get(f"{db_k}_final_hits"),
                    "details": q_api,
                }
            )
    chk = search_log.get("same_calendar_day_check") or {}
    wos_utc = ((search_log.get("raw_files") or {}).get("wos") or [{}])[0].get("modified_utc_iso", "")
    scopus_utc = ((search_log.get("raw_files") or {}).get("scopus") or [{}])[0].get("modified_utc_iso", "")
    s1_rows.append(
        {
            "category": "Search_Timing_Audit",
            "database": "WoSCC+Scopus",
            "item": "same_calendar_day_utc_window",
            "value": chk.get("span_hours"),
            "details": (
                f"passed={chk.get('passed')} | utc_date={','.join(chk.get('utc_dates') or [])} | "
                f"scopus_utc={scopus_utc} | wos_utc={wos_utc} | note=SHA-256 hashes verify exported raw bibliographic files"
            ),
        }
    )
    wos_ui_cnt = ((search_log.get("raw_files") or {}).get("wos") or [{}])[0].get("record_count")
    wos_api_cnt = search_log.get("wos_final_hits")
    s1_rows.append(
        {
            "category": "UI_vs_API_Audit",
            "database": "WoSCC",
            "item": "ui_export_vs_starter_api",
            "value": f"UI={wos_ui_cnt} vs API={wos_api_cnt}",
            "details": "WoSCC Core Collection UI export vs Starter API v1 pilot; variance reflects live edition/index sync.",
        }
    )
    prisma_path = project_root / "data" / "processed" / "prisma_counts.json"
    if prisma_path.exists():
        prisma_data = json.loads(prisma_path.read_text(encoding="utf-8"))
        for k, v in (prisma_data.get("identification") or {}).items():
            s1_rows.append(
                {
                    "category": "Deduplication_Audit",
                    "database": "WoSCC+Scopus",
                    "item": str(k),
                    "value": v,
                    "details": "Deterministic DOI/PMID/title-author-year deduplication & stub suppression",
                }
            )
    borderline_csv = project_root / "data" / "validation" / "dedup_borderline_review.csv"
    if borderline_csv.exists():
        bdf = pd.read_csv(borderline_csv).fillna("")
        for _, brow in bdf.iterrows():
            s1_rows.append(
                {
                    "category": "Dedup_Borderline_Decision",
                    "database": f"{brow.get('existing_source', '')}->{brow.get('incoming_source', '')}",
                    "item": f"{brow.get('existing_id', '')} vs {brow.get('incoming_uid', '')}",
                    "value": brow.get("manual_decision", ""),
                    "details": (
                        f"sim={brow.get('similarity_score', '')} | "
                        f"years={brow.get('existing_year', '')}/{brow.get('incoming_year', '')} | "
                        f"{str(brow.get('existing_title', ''))[:120]}"
                    ),
                }
            )
    cov_path = reports_dir / "data_coverage_report.json"
    if cov_path.exists():
        cov_data = json.loads(cov_path.read_text(encoding="utf-8"))
        cov_counts = cov_data.get("counts") or {}
        for k, pct in (cov_data.get("percentages") or {}).items():
            s1_rows.append(
                {
                    "category": "Metadata_Coverage",
                    "database": "Enriched_Cohort",
                    "item": str(k),
                    "value": pct,
                    "details": f"count={cov_counts.get(k, '')}",
                }
            )
    master_pq = project_root / "data" / "processed" / "master_corpus.parquet"
    if master_pq.exists():
        mdf = pd.read_parquet(master_pq, columns=["pub_year", "disorder_group"])
        grp_order = [
            ("Colic_Only", "Colic"),
            ("Multi_Disorder_Overlap", "Multi"),
            ("Regurgitation_Only", "Regurg"),
            ("Dyschezia_Only", "Dyschezia"),
            ("FuncDiarrhea_Only", "FuncDiarrhea"),
        ]

        def _grp_breakdown(sub: pd.DataFrame) -> str:
            vc = sub["disorder_group"].value_counts().to_dict()
            return ", ".join(f"{lbl}={int(vc.get(k, 0))}" for k, lbl in grp_order)

        win_specs = [
            ("All_Corpus_2006_2026", mdf, "Full fixed analytic corpus (Fig. 1, Fig. 2A/C, Fig. 3, Table 1 main columns)"),
            ("Complete_Years_2006_2025", mdf[mdf["pub_year"] <= 2025], "Excludes 51 partial-2026 articles (trends, Table 2 Rome III vs IV, L1 review model)"),
            ("Funding_Descriptive_2009_2026", mdf[mdf["pub_year"] >= 2009], "Excludes 57 pre-2009 articles prior to systematic funding indexing (Table 1 Funding 2009+, Fig. 4A)"),
            ("Mature_Citations_2006_2024", mdf[mdf["pub_year"] <= 2024], "Excludes 45 articles from 2025 and 51 from 2026 (Table 1 Mature Citations/NCI, Fig. 4B NB2)"),
            ("Funding_Regression_2009_2025", mdf[(mdf["pub_year"] >= 2009) & (mdf["pub_year"] <= 2025)], "Excludes 57 pre-2009 and 51 partial-2026 articles (H3 L2 biotic/formula logistic regression)"),
            ("CoI_Descriptive_2017_2026", mdf[mdf["pub_year"] >= 2017], "Excludes 286 pre-2017 articles prior to systematic CoI indexing (Table 1 Industry CoI 2017+)"),
            ("Excluded_PreFunding_2006_2008", mdf[mdf["pub_year"] <= 2008], "Pre-funding-indexing window excluded from 2009+ funding summaries and Fig. 4A"),
            ("Excluded_Partial_2026_RomeV", mdf[mdf["pub_year"] == 2026], "Partial 2026 Rome V transition year (through Nov 20, 2026) excluded from complete-year models"),
        ]
        for win_name, sub_df, note in win_specs:
            s1_rows.append(
                {
                    "category": "Analytic_Window_Denominators",
                    "database": "Master_Corpus",
                    "item": win_name,
                    "value": int(len(sub_df)),
                    "details": f"{_grp_breakdown(sub_df)} | {note}",
                }
            )
    s1_df = pd.DataFrame(s1_rows)

    # Sheet S2: H1 Prevalence Benchmarks + Gold-Standard Recall + Rome III vs IV + Extended Table 1 & 5-Group Omnibus Tests
    rome_df = pd.read_csv(tables_dir / "table_2_rome_era_comparison.csv")
    gold_details = pd.DataFrame(gold_rep.get("details") or [])
    s2_parts = [
        rome_df.assign(section="Rome_Era_Comparison"),
        gold_details.assign(section="Gold_Standard_Recall"),
    ]
    rrr_csv = tables_dir / "table_rrr_prevalence_h1.csv"
    if rrr_csv.exists():
        rrr_df = pd.read_csv(rrr_csv)
        s2_parts.insert(0, rrr_df.assign(section="H1_Prevalence_Benchmarks"))
    t1_csv = tables_dir / "table_1_disorder_summary.csv"
    if t1_csv.exists():
        t1_ext_df = pd.read_csv(t1_csv)
        s2_parts.append(t1_ext_df.assign(section="Disorder_Group_Full_Summary_Table1_Ext"))

    hyp_path = reports_dir / "phase4_hypothesis_models.json"
    cit_path = reports_dir / "phase4_citation_models.json"
    omnibus_rows: list[dict[str, Any]] = []
    if hyp_path.exists():
        hyp_data = json.loads(hyp_path.read_text(encoding="utf-8"))
        htests = (hyp_data.get("table_1_and_group_tests") or {}).get("hypothesis_tests_5_group") or {}
        for ind_name, ind_obj in htests.items():
            omn = ind_obj.get("omnibus_5_group_test") or {}
            gcounts = ind_obj.get("group_counts") or {}
            gsummary = "; ".join(
                f"{g}={gv.get('k', 0)}/{gv.get('n', 0)} ({gv.get('pct', 0):.1f}%)"
                for g, gv in gcounts.items()
            )
            omnibus_rows.append(
                {
                    "section": "Five_Group_Omnibus_Tests",
                    "indicator": ind_name,
                    "denominator_n": ind_obj.get("denominator_n"),
                    "test_method": "Monte_Carlo_Chi2" if omn.get("used_monte_carlo") else "Pearson_Chi2",
                    "test_statistic": omn.get("chi2"),
                    "p_value": omn.get("p_value"),
                    "q_value_fdr": omn.get("q_value_fdr"),
                    "group_summary": gsummary,
                }
            )
    if cit_path.exists():
        cit_data = json.loads(cit_path.read_text(encoding="utf-8"))
        m_tests = (cit_data.get("nonparametric_citation_tests") or {}).get("mature_2006_2024") or {}
        for metric_key, metric_lbl in (("primary_citations", "mature_primary_citations"), ("nci", "mature_nci")):
            m_obj = m_tests.get(metric_key) or {}
            if m_obj:
                gsummary = "; ".join(
                    f"{gs.get('disorder_group')}=med {gs.get('median')} (IQR {gs.get('q25')}-{gs.get('q75')}, n={gs.get('n')})"
                    for gs in (m_obj.get("group_stats") or [])
                )
                omnibus_rows.append(
                    {
                        "section": "Five_Group_Omnibus_Tests",
                        "indicator": metric_lbl,
                        "denominator_n": m_obj.get("n"),
                        "test_method": "Kruskal_Wallis",
                        "test_statistic": m_obj.get("kruskal_h"),
                        "p_value": m_obj.get("kruskal_p"),
                        "q_value_fdr": None,
                        "group_summary": gsummary,
                    }
                )
    if omnibus_rows:
        s2_parts.append(pd.DataFrame(omnibus_rows))
    s2_df = pd.concat(s2_parts, ignore_index=True)

    # Sheet S3: Top-25 Countries, Institutions, Authors + Top-15 Journals + Top NCI
    s3_parts = []
    for fname, sec_label in (
        ("table_collab_countries_top25.csv", "Top25_Countries"),
        ("table_collab_institutions_top25.csv", "Top25_Institutions"),
        ("table_collab_authors_top25.csv", "Top25_Authors"),
        ("table_4_journal_ecosystem_top15.csv", "Top15_Journals"),
        ("table_5_top_cited_nci.csv", "Top_Cited_NCI"),
        ("table_keyword_bursts_top20.csv", "Top20_Keyword_Bursts"),
    ):
        part = pd.read_csv(tables_dir / fname)
        part.insert(0, "section", sec_label)
        s3_parts.append(part)
    s3_df = pd.concat(s3_parts, ignore_index=True)

    # Sheet S4: Lexicons & Keyword Check-Tag Filters
    s4_rows = []
    for section_key, section_lbl in (
        ("disorders", "Disorders_Strong"),
        ("disorders_contextual", "Disorders_Contextual"),
        ("context_rules", "Pediatric_and_DGBI_Context"),
    ):
        for gname, gconf in (lexicons.get(section_key) or {}).items():
            if isinstance(gconf, dict):
                for kind, pats in gconf.items():
                    for pat in (pats or []):
                        s4_rows.append({"domain": section_lbl, "group": gname, "rule_type": str(kind), "pattern": str(pat)})
            elif isinstance(gconf, list):
                for pat in gconf:
                    s4_rows.append({"domain": section_lbl, "group": gname, "rule_type": "regex", "pattern": str(pat)})
    for ex_name, ex_conf in (lexicons.get("exclusions") or {}).items():
        if isinstance(ex_conf, dict):
            pats = ex_conf.get("patterns") or []
            scope = ex_conf.get("match_scope", "title_abstract")
        else:
            pats = ex_conf or []
            scope = "title_abstract"
        for pat in pats:
            s4_rows.append({"domain": f"Exclusion ({scope})", "group": ex_name, "rule_type": "regex", "pattern": str(pat)})
    for tname, tpats in (lexicons.get("themes") or {}).items():
        for pat in (tpats or []):
            s4_rows.append({"domain": "Themes", "group": tname, "rule_type": "regex", "pattern": str(pat)})
    for fkey, fpats in (lexicons.get("funding") or {}).items():
        for pat in (fpats or []):
            s4_rows.append({"domain": "Funding_CoI", "group": fkey, "rule_type": "regex", "pattern": str(pat)})
    for ct in (net_json.get("leiden_keywords", {}).get("filtered_check_tags") or []):
        s4_rows.append({"domain": "Network_Preprocessing", "group": "Check_Tags_Removed", "rule_type": "exact_term", "pattern": ct})
    s4_df = pd.DataFrame(s4_rows)

    # Sheet S5: Sensitivity Suite S1-S6 (NB2) + Multivariable Logistic Models L1 & L2
    s5_df = pd.read_csv(tables_dir / "table_s5_sensitivity_suite.csv")
    s5_df["effect_measure"] = "IRR"
    s5_df["effect_estimate"] = s5_df["irr"]
    if hyp_path.exists():
        hyp_data = json.loads(hyp_path.read_text(encoding="utf-8"))
        log_models = hyp_data.get("logistic_models") or {}
        l_scenario_map = {
            ("model_l1_is_review", "primary_symmetric"): "Logistic_L1_Review_Primary_2006_2025",
            ("model_l1_is_review", "full_corpus_sensitivity"): "Logistic_L1_Review_Full_2006_2026",
            ("model_l2_biotic_formula", "primary_symmetric"): "Logistic_L2_Biotic_Primary_2009_2025",
            ("model_l2_biotic_formula", "funding_window_2009_plus_binary"): "Logistic_L2_Biotic_BinaryFund_2009_2025",
            ("model_l2_biotic_formula", "full_symmetric_2006_2025_binary"): "Logistic_L2_Biotic_FullSym_2006_2025",
            ("model_l2_biotic_formula", "reported_funding_only_2009_plus"): "Logistic_L2_Biotic_ReportedFund_Firth_2009_2025",
        }
        log_rows: list[dict[str, Any]] = []
        for m_key, m_dict in log_models.items():
            for sub_key, m_obj in (m_dict or {}).items():
                scen_lbl = l_scenario_map.get((m_key, sub_key), f"{m_key}_{sub_key}")
                for t_row in (m_obj.get("terms") or []):
                    or_val = t_row.get("odds_ratio")
                    log_rows.append(
                        {
                            "scenario": scen_lbl,
                            "stage": m_obj.get("outcome"),
                            "n": m_obj.get("n"),
                            "effective_weight_sum": m_obj.get("n"),
                            "estimator": m_obj.get("method"),
                            "converged": m_obj.get("converged"),
                            "alpha": None,
                            "term": t_row.get("term"),
                            "coef": t_row.get("coef"),
                            "se": t_row.get("se"),
                            "irr": None,
                            "ci_low": t_row.get("ci_low"),
                            "ci_high": t_row.get("ci_high"),
                            "z": t_row.get("z"),
                            "p_value": t_row.get("p_value"),
                            "q_value_fdr": t_row.get("q_value_fdr"),
                            "effect_measure": "OR",
                            "effect_estimate": or_val,
                        }
                    )
        if log_rows:
            s5_df = pd.concat([s5_df, pd.DataFrame(log_rows)], ignore_index=True)

    # Sheet S6: BIBLIO & PRISMA-S Checklist Mapping
    val_rep_path = reports_dir / "validation_agreement_report.json"
    if val_rep_path.exists():
        val_rep = json.loads(val_rep_path.read_text(encoding="utf-8"))
        comb = val_rep.get("combined_all_263") or {}
        cons_m = val_rep.get("wave1_consensus_metrics") or {}
        val_status = (
            f"Completed (Combined k={comb.get('cohen_kappa')}, AC1={comb.get('gwet_ac1')}, "
            f"Po={comb.get('observed_agreement_pct')}%; Wave1 Precision={cons_m.get('unweighted_precision_pct')}%)"
        )
        val_loc = "data/validation/validation_wave1_consensus_final.xlsx; outputs/reports/validation_agreement_report.json"
    else:
        val_status = "Pending_Human_Scoring"
        val_loc = "data/validation/validation_stratified_manual.xlsx"

    s6_rows = [
        # Complete 16-item PRISMA-S checklist (Rethlefsen et al., Syst Rev 2021;10:39)
        {"guideline": "PRISMA-S", "item_no": "1", "item": "Database name (WoSCC SCI-E/SSCI/ESCI; Scopus)", "status": "Reported", "location": "Materials & Methods; Fig. 1; Online Resource S1"},
        {"guideline": "PRISMA-S", "item_no": "2", "item": "Multi-database searching (searched separately via native dialects, not federated)", "status": "Reported", "location": "Materials & Methods; Online Resource S1"},
        {"guideline": "PRISMA-S", "item_no": "3", "item": "Study registries (not searched as primary discovery; trial IDs extracted from included metadata)", "status": "Reported (N/A for discovery)", "location": "Materials & Methods; Online Resource S4"},
        {"guideline": "PRISMA-S", "item_no": "4", "item": "Online resources and browsing (PubMed/OpenAlex/Crossref used strictly for metadata enrichment)", "status": "Reported", "location": "Materials & Methods (Metadata enrichment)"},
        {"guideline": "PRISMA-S", "item_no": "5", "item": "Citation searching (not used for corpus expansion; 36-item Rome IV/V gold-standard recall set benchmarked)", "status": "Reported", "location": "Materials & Methods; Online Resource S2"},
        {"guideline": "PRISMA-S", "item_no": "6", "item": "Contacts (no authors contacted; bibliographic metadata study)", "status": "Not applicable", "location": "Materials & Methods"},
        {"guideline": "PRISMA-S", "item_no": "7", "item": "Other methods (no hand-searching or grey-literature addition to preserve single-denominator corpus)", "status": "Reported", "location": "Materials & Methods"},
        {"guideline": "PRISMA-S", "item_no": "8", "item": "Full search strategies (exact untruncated WoSCC and Scopus Boolean queries + pilot blocks)", "status": "Reported", "location": "Online Resource S1 (config/queries.yaml)"},
        {"guideline": "PRISMA-S", "item_no": "9", "item": "Limits and restrictions (2006-2026, English language, Article/Review, WoS subject exclusions)", "status": "Reported", "location": "Materials & Methods; Online Resource S1"},
        {"guideline": "PRISMA-S", "item_no": "10", "item": "Search filters (custom clinical phenotype blocks & exclusion clauses; no external validated filter reused)", "status": "Reported", "location": "Materials & Methods; Online Resource S1, S4"},
        {"guideline": "PRISMA-S", "item_no": "11", "item": "Prior work (novel search strategy designed for Rome III-V pediatric DGBIs)", "status": "Not applicable", "location": "Introduction; Materials & Methods"},
        {"guideline": "PRISMA-S", "item_no": "12", "item": "Updates (cross-sectional single-day UTC acquisition; no subsequent search update)", "status": "Reported", "location": "Materials & Methods; Online Resource S1"},
        {"guideline": "PRISMA-S", "item_no": "13", "item": "Dates of searches (November 20, 2026 UTC: Scopus 20:40 UTC, WoSCC 21:03 UTC; 0.39-h window)", "status": "Reported", "location": "Materials & Methods; Fig. 1; Online Resource S1"},
        {"guideline": "PRISMA-S", "item_no": "14", "item": "Peer review of search strategy (internal multidisciplinary clinician-methodologist review + 36-item gold recall test)", "status": "Reported", "location": "Materials & Methods; Online Resource S2"},
        {"guideline": "PRISMA-S", "item_no": "15", "item": "Total records (WoSCC n=864, Scopus n=1,039; combined n=1,903; raw file SHA-256 hashes)", "status": "Reported", "location": "Materials & Methods; Results; Fig. 1; Online Resource S1"},
        {"guideline": "PRISMA-S", "item_no": "16", "item": "Deduplication (3-tier deterministic DOI/PMID/RapidFuzz token_sort_ratio>=95 + 4 audited borderline pairs)", "status": "Reported", "location": "Materials & Methods; Fig. 1; Online Resource S1"},
        # Complete 20-item BIBLIO checklist (Montazeri et al., Syst Rev 2023;12:239)
        {"guideline": "BIBLIO", "item_no": "1", "item": "Title identifying scientometric/bibliometric study and topic", "status": "Reported", "location": "Title Page"},
        {"guideline": "BIBLIO", "item_no": "2", "item": "Structured abstract (Purpose, Methods, Results, Conclusion)", "status": "Reported", "location": "Abstract"},
        {"guideline": "BIBLIO", "item_no": "3", "item": "Background and scientific rationale (Rome III-V DGBI epidemiology & evidence asymmetry)", "status": "Reported", "location": "Introduction"},
        {"guideline": "BIBLIO", "item_no": "4", "item": "Explicit objectives and prespecified hypotheses (H1-H4) & secondary aims", "status": "Reported", "location": "Introduction"},
        {"guideline": "BIBLIO", "item_no": "5", "item": "Search engines / bibliographic databases and rationale for WoSCC + Scopus", "status": "Reported", "location": "Materials & Methods"},
        {"guideline": "BIBLIO", "item_no": "6", "item": "Complete search strategy, Boolean blocks, and exact query strings", "status": "Reported", "location": "Materials & Methods; Online Resource S1"},
        {"guideline": "BIBLIO", "item_no": "7", "item": "Time period (January 2006-November 20, 2026 UTC; complete-year vs 2026 Rome V split)", "status": "Reported", "location": "Materials & Methods; Results"},
        {"guideline": "BIBLIO", "item_no": "8", "item": "Eligibility criteria, Focus Rule, exclusion priority cascade, and non-English/doc-type gates", "status": "Reported", "location": "Materials & Methods; Fig. 1; Online Resource S4"},
        {"guideline": "BIBLIO", "item_no": "9", "item": "Data refinement, deduplication, entity harmonization, and citation scale standardization (NCI)", "status": "Reported", "location": "Materials & Methods; Online Resource S1, S4, S5"},
        {"guideline": "BIBLIO", "item_no": "10", "item": "Quality / screening validation (independent mutually blinded dual-reviewer audit n=263 + gold recall)", "status": val_status, "location": val_loc},
        {"guideline": "BIBLIO", "item_no": "11", "item": "Data synthesis, statistical models, software versions, and network/burst parameters", "status": "Reported", "location": "Materials & Methods (Statistical and network modeling)"},
        {"guideline": "BIBLIO", "item_no": "12", "item": "Schematic flow diagram of record selection and exclusion counts", "status": "Reported", "location": "Fig. 1"},
        {"guideline": "BIBLIO", "item_no": "13", "item": "Main quantitative findings (volume, pediatric-normalized growth, H1-H4, citation impact)", "status": "Reported", "location": "Results; Tables 1-2; Figs. 2-4"},
        {"guideline": "BIBLIO", "item_no": "14", "item": "Core journals and disciplinary structure (Bradford zoning, specialty bridge)", "status": "Reported", "location": "Results; Online Resource Fig. S1C, S3"},
        {"guideline": "BIBLIO", "item_no": "15", "item": "Productivity and collaboration networks (countries, institutions, authors)", "status": "Reported", "location": "Results; Online Resource Fig. S1A-B, S3"},
        {"guideline": "BIBLIO", "item_no": "16", "item": "Thematic landscape and temporal evolution (Leiden keyword communities, Kleinberg bursts)", "status": "Reported", "location": "Results; Online Resource Fig. S2, S3, S4"},
        {"guideline": "BIBLIO", "item_no": "17", "item": "Summary and interpretation of principal findings", "status": "Reported", "location": "Discussion (Principal findings & Review inflation)"},
        {"guideline": "BIBLIO", "item_no": "18", "item": "Comparison with prior literature and clinical/research-policy implications", "status": "Reported", "location": "Discussion"},
        {"guideline": "BIBLIO", "item_no": "19", "item": "Methodological strengths, limitations, and generalizability boundaries", "status": "Reported", "location": "Discussion (Strengths, limitations, and future directions)"},
        {"guideline": "BIBLIO", "item_no": "20", "item": "Conclusions and transparent declarations (ethics, funding, CoI, authorship, data/code, AI)", "status": "Reported", "location": "Discussion; Declarations"},
    ]
    s6_df = pd.DataFrame(s6_rows)

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for sheet_name, sdf in (
            ("S1_PRISMA_Search_Audit", s1_df),
            ("S2_GoldRecall_RomeEras", s2_df),
            ("S3_Collab_Journals_TopNCI", s3_df),
            ("S4_Lexicons_CheckTags", s4_df),
            ("S5_Sensitivity_S1_to_S5", s5_df),
            ("S6_BIBLIO_PRISMAS_Checklists", s6_df),
        ):
            sdf.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            for col in ws.columns:
                max_len = max([len(str(cell.value or "")) for cell in col[:200]] + [12])
                ws.column_dimensions[col[0].column_letter].width = min(48, max(12, max_len + 2))

    return out_xlsx


def _write_open_science_release(project_root: Path, df: pd.DataFrame) -> tuple[Path, Path]:
    os_dir = project_root / "outputs" / "open_science"
    os_dir.mkdir(parents=True, exist_ok=True)
    csv_path = os_dir / "analytic_corpus_public_release.csv"
    dict_path = os_dir / "DATA_DICTIONARY.md"

    forbidden = {"abstract", "funding_texts", "coi_statement", "affiliations", "authors"}
    safe_cols = [c for c in OPEN_SCIENCE_COLUMNS if c in df.columns and c not in forbidden]
    pub_df = df[safe_cols].copy()
    pub_df.to_csv(csv_path, index=False, encoding="utf-8")

    dict_lines = [
        "# Public Analytic Corpus Data Dictionary (License-Compliant Release)",
        "",
        f"- **Records (`N`):** {len(pub_df)}",
        "- **Compliance Note:** Copyrighted Web of Science and Scopus raw abstracts, full author/affiliation strings, and verbatim funding text fields are intentionally excluded per Clarivate and Elsevier database licensing terms. Identifiers (`doi`, `pmid`) and all derived analytic classifications, normalized citation indices (`nci`), and sensitivity flags required to reproduce Tables 1–2 and S1–S5 are retained.",
        "",
        "## Variables",
        "",
    ]
    for col in safe_cols:
        dict_lines.append(f"- `{col}` (`{pub_df[col].dtype}`)")
    dict_path.write_text("\n".join(dict_lines) + "\n", encoding="utf-8")
    return csv_path, dict_path


def run_consistency_audit(project_root: Path, check_figures: bool = True) -> dict[str, Any]:
    """Audit 100% single-denominator consistency across Phases 2-5 and export S1-S6 + Open Science release."""
    reports_dir = project_root / "outputs" / "reports"
    tables_dir = project_root / "outputs" / "tables"
    figures_dir = project_root / "outputs" / "figures"

    errors: list[str] = []
    warnings: list[str] = []

    master_df = pd.read_parquet(project_root / "data" / "processed" / "master_corpus.parquet")
    n_master = int(len(master_df))
    if not bool(master_df["included"].all()):
        errors.append("master_corpus.parquet contains non-included rows.")

    prisma = json.loads((project_root / "data" / "processed" / "prisma_counts.json").read_text(encoding="utf-8"))
    if int(prisma["total_included"]) != n_master:
        errors.append(f"prisma_counts total_included={prisma['total_included']} != master N={n_master}")
    if sum(prisma["included_by_disorder_group"].values()) != n_master:
        errors.append("prisma_counts included_by_disorder_group sum != master N")

    gold_rep = json.loads((reports_dir / "gold_recall_report.json").read_text(encoding="utf-8"))
    if float(gold_rep["post_screening_recall_pct"]) < 90.0:
        errors.append(f"Gold recall {gold_rep['post_screening_recall_pct']}% < 90.0%")

    p3 = json.loads((reports_dir / "phase3_feature_summary.json").read_text(encoding="utf-8"))
    for key_sum in ("disorder_groups", "rome_eras", "evidence_tiers", "funding_category_all"):
        if sum(p3[key_sum].values()) != n_master:
            errors.append(f"phase3 {key_sum} sum != N={n_master}")

    p4_master = json.loads((reports_dir / "phase4_master_summary.json").read_text(encoding="utf-8"))
    inv = p4_master["invariants"]
    if int(p4_master["fixed_denominator_n"]) != n_master:
        errors.append(f"phase4 fixed_denominator_n={p4_master['fixed_denominator_n']} != N={n_master}")
    if int(inv["yearly_dgbi_sum"]) != n_master:
        errors.append(f"phase4 yearly_dgbi_sum={inv['yearly_dgbi_sum']} != N={n_master}")
    if int(inv["bradford_articles_sum"]) != n_master:
        errors.append(f"phase4 bradford_articles_sum={inv['bradford_articles_sum']} != N={n_master}")
    if abs(float(inv["s4_fractional_weight_sum_full"]) - float(n_master)) > 1e-4:
        errors.append(f"phase4 s4_fractional_weight_sum_full={inv['s4_fractional_weight_sum_full']} != N={n_master}")
    if not bool(inv["all_core_models_converged"]):
        errors.append("One or more core Phase 4 models failed to converge.")

    # CSV consistency checks
    yr_df = pd.read_csv(tables_dir / "table_yearly_trends_pediatric_norm.csv")
    if int(yr_df["dgbi_n"].sum()) != n_master:
        errors.append(f"table_yearly_trends_pediatric_norm sum={int(yr_df['dgbi_n'].sum())} != {n_master}")

    t1_df = pd.read_csv(tables_dir / "table_1_disorder_summary.csv")
    t1_groups_sum = int(t1_df.loc[t1_df["disorder_group"] != "Overall", "n"].sum())
    t1_overall = int(t1_df.loc[t1_df["disorder_group"] == "Overall", "n"].iloc[0])
    if t1_groups_sum != n_master or t1_overall != n_master:
        errors.append(f"table_1 group sum ({t1_groups_sum}) / Overall ({t1_overall}) != {n_master}")

    brad_df = pd.read_csv(tables_dir / "table_bradford_zones.csv")
    if int(brad_df["articles_n"].sum()) != n_master:
        errors.append("table_bradford_zones articles_n sum != N")

    spec_df = pd.read_csv(tables_dir / "table_journal_specialty_bridge.csv")
    if int(spec_df["articles"].sum()) != n_master:
        errors.append("table_journal_specialty_bridge articles sum != N")

    t3_df = pd.read_csv(tables_dir / "table_3_regression_models.csv")
    s5_df = pd.read_csv(tables_dir / "table_s5_sensitivity_suite.csv")
    if t3_df["effect_estimate"].isna().any() or float(t3_df["se"].max()) >= 10.0:
        errors.append("table_3_regression_models contains NaN estimates or SE >= 10.0.")
    if not bool(s5_df["converged"].all()) or float(s5_df["se"].max()) >= 10.0:
        errors.append("table_s5_sensitivity_suite contains unconverged models or SE >= 10.0.")

    # Figures check
    fig_status: dict[str, dict[str, int]] = {}
    if check_figures:
        for stem in REQUIRED_FIGURE_STEMS:
            fig_status[stem] = {}
            for ext in ("pdf", "svg", "png", "tif"):
                fp = figures_dir / f"{stem}.{ext}"
                if not fp.exists() or fp.stat().st_size < 1024:
                    errors.append(f"Missing or undersized figure export: {fp}")
                else:
                    fig_status[stem][ext] = int(fp.stat().st_size)

    xlsx_path = _write_excel_supplements(project_root, n_master)
    os_csv_path, os_dict_path = _write_open_science_release(project_root, master_df)

    # Verify Open-Science export contains zero raw abstract/text leakage
    os_cols = set(pd.read_csv(os_csv_path, nrows=1).columns)
    leaked = os_cols & {"abstract", "funding_texts", "coi_statement", "affiliations", "authors"}
    if leaked:
        errors.append(f"Open Science export leaked copyrighted columns: {sorted(leaked)}")

    gate_5_status = "READY" if not errors else "ACTION_REQUIRED"
    report = {
        "gate_5_status": gate_5_status,
        "fixed_denominator_n": n_master,
        "errors": errors,
        "warnings": warnings,
        "checks_passed": {
            "master_corpus_n": n_master,
            "prisma_matches_n": int(prisma["total_included"]) == n_master,
            "gold_recall_pct": float(gold_rep["post_screening_recall_pct"]),
            "yearly_sum_matches_n": int(yr_df["dgbi_n"].sum()) == n_master,
            "table_1_matches_n": t1_groups_sum == n_master and t1_overall == n_master,
            "bradford_matches_n": int(brad_df["articles_n"].sum()) == n_master,
            "specialty_bridge_matches_n": int(spec_df["articles"].sum()) == n_master,
            "regression_models_bounded_se": float(max(t3_df["se"].max(), s5_df["se"].max())),
            "open_science_license_safe": len(leaked) == 0,
        },
        "figures": fig_status,
        "online_resources_xlsx": str(xlsx_path),
        "open_science_csv": str(os_csv_path),
        "open_science_dict": str(os_dict_path),
    }
    write_json_strict(reports_dir / "phase5_consistency_audit.json", report)
    return report
