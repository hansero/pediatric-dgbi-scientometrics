"""Phase 5 single-denominator consistency audit, Supplementary Tables Excel workbook, and Open Science export."""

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
    "fig4_nb2_citation_forest",
    "fig_s1_collab_and_journal_bridge",
    "fig_s2_leiden_keywords_and_bursts",
    "fig_s3_alluvial_flows",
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
    out_xlsx = tables_dir / "Supplementary_Tables_S1_to_S6.xlsx"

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
        cov_total = int(cov_data.get("total_records", 1145))
        cov_2009 = int(cov_data.get("records_2009_plus", 1067))
        cov_2017 = int(cov_data.get("records_2017_plus", 703))
        for k, pct in (cov_data.get("percentages") or {}).items():
            denom_n = cov_2009 if "2009" in str(k) else (cov_2017 if "2017" in str(k) else cov_total)
            s1_rows.append(
                {
                    "category": "Metadata_Coverage_Screened",
                    "database": f"Screened_Pool_n={denom_n}",
                    "item": str(k),
                    "value": pct,
                    "details": f"count={cov_counts.get(k, '')}/{denom_n}",
                }
            )

    # WoSCC UI interface filters + non-English exclusion source breakdown (H1-#12, H1-#33, V5-5)
    wos_cfg = queries_cfg.get("wos") or {}
    s1_rows.append(
        {
            "category": "WoS_Interface_Filters",
            "database": "WoSCC",
            "item": "ui_interface_filters_applied",
            "value": f"Years {wos_cfg.get('years', '2006-2026')}",
            "details": (
                f"Editions={','.join(wos_cfg.get('editions') or [])} | "
                f"DocumentTypes={','.join(wos_cfg.get('document_types') or [])} | "
                "No search-stage English language limit was applied in the WoSCC UI export (35 non-English records "
                "present in raw export); search-stage LIMIT-TO(LANGUAGE, 'English') was applied in Scopus only, and "
                "English-language eligibility was enforced uniformly across both databases during Phase 2 screening."
            ),
        }
    )

    p2_pq = project_root / "data" / "processed" / "phase2_screened_corpus.parquet"
    if p2_pq.exists():
        p2_df = pd.read_parquet(p2_pq)
        ne_df = p2_df[p2_df["exclusion_reason"] == "non_english_language"]
        src_vc = ne_df["source_origin"].value_counts().to_dict() if len(ne_df) else {}
        s1_rows.append(
            {
                "category": "Non_English_Exclusion_Source_Breakdown",
                "database": "WoSCC+Scopus",
                "item": "non_english_language_total_57",
                "value": int(len(ne_df)),
                "details": (
                    f"By source_origin: {', '.join(f'{k}={int(v)}' for k, v in sorted(src_vc.items()))} | "
                    "Reflects 35 raw WoS non-English records plus Scopus/dual-indexed English-abstract or bilingual "
                    "records flagged as non-English full texts via PubMed, OpenAlex, or Crossref language metadata."
                ),
            }
        )

    # PubMed pediatric denominator query + 2006-2026 annual baseline (H1-#13)
    pm_q = ((queries_cfg.get("pubmed") or {}).get("baseline_pediatric_query")) or ""
    s1_rows.append(
        {
            "category": "PubMed_Pediatric_Offset_Query",
            "database": "PubMed",
            "item": "baseline_pediatric_query",
            "value": "2006-2026",
            "details": pm_q,
        }
    )
    base_csv = project_root / "data" / "processed" / "pubmed_pediatric_baseline.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        for brow in bdf.itertuples():
            s1_rows.append(
                {
                    "category": "PubMed_Pediatric_Annual_Denominator",
                    "database": "PubMed",
                    "item": f"year_{int(brow.pub_year)}",
                    "value": int(brow.pubmed_pediatric_total),
                    "details": "Annual PubMed count matching baseline_pediatric_query",
                }
            )

    master_pq = project_root / "data" / "processed" / "master_corpus.parquet"
    if master_pq.exists():
        mdf_full = pd.read_parquet(master_pq)
        mdf = mdf_full[["pub_year", "disorder_group"]]
        # Included corpus coverage (H2-#7)
        n_inc = int(len(mdf_full))
        n_inc_2009 = int(mdf_full["is_funding_window_2009_plus"].astype(bool).sum())
        n_inc_2017 = int(mdf_full["is_coi_window_2017_plus"].astype(bool).sum())
        k_fund_inc = int(mdf_full.loc[mdf_full["is_funding_window_2009_plus"].astype(bool), "has_funding_reported"].astype(bool).sum())
        k_coi_inc = int(mdf_full.loc[mdf_full["is_coi_window_2017_plus"].astype(bool), "has_coi_statement"].astype(bool).sum())
        k_ctry_inc = int(mdf_full["country_count"].fillna(0).astype(int).gt(0).sum())
        for item_nm, k_val, d_val in (
            ("included_with_citations", n_inc, n_inc),
            ("included_with_country_metadata", k_ctry_inc, n_inc),
            ("included_with_funding_reported_2009_plus", k_fund_inc, n_inc_2009),
            ("included_with_coi_statement_2017_plus", k_coi_inc, n_inc_2017),
        ):
            s1_rows.append(
                {
                    "category": "Metadata_Coverage_Included",
                    "database": f"Included_Corpus_N={d_val}",
                    "item": item_nm,
                    "value": round(100.0 * k_val / d_val, 2) if d_val else 0.0,
                    "details": f"count={k_val}/{d_val}",
                }
            )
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

    # Software versions, clustering/burst parameters, and model diagnostics (H1-#21)
    import sys as _sys
    import numpy as _np
    import scipy as _scipy
    import statsmodels as _sm
    import igraph as _ig

    s1_rows.extend(
        [
            {
                "category": "Software_and_Environment",
                "database": "Python_Stack",
                "item": "runtime_versions",
                "value": _sys.version.split()[0],
                "details": (
                    f"pandas={pd.__version__} | numpy={_np.__version__} | "
                    f"scipy={_scipy.__version__} | statsmodels={_sm.__version__} | igraph={_ig.__version__}"
                ),
            },
            {
                "category": "Clustering_and_Burst_Parameters",
                "database": "Phase4_Networks",
                "item": "leiden_and_kleinberg_params",
                "value": "seed=42",
                "details": (
                    f"Leiden keyword network: min_freq=5, min_edge_weight=2, modularity Q={net_json.get('leiden_keywords', {}).get('modularity_q', 0.26)} "
                    f"(nodes={net_json.get('leiden_keywords', {}).get('network_nodes_n', 193)}, clusters={net_json.get('leiden_keywords', {}).get('leiden_clusters_n', 5)}) | "
                    f"Kleinberg burst: s={net_json.get('keyword_bursts', {}).get('s_param', 2.0)}, gamma={net_json.get('keyword_bursts', {}).get('gamma_param', 1.0)}, min_freq=5, top_n=20"
                ),
            },
        ]
    )
    trends_path = reports_dir / "phase4_trends_rrr_rome.json"
    if trends_path.exists():
        tr_json = json.loads(trends_path.read_text(encoding="utf-8"))
        ov_tr = (tr_json.get("pediatric_normalized_trends") or {}).get("overall_trend") or {}
        ov_p = ov_tr.get("poisson") or {}
        ov_nb = ov_tr.get("nb2") or {}
        s1_rows.append(
            {
                "category": "Model_Diagnostics",
                "database": "Trend_Poisson_vs_NB2",
                "item": "overall_complete_years_2006_2025",
                "value": f"pearson_disp={ov_p.get('pearson_dispersion')}",
                "details": (
                    f"Poisson AIC={ov_p.get('aic')}, LLF={ov_p.get('llf')}, ARR={ov_p.get('arr')} | "
                    f"NB2 AIC={ov_nb.get('aic')}, alpha={ov_nb.get('alpha')}, ARR={ov_nb.get('arr')} ({ov_nb.get('arr_ci_low')}-{ov_nb.get('arr_ci_high')}), LRT p={ov_tr.get('lrt_nb2_vs_poisson_p')}"
                ),
            }
        )
    cit_path_diag = reports_dir / "phase4_citation_models.json"
    if cit_path_diag.exists():
        c_diag_json = json.loads(cit_path_diag.read_text(encoding="utf-8"))
        od = (c_diag_json.get("nb2_and_sensitivity_suite") or {}).get("overdispersion_and_zinb_diagnostics") or {}
        s1_rows.append(
            {
                "category": "Model_Diagnostics",
                "database": "Citation_NB2_Diagnostics",
                "item": "mature_2006_2024_overdispersion",
                "value": f"CT_t={od.get('cameron_trivedi_t')}",
                "details": (
                    f"n={od.get('n')}, mean={od.get('mean_citations')}, var={od.get('var_citations')}, "
                    f"Poisson_disp={od.get('poisson_pearson_dispersion')}, Poisson_AIC={od.get('poisson_aic')}, "
                    f"NB2_AIC={od.get('nb2_aic')}, obs_zero={od.get('observed_zero_pct')}%, "
                    f"NB2_pred_zero={od.get('nb2_predicted_zero_pct')}%, ZINB_converged={od.get('zinb_converged')}"
                ),
            }
        )
    s1_df = pd.DataFrame(s1_rows)

    # Sheet S2: H1 Prevalence Benchmarks + Gold-Standard Recall + Rome III vs IV + Trends + Contrasts + S4 Fractional
    rome_df = pd.read_csv(tables_dir / "table_2_rome_era_comparison.csv")
    gold_details = pd.DataFrame(gold_rep.get("details") or [])
    gold_summary_df = pd.DataFrame(
        [
            {
                "section": "Gold_Standard_Recall_Summary",
                "gold_total": gold_rep.get("gold_total"),
                "raw_discovery_found": gold_rep.get("raw_discovery_found"),
                "raw_discovery_recall_pct": gold_rep.get("raw_discovery_recall_pct"),
                "post_screening_included": gold_rep.get("post_screening_included"),
                "post_screening_recall_pct": gold_rep.get("post_screening_recall_pct"),
                "exact_group_matches": gold_rep.get("exact_group_matches"),
                "exact_group_concordance_pct": gold_rep.get("exact_group_concordance_pct"),
                "note": (
                    "Primary recall: 35/36 (97.2%) retrieved in raw discovery and 34/36 (94.4%) included in final "
                    "corpus with 34/34 (100%) disorder-group concordance. Two references were not included: PMID "
                    "41713704 (Rome V upper-GI consensus, absent from raw discovery because queries omitted 'Rome V') "
                    "and PMID 39485949 (retrieved in raw discovery and excluded during screening for ages 8-18 years, Category H)."
                ),
            }
        ]
    )
    s2_parts = [
        rome_df.assign(section="Rome_Era_Comparison"),
        gold_summary_df,
        gold_details.assign(section="Gold_Standard_Recall"),
    ]
    rrr_csv = tables_dir / "table_rrr_prevalence_h1.csv"
    if rrr_csv.exists():
        rrr_df = pd.read_csv(rrr_csv)
        s2_parts.insert(0, rrr_df.assign(section="H1_Prevalence_Benchmarks"))

    trends_path_s2 = reports_dir / "phase4_trends_rrr_rome.json"
    if trends_path_s2.exists():
        tr2 = json.loads(trends_path_s2.read_text(encoding="utf-8"))
        pt2 = tr2.get("pediatric_normalized_trends") or {}
        tr_rows: list[dict[str, Any]] = []
        for t_obj in [pt2.get("overall_trend"), *((pt2.get("group_trends") or {}).values())]:
            if not t_obj:
                continue
            p_sub = t_obj.get("poisson") or {}
            nb_sub = t_obj.get("nb2") or {}
            tr_rows.append(
                {
                    "section": "Group_Trend_ARRs_2006_2025",
                    "indicator": t_obj.get("label"),
                    "total_events_2006_2025": t_obj.get("total_events_2006_2025"),
                    "primary_model": t_obj.get("primary_model"),
                    "primary_arr": t_obj.get("primary_arr"),
                    "primary_arr_ci_low": t_obj.get("primary_arr_ci_low"),
                    "primary_arr_ci_high": t_obj.get("primary_arr_ci_high"),
                    "primary_apc_pct": t_obj.get("primary_apc_pct"),
                    "primary_p_value": t_obj.get("primary_p_value"),
                    "poisson_pearson_dispersion": p_sub.get("pearson_dispersion"),
                    "lrt_nb2_vs_poisson_p": t_obj.get("lrt_nb2_vs_poisson_p"),
                    "nb2_arr": nb_sub.get("arr"),
                    "nb2_arr_ci_low": nb_sub.get("arr_ci_low"),
                    "nb2_arr_ci_high": nb_sub.get("arr_ci_high"),
                }
            )
        for s_key, s_obj in (pt2.get("denominator_sensitivity") or {}).items():
            p_sub = s_obj.get("poisson") or {}
            nb_sub = s_obj.get("nb2") or {}
            tr_rows.append(
                {
                    "section": "PubMed_Denominator_Sensitivity",
                    "indicator": s_obj.get("label") or s_key,
                    "total_events_2006_2025": s_obj.get("total_events_2006_2025"),
                    "primary_model": s_obj.get("primary_model"),
                    "primary_arr": s_obj.get("primary_arr"),
                    "primary_arr_ci_low": s_obj.get("primary_arr_ci_low"),
                    "primary_arr_ci_high": s_obj.get("primary_arr_ci_high"),
                    "primary_apc_pct": s_obj.get("primary_apc_pct"),
                    "primary_p_value": s_obj.get("primary_p_value"),
                    "poisson_pearson_dispersion": p_sub.get("pearson_dispersion"),
                    "lrt_nb2_vs_poisson_p": s_obj.get("lrt_nb2_vs_poisson_p"),
                    "nb2_arr": nb_sub.get("arr"),
                    "nb2_arr_ci_low": nb_sub.get("arr_ci_low"),
                    "nb2_arr_ci_high": nb_sub.get("arr_ci_high"),
                }
            )
        if tr_rows:
            s2_parts.append(pd.DataFrame(tr_rows))

    t1_csv = tables_dir / "table_1_disorder_summary.csv"
    if t1_csv.exists():
        t1_ext_df = pd.read_csv(t1_csv)
        s2_parts.append(t1_ext_df.assign(section="Disorder_Group_Full_Summary_Table1_Ext"))

    hyp_path = reports_dir / "phase4_hypothesis_models.json"
    cit_path = reports_dir / "phase4_citation_models.json"
    omnibus_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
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
            pc = ind_obj.get("planned_upper_vs_lower_contrast")
            if pc:
                contrast_rows.append(
                    {
                        "section": "Planned_HighVolume_vs_RareLowerTract_Contrasts",
                        "indicator": ind_name,
                        "contrast": "Colic+Regurgitation (high-volume) vs Dyschezia+FuncDiarrhea (rare lower-tract)",
                        "colic_regurg_k_n": pc.get("colic_regurg_k_n"),
                        "colic_regurg_pct": pc.get("colic_regurg_pct"),
                        "dyschezia_funcdiarr_k_n": pc.get("dyschezia_funcdiarr_k_n"),
                        "dyschezia_funcdiarr_pct": pc.get("dyschezia_funcdiarr_pct"),
                        "fisher_or": pc.get("fisher_or"),
                        "odds_ratio_haldane": pc.get("odds_ratio_haldane"),
                        "ci_low": pc.get("ci_low"),
                        "ci_high": pc.get("ci_high"),
                        "p_value": pc.get("fisher_p_value"),
                        "q_value_fdr": pc.get("q_value_fdr"),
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
        s4_desc = ((cit_data.get("nb2_and_sensitivity_suite") or {}).get("s4_fractional_weighting") or {}).get("fractional_descriptive") or []
        if s4_desc:
            s2_parts.append(pd.DataFrame(s4_desc).assign(section="S4_Fractional_Review_to_RCT"))
    if omnibus_rows:
        s2_parts.append(pd.DataFrame(omnibus_rows))
    if contrast_rows:
        s2_parts.append(pd.DataFrame(contrast_rows))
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
    s3_parts.append(
        pd.DataFrame(
            [
                {
                    "section": "Top26_Audit_Notes",
                    "master_id": "REC_00556",
                    "pmid": "30248200",
                    "title": "Probiotics in Disease Prevention and Treatment (Liu Y et al., 2018)",
                    "audit_finding": "24/26 Top-cited Panel A+B records fully concordant. REC_00556 is indexed as Article (not Review) in WoSCC, Scopus, and PubMed without Review publication type, and mentions infant colic twice in its abstract, yielding Colic_Only / Retrospective_Other_Primary under deterministic rules; preserved without post-hoc manual override to maintain rule symmetry.",
                },
                {
                    "section": "Top26_Audit_Notes",
                    "master_id": "REC_00487",
                    "pmid": "27380598",
                    "title": "Indications and Recommendations by Societies and Institutions fore the Use of Probiotics and Prebiotics in Paediatric Functional Intestinal Disorders (Francavilla R et al., 2016)",
                    "audit_finding": "Among the four target early-life DGBIs, covers only infantile colic (Colic_Only correct); assigned Guideline_Consensus via title token 'Recommendations' (PubMed type Review); preserved without manual override.",
                },
            ]
        )
    )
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
        v14_m = val_rep.get("v1_4_final_refinement") or {}
        val_status = (
            f"Completed (Independent dual-reviewer audit, blinded to each other's ratings while aware of algorithmic stratum labels: "
            f"Combined k={comb.get('cohen_kappa')}, AC1={comb.get('gwet_ac1')}, Po={comb.get('observed_agreement_pct')}%; "
            f"Wave1 Precision={cons_m.get('unweighted_precision_pct')}%; Post-refinement Precision={v14_m.get('post_refinement_unweighted_precision_pct')}%)"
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
        {"guideline": "PRISMA-S", "item_no": "9", "item": "Limits and restrictions (2006-2026, Article/Review; Scopus English query limit, unified English screening, WoS subject exclusions)", "status": "Reported", "location": "Materials & Methods; Online Resource S1"},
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
        {"guideline": "BIBLIO", "item_no": "4", "item": "Explicit objectives and a-priori hypotheses (H1-H4) & secondary aims", "status": "Reported", "location": "Introduction"},
        {"guideline": "BIBLIO", "item_no": "5", "item": "Search engines / bibliographic databases and rationale for WoSCC + Scopus", "status": "Reported", "location": "Materials & Methods"},
        {"guideline": "BIBLIO", "item_no": "6", "item": "Complete search strategy, Boolean blocks, and exact query strings", "status": "Reported", "location": "Materials & Methods; Online Resource S1"},
        {"guideline": "BIBLIO", "item_no": "7", "item": "Time period (January 2006-November 20, 2026 UTC; complete-year vs 2026 Rome V split)", "status": "Reported", "location": "Materials & Methods; Results"},
        {"guideline": "BIBLIO", "item_no": "8", "item": "Eligibility criteria, Focus Rule, exclusion priority cascade, and non-English/doc-type gates", "status": "Reported", "location": "Materials & Methods; Fig. 1; Online Resource S4"},
        {"guideline": "BIBLIO", "item_no": "9", "item": "Data refinement, deduplication, entity harmonization, and citation scale standardization (NCI)", "status": "Reported", "location": "Materials & Methods; Online Resource S1, S4, S5"},
        {"guideline": "BIBLIO", "item_no": "10", "item": "Quality / screening validation (independent dual-reviewer audit blinded to partner ratings while aware of algorithmic strata, n=263 + gold recall)", "status": val_status, "location": val_loc},
        {"guideline": "BIBLIO", "item_no": "11", "item": "Data synthesis, statistical models, software versions, and network/burst parameters", "status": "Reported", "location": "Materials & Methods (Statistical and network modeling)"},
        {"guideline": "BIBLIO", "item_no": "12", "item": "Schematic flow diagram of record selection and exclusion counts", "status": "Reported", "location": "Fig. 1"},
        {"guideline": "BIBLIO", "item_no": "13", "item": "Main quantitative findings (volume, pediatric-normalized growth, H1-H4, citation impact)", "status": "Reported", "location": "Results; Tables 1-2; Figs. 2-4"},
        {"guideline": "BIBLIO", "item_no": "14", "item": "Core journals and disciplinary structure (Bradford zoning, specialty bridge)", "status": "Reported", "location": "Results; Online Resource Fig. S1C, S3"},
        {"guideline": "BIBLIO", "item_no": "15", "item": "Productivity and collaboration networks (countries, institutions, authors)", "status": "Reported", "location": "Results; Online Resource Fig. S1A-B, S3"},
        {"guideline": "BIBLIO", "item_no": "16", "item": "Thematic landscape and temporal evolution (Leiden keyword communities, Kleinberg bursts)", "status": "Reported", "location": "Results; Online Resource Fig. S2, S3, S4"},
        {"guideline": "BIBLIO", "item_no": "17", "item": "Summary and interpretation of principal findings", "status": "Reported", "location": "Discussion (Principal findings & Review-to-trial balance)"},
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
            ("S5_Sensitivity_S1_to_S8", s5_df),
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
        "- **Compliance Note:** Copyrighted Web of Science and Scopus raw abstracts, full author/affiliation strings, and verbatim funding text fields are intentionally excluded per Clarivate and Elsevier database licensing terms. Identifiers (`doi`, `pmid`) and all derived analytic classifications, normalized citation indices (`nci`), and sensitivity flags required to reproduce Tables 1–2 and Supplementary Tables S1, S2, S5, and S6 (plus Datasets S3–S4) are retained.",
        "- **PubMed Coverage Note:** Of N = 728 included articles, 587 (80.6%) have a PubMed ID (`pmid`) and 141 (19.4%) are indexed in Web of Science Core Collection and/or Scopus without PubMed indexing.",
        "- **Shared Supplement-Level DOI Note:** Three distinct 2016 supplement articles with separate PubMed IDs (`REC_00087` / PMID `27380594`, `REC_00105` / PMID `27380599`, and `REC_00487` / PMID `27380598`) share a publisher-assigned issue-level DOI (`10.1097/mpg.0000000000001220`). Because they have distinct titles and PMIDs, all three are intentionally retained as separate records.",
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
        "supplementary_tables_xlsx": str(xlsx_path),
        "open_science_csv": str(os_csv_path),
        "open_science_dict": str(os_dict_path),
    }
    write_json_strict(reports_dir / "phase5_consistency_audit.json", report)
    return report
