"""Unit tests for Phase 4 statistical models, Firth/NB2 estimation, and science mapping."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.config_loader import DEFAULT_PROJECT_ROOT, load_lexicons, load_study_params
from src.network.burst_detection import detect_top_keyword_bursts, kleinberg_binomial_burst
from src.network.collab_networks import (
    build_collaboration_network,
    canonicalize_authors_across_corpus,
    extract_paper_institutions,
)
from src.network.journal_ecosystem import (
    analyze_journal_ecosystem,
    classify_journal_specialty,
    normalize_journal_name,
)
from src.network.leiden_mapping import build_leiden_keyword_network, extract_harmonized_terms_per_paper
from src.stats._utils import cochran_armitage_trend_test, monte_carlo_chi2_test
from src.stats.citation_models import (
    compute_nonparametric_citation_tests,
    fit_two_stage_nb2,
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


def _make_synthetic_corpus() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    years = list(range(2006, 2027))
    idx = 0
    for yr in years:
        # Slightly rising volume over years
        n_yr = 4 if yr < 2016 else 6
        for k in range(n_yr):
            idx += 1
            if k % 5 == 0 and yr % 3 == 0:
                grp = "Dyschezia_Only"
                h_col, h_reg, h_dys, h_fun = False, False, True, False
                pat = "Dyschezia"
                biotic = False  # complete 0/n separation vs Colic
                ind_fund = False
            elif k % 5 == 1 and yr % 4 == 0:
                grp = "FuncDiarrhea_Only"
                h_col, h_reg, h_dys, h_fun = False, False, False, True
                pat = "FuncDiarrhea"
                biotic = (idx % 2 == 0)
                ind_fund = False
            elif k % 5 == 2:
                grp = "Regurgitation_Only"
                h_col, h_reg, h_dys, h_fun = False, True, False, False
                pat = "Regurgitation"
                biotic = (idx % 2 == 0)
                ind_fund = (yr >= 2009 and idx % 3 == 0)
            elif k % 5 == 3:
                grp = "Multi_Disorder_Overlap"
                h_col, h_reg, h_dys, h_fun = True, True, False, False
                pat = "Colic+Regurgitation"
                biotic = True
                ind_fund = (yr >= 2009 and idx % 2 == 0)
            else:
                grp = "Colic_Only"
                h_col, h_reg, h_dys, h_fun = True, False, False, False
                pat = "Colic"
                biotic = (idx % 3 != 0)
                ind_fund = (yr >= 2009 and idx % 4 == 0)

            is_rev = (k == 0) or (grp == "Multi_Disorder_Overlap" and k % 2 == 0)
            is_guide = (yr in (2016, 2026)) and grp == "Multi_Disorder_Overlap" and k == 3
            is_rct = (not is_rev) and (not is_guide) and (grp in ("Colic_Only", "Regurgitation_Only")) and (idx % 2 == 0)
            is_prim = not is_rev and not is_guide
            era = "Rome_III" if yr <= 2015 else ("Rome_IV" if yr <= 2025 else "Rome_V_Transition")
            age = max(0, 2026 - yr)
            base_mu = 2.0 + 1.8 * age + (8.0 if is_rev else 0.0)
            cit_s = int(rng.negative_binomial(2, 2.0 / (2.0 + base_mu)))
            cit_w = int(round(cit_s * 0.85)) if idx % 4 != 0 else None
            in_wos = cit_w is not None
            in_scopus = True
            src = "both" if in_wos else "scopus_only"
            prim_cit = int(cit_w) if in_wos else cit_s

            journal = [
                "JOURNAL OF PEDIATRIC GASTROENTEROLOGY AND NUTRITION",
                "Acta Paediatrica, International Journal of Paediatrics",
                "NUTRIENTS",
                "Gastroenterology",
                "Acupuncture in Medicine",
                "BMC PEDIATRICS",
            ][idx % 6]

            kw = ["infant colic", "probiotics", "Humans", "Infant"]
            if yr >= 2018:
                kw.append("limosilactobacillus reuteri")
            if grp == "Regurgitation_Only":
                kw.append("infant regurgitation")

            rows.append(
                {
                    "master_id": f"REC_{idx:05d}",
                    "in_wos": in_wos,
                    "in_scopus": in_scopus,
                    "source_origin": src,
                    "title": f"Synthetic Study {idx} on {grp}",
                    "pub_year": yr,
                    "journal": journal,
                    "authors": ["Indrio, Flavia", "Salvatore S."] if idx % 2 == 0 else ["Indrio F.", "Benninga, Marc A."],
                    "affiliations": [
                        "[Indrio, Flavia] Univ Bari Aldo Moro, Dept Pediat, Bari, Italy.",
                        "Department of Pediatrics, Aldo Moro University of Bari, Bari, Italy",
                        "Acad Med Ctr, Emma Kinderziekenhuis, Amsterdam, Netherlands",
                    ]
                    if idx % 2 == 0
                    else ["Gothenburg Univ, Sahlgrenska Acad, Gothenburg, Sweden"],
                    "countries": ["Italy", "Netherlands"] if idx % 2 == 0 else ["Sweden"],
                    "author_keywords": kw,
                    "pubmed_keywords": ["gut microbiome", "Female"] if idx % 2 == 0 else ["Male"],
                    "mesh_terms": ["Humans", "Infant", "Colic", "Probiotics"],
                    "tc_wos": float(cit_w) if cit_w is not None else np.nan,
                    "tc_scopus": float(cit_s),
                    "open_access": bool(idx % 3 == 0),
                    "has_colic": h_col,
                    "has_regurgitation": h_reg,
                    "has_dyschezia": h_dys,
                    "has_func_diarrhea": h_fun,
                    "disorder_group": grp,
                    "overlap_pattern": pat,
                    "included": True,
                    "doc_type_norm": "Review" if is_rev else "Article",
                    "evidence_tier": (
                        "Guideline_Consensus"
                        if is_guide
                        else (
                            "Systematic_Review_Meta"
                            if (is_rev and idx % 2 == 0)
                            else ("Narrative_Review" if is_rev else ("RCT_Clinical_Trial" if is_rct else "Prospective_Cohort_CrossSectional"))
                        )
                    ),
                    "is_guideline_consensus": is_guide,
                    "is_rct": is_rct,
                    "is_review_all": is_rev,
                    "is_primary_original": is_prim,
                    "evidence_profile_bucket": (
                        ("Overlap_Primary_Original" if pat == "Colic+Regurgitation" else "Single_Primary_Original")
                        if is_prim
                        else (
                            "Umbrella_Overlap_Review_or_Guideline"
                            if pat == "Colic+Regurgitation"
                            else "Single_Review_or_Guideline"
                        )
                    ),
                    "theme_biotic_formula": biotic,
                    "theme_pharma": (grp == "Regurgitation_Only" and idx % 3 == 0),
                    "theme_pathophys_microbiome": (idx % 4 == 0),
                    "theme_epidemiology_psychosocial": (grp == "Dyschezia_Only"),
                    "funding_category": "Industry_Commercial" if ind_fund else "Public_Academic_NonProfit",
                    "is_industry_funded": ind_fund,
                    "has_industry_coi": (yr >= 2017 and ind_fund),
                    "has_trial_registry": is_rct and (idx % 4 == 0),
                    "rome_era": era,
                    "is_mature_citation_window": yr <= 2024,
                    "is_transition_buffer_year": yr in (2016, 2017),
                    "is_funding_window_2009_plus": yr >= 2009,
                    "is_coi_window_2017_plus": yr >= 2017,
                    "author_count": 2,
                    "country_count": 2 if idx % 2 == 0 else 1,
                    "international_collab": idx % 2 == 0,
                    "is_open_access": idx % 3 == 0,
                    "primary_citations": prim_cit,
                    "citation_source": "wos" if in_wos else "scopus",
                    "nci": round(prim_cit / max(1.0, base_mu), 4),
                    "nci_wos_only": round(float(cit_w) / max(1.0, base_mu), 4) if cit_w is not None else np.nan,
                    "nci_scopus_only": round(float(cit_s) / max(1.0, base_mu), 4),
                }
            )
    return pd.DataFrame(rows)


class TestPhase4Analytics(unittest.TestCase):
    """Verify Phase 4 statistical modules and network builders."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.study_params = load_study_params(DEFAULT_PROJECT_ROOT)
        cls.lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        cls.df = _make_synthetic_corpus()
        cls.baseline_df = pd.DataFrame(
            {
                "pub_year": list(range(2006, 2027)),
                "pubmed_pediatric_total": [30000 + 1000 * i for i in range(21)],
            }
        )

    def test_pediatric_offset_trend_rrr_and_cochran_armitage(self) -> None:
        trends = compute_pediatric_normalized_trends(self.df, self.baseline_df, self.study_params)
        self.assertEqual(trends["fixed_denominator_n"], len(self.df))
        self.assertEqual(sum(r["dgbi_n"] for r in trends["yearly_series"]), len(self.df))
        self.assertIn(trends["overall_trend"]["primary_model"], {"Poisson", "NB2"})
        for sparse_grp in ("Dyschezia_Only", "FuncDiarrhea_Only"):
            self.assertEqual(trends["group_trends"][sparse_grp]["primary_model"], "Sparse_Descriptive_Only")
            self.assertIsNone(trends["group_trends"][sparse_grp]["poisson"])
        self.assertIsNotNone(trends["rome_v_transition_2026"])
        self.assertIn("denominator_sensitivity", trends)
        self.assertIn("excl_2021_2023_mesh_dip", trends["denominator_sensitivity"])
        self.assertIn("pre_dip_2006_2020", trends["denominator_sensitivity"])

        rrr = compute_rrr_prevalence_comparison(self.df, self.study_params)
        self.assertEqual(len(rrr), 4)
        rrr_by_grp = {row["disorder_group"]: row for row in rrr}
        for grp, row in rrr_by_grp.items():
            if row["is_upper_unbounded"]:
                self.assertEqual(row["prevalence_low_pct"], 0.0)
                self.assertGreater(row["rrr_all_low_bound"], 0.0)
                self.assertIsNone(row["rrr_all_high_bound"])
                self.assertIsNone(row["rrr_all_midpoint"])
                self.assertTrue(str(row["rrr_all_display"]).startswith("≥"))
            else:
                self.assertGreater(row["rrr_all_high_bound"], row["rrr_all_low_bound"])
                self.assertIsNotNone(row["rrr_all_midpoint"])
                self.assertGreater(row["oe_single_high_bound"], row["oe_single_low_bound"])
            self.assertGreater(row["oe_single_midpoint"], 0.0)
        self.assertAlmostEqual(sum(r["expected_share_mid_pct"] for r in rrr), 100.0, places=1)
        self.assertTrue(rrr_by_grp["FuncDiarrhea_Only"]["is_upper_unbounded"])
        self.assertEqual(rrr_by_grp["Dyschezia_Only"]["prevalence_low_pct"], 4.0)
        self.assertEqual(rrr_by_grp["Dyschezia_Only"]["prevalence_high_pct"], 6.9)

        rome = compute_rome_era_comparison(self.df, self.study_params)
        self.assertEqual(rome["primary"]["disorder_distribution_omnibus_5x2"]["dof"], 4)
        ca = cochran_armitage_trend_test([0, 1, 2, 3], [1, 3, 7, 10], [20, 20, 20, 20])
        self.assertEqual(ca["direction"], "increasing")
        self.assertLess(ca["p_value"], 0.01)

    def test_firth_logit_handles_complete_separation_and_inclusive_profile(self) -> None:
        prof = compute_disorder_inclusive_evidence_profile(self.df)
        self.assertEqual({p["disorder"] for p in prof}, {"Colic", "Regurgitation", "Dyschezia", "FuncDiarrhea"})

        tab1 = compute_group_summary_and_tests(self.df, self.study_params)
        self.assertEqual(len(tab1["table_1_disorder_summary"]), 6)

        mc = monte_carlo_chi2_test([[0, 8], [20, 10]], n_sim=500, seed=42)
        self.assertTrue(mc["used_monte_carlo"])
        self.assertLess(mc["p_value"], 0.01)

        logit = fit_logistic_models(self.df)
        l2 = logit["model_l2_biotic_formula"]["primary_symmetric"]
        self.assertEqual(l2["method"], "Firth_Penalized_Logit")
        self.assertTrue(l2["separation_detected"])
        self.assertTrue(l2["converged"])
        for t in l2["terms"]:
            self.assertLess(t["se"], 5.0)
            self.assertGreater(t["odds_ratio"], 0.0)
        l2_term_names = {t["term"] for t in l2["terms"]}
        self.assertIn("disorder_group_reg[Other_Rare_Early_DGBI_Single]", l2_term_names)
        self.assertIn("funding_3level[Industry_or_Mixed]", l2_term_names)
        self.assertNotIn("disorder_group[Dyschezia_Only]", l2_term_names)
        self.assertNotIn("disorder_group[FuncDiarrhea_Only]", l2_term_names)
        self.assertNotIn("disorder_group_reg[Dyschezia_Only]", l2_term_names)
        self.assertNotIn("disorder_group_reg[FuncDiarrhea_Only]", l2_term_names)
        self.assertIn("full_symmetric_2006_2025_binary", logit["model_l2_biotic_formula"])
        self.assertIn("reported_funding_only_2009_plus", logit["model_l2_biotic_formula"])

    def test_two_stage_nb2_overdispersion_and_s4_fractional_weights(self) -> None:
        nonp = compute_nonparametric_citation_tests(self.df, self.study_params)
        self.assertGreaterEqual(nonp["mature_2006_2024"]["nci"]["kruskal_h"], 0.0)

        sens = run_sensitivity_suite(self.df, self.study_params)
        self.assertTrue(sens["overdispersion_and_zinb_diagnostics"]["cameron_trivedi_t"] != 0.0)
        self.assertTrue(sens["primary_mature_2006_2024"]["model_1_total"]["converged"])
        self.assertTrue(sens["primary_mature_2006_2024"]["model_2_adjusted"]["converged"])
        self.assertEqual(sens["primary_mature_2006_2024"]["group_col"], "disorder_group_reg")
        m2_names = {t["term"] for t in sens["primary_mature_2006_2024"]["model_2_adjusted"]["main_terms"]}
        self.assertIn("disorder_group_reg[Other_Rare_Early_DGBI_Single]", m2_names)

        s4 = sens["s4_fractional_weighting"]
        self.assertAlmostEqual(s4["fractional_weight_sum_full"], float(len(self.df)), places=4)
        mature_n = int(self.df["is_mature_citation_window"].sum())
        self.assertAlmostEqual(s4["fractional_weight_sum_mature"], float(mature_n), places=4)
        self.assertTrue(s4["fractional_nb2_clustered"]["model_2_adjusted"]["converged"])
        self.assertEqual(s4["fractional_nb2_clustered"]["group_col"], "fractional_disorder")
        self.assertTrue(sens["s7_journal_clustered_se"]["model_2_adjusted"]["converged"])
        self.assertIn("ClusterSandwich", sens["s7_journal_clustered_se"]["model_2_adjusted"]["estimator"])
        self.assertTrue(sens["s8_bradford_zone_adjusted"]["model_2_adjusted"]["converged"])

        # Direct call verifying non-empty clustered terms
        sub = self.df[self.df["is_mature_citation_window"]].copy()
        nb_pair = fit_two_stage_nb2(sub, label="test_pair")
        self.assertEqual(nb_pair["ref_group"], "Colic_Only")

    def test_collab_author_institution_dedup_and_bradford_zones(self) -> None:
        # Merged WoS + Scopus duplicate affiliation variants on one paper must dedupe without self-loops
        insts = extract_paper_institutions(
            [
                "[Indrio, Flavia] Univ Bari Aldo Moro, Dept Pediat, Bari, Italy.",
                "Department of Pediatrics, Aldo Moro University of Bari, Bari, Italy",
                "Acad Med Ctr, Emma Kinderziekenhuis, Amsterdam, Netherlands",
            ]
        )
        self.assertEqual(insts, ["University of Bari Aldo Moro", "Amsterdam UMC (University of Amsterdam)"])

        authors_clean = canonicalize_authors_across_corpus(self.df)
        self.assertEqual(len(authors_clean), len(self.df))
        # Ensure 'Indrio, Flavia' and 'Indrio F.' collapse onto the same canonical label
        first_paper_auths = set(authors_clean[0])
        second_paper_auths = set(authors_clean[1])
        self.assertEqual(len(first_paper_auths & second_paper_auths), 1)

        net = build_collaboration_network(self.df, [extract_paper_institutions(a) for a in self.df["affiliations"]], "institution")
        edges_df = net["edges_df"]
        if len(edges_df) > 0:
            self.assertFalse((edges_df["source"] == edges_df["target"]).any())

        self.assertEqual(normalize_journal_name("Acta Paediatrica, International Journal of Paediatrics"), "Acta Paediatrica")
        self.assertEqual(classify_journal_specialty("Journal of Pediatric Gastroenterology and Nutrition"), "Pediatric_GI_Nutrition")
        self.assertEqual(classify_journal_specialty("Acupuncture in Medicine"), "Nursing_CAM_Allied")

        jec = analyze_journal_ecosystem(self.df, self.study_params)
        self.assertEqual(sum(z["articles_n"] for z in jec["bradford_zones"]), len(self.df))

    def test_leiden_keywords_filter_checktags_and_kleinberg_burst(self) -> None:
        terms_per_paper, _ = extract_harmonized_terms_per_paper(self.df, self.lexicons)
        flat = {t for lst in terms_per_paper for t in lst}
        self.assertNotIn("humans", flat)
        self.assertNotIn("female", flat)
        self.assertNotIn("male", flat)
        self.assertNotIn("infant", flat)
        self.assertIn("gut microbiota", flat)  # harmonized from 'gut microbiome'

        leiden = build_leiden_keyword_network(self.df, self.lexicons, min_freq=3, min_edge_weight=2)
        self.assertGreater(leiden["summary"]["network_nodes_n"], 0)
        self.assertGreaterEqual(leiden["summary"]["leiden_clusters_n"], 1)

        # Direct Kleinberg step-up spike test + corpus detection
        r_spike = [0, 0, 0, 0, 0, 1, 1, 8, 9, 10, 9]
        d_tot = [20] * len(r_spike)
        yrs = list(range(2010, 2021))
        bursts = kleinberg_binomial_burst(r_spike, d_tot, yrs, s=2.0, gamma=0.5)
        self.assertGreaterEqual(len(bursts), 1)
        self.assertGreaterEqual(bursts[0]["start_year"], 2016)

        corpus_bursts = detect_top_keyword_bursts(self.df, self.lexicons, min_freq=3, top_n=10)
        self.assertEqual(corpus_bursts["fixed_denominator_n"], len(self.df))
        self.assertGreaterEqual(len(corpus_bursts["top_bursts"]), 1)


if __name__ == "__main__":
    unittest.main()
