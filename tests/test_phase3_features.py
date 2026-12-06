"""Unit tests for manual dedup overrides and Phase 3 feature engineering modules."""

from __future__ import annotations

import math
import unittest

import pandas as pd

from src.classify.evidence_tier import (
    apply_evidence_classification,
    classify_evidence_tier,
    compile_evidence_patterns,
    compute_review_inflation_summary,
)
from src.classify.normalization import (
    assign_temporal_and_collab_features,
    compute_source_within_nci,
)
from src.classify.themes_funding import (
    classify_themes_and_funding,
    compile_theme_funding_patterns,
)
from src.config_loader import DEFAULT_PROJECT_ROOT, load_lexicons, load_study_params
from src.dedup.deduplicator import deduplicate_records
from src.models import CanonicalRecord


class TestPhase3FeaturesAndManualDedup(unittest.TestCase):
    """Verify audited manual dedup overrides, evidence tiers, themes/funding/CoI, and Risk A NCI."""

    def test_manual_dedup_merge_stub_exclusion_and_keep_separate(self) -> None:
        wos = [
            CanonicalRecord(
                record_id="wos:gracia",
                source_db="wos",
                source_uid="WOS:G",
                title="The influence of feeding method on infant regurgitation",
                pub_year=2026,
                doc_type="Article",
                doi="10.14238/pi66.3.2026.324-9",
                authors=["Gracia, Rachel"],
                tc_wos=2,
            ),
            CanonicalRecord(
                record_id="wos:simonson",
                source_db="wos",
                source_uid="WOS:S",
                title="Probiotics for the Management of Infantile Colic: A Systematic Review",
                pub_year=2021,
                doc_type="Review",
                doi="10.1097/nmc.0000000000000691",
                authors=["Simonson, Jennifer"],
                tc_wos=18,
            ),
        ]
        scopus = [
            CanonicalRecord(
                record_id="scopus:gracia",
                source_db="scopus",
                source_uid="2-s2.0-G",
                title="The influence of feeding method on infant regurgitation",
                pub_year=2026,
                doc_type="Article",
                doi="10.14238/pi66.4.2026.324-9",
                authors=["Gracia R."],
                countries=["Indonesia"],
                tc_scopus=1,
            ),
            CanonicalRecord(
                record_id="scopus:simonson_cne",
                source_db="scopus",
                source_uid="2-s2.0-CNE",
                title="Probiotics for the Management of Infantile Colic: A Systematic Review",
                pub_year=2021,
                doc_type="Article",
                doi="10.1097/nmc.0000000000000706",
                authors=[],
                tc_scopus=0,
            ),
            CanonicalRecord(
                record_id="scopus:wade",
                source_db="scopus",
                source_uid="2-s2.0-WADE",
                title="Infantile colic.",
                pub_year=2006,
                doc_type="Review",
                pmid="16973017",
                authors=["Wade S."],
            ),
            CanonicalRecord(
                record_id="scopus:lucassen",
                source_db="scopus",
                source_uid="2-s2.0-LUC",
                title="Infantile colic",
                pub_year=2007,
                doc_type="Review",
                pmid="19454097",
                authors=["Lucassen P."],
            ),
        ]
        decisions = {
            "merge_pairs": [{"primary_uid": "WOS:G", "secondary_uid": "2-s2.0-G"}],
            "exclude_duplicate_stubs": [{"uid": "2-s2.0-CNE", "duplicate_of_uid": "WOS:S"}],
            "keep_separate_pairs": [{"uid_a": "2-s2.0-WADE", "uid_b": "2-s2.0-LUC"}],
        }
        merged, audit, stats = deduplicate_records(wos, scopus, manual_decisions=decisions)

        self.assertEqual(stats["manual_merges"], 1)
        self.assertEqual(stats["manual_stub_excluded"], 1)
        self.assertEqual(stats["unique_records"], 4)  # Gracia(both) + Simonson + Wade + Lucassen

        gracia = next(r for r in merged if r.wos_uid == "WOS:G")
        self.assertEqual(gracia.source_origin, "both")
        self.assertEqual(gracia.dedup_tier, "tier3_manual")
        self.assertEqual(gracia.countries, ["Indonesia"])

        decisions_seen = [a["manual_decision"] for a in audit]
        self.assertIn("MERGED_MANUAL", decisions_seen)
        self.assertIn("EXCLUDED_DUPLICATE_STUB", decisions_seen)
        self.assertIn("KEEP_SEPARATE", decisions_seen)

    def test_evidence_tiers_and_review_inflation_summary(self) -> None:
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        pats = compile_evidence_patterns(lexicons)

        cases = [
            {
                "title": "ESPGHAN position paper on infant regurgitation",
                "abstract": "Joint recommendations.",
                "doc_type": "Review",
                "pubmed_pub_types": ["Practice Guideline"],
                "disorder_group": "Regurgitation_Only",
                "expected": "Guideline_Consensus",
            },
            {
                "title": "Probiotics for infant colic: systematic review and meta-analysis of randomized controlled trials",
                "abstract": "Meta-analysis of RCTs following PRISMA.",
                "doc_type": "Review",
                "pubmed_pub_types": ["Systematic Review", "Meta-Analysis"],
                "disorder_group": "Colic_Only",
                "expected": "Systematic_Review_Meta",
            },
            {
                "title": "L. reuteri DSM 17938 in infantile colic: a randomized controlled trial",
                "abstract": "Double-blind placebo-controlled trial.",
                "doc_type": "Article",
                "pubmed_pub_types": ["Randomized Controlled Trial"],
                "disorder_group": "Colic_Only",
                "expected": "RCT_Clinical_Trial",
            },
            {
                "title": "Management of infant dyschezia in primary care",
                "abstract": "Overview of clinical presentation and reassurance.",
                "doc_type": "Review",
                "pubmed_pub_types": ["Review"],
                "disorder_group": "Dyschezia_Only",
                "expected": "Narrative_Review",
            },
            {
                "title": "Prevalence of Pediatric Functional Gastrointestinal Disorders Utilizing the Rome IV Criteria",
                "abstract": "Cross-sectional survey of parents.",
                "doc_type": "Article",
                "pubmed_pub_types": ["Observational Study"],
                "disorder_group": "Multi_Disorder_Overlap",
                "expected": "Prospective_Cohort_CrossSectional",
            },
            {
                "title": "Case series of infant dyschezia follow-up",
                "abstract": "Retrospective chart review of infants.",
                "doc_type": "Article",
                "pubmed_pub_types": ["Case Reports"],
                "disorder_group": "Dyschezia_Only",
                "expected": "Retrospective_Other_Primary",
            },
        ]
        out_rows = []
        for c in cases:
            res = classify_evidence_tier(c, pats)
            self.assertEqual(res["evidence_tier"], c["expected"], msg=c["title"])
            out_rows.append({"disorder_group": c["disorder_group"], **res})

        df = pd.DataFrame(out_rows)
        rir = compute_review_inflation_summary(df)
        self.assertEqual(rir["Colic_Only"]["primary_original"], 1)
        self.assertEqual(rir["Colic_Only"]["all_reviews"], 1)
        self.assertEqual(rir["Colic_Only"]["ror"], 1.0)
        self.assertEqual(rir["Colic_Only"]["review_to_rct"], 1.0)
        self.assertIsNone(rir["Dyschezia_Only"]["review_to_rct"])  # 1 review / 0 RCTs -> NA (None)
        self.assertEqual(rir["Overall"]["guideline_consensus"], 1)
        self.assertEqual(df.iloc[0]["evidence_profile_bucket"], "Single_Review_or_Guideline")
        self.assertEqual(df.iloc[4]["evidence_profile_bucket"], "Overlap_Primary_Original")

        # Generic non-randomized "Clinical Trial" PubType without randomization terms must NOT be classified as RCT
        non_rand_ct = classify_evidence_tier(
            {
                "title": "Continuous wavelet analysis of postprandial electrogastrography in colicky infants",
                "abstract": "Prospective observational physiological recording of gastric slow waves.",
                "doc_type": "Article",
                "pubmed_pub_types": ["Clinical Trial", "Journal Article"],
                "disorder_group": "Colic_Only",
            },
            pats,
        )
        self.assertNotEqual(non_rand_ct["evidence_tier"], "RCT_Clinical_Trial")
        self.assertFalse(non_rand_ct["is_rct"])

        # Scopus-only Cochrane entries typed as Article without "Cochrane" in title/abstract
        cochrane_art = classify_evidence_tier(
            {
                "title": "Massage intervention for promoting growth and development in preterm and low birth-weight infants",
                "abstract": "Background and main results without mentioning database name.",
                "doc_type": "Article",
                "scopus_doc_type": "Article",
                "journal": "Cochrane Database of Systematic Reviews",
                "disorder_group": "Colic_Only",
            },
            pats,
        )
        self.assertEqual(cochrane_art["evidence_tier"], "Systematic_Review_Meta")
        self.assertEqual(cochrane_art["doc_type_norm"], "Review")

    def test_themes_negation_safe_funding_coi_and_registries(self) -> None:
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        pats = compile_theme_funding_patterns(lexicons)

        # 1. None declared + CoI negative + pharma + NCT
        r1 = classify_themes_and_funding(
            {
                "title": "Omeprazole for infant regurgitation",
                "abstract": "Registered at NCT01234567 and NL6973. Proton pump inhibitor therapy.",
                "funding_texts": ["No funding was obtained for this study.", "None"],
                "coi_statement": "The authors declare no competing interests.",
            },
            pats,
        )
        self.assertTrue(r1["theme_pharma"])
        self.assertEqual(r1["primary_theme"], "Pharma")
        self.assertEqual(r1["funding_category"], "None_Declared_or_Missing")
        self.assertFalse(r1["is_industry_funded"])
        self.assertEqual(r1["coi_status"], "Declared_No_COI")
        self.assertFalse(r1["has_industry_coi"])
        self.assertEqual(r1["all_trial_registry_ids"], ["NCT01234567", "NL6973"])

        # 2. Academic foundation + "No honorarium" clause MUST NOT trigger Industry
        r2 = classify_themes_and_funding(
            {
                "title": "L. reuteri in colic",
                "abstract": "Probiotic trial assessing gut microbiota.",
                "funding_texts": [
                    "Emil Aaltonen Foundation",
                    "None of the authors have a conflict of interest. No honorarium was given.",
                ],
                "coi_statement": "Declarations. Competing interests: authors certify that they have no conflicts of interest.",
            },
            pats,
        )
        self.assertEqual(r2["funding_category"], "Public_Academic_NonProfit")
        self.assertFalse(r2["is_industry_funded"])
        self.assertEqual(r2["coi_status"], "Declared_No_COI")
        self.assertFalse(r2["has_industry_coi"])

        # 3. Mixed funding + mixed sentence CoI
        r3 = classify_themes_and_funding(
            {
                "title": "Thickened infant formula for regurgitation",
                "abstract": "Anti-regurgitation formula with locust bean gum. Natural history evaluated.",
                "funding_texts": ["Danone Nutricia Early Life Nutrition", "Great Ormond Street Hospital Charity"],
                "coi_statement": "LM was employed by Friesland Campina. All other authors declare no conflict of interest.",
            },
            pats,
        )
        self.assertEqual(r3["funding_category"], "Mixed_Public_Industry")
        self.assertTrue(r3["is_industry_funded"])
        self.assertEqual(r3["coi_status"], "Industry_or_Financial_COI")
        self.assertTrue(r3["has_industry_coi"])
        self.assertTrue(r3["theme_biotic_formula"])

        # 4. Pure Industry commercial
        r4 = classify_themes_and_funding(
            {
                "title": "Prevalence of colic",
                "abstract": "Quality of life impact.",
                "funding_texts": ["Friso Infant Nutrition financially supported the study."],
                "coi_statement": None,
            },
            pats,
        )
        self.assertEqual(r4["funding_category"], "Industry_Commercial")
        self.assertTrue(r4["is_industry_funded"])
        self.assertEqual(r4["coi_status"], "Not_Available")
        self.assertEqual(r4["primary_theme"], "Epidemiology_Psychosocial")

        # 5. Generic sponsorship verbs on academic university + PubMed CoI negative
        r5 = classify_themes_and_funding(
            {
                "title": "Acupressure for infantile colic",
                "abstract": "Randomized trial.",
                "funding_texts": [
                    "This study was financially supported by Mashhad University of Medical Sciences."
                ],
                "coi_statement": "Competing interests: None declared.",
            },
            pats,
        )
        self.assertEqual(r5["funding_category"], "Public_Academic_NonProfit")
        self.assertFalse(r5["is_industry_funded"])
        self.assertEqual(r5["coi_status"], "Declared_No_COI")
        self.assertFalse(r5["has_industry_coi"])

        # 6. Non-profit / NIH grant wording must not become Mixed/Industry
        r6 = classify_themes_and_funding(
            {
                "title": "Pediatric FGID criteria review",
                "abstract": "Consensus criteria.",
                "funding_texts": [
                    "Sponsored by the Rome Foundation and funded by an unrestricted grant from NIH."
                ],
                "coi_statement": "Conflicts of interest: None.",
            },
            pats,
        )
        self.assertEqual(r6["funding_category"], "Public_Academic_NonProfit")
        self.assertFalse(r6["is_industry_funded"])
        self.assertEqual(r6["coi_status"], "Declared_No_COI")

        # 7. Corporate foundation ("Nutricia Research Foundation") must stay Industry_Commercial
        r7 = classify_themes_and_funding(
            {
                "title": "Infant formula study",
                "abstract": "Partially hydrolyzed formula evaluation.",
                "funding_texts": ["Supported by a grant from the Nutricia Research Foundation."],
                "coi_statement": "Confl\u0131cts of interest: None",
            },
            pats,
        )
        self.assertEqual(r7["funding_category"], "Industry_Commercial")
        self.assertTrue(r7["is_industry_funded"])
        self.assertEqual(r7["coi_status"], "Declared_No_COI")
        self.assertTrue(r7["has_coi_statement"])
        self.assertFalse(r7["has_industry_coi"])

    def test_temporal_collab_and_source_within_nci(self) -> None:
        study_params = load_study_params(DEFAULT_PROJECT_ROOT)
        df = pd.DataFrame(
            [
                {
                    "master_id": "R1",
                    "pub_year": 2014,
                    "doc_type": "Article",
                    "wos_doc_type": "Article",
                    "scopus_doc_type": "Article",
                    "in_wos": True,
                    "in_scopus": True,
                    "tc_wos": 10.0,
                    "tc_scopus": 20.0,
                    "authors": ["A", "B", "C"],
                    "countries": ["Italy", "Netherlands"],
                    "open_access": True,
                },
                {
                    "master_id": "R2",
                    "pub_year": 2014,
                    "doc_type": "Article",
                    "wos_doc_type": "Article",
                    "scopus_doc_type": None,
                    "in_wos": True,
                    "in_scopus": False,
                    "tc_wos": 30.0,
                    "tc_scopus": None,
                    "authors": ["D"],
                    "countries": ["Turkey"],
                    "open_access": False,
                },
                {
                    "master_id": "R3",
                    "pub_year": 2016,
                    "doc_type": "Article",
                    "wos_doc_type": None,
                    "scopus_doc_type": "Article",
                    "in_wos": False,
                    "in_scopus": True,
                    "tc_wos": None,
                    "tc_scopus": 40.0,
                    "authors": ["E", "F"],
                    "countries": ["United States"],
                    "open_access": None,
                },
                {
                    "master_id": "R4",
                    "pub_year": 2026,
                    "doc_type": "Review",
                    "wos_doc_type": "Review",
                    "scopus_doc_type": "Review",
                    "in_wos": True,
                    "in_scopus": True,
                    "tc_wos": 0.0,
                    "tc_scopus": 0.0,
                    "authors": ["G"],
                    "countries": [],
                    "open_access": True,
                },
            ]
        )
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        df = apply_evidence_classification(df, lexicons)
        df = assign_temporal_and_collab_features(df, study_params)
        df = compute_source_within_nci(df)

        self.assertEqual(list(df["rome_era"]), ["Rome_III", "Rome_III", "Rome_IV", "Rome_V_Transition"])
        self.assertEqual(list(df["international_collab"]), [True, False, False, False])
        self.assertEqual(list(df["is_open_access"]), [True, False, False, True])
        self.assertEqual(list(df["is_transition_buffer_year"]), [False, False, True, False])
        self.assertEqual(list(df["is_mature_citation_window"]), [True, True, True, False])

        # Within (2014, Article, wos): mean = (10 + 30) / 2 = 20 -> NCIs = 0.5 and 1.5
        self.assertAlmostEqual(df.loc[0, "nci"], 0.5, places=4)
        self.assertAlmostEqual(df.loc[1, "nci"], 1.5, places=4)
        # Zero-mean cell must yield 0.0 (never NaN or inf)
        self.assertEqual(df.loc[3, "nci"], 0.0)
        # Single-scale S3 columns
        self.assertTrue(math.isnan(df.loc[2, "nci_wos_only"]))
        self.assertAlmostEqual(df.loc[2, "nci_scopus_only"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
