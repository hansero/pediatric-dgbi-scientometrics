"""Unit and integration tests for Phase 2 deduplication, enrichment, screening, and validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import openpyxl
import pandas as pd

from src.classify.disorders import classify_disorders_focus_rule, compile_disorder_patterns
from src.classify.screening import (
    evaluate_gold_recall,
    export_validation_workbook,
    screen_corpus,
)
from src.config_loader import DEFAULT_PROJECT_ROOT, load_lexicons, load_study_params
from src.dedup.deduplicator import deduplicate_records
from src.enrich.openalex_crossref import (
    apply_enrichment,
    reconstruct_openalex_abstract,
    strip_jats_tags,
)
from src.enrich.pubmed_client import parse_pubmed_efetch_xml
from src.models import CanonicalRecord, MergedRecord

SAMPLE_PUBMED_XML = """<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">38542810</PMID>
      <Article>
        <ArticleTitle>Anti-regurgitation formula in healthy term infants.</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Infant regurgitation is frequent. Infant regurgitation resolves spontaneously.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author>
            <LastName>Salvatore</LastName>
            <ForeName>Silvia</ForeName>
            <AffiliationInfo><Affiliation>University of Insubria, Varese, Italy</Affiliation></AffiliationInfo>
          </Author>
        </AuthorList>
        <Language>eng</Language>
        <PublicationTypeList>
          <PublicationType>Randomized Controlled Trial</PublicationType>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
        <DataBankList>
          <DataBank>
            <DataBankName>ClinicalTrials.gov</DataBankName>
            <AccessionNumberList><AccessionNumber>NCT09999999</AccessionNumber></AccessionNumberList>
          </DataBank>
        </DataBankList>
        <GrantList>
          <Grant><Agency>Danone</Agency><Country>Netherlands</Country></Grant>
        </GrantList>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName>Infant</DescriptorName></MeshHeading>
        <MeshHeading><DescriptorName>Gastroesophageal Reflux</DescriptorName></MeshHeading>
      </MeshHeadingList>
      <KeywordList>
        <Keyword>infant regurgitation</Keyword>
      </KeywordList>
      <CoiStatement>Supported by Danone Nutricia Research.</CoiStatement>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="pubmed">38542810</ArticleId>
        <ArticleId IdType="doi">10.3390/nu16060899</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


class TestPhase2Pipeline(unittest.TestCase):
    """Test lossless dedup, enrichment parsers, Focus Rule, negation protection, recall, and workbook export."""

    def test_lossless_three_tier_dedup_and_borderline(self) -> None:
        wos = [
            CanonicalRecord(
                record_id="wos:1",
                source_db="wos",
                source_uid="WOS:1",
                title="Lactobacillus reuteri for infantile colic",
                pub_year=2020,
                doc_type="Article",
                doi="10.1000/colic.1",
                authors=["Savino, F.", "Ceratto, S."],
                author_keywords=["infantile colic", "probiotics"],
                tc_wos=55,
            ),
            CanonicalRecord(
                record_id="wos:2",
                source_db="wos",
                source_uid="WOS:2",
                title="Infant dyschezia prospective cohort study",
                pub_year=2015,
                doc_type="Article",
                pmid="25539766",
                authors=["Kramer, E.A."],
                tc_wos=30,
            ),
            CanonicalRecord(
                record_id="wos:3",
                source_db="wos",
                source_uid="WOS:3",
                title="Toddler diarrhea: clinical overview and follow-up",
                pub_year=2021,
                doc_type="Review",
                authors=["Poddar, U."],
                tc_wos=12,
            ),
            CanonicalRecord(
                record_id="wos:4",
                source_db="wos",
                source_uid="WOS:4",
                title="Management of functional regurgitation in healthy infants",
                pub_year=2022,
                doc_type="Article",
                authors=["Hegar, B."],
                tc_wos=8,
            ),
        ]
        scopus = [
            CanonicalRecord(
                record_id="scopus:1",
                source_db="scopus",
                source_uid="2-s2.0-1",
                title="Lactobacillus reuteri for infantile colic",
                abstract="Longer abstract from Scopus",
                pub_year=2020,
                doc_type="Article",
                doi="10.1000/colic.1",
                authors=["Savino, F."],
                affiliations=["Regina Margherita Hospital"],
                countries=["Italy"],
                tc_scopus=68,
                open_access=True,
            ),
            CanonicalRecord(
                record_id="scopus:2",
                source_db="scopus",
                source_uid="2-s2.0-2",
                title="Infant dyschezia prospective cohort",
                pub_year=2015,
                doc_type="Article",
                pmid="25539766",
                authors=["Kramer, E.A."],
                countries=["Germany"],
                tc_scopus=34,
            ),
            CanonicalRecord(
                record_id="scopus:3",
                source_db="scopus",
                source_uid="2-s2.0-3",
                title="Toddler diarrhea clinical overview and follow up",
                pub_year=2022,  # Early-access +1 year shift, RapidFuzz >= 95
                doc_type="Review",
                authors=["Poddar, U."],
                tc_scopus=14,
            ),
            CanonicalRecord(
                record_id="scopus:4",
                source_db="scopus",
                source_uid="2-s2.0-4",
                title="Management of functional regurgitation in infants",
                pub_year=2022,
                doc_type="Article",
                authors=["Hegar, B."],
                tc_scopus=7,
            ),
        ]

        merged, borderline, stats = deduplicate_records(wos, scopus)
        self.assertEqual(stats["tier1_doi_merges"], 1)
        self.assertEqual(stats["tier2_pmid_merges"], 1)
        self.assertEqual(stats["tier3_fuzzy_merges"], 1)
        self.assertEqual(stats["borderline_candidates"], 1)
        self.assertEqual(len(borderline), 1)
        self.assertEqual(stats["unique_records"], 5)

        # Verify lossless preservation on Tier 1 DOI merge
        r1 = next(r for r in merged if r.doi == "10.1000/colic.1")
        self.assertEqual(r1.source_origin, "both")
        self.assertEqual(r1.tc_wos, 55)
        self.assertEqual(r1.tc_scopus, 68)
        self.assertEqual(len(r1.authors), 2)  # Full WoS author list preserved
        self.assertEqual(r1.affiliations, ["Regina Margherita Hospital"])
        self.assertEqual(r1.countries, ["Italy"])
        self.assertEqual(r1.author_keywords, ["infantile colic", "probiotics"])
        self.assertTrue(r1.open_access)

    def test_enrichment_parsers_and_application(self) -> None:
        parsed_pm = parse_pubmed_efetch_xml(SAMPLE_PUBMED_XML)
        self.assertEqual(len(parsed_pm), 1)
        pm_rec = parsed_pm[0]
        self.assertEqual(pm_rec["pmid"], "38542810")
        self.assertEqual(pm_rec["doi"], "10.3390/nu16060899")
        self.assertEqual(pm_rec["trial_registry_ids"], ["ClinicalTrials.gov:NCT09999999"])
        self.assertIn("Danone", pm_rec["pubmed_grants"][0])
        self.assertIn("Danone", pm_rec["coi_statement"])

        inv_idx = {"Infant": [0], "regurgitation": [1], "is": [2], "common.": [3]}
        self.assertEqual(reconstruct_openalex_abstract(inv_idx), "Infant regurgitation is common.")
        self.assertEqual(strip_jats_tags("<jats:p>Clean text.</jats:p>"), "Clean text.")

        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        base = MergedRecord(
            master_id="REC_00001",
            in_wos=True,
            source_origin="wos_only",
            wos_uid="WOS:99",
            title="Anti-regurgitation formula in healthy term infants.",
            pub_year=2024,
            doc_type="Article",
            doi="10.3390/nu16060899",
            tc_wos=10,
        )
        enriched, cov = apply_enrichment(
            records=[base],
            pubmed_by_pmid={"38542810": pm_rec},
            pubmed_by_doi={"10.3390/nu16060899": pm_rec},
            openalex_by_doi={"10.3390/nu16060899": {"countries": ["IT", "NL"], "open_access": True}},
            crossref_by_doi={"10.3390/nu16060899": {"crossref_funders": ["Danone Nutricia Research"]}},
            lexicons=lexicons,
        )
        rec = enriched[0]
        self.assertTrue(rec.in_pubmed and rec.in_openalex and rec.in_crossref)
        self.assertEqual(rec.pmid, "38542810")
        self.assertEqual(rec.language, "English")
        self.assertEqual(rec.countries, ["Italy", "Netherlands"])
        self.assertGreaterEqual(len(rec.funding_texts), 2)
        self.assertEqual(cov["counts"]["with_abstract"], 1)

    def test_focus_rule_and_negation_safe_screening(self) -> None:
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        study_params = load_study_params(DEFAULT_PROJECT_ROOT)
        patterns = compile_disorder_patterns(lexicons)

        # Abstract has 1 mention of dyschezia (below threshold) and 2 mentions of colic
        one_mention = MergedRecord(
            master_id="REC_1",
            in_wos=True,
            source_origin="wos_only",
            title="Sleep and crying in early infancy",
            abstract=(
                "Infant colic affects many babies. We also mention infant dyschezia once in passing. "
                "Treatment of infant colic was the primary outcome. Preterm infants were excluded from this cohort."
            ),
            pub_year=2022,
            doc_type="Article",
            language="English",
        )
        classified = classify_disorders_focus_rule(one_mention, patterns, min_abstract_mentions=2)
        self.assertTrue(classified.has_colic)
        self.assertFalse(classified.has_dyschezia)
        self.assertEqual(classified.disorder_group, "Colic_Only")

        # Real preterm apnea study MUST be excluded
        preterm_study = MergedRecord(
            master_id="REC_2",
            in_scopus=True,
            source_origin="scopus_only",
            title="Gastroesophageal regurgitation and apnea of prematurity in preterm infants in NICU",
            abstract="Preterm infants admitted to NICU were evaluated for apnea.",
            pub_year=2020,
            doc_type="Article",
            language="English",
        )
        screened, prisma = screen_corpus([one_mention, preterm_study], lexicons, study_params)
        self.assertTrue(screened[0].included)  # Negation saved healthy term cohort!
        self.assertFalse(screened[1].included)
        self.assertEqual(screened[1].exclusion_reason, "exclusion_preterm_nicu")
        self.assertEqual(prisma["total_included"], 1)

    def test_gold_recall_validation_workbook_and_parquet_roundtrip(self) -> None:
        study_params = load_study_params(DEFAULT_PROJECT_ROOT)
        records = [
            MergedRecord(
                master_id=f"REC_{i:03d}",
                in_wos=True,
                source_origin="wos_only",
                title=f"Dyschezia paper {i}",
                pub_year=2021,
                doc_type="Article",
                doi=f"10.1/d{i}",
                pmid=str(1000 + i),
                disorder_group="Dyschezia_Only",
                included=True,
            )
            for i in range(1, 6)
        ] + [
            MergedRecord(
                master_id="REC_EXCL",
                in_wos=True,
                source_origin="wos_only",
                title="Mitral regurgitation",
                pub_year=2020,
                doc_type="Article",
                included=False,
                exclusion_reason="exclusion_cardiac",
            )
        ]
        gold = [{"pmid": "1001", "doi": "10.1/d1", "expected_group": "Dyschezia_Only", "title": "Dyschezia paper 1"}]
        recall = evaluate_gold_recall(records, gold)
        self.assertEqual(recall["post_screening_recall_pct"], 100.0)
        self.assertEqual(recall["exact_group_concordance_pct"], 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            xlsx_path = tmp_path / "val.xlsx"
            summary = export_validation_workbook(records, study_params, xlsx_path)
            self.assertEqual(summary["group_sample_counts"]["Dyschezia_Only"], 5)
            wb = openpyxl.load_workbook(xlsx_path)
            self.assertEqual(wb.sheetnames, ["Included_Audit", "Excluded_Boundary_Audit", "Summary_Instructions"])

            pq_path = tmp_path / "corpus.parquet"
            pd.DataFrame([r.model_dump() for r in records]).to_parquet(pq_path, engine="pyarrow", index=False)
            loaded = pd.read_parquet(pq_path)
            self.assertEqual(len(loaded), 6)

    def test_cross_doi_dedup_guard_and_doi_authoritative_pubmed_enrichment(self) -> None:
        wos = [
            CanonicalRecord(
                record_id="wos:rome3",
                source_db="wos",
                source_uid="WOS:R3",
                title="Childhood functional gastrointestinal disorders: Neonate/toddler",
                pub_year=2006,
                doc_type="Review",
                doi="10.1053/j.gastro.2005.11.065",
                pmid="27144631",  # Corrupt WoS PMID pointing to Rome IV
                tc_wos=533,
            ),
            CanonicalRecord(
                record_id="wos:other",
                source_db="wos",
                source_uid="WOS:OTHER",
                title="Prevalence of Functional Gastrointestinal Disorders in Infants and Toddlers",
                pub_year=2016,
                doc_type="Article",
                doi="10.1053/j.gastro.2016.02.016",
                pmid="27144631",
                tc_wos=303,
            ),
        ]
        scopus = [
            CanonicalRecord(
                record_id="scopus:rome3",
                source_db="scopus",
                source_uid="2-s2.0-336",
                title="Childhood functional gastrointestinal disorders: neonate/toddler",
                pub_year=2006,
                doc_type="Review",
                doi="10.1053/j.gastro.2005.11.065",
                pmid="16678565",
                tc_scopus=546,
            ),
            # Same title/year as an unrelated paper, but distinct DOI -> MUST NOT merge in Tier 2 or Tier 3
            CanonicalRecord(
                record_id="scopus:distinct",
                source_db="scopus",
                source_uid="2-s2.0-999",
                title="Prevalence of Functional Gastrointestinal Disorders in Infants and Toddlers",
                pub_year=2016,
                doc_type="Article",
                doi="10.1000/completely.different",
                pmid="27144631",  # Colliding corrupt PMID
                tc_scopus=10,
            ),
        ]
        merged, _, stats = deduplicate_records(wos, scopus)
        self.assertEqual(stats["unique_records"], 3)
        self.assertEqual(stats["tier2_pmid_merges"], 0)
        self.assertEqual(stats["tier3_fuzzy_merges"], 0)

        rome3_rec = next(r for r in merged if r.doi == "10.1053/j.gastro.2005.11.065")
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        pm_rome3 = {
            "pmid": "16678565",
            "doi": "10.1053/j.gastro.2005.11.065",
            "title": "Childhood functional gastrointestinal disorders: neonate/toddler.",
            "abstract": "True 2006 Rome III consensus abstract mentioning infant regurgitation and colic.",
            "language": "eng",
        }
        pm_rome4 = {
            "pmid": "27144631",
            "doi": "10.1053/j.gastro.2016.02.016",
            "title": "Childhood Functional Gastrointestinal Disorders: Neonate/Toddler.",
            "abstract": "True 2016 Rome IV consensus abstract.",
            "language": "eng",
        }
        enriched, _ = apply_enrichment(
            records=[rome3_rec],
            pubmed_by_pmid={"16678565": pm_rome3, "27144631": pm_rome4},
            pubmed_by_doi={
                "10.1053/j.gastro.2005.11.065": pm_rome3,
                "10.1053/j.gastro.2016.02.016": pm_rome4,
            },
            openalex_by_doi={},
            crossref_by_doi={},
            lexicons=lexicons,
        )
        self.assertEqual(enriched[0].pmid, "16678565")
        self.assertIn("2006 Rome III", enriched[0].abstract or "")

    def test_contextual_focus_rule_and_precision_safe_exclusions(self) -> None:
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        study_params = load_study_params(DEFAULT_PROJECT_ROOT)

        indrio = MergedRecord(
            master_id="G_INDRIO",
            in_wos=True,
            source_origin="wos_only",
            title="Prophylactic use of a probiotic in the prevention of colic, regurgitation, and functional constipation: a randomized clinical trial.",
            abstract="Oral supplementation in term newborns during first 3 months of life reduced onset of FGIDs.",
            mesh_terms=["Humans", "Infant", "Infant, Newborn"],
            pub_year=2014,
            doc_type="Article",
            language="English",
        )
        bloem = MergedRecord(
            master_id="G_BLOEM",
            in_scopus=True,
            source_origin="scopus_only",
            title="Prevalence of functional defecation disorders in European children: A systematic review and meta-analysis.",
            abstract="Pooled prevalence was 6.9% for infant dyschezia (ID) in infants 0-12 months and 8.17% for FC.",
            author_keywords=["child", "constipation", "dyschezia"],
            pub_year=2025,
            doc_type="Review",
            language="English",
        )
        horvath = MergedRecord(
            master_id="G_HORVATH",
            in_wos=True,
            source_origin="wos_only",
            title="The effect of thickened-feed interventions on gastroesophageal reflux in infants: systematic review and meta-analysis.",
            abstract="Thickened formulas increased percentage of infants with no regurgitation.",
            author_keywords=["thickeners", "spitting up", "vomiting"],
            pub_year=2008,
            doc_type="Review",
            language="English",
        )
        steutel_umbrella = MergedRecord(
            master_id="G_STEUTEL",
            in_wos=True,
            source_origin="wos_only",
            title="Prevalence of Functional Gastrointestinal Disorders in European Infants and Toddlers.",
            abstract="The most common disorder in infants 0-12 months was infant regurgitation (13.8%).",
            pub_year=2020,
            doc_type="Article",
            language="English",
        )
        category_h_only = MergedRecord(
            master_id="EXCL_CAT_H",
            in_wos=True,
            source_origin="wos_only",
            title="Functional Gastrointestinal Disorders in Children and Adolescents.",
            abstract="Irritable bowel syndrome, functional dyspepsia, and abdominal migraine in schoolchildren.",
            pub_year=2019,
            doc_type="Article",
            language="English",
        )
        bovine_colic = MergedRecord(
            master_id="INC_BOVINE",
            in_wos=True,
            source_origin="wos_only",
            title="Maternal and other risk factors including bovine IgG in developing infantile colic.",
            abstract="Healthy breastfed infants with infantile colic were compared with healthy controls.",
            pub_year=2007,
            doc_type="Article",
            language="English",
        )
        diff_dx_regurg = MergedRecord(
            master_id="INC_DIFFDX",
            in_wos=True,
            source_origin="wos_only",
            title="Are we overprescribing antireflux medications for infants with regurgitation?",
            abstract=(
                "Differential diagnosis includes pyloric stenosis, necrotizing enterocolitis, "
                "eosinophilic esophagitis, and hirschsprung disease in atypical vomiting."
            ),
            pub_year=2007,
            doc_type="Review",
            language="English",
        )
        ileo_colic = MergedRecord(
            master_id="EXCL_ILEOCOLIC",
            in_wos=True,
            source_origin="wos_only",
            title="One-Trocar Ileo-Colic Resection in a Newborn Infant with a Cystic Lymphangioma.",
            abstract="Surgical resection of the ileo-colic segment in a neonate.",
            pub_year=2009,
            doc_type="Article",
            language="English",
        )
        mouse_title = MergedRecord(
            master_id="EXCL_MOUSE",
            in_wos=True,
            source_origin="wos_only",
            title="Luminal contents from the gut of colicky infants induce visceral hypersensitivity in mice.",
            abstract="Experimental mouse model of infant colic.",
            pub_year=2017,
            doc_type="Article",
            language="English",
        )
        animals_mesh_only = MergedRecord(
            master_id="EXCL_MESH_ANIM",
            in_scopus=True,
            source_origin="scopus_only",
            title="Herbal modulation of gastrointestinal transit after neonatal colic challenge.",
            abstract="Infant colic model.",
            mesh_terms=["Animals", "Rats"],
            pub_year=2019,
            doc_type="Article",
            language="English",
        )

        screened, _ = screen_corpus(
            [
                indrio,
                bloem,
                horvath,
                steutel_umbrella,
                category_h_only,
                bovine_colic,
                diff_dx_regurg,
                ileo_colic,
                mouse_title,
                animals_mesh_only,
            ],
            lexicons,
            study_params,
        )
        by_id = {r.master_id: r for r in screened}

        self.assertTrue(by_id["G_INDRIO"].included)
        self.assertEqual(by_id["G_INDRIO"].disorder_group, "Multi_Disorder_Overlap")

        self.assertTrue(by_id["G_BLOEM"].included)
        self.assertEqual(by_id["G_BLOEM"].disorder_group, "Dyschezia_Only")

        self.assertTrue(by_id["G_HORVATH"].included)
        self.assertEqual(by_id["G_HORVATH"].disorder_group, "Regurgitation_Only")

        self.assertTrue(by_id["G_STEUTEL"].included)
        self.assertEqual(by_id["G_STEUTEL"].disorder_group, "Multi_Disorder_Overlap")

        self.assertFalse(by_id["EXCL_CAT_H"].included)
        self.assertEqual(by_id["EXCL_CAT_H"].exclusion_reason, "no_core_disorder_focus")

        self.assertTrue(by_id["INC_BOVINE"].included)
        self.assertEqual(by_id["INC_BOVINE"].disorder_group, "Colic_Only")

        self.assertTrue(by_id["INC_DIFFDX"].included)
        self.assertEqual(by_id["INC_DIFFDX"].disorder_group, "Regurgitation_Only")

        self.assertFalse(by_id["EXCL_ILEOCOLIC"].included)
        self.assertEqual(by_id["EXCL_ILEOCOLIC"].exclusion_reason, "exclusion_neuro_congenital_surgical")

        self.assertFalse(by_id["EXCL_MOUSE"].included)
        self.assertEqual(by_id["EXCL_MOUSE"].exclusion_reason, "exclusion_animal_preclinical")

        self.assertFalse(by_id["EXCL_MESH_ANIM"].included)
        self.assertEqual(by_id["EXCL_MESH_ANIM"].exclusion_reason, "exclusion_animal_preclinical")

    def test_func_diarrhea_pediatric_enforcement_and_infectious_adult_exclusions(self) -> None:
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        study_params = load_study_params(DEFAULT_PROJECT_ROOT)

        adult_bowel = MergedRecord(
            master_id="ADULT_BOWEL",
            in_wos=True,
            source_origin="wos_only",
            title="Prevalence of Rome IV Functional Bowel Disorders Among Adults in the US, Canada, and the UK.",
            abstract="Survey of adults assessing functional diarrhea.",
            pub_year=2020,
            doc_type="Article",
            language="English",
        )
        adult_bare_fd = MergedRecord(
            master_id="ADULT_BARE_FD",
            in_wos=True,
            source_origin="wos_only",
            title="Increased psychological distress in patients with IBS compared with functional diarrhea.",
            abstract="Rome IV criteria define functional diarrhea as chronic loose stools.",
            author_keywords=["functional diarrhea", "rome iv"],
            pub_year=2021,
            doc_type="Article",
            language="English",
        )
        ped_fd = MergedRecord(
            master_id="PED_FD",
            in_wos=True,
            source_origin="wos_only",
            title="Functional Diarrhea in Children.",
            abstract="Functional diarrhea (FDr) is seen in toddlers and preschool children.",
            author_keywords=["functional diarrhea"],
            pub_year=2024,
            doc_type="Review",
            language="English",
        )
        inf_waste = MergedRecord(
            master_id="INF_WASTE",
            in_scopus=True,
            source_origin="scopus_only",
            title="Relationship analysis between household waste management and incidence of toddlers' diarrhea.",
            abstract="Flies transmit acute diarrhea among toddlers in villages with poor waste management.",
            pub_year=2022,
            doc_type="Article",
            language="English",
        )
        inf_ecoli = MergedRecord(
            master_id="INF_ECOLI",
            in_scopus=True,
            source_origin="scopus_only",
            title="Eae gene detection in E. coli from toddler diarrhea cases in Babylon province.",
            abstract="Enteropathogenic Escherichia coli strains in infectious diarrhea.",
            pub_year=2020,
            doc_type="Article",
            language="English",
        )
        transition_regurg = MergedRecord(
            master_id="INC_TRANSITION",
            in_wos=True,
            source_origin="wos_only",
            title="Do babies who regurgitate grow up to be adults with GERD complications?",
            abstract="Follow-up of infant regurgitation into adulthood.",
            pub_year=2006,
            doc_type="Article",
            language="English",
        )
        maternal_colic = MergedRecord(
            master_id="INC_MATERNAL",
            in_wos=True,
            source_origin="wos_only",
            title="Mothers' perception and management of abdominal colic in infants.",
            abstract="Infants with colic are often given herbal remedies by mothers.",
            mesh_terms=["Adult", "Mothers", "Colic", "Humans"],
            pub_year=2013,
            doc_type="Article",
            language="English",
        )
        savino_microbiome = MergedRecord(
            master_id="INC_SAVINO_ECOLI_KW",
            in_wos=True,
            source_origin="wos_only",
            title="Lactobacillus reuteri DSM 17938 in Infantile Colic: A Randomized, Double-Blind, Placebo-Controlled Trial.",
            abstract="Significant reduction in fecal Escherichia coli and crying time in breastfed infants with colic.",
            author_keywords=["infant colic", "escherichia coli", "gut microflora"],
            pub_year=2010,
            doc_type="Article",
            language="English",
        )

        screened, _ = screen_corpus(
            [
                adult_bowel,
                adult_bare_fd,
                ped_fd,
                inf_waste,
                inf_ecoli,
                transition_regurg,
                maternal_colic,
                savino_microbiome,
            ],
            lexicons,
            study_params,
        )
        by_id = {r.master_id: r for r in screened}

        self.assertFalse(by_id["ADULT_BOWEL"].included)
        self.assertEqual(by_id["ADULT_BOWEL"].exclusion_reason, "exclusion_adult_non_pediatric")

        self.assertFalse(by_id["ADULT_BARE_FD"].included)
        self.assertEqual(by_id["ADULT_BARE_FD"].exclusion_reason, "no_core_disorder_focus")

        self.assertTrue(by_id["PED_FD"].included)
        self.assertEqual(by_id["PED_FD"].disorder_group, "FuncDiarrhea_Only")

        self.assertFalse(by_id["INF_WASTE"].included)
        self.assertEqual(by_id["INF_WASTE"].exclusion_reason, "exclusion_infectious_diarrhea")

        self.assertFalse(by_id["INF_ECOLI"].included)
        self.assertEqual(by_id["INF_ECOLI"].exclusion_reason, "exclusion_infectious_diarrhea")

        self.assertTrue(by_id["INC_TRANSITION"].included)
        self.assertEqual(by_id["INC_TRANSITION"].disorder_group, "Regurgitation_Only")

        self.assertTrue(by_id["INC_MATERNAL"].included)
        self.assertEqual(by_id["INC_MATERNAL"].disorder_group, "Colic_Only")

        self.assertTrue(by_id["INC_SAVINO_ECOLI_KW"].included)
        self.assertEqual(by_id["INC_SAVINO_ECOLI_KW"].disorder_group, "Colic_Only")

    def test_cross_db_exact_title_doi_typo_flagged_as_borderline(self) -> None:
        wos = [
            CanonicalRecord(
                record_id="wos:gracia",
                source_db="wos",
                source_uid="WOS:G1",
                title="The influence of feeding method on infant regurgitation",
                pub_year=2026,
                doc_type="Article",
                doi="10.14238/pi66.3.2026.324-9",
                authors=["Gracia, Rachel", "Nurrachmawati, Irfiani"],
            )
        ]
        scopus = [
            CanonicalRecord(
                record_id="scopus:gracia",
                source_db="scopus",
                source_uid="2-s2.0-G1",
                title="The influence of feeding method on infant regurgitation",
                pub_year=2026,
                doc_type="Article",
                doi="10.14238/pi66.4.2026.324-9",
                authors=["Gracia R."],
            )
        ]
        merged, borderline, stats = deduplicate_records(wos, scopus)
        self.assertEqual(stats["unique_records"], 2)  # Never auto-merged across distinct DOIs
        self.assertEqual(len(borderline), 1)
        self.assertEqual(borderline[0]["manual_decision"], "REVIEW_DOI_TYPO")

    def test_v1_3_multidb_language_doc_type_age_and_rev01_to_rev04_guards(self) -> None:
        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        study_params = load_study_params(DEFAULT_PROJECT_ROOT)

        # 1) PubMed 'English Abstract' and non-English language override Scopus 'English'
        scopus_fr_base = MergedRecord(
            master_id="LANG_PM_ENG_ABS",
            in_scopus=True,
            source_origin="scopus_only",
            title="Infant regurgitation management; [Prise en charge]",
            abstract="Infant regurgitation is discussed. Infant regurgitation guidance.",
            pub_year=2023,
            doc_type="Review",
            doi="10.1000/fr.1",
            language="English",
        )
        pm_fr = {
            "pmid": "90001",
            "doi": "10.1000/fr.1",
            "language": "fre",
            "pubmed_pub_types": ["English Abstract", "Journal Article", "Review"],
        }
        # OpenAlex non-English overrides when PubMed missing
        scopus_es_oa = MergedRecord(
            master_id="LANG_OA_ES",
            in_scopus=True,
            source_origin="scopus_only",
            title="Treatment of infant colic; [Tratamiento del colico]",
            abstract="Infant colic trial summary.",
            pub_year=2021,
            doc_type="Article",
            doi="10.1000/es.1",
            language="English",
        )
        # Bilingual English confirmed by WoS or PubMed (without 'English Abstract') is preserved
        wos_en_bilingual = MergedRecord(
            master_id="LANG_WOS_EN_BI",
            in_wos=True,
            in_scopus=True,
            source_origin="both",
            title="Anti-colic massage in infants; [O efeito da massagem]",
            abstract="Infant colic trial in infants.",
            pub_year=2020,
            doc_type="Article",
            doi="10.1000/en.bi",
            language="English",
        )
        pm_en = {"pmid": "90002", "doi": "10.1000/en.bi", "language": "eng", "pubmed_pub_types": ["Journal Article"]}
        # REV-01: Scopus '; [...]' bilingual title with English metadata is NOT excluded solely by title syntax
        scopus_only_bilingual = MergedRecord(
            master_id="LANG_SC_BI_UNVERIFIED",
            in_scopus=True,
            source_origin="scopus_only",
            title="Infant colic features; [Full English text also published]",
            abstract="Infant colic features.",
            pub_year=2022,
            doc_type="Article",
            language="English",
        )

        enriched, _ = apply_enrichment(
            records=[scopus_fr_base, scopus_es_oa, wos_en_bilingual, scopus_only_bilingual],
            pubmed_by_pmid={"90001": pm_fr, "90002": pm_en},
            pubmed_by_doi={"10.1000/fr.1": pm_fr, "10.1000/en.bi": pm_en},
            openalex_by_doi={"10.1000/es.1": {"language": "es", "openalex_type": "article"}},
            crossref_by_doi={},
            lexicons=lexicons,
        )

        # 2) Doc types (PubMed Comment/Editorial/Historical/Handout + OpenAlex editorial vs paratext + RCT protection)
        pm_comment = MergedRecord(
            master_id="DT_COMMENT",
            in_wos=True,
            source_origin="wos_only",
            title="Infant colic commentary",
            pub_year=2020,
            doc_type="Article",
            language="English",
            pubmed_pub_types=["Journal Article", "Comment"],
        )
        pm_editorial = MergedRecord(
            master_id="DT_EDITORIAL",
            in_scopus=True,
            source_origin="scopus_only",
            title="Infant regurgitation editorial",
            pub_year=2006,
            doc_type="Review",
            language="English",
            pubmed_pub_types=["Comment", "Editorial"],
        )
        pm_historical = MergedRecord(
            master_id="DT_HISTORICAL",
            in_scopus=True,
            source_origin="scopus_only",
            title="50 Years Ago: Chronic Nonspecific Diarrhea",
            pub_year=2016,
            doc_type="Article",
            language="English",
            pubmed_pub_types=["Historical Article", "Journal Article"],
        )
        pm_handout = MergedRecord(
            master_id="DT_HANDOUT",
            in_scopus=True,
            source_origin="scopus_only",
            title="Infantile Colic: Recognition and Treatment",
            pub_year=2019,
            doc_type="Article",
            language="English",
            pubmed_pub_types=["Patient Education Handout"],
        )
        oa_editorial = MergedRecord(
            master_id="DT_OA_ED",
            in_wos=True,
            source_origin="wos_only",
            title="Infant colic perspectives",
            pub_year=2021,
            doc_type="Article",
            language="English",
            openalex_type="editorial",
        )
        oa_paratext_valid = MergedRecord(
            master_id="DT_OA_PARA",
            in_scopus=True,
            source_origin="scopus_only",
            title="Effectiveness of massaging in infantile colic",
            abstract="Infantile colic intervention study.",
            pub_year=2022,
            doc_type="Article",
            language="English",
            openalex_type="paratext",
        )
        pm_rct_protected = MergedRecord(
            master_id="DT_RCT_PROTECTED",
            in_wos=True,
            source_origin="wos_only",
            title="Trial of probiotics for infantile colic",
            pub_year=2021,
            doc_type="Article",
            language="English",
            pubmed_pub_types=["Randomized Controlled Trial", "Comment"],
        )

        # 3) REV-02 / REV-03: Age / Category H & in vitro / in silico guards vs Title+KW+MeSH early-life protection
        mesh_adolescent_only = MergedRecord(
            master_id="AGE_MESH_ADOL",
            in_wos=True,
            source_origin="wos_only",
            title="Prevalence of functional diarrhea in children and adolescents",
            abstract="Functional diarrhea in children aged 8-18 years.",
            mesh_terms=["Humans", "Child", "Adolescent", "Diarrhea"],
            pub_year=2025,
            doc_type="Article",
            language="English",
        )
        mesh_adolescent_infant_kw = MergedRecord(
            master_id="AGE_ADOL_INF_KW",
            in_wos=True,
            source_origin="wos_only",
            title="Pediatric functional gastrointestinal disorders cohort follow-up",
            abstract="Longitudinal cohort covering early onset and later childhood. Infantile colic occurred early.",
            author_keywords=["infant", "infantile colic"],
            mesh_terms=["Humans", "Adolescent", "Colic"],
            pub_year=2022,
            doc_type="Article",
            language="English",
        )
        invitro_study = MergedRecord(
            master_id="INVITRO_FD",
            in_wos=True,
            source_origin="wos_only",
            title="Effects of prebiotics in vitro on microbiota in functional diarrhea in children",
            abstract="In vitro fermentation of toddler diarrhea stools.",
            pub_year=2023,
            doc_type="Article",
            language="English",
        )
        insilico_study = MergedRecord(
            master_id="INSILICO_COLIC",
            in_wos=True,
            source_origin="wos_only",
            title="In silico modeling of infant colic microbiome metabolites",
            abstract="Computational simulation of infantile colic metabolic fluxes.",
            pub_year=2024,
            doc_type="Article",
            language="English",
        )
        infancy_to_adol_followup = MergedRecord(
            master_id="AGE_INFANCY_FOLLOWUP",
            in_wos=True,
            source_origin="wos_only",
            title="Associations of Colic and Excessive Crying in Infancy with Food Allergy Outcomes in Childhood and Adolescence",
            abstract="Prospective cohort of infant colic and excessive crying. Infantile colic was assessed at 3 months.",
            mesh_terms=["Humans", "Infant", "Colic", "Prospective Studies"],
            pub_year=2020,
            doc_type="Article",
            language="English",
        )

        # 4) REV-01 / REV-04 lexicon & boundary checks (no surgical abstract fallback)
        rescue_exc_crying = MergedRecord(
            master_id="FN_EXC_CRYING",
            in_wos=True,
            source_origin="wos_only",
            title="The Excessively Crying Infant: Etiology and Treatment",
            abstract="Management of excessive crying in the first months of life.",
            pub_year=2010,
            doc_type="Review",
            language="English",
        )
        rescue_phys_ger = MergedRecord(
            master_id="FN_PHYS_GER",
            in_wos=True,
            source_origin="wos_only",
            title="Gastro-oesophageal reflux disease in infancy: guideline review",
            abstract="Physiological gastro-oesophageal reflux in infancy is common. Physiological gastro-oesophageal reflux resolves spontaneously.",
            pub_year=2019,
            doc_type="Review",
            language="English",
        )
        bare_3_ctx_colic = MergedRecord(
            master_id="FN_3_CTX",
            in_wos=True,
            source_origin="wos_only",
            title="Factors associated with defecation patterns in 0-24-month-old children",
            abstract="Presence of colic symptoms was recorded. Colic frequency correlated with stooling. Colic resolved by 4 months.",
            pub_year=2015,
            doc_type="Article",
            language="English",
        )
        stay_excl_2_ctx = MergedRecord(
            master_id="FN_2_CTX_STAY_EXCL",
            in_wos=True,
            source_origin="wos_only",
            title="Longitudinal IgE sensitization from prenatal stage to the first year of life",
            abstract="We briefly recorded colic at 3 months. Secondary colic note was unadjusted.",
            pub_year=2021,
            doc_type="Article",
            language="English",
        )
        rev04_acid_regurg = MergedRecord(
            master_id="REV04_ACID_REGURG",
            in_wos=True,
            source_origin="wos_only",
            title="Acid regurgitation episodes during pediatric pH-impedance",
            abstract="Pathological acid reflux monitoring in newborn neonates.",
            mesh_terms=["Humans", "Infant, Newborn"],
            pub_year=2018,
            doc_type="Article",
            language="English",
        )
        rev04_abs_ped_only = MergedRecord(
            master_id="REV04_ABS_PED_ONLY",
            in_wos=True,
            source_origin="wos_only",
            title="Crying and regurgitating episodes in clinical referral",
            abstract="We observed infants during ambulatory visits.",
            pub_year=2022,
            doc_type="Article",
            language="English",
        )
        rev04_umb_negated = MergedRecord(
            master_id="REV04_UMB_NEG",
            in_wos=True,
            source_origin="wos_only",
            title="Functional gastrointestinal disorders in infants",
            abstract=(
                "Infantile colic was prospectively evaluated across three primary pediatric outpatient cohorts over twenty-four months. "
                "Patients with regurgitation were excluded from enrollment."
            ),
            mesh_terms=["Humans", "Infant"],
            pub_year=2021,
            doc_type="Article",
            language="English",
        )
        rev04_human_piglet = MergedRecord(
            master_id="REV04_HUMAN_PIGLET",
            in_wos=True,
            source_origin="wos_only",
            title="Probiotic effects in infantile colic: translational insights",
            abstract="Unlike neonatal piglet models, this randomized human trial enrolled breastfed infants with infantile colic.",
            mesh_terms=["Humans", "Infant", "Colic"],
            pub_year=2021,
            doc_type="Article",
            language="English",
        )

        all_cases = enriched + [
            pm_comment,
            pm_editorial,
            pm_historical,
            pm_handout,
            oa_editorial,
            oa_paratext_valid,
            pm_rct_protected,
            mesh_adolescent_only,
            mesh_adolescent_infant_kw,
            invitro_study,
            insilico_study,
            infancy_to_adol_followup,
            rescue_exc_crying,
            rescue_phys_ger,
            bare_3_ctx_colic,
            stay_excl_2_ctx,
            rev04_acid_regurg,
            rev04_abs_ped_only,
            rev04_umb_negated,
            rev04_human_piglet,
        ]
        screened, _ = screen_corpus(all_cases, lexicons, study_params)
        by_id = {r.master_id: r for r in screened}

        self.assertFalse(by_id["LANG_PM_ENG_ABS"].included)
        self.assertEqual(by_id["LANG_PM_ENG_ABS"].exclusion_reason, "non_english_language")
        self.assertFalse(by_id["LANG_OA_ES"].included)
        self.assertEqual(by_id["LANG_OA_ES"].exclusion_reason, "non_english_language")
        self.assertTrue(by_id["LANG_WOS_EN_BI"].included)
        self.assertTrue(by_id["LANG_SC_BI_UNVERIFIED"].included)

        for eid in ("DT_COMMENT", "DT_EDITORIAL", "DT_HISTORICAL", "DT_HANDOUT", "DT_OA_ED"):
            self.assertFalse(by_id[eid].included, eid)
            self.assertEqual(by_id[eid].exclusion_reason, "excluded_document_type", eid)
        self.assertTrue(by_id["DT_OA_PARA"].included)
        self.assertTrue(by_id["DT_RCT_PROTECTED"].included)

        self.assertFalse(by_id["AGE_MESH_ADOL"].included)
        self.assertEqual(by_id["AGE_MESH_ADOL"].exclusion_reason, "exclusion_older_child_category_h")
        self.assertTrue(by_id["AGE_ADOL_INF_KW"].included)
        self.assertEqual(by_id["AGE_ADOL_INF_KW"].disorder_group, "Multi_Disorder_Overlap")
        self.assertFalse(by_id["INVITRO_FD"].included)
        self.assertEqual(by_id["INVITRO_FD"].exclusion_reason, "exclusion_animal_preclinical")
        self.assertFalse(by_id["INSILICO_COLIC"].included)
        self.assertEqual(by_id["INSILICO_COLIC"].exclusion_reason, "exclusion_animal_preclinical")
        self.assertTrue(by_id["AGE_INFANCY_FOLLOWUP"].included)

        self.assertTrue(by_id["FN_EXC_CRYING"].included)
        self.assertEqual(by_id["FN_EXC_CRYING"].disorder_group, "Colic_Only")
        self.assertTrue(by_id["FN_PHYS_GER"].included)
        self.assertEqual(by_id["FN_PHYS_GER"].disorder_group, "Regurgitation_Only")
        self.assertFalse(by_id["FN_3_CTX"].included)
        self.assertEqual(by_id["FN_3_CTX"].exclusion_reason, "no_core_disorder_focus")
        self.assertFalse(by_id["FN_2_CTX_STAY_EXCL"].included)
        self.assertEqual(by_id["FN_2_CTX_STAY_EXCL"].exclusion_reason, "no_core_disorder_focus")

        self.assertFalse(by_id["REV04_ACID_REGURG"].included)
        self.assertEqual(by_id["REV04_ACID_REGURG"].exclusion_reason, "no_core_disorder_focus")
        self.assertFalse(by_id["REV04_ABS_PED_ONLY"].included)
        self.assertEqual(by_id["REV04_ABS_PED_ONLY"].exclusion_reason, "no_core_disorder_focus")
        self.assertTrue(by_id["REV04_UMB_NEG"].included)
        self.assertTrue(by_id["REV04_UMB_NEG"].has_colic)
        self.assertFalse(by_id["REV04_UMB_NEG"].has_regurgitation)
        self.assertEqual(by_id["REV04_UMB_NEG"].disorder_group, "Multi_Disorder_Overlap")
        self.assertTrue(by_id["REV04_HUMAN_PIGLET"].included)
        self.assertEqual(by_id["REV04_HUMAN_PIGLET"].disorder_group, "Colic_Only")


if __name__ == "__main__":
    unittest.main()
