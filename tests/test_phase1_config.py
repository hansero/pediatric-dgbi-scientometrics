"""Unit and functional tests for Phase 1 configuration and raw export auditing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config_loader import (
    DEFAULT_PROJECT_ROOT,
    load_gold_recall_set,
    load_queries,
    validate_all_configs,
)
from src.ingest.phase1_audit import record_pilot_hits, verify_raw_exports


class TestPhase1ConfigsAndAudit(unittest.TestCase):
    """Test suite for Phase 1 configs, queries, gold recall set, and audit utilities."""

    def test_validate_all_configs_passes(self) -> None:
        report = validate_all_configs(DEFAULT_PROJECT_ROOT)
        self.assertTrue(report["valid"], msg=f"Config errors: {report['errors']}")
        self.assertGreaterEqual(report["compiled_regex_count"], 50)
        self.assertEqual(report["wos_pilot_block_count"], 5)
        self.assertEqual(report["scopus_pilot_block_count"], 5)

    def test_queries_preserve_operator_dialects_and_key_terms(self) -> None:
        queries = load_queries(DEFAULT_PROJECT_ROOT)
        wos_full = queries["wos"]["full_query"]
        wos_api = queries["wos"]["api_full_query"]
        scopus_full = queries["scopus"]["full_query"]
        scopus_api = queries["scopus"]["api_full_query"]

        for q in (wos_full, wos_api):
            self.assertIn("infant* distress syndrome", q)
            self.assertIn("posset*", q)
            self.assertIn("toddler* NEAR/2 diarrh*", q)
            self.assertIn("preterm infant*", q)
            self.assertNotRegex(q, r"\bW/\d+")

        self.assertNotIn("WC=", wos_api)

        for q in (scopus_full, scopus_api):
            self.assertIn("infant* distress syndrome", q)
            self.assertIn("posset*", q)
            self.assertIn("toddler* W/2 diarrh*", q)
            self.assertIn("preterm infant*", q)
            self.assertNotRegex(q, r"\bNEAR/\d+")
            self.assertLess(q.index("PUBYEAR > 2005"), q.index("AND NOT"))

    def test_gold_recall_set_has_36_unique_articles_across_5_groups(self) -> None:
        rows = load_gold_recall_set(DEFAULT_PROJECT_ROOT)
        self.assertEqual(len(rows), 36)
        pmids = {r["pmid"].strip() for r in rows}
        dois = {r["doi"].strip().lower() for r in rows}
        self.assertEqual(len(pmids), 36)
        self.assertEqual(len(dois), 36)
        groups = {r["expected_group"].strip() for r in rows}
        self.assertEqual(
            groups,
            {
                "Multi_Disorder_Overlap",
                "Colic_Only",
                "Regurgitation_Only",
                "Dyschezia_Only",
                "FuncDiarrhea_Only",
            },
        )

    def test_verify_raw_exports_and_record_pilot_on_temp_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wos_dir = root / "data" / "raw" / "wos"
            scopus_dir = root / "data" / "raw" / "scopus"
            wos_dir.mkdir(parents=True)
            scopus_dir.mkdir(parents=True)

            sample_wos = (
                "FN Clarivate Analytics Web of Science\n"
                "VR 1.0\n"
                "PT J\n"
                "AU Savino, F\n"
                "TI Sample infant colic trial\n"
                "DT Article\n"
                "AB Randomized trial of L. reuteri in infant colic.\n"
                "FU BioGaia AB\n"
                "FX Supported by BioGaia.\n"
                "TC 42\n"
                "PY 2020\n"
                "DI 10.1000/test.wos.1\n"
                "ER\n"
                "EF\n"
            )
            (wos_dir / "wos_001.txt").write_text(sample_wos, encoding="utf-8")

            sample_scopus = (
                "Authors,Title,Year,Cited by,DOI,Abstract,Document Type,Funding Details\n"
                '"Hyman, P.E.",Infant dyschezia,2009,35,10.1000/test.scopus.1,"Straining in healthy infants.",Article,"None"\n'
            )
            (scopus_dir / "scopus_all.csv").write_text(sample_scopus, encoding="utf-8-sig")

            record_pilot_hits(
                root,
                db="wos",
                block_counts={
                    "block_1_colic_ids": 100,
                    "block_2_regurgitation": 50,
                    "block_3_dyschezia": 10,
                    "block_4_functional_diarrhea": 15,
                    "block_5_dgbi_umbrella": 25,
                },
                final_hits=160,
                notes="temp pilot",
            )

            summary = verify_raw_exports(root, update_log=True)
            self.assertEqual(summary["gate_1_status"], "READY")
            self.assertEqual(summary["wos_total_records"], 1)
            self.assertEqual(summary["scopus_total_records"], 1)
            self.assertTrue(summary["same_calendar_day_check"]["passed"])

            log_data = json.loads((root / "data" / "raw" / "search_execution_log.json").read_text(encoding="utf-8"))
            self.assertEqual(log_data["gate_1_status"], "READY")
            self.assertEqual(log_data["wos_final_hits"], 160)


if __name__ == "__main__":
    unittest.main()
