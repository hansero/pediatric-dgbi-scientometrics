"""Unit and integration tests for API clients, parsers, standardization, and secret masking."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config_loader import DEFAULT_PROJECT_ROOT, load_lexicons
from src.ingest.metadata_standardizer import normalize_country, normalize_keyword, standardize_record
from src.ingest.phase1_audit import verify_raw_exports
from src.ingest.scopus_api import ScopusSearchClient
from src.ingest.scopus_parser import parse_scopus_csv, parse_scopus_jsonl
from src.ingest.wos_api import WosStarterClient
from src.ingest.wos_parser import parse_wos_jsonl, parse_wos_plain_text
from src.models import CanonicalRecord, normalize_doi, normalize_pmid
from src.utils.http_client import EnvSettings, HttpClientError, RateLimitedHttpClient, mask_secrets


class _FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeSession:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: float = 30.0) -> _FakeHttpResponse:
        self.calls.append({"url": url, "params": params or {}, "headers": headers or {}, "timeout": timeout})
        return self.handler(url, params or {}, headers or {})


class TestApiClientsAndParsers(unittest.TestCase):
    """Verify mock API clients, secret redaction, parsers, and standardizer."""

    def test_secret_masking_on_http_error_and_env_repr(self) -> None:
        secret = "SUPER_SECRET_KEY_12345"
        settings = EnvSettings(wos_api_key=secret, scopus_api_key="SCOPUS_SECRET_999")
        self.assertNotIn(secret, repr(settings))
        self.assertNotIn("SCOPUS_SECRET_999", repr(settings))

        def _err_handler(url: str, params: dict[str, Any], headers: dict[str, str]) -> _FakeHttpResponse:
            return _FakeHttpResponse(400, {"error": f"bad key {secret}"})

        client = RateLimitedHttpClient(
            min_interval_sec=0.0,
            max_retries=0,
            secrets=[secret],
            session=_FakeSession(_err_handler),  # type: ignore[arg-type]
        )
        with self.assertRaises(HttpClientError) as ctx:
            client.get_json("https://api.example.com/test?api_key=RAW_PARAM_SECRET", params={"q": "x"})
        err_msg = str(ctx.exception)
        self.assertNotIn(secret, err_msg)
        self.assertNotIn("RAW_PARAM_SECRET", err_msg)
        self.assertIn("***", mask_secrets("https://x?api_key=abc123&k=1"))

    def test_wos_client_pagination(self) -> None:
        def _wos_handler(url: str, params: dict[str, Any], headers: dict[str, str]) -> _FakeHttpResponse:
            page = int(params["page"])
            if page == 1:
                return _FakeHttpResponse(
                    200,
                    {
                        "metadata": {"total": 3, "page": 1, "limit": 2},
                        "hits": [
                            {"uid": "WOS:1", "title": "Paper 1", "source": {"publishYear": 2020}},
                            {"uid": "WOS:2", "title": "Paper 2", "source": {"publishYear": 2021}},
                        ],
                    },
                )
            return _FakeHttpResponse(
                200,
                {
                    "metadata": {"total": 3, "page": 2, "limit": 2},
                    "hits": [
                        {"uid": "WOS:3", "title": "Paper 3", "source": {"publishYear": 2022}},
                    ],
                },
            )

        http = RateLimitedHttpClient(min_interval_sec=0.0, session=_FakeSession(_wos_handler))  # type: ignore[arg-type]
        client = WosStarterClient(http_client=http, api_key="wos-test-key")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "wos.jsonl"
            stats = client.fetch_all_documents('TS=("infant dyschezia")', out_path, page_size=2)
            self.assertEqual(stats["total_reported"], 3)
            self.assertEqual(stats["records_written"], 3)
            self.assertEqual(stats["pages_fetched"], 2)
            records = parse_wos_jsonl(out_path)
            self.assertEqual([r.source_uid for r in records], ["WOS:1", "WOS:2", "WOS:3"])

    def test_scopus_client_complete_401_fallback_to_standard_and_pagination(self) -> None:
        def _scopus_handler(url: str, params: dict[str, Any], headers: dict[str, str]) -> _FakeHttpResponse:
            if params.get("view") == "COMPLETE":
                return _FakeHttpResponse(401, {"service-error": {"status": {"statusCode": "AUTHORIZATION_ERROR"}}})
            start = int(params["start"])
            if start == 0:
                return _FakeHttpResponse(
                    200,
                    {
                        "search-results": {
                            "opensearch:totalResults": "3",
                            "entry": [
                                {"eid": "2-s2.0-1", "dc:title": "Scopus 1", "prism:coverDate": "2020-01-01", "citedby-count": "5"},
                                {"eid": "2-s2.0-2", "dc:title": "Scopus 2", "prism:coverDate": "2021-05-01", "citedby-count": "2"},
                            ],
                        }
                    },
                )
            return _FakeHttpResponse(
                200,
                {
                    "search-results": {
                        "opensearch:totalResults": "3",
                        "entry": [
                            {"eid": "2-s2.0-3", "dc:title": "Scopus 3", "prism:coverDate": "2023-03-01", "citedby-count": "0"},
                        ],
                    }
                },
            )

        http = RateLimitedHttpClient(min_interval_sec=0.0, session=_FakeSession(_scopus_handler))  # type: ignore[arg-type]
        client = ScopusSearchClient(http_client=http, api_key="sc-test-key", preferred_view="COMPLETE")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "scopus.jsonl"
            stats = client.fetch_all_documents('TITLE-ABS-KEY("infant dyschezia")', out_path, page_size=2)
            self.assertEqual(client.effective_view, "STANDARD")
            self.assertEqual(stats["effective_view"], "STANDARD")
            self.assertEqual(stats["records_written"], 3)
            records = parse_scopus_jsonl(out_path)
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0].tc_scopus, 5)

    def test_parsers_and_metadata_standardizer(self) -> None:
        self.assertEqual(normalize_doi("https://doi.org/10.1053/J.GASTRO.2016.02.016."), "10.1053/j.gastro.2016.02.016")
        self.assertEqual(normalize_pmid("PMID: 0027144631"), "27144631")

        lexicons = load_lexicons(DEFAULT_PROJECT_ROOT)
        c_map = {str(k).lower(): str(v) for k, v in lexicons["country_normalization"].items()}
        self.assertEqual(normalize_country("England", c_map), "United Kingdom")
        self.assertEqual(normalize_country("Peoples R China", c_map), "China")
        self.assertEqual(normalize_country("Turkey", c_map), "Türkiye")
        self.assertEqual(normalize_keyword("Infantile Colic", lexicons["keyword_thesaurus"]), "infant colic")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wos_dir = root / "data" / "raw" / "wos"
            sc_dir = root / "data" / "raw" / "scopus"
            wos_dir.mkdir(parents=True)
            sc_dir.mkdir(parents=True)

            wos_jsonl = wos_dir / "wos_api_export.jsonl"
            wos_jsonl.write_text(
                json.dumps(
                    {
                        "uid": "WOS:0001",
                        "title": "  L. reuteri in infantile colic  ",
                        "types": ["Article"],
                        "source": {"sourceTitle": "PEDIATRICS", "publishYear": 2020},
                        "names": {"authors": [{"displayName": "Savino, F."}]},
                        "citations": [{"db": "WOS", "count": 40}],
                        "identifiers": {"doi": "https://doi.org/10.1542/peds.2020", "pmid": "123456"},
                        "keywords": {"authorKeywords": ["Infantile Colic", "L. reuteri"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            sc_jsonl = sc_dir / "scopus_api_export.jsonl"
            sc_jsonl.write_text(
                json.dumps(
                    {
                        "eid": "2-s2.0-850",
                        "dc:title": "Infant dyschezia study",
                        "prism:publicationName": "JPGN",
                        "prism:coverDate": "2023-05-01",
                        "prism:doi": "10.1002/jpn3.1",
                        "pubmed-id": "654321",
                        "citedby-count": "12",
                        "subtypeDescription": "Article",
                        "dc:creator": "Hyman P.",
                        "affiliation": {"affilname": "UCL", "affiliation-country": "England"},
                        "openaccessFlag": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            wos_recs = parse_wos_jsonl(wos_jsonl)
            sc_recs = parse_scopus_jsonl(sc_jsonl)
            self.assertEqual(len(wos_recs), 1)
            self.assertEqual(wos_recs[0].doi, "10.1542/peds.2020")
            self.assertEqual(sc_recs[0].countries, ["England"])

            std_sc = standardize_record(sc_recs[0], lexicons)
            self.assertEqual(std_sc.countries, ["United Kingdom"])
            std_wos = standardize_record(wos_recs[0], lexicons)
            self.assertEqual(std_wos.author_keywords, ["infant colic", "limosilactobacillus reuteri"])

            # Verify TXT and CSV parsers too
            txt_path = root / "sample.txt"
            txt_path.write_text(
                "FN Clarivate\nVR 1.0\nTI Test\nDT Article\nPY 2019\nTC 3\nDI 10.1/abc\nUT WOS:9\nER\nEF\n",
                encoding="utf-8",
            )
            self.assertEqual(len(parse_wos_plain_text(txt_path)), 1)

            csv_path = root / "sample.csv"
            csv_path.write_text(
                'Authors,Title,Year,Cited by,DOI,Abstract,Document Type,Funding Details\n"A, B",CSV Test,2018,7,10.1/def,Abs,Article,None\n',
                encoding="utf-8-sig",
            )
            self.assertEqual(len(parse_scopus_csv(csv_path)), 1)

            # Verify Gate 1 passes with JSONL API exports
            report = verify_raw_exports(root, update_log=True)
            self.assertEqual(report["gate_1_status"], "READY")
            self.assertTrue(report["same_calendar_day_check"]["passed"])

    def test_full_record_wos_txt_scopus_csv_parsers_and_same_utc_day_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wos_dir = root / "data" / "raw" / "wos"
            sc_dir = root / "data" / "raw" / "scopus"
            wos_dir.mkdir(parents=True)
            sc_dir.mkdir(parents=True)

            # Leftover API files should be archived when TXT/CSV are present (never double-counted)
            (wos_dir / "wos_api_export.jsonl").write_text('{"uid":"WOS:OLD","title":"Old"}\n', encoding="utf-8")
            (sc_dir / "scopus_api_export.jsonl").write_text('{"eid":"2-s2.0-OLD","dc:title":"Old"}\n', encoding="utf-8")

            wos_txt = wos_dir / "savedrecs.txt"
            wos_txt.write_text(
                "FN Clarivate Analytics Web of Science\n"
                "VR 1.0\n"
                "PT J\n"
                "AU Smith, J\n"
                "AF Smith, Jane\n"
                "   Silva, Paulo\n"
                "TI Infant colic multicenter trial\n"
                "DT Article; Early Access\n"
                "AB Randomized trial of infant colic.\n"
                "DE infant colic; probiotics\n"
                "ID KEYWORD_PLUS_SHOULD_NOT_LOAD\n"
                "C1 [Smith, Jane] Childrens Hosp, Boston, MA 02115 USA.\n"
                "   [Silva, Paulo] Univ Sao Paulo, Sao Paulo, Brazil.\n"
                "FU Danone Nutricia\n"
                "FX Supported by Danone Nutricia Research.\n"
                "OA gold\n"
                "EA DEC 2025\n"
                "TC 19\n"
                "DI 10.1000/wos.full\n"
                "UT WOS:0099\n"
                "ER\n"
                "PT J\n"
                "AU Jones, M\n"
                "TI Companion full-year record\n"
                "DT Article\n"
                "AB Companion abstract.\n"
                "PY 2024\n"
                "TC 4\n"
                "DI 10.1000/wos.full.2\n"
                "UT WOS:0100\n"
                "ER\n"
                "EF\n",
                encoding="utf-8",
            )
            wos_recs = parse_wos_plain_text(wos_txt)
            self.assertEqual(len(wos_recs), 2)
            r = wos_recs[0]
            self.assertEqual(r.authors, ["Smith, Jane", "Silva, Paulo"])
            self.assertEqual(r.pub_year, 2025)
            self.assertEqual(r.countries, ["United States", "Brazil"])
            self.assertTrue(r.open_access)
            self.assertEqual(r.author_keywords, ["infant colic", "probiotics"])
            self.assertEqual(len(r.funding_texts), 2)

            sc_csv = sc_dir / "scopus_export.csv"
            sc_csv.write_text(
                "Authors,Title,Year,Cited by,DOI,Abstract,Affiliations,Author Keywords,Document Type,Funding Details,Funding Texts,Open Access,EID\n"
                '"Savino F.; Ceratto S.",Infant regurgitation cohort,2024,11,10.1000/sc.full,"[No abstract available]","Hospital A, Rome, Italy; Clinic B, Utrecht, Netherlands","infant regurgitation; probiotics",Article,BioGaia AB,Sponsored by BioGaia,All Open Access; Gold Open Access,2-s2.0-999\n',
                encoding="utf-8-sig",
            )
            sc_recs = parse_scopus_csv(sc_csv)
            self.assertEqual(len(sc_recs), 1)
            sr = sc_recs[0]
            self.assertEqual(sr.authors, ["Savino F.", "Ceratto S."])
            self.assertIsNone(sr.abstract)
            self.assertEqual(sr.countries, ["Italy", "Netherlands"])
            self.assertTrue(sr.open_access)
            self.assertEqual(sr.funding_texts, ["BioGaia AB", "Sponsored by BioGaia"])

            # 23-minute cross-midnight window in UTC+3 (both 2026-11-20 in UTC: 20:40Z and 21:03Z)
            t1 = datetime(2026, 11, 20, 20, 40, 0, tzinfo=timezone.utc).timestamp()
            t2 = datetime(2026, 11, 20, 21, 3, 0, tzinfo=timezone.utc).timestamp()
            os.utime(sc_csv, (t1, t1))
            os.utime(wos_txt, (t2, t2))

            summary = verify_raw_exports(root, update_log=True)
            self.assertEqual(summary["gate_1_status"], "READY", msg=f"Issues: {summary['issues']}")
            self.assertEqual(summary["wos_total_records"], 2)
            self.assertEqual(summary["scopus_total_records"], 1)
            self.assertEqual(len(summary["archived_api_files"]["wos"]), 1)
            self.assertEqual(len(summary["archived_api_files"]["scopus"]), 1)
            self.assertTrue(summary["same_calendar_day_check"]["passed"])


if __name__ == "__main__":
    unittest.main()
