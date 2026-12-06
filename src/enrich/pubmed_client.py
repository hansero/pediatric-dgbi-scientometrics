"""NCBI PubMed E-Utilities enrichment client and XML metadata parser."""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from typing import Any

from src.models import normalize_doi, normalize_pmid
from src.utils.http_client import HttpClientError, RateLimitedHttpClient

logger = logging.getLogger(__name__)


def parse_pubmed_article_xml(article_elem: ET.Element) -> dict[str, Any]:
    """Extract structured clinical, MeSH, registry, grant, and CoI metadata from `<PubmedArticle>`."""
    pmid = normalize_pmid(article_elem.findtext(".//MedlineCitation/PMID"))
    doi: str | None = None
    for aid in article_elem.findall(".//PubmedData/ArticleIdList/ArticleId"):
        if (aid.get("IdType") or "").lower() == "doi" and aid.text:
            doi = normalize_doi(aid.text)
            if doi:
                break

    title_elem = article_elem.find(".//Article/ArticleTitle")
    title = " ".join("".join(title_elem.itertext()).split()) if title_elem is not None else ""

    abstract_parts = [
        " ".join("".join(elem.itertext()).split())
        for elem in article_elem.findall(".//Article/Abstract/AbstractText")
    ]
    abstract = " ".join(p for p in abstract_parts if p).strip() or None

    languages = [
        " ".join(elem.text.split())
        for elem in article_elem.findall(".//Article/Language")
        if elem.text and elem.text.strip()
    ]

    authors: list[str] = []
    affiliations: list[str] = []
    seen_affils: set[str] = set()
    for auth in article_elem.findall(".//AuthorList/Author"):
        last = (auth.findtext("LastName") or "").strip()
        fore = (auth.findtext("ForeName") or "").strip()
        coll = (auth.findtext("CollectiveName") or "").strip()
        if last:
            authors.append(f"{last}, {fore}".strip(", "))
        elif coll:
            authors.append(coll)
        for aff_elem in auth.findall(".//AffiliationInfo/Affiliation"):
            aff_text = " ".join((aff_elem.text or "").split())
            if aff_text and aff_text not in seen_affils:
                seen_affils.add(aff_text)
                affiliations.append(aff_text)

    pub_types = [
        " ".join(elem.text.split())
        for elem in article_elem.findall(".//PublicationTypeList/PublicationType")
        if elem.text and elem.text.strip()
    ]
    mesh_terms = [
        " ".join(elem.text.split())
        for elem in article_elem.findall(".//MeshHeadingList/MeshHeading/DescriptorName")
        if elem.text and elem.text.strip()
    ]
    pubmed_keywords = [
        " ".join("".join(elem.itertext()).split())
        for elem in article_elem.findall(".//KeywordList/Keyword")
        if "".join(elem.itertext()).strip()
    ]

    trial_ids: list[str] = []
    for db_elem in article_elem.findall(".//DataBankList/DataBank"):
        db_name = (db_elem.findtext("DataBankName") or "").strip()
        for acc in db_elem.findall(".//AccessionNumberList/AccessionNumber"):
            acc_val = (acc.text or "").strip()
            if acc_val:
                trial_ids.append(f"{db_name}:{acc_val}" if db_name else acc_val)

    grants: list[str] = []
    for gr_elem in article_elem.findall(".//GrantList/Grant"):
        agency = (gr_elem.findtext("Agency") or "").strip()
        country = (gr_elem.findtext("Country") or "").strip()
        grant_id = (gr_elem.findtext("GrantID") or "").strip()
        label = " | ".join(part for part in (agency, country, grant_id) if part)
        if label:
            grants.append(label)

    coi_elem = article_elem.find(".//CoiStatement")
    coi_statement = " ".join("".join(coi_elem.itertext()).split()) if coi_elem is not None else None

    is_retracted = any("retracted publication" in pt.lower() for pt in pub_types)

    return {
        "pmid": pmid,
        "doi": doi,
        "title": title,
        "abstract": abstract,
        "language": languages[0] if languages else None,
        "authors": authors,
        "affiliations": affiliations,
        "pubmed_pub_types": pub_types,
        "mesh_terms": mesh_terms,
        "pubmed_keywords": pubmed_keywords,
        "trial_registry_ids": trial_ids,
        "pubmed_grants": grants,
        "coi_statement": coi_statement or None,
        "is_retracted": is_retracted,
    }


def parse_pubmed_efetch_xml(xml_text: str) -> list[dict[str, Any]]:
    """Parse an NCBI `efetch` XML response payload containing 0+ `<PubmedArticle>` items."""
    if not xml_text or not xml_text.strip():
        return []
    root = ET.fromstring(xml_text)
    return [parse_pubmed_article_xml(art) for art in root.findall(".//PubmedArticle")]


class PubMedEnrichmentClient:
    """Client for NCBI PubMed E-Utilities API with SQLite caching."""

    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(
        self,
        http_client: RateLimitedHttpClient,
        email: str = "",
        api_key: str = "",
        tool: str = "pediatric_dgbi_bibliometrics",
    ) -> None:
        self.http_client = http_client
        self.email = email
        self.api_key = api_key
        self.tool = tool

    def _base_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"tool": self.tool}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _resolve_doi_batch(self, dois: list[str]) -> list[str]:
        if not dois:
            return []
        term = " OR ".join(f'"{doi}"[AID]' for doi in dois)
        params = {
            **self._base_params(),
            "db": "pubmed",
            "term": term,
            "retmax": max(50, len(dois) * 2),
            "retmode": "json",
        }
        try:
            data = self.http_client.get_json(
                f"{self.BASE_URL}/esearch.fcgi",
                params=params,
                cache_namespace="pubmed_esearch_doi",
            )
            return [str(i) for i in (data.get("esearchresult") or {}).get("idlist") or []]
        except HttpClientError as exc:
            if len(dois) <= 1:
                logger.warning("Skipping DOI PubMed esearch failure (%s): %s", dois, exc)
                return []
            mid = len(dois) // 2
            return self._resolve_doi_batch(dois[:mid]) + self._resolve_doi_batch(dois[mid:])

    def resolve_pmids_from_dois(self, dois: list[str], batch_size: int = 15) -> list[str]:
        """Resolve PubMed IDs for a list of DOIs using batched `[AID]` searches."""
        clean_dois = sorted(
            {
                d
                for d in dois
                if d and '"' not in d and " " not in d and len(d) < 120
            }
        )
        resolved_pmids: list[str] = []
        seen: set[str] = set()
        for idx in range(0, len(clean_dois), batch_size):
            batch = clean_dois[idx : idx + batch_size]
            for pid in self._resolve_doi_batch(batch):
                norm = normalize_pmid(pid)
                if norm and norm not in seen:
                    seen.add(norm)
                    resolved_pmids.append(norm)
        return resolved_pmids

    def fetch_pubmed_metadata(
        self,
        pmids: list[str],
        batch_size: int = 100,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Fetch full XML metadata for PMIDs and index by both `pmid` and `doi`."""
        clean_pmids = sorted({p for p in (normalize_pmid(x) for x in pmids) if p})
        by_pmid: dict[str, dict[str, Any]] = {}
        by_doi: dict[str, dict[str, Any]] = {}

        for idx in range(0, len(clean_pmids), batch_size):
            batch = clean_pmids[idx : idx + batch_size]
            params = {
                **self._base_params(),
                "db": "pubmed",
                "id": ",".join(batch),
                "retmode": "xml",
            }
            xml_text = self.http_client.get_text(
                f"{self.BASE_URL}/efetch.fcgi",
                params=params,
                cache_namespace="pubmed_efetch_xml",
            )
            for parsed in parse_pubmed_efetch_xml(xml_text):
                if parsed.get("pmid"):
                    by_pmid[parsed["pmid"]] = parsed
                if parsed.get("doi"):
                    by_doi[parsed["doi"]] = parsed

        return by_pmid, by_doi

    def fetch_annual_pediatric_baseline(
        self,
        start_year: int,
        end_year: int,
        base_query: str,
    ) -> list[dict[str, Any]]:
        """Query total annual English infant/preschool PubMed counts for denominator normalization."""
        rows: list[dict[str, Any]] = []
        for year in range(start_year, end_year + 1):
            term = f"({base_query}) AND {year}[DP]"
            params = {
                **self._base_params(),
                "db": "pubmed",
                "term": term,
                "retmax": 0,
                "retmode": "json",
            }
            data = self.http_client.get_json(
                f"{self.BASE_URL}/esearch.fcgi",
                params=params,
                cache_namespace="pubmed_pediatric_baseline",
            )
            total = int((data.get("esearchresult") or {}).get("count", 0))
            rows.append({"pub_year": year, "pubmed_pediatric_total": total})
        return rows
