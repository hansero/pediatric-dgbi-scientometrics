"""OpenAlex and Crossref FundRef enrichment clients plus lossless record application."""

from __future__ import annotations

import logging
import re
from typing import Any

from src.ingest.metadata_standardizer import normalize_country, normalize_keyword
from src.models import MergedRecord, normalize_doi, normalize_pmid
from src.utils.http_client import HttpClientError, RateLimitedHttpClient

logger = logging.getLogger(__name__)

JATS_TAG_RE = re.compile(r"<[^>]+>")

LANGUAGE_NORMALIZATION_MAP = {
    "en": "English",
    "eng": "English",
    "english": "English",
    "fr": "French",
    "fre": "French",
    "fra": "French",
    "de": "German",
    "ger": "German",
    "deu": "German",
    "es": "Spanish",
    "spa": "Spanish",
    "it": "Italian",
    "ita": "Italian",
    "pt": "Portuguese",
    "por": "Portuguese",
    "zh": "Chinese",
    "chi": "Chinese",
    "zho": "Chinese",
    "tr": "Turkish",
    "tur": "Turkish",
    "pl": "Polish",
    "pol": "Polish",
    "ru": "Russian",
    "rus": "Russian",
    "ja": "Japanese",
    "jpn": "Japanese",
    "ko": "Korean",
    "kor": "Korean",
    "nl": "Dutch",
    "dut": "Dutch",
    "nld": "Dutch",
}

ISO2_TO_COUNTRY = {
    "AE": "United Arab Emirates",
    "AR": "Argentina",
    "AT": "Austria",
    "AU": "Australia",
    "BD": "Bangladesh",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "BR": "Brazil",
    "CA": "Canada",
    "CH": "Switzerland",
    "CL": "Chile",
    "CN": "China",
    "CO": "Colombia",
    "CZ": "Czechia",
    "DE": "Germany",
    "DK": "Denmark",
    "EG": "Egypt",
    "ES": "Spain",
    "FI": "Finland",
    "FR": "France",
    "GB": "United Kingdom",
    "UK": "United Kingdom",
    "GR": "Greece",
    "HK": "Hong Kong",
    "HR": "Croatia",
    "HU": "Hungary",
    "ID": "Indonesia",
    "IE": "Ireland",
    "IL": "Israel",
    "IN": "India",
    "IR": "Iran",
    "IT": "Italy",
    "JO": "Jordan",
    "JP": "Japan",
    "KR": "South Korea",
    "LB": "Lebanon",
    "LT": "Lithuania",
    "MX": "Mexico",
    "MY": "Malaysia",
    "NG": "Nigeria",
    "NL": "Netherlands",
    "NO": "Norway",
    "NZ": "New Zealand",
    "PK": "Pakistan",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "RS": "Serbia",
    "RU": "Russia",
    "SA": "Saudi Arabia",
    "SE": "Sweden",
    "SG": "Singapore",
    "SI": "Slovenia",
    "TH": "Thailand",
    "TR": "Türkiye",
    "TW": "Taiwan",
    "UA": "Ukraine",
    "US": "United States",
    "VN": "Vietnam",
    "ZA": "South Africa",
}


def normalize_language(raw: str | None) -> str | None:
    """Map ISO 639-1 / 639-2 language codes and names to standard English labels."""
    if not raw:
        return None
    cleaned = " ".join(str(raw).split()).strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    return LANGUAGE_NORMALIZATION_MAP.get(low, cleaned.title())


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Reconstruct plain-text abstract from an OpenAlex `abstract_inverted_index`."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return None
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    if max_pos < 0:
        return None
    tokens = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                tokens[pos] = word
    text = " ".join(t for t in tokens if t).strip()
    return text or None


def strip_jats_tags(raw_text: str | None) -> str | None:
    """Remove JATS XML markup from Crossref abstract strings."""
    if not raw_text:
        return None
    cleaned = " ".join(JATS_TAG_RE.sub(" ", raw_text).split()).strip()
    return cleaned or None


def _dedupe_str_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = " ".join(str(item).split())
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            out.append(cleaned)
    return out


class OpenAlexCrossrefClient:
    """Batch DOI enrichment client for OpenAlex and Crossref FundRef."""

    OPENALEX_URL = "https://api.openalex.org/works"
    CROSSREF_URL = "https://api.crossref.org/works"

    def __init__(
        self,
        http_client: RateLimitedHttpClient,
        mailto: str = "",
        tool_name: str = "pediatric_dgbi_bibliometrics",
    ) -> None:
        self.http_client = http_client
        self.mailto = mailto
        self.tool_name = tool_name

    def _headers(self) -> dict[str, str]:
        ua = f"{self.tool_name}/0.1"
        if self.mailto:
            ua += f" (mailto:{self.mailto})"
        return {"User-Agent": ua, "Accept": "application/json"}

    def _fetch_openalex_batch(self, dois: list[str]) -> list[dict[str, Any]]:
        if not dois:
            return []
        filter_val = "|".join(f"https://doi.org/{d}" for d in dois)
        params: dict[str, Any] = {"filter": f"doi:{filter_val}", "per-page": 50}
        if self.mailto:
            params["mailto"] = self.mailto
        try:
            data = self.http_client.get_json(
                self.OPENALEX_URL,
                params=params,
                headers=self._headers(),
                cache_namespace="openalex_doi_batch",
            )
            return list(data.get("results") or [])
        except HttpClientError as exc:
            if len(dois) <= 1:
                logger.warning("OpenAlex DOI lookup skipped (%s): %s", dois, exc)
                return []
            mid = len(dois) // 2
            return self._fetch_openalex_batch(dois[:mid]) + self._fetch_openalex_batch(dois[mid:])

    def fetch_openalex_by_dois(self, dois: list[str], batch_size: int = 25) -> dict[str, dict[str, Any]]:
        """Fetch OpenAlex metadata for DOIs and return map keyed by normalized DOI."""
        clean_dois = sorted({d for d in (normalize_doi(x) for x in dois) if d and "|" not in d and "," not in d})
        out: dict[str, dict[str, Any]] = {}
        for idx in range(0, len(clean_dois), batch_size):
            batch = clean_dois[idx : idx + batch_size]
            for work in self._fetch_openalex_batch(batch):
                doi = normalize_doi(work.get("doi"))
                if not doi:
                    continue
                authors: list[str] = []
                affils: list[str] = []
                countries: list[str] = []
                for auth in work.get("authorships") or []:
                    name = ((auth.get("author") or {}).get("display_name") or "").strip()
                    if name:
                        authors.append(name)
                    for inst in auth.get("institutions") or []:
                        inst_name = (inst.get("display_name") or "").strip()
                        if inst_name:
                            affils.append(inst_name)
                        cc = (inst.get("country_code") or "").strip().upper()
                        if cc:
                            countries.append(ISO2_TO_COUNTRY.get(cc, cc))
                    for cc_raw in auth.get("countries") or []:
                        cc = str(cc_raw).strip().upper()
                        if cc:
                            countries.append(ISO2_TO_COUNTRY.get(cc, cc))

                grants = [
                    str(g.get("funder_display_name") or g.get("funder") or "").strip()
                    for g in (work.get("grants") or [])
                    if (g.get("funder_display_name") or g.get("funder"))
                ]
                out[doi] = {
                    "doi": doi,
                    "pmid": normalize_pmid((work.get("ids") or {}).get("pmid")),
                    "abstract": reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
                    "language": normalize_language(work.get("language")),
                    "openalex_type": str(work.get("type") or "").strip().lower() or None,
                    "authors": _dedupe_str_list(authors),
                    "affiliations": _dedupe_str_list(affils),
                    "countries": _dedupe_str_list(countries),
                    "open_access": bool((work.get("open_access") or {}).get("is_oa")),
                    "is_retracted": bool(work.get("is_retracted")),
                    "openalex_grants": _dedupe_str_list(grants),
                }
        return out

    def _fetch_crossref_batch(self, dois: list[str]) -> list[dict[str, Any]]:
        if not dois:
            return []
        filter_val = ",".join(f"doi:{d}" for d in dois)
        params = {"filter": filter_val, "rows": 50}
        try:
            data = self.http_client.get_json(
                self.CROSSREF_URL,
                params=params,
                headers=self._headers(),
                cache_namespace="crossref_doi_batch",
            )
            return list((data.get("message") or {}).get("items") or [])
        except HttpClientError as exc:
            if len(dois) <= 1:
                logger.warning("Crossref DOI lookup skipped (%s): %s", dois, exc)
                return []
            mid = len(dois) // 2
            return self._fetch_crossref_batch(dois[:mid]) + self._fetch_crossref_batch(dois[mid:])

    def fetch_crossref_by_dois(self, dois: list[str], batch_size: int = 20) -> dict[str, dict[str, Any]]:
        """Fetch Crossref FundRef funders and optional abstracts keyed by normalized DOI."""
        clean_dois = sorted({d for d in (normalize_doi(x) for x in dois) if d and "," not in d and "|" not in d})
        out: dict[str, dict[str, Any]] = {}
        for idx in range(0, len(clean_dois), batch_size):
            batch = clean_dois[idx : idx + batch_size]
            for item in self._fetch_crossref_batch(batch):
                doi = normalize_doi(item.get("DOI"))
                if not doi:
                    continue
                funders = [
                    str(f.get("name") or "").strip()
                    for f in (item.get("funder") or [])
                    if f.get("name")
                ]
                out[doi] = {
                    "doi": doi,
                    "crossref_funders": _dedupe_str_list(funders),
                    "abstract": strip_jats_tags(item.get("abstract")),
                    "language": normalize_language(item.get("language")),
                    "crossref_type": str(item.get("type") or "").strip().lower() or None,
                }
        return out


def apply_enrichment(
    records: list[MergedRecord],
    pubmed_by_pmid: dict[str, dict[str, Any]],
    pubmed_by_doi: dict[str, dict[str, Any]],
    openalex_by_doi: dict[str, dict[str, Any]],
    crossref_by_doi: dict[str, dict[str, Any]],
    lexicons: dict[str, Any],
) -> tuple[list[MergedRecord], dict[str, Any]]:
    """Enrich deduplicated records from PubMed -> OpenAlex -> Crossref and build coverage stats."""
    country_map = {str(k).lower(): str(v) for k, v in (lexicons.get("country_normalization") or {}).items()}
    thesaurus = {str(k).lower(): str(v).lower() for k, v in (lexicons.get("keyword_thesaurus") or {}).items()}

    enriched: list[MergedRecord] = []
    for rec in records:
        pm = pubmed_by_doi.get(rec.doi) if rec.doi else None
        pmid_doi_conflict = False
        if pm is None and rec.pmid and rec.pmid in pubmed_by_pmid:
            cand_pm = pubmed_by_pmid[rec.pmid]
            if not (rec.doi and cand_pm.get("doi") and rec.doi != cand_pm["doi"]):
                pm = cand_pm
            else:
                pmid_doi_conflict = True
        oa = openalex_by_doi.get(rec.doi) if rec.doi else None
        cr = crossref_by_doi.get(rec.doi) if rec.doi else None

        doi = rec.doi or (pm.get("doi") if pm else None)
        if pm and pm.get("pmid") and rec.doi and pm.get("doi") == rec.doi:
            pmid = pm["pmid"]
        elif pmid_doi_conflict:
            pmid = (oa.get("pmid") if oa else None)
        else:
            pmid = rec.pmid or (pm.get("pmid") if pm else None) or (oa.get("pmid") if oa else None)

        # Abstract preference: existing -> PubMed -> OpenAlex -> Crossref
        abstract = rec.abstract
        for cand in (
            pm.get("abstract") if pm else None,
            oa.get("abstract") if oa else None,
            cr.get("abstract") if cr else None,
        ):
            if cand and (not abstract or len(cand) > len(abstract)):
                abstract = cand

        # Authors: keep most complete list among existing, PubMed, OpenAlex
        authors = list(rec.authors)
        for cand_authors in (
            (pm.get("authors") or []) if pm else [],
            (oa.get("authors") or []) if oa else [],
        ):
            if len(cand_authors) > len(authors):
                authors = list(cand_authors)

        affiliations = _dedupe_str_list(
            [
                *rec.affiliations,
                *((pm.get("affiliations") or []) if pm else []),
                *((oa.get("affiliations") or []) if oa else []),
            ]
        )

        raw_countries = [
            *rec.countries,
            *((oa.get("countries") or []) if oa else []),
        ]
        norm_countries = _dedupe_str_list(
            [
                normalize_country(ISO2_TO_COUNTRY.get(str(c).strip().upper(), str(c)), country_map)
                for c in raw_countries
                if c
            ]
        )

        pubmed_kws = _dedupe_str_list(
            [normalize_keyword(k, thesaurus) for k in ((pm.get("pubmed_keywords") or []) if pm else [])]
        )
        mesh_terms = _dedupe_str_list((pm.get("mesh_terms") or []) if pm else [])
        pub_types = _dedupe_str_list((pm.get("pubmed_pub_types") or []) if pm else [])
        trial_ids = _dedupe_str_list((pm.get("trial_registry_ids") or []) if pm else [])

        pm_grants = _dedupe_str_list((pm.get("pubmed_grants") or []) if pm else [])
        cr_funders = _dedupe_str_list((cr.get("crossref_funders") or []) if cr else [])
        oa_grants = _dedupe_str_list((oa.get("openalex_grants") or []) if oa else [])
        funding_union = _dedupe_str_list([*rec.funding_texts, *pm_grants, *cr_funders, *oa_grants])

        coi_statement = (pm.get("coi_statement") if pm else None) or rec.coi_statement

        pm_lang = normalize_language(pm.get("language")) if pm else None
        oa_lang = normalize_language(oa.get("language")) if oa else None
        cr_lang = normalize_language(cr.get("language")) if cr else None
        oa_type = ((oa.get("openalex_type") or oa.get("type")) if oa else None)
        cr_type = ((cr.get("crossref_type") or cr.get("type")) if cr else None)

        if pm_lang and pm_lang != "English":
            language = pm_lang
        elif any(pt.lower() == "english abstract" for pt in pub_types):
            language = "Non-English (English Abstract Only)"
        elif pm_lang is None and oa_lang and oa_lang != "English":
            language = oa_lang
        else:
            language = normalize_language(rec.language or pm_lang or oa_lang or cr_lang)

        open_access = (
            True
            if (rec.open_access is True or (oa and oa.get("open_access") is True))
            else rec.open_access
        )
        is_retracted = bool(rec.is_retracted or (pm and pm.get("is_retracted")) or (oa and oa.get("is_retracted")))

        enriched.append(
            rec.model_copy(
                update={
                    "doi": doi,
                    "pmid": pmid,
                    "abstract": abstract,
                    "authors": authors,
                    "affiliations": affiliations,
                    "countries": norm_countries,
                    "author_keywords": _dedupe_str_list(
                        [normalize_keyword(k, thesaurus) for k in rec.author_keywords]
                    ),
                    "funding_texts": funding_union,
                    "open_access": open_access,
                    "language": language,
                    "in_pubmed": pm is not None,
                    "in_openalex": oa is not None,
                    "in_crossref": cr is not None,
                    "pubmed_language": pm_lang,
                    "openalex_language": oa_lang,
                    "crossref_language": cr_lang,
                    "openalex_type": str(oa_type).strip().lower() if oa_type else None,
                    "crossref_type": str(cr_type).strip().lower() if cr_type else None,
                    "pubmed_pub_types": pub_types,
                    "mesh_terms": mesh_terms,
                    "pubmed_keywords": pubmed_kws,
                    "trial_registry_ids": trial_ids,
                    "pubmed_grants": pm_grants,
                    "crossref_funders": cr_funders,
                    "openalex_grants": oa_grants,
                    "coi_statement": coi_statement,
                    "is_retracted": is_retracted,
                }
            )
        )

    coverage = compute_coverage_report(enriched)
    return enriched, coverage


def compute_coverage_report(records: list[MergedRecord]) -> dict[str, Any]:
    """Compute field-level completeness statistics across the deduplicated corpus."""
    total = len(records)
    if total == 0:
        return {"total_records": 0}

    def _pct(count: int, denom: int) -> float:
        return round((100.0 * count / denom), 2) if denom > 0 else 0.0

    rec_2009_plus = [r for r in records if r.pub_year and r.pub_year >= 2009]
    rec_2017_plus = [r for r in records if r.pub_year and r.pub_year >= 2017]

    fields = {
        "in_pubmed": sum(r.in_pubmed for r in records),
        "in_openalex": sum(r.in_openalex for r in records),
        "in_crossref": sum(r.in_crossref for r in records),
        "with_doi": sum(bool(r.doi) for r in records),
        "with_pmid": sum(bool(r.pmid) for r in records),
        "with_abstract": sum(bool(r.abstract) for r in records),
        "with_language": sum(bool(r.language) for r in records),
        "with_authors": sum(bool(r.authors) for r in records),
        "with_affiliations": sum(bool(r.affiliations) for r in records),
        "with_countries": sum(bool(r.countries) for r in records),
        "with_keywords_or_mesh": sum(bool(r.author_keywords or r.pubmed_keywords or r.mesh_terms) for r in records),
        "with_funding_any": sum(bool(r.funding_texts) for r in records),
        "with_funding_2009_plus": sum(bool(r.funding_texts) for r in rec_2009_plus),
        "with_coi_2017_plus": sum(bool(r.coi_statement) for r in rec_2017_plus),
    }

    return {
        "total_records": total,
        "records_2009_plus": len(rec_2009_plus),
        "records_2017_plus": len(rec_2017_plus),
        "counts": fields,
        "percentages": {
            key: _pct(
                val,
                len(rec_2009_plus)
                if key == "with_funding_2009_plus"
                else (len(rec_2017_plus) if key == "with_coi_2017_plus" else total),
            )
            for key, val in fields.items()
        },
    }
