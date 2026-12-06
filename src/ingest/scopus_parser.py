"""Parsers for Elsevier Scopus Search API JSONL and manual CSV exports."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from src.models import CanonicalRecord, normalize_doi, normalize_pmid

POSTAL_TOKEN_RE = re.compile(r"^(?:[A-Za-z]{1,3}[-\s]?)?\d{3,}[A-Za-z0-9-\s]*$")


def _parse_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(str(val).strip())
    except ValueError:
        return None


def _parse_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return None
    low = str(val).strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    return None


def _extract_scopus_affiliations(raw_affil: Any) -> tuple[list[str], list[str]]:
    if not raw_affil:
        return [], []
    items = raw_affil if isinstance(raw_affil, list) else [raw_affil]
    affils: list[str] = []
    countries: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("affilname") or "").strip()
        country = str(item.get("affiliation-country") or "").strip()
        if name and name not in affils:
            affils.append(name)
        if country and country not in countries:
            countries.append(country)
    return affils, countries


def parse_scopus_jsonl(path: Path) -> list[CanonicalRecord]:
    """Parse `scopus_api_export.jsonl` entries into `CanonicalRecord` objects."""
    records: list[CanonicalRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            uid = str(entry.get("eid") or entry.get("dc:identifier") or "").strip()
            title = str(entry.get("dc:title") or "").strip()
            if not uid or not title:
                continue

            cover_date = str(entry.get("prism:coverDate") or "").strip()
            pub_year = _parse_int(cover_date[:4]) if len(cover_date) >= 4 else None
            affils, countries = _extract_scopus_affiliations(entry.get("affiliation"))

            creator = str(entry.get("dc:creator") or "").strip()
            authors = [creator] if creator else []
            raw_kw = str(entry.get("authkeywords") or "").strip()
            author_kw = [k.strip() for k in raw_kw.split("|") if k.strip()] if raw_kw else []
            abstract = str(entry.get("dc:description") or "").strip() or None
            fund_sponsor = str(entry.get("fund-sponsor") or "").strip()
            funding_texts = [fund_sponsor] if fund_sponsor else []

            records.append(
                CanonicalRecord(
                    record_id=f"scopus:{uid}",
                    source_db="scopus",
                    source_uid=uid,
                    title=title,
                    abstract=abstract,
                    pub_year=pub_year,
                    doc_type=str(entry.get("subtypeDescription") or "").strip() or None,
                    journal=str(entry.get("prism:publicationName") or "").strip() or None,
                    issn=str(entry.get("prism:issn") or entry.get("prism:eIssn") or "").strip() or None,
                    doi=normalize_doi(entry.get("prism:doi")),
                    pmid=normalize_pmid(entry.get("pubmed-id")),
                    authors=authors,
                    affiliations=affils,
                    countries=countries,
                    author_keywords=author_kw,
                    funding_texts=funding_texts,
                    tc_scopus=_parse_int(entry.get("citedby-count")),
                    open_access=_parse_bool(entry.get("openaccessFlag")),
                )
            )
    return records


def _split_scopus_csv_authors(raw_authors: str) -> list[str]:
    text = (raw_authors or "").strip()
    if not text:
        return []
    if ";" in text:
        return [a.strip() for a in text.split(";") if a.strip()]
    if "," in text:
        parts = [a.strip() for a in text.split(",") if a.strip()]
        if len(parts) == 2 and len(parts[1].replace(".", "").replace(" ", "")) <= 4:
            return [text]
        return parts
    return [text]


def _extract_csv_countries(affils: list[str]) -> list[str]:
    countries: list[str] = []
    seen: set[str] = set()
    for aff in affils:
        if "," not in aff:
            continue
        tail = aff.rsplit(",", 1)[-1].strip().rstrip(".")
        if not tail or len(tail) > 60 or POSTAL_TOKEN_RE.match(tail):
            continue
        if not re.search(r"[A-Za-z]{2,}", tail):
            continue
        key = tail.lower()
        if key not in seen:
            seen.add(key)
            countries.append(tail)
    return countries


def parse_scopus_csv(path: Path) -> list[CanonicalRecord]:
    """Parse manual Scopus CSV exports into `CanonicalRecord` objects."""
    records: list[CanonicalRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            lower_map = {str(k).strip().lower(): (v or "").strip() for k, v in row.items() if k}
            title = lower_map.get("title", "")
            if not title:
                continue
            uid = lower_map.get("eid") or f"csv_row_{idx}"
            authors = _split_scopus_csv_authors(lower_map.get("authors", ""))
            affils = [a.strip() for a in lower_map.get("affiliations", "").split(";") if a.strip()]
            countries = _extract_csv_countries(affils)
            keywords = [k.strip() for k in lower_map.get("author keywords", "").split(";") if k.strip()]

            raw_abs = lower_map.get("abstract", "").strip()
            if not raw_abs or raw_abs.lower() in {"[no abstract available]", "no abstract available"}:
                abstract = None
            else:
                abstract = raw_abs

            funding: list[str] = []
            seen_fund: set[str] = set()
            for col_name in ("funding details", "funding texts", "funding text 1", "funding text 2"):
                val = lower_map.get(col_name, "").strip()
                if not val or val.lower() in {"none", "n/a", "na", "null"}:
                    continue
                if val.lower() not in seen_fund:
                    seen_fund.add(val.lower())
                    funding.append(val)

            oa_raw = lower_map.get("open access", "")
            open_access = True if "open access" in oa_raw.lower() else _parse_bool(oa_raw)
            tc_raw = lower_map.get("cited by") or lower_map.get("citations")

            records.append(
                CanonicalRecord(
                    record_id=f"scopus:{uid}",
                    source_db="scopus",
                    source_uid=uid,
                    title=title,
                    abstract=abstract,
                    pub_year=_parse_int(lower_map.get("year")),
                    doc_type=lower_map.get("document type") or None,
                    journal=lower_map.get("source title") or None,
                    issn=lower_map.get("issn") or None,
                    doi=normalize_doi(lower_map.get("doi")),
                    pmid=normalize_pmid(lower_map.get("pubmed id")),
                    authors=authors,
                    affiliations=affils,
                    countries=countries,
                    author_keywords=keywords,
                    funding_texts=funding,
                    tc_scopus=_parse_int(tc_raw),
                    open_access=open_access,
                    language=lower_map.get("language of original document") or None,
                )
            )
    return records
