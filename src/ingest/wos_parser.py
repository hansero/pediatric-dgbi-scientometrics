"""Parsers for WoSCC Starter API JSONL and manual Plain Text exports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.models import CanonicalRecord, normalize_doi, normalize_pmid

WOS_FIELD_RE = re.compile(r"^([A-Z0-9]{2})(?:\s+(.*))?$")


def _parse_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _split_semicolon(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(";") if part.strip()]


def _extract_wos_countries(lines: list[str]) -> list[str]:
    countries: list[str] = []
    seen: set[str] = set()
    for line in lines:
        if "," not in line:
            continue
        tail = line.rsplit(",", 1)[-1].strip().rstrip(".")
        if not tail:
            continue
        upper = tail.upper()
        if upper == "USA" or upper.endswith(" USA") or upper == "U S A" or upper.endswith(" U S A"):
            country = "United States"
        elif any(ch.isalpha() for ch in tail) and len(tail) <= 60:
            country = tail
        else:
            continue
        key = country.lower()
        if key not in seen:
            seen.add(key)
            countries.append(country)
    return countries


def parse_wos_jsonl(path: Path) -> list[CanonicalRecord]:
    """Parse `wos_api_export.jsonl` records into `CanonicalRecord` objects."""
    records: list[CanonicalRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            hit = json.loads(line)
            uid = str(hit.get("uid") or "").strip()
            title = str(hit.get("title") or "").strip()
            if not uid or not title:
                continue

            types = hit.get("types") or hit.get("sourceTypes") or []
            doc_type = "Review" if "Review" in types else (types[0] if types else None)

            source = hit.get("source") or {}
            identifiers = hit.get("identifiers") or {}
            names = hit.get("names") or {}
            keywords = hit.get("keywords") or {}

            authors = [
                str(a.get("displayName") or a.get("wosStandard") or "").strip()
                for a in (names.get("authors") or [])
                if (a.get("displayName") or a.get("wosStandard"))
            ]

            tc_wos: int | None = None
            for cit in hit.get("citations") or []:
                if cit.get("db") == "WOS" and cit.get("count") is not None:
                    tc_wos = _parse_int(cit.get("count"))
                    break
            if tc_wos is None and hit.get("citations"):
                tc_wos = _parse_int(hit["citations"][0].get("count"))

            author_kw = [str(k).strip() for k in (keywords.get("authorKeywords") or []) if str(k).strip()]

            records.append(
                CanonicalRecord(
                    record_id=f"wos:{uid}",
                    source_db="wos",
                    source_uid=uid,
                    title=title,
                    abstract=None,
                    pub_year=_parse_int(source.get("publishYear")),
                    doc_type=doc_type,
                    journal=str(source.get("sourceTitle") or "").strip() or None,
                    issn=str(identifiers.get("issn") or identifiers.get("eissn") or "").strip() or None,
                    doi=normalize_doi(identifiers.get("doi")),
                    pmid=normalize_pmid(identifiers.get("pmid")),
                    authors=authors,
                    author_keywords=author_kw,
                    tc_wos=tc_wos,
                )
            )
    return records


def parse_wos_plain_text(path: Path) -> list[CanonicalRecord]:
    """Parse Clarivate WoSCC Plain Text (`download_*.txt`) into `CanonicalRecord` objects."""
    raw_records: list[dict[str, list[str]]] = []
    current: dict[str, list[str]] = {}
    active_tag: str | None = None

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            if line.startswith("FN ") or line.startswith("VR ") or line == "EF":
                continue

            if line.startswith("   ") and active_tag:
                current.setdefault(active_tag, []).append(line.strip())
                continue

            match = WOS_FIELD_RE.match(line)
            if not match:
                continue
            tag, value = match.group(1), (match.group(2) or "").strip()
            active_tag = tag
            if tag == "ER":
                if current:
                    raw_records.append(current)
                    current = {}
                active_tag = None
                continue
            current.setdefault(tag, []).append(value)

    if current:
        raw_records.append(current)

    records: list[CanonicalRecord] = []
    for idx, rec in enumerate(raw_records, start=1):
        uid = " ".join(rec.get("UT", [])).strip() or f"txt_row_{idx}"
        title = " ".join(rec.get("TI", [])).strip()
        if not title:
            continue
        abstract = " ".join(rec.get("AB", [])).strip() or None
        doc_type = " ".join(rec.get("DT", [])).strip() or None
        journal = " ".join(rec.get("SO", [])).strip() or None
        pub_year = _parse_int(" ".join(rec.get("PY", [])).strip())
        if pub_year is None and rec.get("EA"):
            ea_match = re.search(r"\b((?:19|20)\d{2})\b", " ".join(rec.get("EA", [])))
            if ea_match:
                pub_year = int(ea_match.group(1))
        issn = " ".join(rec.get("SN", []) or rec.get("EI", [])).strip() or None
        doi = normalize_doi(" ".join(rec.get("DI", [])).strip())
        pmid = normalize_pmid(" ".join(rec.get("PM", [])).strip())
        tc_wos = _parse_int(" ".join(rec.get("TC", [])).strip())
        raw_authors = rec.get("AF") or rec.get("AU") or []
        authors = [a.strip() for a in raw_authors if a.strip()]
        affiliations = [c.strip() for c in rec.get("C1", []) if c.strip()]
        countries = _extract_wos_countries(rec.get("C1") or rec.get("RP") or [])
        keywords = _split_semicolon(" ".join(rec.get("DE", [])))
        funding_texts = [
            f
            for f in (" ".join(rec.get("FU", [])).strip(), " ".join(rec.get("FX", [])).strip())
            if f and f.lower() not in {"none", "n/a"}
        ]
        oa_raw = " ".join(rec.get("OA", [])).strip()
        open_access = True if oa_raw else None
        language = " ".join(rec.get("LA", [])).strip() or None

        records.append(
            CanonicalRecord(
                record_id=f"wos:{uid}",
                source_db="wos",
                source_uid=uid,
                title=title,
                abstract=abstract,
                pub_year=pub_year,
                doc_type=doc_type,
                journal=journal,
                issn=issn,
                doi=doi,
                pmid=pmid,
                authors=authors,
                affiliations=affiliations,
                countries=countries,
                author_keywords=keywords,
                funding_texts=funding_texts,
                tc_wos=tc_wos,
                open_access=open_access,
                language=language,
            )
        )
    return records
