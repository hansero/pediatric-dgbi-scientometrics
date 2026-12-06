"""Deterministic country, keyword, and metadata standardization helpers."""

from __future__ import annotations

import re
from typing import Any

from src.models import CanonicalRecord

PUNCT_EDGE_RE = re.compile(r"^[\s.,;:]+|[\s.,;:]+$")


def normalize_country(raw_country: str, country_map: dict[str, str]) -> str:
    """Normalize country names using `lexicons.country_normalization`."""
    cleaned = PUNCT_EDGE_RE.sub("", raw_country).strip()
    if not cleaned:
        return ""
    key = re.sub(r"[^a-z0-9\s]", " ", cleaned.lower())
    key = " ".join(key.split())
    if key in country_map:
        return country_map[key]
    return cleaned.title() if cleaned.isupper() else cleaned


def normalize_keyword(raw_kw: str, thesaurus: dict[str, str]) -> str:
    """Normalize keyword strings using `lexicons.keyword_thesaurus`."""
    cleaned = " ".join(PUNCT_EDGE_RE.sub("", raw_kw).split())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    return thesaurus.get(lowered, lowered)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def standardize_record(record: CanonicalRecord, lexicons: dict[str, Any]) -> CanonicalRecord:
    """Apply country and keyword standardization to a `CanonicalRecord` copy."""
    country_map = {str(k).lower(): str(v) for k, v in (lexicons.get("country_normalization") or {}).items()}
    thesaurus = {str(k).lower(): str(v).lower() for k, v in (lexicons.get("keyword_thesaurus") or {}).items()}

    norm_countries = _dedupe_preserve_order(
        [normalize_country(c, country_map) for c in record.countries]
    )
    norm_keywords = _dedupe_preserve_order(
        [normalize_keyword(k, thesaurus) for k in record.author_keywords]
    )
    clean_title = " ".join(record.title.split())
    clean_abstract = " ".join(record.abstract.split()) if record.abstract else None

    return record.model_copy(
        update={
            "title": clean_title,
            "abstract": clean_abstract,
            "countries": norm_countries,
            "author_keywords": norm_keywords,
        }
    )
