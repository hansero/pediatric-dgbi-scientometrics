"""Pydantic v2 canonical data contracts and identifier helpers."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
PMID_DIGITS_RE = re.compile(r"(\d+)")


def normalize_doi(raw: str | None) -> str | None:
    """Normalize a raw DOI string to lowercase canonical form without URL prefixes."""
    if not raw:
        return None
    cleaned = DOI_PREFIX_RE.sub("", str(raw).strip()).strip().rstrip(".").lower()
    if "/" not in cleaned or len(cleaned) < 5:
        return None
    return cleaned


def normalize_pmid(raw: str | int | None) -> str | None:
    """Extract numeric PubMed ID string if valid."""
    if raw is None:
        return None
    match = PMID_DIGITS_RE.search(str(raw).strip())
    if not match:
        return None
    val = match.group(1).lstrip("0")
    return val or None


class CanonicalRecord(BaseModel):
    """Unified bibliographic record schema across WoSCC and Scopus inputs."""

    record_id: str
    source_db: Literal["wos", "scopus"]
    source_uid: str
    title: str
    abstract: str | None = None
    pub_year: int | None = None
    doc_type: str | None = None
    journal: str | None = None
    issn: str | None = None
    doi: str | None = None
    pmid: str | None = None
    authors: list[str] = Field(default_factory=list)
    affiliations: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    author_keywords: list[str] = Field(default_factory=list)
    funding_texts: list[str] = Field(default_factory=list)
    tc_wos: int | None = None
    tc_scopus: int | None = None
    open_access: bool | None = None
    language: str | None = None


class MergedRecord(BaseModel):
    """Deduplicated, enriched, and screened bibliographic record across WoSCC + Scopus."""

    master_id: str
    in_wos: bool = False
    in_scopus: bool = False
    source_origin: Literal["both", "wos_only", "scopus_only"]
    wos_uid: str | None = None
    scopus_eid: str | None = None
    dedup_tier: Literal["unique", "tier1_doi", "tier2_pmid", "tier3_fuzzy", "tier3_manual"] = "unique"
    wos_doc_type: str | None = None
    scopus_doc_type: str | None = None
    wos_year: int | None = None
    scopus_year: int | None = None

    title: str
    abstract: str | None = None
    pub_year: int | None = None
    doc_type: str | None = None
    journal: str | None = None
    issn: str | None = None
    doi: str | None = None
    pmid: str | None = None
    authors: list[str] = Field(default_factory=list)
    affiliations: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    author_keywords: list[str] = Field(default_factory=list)
    funding_texts: list[str] = Field(default_factory=list)
    tc_wos: int | None = None
    tc_scopus: int | None = None
    open_access: bool | None = None
    language: str | None = None

    # Triple enrichment metadata (PubMed + OpenAlex + Crossref FundRef)
    in_pubmed: bool = False
    in_openalex: bool = False
    in_crossref: bool = False
    pubmed_language: str | None = None
    openalex_language: str | None = None
    crossref_language: str | None = None
    openalex_type: str | None = None
    crossref_type: str | None = None
    pubmed_pub_types: list[str] = Field(default_factory=list)
    mesh_terms: list[str] = Field(default_factory=list)
    pubmed_keywords: list[str] = Field(default_factory=list)
    trial_registry_ids: list[str] = Field(default_factory=list)
    pubmed_grants: list[str] = Field(default_factory=list)
    crossref_funders: list[str] = Field(default_factory=list)
    openalex_grants: list[str] = Field(default_factory=list)
    coi_statement: str | None = None
    is_retracted: bool = False

    # Phase 2 disorder focus & screening outputs
    has_regurgitation: bool = False
    has_colic: bool = False
    has_func_diarrhea: bool = False
    has_dyschezia: bool = False
    disorder_group: str = "No_Core_Focus"
    overlap_pattern: str = ""
    included: bool = False
    exclusion_reason: str | None = None


class PilotBlockCounts(BaseModel):
    """Pilot hit counts for the 5 core DGBI search blocks."""

    block_1_colic_ids: int | None = None
    block_2_regurgitation: int | None = None
    block_3_dyschezia: int | None = None
    block_4_functional_diarrhea: int | None = None
    block_5_dgbi_umbrella: int | None = None


class RawExportReport(BaseModel):
    """Structured Phase 1 Quality Gate 1 inspection summary."""

    gate_1_status: Literal["PENDING_RAW_EXPORT", "ACTION_REQUIRED", "READY"]
    wos_file_count: int
    wos_total_records: int
    scopus_file_count: int
    scopus_total_records: int
    same_calendar_day_passed: bool
    dates_detected: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
