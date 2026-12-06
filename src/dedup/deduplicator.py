"""Lossless three-tier deduplication across WoSCC and Scopus canonical records."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz
from unidecode import unidecode

from src.models import CanonicalRecord, MergedRecord

NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


def _clean_title_for_match(title: str) -> str:
    ascii_text = unidecode(title or "").lower()
    return " ".join(NON_ALNUM_RE.sub(" ", ascii_text).split())


def _first_author_surname(authors: list[str]) -> str:
    if not authors:
        return ""
    first = unidecode(authors[0]).strip().lower()
    if "," in first:
        return NON_ALNUM_RE.sub("", first.split(",", 1)[0]).strip()
    parts = first.split()
    return NON_ALNUM_RE.sub("", parts[0] if parts else "")


def _dedupe_union(left: list[str], right: list[str]) -> list[str]:
    seen_lower: set[str] = set()
    merged: list[str] = []
    for item in [*left, *right]:
        cleaned = " ".join(str(item).split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            merged.append(cleaned)
    return merged


def _pick_longer_text(current: str | None, candidate: str | None) -> str | None:
    cur = (current or "").strip()
    cand = (candidate or "").strip()
    if not cur:
        return cand or None
    if not cand:
        return cur
    return cand if len(cand) > len(cur) else cur


def canonical_to_merged(rec: CanonicalRecord, idx: int) -> MergedRecord:
    """Convert a single `CanonicalRecord` into a `MergedRecord`."""
    is_wos = rec.source_db == "wos"
    is_scopus = rec.source_db == "scopus"
    origin = "wos_only" if is_wos else "scopus_only"
    return MergedRecord(
        master_id=f"REC_{idx:05d}",
        in_wos=is_wos,
        in_scopus=is_scopus,
        source_origin=origin,
        wos_uid=rec.source_uid if is_wos else None,
        scopus_eid=rec.source_uid if is_scopus else None,
        dedup_tier="unique",
        wos_doc_type=rec.doc_type if is_wos else None,
        scopus_doc_type=rec.doc_type if is_scopus else None,
        wos_year=rec.pub_year if is_wos else None,
        scopus_year=rec.pub_year if is_scopus else None,
        title=rec.title,
        abstract=rec.abstract,
        pub_year=rec.pub_year,
        doc_type=rec.doc_type,
        journal=rec.journal,
        issn=rec.issn,
        doi=rec.doi,
        pmid=rec.pmid,
        authors=list(rec.authors),
        affiliations=list(rec.affiliations),
        countries=list(rec.countries),
        author_keywords=list(rec.author_keywords),
        funding_texts=list(rec.funding_texts),
        tc_wos=rec.tc_wos,
        tc_scopus=rec.tc_scopus,
        open_access=rec.open_access,
        language=rec.language,
    )


def merge_records_lossless(
    base: MergedRecord,
    incoming: CanonicalRecord,
    dedup_tier: str,
) -> MergedRecord:
    """Complementary lossless merge preserving all source IDs, citations, and metadata."""
    in_wos = base.in_wos or (incoming.source_db == "wos")
    in_scopus = base.in_scopus or (incoming.source_db == "scopus")
    origin = "both" if (in_wos and in_scopus) else ("wos_only" if in_wos else "scopus_only")

    wos_uid = base.wos_uid or (incoming.source_uid if incoming.source_db == "wos" else None)
    scopus_eid = base.scopus_eid or (incoming.source_uid if incoming.source_db == "scopus" else None)

    wos_doc_type = base.wos_doc_type or (incoming.doc_type if incoming.source_db == "wos" else None)
    scopus_doc_type = base.scopus_doc_type or (incoming.doc_type if incoming.source_db == "scopus" else None)
    wos_year = base.wos_year if base.wos_year is not None else (incoming.pub_year if incoming.source_db == "wos" else None)
    scopus_year = (
        base.scopus_year if base.scopus_year is not None else (incoming.pub_year if incoming.source_db == "scopus" else None)
    )

    tc_wos = base.tc_wos if base.tc_wos is not None else incoming.tc_wos
    tc_scopus = base.tc_scopus if base.tc_scopus is not None else incoming.tc_scopus

    # Preserve whichever author list is more complete (e.g., WoS full list over Scopus single creator)
    authors = list(incoming.authors) if len(incoming.authors) > len(base.authors) else list(base.authors)
    if len(authors) == 0:
        authors = _dedupe_union(base.authors, incoming.authors)

    # Prefer Review label if either database tags Review, else existing/incoming
    doc_type = base.doc_type or incoming.doc_type
    if "review" in (wos_doc_type or "").lower() or "review" in (scopus_doc_type or "").lower():
        doc_type = "Review"

    open_access = (
        True
        if (base.open_access is True or incoming.open_access is True)
        else (base.open_access if base.open_access is not None else incoming.open_access)
    )

    tier_out = dedup_tier if base.dedup_tier == "unique" else base.dedup_tier

    return base.model_copy(
        update={
            "in_wos": in_wos,
            "in_scopus": in_scopus,
            "source_origin": origin,
            "wos_uid": wos_uid,
            "scopus_eid": scopus_eid,
            "dedup_tier": tier_out,
            "wos_doc_type": wos_doc_type,
            "scopus_doc_type": scopus_doc_type,
            "wos_year": wos_year,
            "scopus_year": scopus_year,
            "title": _pick_longer_text(base.title, incoming.title) or base.title,
            "abstract": _pick_longer_text(base.abstract, incoming.abstract),
            "pub_year": base.pub_year or incoming.pub_year,
            "doc_type": doc_type,
            "journal": _pick_longer_text(base.journal, incoming.journal),
            "issn": base.issn or incoming.issn,
            "doi": base.doi or incoming.doi,
            "pmid": base.pmid or incoming.pmid,
            "authors": authors,
            "affiliations": _dedupe_union(base.affiliations, incoming.affiliations),
            "countries": _dedupe_union(base.countries, incoming.countries),
            "author_keywords": _dedupe_union(base.author_keywords, incoming.author_keywords),
            "funding_texts": _dedupe_union(base.funding_texts, incoming.funding_texts),
            "tc_wos": tc_wos,
            "tc_scopus": tc_scopus,
            "open_access": open_access,
            "language": base.language or incoming.language,
        }
    )


def deduplicate_records(
    wos_records: list[CanonicalRecord],
    scopus_records: list[CanonicalRecord],
    fuzzy_auto: int = 95,
    fuzzy_min: int = 90,
    year_tol: int = 1,
    manual_decisions: dict[str, Any] | None = None,
) -> tuple[list[MergedRecord], list[dict[str, Any]], dict[str, int]]:
    """Run lossless 3-tier deduplication (DOI -> PMID -> RapidFuzz) with manual audit overrides."""
    merged_list: list[MergedRecord] = []
    doi_index: dict[str, int] = {}
    pmid_index: dict[str, int] = {}
    uid_to_pos: dict[str, int] = {}
    clean_titles: list[str] = []
    borderline_pairs: list[dict[str, Any]] = []

    manual_cfg = manual_decisions or {}
    merge_partner_map: dict[str, str] = {}
    for pair in manual_cfg.get("merge_pairs") or []:
        u1 = str(pair.get("primary_uid") or "").strip()
        u2 = str(pair.get("secondary_uid") or "").strip()
        if u1 and u2:
            merge_partner_map[u1] = u2
            merge_partner_map[u2] = u1

    exclude_stubs_map: dict[str, str] = {}
    for stub in manual_cfg.get("exclude_duplicate_stubs") or []:
        u = str(stub.get("uid") or "").strip()
        if u:
            exclude_stubs_map[u] = str(stub.get("duplicate_of_uid") or "").strip()

    keep_separate_set: set[frozenset[str]] = set()
    for ks in manual_cfg.get("keep_separate_pairs") or []:
        ua = str(ks.get("uid_a") or "").strip()
        ub = str(ks.get("uid_b") or "").strip()
        if ua and ub:
            keep_separate_set.add(frozenset({ua, ub}))

    tier_counts = {
        "wos_input": len(wos_records),
        "scopus_input": len(scopus_records),
        "total_input": len(wos_records) + len(scopus_records),
        "tier1_doi_merges": 0,
        "tier2_pmid_merges": 0,
        "tier3_fuzzy_merges": 0,
        "manual_merges": 0,
        "manual_stub_excluded": 0,
        "borderline_candidates": 0,
        "unique_records": 0,
    }

    def _register_indices(pos: int, rec: MergedRecord) -> None:
        if rec.doi and rec.doi not in doi_index:
            doi_index[rec.doi] = pos
        if rec.pmid and rec.pmid not in pmid_index:
            pmid_index[rec.pmid] = pos
        if rec.wos_uid:
            uid_to_pos[rec.wos_uid] = pos
        if rec.scopus_eid:
            uid_to_pos[rec.scopus_eid] = pos

    def _is_keep_separate(existing: MergedRecord, incoming_uid: str) -> bool:
        for ex_uid in (existing.wos_uid, existing.scopus_eid):
            if ex_uid and frozenset({ex_uid, incoming_uid}) in keep_separate_set:
                return True
        return False

    def _add_or_merge(rec: CanonicalRecord) -> None:
        # Tier 0a: Audited duplicate stub exclusion (e.g., CNE quiz stub companion)
        if rec.source_uid in exclude_stubs_map:
            dup_of_uid = exclude_stubs_map[rec.source_uid]
            target_rec = merged_list[uid_to_pos[dup_of_uid]] if dup_of_uid in uid_to_pos else None
            borderline_pairs.append(
                {
                    "similarity_score": 100.0,
                    "existing_id": target_rec.master_id if target_rec else dup_of_uid,
                    "existing_source": target_rec.source_origin if target_rec else "",
                    "existing_year": target_rec.pub_year if target_rec else None,
                    "existing_doi": target_rec.doi or "" if target_rec else "",
                    "existing_title": target_rec.title if target_rec else "",
                    "incoming_source": rec.source_db,
                    "incoming_uid": rec.source_uid,
                    "incoming_year": rec.pub_year,
                    "incoming_doi": rec.doi or "",
                    "incoming_title": rec.title,
                    "surname_match": True,
                    "year_diff": 0,
                    "manual_decision": "EXCLUDED_DUPLICATE_STUB",
                }
            )
            tier_counts["manual_stub_excluded"] += 1
            return

        # Tier 0b: Audited manual merge pair (e.g., publisher DOI typo)
        partner_uid = merge_partner_map.get(rec.source_uid)
        if partner_uid and partner_uid in uid_to_pos:
            pos = uid_to_pos[partner_uid]
            existing = merged_list[pos]
            merged_list[pos] = merge_records_lossless(existing, rec, "tier3_manual")
            _register_indices(pos, merged_list[pos])
            clean_titles[pos] = _clean_title_for_match(merged_list[pos].title)
            borderline_pairs.append(
                {
                    "similarity_score": 100.0,
                    "existing_id": existing.master_id,
                    "existing_source": existing.source_origin,
                    "existing_year": existing.pub_year,
                    "existing_doi": existing.doi or "",
                    "existing_title": existing.title,
                    "incoming_source": rec.source_db,
                    "incoming_uid": rec.source_uid,
                    "incoming_year": rec.pub_year,
                    "incoming_doi": rec.doi or "",
                    "incoming_title": rec.title,
                    "surname_match": True,
                    "year_diff": (
                        abs(rec.pub_year - existing.pub_year)
                        if (rec.pub_year and existing.pub_year)
                        else 0
                    ),
                    "manual_decision": "MERGED_MANUAL",
                }
            )
            tier_counts["manual_merges"] += 1
            return
        # Tier 1: Exact normalized DOI
        if rec.doi and rec.doi in doi_index:
            pos = doi_index[rec.doi]
            merged_list[pos] = merge_records_lossless(merged_list[pos], rec, "tier1_doi")
            _register_indices(pos, merged_list[pos])
            tier_counts["tier1_doi_merges"] += 1
            return

        # Tier 2: Exact normalized PMID (only when DOIs do not conflict)
        if rec.pmid and rec.pmid in pmid_index:
            pos = pmid_index[rec.pmid]
            existing = merged_list[pos]
            if not (rec.doi and existing.doi and rec.doi != existing.doi):
                merged_list[pos] = merge_records_lossless(existing, rec, "tier2_pmid")
                _register_indices(pos, merged_list[pos])
                tier_counts["tier2_pmid_merges"] += 1
                return

        # Tier 3: Fuzzy title + first author surname + year tolerance
        cand_title = _clean_title_for_match(rec.title)
        cand_surname = _first_author_surname(rec.authors)
        best_pos: int | None = None
        best_score = 0.0

        if cand_title:
            for pos, existing in enumerate(merged_list):
                if rec.doi and existing.doi and rec.doi != existing.doi:
                    cross_db = (rec.source_db == "scopus" and existing.in_wos and not existing.in_scopus) or (
                        rec.source_db == "wos" and existing.in_scopus and not existing.in_wos
                    )
                    if cross_db and rec.pub_year and existing.pub_year and rec.pub_year == existing.pub_year:
                        score = fuzz.token_sort_ratio(cand_title, clean_titles[pos])
                        ex_surname = _first_author_surname(existing.authors)
                        surname_ok = (not cand_surname) or (not ex_surname) or (cand_surname == ex_surname)
                        if round(score, 2) == 100.0 and surname_ok:
                            borderline_pairs.append(
                                {
                                    "similarity_score": round(score, 2),
                                    "existing_id": existing.master_id,
                                    "existing_source": existing.source_origin,
                                    "existing_year": existing.pub_year,
                                    "existing_doi": existing.doi or "",
                                    "existing_title": existing.title,
                                    "incoming_source": rec.source_db,
                                    "incoming_uid": rec.source_uid,
                                    "incoming_year": rec.pub_year,
                                    "incoming_doi": rec.doi or "",
                                    "incoming_title": rec.title,
                                    "surname_match": surname_ok,
                                    "year_diff": 0,
                                    "manual_decision": "REVIEW_DOI_TYPO",
                                }
                            )
                    continue
                if rec.pub_year and existing.pub_year and abs(rec.pub_year - existing.pub_year) > max(2, year_tol):
                    continue
                score = fuzz.token_sort_ratio(cand_title, clean_titles[pos])
                if score < fuzzy_min:
                    continue
                year_ok = (
                    rec.pub_year is None
                    or existing.pub_year is None
                    or abs(rec.pub_year - existing.pub_year) <= year_tol
                )
                ex_surname = _first_author_surname(existing.authors)
                surname_ok = (not cand_surname) or (not ex_surname) or (cand_surname == ex_surname)

                if score >= fuzzy_auto and year_ok and surname_ok and score > best_score:
                    best_score = score
                    best_pos = pos
                elif score >= fuzzy_min:
                    borderline_pairs.append(
                        {
                            "similarity_score": round(score, 2),
                            "existing_id": existing.master_id,
                            "existing_source": existing.source_origin,
                            "existing_year": existing.pub_year,
                            "existing_doi": existing.doi or "",
                            "existing_title": existing.title,
                            "incoming_source": rec.source_db,
                            "incoming_uid": rec.source_uid,
                            "incoming_year": rec.pub_year,
                            "incoming_doi": rec.doi or "",
                            "incoming_title": rec.title,
                            "surname_match": surname_ok,
                            "year_diff": (
                                abs(rec.pub_year - existing.pub_year)
                                if (rec.pub_year and existing.pub_year)
                                else None
                            ),
                            "manual_decision": (
                                "KEEP_SEPARATE"
                                if _is_keep_separate(existing, rec.source_uid)
                                else "REVIEW"
                            ),
                        }
                    )

        if best_pos is not None:
            merged_list[best_pos] = merge_records_lossless(merged_list[best_pos], rec, "tier3_fuzzy")
            _register_indices(best_pos, merged_list[best_pos])
            clean_titles[best_pos] = _clean_title_for_match(merged_list[best_pos].title)
            tier_counts["tier3_fuzzy_merges"] += 1
            return

        new_pos = len(merged_list)
        new_rec = canonical_to_merged(rec, new_pos + 1)
        merged_list.append(new_rec)
        clean_titles.append(cand_title)
        _register_indices(new_pos, new_rec)

    for rec in wos_records:
        _add_or_merge(rec)
    for rec in scopus_records:
        _add_or_merge(rec)

    tier_counts["borderline_candidates"] = len(borderline_pairs)
    tier_counts["unique_records"] = len(merged_list)
    return merged_list, borderline_pairs, tier_counts
