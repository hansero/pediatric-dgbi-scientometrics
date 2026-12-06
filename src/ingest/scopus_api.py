"""Elsevier Scopus Search API client with COMPLETE->STANDARD automatic fallback."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.utils.http_client import HttpClientError, RateLimitedHttpClient

logger = logging.getLogger(__name__)

PUBYEAR_WINDOW_RE = re.compile(r"PUBYEAR\s*>\s*\d+\s+AND\s+PUBYEAR\s*<\s*\d+", re.IGNORECASE)


class ScopusSearchClient:
    """Client for Elsevier Scopus Search API."""

    DEFAULT_API_FILTERS = "(PUBYEAR > 2005 AND PUBYEAR < 2027) AND (DOCTYPE(ar) OR DOCTYPE(re)) AND LANGUAGE(english)"

    def __init__(
        self,
        http_client: RateLimitedHttpClient,
        api_key: str,
        endpoint: str = "https://api.elsevier.com/content/search/scopus",
        inst_token: str = "",
        preferred_view: str = "COMPLETE",
        max_retrievable_per_year: int = 5000,
    ) -> None:
        if not api_key:
            raise ValueError("SCOPUS_API_KEY is required for ScopusSearchClient")
        self.http_client = http_client
        self.api_key = api_key
        self.endpoint = endpoint
        self.inst_token = inst_token
        self.preferred_view = (preferred_view or "STANDARD").upper()
        self.effective_view = self.preferred_view
        self.max_retrievable_per_year = max_retrievable_per_year
        self.requests_made = 0

    def _headers(self) -> dict[str, str]:
        headers = {"X-ELS-APIKey": self.api_key, "Accept": "application/json"}
        if self.inst_token:
            headers["X-ELS-Insttoken"] = self.inst_token
        return headers

    def _get_page(self, query: str, start: int, count: int) -> dict[str, Any]:
        params = {
            "query": query,
            "start": start,
            "count": count,
            "view": self.effective_view,
        }
        try:
            data = self.http_client.get_json(self.endpoint, params=params, headers=self._headers())
            self.requests_made += 1
            return data
        except HttpClientError as exc:
            if exc.status_code in (401, 403) and self.effective_view != "STANDARD":
                logger.warning(
                    "Scopus view=%s returned HTTP %s (no InstToken/entitlement); falling back to view=STANDARD.",
                    self.effective_view,
                    exc.status_code,
                )
                self.effective_view = "STANDARD"
                params["view"] = "STANDARD"
                data = self.http_client.get_json(self.endpoint, params=params, headers=self._headers())
                self.requests_made += 1
                return data
            raise

    def query_count(self, query: str) -> int:
        """Return total matching record count for a Scopus Search query."""
        data = self._get_page(query=query, start=0, count=1)
        return int(data.get("search-results", {}).get("opensearch:totalResults", 0))

    def run_pilot_blocks(self, queries_cfg: dict[str, Any]) -> tuple[dict[str, int], int]:
        """Run all 5 Scopus pilot blocks plus the API full query and return hit counts."""
        sc_cfg = queries_cfg["scopus"]
        block_counts: dict[str, int] = {}
        for block_key, raw_block in sc_cfg["pilot_blocks"].items():
            clean_block = " ".join(raw_block.split())
            block_query = f"({clean_block}) AND {self.DEFAULT_API_FILTERS}"
            block_counts[block_key] = self.query_count(block_query)
            logger.info("Scopus pilot %s: %d", block_key, block_counts[block_key])

        full_query = " ".join(sc_cfg["api_full_query"].split())
        final_hits = self.query_count(full_query)
        logger.info("Scopus API full query (%s): %d", self.effective_view, final_hits)
        return block_counts, final_hits

    def _paginate_query(
        self,
        query: str,
        page_size: int,
        seen_ids: set[str],
        handle: Any,
    ) -> tuple[int, int, int]:
        """Paginate a single Scopus query <= 5,000 hits and write unique entries."""
        first = self._get_page(query=query, start=0, count=page_size)
        sr = first.get("search-results", {})
        total = int(sr.get("opensearch:totalResults", 0))
        pages = 1
        written = 0

        def _write_entries(entries: list[dict[str, Any]]) -> int:
            added = 0
            for entry in entries:
                if entry.get("error"):
                    continue
                rec_id = str(entry.get("eid") or entry.get("dc:identifier") or "")
                if rec_id and rec_id in seen_ids:
                    continue
                if rec_id:
                    seen_ids.add(rec_id)
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                added += 1
            return added

        written += _write_entries(sr.get("entry") or [])
        start = page_size
        while written < total and start < total:
            payload = self._get_page(query=query, start=start, count=page_size)
            pages += 1
            entries = payload.get("search-results", {}).get("entry") or []
            if not entries:
                break
            written += _write_entries(entries)
            start += page_size
        return total, written, pages

    def fetch_all_documents(
        self,
        query: str,
        output_jsonl: Path,
        page_size: int = 25,
        start_year: int = 2006,
        end_year: int = 2026,
    ) -> dict[str, Any]:
        """Fetch all matching Scopus records into UTF-8 JSONL (year-sliced if >5000)."""
        clean_query = " ".join(query.split())
        effective_count = max(1, min(25, page_size))
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)

        total_reported = self.query_count(clean_query)
        seen_ids: set[str] = set()
        records_written = 0
        pages_fetched = 0

        with output_jsonl.open("w", encoding="utf-8") as handle:
            if total_reported <= self.max_retrievable_per_year:
                _, records_written, pages_fetched = self._paginate_query(
                    query=clean_query,
                    page_size=effective_count,
                    seen_ids=seen_ids,
                    handle=handle,
                )
            else:
                for yr in range(start_year, end_year + 1):
                    yr_query = PUBYEAR_WINDOW_RE.sub(f"PUBYEAR = {yr}", clean_query)
                    _, w_yr, p_yr = self._paginate_query(
                        query=yr_query,
                        page_size=effective_count,
                        seen_ids=seen_ids,
                        handle=handle,
                    )
                    records_written += w_yr
                    pages_fetched += p_yr

        return {
            "total_reported": total_reported,
            "records_written": records_written,
            "pages_fetched": pages_fetched,
            "requests_made": self.requests_made,
            "effective_view": self.effective_view,
            "output_path": str(output_jsonl),
        }
