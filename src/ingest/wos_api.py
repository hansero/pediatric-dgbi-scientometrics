"""Web of Science Starter API v1 client for pilot counts and document retrieval."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.utils.http_client import RateLimitedHttpClient

logger = logging.getLogger(__name__)


class WosStarterClient:
    """Client for Clarivate Web of Science Starter API v1."""

    DEFAULT_FILTERS = "PY=(2006-2026) AND DT=(Article OR Review)"

    def __init__(
        self,
        http_client: RateLimitedHttpClient,
        api_key: str,
        base_url: str = "https://api.clarivate.com/apis/wos-starter/v1",
        db: str = "WOS",
        daily_limit: int = 5000,
    ) -> None:
        if not api_key:
            raise ValueError("WOS_API_KEY is required for WosStarterClient")
        self.http_client = http_client
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.db = db
        self.daily_limit = daily_limit
        self.requests_made = 0

    def _headers(self) -> dict[str, str]:
        return {"X-ApiKey": self.api_key, "Accept": "application/json"}

    def _get_page(self, query: str, page: int, limit: int) -> dict[str, Any]:
        if self.requests_made >= self.daily_limit:
            raise RuntimeError(
                f"WoS Starter daily request guard reached ({self.daily_limit} requests)"
            )
        url = f"{self.base_url}/documents"
        params = {"db": self.db, "q": query, "limit": limit, "page": page}
        data = self.http_client.get_json(url, params=params, headers=self._headers())
        self.requests_made += 1
        return data

    def query_count(self, query: str) -> int:
        """Return total matching document count for a WoS Starter query."""
        data = self._get_page(query=query, page=1, limit=1)
        return int(data.get("metadata", {}).get("total", 0))

    def run_pilot_blocks(self, queries_cfg: dict[str, Any]) -> tuple[dict[str, int], int]:
        """Run all 5 WoS pilot blocks plus the API full query and return hit counts."""
        wos_cfg = queries_cfg["wos"]
        block_counts: dict[str, int] = {}
        for block_key, raw_block in wos_cfg["pilot_blocks"].items():
            clean_block = " ".join(raw_block.split())
            block_query = f"({clean_block}) AND {self.DEFAULT_FILTERS}"
            block_counts[block_key] = self.query_count(block_query)
            logger.info("WoS pilot %s: %d", block_key, block_counts[block_key])

        full_query = " ".join(wos_cfg["api_full_query"].split())
        final_hits = self.query_count(full_query)
        logger.info("WoS API full query: %d", final_hits)
        return block_counts, final_hits

    def fetch_all_documents(
        self,
        query: str,
        output_jsonl: Path,
        page_size: int = 50,
    ) -> dict[str, Any]:
        """Fetch all paginated WoS documents and write them as UTF-8 JSONL."""
        clean_query = " ".join(query.split())
        limit = max(1, min(50, page_size))
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)

        first_page = self._get_page(query=clean_query, page=1, limit=limit)
        total = int(first_page.get("metadata", {}).get("total", 0))

        seen_uids: set[str] = set()
        records_written = 0
        pages_fetched = 1

        with output_jsonl.open("w", encoding="utf-8") as handle:
            def _write_hits(hits: list[dict[str, Any]]) -> int:
                written_here = 0
                for hit in hits:
                    uid = str(hit.get("uid") or "")
                    if uid and uid in seen_uids:
                        continue
                    if uid:
                        seen_uids.add(uid)
                    handle.write(json.dumps(hit, ensure_ascii=False) + "\n")
                    written_here += 1
                return written_here

            records_written += _write_hits(first_page.get("hits") or [])
            page = 2
            while records_written < total:
                payload = self._get_page(query=clean_query, page=page, limit=limit)
                pages_fetched += 1
                hits = payload.get("hits") or []
                if not hits:
                    break
                added = _write_hits(hits)
                records_written += added
                if added == 0 and len(hits) < limit:
                    break
                page += 1

        return {
            "total_reported": total,
            "records_written": records_written,
            "pages_fetched": pages_fetched,
            "requests_made": self.requests_made,
            "output_path": str(output_jsonl),
        }
