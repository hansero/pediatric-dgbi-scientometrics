"""Rate-limited HTTP client with SQLite response caching and strict secret masking."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlencode

import requests
from dotenv import dotenv_values

logger = logging.getLogger(__name__)

SECRET_QUERY_PARAM_RE = re.compile(r"([?&](?:api_key|apikey|x-api-key|x-els-apikey)=)[^&\s]+", re.IGNORECASE)


def mask_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Redact API keys and secret query parameters from logs or error messages."""
    masked = SECRET_QUERY_PARAM_RE.sub(r"\1***", text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            masked = masked.replace(secret, "***")
    return masked


@dataclass(frozen=True)
class EnvSettings:
    """Runtime environment settings loaded safely without exposing secrets in repr."""

    ncbi_email: str = ""
    ncbi_api_key: str = field(default="", repr=False)
    ncbi_tool: str = "pediatric_dgbi_bibliometrics"
    scopus_api_key: str = field(default="", repr=False)
    scopus_inst_token: str = field(default="", repr=False)
    scopus_search_endpoint: str = "https://api.elsevier.com/content/search/scopus"
    scopus_search_view: str = "COMPLETE"
    scopus_max_retrievable_per_year: int = 5000
    wos_api_key: str = field(default="", repr=False)
    wos_api_base: str = "https://api.clarivate.com/apis/wos-starter/v1"
    wos_database: str = "WOS"
    wos_daily_request_limit: int = 5000

    def active_secrets(self) -> tuple[str, ...]:
        """Return non-empty secret strings for redaction."""
        return tuple(
            val for val in (self.ncbi_api_key, self.scopus_api_key, self.scopus_inst_token, self.wos_api_key) if val
        )


def load_env_settings(project_root: Path | None = None) -> EnvSettings:
    """Load credentials from `.env` (fallback to process environment)."""
    env_map: dict[str, str] = {}
    if project_root is not None:
        env_path = project_root / ".env"
        if env_path.exists():
            raw = dotenv_values(env_path)
            env_map = {k: v for k, v in raw.items() if v is not None}

    def _get(name: str, default: str = "") -> str:
        return (os.environ.get(name) or env_map.get(name) or default).strip()

    def _get_int(name: str, default: int) -> int:
        raw_val = _get(name, str(default))
        try:
            return int(raw_val)
        except ValueError:
            return default

    return EnvSettings(
        ncbi_email=_get("NCBI_EMAIL"),
        ncbi_api_key=_get("NCBI_API_KEY"),
        ncbi_tool=_get("NCBI_TOOL", "pediatric_dgbi_bibliometrics"),
        scopus_api_key=_get("SCOPUS_API_KEY"),
        scopus_inst_token=_get("SCOPUS_INST_TOKEN"),
        scopus_search_endpoint=_get("SCOPUS_SEARCH_ENDPOINT", "https://api.elsevier.com/content/search/scopus"),
        scopus_search_view=_get("SCOPUS_SEARCH_VIEW", "COMPLETE"),
        scopus_max_retrievable_per_year=_get_int("SCOPUS_MAX_RETRIEVABLE_PER_YEAR", 5000),
        wos_api_key=_get("WOS_API_KEY"),
        wos_api_base=_get("WOS_API_BASE", "https://api.clarivate.com/apis/wos-starter/v1").rstrip("/"),
        wos_database=_get("WOS_DATABASE", "WOS"),
        wos_daily_request_limit=_get_int("WOS_DAILY_REQUEST_LIMIT", 5000),
    )


class HttpClientError(RuntimeError):
    """HTTP error carrying status code and redacted message."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SqliteResponseCache:
    """Lightweight SQLite cache for deterministic HTTP GET JSON/text responses."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS http_cache (
                    namespace TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    fetched_at_iso TEXT NOT NULL,
                    PRIMARY KEY (namespace, cache_key)
                )
                """
            )
            conn.commit()

    def get(self, namespace: str, cache_key: str) -> str | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload FROM http_cache WHERE namespace = ? AND cache_key = ?",
                (namespace, cache_key),
            ).fetchone()
        return row[0] if row else None

    def set(self, namespace: str, cache_key: str, payload: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO http_cache (namespace, cache_key, payload, fetched_at_iso)
                VALUES (?, ?, ?, ?)
                """,
                (namespace, cache_key, payload, now_iso),
            )
            conn.commit()


class RateLimitedHttpClient:
    """HTTP client enforcing rate limits, exponential backoff, and secret masking."""

    RETRYABLE_STATUSES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        min_interval_sec: float = 0.25,
        timeout_sec: float = 30.0,
        max_retries: int = 4,
        secrets: Iterable[str] = (),
        session: requests.Session | None = None,
        cache: SqliteResponseCache | None = None,
    ) -> None:
        self.min_interval_sec = min_interval_sec
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.secrets = tuple(secrets)
        self.session = session or requests.Session()
        self.cache = cache
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

    @staticmethod
    def _build_cache_key(url: str, params: dict[str, Any] | None) -> str:
        safe_params = {
            k: v
            for k, v in sorted((params or {}).items())
            if k.lower() not in {"api_key", "apikey"}
        }
        raw = f"{url}?{urlencode(safe_params, doseq=True)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_text(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cache_namespace: str | None = None,
    ) -> str:
        """Execute a rate-limited GET request returning decoded response text."""
        cache_key = self._build_cache_key(url, params)
        if self.cache and cache_namespace:
            cached = self.cache.get(cache_namespace, cache_key)
            if cached is not None:
                return cached

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                response = self.session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.timeout_sec,
                )
                self._last_request_ts = time.monotonic()
            except requests.RequestException as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(30.0, 1.5 * (2**attempt)))
                continue

            if response.status_code in self.RETRYABLE_STATUSES:
                retry_after = response.headers.get("Retry-After", "")
                wait_sec = float(retry_after) if retry_after.isdigit() else min(30.0, 1.5 * (2**attempt))
                if attempt >= self.max_retries:
                    safe_msg = mask_secrets(
                        f"HTTP {response.status_code} on {url}: {response.text[:250]}",
                        self.secrets,
                    )
                    raise HttpClientError(safe_msg, status_code=response.status_code)
                time.sleep(wait_sec)
                continue

            if response.status_code >= 400:
                safe_msg = mask_secrets(
                    f"HTTP {response.status_code} on {url}: {response.text[:300]}",
                    self.secrets,
                )
                raise HttpClientError(safe_msg, status_code=response.status_code)

            text_payload = response.text
            if self.cache and cache_namespace:
                self.cache.set(cache_namespace, cache_key, text_payload)
            return text_payload

        safe_err = mask_secrets(f"Request failed for {url}: {last_exc}", self.secrets)
        raise HttpClientError(safe_err)

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cache_namespace: str | None = None,
    ) -> dict[str, Any]:
        """Execute a rate-limited GET request returning parsed JSON."""
        text_payload = self.get_text(
            url=url,
            params=params,
            headers=headers,
            cache_namespace=cache_namespace,
        )
        return json.loads(text_payload)
