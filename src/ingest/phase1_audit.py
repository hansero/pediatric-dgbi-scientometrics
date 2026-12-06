"""Phase 1 raw export auditing, SHA-256 hashing, and PRISMA-S logging."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WOS_MANDATORY_TAGS = ("TI", "AB", "PY", "TC", "DI", "DT")
WOS_FUNDING_TAGS = ("FU", "FX")
WOS_TAG_RE = re.compile(r"^([A-Z0-9]{2})(?:\s|$)")

SCOPUS_MANDATORY_FIELD_GROUPS = {
    "title": ("title",),
    "abstract": ("abstract",),
    "year": ("year",),
    "document_type": ("document type",),
    "doi": ("doi",),
    "cited_by": ("cited by", "citations"),
}
SCOPUS_FUNDING_FIELD_OPTIONS = ("funding details", "funding texts", "funding text")

PILOT_BLOCK_KEYS = (
    "block_1_colic_ids",
    "block_2_regurgitation",
    "block_3_dyschezia",
    "block_4_functional_diarrhea",
    "block_5_dgbi_umbrella",
)


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_log_payload() -> dict[str, Any]:
    return {
        "protocol_version": "v1.0",
        "plan_version": "v2.0",
        "execution_date_iso": None,
        "wos_pilot_blocks": {k: None for k in PILOT_BLOCK_KEYS},
        "scopus_pilot_blocks": {k: None for k in PILOT_BLOCK_KEYS},
        "wos_final_hits": None,
        "scopus_final_hits": None,
        "notes": [],
        "raw_files": {"wos": [], "scopus": []},
        "same_calendar_day_check": {"passed": False, "dates_detected": []},
        "gate_1_status": "PENDING_RAW_EXPORT",
    }


def _load_execution_log(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return _default_log_payload()
    with log_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        return _default_log_payload()
    return data


def _save_execution_log(log_path: Path, payload: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _file_metadata(path: Path, rel_dir: str) -> dict[str, Any]:
    mtime_epoch = path.stat().st_mtime
    dt_local = datetime.fromtimestamp(mtime_epoch).astimezone()
    dt_utc = datetime.fromtimestamp(mtime_epoch, tz=timezone.utc)
    return {
        "file_name": path.name,
        "relative_path": f"{rel_dir}/{path.name}",
        "bytes": path.stat().st_size,
        "sha256": compute_sha256(path),
        "mtime_epoch": mtime_epoch,
        "modified_local_iso": dt_local.isoformat(timespec="seconds"),
        "modified_local_date": dt_local.strftime("%Y-%m-%d"),
        "modified_utc_iso": dt_utc.isoformat(timespec="seconds"),
        "modified_utc_date": dt_utc.strftime("%Y-%m-%d"),
    }


def inspect_wos_plain_text(path: Path) -> dict[str, Any]:
    """Inspect a WoSCC Plain Text export file for record count and required tags."""
    record_count = 0
    seen_tags: set[str] = set()
    has_header = False

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if line.startswith("FN ") or line.startswith("VR "):
                has_header = True
            match = WOS_TAG_RE.match(line)
            if match:
                tag = match.group(1)
                seen_tags.add(tag)
                if tag == "ER":
                    record_count += 1

    missing_mandatory = [tag for tag in WOS_MANDATORY_TAGS if tag not in seen_tags]
    has_funding_tags = any(tag in seen_tags for tag in WOS_FUNDING_TAGS)
    meta = _file_metadata(path, "data/raw/wos")
    meta.update(
        {
            "format": "wos_plain_text",
            "has_wos_header": has_header,
            "record_count": record_count,
            "missing_mandatory_tags": missing_mandatory,
            "has_funding_tags": has_funding_tags,
        }
    )
    return meta


def inspect_wos_jsonl(path: Path) -> dict[str, Any]:
    """Inspect a WoS Starter API JSONL export file for record count and core fields."""
    record_count = 0
    missing_fields: set[str] = {"uid", "title", "publishYear", "citations"}

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            record_count += 1
            if item.get("uid"):
                missing_fields.discard("uid")
            if item.get("title"):
                missing_fields.discard("title")
            if (item.get("source") or {}).get("publishYear") is not None:
                missing_fields.discard("publishYear")
            if item.get("citations") is not None:
                missing_fields.discard("citations")

    meta = _file_metadata(path, "data/raw/wos")
    meta.update(
        {
            "format": "wos_api_jsonl",
            "record_count": record_count,
            "missing_mandatory_tags": sorted(missing_fields) if record_count > 0 else ["empty_file"],
            "has_funding_tags": False,
            "requires_phase2_enrichment": True,
        }
    )
    return meta


def inspect_scopus_csv(path: Path) -> dict[str, Any]:
    """Inspect a Scopus CSV export file for row count and required columns."""
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        lower_headers = {col.strip().lower() for col in fieldnames}
        row_count = sum(1 for _ in reader)

    missing_mandatory: list[str] = []
    for canonical_name, aliases in SCOPUS_MANDATORY_FIELD_GROUPS.items():
        if not any(alias in lower_headers for alias in aliases):
            missing_mandatory.append(canonical_name)

    has_funding_column = any(alias in lower_headers for alias in SCOPUS_FUNDING_FIELD_OPTIONS)
    meta = _file_metadata(path, "data/raw/scopus")
    meta.update(
        {
            "format": "scopus_csv",
            "record_count": row_count,
            "column_count": len(fieldnames),
            "missing_mandatory_columns": missing_mandatory,
            "has_funding_column": has_funding_column,
        }
    )
    return meta


def inspect_scopus_jsonl(path: Path) -> dict[str, Any]:
    """Inspect a Scopus Search API JSONL export file for record count and core fields."""
    record_count = 0
    missing_fields: set[str] = {"eid_or_id", "title", "coverDate", "citedby_count"}

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            record_count += 1
            if item.get("eid") or item.get("dc:identifier"):
                missing_fields.discard("eid_or_id")
            if item.get("dc:title"):
                missing_fields.discard("title")
            if item.get("prism:coverDate"):
                missing_fields.discard("coverDate")
            if item.get("citedby-count") is not None:
                missing_fields.discard("citedby_count")

    meta = _file_metadata(path, "data/raw/scopus")
    meta.update(
        {
            "format": "scopus_api_jsonl",
            "record_count": record_count,
            "missing_mandatory_columns": sorted(missing_fields) if record_count > 0 else ["empty_file"],
            "has_funding_column": False,
            "requires_phase2_enrichment": True,
        }
    )
    return meta


def record_pilot_hits(
    project_root: Path,
    db: str,
    block_counts: dict[str, int],
    final_hits: int,
    notes: str | None = None,
) -> dict[str, Any]:
    """Record WoSCC or Scopus pilot block hit counts in `search_execution_log.json`."""
    db_norm = db.strip().lower()
    if db_norm not in ("wos", "scopus"):
        raise ValueError(f"Unsupported db {db!r}; expected 'wos' or 'scopus'")

    log_path = project_root / "data" / "raw" / "search_execution_log.json"
    payload = _load_execution_log(log_path)
    target_blocks_key = f"{db_norm}_pilot_blocks"
    target_final_key = f"{db_norm}_final_hits"

    existing_blocks = payload.get(target_blocks_key) or {}
    for key in PILOT_BLOCK_KEYS:
        if key in block_counts and block_counts[key] is not None:
            existing_blocks[key] = int(block_counts[key])
    payload[target_blocks_key] = existing_blocks
    payload[target_final_key] = int(final_hits)
    payload["execution_date_iso"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    if notes:
        note_list = payload.setdefault("notes", [])
        note_list.append(
            {
                "timestamp": payload["execution_date_iso"],
                "db": db_norm,
                "note": notes,
            }
        )

    _save_execution_log(log_path, payload)
    return payload


def verify_raw_exports(project_root: Path, update_log: bool = True) -> dict[str, Any]:
    """Inspect WoSCC (`.txt`/`.jsonl`) and Scopus (`.csv`/`.jsonl`/`.bib`) exports."""
    wos_dir = project_root / "data" / "raw" / "wos"
    scopus_dir = project_root / "data" / "raw" / "scopus"
    log_path = project_root / "data" / "raw" / "search_execution_log.json"

    wos_txt = sorted(p for p in wos_dir.glob("*.txt") if p.is_file()) if wos_dir.exists() else []
    wos_jsonl = sorted(p for p in wos_dir.glob("*.jsonl") if p.is_file()) if wos_dir.exists() else []
    scopus_csv = sorted(p for p in scopus_dir.glob("*.csv") if p.is_file()) if scopus_dir.exists() else []
    scopus_jsonl = sorted(p for p in scopus_dir.glob("*.jsonl") if p.is_file()) if scopus_dir.exists() else []
    scopus_bib = sorted(p for p in scopus_dir.glob("*.bib") if p.is_file()) if scopus_dir.exists() else []

    wos_txt_reports = [inspect_wos_plain_text(p) for p in wos_txt]
    wos_jsonl_reports = [inspect_wos_jsonl(p) for p in wos_jsonl]
    scopus_csv_reports = [inspect_scopus_csv(p) for p in scopus_csv]
    scopus_jsonl_reports = [inspect_scopus_jsonl(p) for p in scopus_jsonl]

    wos_reports = wos_txt_reports if wos_txt_reports else wos_jsonl_reports
    archived_wos = wos_jsonl_reports if wos_txt_reports else []
    scopus_reports = scopus_csv_reports if scopus_csv_reports else scopus_jsonl_reports
    archived_scopus = scopus_jsonl_reports if scopus_csv_reports else []

    scopus_backups = [
        {
            "file_name": p.name,
            "relative_path": f"data/raw/scopus/{p.name}",
            "bytes": p.stat().st_size,
            "sha256": compute_sha256(p),
        }
        for p in scopus_bib
    ]

    export_dates = sorted({item["modified_local_date"] for item in wos_reports + scopus_reports})
    utc_dates = sorted({item["modified_utc_date"] for item in wos_reports + scopus_reports})
    epochs = [float(item["mtime_epoch"]) for item in wos_reports + scopus_reports if item.get("mtime_epoch") is not None]
    span_hours = round((max(epochs) - min(epochs)) / 3600.0, 2) if len(epochs) >= 2 else 0.0
    same_day_ok = bool(
        wos_reports
        and scopus_reports
        and (len(utc_dates) == 1 or len(export_dates) == 1 or span_hours <= 24.0)
    )

    issues: list[str] = []
    if not wos_reports:
        issues.append("No WoSCC export files (.txt or .jsonl) found in data/raw/wos/")
    if not scopus_reports:
        issues.append("No Scopus export files (.csv or .jsonl) found in data/raw/scopus/")

    for item in wos_reports:
        if item["record_count"] <= 0:
            issues.append(f"{item['file_name']}: 0 WoSCC records parsed")
        if item["missing_mandatory_tags"]:
            issues.append(
                f"{item['file_name']}: missing mandatory WoSCC fields {item['missing_mandatory_tags']}"
            )
        if item["format"] == "wos_plain_text" and not item["has_funding_tags"]:
            issues.append(f"{item['file_name']}: no FU/FX funding tags detected in Plain Text export")

    for item in scopus_reports:
        if item["record_count"] <= 0:
            issues.append(f"{item['file_name']}: 0 Scopus rows parsed")
        if item["missing_mandatory_columns"]:
            issues.append(
                f"{item['file_name']}: missing mandatory Scopus fields {item['missing_mandatory_columns']}"
            )
        if item["format"] == "scopus_csv" and not item["has_funding_column"]:
            issues.append(f"{item['file_name']}: no Funding Details/Texts column detected in CSV export")

    if wos_reports and scopus_reports and not same_day_ok:
        issues.append(
            f"Same-calendar-day check warning: raw exports span multiple dates {export_dates}"
        )

    if not wos_reports and not scopus_reports:
        gate_status = "PENDING_RAW_EXPORT"
    elif not issues:
        gate_status = "READY"
    else:
        gate_status = "ACTION_REQUIRED"

    summary = {
        "gate_1_status": gate_status,
        "wos_file_count": len(wos_reports),
        "wos_total_records": sum(item["record_count"] for item in wos_reports),
        "scopus_file_count": len(scopus_reports),
        "scopus_total_records": sum(item["record_count"] for item in scopus_reports),
        "scopus_bib_backup_count": len(scopus_backups),
        "same_calendar_day_check": {
            "passed": same_day_ok,
            "dates_detected": export_dates,
            "utc_dates": utc_dates,
            "span_hours": span_hours,
        },
        "issues": issues,
        "wos_files": wos_reports,
        "scopus_files": scopus_reports,
        "archived_api_files": {"wos": archived_wos, "scopus": archived_scopus},
        "scopus_backups": scopus_backups,
    }

    if update_log:
        payload = _load_execution_log(log_path)
        payload["raw_files"] = {
            "wos": wos_reports,
            "scopus": scopus_reports,
            "scopus_bib_backups": scopus_backups,
        }
        payload["archived_api_files"] = {"wos": archived_wos, "scopus": archived_scopus}
        payload["same_calendar_day_check"] = summary["same_calendar_day_check"]
        payload["gate_1_status"] = gate_status
        payload["last_verified_iso"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        _save_execution_log(log_path, payload)

    return summary
