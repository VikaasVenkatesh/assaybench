"""Download a reproducible ChEMBL subset once and cache it on disk.

Every request is ordered by ``activity_id`` and paginated with explicit
offsets, so repeated downloads of the same ChEMBL release produce byte-identical
CSV files. The ChEMBL release version and the download date are written to
``snapshot_meta.json`` next to the data.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from assaybench.data.schema import (
    ACTIVITY_COLUMNS,
    KEPT_TYPES,
    ROWS_PER_TARGET,
    SNAPSHOT_TARGETS,
    TARGET_COLUMNS,
)

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
PAGE_SIZE = 200
USER_AGENT = "assaybench/0.1 (research benchmark; contact via repository issues)"
MAX_DESCRIPTION_CHARS = 220


def _get(path: str, params: dict[str, str | int]) -> dict[str, Any]:
    """GET one ChEMBL JSON page, retrying a few times on transient failures."""
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(
                f"{CHEMBL_BASE}/{path}.json",
                params=params,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=60,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            return payload
        except Exception as exc:
            last_error = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"ChEMBL request failed after retries: {path} {params}") from last_error


def chembl_status() -> dict[str, Any]:
    """Return the ChEMBL ``status`` payload (release version, record counts)."""
    return _get("status", {})


def _clean(value: Any) -> str:
    """Render a ChEMBL field as a CSV cell, collapsing whitespace."""
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    return " ".join(text.split())


def fetch_target(target_id: str) -> dict[str, str]:
    """Fetch one target's metadata."""
    payload = _get("target", {"target_chembl_id": target_id})
    targets = payload.get("targets", [])
    if not targets:
        raise RuntimeError(f"target not found in ChEMBL: {target_id}")
    target = targets[0]
    return {
        "target_chembl_id": _clean(target.get("target_chembl_id")),
        "pref_name": _clean(target.get("pref_name")),
        "organism": _clean(target.get("organism")),
        "target_type": _clean(target.get("target_type")),
    }


def fetch_activities(target_id: str, limit: int = ROWS_PER_TARGET) -> list[dict[str, str]]:
    """Fetch up to ``limit`` activity rows for one target, in ``activity_id`` order."""
    rows: list[dict[str, str]] = []
    offset = 0
    while len(rows) < limit:
        payload = _get(
            "activity",
            {
                "target_chembl_id": target_id,
                "limit": PAGE_SIZE,
                "offset": offset,
                "order_by": "activity_id",
            },
        )
        activities = payload.get("activities", [])
        if not activities:
            break
        for activity in activities:
            if activity.get("standard_type") not in KEPT_TYPES:
                continue
            description = _clean(activity.get("assay_description"))[:MAX_DESCRIPTION_CHARS]
            rows.append(
                {
                    "activity_id": _clean(activity.get("activity_id")),
                    "target_chembl_id": _clean(activity.get("target_chembl_id")),
                    "assay_chembl_id": _clean(activity.get("assay_chembl_id")),
                    "assay_type": _clean(activity.get("assay_type")),
                    "assay_description": description,
                    "molecule_chembl_id": _clean(activity.get("molecule_chembl_id")),
                    "canonical_smiles": _clean(activity.get("canonical_smiles")),
                    # Raw, un-standardised measurement fields on purpose.
                    "type": _clean(activity.get("type")),
                    "relation": _clean(activity.get("relation")),
                    "value": _clean(activity.get("value")),
                    "units": _clean(activity.get("units")),
                    "document_year": _clean(activity.get("document_year")),
                    "data_validity_comment": _clean(activity.get("data_validity_comment")),
                }
            )
            if len(rows) >= limit:
                break
        offset += PAGE_SIZE
        if offset >= int(payload["page_meta"]["total_count"]):
            break
    return rows


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def download_snapshot(out_dir: Path, targets: tuple[str, ...] = SNAPSHOT_TARGETS) -> Path:
    """Download the snapshot into ``out_dir`` and return that directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    status = chembl_status()

    activity_rows: list[dict[str, str]] = []
    target_rows: list[dict[str, str]] = []
    for target_id in targets:
        meta = fetch_target(target_id)
        rows = fetch_activities(target_id)
        activity_rows.extend(rows)
        target_rows.append(
            {
                **meta,
                "n_activities": str(len(rows)),
                "n_assays": str(len({row["assay_chembl_id"] for row in rows})),
            }
        )

    activity_rows.sort(key=lambda row: int(row["activity_id"]))
    target_rows.sort(key=lambda row: row["target_chembl_id"])

    _write_csv(out_dir / "activities.csv", ACTIVITY_COLUMNS, activity_rows)
    _write_csv(out_dir / "targets.csv", TARGET_COLUMNS, target_rows)

    snapshot_meta: dict[str, Any] = {
        "source": "ChEMBL web services",
        "source_url": CHEMBL_BASE,
        "chembl_db_version": status.get("chembl_db_version"),
        "chembl_release_date": status.get("chembl_release_date"),
        "downloaded_utc": datetime.now(UTC).strftime("%Y-%m-%d"),
        "targets": list(targets),
        "rows_per_target_cap": ROWS_PER_TARGET,
        "kept_measurement_types": list(KEPT_TYPES),
        "n_activity_rows": len(activity_rows),
        "license": "Creative Commons Attribution-Share Alike 3.0 Unported (CC BY-SA 3.0)",
    }
    (out_dir / "snapshot_meta.json").write_text(
        json.dumps(snapshot_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out_dir


__all__ = ["chembl_status", "download_snapshot", "fetch_activities", "fetch_target"]
