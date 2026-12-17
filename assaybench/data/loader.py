"""Load the cached snapshot into pandas frames."""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "snapshot"

STRING_COLUMNS = [
    "target_chembl_id",
    "assay_chembl_id",
    "assay_type",
    "assay_description",
    "molecule_chembl_id",
    "canonical_smiles",
    "type",
    "relation",
    "units",
    "data_validity_comment",
]


def snapshot_dir() -> Path:
    """Return the snapshot directory, overridable with ``ASSAYBENCH_SNAPSHOT``."""
    override = os.environ.get("ASSAYBENCH_SNAPSHOT")
    return Path(override).expanduser().resolve() if override else DEFAULT_SNAPSHOT_DIR


class SnapshotMissingError(RuntimeError):
    """Raised when the cached snapshot is not on disk."""


@functools.lru_cache(maxsize=4)
def _load(directory: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    path = Path(directory)
    activities_path = path / "activities.csv"
    if not activities_path.exists():
        raise SnapshotMissingError(
            f"no snapshot at {path}. Run `assaybench download` to fetch it from ChEMBL."
        )
    activities = pd.read_csv(
        activities_path,
        dtype={column: "string" for column in STRING_COLUMNS},
        keep_default_na=False,
        na_values=[],
    )
    activities["activity_id"] = activities["activity_id"].astype("int64")
    activities["value"] = pd.to_numeric(activities["value"], errors="coerce")
    activities["document_year"] = pd.to_numeric(activities["document_year"], errors="coerce")
    targets = pd.read_csv(path / "targets.csv", keep_default_na=False, na_values=[])
    meta_text = (path / "snapshot_meta.json").read_text(encoding="utf-8")
    return activities, targets, meta_text


def load_activities() -> pd.DataFrame:
    """Return the activity table (a defensive copy)."""
    activities, _, _ = _load(str(snapshot_dir()))
    return activities.copy()


def load_targets() -> pd.DataFrame:
    """Return the target table (a defensive copy)."""
    _, targets, _ = _load(str(snapshot_dir()))
    return targets.copy()


def load_meta() -> dict[str, Any]:
    """Return the snapshot metadata."""
    _, _, meta_text = _load(str(snapshot_dir()))
    parsed: dict[str, Any] = json.loads(meta_text)
    return parsed


def snapshot_available() -> bool:
    """True when a snapshot is cached on disk."""
    return (snapshot_dir() / "activities.csv").exists()


__all__ = [
    "DEFAULT_SNAPSHOT_DIR",
    "SnapshotMissingError",
    "load_activities",
    "load_meta",
    "load_targets",
    "snapshot_available",
    "snapshot_dir",
]
