"""Read and write ``tasks/ground_truth.json``."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from assaybench.types import GroundTruth

GROUND_TRUTH_PATH = Path(__file__).resolve().parents[1] / "tasks" / "ground_truth.json"


def build_ground_truth(path: Path = GROUND_TRUTH_PATH) -> dict[str, GroundTruth]:
    """Derive every answer from the cached snapshot and write it to ``path``."""
    from assaybench.data.loader import load_activities, load_meta
    from tasks.solutions import solve_all

    answers = solve_all(load_activities())
    meta = load_meta()
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d"),
        "chembl_db_version": meta.get("chembl_db_version"),
        "snapshot_rows": meta.get("n_activity_rows"),
        "answers": {
            task_id: {
                "value": truth.value,
                "units": truth.units,
                "support": list(truth.support),
                "derivation": truth.derivation,
            }
            for task_id, truth in answers.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return answers


def load_ground_truth(path: Path = GROUND_TRUTH_PATH) -> dict[str, GroundTruth]:
    """Load the generated answers, raising a clear error when they are missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run `assaybench build-truth` to derive answers from the snapshot."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        task_id: GroundTruth(
            task_id=task_id,
            value=entry["value"],
            units=entry.get("units", ""),
            support=tuple(entry.get("support", ())),
            derivation=entry.get("derivation", ""),
        )
        for task_id, entry in payload["answers"].items()
    }


__all__ = ["GROUND_TRUTH_PATH", "build_ground_truth", "load_ground_truth"]
