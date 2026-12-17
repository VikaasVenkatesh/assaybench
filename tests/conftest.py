"""Shared fixtures: a small synthetic snapshot plus access to the cached one."""

from __future__ import annotations

import pandas as pd
import pytest

from assaybench.config import EnvConfig
from assaybench.data.loader import snapshot_available
from assaybench.env import AssayEnv
from assaybench.types import AnswerKind, GroundTruth, TaskFamily, TaskSpec

requires_snapshot = pytest.mark.skipif(
    not snapshot_available(),
    reason="no cached ChEMBL snapshot; run `assaybench download`",
)


@pytest.fixture
def tiny_activities() -> pd.DataFrame:
    """A hand-built activity table with one row per situation that matters."""
    rows = [
        # id, target, assay, type, relation, value, units, comment
        (1, "CHEMBLT1", "CHEMBLA1", "IC50", "=", 41.0, "nM", ""),
        (2, "CHEMBLT1", "CHEMBLA1", "IC50", "=", 0.041, "uM", ""),
        (3, "CHEMBLT1", "CHEMBLA1", "IC50", ">", 10000.0, "nM", ""),
        (4, "CHEMBLT1", "CHEMBLA2", "IC50", "=", 50.0, "%", ""),
        (5, "CHEMBLT1", "CHEMBLA2", "pIC50", "=", 7.5, "", ""),
        (6, "CHEMBLT1", "CHEMBLA2", "IC50", "", None, "nM", "Potential missing data"),
        (7, "CHEMBLT2", "CHEMBLA3", "Ki", "=", 0.5, "nM", ""),
        (8, "CHEMBLT2", "CHEMBLA3", "Ki", "=", 2.0, "uM", "Outside typical range"),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "activity_id",
            "target_chembl_id",
            "assay_chembl_id",
            "type",
            "relation",
            "value",
            "units",
            "data_validity_comment",
        ],
    )
    frame["assay_type"] = "B"
    frame["assay_description"] = "synthetic assay"
    frame["molecule_chembl_id"] = [f"CHEMBLM{index}" for index in range(1, len(frame) + 1)]
    # Aspirin, valid and cheap for RDKit to parse.
    frame["canonical_smiles"] = "CC(=O)Oc1ccccc1C(=O)O"
    frame["document_year"] = 2020
    return frame


@pytest.fixture
def tiny_targets() -> pd.DataFrame:
    """Targets matching ``tiny_activities``."""
    return pd.DataFrame(
        [
            ("CHEMBLT1", "Synthetic kinase", "Homo sapiens", "SINGLE PROTEIN", 6, 2),
            ("CHEMBLT2", "Synthetic receptor", "Homo sapiens", "SINGLE PROTEIN", 2, 1),
        ],
        columns=[
            "target_chembl_id",
            "pref_name",
            "organism",
            "target_type",
            "n_activities",
            "n_assays",
        ],
    )


@pytest.fixture
def tiny_task() -> TaskSpec:
    """An integer-answer task over the synthetic table."""
    return TaskSpec(
        task_id="tiny_count",
        family=TaskFamily.LOOKUP_FILTER,
        prompt="How many CHEMBLT1 IC50 equality rows are there?",
        answer_kind=AnswerKind.INTEGER,
    )


@pytest.fixture
def tiny_env(
    tiny_activities: pd.DataFrame, tiny_targets: pd.DataFrame, tiny_task: TaskSpec
) -> AssayEnv:
    """An environment over the synthetic table with a two-row answer."""
    return AssayEnv(
        tasks={tiny_task.task_id: tiny_task},
        ground_truth={
            tiny_task.task_id: GroundTruth(task_id=tiny_task.task_id, value=2, support=("1", "2"))
        },
        config=EnvConfig(max_steps=6, rows_per_page=3, observation_char_budget=400),
        activities=tiny_activities,
        targets=tiny_targets,
    )
