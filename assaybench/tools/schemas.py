"""JSON schemas for every action the environment accepts.

The same schemas are handed to the agent in the first observation and used to
validate incoming actions, so the documented surface and the enforced surface
cannot drift apart.
"""

from __future__ import annotations

import json
from typing import Any, Final

ANSWER_TOOL: Final[str] = "answer"

TOOL_SCHEMAS: Final[tuple[dict[str, Any], ...]] = (
    {
        "name": "search_targets",
        "description": (
            "Search the snapshot's protein targets by name, organism or ChEMBL id. "
            "Returns the matching targets with their activity and assay counts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Case-insensitive substring matched against target name, organism "
                        "and ChEMBL id. An empty string lists every target."
                    ),
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_assays",
        "description": (
            "List the assays recorded for one target, with the number of activity rows, "
            "the measurement types and the units that appear in each assay."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target_id": {
                    "type": "string",
                    "description": "A ChEMBL target id, e.g. CHEMBL203.",
                },
                "page": {"type": "integer", "minimum": 1, "description": "1-based page number."},
            },
            "required": ["target_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_table",
        "description": (
            "Filter the activity table and return matching rows, one page at a time. "
            "Columns: activity_id, target_chembl_id, assay_chembl_id, assay_type, "
            "assay_description, molecule_chembl_id, canonical_smiles, type, relation, "
            "value, units, document_year, data_validity_comment. "
            "Values and units are exactly as deposited in ChEMBL: units are mixed "
            "(nM, uM, %, ug.mL-1) and the relation column carries censoring such as '>'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filter": {
                    "type": "string",
                    "description": (
                        "A pandas query expression over the columns above, for example "
                        "\"target_chembl_id == 'CHEMBL203' and type == 'IC50'\". "
                        "An empty string matches every row."
                    ),
                },
                "columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Columns to return. Defaults to a compact subset.",
                },
                "page": {"type": "integer", "minimum": 1, "description": "1-based page number."},
                "sort_by": {
                    "type": "string",
                    "description": "Column to sort by before paginating. Defaults to activity_id.",
                },
                "descending": {"type": "boolean", "description": "Sort descending. Default false."},
            },
            "required": ["filter"],
            "additionalProperties": False,
        },
    },
    {
        "name": "summarize_column",
        "description": (
            "Compute one aggregate over a column of the filtered activity table. "
            "Statistics: count, n_missing, n_unique, mean, median, min, max, sum. "
            "The aggregate is computed on the raw column, so it mixes units if the "
            "filter does."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "stat": {
                    "type": "string",
                    "enum": [
                        "count",
                        "n_missing",
                        "n_unique",
                        "mean",
                        "median",
                        "min",
                        "max",
                        "sum",
                    ],
                },
                "column": {"type": "string", "description": "Column to aggregate."},
                "filter": {
                    "type": "string",
                    "description": "Optional pandas query expression, same syntax as query_table.",
                },
                "group_by": {
                    "type": "string",
                    "description": "Optional column to group by before aggregating.",
                },
            },
            "required": ["stat", "column"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_properties",
        "description": (
            "Compute RDKit physicochemical properties for a list of SMILES: molecular "
            "weight, logP (Crippen), hydrogen-bond donors, hydrogen-bond acceptors and "
            "rotatable bonds, plus the count of Lipinski rule-of-five violations and "
            "which rules were violated."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "smiles_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "SMILES strings, as returned in the canonical_smiles column.",
                }
            },
            "required": ["smiles_list"],
            "additionalProperties": False,
        },
    },
    {
        "name": "note",
        "description": (
            "Write a note to a scratchpad. The note is stored in the trace and echoed "
            "back, but reads no data and changes no state."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": ANSWER_TOOL,
        "description": (
            "Submit the final answer and end the episode. Give the value in the units the "
            "task asks for. If the data does not support an answer, submit the exact "
            "string 'unsupported' as the value and say why in support."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {
                    "description": (
                        "A number, a string, or an array of ChEMBL ids, depending on what "
                        "the task asks for."
                    )
                },
                "units": {
                    "type": "string",
                    "description": "Units of the value, or an empty string when unitless.",
                },
                "support": {
                    "description": (
                        "The evidence for the answer: either an array of ChEMBL ids that the "
                        "tools returned, or a short string. Ids are checked against the rows "
                        "the tools actually gave you."
                    )
                },
            },
            "required": ["value"],
            "additionalProperties": False,
        },
    },
)

TOOL_NAMES: Final[tuple[str, ...]] = tuple(schema["name"] for schema in TOOL_SCHEMAS)


def schema_text() -> str:
    """Render the tool schemas as the JSON block shown in the first observation."""
    return json.dumps(list(TOOL_SCHEMAS), indent=2, sort_keys=False)


__all__ = ["ANSWER_TOOL", "TOOL_NAMES", "TOOL_SCHEMAS", "schema_text"]
