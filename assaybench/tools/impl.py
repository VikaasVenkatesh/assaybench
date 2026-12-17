"""Tool implementations over the cached snapshot.

Every tool is a pure function of the snapshot plus its arguments, so an episode
replays identically from a trace. Results are rendered as text, paginated, and
truncated to the observation budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from assaybench.chem import molecule_properties
from assaybench.config import EnvConfig
from assaybench.types import ToolResult

ACTIVITY_COLUMNS: tuple[str, ...] = (
    "activity_id",
    "target_chembl_id",
    "assay_chembl_id",
    "assay_type",
    "assay_description",
    "molecule_chembl_id",
    "canonical_smiles",
    "type",
    "relation",
    "value",
    "units",
    "document_year",
    "data_validity_comment",
)

DEFAULT_QUERY_COLUMNS: tuple[str, ...] = (
    "activity_id",
    "target_chembl_id",
    "assay_chembl_id",
    "molecule_chembl_id",
    "type",
    "relation",
    "value",
    "units",
)

FORBIDDEN_FILTER_TOKENS: tuple[str, ...] = ("@", "__", "import", "lambda", "exec(", "eval(")

STATS: tuple[str, ...] = (
    "count",
    "n_missing",
    "n_unique",
    "mean",
    "median",
    "min",
    "max",
    "sum",
)


class ToolError(Exception):
    """Raised for a tool call that is well-formed but cannot be served."""


@dataclass
class ToolContext:
    """Snapshot tables and configuration shared by the tool implementations."""

    activities: pd.DataFrame
    targets: pd.DataFrame
    config: EnvConfig
    notes: list[str] = field(default_factory=list)


def _check_filter(expression: str) -> None:
    lowered = expression.lower()
    for token in FORBIDDEN_FILTER_TOKENS:
        if token in lowered:
            raise ToolError(f"filter expression may not contain {token!r}")


def _apply_filter(frame: pd.DataFrame, expression: str) -> pd.DataFrame:
    expression = (expression or "").strip()
    if not expression:
        return frame
    _check_filter(expression)
    try:
        filtered = frame.query(expression, engine="python")
    except Exception as exc:
        raise ToolError(f"could not evaluate filter: {exc}") from exc
    if not isinstance(filtered, pd.DataFrame):  # pragma: no cover - defensive
        raise ToolError("filter did not produce a table")
    return filtered


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


def _render_table(frame: pd.DataFrame, columns: list[str]) -> str:
    header = " | ".join(columns)
    lines = [header, "-" * len(header)]
    for _, row in frame.iterrows():
        lines.append(" | ".join(_format_cell(row[column]) for column in columns))
    return "\n".join(lines)


def _paginate(frame: pd.DataFrame, page: int, rows_per_page: int) -> tuple[pd.DataFrame, int, int]:
    total = len(frame)
    n_pages = max(1, math.ceil(total / rows_per_page))
    if page < 1 or page > n_pages:
        raise ToolError(f"page {page} is out of range; there are {n_pages} page(s)")
    start = (page - 1) * rows_per_page
    return frame.iloc[start : start + rows_per_page], page, n_pages


def _truncate(text: str, budget: int) -> tuple[str, bool]:
    if len(text) <= budget:
        return text, False
    cut = text[:budget].rsplit("\n", 1)[0]
    return cut + f"\n... [truncated at {budget} characters]", True


def _require_str(arguments: dict[str, Any], key: str, *, default: str | None = None) -> str:
    value = arguments.get(key, default)
    if value is None:
        raise ToolError(f"missing required argument {key!r}")
    if not isinstance(value, str):
        raise ToolError(f"argument {key!r} must be a string")
    return value


def _require_int(arguments: dict[str, Any], key: str, default: int) -> int:
    value = arguments.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, str) and value.isdigit():
            return int(value)
        raise ToolError(f"argument {key!r} must be an integer")
    return value


def search_targets(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    """Search targets by name, organism or id."""
    query = _require_str(arguments, "query", default="").strip().lower()
    frame = context.targets
    if query:
        haystack = (
            frame["target_chembl_id"].astype(str)
            + " "
            + frame["pref_name"].astype(str)
            + " "
            + frame["organism"].astype(str)
        ).str.lower()
        frame = frame[haystack.str.contains(query, regex=False)]
    columns = [
        "target_chembl_id",
        "pref_name",
        "organism",
        "target_type",
        "n_activities",
        "n_assays",
    ]
    if frame.empty:
        return ToolResult(ok=True, text=f"no targets match {query!r}", total_rows=0)
    text = f"{len(frame)} target(s)\n" + _render_table(frame, columns)
    text, truncated = _truncate(text, context.config.observation_char_budget)
    return ToolResult(
        ok=True,
        text=text,
        rows=tuple(frame["target_chembl_id"].astype(str)),
        truncated=truncated,
        total_rows=len(frame),
    )


def get_assays(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    """List the assays recorded for one target."""
    target_id = _require_str(arguments, "target_id").strip()
    page = _require_int(arguments, "page", 1)
    rows = context.activities[context.activities["target_chembl_id"] == target_id]
    if rows.empty:
        known = ", ".join(sorted(context.targets["target_chembl_id"].astype(str)))
        raise ToolError(f"no activities for target {target_id!r}. Targets in snapshot: {known}")
    grouped = (
        rows.groupby("assay_chembl_id", observed=True)
        .agg(
            n_rows=("activity_id", "size"),
            types=("type", lambda series: "/".join(sorted(set(series.astype(str))))),
            units=("units", lambda series: "/".join(sorted({str(u) or "(none)" for u in series}))),
            assay_type=("assay_type", "first"),
            description=("assay_description", "first"),
        )
        .reset_index()
        .sort_values("assay_chembl_id")
    )
    page_frame, page, n_pages = _paginate(grouped, page, context.config.rows_per_page)
    columns = ["assay_chembl_id", "assay_type", "n_rows", "types", "units", "description"]
    header = (
        f"target {target_id}: {len(grouped)} assay(s), {len(rows)} activity rows "
        f"(page {page} of {n_pages})\n"
    )
    text, truncated = _truncate(
        header + _render_table(page_frame, columns), context.config.observation_char_budget
    )
    return ToolResult(
        ok=True,
        text=text,
        rows=tuple(page_frame["assay_chembl_id"].astype(str)),
        truncated=truncated,
        page=page,
        n_pages=n_pages,
        total_rows=len(grouped),
    )


def query_table(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    """Filter the activity table and return one page of matching rows."""
    expression = _require_str(arguments, "filter", default="")
    page = _require_int(arguments, "page", 1)
    sort_by = _require_str(arguments, "sort_by", default="activity_id")
    descending = bool(arguments.get("descending", False))
    requested = arguments.get("columns") or list(DEFAULT_QUERY_COLUMNS)
    if not isinstance(requested, list) or not all(isinstance(item, str) for item in requested):
        raise ToolError("argument 'columns' must be an array of strings")
    unknown = [column for column in requested if column not in ACTIVITY_COLUMNS]
    if unknown:
        raise ToolError(f"unknown column(s) {unknown}; available: {list(ACTIVITY_COLUMNS)}")
    if sort_by not in ACTIVITY_COLUMNS:
        raise ToolError(f"cannot sort by {sort_by!r}; available: {list(ACTIVITY_COLUMNS)}")

    filtered = _apply_filter(context.activities, expression)
    if filtered.empty:
        return ToolResult(ok=True, text="0 rows match that filter", total_rows=0)
    filtered = filtered.sort_values(
        [sort_by, "activity_id"], ascending=[not descending, True], kind="stable"
    )
    page_frame, page, n_pages = _paginate(filtered, page, context.config.rows_per_page)
    header = (
        f"{len(filtered)} row(s) match; showing page {page} of {n_pages} "
        f"({context.config.rows_per_page} rows per page)\n"
    )
    text, truncated = _truncate(
        header + _render_table(page_frame, list(requested)), context.config.observation_char_budget
    )
    seen: list[str] = []
    for column in ("activity_id", "molecule_chembl_id", "assay_chembl_id", "target_chembl_id"):
        if column in page_frame.columns:
            seen.extend(page_frame[column].astype(str).tolist())
    return ToolResult(
        ok=True,
        text=text,
        rows=tuple(seen),
        truncated=truncated,
        page=page,
        n_pages=n_pages,
        total_rows=len(filtered),
    )


def summarize_column(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    """Compute one aggregate over a column of the filtered activity table."""
    stat = _require_str(arguments, "stat").strip()
    column = _require_str(arguments, "column").strip()
    expression = _require_str(arguments, "filter", default="")
    group_by = _require_str(arguments, "group_by", default="").strip()
    if stat not in STATS:
        raise ToolError(f"unknown stat {stat!r}; available: {list(STATS)}")
    if column not in ACTIVITY_COLUMNS:
        raise ToolError(f"unknown column {column!r}; available: {list(ACTIVITY_COLUMNS)}")
    if group_by and group_by not in ACTIVITY_COLUMNS:
        raise ToolError(f"unknown group_by column {group_by!r}")

    filtered = _apply_filter(context.activities, expression)
    if filtered.empty:
        return ToolResult(ok=True, text="0 rows match that filter; nothing to summarise")

    def compute(series: pd.Series) -> Any:
        if stat == "count":
            return int(series.notna().sum())
        if stat == "n_missing":
            return int(series.isna().sum()) + int((series.astype(str) == "").sum())
        if stat == "n_unique":
            return int(series.nunique(dropna=True))
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() == 0:
            raise ToolError(f"column {column!r} has no numeric values under that filter")
        return float(getattr(numeric, stat)())

    if group_by:
        results = (
            filtered.groupby(group_by, observed=True)[column]
            .apply(compute)
            .reset_index(name=stat)
            .sort_values(group_by)
        )
        header = f"{stat}({column}) grouped by {group_by} over {len(filtered)} row(s)\n"
        text, truncated = _truncate(
            header + _render_table(results, [group_by, stat]),
            context.config.observation_char_budget,
        )
        return ToolResult(ok=True, text=text, truncated=truncated, total_rows=len(results))

    value = compute(filtered[column])
    text = f"{stat}({column}) over {len(filtered)} matching row(s) = {_format_cell(value)}"
    return ToolResult(ok=True, text=text, total_rows=len(filtered))


def compute_properties(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    """Compute RDKit properties and Lipinski violations for a list of SMILES."""
    smiles_list = arguments.get("smiles_list")
    if not isinstance(smiles_list, list) or not all(isinstance(s, str) for s in smiles_list):
        raise ToolError("argument 'smiles_list' must be an array of SMILES strings")
    if not smiles_list:
        raise ToolError("'smiles_list' is empty")
    cap = context.config.max_smiles_per_call
    if len(smiles_list) > cap:
        raise ToolError(
            f"{len(smiles_list)} SMILES exceeds the per-call cap of {cap}; split the list"
        )

    records: list[dict[str, Any]] = []
    for smiles in smiles_list:
        properties = molecule_properties(smiles)
        if properties is None:
            records.append({"smiles": smiles[:40], "error": "unparseable SMILES"})
            continue
        record = properties.as_dict()
        record["smiles"] = smiles[:40]
        record["error"] = ""
        records.append(record)
    frame = pd.DataFrame(records)
    columns = [
        column
        for column in (
            "smiles",
            "mw",
            "logp",
            "hbd",
            "hba",
            "rotatable_bonds",
            "lipinski_violations",
            "violated",
            "error",
        )
        if column in frame.columns
    ]
    text, truncated = _truncate(
        f"{len(records)} molecule(s)\n" + _render_table(frame, columns),
        context.config.observation_char_budget,
    )
    return ToolResult(ok=True, text=text, truncated=truncated, total_rows=len(records))


def note(context: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    """Append a note to the scratchpad."""
    text = _require_str(arguments, "text")
    context.notes.append(text)
    return ToolResult(ok=True, text=f"noted ({len(context.notes)} note(s) so far)")


DISPATCH_TABLE = {
    "search_targets": search_targets,
    "get_assays": get_assays,
    "query_table": query_table,
    "summarize_column": summarize_column,
    "compute_properties": compute_properties,
    "note": note,
}


def dispatch(context: ToolContext, tool: str, arguments: dict[str, Any]) -> ToolResult:
    """Run one tool call, returning a failed :class:`ToolResult` on a tool error."""
    handler = DISPATCH_TABLE.get(tool)
    if handler is None:
        raise KeyError(tool)
    try:
        return handler(context, arguments)
    except ToolError as exc:
        return ToolResult(ok=False, text=f"tool error: {exc}", error=str(exc))


__all__ = [
    "ACTIVITY_COLUMNS",
    "DEFAULT_QUERY_COLUMNS",
    "STATS",
    "ToolContext",
    "ToolError",
    "dispatch",
]
