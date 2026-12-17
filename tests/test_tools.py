"""Tool behaviour: filtering, pagination, truncation and error handling."""

from __future__ import annotations

import pandas as pd
import pytest

from assaybench.config import EnvConfig
from assaybench.tools import TOOL_SCHEMAS, ToolContext, dispatch


@pytest.fixture
def context(tiny_activities: pd.DataFrame, tiny_targets: pd.DataFrame) -> ToolContext:
    return ToolContext(
        activities=tiny_activities,
        targets=tiny_targets,
        config=EnvConfig(rows_per_page=3, observation_char_budget=400, max_smiles_per_call=4),
    )


class TestSearchTargets:
    def test_empty_query_lists_every_target(self, context: ToolContext) -> None:
        result = dispatch(context, "search_targets", {"query": ""})
        assert result.ok
        assert result.total_rows == 2
        assert "CHEMBLT1" in result.rows

    def test_substring_match_is_case_insensitive(self, context: ToolContext) -> None:
        result = dispatch(context, "search_targets", {"query": "RECEPTOR"})
        assert result.total_rows == 1

    def test_no_match_is_a_successful_empty_result(self, context: ToolContext) -> None:
        result = dispatch(context, "search_targets", {"query": "zzz"})
        assert result.ok
        assert result.total_rows == 0


class TestQueryTable:
    def test_filter_selects_rows(self, context: ToolContext) -> None:
        result = dispatch(context, "query_table", {"filter": "type == 'IC50'"})
        assert result.total_rows == 5

    def test_results_are_paginated_not_dumped(self, context: ToolContext) -> None:
        result = dispatch(context, "query_table", {"filter": ""})
        assert result.n_pages == 3
        assert result.page == 1
        assert "page 1 of 3" in result.text

    def test_later_pages_differ(self, context: ToolContext) -> None:
        first = dispatch(context, "query_table", {"filter": "", "page": 1})
        second = dispatch(context, "query_table", {"filter": "", "page": 2})
        assert first.text != second.text
        assert set(first.rows) != set(second.rows)

    def test_out_of_range_page_is_an_error(self, context: ToolContext) -> None:
        result = dispatch(context, "query_table", {"filter": "", "page": 99})
        assert not result.ok
        assert "out of range" in result.error

    def test_unknown_column_is_an_error_naming_the_valid_ones(self, context: ToolContext) -> None:
        result = dispatch(context, "query_table", {"filter": "", "columns": ["potency"]})
        assert not result.ok
        assert "unknown column" in result.error
        assert "activity_id" in result.error

    def test_bad_filter_syntax_is_an_error_not_a_crash(self, context: ToolContext) -> None:
        result = dispatch(context, "query_table", {"filter": "type = 'IC50'"})
        assert not result.ok

    @pytest.mark.parametrize("expression", ["@os", "__import__('os')", "lambda: 1"])
    def test_filter_expression_escapes_are_refused(
        self, context: ToolContext, expression: str
    ) -> None:
        result = dispatch(context, "query_table", {"filter": expression})
        assert not result.ok
        assert "may not contain" in result.error

    def test_sort_order_is_honoured(self, context: ToolContext) -> None:
        ascending = dispatch(context, "query_table", {"filter": "", "sort_by": "value"})
        descending = dispatch(
            context, "query_table", {"filter": "", "sort_by": "value", "descending": True}
        )
        assert ascending.rows != descending.rows

    def test_surfaced_ids_are_recorded_for_grounding(self, context: ToolContext) -> None:
        result = dispatch(context, "query_table", {"filter": "activity_id == 7"})
        assert "CHEMBLM7" in result.rows
        assert "CHEMBLT2" in result.rows


class TestSummarizeColumn:
    def test_count_ignores_missing_values(self, context: ToolContext) -> None:
        result = dispatch(context, "summarize_column", {"stat": "count", "column": "value"})
        assert "= 7" in result.text

    def test_median_is_over_the_raw_column(self, context: ToolContext) -> None:
        result = dispatch(
            context,
            "summarize_column",
            {"stat": "median", "column": "value", "filter": "units == 'nM' and relation == '='"},
        )
        assert result.ok

    def test_group_by_returns_one_row_per_group(self, context: ToolContext) -> None:
        result = dispatch(
            context,
            "summarize_column",
            {"stat": "count", "column": "activity_id", "group_by": "target_chembl_id"},
        )
        assert result.total_rows == 2

    def test_unknown_stat_is_an_error(self, context: ToolContext) -> None:
        result = dispatch(context, "summarize_column", {"stat": "variance", "column": "value"})
        assert not result.ok
        assert "unknown stat" in result.error

    def test_non_numeric_column_cannot_be_averaged(self, context: ToolContext) -> None:
        result = dispatch(context, "summarize_column", {"stat": "mean", "column": "units"})
        assert not result.ok


class TestComputeProperties:
    def test_properties_and_lipinski_flags_are_returned(self, context: ToolContext) -> None:
        result = dispatch(context, "compute_properties", {"smiles_list": ["CC(=O)Oc1ccccc1C(=O)O"]})
        assert result.ok
        assert "mw" in result.text
        assert "180.16" in result.text

    def test_unparseable_smiles_is_reported_per_row(self, context: ToolContext) -> None:
        result = dispatch(context, "compute_properties", {"smiles_list": ["not-a-molecule"]})
        assert result.ok
        assert "unparseable" in result.text

    def test_per_call_cap_is_enforced(self, context: ToolContext) -> None:
        result = dispatch(context, "compute_properties", {"smiles_list": ["C"] * 10})
        assert not result.ok
        assert "per-call cap" in result.error

    def test_empty_list_is_an_error(self, context: ToolContext) -> None:
        assert not dispatch(context, "compute_properties", {"smiles_list": []}).ok


class TestNoteAndTruncation:
    def test_note_is_stored(self, context: ToolContext) -> None:
        dispatch(context, "note", {"text": "first"})
        dispatch(context, "note", {"text": "second"})
        assert context.notes == ["first", "second"]

    def test_long_results_are_truncated_to_the_budget(self, context: ToolContext) -> None:
        context.config = EnvConfig(rows_per_page=50, observation_char_budget=200)
        result = dispatch(context, "query_table", {"filter": "", "columns": ["assay_description"]})
        assert result.truncated
        assert "truncated" in result.text
        assert len(result.text) <= 260


class TestSchemas:
    def test_every_dispatchable_tool_has_a_schema(self) -> None:
        from assaybench.tools.impl import DISPATCH_TABLE
        from assaybench.tools.schemas import ANSWER_TOOL

        schema_names = {schema["name"] for schema in TOOL_SCHEMAS}
        assert set(DISPATCH_TABLE) | {ANSWER_TOOL} == schema_names

    def test_schemas_are_well_formed(self) -> None:
        for schema in TOOL_SCHEMAS:
            assert schema["input_schema"]["type"] == "object"
            assert "description" in schema
            assert isinstance(schema["input_schema"]["properties"], dict)

    def test_unknown_tool_raises_for_the_caller_to_handle(self, context: ToolContext) -> None:
        with pytest.raises(KeyError):
            dispatch(context, "teleport", {})
