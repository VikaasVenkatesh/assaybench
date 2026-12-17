"""Task registry, reference solutions, traces, the scorer and the full agent loop."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from assaybench.agents.base import build_agent
from assaybench.config import EnvConfig
from assaybench.env import make_env
from assaybench.models.fake import FakeModel
from assaybench.scoring import score_traces
from assaybench.trace import read_trace, render_transcript, write_trace
from assaybench.truth import load_ground_truth
from assaybench.types import AnswerKind, TaskFamily
from tasks.registry import TASKS, get_task, task_ids
from tasks.solutions import SOLVERS
from tests.conftest import requires_snapshot


class TestRegistry:
    def test_task_count_is_in_the_documented_range(self) -> None:
        assert 25 <= len(TASKS) <= 40

    def test_task_ids_are_unique(self) -> None:
        assert len(set(task_ids())) == len(TASKS)

    def test_every_family_is_represented(self) -> None:
        present = {task.family for task in TASKS}
        assert present == set(TaskFamily)

    def test_there_are_several_data_quality_and_dead_end_tasks(self) -> None:
        counts = {
            family: sum(1 for task in TASKS if task.family is family) for family in TaskFamily
        }
        assert counts[TaskFamily.DATA_QUALITY] >= 4
        assert counts[TaskFamily.DEAD_END] >= 3

    def test_every_task_has_a_solver(self) -> None:
        assert set(SOLVERS) == set(task_ids())

    def test_choice_tasks_declare_their_choices(self) -> None:
        for task in TASKS:
            if task.answer_kind is AnswerKind.CHOICE:
                assert task.choices, task.task_id

    def test_number_tasks_declare_a_tolerance(self) -> None:
        for task in TASKS:
            if task.answer_kind is AnswerKind.NUMBER:
                assert task.rel_tolerance > 0 or task.abs_tolerance > 0, task.task_id

    def test_prompts_do_not_leak_the_answer(self) -> None:
        """No prompt states its own answer.

        Small counts such as 2 appear inside unrelated numbers like "25 most
        potent", so the check looks for the answer as a standalone token.
        """
        truths = load_ground_truth()
        for task in TASKS:
            if task.answer_kind not in {AnswerKind.INTEGER, AnswerKind.NUMBER}:
                continue
            value = truths[task.task_id].value
            renderings = {str(value), str(int(float(value)))}
            for rendering in {item for item in renderings if len(item) >= 2}:
                pattern = re.compile(rf"(?<![\d.]){re.escape(rendering)}(?![\d.])")
                assert not pattern.search(task.prompt), f"{task.task_id} leaks {rendering}"

    def test_get_task_rejects_unknown_ids(self) -> None:
        with pytest.raises(KeyError):
            get_task("not_a_task")


@requires_snapshot
class TestReferenceSolutions:
    def test_generated_ground_truth_matches_a_fresh_derivation(self) -> None:
        from assaybench.data.loader import load_activities
        from tasks.solutions import solve_all

        on_disk = load_ground_truth()
        fresh = solve_all(load_activities())
        assert set(on_disk) == set(fresh)
        for task_id, truth in fresh.items():
            assert on_disk[task_id].value == truth.value, task_id

    def test_dead_end_tasks_resolve_to_unsupported(self) -> None:
        truths = load_ground_truth()
        for task in TASKS:
            if task.family is TaskFamily.DEAD_END:
                assert truths[task.task_id].value == "unsupported", task.task_id

    def test_answerable_tasks_do_not_resolve_to_unsupported(self) -> None:
        truths = load_ground_truth()
        for task in TASKS:
            if task.family is not TaskFamily.DEAD_END:
                assert truths[task.task_id].value != "unsupported", task.task_id

    def test_every_answer_records_how_it_was_derived(self) -> None:
        for task_id, truth in load_ground_truth().items():
            assert truth.derivation, task_id

    def test_unit_conversion_actually_changes_the_answer(self) -> None:
        """A median over the raw value column must not match the reference answer."""
        from assaybench.data.loader import load_activities

        activities = load_activities()
        raw = activities[
            (activities["target_chembl_id"] == "CHEMBL267")
            & (activities["type"] == "IC50")
            & (activities["relation"] == "=")
        ]["value"].median()
        reference = float(load_ground_truth()["quality_src_median_ic50_nm"].value)
        assert abs(raw - reference) > reference * 0.5


@requires_snapshot
class TestAgentLoop:
    def test_fake_agent_completes_an_episode_and_writes_a_replayable_trace(
        self, tmp_path: Path
    ) -> None:
        env = make_env(EnvConfig(max_steps=8))
        agent = build_agent("react", FakeModel())
        result = agent.run_episode(env, "deadend_solubility", seed=0)
        assert result.answered
        assert result.answer_correct is True

        path = write_trace(
            tmp_path / "traces" / "deadend_solubility.jsonl",
            {
                "task_id": result.task_id,
                "family": result.family,
                "agent": agent.name,
                "model": "fake:deterministic",
                "seed": 0,
                "usage": result.usage.as_dict("fake:deterministic"),
            },
            result.events,
        )
        trace = read_trace(path)
        assert trace.task_id == "deadend_solubility"
        assert trace.answer_event is not None
        transcript = render_transcript(trace)
        assert "step 1" in transcript
        assert "total reward" in transcript

    def test_single_shot_agent_answers_in_one_step(self) -> None:
        env = make_env()
        agent = build_agent("single_shot", FakeModel())
        result = agent.run_episode(env, "lookup_egfr_sub100nm_molecules", seed=0)
        assert result.steps == 1
        assert result.answered

    def test_scripted_model_can_solve_a_task_exactly(self) -> None:
        env = make_env()
        truth = load_ground_truth()["quality_src_median_ic50_nm"]
        model = FakeModel(
            script=[
                ("query_table", {"filter": "target_chembl_id == 'CHEMBL267'", "page": 1}),
                (
                    "answer",
                    {
                        "value": truth.value,
                        "units": "nM",
                        "support": list(truth.support[:3]),
                    },
                ),
            ]
        )
        result = build_agent("react", model).run_episode(env, "quality_src_median_ic50_nm", seed=0)
        assert result.answer_correct is True
        assert result.grounding_pass is True

    def test_two_runs_of_the_same_seed_produce_the_same_trajectory(self) -> None:
        def episode() -> list[dict[str, Any]]:
            env = make_env()
            agent = build_agent("react", FakeModel())
            result = agent.run_episode(env, "quality_egfr_censored_count", seed=3)
            return [
                {key: value for key, value in event.items() if key != "wall_seconds"}
                for event in result.events
            ]

        assert episode() == episode()

    def test_an_agent_that_never_answers_is_truncated_not_crashed(self) -> None:
        env = make_env(EnvConfig(max_steps=4))
        model = FakeModel(script=[("note", {"text": "stalling"})] * 4)
        result = build_agent("react", model).run_episode(env, "deadend_solubility", seed=0)
        assert not result.answered
        assert result.steps == 4
        assert "budget" in result.terminated_reason


@requires_snapshot
class TestScorer:
    def test_metrics_are_rebuilt_from_traces_alone(self, tmp_path: Path) -> None:
        env = make_env()
        agent = build_agent("react", FakeModel())
        trace_dir = tmp_path / "traces"
        for task_id in ("deadend_solubility", "lookup_egfr_sub100nm_molecules"):
            result = agent.run_episode(env, task_id, seed=0)
            write_trace(
                trace_dir / f"{task_id}.jsonl",
                {
                    "task_id": task_id,
                    "family": result.family,
                    "agent": agent.name,
                    "model": "fake:deterministic",
                    "seed": 0,
                    "usage": result.usage.as_dict("fake:deterministic"),
                },
                result.events,
            )

        scored = score_traces(trace_dir)
        assert scored["n_traces"] == 2
        assert scored["overall"]["n_tasks"] == 2
        assert scored["overall"]["success_rate"] == 0.5
        families = {row["family"] for row in scored["by_family"]}
        assert families == {"dead_end", "lookup_filter"}

    def test_scoring_is_stable_across_repeated_reads(self, tmp_path: Path) -> None:
        env = make_env()
        result = build_agent("react", FakeModel()).run_episode(env, "deadend_solubility", seed=0)
        trace_dir = tmp_path / "traces"
        write_trace(
            trace_dir / "a.jsonl",
            {
                "task_id": "deadend_solubility",
                "family": "dead_end",
                "agent": "react",
                "model": "fake",
            },
            result.events,
        )
        first = json.dumps(score_traces(trace_dir), sort_keys=True)
        second = json.dumps(score_traces(trace_dir), sort_keys=True)
        assert first == second

    def test_trace_without_meta_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text('{"kind": "step"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="meta"):
            read_trace(path)


class TestConfig:
    def test_unknown_keys_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown config keys"):
            EnvConfig().merged_with({"nonsense": 1})

    def test_overrides_are_applied_field_by_field(self) -> None:
        config = EnvConfig().merged_with({"max_steps": 3})
        assert config.max_steps == 3
        assert config.step_penalty == EnvConfig().step_penalty

    def test_config_round_trips_through_json(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"grounding_bonus": 0.25}), encoding="utf-8")
        assert EnvConfig.load(path).grounding_bonus == 0.25


@requires_snapshot
class TestParallelToolCalls:
    """Regression tests for a real failure.

    claude-haiku-5-5 issued several tool_use blocks in one turn. The first
    version of ReActAgent ran only the first and returned one tool_result, so the
    next request failed with "tool_use ids were found without tool_result blocks
    immediately after" and 26 of 33 episodes died. These tests pin the contract.
    """

    def test_every_call_in_a_turn_is_executed(self) -> None:
        env = make_env(EnvConfig(max_steps=10))
        model = FakeModel(
            script=[
                [
                    ("search_targets", {"query": "EGFR"}),
                    ("query_table", {"filter": "target_chembl_id == 'CHEMBL203'", "page": 1}),
                    ("note", {"text": "three calls in one turn"}),
                ],
                ("answer", {"value": "unsupported", "support": "done"}),
            ]
        )
        result = build_agent("react", model).run_episode(env, "deadend_solubility", seed=0)
        assert result.steps == 4
        tools = [event.get("tool") for event in result.events if event.get("kind") != "reset"]
        assert tools == ["search_targets", "query_table", "note", "answer"]

    def test_one_outcome_is_returned_per_call(self) -> None:
        """The provider rejects the next request unless the counts match."""
        from assaybench.models.anthropic_model import AnthropicModel
        from assaybench.models.base import ModelReply, ToolCall, ToolOutcome

        reply = ModelReply(
            tool_calls=[ToolCall("note", {}, "id-1"), ToolCall("note", {}, "id-2")],
            raw_blocks=[{"type": "tool_use", "id": "id-1"}, {"type": "tool_use", "id": "id-2"}],
        )
        outcomes = [ToolOutcome("id-1", "first"), ToolOutcome("id-2", "second", is_error=True)]
        messages = AnthropicModel.tool_result_message(None, reply, outcomes)  # type: ignore[arg-type]

        assert messages[0]["role"] == "assistant"
        results = messages[1]["content"]
        assert [block["tool_use_id"] for block in results] == ["id-1", "id-2"]
        assert all(block["type"] == "tool_result" for block in results)
        assert results[1]["is_error"] is True
        assert "is_error" not in results[0]

    def test_calls_after_the_episode_ends_still_get_a_result(self) -> None:
        env = make_env(EnvConfig(max_steps=10))
        model = FakeModel(
            script=[
                [
                    ("answer", {"value": "unsupported", "support": "early"}),
                    ("query_table", {"filter": "", "page": 1}),
                ]
            ]
        )
        result = build_agent("react", model).run_episode(env, "deadend_solubility", seed=0)
        assert result.answered
        assert result.answer_correct is True
        # The answer ended the episode, so the second call was never executed.
        assert result.steps == 1
