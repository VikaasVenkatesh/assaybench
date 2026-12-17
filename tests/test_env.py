"""Environment contract: observations, reward composition and termination."""

from __future__ import annotations

import math
from typing import Any

import pytest

from assaybench.config import EnvConfig
from assaybench.env import AssayEnv
from assaybench.tools import TOOL_NAMES


def step_tool(
    env: AssayEnv, tool: str, **arguments: Any
) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
    return env.step({"tool": tool, "arguments": arguments})


class TestReset:
    def test_first_observation_carries_prompt_schema_and_budget(self, tiny_env: AssayEnv) -> None:
        observation, info = tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        text = observation["text"]
        assert "How many CHEMBLT1 IC50 equality rows" in text
        assert "query_table" in text
        assert "Data conventions" in text
        assert observation["step"] == 0
        assert observation["steps_remaining"] == tiny_env.config.max_steps
        assert info["family"] == "lookup_filter"

    def test_reset_requires_a_task_id(self, tiny_env: AssayEnv) -> None:
        with pytest.raises(ValueError, match="task_id"):
            tiny_env.reset(seed=0)

    def test_unknown_task_id_raises(self, tiny_env: AssayEnv) -> None:
        with pytest.raises(KeyError):
            tiny_env.reset(seed=0, options={"task_id": "nope"})

    def test_reset_clears_state_between_episodes(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        step_tool(tiny_env, "query_table", filter="", page=1)
        assert tiny_env.seen_identifiers
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        assert not tiny_env.seen_identifiers
        assert len(tiny_env.events) == 1


class TestReward:
    def test_every_step_costs_the_step_penalty(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        _, reward, _, _, info = step_tool(tiny_env, "note", text="thinking")
        assert math.isclose(reward, -tiny_env.config.step_penalty)
        assert info["reward_breakdown"] == {"step_penalty": -tiny_env.config.step_penalty}

    def test_correct_answer_pays_one_minus_the_step_penalty(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        _, reward, terminated, truncated, info = step_tool(
            tiny_env, "answer", value=2, support="no ids"
        )
        assert terminated and not truncated
        assert info["answer_correct"] is True
        assert math.isclose(reward, 1.0 - tiny_env.config.step_penalty)

    def test_wrong_answer_pays_only_the_penalty(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        _, reward, terminated, _, info = step_tool(tiny_env, "answer", value=99, support="no ids")
        assert terminated
        assert info["answer_correct"] is False
        assert math.isclose(reward, -tiny_env.config.step_penalty)

    def test_grounding_bonus_requires_ids_the_tools_returned(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        step_tool(tiny_env, "query_table", filter="target_chembl_id == 'CHEMBLT1'", page=1)
        _, reward, _, _, info = step_tool(tiny_env, "answer", value=2, support=["CHEMBLM1"])
        assert info["grounding_pass"] is True
        expected = 1.0 + tiny_env.config.grounding_bonus - tiny_env.config.step_penalty
        assert math.isclose(reward, expected)

    def test_invented_support_earns_no_bonus(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        _, reward, _, _, info = step_tool(tiny_env, "answer", value=2, support=["CHEMBL99999"])
        assert info["grounding_pass"] is False
        assert math.isclose(reward, 1.0 - tiny_env.config.step_penalty)

    def test_failed_tool_call_is_penalised_as_malformed(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        _, reward, _, _, info = step_tool(tiny_env, "query_table", filter="not a filter")
        assert info["malformed"] is True
        expected = -(tiny_env.config.step_penalty + tiny_env.config.malformed_penalty)
        assert math.isclose(reward, expected)

    def test_weights_come_from_the_config(
        self, tiny_activities: Any, tiny_targets: Any, tiny_task: Any
    ) -> None:
        from assaybench.types import GroundTruth

        env = AssayEnv(
            tasks={tiny_task.task_id: tiny_task},
            ground_truth={tiny_task.task_id: GroundTruth(task_id=tiny_task.task_id, value=2)},
            config=EnvConfig(correct_answer_reward=5.0, step_penalty=0.0, grounding_bonus=0.0),
            activities=tiny_activities,
            targets=tiny_targets,
        )
        env.reset(seed=0, options={"task_id": tiny_task.task_id})
        _, reward, _, _, _ = step_tool(env, "answer", value=2, support="none")
        assert math.isclose(reward, 5.0)


class TestTermination:
    def test_step_budget_truncates(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        truncated = False
        for _ in range(tiny_env.config.max_steps):
            _, _, terminated, truncated, _ = step_tool(tiny_env, "note", text="x")
            assert not terminated
        assert truncated

    def test_repeated_malformed_actions_terminate(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        terminated = False
        for _ in range(tiny_env.config.max_malformed):
            _, _, terminated, _, info = tiny_env.step({"tool": "no_such_tool", "arguments": {}})
            assert info["malformed"] is True
        assert terminated

    def test_a_good_call_resets_the_malformed_streak(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        for _ in range(tiny_env.config.max_malformed - 1):
            tiny_env.step({"tool": "no_such_tool", "arguments": {}})
        step_tool(tiny_env, "note", text="recovered")
        _, _, terminated, _, _ = tiny_env.step({"tool": "no_such_tool", "arguments": {}})
        assert not terminated

    def test_step_before_reset_raises(self, tiny_env: AssayEnv) -> None:
        with pytest.raises(RuntimeError, match="reset"):
            step_tool(tiny_env, "note", text="x")


class TestActionParsing:
    @pytest.mark.parametrize(
        "action",
        [
            "query_table",
            7,
            None,
            {"arguments": {}},
            {"tool": 99, "arguments": {}},
            {"tool": "note", "arguments": "x"},
        ],
    )
    def test_bad_action_shapes_are_malformed_not_exceptions(
        self, tiny_env: AssayEnv, action: Any
    ) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        _, _, _, _, info = tiny_env.step(action)
        assert info["malformed"] is True

    def test_gymnasium_space_form_is_accepted(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        index = TOOL_NAMES.index("note")
        _, _, _, _, info = tiny_env.step({"tool": index, "arguments_json": '{"text": "hello"}'})
        assert info["malformed"] is False
        assert info["tool"] == "note"

    def test_invalid_arguments_json_is_malformed(self, tiny_env: AssayEnv) -> None:
        tiny_env.reset(seed=0, options={"task_id": "tiny_count"})
        _, _, _, _, info = tiny_env.step({"tool": 0, "arguments_json": "{not json"})
        assert info["malformed"] is True
        assert "valid JSON" in info["error"]

    def test_declared_spaces_contain_sampled_actions(self, tiny_env: AssayEnv) -> None:
        sample = tiny_env.action_space.sample()
        assert tiny_env.action_space.contains(sample)


class TestDeterminism:
    def test_identical_action_sequences_give_identical_events(self, tiny_env: AssayEnv) -> None:
        def episode() -> list[dict[str, Any]]:
            tiny_env.reset(seed=11, options={"task_id": "tiny_count"})
            step_tool(tiny_env, "search_targets", query="synthetic")
            step_tool(tiny_env, "query_table", filter="type == 'IC50'", page=1)
            step_tool(tiny_env, "summarize_column", stat="count", column="value")
            step_tool(tiny_env, "answer", value=2, support=["CHEMBLM1"])
            return [
                {key: value for key, value in event.items() if key != "wall_seconds"}
                for event in tiny_env.events
            ]

        assert episode() == episode()
