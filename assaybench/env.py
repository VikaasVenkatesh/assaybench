"""``AssayEnv``: a Gymnasium environment wrapping the cached ChEMBL snapshot.

One episode is one task. The agent issues tool calls as structured actions and
ends the episode by calling ``answer``. Reward is mostly the outcome: the final
answer is either right or wrong. Three small shaping terms, all configurable in
:mod:`assaybench.config`, nudge behaviour at the margin.
"""

from __future__ import annotations

import json
import string
import time
from typing import Any, ClassVar

import gymnasium as gym
import pandas as pd
from gymnasium import spaces

from assaybench.config import DEFAULT_CONFIG, EnvConfig
from assaybench.data.loader import load_activities, load_targets
from assaybench.grading import grade, grounding_check
from assaybench.tools import ANSWER_TOOL, TOOL_NAMES, ToolContext, dispatch, schema_text
from assaybench.types import Action, GroundTruth, StepInfo, TaskSpec, ToolResult

DATA_CONVENTIONS = """\
Data conventions for this dataset. They are part of every task:
- The activity table holds raw ChEMBL fields. The `units` column really does mix
  nM, uM, mM, M, pM, %, ug ml-1 and blanks, and the `value` column is in whatever
  the `units` column says. Convert before comparing or aggregating anything.
- A row is "reported as an equality" when its `relation` is '=' or '~'. Rows whose
  relation is '>', '>=', '<', '<=' or '>>' are censored: the true value lies to one
  side of the number, so they are not equalities. A blank relation means the row
  carries no usable measurement.
- The `type` column mixes linear concentrations (IC50, Ki, Kd, EC50) with
  log-scale values (pIC50, Log IC50, -Log IC50, Log IC50(nM), Log Ki) and with
  things that are not concentrations at all (Inhibition in %, pA2). Match the type
  exactly when a task names one.
- Units that are not concentrations (%, ug ml-1, min-1, Ke nM-1, uM l-1, blank)
  cannot be converted to nM and should be excluded from potency statistics.
- `data_validity_comment` carries ChEMBL's own quality flags, for example
  "Outside typical range". It is empty for most rows.
- Physicochemical properties are not in the table. Get them from compute_properties,
  which runs RDKit on a SMILES list.
"""

FIRST_OBSERVATION = """\
You are analysing a cached subset of ChEMBL ({chembl_version}, downloaded {downloaded}).
It holds {n_rows} activity rows across {n_targets} protein targets.

TASK
{prompt}

{conventions}
TOOLS
Call one tool per step, as an object: {{"tool": "<name>", "arguments": {{...}}}}.
{schema}

BUDGET
You have {max_steps} steps. Call `answer` to finish. If the data does not support an
answer, call `answer` with the value "unsupported" and say why in `support`.
In `support`, cite the ChEMBL ids (activity ids, molecule ids, assay ids or target
ids) that the tools returned and that your answer rests on.
"""


def _snapshot_meta() -> dict[str, Any]:
    """Snapshot metadata for the header line, empty when no snapshot is cached.

    The environment can run over an injected table (the tests do exactly that),
    so a missing snapshot must not stop ``reset``.
    """
    from assaybench.data.loader import load_meta

    try:
        return load_meta()
    except Exception:
        return {}


class AssayEnv(gym.Env[dict[str, Any], dict[str, Any]]):
    """A Gymnasium environment over one drug-discovery data task at a time.

    Action space
        ``Dict({"tool": Discrete(n_tools), "arguments_json": Text})``. For
        convenience, :meth:`step` also accepts the readable form
        ``{"tool": "query_table", "arguments": {...}}``, which is what the shipped
        agents and the traces use.

    Observation space
        ``Dict({"text": Text, "step": Discrete, "steps_remaining": Discrete})``.
        ``text`` is the tool result, already paginated and truncated to the
        configured character budget.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["ansi"]}  # type: ignore[misc]

    def __init__(
        self,
        tasks: dict[str, TaskSpec],
        ground_truth: dict[str, GroundTruth],
        config: EnvConfig = DEFAULT_CONFIG,
        activities: pd.DataFrame | None = None,
        targets: pd.DataFrame | None = None,
    ) -> None:
        self.config = config
        self.tasks = tasks
        self.ground_truth = ground_truth
        self._activities = load_activities() if activities is None else activities
        self._targets = load_targets() if targets is None else targets

        charset = frozenset(string.printable)
        self.action_space = spaces.Dict(
            {
                "tool": spaces.Discrete(len(TOOL_NAMES)),
                "arguments_json": spaces.Text(max_length=8192, charset=charset),
            }
        )
        self.observation_space = spaces.Dict(
            {
                "text": spaces.Text(
                    max_length=self.config.observation_char_budget + 2048, charset=charset
                ),
                "step": spaces.Discrete(self.config.max_steps + 2),
                "steps_remaining": spaces.Discrete(self.config.max_steps + 2),
            }
        )

        self._task: TaskSpec | None = None
        self._context: ToolContext | None = None
        self._step_index = 0
        self._consecutive_malformed = 0
        self._seen_identifiers: set[str] = set()
        self._events: list[dict[str, Any]] = []
        self._episode_start = 0.0

    # ------------------------------------------------------------------ gym API

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Start an episode. ``options["task_id"]`` selects the task.

        The seed is recorded and forwarded to Gymnasium's RNG. The environment
        itself is deterministic: no tool samples, orders or truncates at random,
        so the seed only matters for agents that choose to use it.
        """
        super().reset(seed=seed)
        options = options or {}
        task_id = options.get("task_id")
        if task_id is None:
            raise ValueError("AssayEnv.reset requires options={'task_id': ...}")
        if task_id not in self.tasks:
            raise KeyError(f"unknown task id {task_id!r}")
        if task_id not in self.ground_truth:
            raise KeyError(f"no ground truth for task {task_id!r}; run `assaybench build-truth`")

        self._task = self.tasks[task_id]
        self._context = ToolContext(
            activities=self._activities, targets=self._targets, config=self.config
        )
        self._step_index = 0
        self._consecutive_malformed = 0
        self._seen_identifiers = set()
        self._episode_start = time.monotonic()

        meta = _snapshot_meta()
        text = FIRST_OBSERVATION.format(
            chembl_version=meta.get("chembl_db_version", "unknown"),
            downloaded=meta.get("downloaded_utc", "unknown"),
            n_rows=len(self._activities),
            n_targets=len(self._targets),
            prompt=self._task.prompt,
            conventions=DATA_CONVENTIONS,
            schema=schema_text(),
            max_steps=self.config.max_steps,
        )
        self._events = [
            {
                "kind": "reset",
                "task_id": task_id,
                "seed": seed,
                "observation": text,
                "config": self.config.as_dict(),
            }
        ]
        info: dict[str, Any] = {
            "task_id": task_id,
            "family": self._task.family.value,
            "answer_kind": self._task.answer_kind.value,
            "seed": seed,
        }
        return self._observation(text), info

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Take one action and return the Gymnasium 5-tuple."""
        if self._task is None or self._context is None:
            raise RuntimeError("call reset() before step()")

        started = time.monotonic()
        self._step_index += 1
        breakdown: dict[str, float] = {"step_penalty": -self.config.step_penalty}

        parsed = self._coerce_action(action)
        if isinstance(parsed, str):
            return self._malformed(parsed, breakdown, action, started)
        if parsed.tool not in TOOL_NAMES:
            return self._malformed(
                f"unknown tool {parsed.tool!r}; available: {list(TOOL_NAMES)}",
                breakdown,
                action,
                started,
            )

        if parsed.tool == ANSWER_TOOL:
            return self._finish(parsed, breakdown, started)

        self._consecutive_malformed = 0
        result = dispatch(self._context, parsed.tool, parsed.arguments)
        self._seen_identifiers.update(result.rows)
        if not result.ok:
            breakdown["malformed_penalty"] = -self.config.malformed_penalty
        reward = sum(breakdown.values())
        truncated = self._step_index >= self.config.max_steps
        info = StepInfo(
            tool=parsed.tool,
            ok=result.ok,
            malformed=not result.ok,
            error=result.error,
            reward_breakdown=breakdown,
            terminated_reason="step budget exhausted" if truncated else "",
        )
        text = result.text if not truncated else result.text + "\n[final step: call answer now]"
        self._record(parsed, result, reward, text, info, started)
        return self._observation(text), reward, False, truncated, info.as_dict()

    def render(self) -> str:  # type: ignore[override]
        """Return a short textual summary of the episode so far."""
        task_id = self._task.task_id if self._task else "(no task)"
        return f"AssayEnv task={task_id} step={self._step_index}/{self.config.max_steps}"

    # -------------------------------------------------------------- internals

    @staticmethod
    def _coerce_action(action: Any) -> Action | str:
        """Accept the readable action form and the Gymnasium-space form alike."""
        if isinstance(action, dict) and "arguments_json" in action:
            raw_tool = action.get("tool")
            if isinstance(raw_tool, int) and 0 <= raw_tool < len(TOOL_NAMES):
                tool_name = TOOL_NAMES[raw_tool]
            elif isinstance(raw_tool, str):
                tool_name = raw_tool
            else:
                return f"tool index {raw_tool!r} is out of range"
            raw_arguments = action.get("arguments_json") or "{}"
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return f"arguments_json is not valid JSON: {exc}"
            if not isinstance(arguments, dict):
                return "arguments_json must decode to an object"
            return Action(tool=tool_name, arguments=arguments)
        if isinstance(action, dict) and isinstance(action.get("tool"), int):
            index = action["tool"]
            if not 0 <= index < len(TOOL_NAMES):
                return f"tool index {index} is out of range"
            action = {**action, "tool": TOOL_NAMES[index]}
        return Action.parse(action)

    def _observation(self, text: str) -> dict[str, Any]:
        remaining = max(0, self.config.max_steps - self._step_index)
        return {"text": text, "step": self._step_index, "steps_remaining": remaining}

    def _malformed(
        self,
        reason: str,
        breakdown: dict[str, float],
        raw_action: Any,
        started: float,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._consecutive_malformed += 1
        breakdown["malformed_penalty"] = -self.config.malformed_penalty
        reward = sum(breakdown.values())
        terminated = self._consecutive_malformed >= self.config.max_malformed
        truncated = (not terminated) and self._step_index >= self.config.max_steps
        text = (
            f"malformed action: {reason}\n"
            f"({self._consecutive_malformed} consecutive; the episode ends at "
            f"{self.config.max_malformed})"
        )
        info = StepInfo(
            tool="(malformed)",
            ok=False,
            malformed=True,
            error=reason,
            reward_breakdown=breakdown,
            terminated_reason="too many malformed actions" if terminated else "",
        )
        self._events.append(
            {
                "kind": "step",
                "step": self._step_index,
                "action": raw_action if isinstance(raw_action, dict) else repr(raw_action),
                "tool": "(malformed)",
                "result_text": text,
                "result_rows": [],
                "reward": reward,
                "info": info.as_dict(),
                "wall_seconds": round(time.monotonic() - started, 4),
            }
        )
        return self._observation(text), reward, terminated, truncated, info.as_dict()

    def _finish(
        self, parsed: Action, breakdown: dict[str, float], started: float
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        assert self._task is not None
        truth = self.ground_truth[self._task.task_id]
        value = parsed.arguments.get("value")
        units = parsed.arguments.get("units", "")
        support = parsed.arguments.get("support", "")

        verdict = grade(self._task, truth, value, str(units) if units is not None else "")
        breakdown["answer"] = (
            self.config.correct_answer_reward
            if verdict.correct
            else self.config.wrong_answer_reward
        )
        passed, grounding_reason = grounding_check(
            support,
            frozenset(self._seen_identifiers),
            self.config.grounding_required_overlap,
            frozenset(self._targets["target_chembl_id"].astype(str)),
        )
        if passed:
            breakdown["grounding_bonus"] = self.config.grounding_bonus
        reward = sum(breakdown.values())

        text = (
            f"answer recorded: {value!r} {units}\n"
            f"grading: {'correct' if verdict.correct else 'incorrect'} ({verdict.reason})\n"
            f"grounding: {'pass' if passed else 'fail'} ({grounding_reason})"
        )
        info = StepInfo(
            tool=ANSWER_TOOL,
            ok=True,
            malformed=False,
            error="",
            reward_breakdown=breakdown,
            terminated_reason="answer submitted",
            answer_correct=verdict.correct,
            grounding_pass=passed,
        )
        self._events.append(
            {
                "kind": "answer",
                "step": self._step_index,
                "action": {"tool": ANSWER_TOOL, "arguments": parsed.arguments},
                "tool": ANSWER_TOOL,
                "result_text": text,
                "result_rows": [],
                "reward": reward,
                "info": info.as_dict(),
                "grading_reason": verdict.reason,
                "grounding_reason": grounding_reason,
                "wall_seconds": round(time.monotonic() - started, 4),
            }
        )
        return self._observation(text), reward, True, False, info.as_dict()

    def _record(
        self,
        parsed: Action,
        result: ToolResult,
        reward: float,
        text: str,
        info: StepInfo,
        started: float,
    ) -> None:
        self._events.append(
            {
                "kind": "step",
                "step": self._step_index,
                "action": {"tool": parsed.tool, "arguments": parsed.arguments},
                "tool": parsed.tool,
                "result_text": text,
                "result_rows": list(result.rows),
                "result_total_rows": result.total_rows,
                "result_page": result.page,
                "result_n_pages": result.n_pages,
                "truncated_result": result.truncated,
                "reward": reward,
                "info": info.as_dict(),
                "wall_seconds": round(time.monotonic() - started, 4),
            }
        )

    # ------------------------------------------------------------------ extras

    @property
    def events(self) -> list[dict[str, Any]]:
        """Every event of the current episode, in order, for the trace writer."""
        return self._events

    @property
    def seen_identifiers(self) -> frozenset[str]:
        """Identifiers the tools have returned so far this episode."""
        return frozenset(self._seen_identifiers)

    @property
    def notes(self) -> list[str]:
        """The scratchpad contents."""
        return list(self._context.notes) if self._context else []


def make_env(config: EnvConfig = DEFAULT_CONFIG) -> AssayEnv:
    """Build an environment over the full task set and the generated ground truth."""
    from assaybench.truth import load_ground_truth
    from tasks.registry import TASKS

    return AssayEnv(
        tasks={task.task_id: task for task in TASKS},
        ground_truth=load_ground_truth(),
        config=config,
    )


__all__ = ["DATA_CONVENTIONS", "FIRST_OBSERVATION", "AssayEnv", "make_env"]
