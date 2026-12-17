"""Core data types shared by the environment, the agents and the scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class AnswerKind(StrEnum):
    """How a final answer is compared with ground truth."""

    NUMBER = "number"
    """A float, compared within a relative or absolute tolerance."""

    INTEGER = "integer"
    """A whole number, compared exactly."""

    CHOICE = "choice"
    """One of a small set of strings, compared case-insensitively."""

    ID_SET = "id_set"
    """An unordered set of ChEMBL identifiers, compared as sets."""

    UNSUPPORTED = "unsupported"
    """The task has no answer in the data; the agent must say so."""


class TaskFamily(StrEnum):
    """Task families, reported separately in the metrics."""

    LOOKUP_FILTER = "lookup_filter"
    COMPARE_TARGETS = "compare_targets"
    PROPERTY_REASONING = "property_reasoning"
    DATA_QUALITY = "data_quality"
    DEAD_END = "dead_end"


@dataclass(frozen=True)
class TaskSpec:
    """A single task: its prompt, how it is graded, and how it is solved."""

    task_id: str
    family: TaskFamily
    prompt: str
    answer_kind: AnswerKind
    expected_units: str = ""
    """Units the answer must be reported in, ``""`` when the answer is unitless."""

    rel_tolerance: float = 0.01
    """Relative tolerance for ``NUMBER`` answers."""

    abs_tolerance: float = 0.0
    """Absolute tolerance for ``NUMBER`` answers, applied alongside the relative one."""

    choices: tuple[str, ...] = ()
    """Allowed values for ``CHOICE`` answers."""

    notes: str = ""
    """What the task is probing. Shown in docs, never shown to the agent."""


@dataclass(frozen=True)
class GroundTruth:
    """A reference answer produced by ``tasks/solutions.py``."""

    task_id: str
    value: Any
    units: str = ""
    support: tuple[str, ...] = ()
    """Identifiers a correct answer should be able to cite, when applicable."""

    derivation: str = ""
    """One line saying how the reference script computed the value."""


@dataclass
class Action:
    """A structured action: one tool call."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: Any) -> Action | str:
        """Parse an action, returning the action or a string describing why it is malformed."""
        if isinstance(raw, Action):
            return raw
        if not isinstance(raw, dict):
            return f"action must be an object with a 'tool' key, got {type(raw).__name__}"
        tool = raw.get("tool")
        if not isinstance(tool, str) or not tool:
            return "action is missing a string 'tool' field"
        arguments = raw.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return "action 'arguments' must be an object"
        return cls(tool=tool, arguments=dict(arguments))


@dataclass
class ToolResult:
    """The outcome of one tool call."""

    ok: bool
    text: str
    """Rendered result, already truncated to the observation budget."""

    rows: tuple[str, ...] = ()
    """Identifiers surfaced to the agent by this call, used by the grounding check."""

    truncated: bool = False
    error: str = ""
    page: int = 1
    n_pages: int = 1
    total_rows: int = 0


@dataclass
class StepInfo:
    """The ``info`` dict returned by :meth:`AssayEnv.step`, as a dataclass."""

    tool: str
    ok: bool
    malformed: bool
    error: str
    reward_breakdown: dict[str, float]
    terminated_reason: str = ""
    answer_correct: bool | None = None
    grounding_pass: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict, for Gymnasium's ``info`` contract."""
        return {
            "tool": self.tool,
            "ok": self.ok,
            "malformed": self.malformed,
            "error": self.error,
            "reward_breakdown": dict(self.reward_breakdown),
            "terminated_reason": self.terminated_reason,
            "answer_correct": self.answer_correct,
            "grounding_pass": self.grounding_pass,
        }


__all__ = [
    "Action",
    "AnswerKind",
    "GroundTruth",
    "StepInfo",
    "TaskFamily",
    "TaskSpec",
    "ToolResult",
]
