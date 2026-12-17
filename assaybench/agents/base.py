"""The agent interface and the per-episode result record."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from assaybench.env import AssayEnv
from assaybench.models.base import ModelClient, Usage

SYSTEM_PROMPT = """\
You are a careful computational chemist working with a cached ChEMBL subset.
You answer questions by querying the data, not from memory. ChEMBL identifiers,
potency values and compound counts you recall from training are not evidence
about this snapshot.

Work in small steps. Check units and censoring before you aggregate anything.
When the data cannot answer the question, say so rather than estimating.
End by calling the answer tool exactly once.
"""


@dataclass
class EpisodeResult:
    """What one episode produced."""

    task_id: str
    family: str
    reward: float
    steps: int
    answered: bool
    answer_correct: bool | None
    grounding_pass: bool | None
    malformed_actions: int
    terminated_reason: str
    usage: Usage = field(default_factory=Usage)
    events: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""

    def as_dict(self, model: str) -> dict[str, Any]:
        """Serialise for the results file."""
        return {
            "task_id": self.task_id,
            "family": self.family,
            "reward": self.reward,
            "steps": self.steps,
            "answered": self.answered,
            "answer_correct": self.answer_correct,
            "grounding_pass": self.grounding_pass,
            "malformed_actions": self.malformed_actions,
            "terminated_reason": self.terminated_reason,
            "usage": self.usage.as_dict(model),
            "error": self.error,
        }


class Agent(Protocol):
    """An agent runs one episode against the environment."""

    name: str

    def run_episode(self, env: AssayEnv, task_id: str, seed: int) -> EpisodeResult:
        """Run one episode and return its result."""
        ...


def build_agent(name: str, model: ModelClient) -> Agent:
    """Build an agent by name."""
    from assaybench.agents.react import ReActAgent
    from assaybench.agents.single_shot import SingleShotAgent

    agents: dict[str, type[SingleShotAgent] | type[ReActAgent]] = {
        "single_shot": SingleShotAgent,
        "react": ReActAgent,
    }
    if name not in agents:
        raise ValueError(f"unknown agent {name!r}; available: {sorted(agents)}")
    return agents[name](model)


__all__ = ["SYSTEM_PROMPT", "Agent", "EpisodeResult", "build_agent"]
