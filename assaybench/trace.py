"""JSONL traces: one file per episode, enough to replay and to re-score.

Line 1 is a ``meta`` record (task, model, agent, config, snapshot version). Every
later line is one event from the environment, in order, with the action, the raw
tool result, the reward and the wall-clock time of the step.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Trace:
    """An episode trace loaded from disk."""

    path: Path
    meta: dict[str, Any]
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def task_id(self) -> str:
        """The task this episode ran."""
        return str(self.meta.get("task_id", ""))

    @property
    def family(self) -> str:
        """The task family."""
        return str(self.meta.get("family", ""))

    @property
    def total_reward(self) -> float:
        """Sum of per-step rewards."""
        return float(sum(float(event.get("reward", 0.0)) for event in self.events))

    @property
    def answer_event(self) -> dict[str, Any] | None:
        """The ``answer`` event, when the episode produced one."""
        for event in self.events:
            if event.get("kind") == "answer":
                return event
        return None


def write_trace(path: Path, meta: dict[str, Any], events: list[dict[str, Any]]) -> Path:
    """Write one episode to ``path`` as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "meta", **meta}, sort_keys=True) + "\n")
        for event in events:
            handle.write(json.dumps(event, sort_keys=True, default=str) + "\n")
    return path


def read_trace(path: Path) -> Trace:
    """Read one JSONL trace."""
    meta: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if line_number == 1 and record.get("kind") == "meta":
                meta = record
            else:
                events.append(record)
    if not meta:
        raise ValueError(f"{path} has no meta record on its first line")
    return Trace(path=path, meta=meta, events=events)


def iter_traces(directory: Path) -> Iterator[Trace]:
    """Read every ``*.jsonl`` trace under ``directory``, sorted by filename."""
    for path in sorted(directory.rglob("*.jsonl")):
        yield read_trace(path)


def render_transcript(trace: Trace, max_result_chars: int = 1200) -> str:
    """Render a trace as a readable transcript."""
    lines: list[str] = []
    meta = trace.meta
    lines.append("=" * 78)
    lines.append(f"task      : {meta.get('task_id')}  [{meta.get('family')}]")
    lines.append(f"agent     : {meta.get('agent')}   model: {meta.get('model')}")
    lines.append(f"seed      : {meta.get('seed')}    snapshot: {meta.get('chembl_db_version')}")
    lines.append(f"trace     : {trace.path}")
    lines.append("=" * 78)
    for event in trace.events:
        kind = event.get("kind")
        if kind == "reset":
            lines.append("\n--- initial observation ---")
            lines.append(str(event.get("observation", "")))
            continue
        step = event.get("step")
        action = event.get("action")
        lines.append(f"\n--- step {step}: {event.get('tool')} ---")
        lines.append(f"action: {json.dumps(action, sort_keys=True)}")
        result = str(event.get("result_text", ""))
        if len(result) > max_result_chars:
            result = result[:max_result_chars] + f"\n... [{len(result)} chars total]"
        lines.append(result)
        breakdown = event.get("info", {}).get("reward_breakdown", {})
        lines.append(
            f"reward: {float(event.get('reward', 0.0)):+.3f}  "
            f"({', '.join(f'{k}={v:+.3f}' for k, v in breakdown.items())})"
        )
    lines.append("\n" + "-" * 78)
    lines.append(f"total reward: {trace.total_reward:+.3f}")
    answer = trace.answer_event
    if answer is not None:
        lines.append(f"grading : {answer.get('grading_reason', '')}")
        lines.append(f"grounding: {answer.get('grounding_reason', '')}")
    else:
        lines.append("no answer was submitted")
    return "\n".join(lines)


__all__ = ["Trace", "iter_traces", "read_trace", "render_transcript", "write_trace"]
