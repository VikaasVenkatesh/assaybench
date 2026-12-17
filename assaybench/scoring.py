"""Recompute every metric from traces alone.

``assaybench score runs/<name>`` reads the JSONL traces and rebuilds the results
without calling a model, so a reported number can be audited against the
trajectory it came from.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assaybench.trace import Trace, iter_traces


@dataclass
class FamilyMetrics:
    """Metrics for one task family."""

    family: str
    n_tasks: int = 0
    n_correct: int = 0
    rewards: list[float] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    malformed: int = 0
    actions: int = 0
    grounding_pass: int = 0
    answered: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_known: bool = True

    def as_dict(self) -> dict[str, Any]:
        """Serialise, with rates rather than raw counters where that reads better."""
        return {
            "family": self.family,
            "n_tasks": self.n_tasks,
            "success_rate": _safe_divide(self.n_correct, self.n_tasks),
            "mean_reward": _mean(self.rewards),
            "mean_steps": _mean([float(step) for step in self.steps]),
            "answered_rate": _safe_divide(self.answered, self.n_tasks),
            "malformed_action_rate": _safe_divide(self.malformed, self.actions),
            "grounding_pass_rate": _safe_divide(self.grounding_pass, self.answered),
            "mean_input_tokens": _safe_divide(self.input_tokens, self.n_tasks),
            "mean_output_tokens": _safe_divide(self.output_tokens, self.n_tasks),
            "mean_cost_usd": _safe_divide(self.cost_usd, self.n_tasks) if self.cost_known else None,
        }


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _safe_divide(numerator: float, denominator: float) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def _trace_metrics(trace: Trace) -> dict[str, Any]:
    answer = trace.answer_event
    info = (answer or {}).get("info", {})
    steps = [event for event in trace.events if event.get("kind") in {"step", "answer"}]
    malformed = sum(1 for event in steps if event.get("info", {}).get("malformed"))
    usage = trace.meta.get("usage", {}) or {}
    return {
        "task_id": trace.task_id,
        "family": trace.family,
        "reward": trace.total_reward,
        "steps": len(steps),
        "answered": answer is not None,
        "answer_correct": bool(info.get("answer_correct")) if answer else False,
        "grounding_pass": bool(info.get("grounding_pass")) if answer else False,
        "malformed_actions": malformed,
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "cost_usd": usage.get("cost_usd"),
        "cost_known": bool(usage.get("cost_known", False)),
        "terminated_reason": (info.get("terminated_reason") or ""),
        "error": trace.meta.get("error", ""),
    }


def score_traces(directory: Path) -> dict[str, Any]:
    """Rebuild the metrics for one run directory."""
    per_task: list[dict[str, Any]] = []
    families: dict[str, FamilyMetrics] = {}
    overall = FamilyMetrics(family="all")
    run_meta: dict[str, Any] = {}

    for trace in iter_traces(directory):
        metrics = _trace_metrics(trace)
        per_task.append(metrics)
        if not run_meta:
            run_meta = {
                "agent": trace.meta.get("agent"),
                "model": trace.meta.get("model"),
                "seed": trace.meta.get("seed"),
                "chembl_db_version": trace.meta.get("chembl_db_version"),
                "config": trace.meta.get("config"),
            }
        for bucket in (
            families.setdefault(metrics["family"], FamilyMetrics(metrics["family"])),
            overall,
        ):
            bucket.n_tasks += 1
            bucket.n_correct += int(metrics["answer_correct"])
            bucket.rewards.append(float(metrics["reward"]))
            bucket.steps.append(int(metrics["steps"]))
            bucket.malformed += int(metrics["malformed_actions"])
            bucket.actions += int(metrics["steps"])
            bucket.answered += int(metrics["answered"])
            bucket.grounding_pass += int(metrics["grounding_pass"])
            bucket.input_tokens += int(metrics["input_tokens"])
            bucket.output_tokens += int(metrics["output_tokens"])
            if metrics["cost_known"] and metrics["cost_usd"] is not None:
                bucket.cost_usd += float(metrics["cost_usd"])
            else:
                bucket.cost_known = False

    return {
        "run": run_meta,
        "n_traces": len(per_task),
        "overall": overall.as_dict(),
        "by_family": [families[name].as_dict() for name in sorted(families)],
        "per_task": sorted(per_task, key=lambda row: str(row["task_id"])),
    }


def format_report(results: dict[str, Any]) -> str:
    """Render a scored run as a text table."""
    run = results.get("run", {})
    lines = [
        f"agent={run.get('agent')}  model={run.get('model')}  seed={run.get('seed')}  "
        f"snapshot={run.get('chembl_db_version')}  traces={results.get('n_traces')}",
        "",
        f"{'family':24s} {'n':>3s} {'success':>8s} {'reward':>8s} {'steps':>6s} "
        f"{'malformed':>10s} {'grounded':>9s} {'cost$':>9s}",
        "-" * 84,
    ]
    rows = [*results.get("by_family", []), results.get("overall", {})]
    for row in rows:
        lines.append(
            f"{row.get('family')!s:24s} {int(row.get('n_tasks', 0)):3d} "
            f"{_fmt(row.get('success_rate')):>8s} {_fmt(row.get('mean_reward')):>8s} "
            f"{_fmt(row.get('mean_steps')):>6s} {_fmt(row.get('malformed_action_rate')):>10s} "
            f"{_fmt(row.get('grounding_pass_rate')):>9s} {_fmt(row.get('mean_cost_usd'), 4):>9s}"
        )
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int | float):
        return f"{value:.{digits}f}"
    return str(value)


__all__ = ["FamilyMetrics", "format_report", "score_traces"]
