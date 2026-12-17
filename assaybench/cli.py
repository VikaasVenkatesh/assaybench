"""The ``assaybench`` command line: download, build-truth, run, score, replay, tasks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from assaybench import __version__

RUNS_DIR = Path("runs")


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--agent", default="react", choices=["react", "single_shot"])
    parser.add_argument(
        "--model",
        default="fake:deterministic",
        help="provider:model-id, e.g. anthropic:claude-opus-5-5, openai:gpt-5, fake:deterministic",
    )
    parser.add_argument(
        "--tasks",
        default="all",
        help="'all', a family name, or a comma-separated list of task ids",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=None, help="JSON file of config overrides")
    parser.add_argument(
        "--out", type=Path, default=None, help="run directory (default runs/<stamp>)"
    )
    parser.add_argument("--limit", type=int, default=None, help="run only the first N tasks")


def _select_tasks(selector: str) -> list[str]:
    from tasks.registry import TASKS

    selector = selector.strip()
    if selector == "all":
        return [task.task_id for task in TASKS]
    families = {task.family.value for task in TASKS}
    if selector in families:
        return [task.task_id for task in TASKS if task.family.value == selector]
    known = {task.task_id for task in TASKS}
    chosen = [item.strip() for item in selector.split(",") if item.strip()]
    unknown = [item for item in chosen if item not in known]
    if unknown:
        raise SystemExit(f"unknown task id(s): {unknown}")
    return chosen


def command_download(args: argparse.Namespace) -> int:
    """Download the ChEMBL snapshot."""
    from assaybench.data.download import download_snapshot
    from assaybench.data.loader import snapshot_dir

    target = args.out or snapshot_dir()
    print(f"downloading ChEMBL subset into {target} ...")
    download_snapshot(Path(target))
    meta = json.loads((Path(target) / "snapshot_meta.json").read_text(encoding="utf-8"))
    print(f"wrote {meta['n_activity_rows']} rows from {meta['chembl_db_version']}")
    return 0


def command_build_truth(args: argparse.Namespace) -> int:
    """Derive ground truth from the cached snapshot."""
    from assaybench.truth import GROUND_TRUTH_PATH, build_ground_truth

    answers = build_ground_truth()
    print(f"derived {len(answers)} answers -> {GROUND_TRUTH_PATH}")
    if args.show:
        for task_id, truth in answers.items():
            print(f"  {task_id:45s} {truth.value!r} {truth.units}")
    return 0


def command_tasks(args: argparse.Namespace) -> int:
    """List the task set."""
    from tasks.registry import TASKS

    for task in TASKS:
        print(f"{task.task_id:45s} {task.family.value:18s} {task.answer_kind.value}")
        if args.verbose:
            print(f"    {task.prompt}")
            print(f"    probing: {task.notes}\n")
    print(f"\n{len(TASKS)} tasks")
    return 0


def command_run(args: argparse.Namespace) -> int:
    """Run an agent over the task set and write traces plus a results file."""
    from assaybench.agents.base import build_agent
    from assaybench.config import EnvConfig
    from assaybench.data.loader import load_meta
    from assaybench.env import make_env
    from assaybench.models.base import build_model
    from assaybench.scoring import format_report, score_traces
    from assaybench.trace import write_trace

    config = EnvConfig.load(args.config)
    task_ids = _select_tasks(args.tasks)
    if args.limit is not None:
        task_ids = task_ids[: args.limit]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) if args.out else RUNS_DIR / f"{args.agent}-{stamp}"
    trace_dir = run_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model)
    agent = build_agent(args.agent, model)
    env = make_env(config)
    snapshot_meta = load_meta()

    print(f"running agent={agent.name} model={model.name} tasks={len(task_ids)} seed={args.seed}")
    started = time.monotonic()
    for index, task_id in enumerate(task_ids, start=1):
        episode_started = time.monotonic()
        result = agent.run_episode(env, task_id, args.seed)
        elapsed = time.monotonic() - episode_started
        write_trace(
            trace_dir / f"{task_id}.jsonl",
            {
                "task_id": task_id,
                "family": result.family,
                "agent": agent.name,
                "model": model.name,
                "seed": args.seed,
                "config": config.as_dict(),
                "chembl_db_version": snapshot_meta.get("chembl_db_version"),
                "snapshot_downloaded": snapshot_meta.get("downloaded_utc"),
                "usage": result.usage.as_dict(model.name),
                "wall_seconds": round(elapsed, 3),
                "error": result.error,
                "assaybench_version": __version__,
            },
            result.events,
        )
        verdict = "correct" if result.answer_correct else "wrong"
        if not result.answered:
            verdict = "no answer"
        print(
            f"[{index:2d}/{len(task_ids)}] {task_id:45s} {verdict:9s} "
            f"reward={result.reward:+.3f} steps={result.steps:2d} {elapsed:5.1f}s"
            + (f"  ERROR {result.error}" if result.error else "")
        )

    results = score_traces(trace_dir)
    results["wall_seconds"] = round(time.monotonic() - started, 2)
    (run_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n" + format_report(results))
    print(f"\ntraces: {trace_dir}\nresults: {run_dir / 'results.json'}")
    return 0


def command_score(args: argparse.Namespace) -> int:
    """Recompute metrics from traces alone."""
    from assaybench.scoring import format_report, score_traces

    directory = Path(args.path)
    if directory.name != "traces" and (directory / "traces").exists():
        directory = directory / "traces"
    results = score_traces(directory)
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        print(format_report(results))
    return 0


def command_replay(args: argparse.Namespace) -> int:
    """Print a readable transcript of one trace."""
    from assaybench.trace import read_trace, render_transcript

    trace = read_trace(Path(args.trace))
    print(render_transcript(trace, max_result_chars=args.max_chars))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="assaybench", description=__doc__)
    parser.add_argument("--version", action="version", version=f"assaybench {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="download the ChEMBL snapshot")
    download.add_argument("--out", type=Path, default=None)
    download.set_defaults(func=command_download)

    truth = subparsers.add_parser("build-truth", help="derive ground truth from the snapshot")
    truth.add_argument("--show", action="store_true", help="print every derived answer")
    truth.set_defaults(func=command_build_truth)

    tasks = subparsers.add_parser("tasks", help="list the task set")
    tasks.add_argument("--verbose", action="store_true")
    tasks.set_defaults(func=command_tasks)

    run = subparsers.add_parser("run", help="run an agent over the task set")
    _add_run_arguments(run)
    run.set_defaults(func=command_run)

    score = subparsers.add_parser("score", help="recompute metrics from traces")
    score.add_argument("path", help="a run directory or its traces/ subdirectory")
    score.add_argument("--json", action="store_true")
    score.set_defaults(func=command_score)

    replay = subparsers.add_parser("replay", help="print a trace as a transcript")
    replay.add_argument("trace", help="path to a .jsonl trace")
    replay.add_argument("--max-chars", type=int, default=1200)
    replay.set_defaults(func=command_replay)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Any = args.func
    result: int = handler(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
