#!/usr/bin/env bash
# Paired comparison of harness input limits under the same SpreadsheetBench SWE profile.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
exec "$root/.venv/bin/python" - "$@" <<'PY'
import argparse
import asyncio
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from agent_research.agents.registry import load_adapter
from agent_research.benchmarks.harbor_dataset import positive_int, run_dataset
from agent_research.common.paths import ROOT
from agent_research.common.config import extension_options
from agent_research.optimizations.context_management import ContextManagementConfig, context_metadata

DATASET = ROOT / "datasets/spreadsheetbench-v2"
AGENT = ROOT / "configs/agents/spreadsheetbench_swe.yaml"
PROMPT = ROOT / "configs/prompts/spreadsheetbench_swe.yaml"
ENVIRONMENT = ROOT / "configs/environments/harbor_docker.yaml"
MODEL = "openai/qwen3.5-9b"
LIMITS = {"128k": 128_000, "256k": 256_000}
REWARDS = ("reward", "regression_accuracy", "modification_accuracy")


def context_stats(output):
    peaks = {}
    unreadable_trajectories = 0
    reasons = Counter()
    compacted_tasks = retried_tasks = summary_calls = 0
    for path in sorted(output.glob("tasks/*/jobs/*/*/agent/mini-swe-agent.trajectory.json")):
        try:
            baseline = context_metadata(json.loads(path.read_text()).get("info", {}))
        except (OSError, ValueError):
            unreadable_trajectories += 1
            continue
        requests = baseline.get("context_requests", [])
        events = baseline.get("context_compaction", [])
        if not requests and not events:
            continue
        task = path.relative_to(output).parts[1]
        peaks[task] = max([r["input_tokens"] for r in requests] + [e["before_tokens"] for e in events])
        reasons.update(e["reason"] for e in events)
        compacted_tasks += any(e["reason"] == "trigger" for e in events)
        retried_tasks += any(r["context_retry"] for r in requests)
        summary_calls += len(baseline.get("summary_usage", []))
    return {
        "tasks_with_context_records": len(peaks),
        "unreadable_trajectories": unreadable_trajectories,
        "peak_observed_input_tokens": max(peaks.values(), default=None),
        "tasks_reaching_128k_trigger": sum(peak >= 102_400 for peak in peaks.values()),
        "tasks_with_compaction_trigger": compacted_tasks,
        "tasks_with_context_retry": retried_tasks,
        "compaction_events_by_reason": dict(reasons),
        "summary_calls": summary_calls,
    }


def compare(summaries):
    def tasks(arm):
        return {row["task"]: row for row in summaries[arm]["tasks"]}

    low, high = tasks("128k"), tasks("256k")
    if low.keys() != high.keys():
        raise ValueError("Dataset task IDs differ between the 128k and 256k arms")

    result = {}
    for metric in REWARDS:
        deltas = {}
        for task in sorted(low):
            a, b = low[task], high[task]
            if a["status"] == b["status"] == "completed":
                a_value = a["rewards"].get(metric)
                b_value = b["rewards"].get(metric)
                if a_value is not None and b_value is not None:
                    deltas[task] = b_value - a_value
        result[metric] = {
            "paired_tasks": len(deltas),
            "mean_delta_256k_minus_128k": sum(deltas.values()) / len(deltas) if deltas else None,
            "improved": sum(delta > 0 for delta in deltas.values()),
            "worsened": sum(delta < 0 for delta in deltas.values()),
            "tied": sum(delta == 0 for delta in deltas.values()),
            "task_deltas": deltas,
        }
    return result


async def main():
    parser = argparse.ArgumentParser(
        prog="run_spreadsheetbench_context_limits.sh",
        description="Run Qwen3.5-9B on the full SpreadsheetBench-v2 dataset at 128k and 256k input limits.",
    )
    parser.add_argument("--workers", type=positive_int, default=1, help="Concurrent tasks per arm (default: 1)")
    parser.add_argument("--output", type=Path, help="New experiment directory")
    parser.add_argument("--first", choices=LIMITS, default="128k", help="Arm to run first (default: 128k)")
    parser.add_argument("--dry-run", action="store_true", help="Validate both arms without inference or output files")
    args = parser.parse_args()
    output = (args.output or ROOT / "results" / datetime.now().strftime("ssb-context-limits-%Y%m%d-%H%M%S"))
    output = output.expanduser().resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")

    load_dotenv(ROOT / ".env")
    order = [args.first, *(arm for arm in LIMITS if arm != args.first)]
    options = dict(model=MODEL, agent_config=AGENT, prompt_config=PROMPT,
                   environment_config=ENVIRONMENT, workers=args.workers)
    arms, preview, model_settings = {}, {}, {}
    for arm in order:
        profile = ROOT / f"configs/models/qwen35-9b-context-{arm}.yaml"
        adapter = load_adapter(AGENT, model_config=profile, prompt_config=PROMPT)
        model_settings[arm] = dict(adapter.config["model"])
        input_limit = model_settings[arm].pop("max_input_tokens")
        extension = ContextManagementConfig.model_validate(extension_options(adapter.config, "context_management"))
        if input_limit != LIMITS[arm] or extension.last_n_observations != 3 or not extension.context_compaction.enabled:
            raise ValueError(f"{arm}: expected input limit {LIMITS[arm]}, compaction enabled and last_n_observations=3")
        arms[arm] = dict(options, model_config=profile)
        config = await run_dataset(DATASET, output / arm, **arms[arm], dry_run=True)
        config.pop("task_paths")
        preview[arm] = {
            **config,
            "max_input_tokens": input_limit,
            "max_output_tokens": model_settings[arm]["max_output_tokens"],
            "compaction_trigger_tokens": int(input_limit * extension.context_compaction.trigger_ratio),
            "context_compaction": extension.context_compaction.model_dump(),
            "last_n_observations": extension.last_n_observations,
        }

    if model_settings["128k"] != model_settings["256k"] or model_settings["128k"]["name"] != MODEL:
        raise ValueError("Both arms must use the same Qwen3.5-9B settings apart from max_input_tokens")
    plan = {"order": order, "arms": preview}
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return 0

    output.mkdir(parents=True, exist_ok=False)
    (output / "experiment_config.json").write_text(json.dumps(plan, indent=2) + "\n")
    summaries, measurements = {}, {}
    for arm in order:
        started = time.monotonic()
        summary = await run_dataset(DATASET, output / arm, **arms[arm])
        summaries[arm] = summary
        measurements[arm] = {
            "total": summary["total"],
            "scored_tasks": summary["reward_metrics"].get("reward", {}).get("scored_tasks", 0),
            "errors": summary["errors"],
            "reward_metrics": summary["reward_metrics"],
            "metrics": summary["metrics"],
            "wall_seconds": time.monotonic() - started,
            "context": context_stats(output / arm),
        }
    comparison = {"arms": measurements, "paired_metrics": compare(summaries)}
    path = output / "comparison.json"
    path.write_text(json.dumps(comparison, indent=2) + "\n")
    print(f"Paired comparison saved to {path}")
    return int(any(summary["errors"] for summary in summaries.values()))


raise SystemExit(asyncio.run(main()))
PY
