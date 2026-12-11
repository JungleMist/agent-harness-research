"""Temperature x top-k sweep for the mini-SWE-agent harness on local vLLM endpoints.

Everything except the sampling parameters is held fixed: agent profile, prompts,
step/wall budgets, task set and request seed. Temperature 0 is a single greedy
baseline; top-k is only varied at positive temperature because it has no effect
under greedy decoding. Each cell runs the full dataset and is compared with the
same-model baseline per task.
"""
import argparse
import asyncio
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent_research.agents.registry import load_adapter
from agent_research.benchmarks.harbor_dataset import positive_int, run_dataset
from agent_research.common.paths import ROOT

AGENT = ROOT / "configs/agents/mini_swe_v2.yaml"
ENVIRONMENT = ROOT / "configs/environments/harbor_docker_submission.yaml"
DATASETS = {
    "instructexcel": ROOT / "datasets/instructexcel-workbook-atomic",
    "spreadsheetbench-v1": ROOT / "datasets/spreadsheetbench-v1-subset",
}
MODELS = {
    "qwen3.5-4b": ROOT / "configs/models/local_qwen35-4b-8000-safe.yaml",
    "qwen3.5-9b": ROOT / "configs/models/local_qwen35-9b-256k-safe.yaml",
}
REWARD_KEYS = ("reward", "hard_restriction", "soft_restriction", "copy_input_hard")
TOKEN_KEYS = ("input_tokens", "output_tokens", "total_tokens", "model_calls", "tool_calls",
              "command_timeouts", "agent_elapsed_seconds", "elapsed_seconds")
BASELINE_TOP_K = 0  # vLLM: 0 (and -1) disable top-k filtering.


def cell_label(temperature, top_k):
    return f"t{temperature:g}_k{top_k}"


def build_cells(temperatures, top_ks):
    cells = [{"temperature": 0.0, "top_k": BASELINE_TOP_K, "baseline": True}]
    for temperature in temperatures:
        for top_k in top_ks:
            cells.append({"temperature": temperature, "top_k": top_k, "baseline": False})
    for cell in cells:
        cell["label"] = cell_label(cell["temperature"], cell["top_k"])
    return cells


def parse_floats(value):
    return [float(item) for item in value.split(",") if item.strip()]


def parse_ints(value):
    return [int(item) for item in value.split(",") if item.strip()]


def write_model_profile(base_path, cell, seed, destination):
    data = yaml.safe_load(base_path.read_text())
    model = data["model"]
    model.update(temperature=cell["temperature"], top_k=cell["top_k"], seed=seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return destination


def check_profile(profile, cell):
    adapter = load_adapter(AGENT, model_config=profile)
    model = adapter.config["model"]
    if model.get("temperature") != cell["temperature"] or model.get("top_k") != cell["top_k"]:
        raise ValueError(f"{profile}: effective sampling does not match {cell['label']}")
    return adapter.config


def cell_record(summary, wall_seconds):
    rewards = summary.get("reward_metrics") or {}
    metrics = summary.get("metrics") or {}
    return {
        "total": summary["total"],
        "completed": summary["completed"],
        "errors": summary["errors"],
        "complete_without_infrastructure_errors": summary["complete_without_infrastructure_errors"],
        "reward_metrics": rewards,
        "metrics": {key: metrics.get(key) for key in TOKEN_KEYS},
        "wall_seconds": wall_seconds,
    }


def numeric_reward(record, name):
    value = (record.get("rewards") or {}).get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def paired_delta(baseline_summary, arm_summary):
    baseline = {row["task"]: row for row in baseline_summary["tasks"]}
    arm = {row["task"]: row for row in arm_summary["tasks"]}
    if baseline.keys() != arm.keys():
        raise ValueError("Dataset task IDs differ between baseline and sweep cell")
    result = {}
    for metric in REWARD_KEYS:
        deltas = {}
        for task in sorted(baseline):
            if baseline[task]["status"] != "completed" or arm[task]["status"] != "completed":
                continue
            left = numeric_reward(baseline[task], metric)
            right = numeric_reward(arm[task], metric)
            if left is not None and right is not None:
                deltas[task] = right - left
        values = list(deltas.values())
        result[metric] = {
            "paired_tasks": len(values),
            "mean_delta": sum(values) / len(values) if values else None,
            "improved": sum(value > 0 for value in values),
            "worsened": sum(value < 0 for value in values),
            "tied": sum(value == 0 for value in values),
        }
    return result


def build_grid(args):
    if not args.temperatures:
        raise ValueError("--temperatures must list at least one value")
    if not args.top_ks:
        raise ValueError("--top-ks must list at least one value")
    if any(not 0 < value <= 2 for value in args.temperatures):
        raise ValueError("--temperatures must be finite values in (0, 2]")
    if any(value < 0 for value in args.top_ks):
        raise ValueError("--top-ks must be >= 0 (0 disables top-k filtering)")
    cells = build_cells(sorted(set(args.temperatures)), sorted(set(args.top_ks)))
    labels = [cell["label"] for cell in cells]
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate sweep cells")
    return cells


async def run(args):
    load_dotenv(ROOT / ".env")
    cells = build_grid(args)
    output = (args.output or ROOT / "results" / datetime.now().strftime("sampling-sweep-%Y%m%d-%H%M%S"))
    output = output.expanduser().resolve()
    if output.exists() and not args.resume and not args.dry_run:
        raise ValueError(f"Output already exists: {output}; use --resume or choose another directory")

    profile_root = Path(tempfile.mkdtemp(prefix="sampling-sweep-")) if args.dry_run else output
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=args.resume)
    options = dict(agent_config=AGENT, environment_config=ENVIRONMENT, workers=args.workers,
                   steps=args.steps, wall=args.wall_time, command_timeout=args.command_timeout)
    plan, profiles = [], {}
    try:
        for model_key in args.models:
            for dataset_key in args.datasets:
                for cell in cells:
                    profile = write_model_profile(
                        MODELS[model_key], cell, args.seed,
                        profile_root / "model_configs" / model_key / f"{cell['label']}.yaml")
                    profiles[(model_key, dataset_key, cell["label"])] = profile
                    composed = check_profile(profile, cell)
                    preview = await run_dataset(DATASETS[dataset_key],
                                                output / model_key / dataset_key / cell["label"],
                                                dry_run=True, model_config=profile, **options)
                    preview.pop("task_paths", None)
                    plan.append({
                        "model": model_key,
                        "dataset": dataset_key,
                        "cell": cell["label"],
                        "temperature": cell["temperature"],
                        "top_k": cell["top_k"],
                        "baseline": cell["baseline"],
                        "model_config": str(profile),
                        "model_name": composed["model"]["name"],
                        "base_url": composed["model"].get("base_url"),
                        "seed": args.seed,
                        "tasks": preview["tasks"],
                        "workers": preview["workers"],
                        "steps": preview["steps"],
                        "wall_time": preview["wall_time"],
                        "command_timeout": preview["command_timeout"],
                    })
        experiment = {
            "agent_config": str(AGENT),
            "environment_config": str(ENVIRONMENT),
            "datasets": {key: str(DATASETS[key]) for key in args.datasets},
            "models": {key: str(MODELS[key]) for key in args.models},
            "workers": args.workers,
            "seed": args.seed,
            "cells": cells,
            "runs": plan,
        }
        print(json.dumps(experiment, indent=2), flush=True)
        if args.dry_run:
            return 0

        (output / "experiment_config.json").write_text(json.dumps(experiment, indent=2) + "\n")
        results = {}
        sweep_path = output / "sweep_summary.json"
        for model_key in args.models:
            for dataset_key in args.datasets:
                for cell in cells:
                    key = f"{model_key}/{dataset_key}/{cell['label']}"
                    cell_output = output / model_key / dataset_key / cell["label"]
                    if args.resume and (cell_output / "summary.json").is_file():
                        summary = json.loads((cell_output / "summary.json").read_text())
                        results[key] = cell_record(summary, None)
                        results[key].update(baseline=cell["baseline"], temperature=cell["temperature"],
                                            top_k=cell["top_k"])
                        print(f"[skip] {key} (existing summary)", flush=True)
                        continue
                    print(f"[run ] {key} workers={args.workers}", flush=True)
                    started = time.monotonic()
                    summary = await run_dataset(
                        DATASETS[dataset_key], cell_output,
                        model_config=profiles[(model_key, dataset_key, cell["label"])], **options)
                    results[key] = cell_record(summary, time.monotonic() - started)
                    results[key].update(baseline=cell["baseline"], temperature=cell["temperature"],
                                        top_k=cell["top_k"])
                    sweep_path.write_text(json.dumps({"runs": results}, indent=2) + "\n")
                    print(f"[done] {key} reward={results[key]['reward_metrics'].get('reward')} "
                          f"errors={results[key]['errors']} wall={results[key]['wall_seconds']:.0f}s", flush=True)

        comparison = {"baseline_cell": cell_label(0.0, BASELINE_TOP_K), "cells": [], "paired": {}}
        for model_key in args.models:
            for dataset_key in args.datasets:
                baseline_summary = json.loads(
                    (output / model_key / dataset_key / cell_label(0.0, BASELINE_TOP_K) / "summary.json").read_text())
                comparison["paired"].setdefault(model_key, {})[dataset_key] = {}
                for cell in cells:
                    label = cell["label"]
                    summary = json.loads((output / model_key / dataset_key / label / "summary.json").read_text())
                    record = results[f"{model_key}/{dataset_key}/{label}"]
                    row = {
                        "model": model_key,
                        "dataset": dataset_key,
                        "cell": label,
                        "temperature": cell["temperature"],
                        "top_k": cell["top_k"],
                        "baseline": cell["baseline"],
                        "completed": record["completed"],
                        "errors": record["errors"],
                        "wall_seconds": record["wall_seconds"],
                        "reward": (record["reward_metrics"].get("reward") or {}).get("mean"),
                        "hard_restriction": (record["reward_metrics"].get("hard_restriction") or {}).get("mean"),
                        "soft_restriction": (record["reward_metrics"].get("soft_restriction") or {}).get("mean"),
                        "input_tokens": record["metrics"].get("input_tokens"),
                        "output_tokens": record["metrics"].get("output_tokens"),
                    }
                    if not cell["baseline"]:
                        paired = paired_delta(baseline_summary, summary)
                        comparison["paired"][model_key][dataset_key][label] = paired
                        row["paired_reward"] = paired["reward"]
                    comparison["cells"].append(row)
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        print(f"Sweep results saved to {output}", flush=True)
        return int(any(record["errors"] for record in results.values()))
    finally:
        if args.dry_run:
            shutil.rmtree(profile_root, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--temperatures", default="0.3,0.7",
                        help="Comma-separated temperatures > 0 (default: 0.3,0.7)")
    parser.add_argument("--top-ks", default="0,20,50",
                        help="Comma-separated top-k values; 0 disables filtering (default: 0,20,50)")
    parser.add_argument("--workers", type=positive_int, default=16, help="Concurrent tasks (default: 16)")
    parser.add_argument("--seed", type=int, default=42, help="Request seed fixed across cells (default: 42)")
    parser.add_argument("--steps", type=int, help="Override agent step limit")
    parser.add_argument("--wall-time", type=int, help="Override agent wall-time limit (seconds)")
    parser.add_argument("--command-timeout", type=int, help="Override per-command timeout (seconds)")
    parser.add_argument("--output", type=Path, help="Experiment directory (default: results/sampling-sweep-<timestamp>)")
    parser.add_argument("--dry-run", action="store_true", help="Validate the full grid without inference or output files")
    parser.add_argument("--resume", action="store_true", help="Skip cells that already have summary.json")
    args = parser.parse_args()
    try:
        args.temperatures = parse_floats(args.temperatures)
        args.top_ks = parse_ints(args.top_ks)
        return asyncio.run(run(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
