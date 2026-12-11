"""Aggregate a completed or partial sampling sweep into paired comparisons.

Reads <sweep>/experiment_config.json plus per-cell summary.json files and writes
analysis.json / analysis.md. Binary rewards use an exact McNemar test with Holm
correction across cells; continuous metrics use a paired bootstrap interval.
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

REWARD_METRICS = ("reward", "hard_restriction", "soft_restriction")
BOOTSTRAP_ROUNDS = 10000
BOOTSTRAP_SEED = 42


def load_json(path):
    return json.loads(path.read_text())


def numeric(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def mcnemar_exact(improved, worsened):
    total = improved + worsened
    if total == 0:
        return 1.0
    tail = min(improved, worsened)
    return min(1.0, 2.0 * sum(math.comb(total, i) for i in range(tail + 1)) / 2 ** total)


def bootstrap_ci(values, rng):
    if not values:
        return None
    means = []
    for _ in range(BOOTSTRAP_ROUNDS):
        means.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
    means.sort()
    return [means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]]


def holm(pvalues):
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted, previous = {}, 0.0
    for index, (key, value) in enumerate(ordered):
        previous = max(previous, min(1.0, (len(ordered) - index) * value))
        adjusted[key] = previous
    return adjusted


def paired(metric, baseline_tasks, arm_tasks, rng):
    deltas = []
    for task, row in baseline_tasks.items():
        if task not in arm_tasks or row.get("status") != "completed" or arm_tasks[task].get("status") != "completed":
            continue
        left = numeric((row.get("rewards") or {}).get(metric))
        right = numeric((arm_tasks[task].get("rewards") or {}).get(metric))
        if left is not None and right is not None:
            deltas.append(right - left)
    if not deltas:
        return None
    improved = sum(delta > 0 for delta in deltas)
    worsened = sum(delta < 0 for delta in deltas)
    binary = all(delta in (-1.0, 0.0, 1.0) for delta in deltas) and all(
        numeric((row.get("rewards") or {}).get(metric)) in (0, 1)
        for row in baseline_tasks.values() if row.get("status") == "completed")
    return {
        "paired_tasks": len(deltas),
        "mean_delta": sum(deltas) / len(deltas),
        "improved": improved,
        "worsened": worsened,
        "tied": len(deltas) - improved - worsened,
        "bootstrap_95_ci": bootstrap_ci(deltas, rng),
        "mcnemar_p": mcnemar_exact(improved, worsened) if binary else None,
    }


def marginal_effects(rows):
    completed = [
        row for row in rows
        if row.get("status") == "completed" and row.get("reward_mean") is not None and not row.get("baseline")
    ]

    def grouped(key):
        buckets = defaultdict(list)
        for row in completed:
            buckets[row[key]].append(row["reward_mean"])
        return {value: {"mean_reward": sum(values) / len(values), "cells": len(values)}
                for value, values in sorted(buckets.items())}

    baseline = next(
        (row["reward_mean"] for row in rows if row.get("baseline") and row.get("reward_mean") is not None), None)
    best = max(completed, key=lambda row: row["reward_mean"]) if completed else None
    return {
        "by_temperature": grouped("temperature"),
        "by_top_k": grouped("top_k"),
        "baseline_reward": baseline,
        "best_cell": None if best is None else {
            "cell": best["cell"], "temperature": best["temperature"],
            "top_k": best["top_k"], "reward": best["reward_mean"],
        },
    }


def cell_rows(cell_dir):
    summary = load_json(cell_dir / "summary.json")
    tasks = {row["task"]: row for row in summary["tasks"]}
    failures = {}
    for row in summary["tasks"]:
        name = row.get("model_failure")
        if name:
            failures[name] = failures.get(name, 0) + 1
    return summary, tasks, failures


def sweep_audit(plan, sweep):
    completed = errors = 0
    pending = []
    for run in plan["runs"]:
        summary_path = sweep / run["model"] / run["dataset"] / run["cell"] / "summary.json"
        if not summary_path.is_file():
            pending.append(f"{run['model']}/{run['dataset']}/{run['cell']}")
            continue
        completed += 1
        errors += load_json(summary_path).get("errors", 0)
    return {
        "expected_cells": len(plan["runs"]),
        "completed_cells": completed,
        "pending_cells": pending,
        "infrastructure_errors": errors,
    }


def analyze(sweep):
    plan = load_json(sweep / "experiment_config.json")
    sweep_runs = {}
    if (sweep / "sweep_summary.json").is_file():
        sweep_runs = load_json(sweep / "sweep_summary.json").get("runs", {})
    baseline_labels = {cell["label"] for cell in plan["cells"] if cell.get("baseline")}
    grouped = defaultdict(list)
    for run in plan["runs"]:
        grouped[(run["model"], run["dataset"])].append(run)

    rng = random.Random(BOOTSTRAP_SEED)
    audit = sweep_audit(plan, sweep)
    analysis, markdown = {}, []
    markdown.append("# Sampling sweep analysis\n")
    markdown.append(f"- Expected cells: {audit['expected_cells']}")
    markdown.append(f"- Completed cells: {audit['completed_cells']}")
    markdown.append(f"- Pending cells: {len(audit['pending_cells'])}")
    markdown.append(f"- Infrastructure errors: {audit['infrastructure_errors']}\n")
    for (model, dataset), runs in grouped.items():
        baseline = next((run for run in runs if run["cell"] in baseline_labels), None)
        if baseline is None:
            continue
        baseline_dir = sweep / model / dataset / baseline["cell"]
        if not (baseline_dir / "summary.json").is_file():
            markdown.append(f"## {model} / {dataset}\n\nBaseline cell not available yet.\n")
            continue
        baseline_summary, baseline_tasks, _ = cell_rows(baseline_dir)
        rows, arm_p = [], {}
        for run in runs:
            cell_dir = sweep / model / dataset / run["cell"]
            if not (cell_dir / "summary.json").is_file():
                rows.append({"cell": run["cell"], "temperature": run["temperature"],
                             "top_k": run["top_k"], "baseline": run.get("baseline", False),
                             "status": "pending"})
                continue
            summary, tasks, failures = cell_rows(cell_dir)
            reward = summary["reward_metrics"].get("reward", {})
            record = sweep_runs.get(f"{model}/{dataset}/{run['cell']}", {})
            row = {
                "cell": run["cell"],
                "temperature": run["temperature"],
                "top_k": run["top_k"],
                "baseline": bool(run.get("baseline")),
                "status": "completed",
                "reward_mean": reward.get("mean"),
                "reward_scored": reward.get("scored_tasks"),
                "completed": summary["completed"],
                "errors": summary["errors"],
                "model_failures": failures,
                "wall_seconds": record.get("wall_seconds"),
                "input_tokens": (summary.get("metrics") or {}).get("input_tokens"),
                "output_tokens": (summary.get("metrics") or {}).get("output_tokens"),
                "model_calls": (summary.get("metrics") or {}).get("model_calls"),
                "command_timeouts": (summary.get("metrics") or {}).get("command_timeouts"),
            }
            if not run.get("baseline"):
                row["paired"] = {}
                for metric in REWARD_METRICS:
                    result = paired(metric, baseline_tasks, tasks, rng)
                    if result is not None:
                        row["paired"][metric] = result
                if row["paired"].get("reward", {}).get("mcnemar_p") is not None:
                    arm_p[run["cell"]] = row["paired"]["reward"]["mcnemar_p"]
            rows.append(row)
        adjusted = holm(arm_p) if arm_p else {}
        for row in rows:
            if row.get("paired", {}).get("reward", {}).get("mcnemar_p") is not None:
                row["paired"]["reward"]["mcnemar_p_holm"] = adjusted.get(row["cell"])
        marginals = marginal_effects(rows)
        analysis[f"{model}/{dataset}"] = {"baseline": baseline["cell"], "rows": rows, "marginals": marginals}

        markdown.append(f"## {model} / {dataset}\n")
        markdown.append("| cell | T | top_k | reward | n | Δ vs base | +/−/= | p (Holm) | completed | errors | cmd timeouts | model failures | wall |")
        markdown.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for row in rows:
            if row.get("status") != "completed":
                markdown.append(f"| {row['cell']} | {row['temperature']} | {row['top_k']} | pending | | | | | | | | | | |")
                continue
            paired_reward = (row.get("paired") or {}).get("reward", {})
            delta = paired_reward.get("mean_delta")
            delta_text = "" if delta is None else f"{delta:+.4f}"
            counts = "" if not paired_reward else f"{paired_reward['improved']}/{paired_reward['worsened']}/{paired_reward['tied']}"
            p_value = paired_reward.get("mcnemar_p_holm")
            p_text = "" if p_value is None else f"{p_value:.4f}"
            reward_mean = row.get("reward_mean")
            reward_text = "" if reward_mean is None else f"{reward_mean:.4f}"
            wall = row.get("wall_seconds")
            wall_text = "" if wall is None else f"{wall:.0f}s"
            failures = row.get("model_failures") or {}
            failure_text = ",".join(f"{name}={count}" for name, count in sorted(failures.items())) or "0"
            markdown.append(
                f"| {row['cell']} | {row['temperature']} | {row['top_k']} | {reward_text} | "
                f"{row.get('reward_scored') or ''} | {delta_text} | {counts} | {p_text} | "
                f"{row['completed']} | {row['errors']} | {row.get('command_timeouts') or 0} | "
                f"{failure_text} | {wall_text} |")
        markdown.append("")
        markdown.append("Marginal reward (non-baseline cells averaged over the other factor):\n")
        markdown.append("| temperature | mean reward | cells | top_k | mean reward | cells |")
        markdown.append("|---:|---:|---:|---:|---:|---:|")
        by_temperature, by_top_k = marginals["by_temperature"], marginals["by_top_k"]
        for index in range(max(len(by_temperature), len(by_top_k))):
            temp_items = list(by_temperature.items())
            k_items = list(by_top_k.items())
            if index < len(temp_items):
                temp, stats = temp_items[index]
                left = f"| {temp} | {stats['mean_reward']:.4f} | {stats['cells']} "
            else:
                left = "| | | "
            if index < len(k_items):
                k_value, stats = k_items[index]
                right = f"| {k_value} | {stats['mean_reward']:.4f} | {stats['cells']} |"
            else:
                right = "| | | |"
            markdown.append(f"{left}{right}")
        baseline_reward = marginals["baseline_reward"]
        baseline_text = "pending" if baseline_reward is None else f"{baseline_reward:.4f}"
        best = marginals["best_cell"]
        if best:
            markdown.append(
                f"\nBaseline (t0_k0) reward: {baseline_text}; best non-baseline cell: "
                f"{best['cell']} reward {best['reward']:.4f}.")
        else:
            markdown.append(f"\nBaseline (t0_k0) reward: {baseline_text}; non-baseline cells pending.")
        markdown.append("")
    return analysis, "\n".join(markdown)


def cross_model_markdown(analysis):
    datasets = defaultdict(dict)
    for key, payload in analysis.items():
        model, dataset = key.split("/", 1)
        datasets[dataset][model] = {row["cell"]: row for row in payload["rows"]}
    lines = []
    for dataset, models in sorted(datasets.items()):
        names = sorted(models)
        if len(names) < 2:
            continue
        lines.append(f"## Cross-model comparison / {dataset}\n")
        header = "| cell | " + " | ".join(f"{name} reward" for name in names)
        if len(names) == 2:
            header += f" | Δ ({names[1]} − {names[0]})"
        lines.append(header + " |")
        columns = len(names) + (1 if len(names) == 2 else 0)
        lines.append("|---" + "|---:" * columns + "|")
        for cell in models[names[0]]:
            values = [models[name].get(cell, {}).get("reward_mean") for name in names]
            texts = ["pending" if value is None else f"{value:.4f}" for value in values]
            row = f"| {cell} | " + " | ".join(texts) + " |"
            if len(names) == 2:
                delta = None if None in values else values[1] - values[0]
                row += " |" if delta is None else f" {delta:+.4f} |"
            lines.append(row)
        lines.append("")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, help="Sweep output directory")
    parser.add_argument("--json", type=Path, help="analysis.json path (default: <sweep>/analysis.json)")
    parser.add_argument("--markdown", type=Path, help="analysis.md path (default: <sweep>/analysis.md)")
    args = parser.parse_args()
    sweep = args.sweep.expanduser().resolve()
    analysis, markdown = analyze(sweep)
    cross_model = cross_model_markdown(analysis)
    if cross_model:
        markdown = markdown + "\n" + "\n".join(cross_model)
    json_path = args.json or sweep / "analysis.json"
    markdown_path = args.markdown or sweep / "analysis.md"
    json_path.write_text(json.dumps(analysis, indent=2) + "\n")
    markdown_path.write_text(markdown + "\n")
    print(markdown)
    print(f"Saved {json_path} and {markdown_path}")


if __name__ == "__main__":
    main()
