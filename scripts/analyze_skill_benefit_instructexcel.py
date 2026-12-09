"""Compare historical no-skill, hand-written-skill, and optimized-skill conditions.

All conditions are aligned to the 12 InstructExcel held-out tasks used by the
2026-12-08 GEPA experiment and the 2026-12-09 SkillOpt experiment.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze_skillopt_instructexcel import trajectory_details  # noqa: E402
from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import (  # noqa: E402
    equivalent,
    measure,
)
from openpyxl import load_workbook  # noqa: E402


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def baseline_details(trial: Path) -> dict:
    """Parse mini-SWE v2 bash-only trajectories, including <returncode> wrappers."""
    import re

    details = trajectory_details(trial)
    atif = read(trial / "agent/trajectory.json", {}) or {}
    errors = 0
    for step in atif.get("steps") or []:
        for result in (step.get("observation") or {}).get("results") or []:
            extra = result.get("extra") or {}
            returncode = extra.get("returncode")
            if returncode is None:
                match = re.search(r"<returncode>(-?\d+)</returncode>", str(result.get("content", "")))
                returncode = int(match.group(1)) if match else None
            if returncode not in (None, 0):
                errors += 1
    details["tool_errors"] = errors
    return details


def load_baseline(path: Path, test: list[str], dataset: Path) -> dict:
    summary = read(path / "summary.json", {})
    rows = {row["task"]: row for row in summary.get("tasks", [])}
    conditions = {}
    for task in test:
        row = rows.get(task, {})
        metrics = row.get("metrics") or {}
        trial = next(
            (
                item for item in sorted((path / "tasks" / task).glob("jobs/*/*")) if item.is_dir()
            ),
            None,
        )
        details = baseline_details(trial) if trial else {}
        output = trial / "artifacts/submission/output.xlsx" if trial else None
        modification = regression = offline_reward = 0.0
        if output is not None and output.is_file():
            expected = load_workbook(dataset / task / "tests/expected.xlsx")
            actual = load_workbook(output)
            spec = read(dataset / task / "tests/target.json", {})
            offline_reward = int(equivalent(expected, actual))
            modification, regression = measure(expected, actual, spec)
        conditions[task] = {
            "passed": (row.get("rewards") or {}).get("reward") == 1,
            "reward": (row.get("rewards") or {}).get("reward"),
            "modification_accuracy": modification,
            "regression_accuracy": regression,
            "steps": metrics.get("rounds"),
            "input_tokens": metrics.get("input_tokens"),
            "output_tokens": metrics.get("output_tokens"),
            "wall_seconds": metrics.get("elapsed_seconds"),
            "tool_errors": details.get("tool_errors"),
            "max_identical_actions": details.get("max_identical_actions"),
            "missing_output": not (output is not None and output.is_file()),
            "offline_reward": offline_reward,
            "offline_reward_matches": offline_reward == (row.get("rewards") or {}).get("reward"),
            "source": "mini_swe_v2_plain_20261208",
        }
    return conditions


def load_gepa(run_dir: Path, test: list[str]) -> dict:
    locked = read(run_dir / "seed_42/A/search/locked_selection.json", {})
    conditions = {}
    for dose in ("0", "half", "full"):
        path = run_dir / "seed_42/A/held_out" / f"{locked.get(dose, '')}.json"
        scores = read(path, {})
        conditions[dose] = {
            task: {
                "passed": scores.get(task, {}).get("reward") == 1,
                "reward": scores.get(task, {}).get("reward"),
                "modification_accuracy": scores.get(task, {}).get("modification_accuracy"),
                "regression_accuracy": scores.get(task, {}).get("regression_accuracy"),
                "steps": scores.get(task, {}).get("steps"),
                "input_tokens": scores.get(task, {}).get("input_tokens"),
                "output_tokens": scores.get(task, {}).get("output_tokens"),
                "wall_seconds": scores.get(task, {}).get("wall_seconds"),
                "tool_errors": None,
                "max_identical_actions": None,
                "missing_output": scores.get(task, {}).get("delivery") == "missing",
                "source": f"gepa_{run_dir.name}",
            }
            for task in test
        }
    return conditions


def load_skillopt(run_dir: Path, test: list[str]) -> dict:
    locked = read(run_dir / "seed_42/train/locked_selection.json", {})
    conditions = {}
    for dose in ("0", "half", "full"):
        path = run_dir / "seed_42/held_out" / f"{locked.get(dose, '')}.json"
        scores = read(path, {})
        conditions[dose] = {
            task: {
                "passed": scores.get(task, {}).get("reward") == 1,
                "reward": scores.get(task, {}).get("reward"),
                "modification_accuracy": scores.get(task, {}).get("modification_accuracy"),
                "regression_accuracy": scores.get(task, {}).get("regression_accuracy"),
                "steps": scores.get(task, {}).get("steps"),
                "input_tokens": scores.get(task, {}).get("input_tokens"),
                "output_tokens": scores.get(task, {}).get("output_tokens"),
                "wall_seconds": scores.get(task, {}).get("wall_seconds"),
                "tool_errors": None,
                "max_identical_actions": None,
                "missing_output": scores.get(task, {}).get("delivery") == "missing",
                "source": f"skillopt_{run_dir.name}",
            }
            for task in test
        }
    return conditions


def attach_skillopt_tool_metrics(conditions: dict, csv_path: Path, preset: str) -> None:
    rows = list(csv.DictReader(csv_path.open()))
    for dose in ("0", "half", "full"):
        selected = [
            row for row in rows
            if row["run"] == preset and row["stage"] == "held_out"
            and dose in row["doses"].split(",")
        ]
        if not selected and dose in ("half", "full"):
            selected = [
                row for row in rows
                if row["run"] == preset and row["stage"] == "held_out"
                and ("half" in row["doses"].split(",") or "full" in row["doses"].split(","))
            ]
        for row in selected:
            target = conditions.get(dose, {}).get(row["task"])
            if target:
                target["tool_errors"] = float(row["tool_errors"]) if row["tool_errors"] else None
                target["max_identical_actions"] = (
                    int(row["max_identical_actions"]) if row["max_identical_actions"] else None
                )


def paired_pass(base: dict, treatment: dict, clusters: dict, n_bootstrap=10000, seed=42) -> dict:
    tasks = sorted(base)
    wins = sum(treatment[t]["passed"] and not base[t]["passed"] for t in tasks)
    losses = sum(base[t]["passed"] and not treatment[t]["passed"] for t in tasks)
    delta = 100 * (sum(treatment[t]["passed"] for t in tasks) - sum(base[t]["passed"] for t in tasks)) / len(tasks)
    discordant = wins + losses
    p_value = 1.0
    if discordant:
        k = min(wins, losses)
        p_value = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(k + 1)) / 2**discordant)

    by_cluster = defaultdict(list)
    for task in tasks:
        by_cluster[clusters[task]].append(task)
    cluster_keys = sorted(by_cluster)
    import random

    rng = random.Random(seed)
    draws = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(cluster_keys) for _ in cluster_keys]
        sample_tasks = [task for cluster in sample for task in by_cluster[cluster]]
        if not sample_tasks:
            continue
        value = 100 * sum(
            treatment[t]["passed"] - base[t]["passed"] for t in sample_tasks
        ) / len(sample_tasks)
        draws.append(value)
    draws.sort()
    ci = [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]] if draws else None
    return {
        "task_delta_pp": {
            t: 100 * (treatment[t]["passed"] - base[t]["passed"]) for t in tasks
        },
        "wins": wins,
        "losses": losses,
        "ties": len(tasks) - wins - losses,
        "delta_pp": delta,
        "cluster_ci_pp": ci,
        "mcnemar_exact_p": p_value,
        "dispatched": len(tasks),
    }


def summarize(records: dict) -> dict:
    def avg(key):
        values = [r[key] for r in records.values() if isinstance(r.get(key), (int, float))]
        return mean(values) if values else None

    return {
        "n": len(records),
        "passes": sum(r["passed"] for r in records.values()),
        "pass_rate": sum(r["passed"] for r in records.values()) / len(records),
        "mean_modification_accuracy": avg("modification_accuracy"),
        "mean_regression_accuracy": avg("regression_accuracy"),
        "mean_steps": avg("steps"),
        "mean_input_tokens": avg("input_tokens"),
        "mean_output_tokens": avg("output_tokens"),
        "mean_wall_seconds": avg("wall_seconds"),
        "mean_tool_errors": avg("tool_errors"),
        "max_identical_actions": max(
            (r["max_identical_actions"] for r in records.values() if r.get("max_identical_actions") is not None),
            default=None,
        ),
        "missing_outputs": sum(bool(r.get("missing_output")) for r in records.values()),
    }


def summarize_excluding(records: dict, task: str) -> dict:
    return summarize({k: v for k, v in records.items() if k != task})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/skill-benefit-instructexcel-20261209.json")
    args = parser.parse_args()

    split = read(ROOT / "results/skillopt-instructexcel-qwen4b-featherless-20261209/split_manifest.json", {})
    test = split["test"]
    clusters = {task: split["tasks"][task]["cluster_id"] for task in test}
    csv_path = ROOT / "results/skillopt-instructexcel-20261209-analysis.csv"

    conditions = {}
    conditions["no_skill"] = load_baseline(
        ROOT / "results/instructexcel-workbook-atomic_mini_swe_v2_openai-qwen3.5-4b_202612081025",
        test,
        ROOT / "datasets/instructexcel-workbook-atomic",
    )

    for preset, directory in (
        ("weak", "results/gepa-instructexcel-qwen4b-featherless-20261208"),
        ("standard", "results/gepa-instructexcel-qwen4b-featherless-standard-20261208"),
        ("strong", "results/gepa-instructexcel-qwen4b-featherless-strong-20261208"),
    ):
        loaded = load_gepa(ROOT / directory, test)
        for dose in ("0", "half", "full"):
            conditions[f"gepa_{preset}_{dose}"] = loaded[dose]

    for preset, directory in (
        ("weak", "results/skillopt-instructexcel-qwen4b-featherless-20261209"),
        ("standard", "results/skillopt-instructexcel-qwen4b-featherless-standard-20261209"),
        ("strong", "results/skillopt-instructexcel-qwen4b-featherless-strong-20261209"),
    ):
        loaded = load_skillopt(ROOT / directory, test)
        for dose in ("0", "half", "full"):
            attach_skillopt_tool_metrics({dose: loaded[dose]}, csv_path, preset)
            conditions[f"skillopt_{preset}_{dose}"] = loaded[dose]

    summaries = {name: summarize(records) for name, records in conditions.items()}
    summaries_excluding = {
        name: summarize_excluding(records, "ie-00204") for name, records in conditions.items()
    }

    comparisons = {}
    for name, records in conditions.items():
        if name == "no_skill":
            continue
        comparisons[f"no_skill_vs_{name}"] = paired_pass(conditions["no_skill"], records, clusters)

    comparisons["skillopt_weak_0_vs_full"] = paired_pass(
        conditions["skillopt_weak_0"], conditions["skillopt_weak_full"], clusters
    )
    comparisons["skillopt_strong_0_vs_half"] = paired_pass(
        conditions["skillopt_strong_0"], conditions["skillopt_strong_half"], clusters
    )
    comparisons["skillopt_strong_0_vs_full"] = paired_pass(
        conditions["skillopt_strong_0"], conditions["skillopt_strong_full"], clusters
    )
    comparisons["gepa_strong_0_vs_half"] = paired_pass(
        conditions["gepa_strong_0"], conditions["gepa_strong_half"], clusters
    )
    comparisons["gepa_strong_0_vs_full"] = paired_pass(
        conditions["gepa_strong_0"], conditions["gepa_strong_full"], clusters
    )

    result = {
        "test_tasks": test,
        "clusters": clusters,
        "summaries": summaries,
        "summaries_excluding_ie_00204": summaries_excluding,
        "comparisons": comparisons,
        "per_task": conditions,
        "notes": {
            "no_skill": "mini_swe_v2 + mini_swe_plain, bash-only, step_limit=100, 28-task run; 12 held-out tasks extracted.",
            "gepa": "mini_swe + gepa_context, hand-written weak/standard/strong slots; held-out doses from locked selection.",
            "skillopt": "mini_swe + skillopt_context, Markdown skill in system prompt; held-out doses from locked selection.",
            "held_out": "Same 12 historical InstructExcel test tasks; unblinded_historical_subset.",
            "baseline_scoring": (
                f"Offline current-grader replay matched the archived verifier reward on "
                f"{sum(bool(r.get('offline_reward_matches')) for r in conditions['no_skill'].values())}"
                f"/{len(test)} held-out tasks."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    csv_output = args.output.with_suffix(".csv")
    with csv_output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "task", "passed", "modification_accuracy", "regression_accuracy",
                         "steps", "input_tokens", "output_tokens", "wall_seconds",
                         "tool_errors", "max_identical_actions", "missing_output"])
        for name, records in conditions.items():
            for task in test:
                row = records[task]
                writer.writerow([name, task, int(row["passed"]), row["modification_accuracy"],
                                 row["regression_accuracy"], row["steps"], row["input_tokens"],
                                 row["output_tokens"], row["wall_seconds"], row["tool_errors"],
                                 row["max_identical_actions"], int(bool(row["missing_output"]))])

    print(json.dumps({
        "summaries": summaries,
        "summaries_excluding_ie_00204": summaries_excluding,
        "comparisons": {
            key: {k: value[k] for k in ("wins", "losses", "ties", "delta_pp", "cluster_ci_pp", "mcnemar_exact_p")}
            for key, value in comparisons.items()
        },
        "json": str(args.output),
        "csv": str(csv_output),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
