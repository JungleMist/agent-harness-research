"""Summarize CodeBuddy GEPA/SkillOpt context-optimization runs.

Reads only run artifacts under ROOT/METHOD/DATASET/SEED_PRESET directories produced by
scripts/run_gepa_experiment.py and scripts/run_skillopt_experiment.py. Emits a JSON
summary, per-cell CSV, per-task CSV and a Markdown report fragment.

Binary ``reward`` is the primary endpoint. Paired treatment effects compare dose_0
(control) with dose_full (locked/optimized candidate) on the held-out test split.
Intervals resample whole workbook clusters; binary significance uses an exact
two-sided McNemar test on discordant task pairs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import yaml

BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20261214
PRESETS = ("weak", "standard", "strong")
DATASETS = (
    "spreadsheetbench-v1-subset",
    "instructexcel-workbook-atomic-expanded",
    "instructexcel-derived-formulas",
)
REWARD_ONLY_DATASETS = {"spreadsheetbench-v1-subset", "instructexcel-derived-formulas"}
EFFICIENCY_KEYS = ("input_tokens", "output_tokens", "total_tokens", "rounds", "model_calls", "tool_calls")


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def read_yaml(path, default=None):
    try:
        return yaml.safe_load(Path(path).read_text()) or default
    except (OSError, ValueError, yaml.YAMLError):
        return default


def first(*values):
    for value in values:
        if value is not None:
            return value
    return None


def numeric(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value


def average(values):
    known = [numeric(v) for v in values if numeric(v) is not None]
    return mean(known) if known else None


def share(rows, predicate):
    return (sum(bool(predicate(row)) for row in rows) / len(rows)) if rows else None


def cluster_bootstrap_ci(values, clusters, *, n=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    grouped = defaultdict(list)
    for task, value in values.items():
        grouped[clusters.get(task, task)].append(value)
    if len(grouped) < 2 or not values:
        return None
    rng = Random(seed)
    groups = [(sum(items), len(items)) for items in grouped.values()]
    draws = []
    for _ in range(n):
        chosen = rng.choices(groups, k=len(groups))
        draws.append(sum(total for total, _ in chosen) / sum(size for _, size in chosen))
    draws.sort()
    return [draws[round((n - 1) * 0.025)], draws[round((n - 1) * 0.975)]]


def mcnemar_exact(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def sign_test_p(positive, negative):
    n = positive + negative
    if n == 0:
        return 1.0
    k = min(positive, negative)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def bootstrap_p(values, *, n=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Two-sided percentile p-value against a zero difference."""
    if not values:
        return None
    rng = Random(seed)
    items = list(values.values())
    means = [mean(rng.choices(items, k=len(items))) for _ in range(n)]
    nonpos = sum(value <= 0 for value in means)
    nonneg = sum(value >= 0 for value in means)
    return min(1.0, 2 * min(nonpos, nonneg) / n)


def exact_verdict(value):
    if value is None:
        return "unknown"
    if value in (1, 1.0):
        return "pass"
    if value in (0, 0.0):
        return "fail"
    return "partial" if value > 0 else "fail"


def load_trials(trials_base: Path):
    """Index held-out trial summaries by (candidate_sha256, task)."""
    indexed = {}
    if not trials_base.is_dir():
        return indexed
    for digest_dir in sorted(trials_base.iterdir()):
        batch = digest_dir / "batch"
        if not batch.is_dir():
            continue
        candidate = read(digest_dir / "candidate.json", {}) or read(batch / "candidate.json", {}) or {}
        sha = candidate.get("sha256")
        if not sha:
            continue
        summary = read(batch / "summary.json", {}) or {}
        rows = summary.get("tasks") or []
        if not rows:
            rows = []
            for status_path in sorted((batch / "tasks").glob("*/status.json")):
                row = read(status_path, {}) or {}
                row.setdefault("task", status_path.parent.name)
                rows.append(row)
        for row in rows:
            task = row.get("task")
            if not task:
                continue
            metrics = dict(row.get("metrics") or {})
            trial_dirs = [p for p in (batch / "tasks" / task).glob("jobs/*/*") if p.is_dir()]
            trial_dir = trial_dirs[0] if trial_dirs else None
            reward_extra = {}
            if trial_dir is not None:
                agent_metrics = read(trial_dir / "agent/metrics.json")
                if isinstance(agent_metrics, dict):
                    for key, value in agent_metrics.items():
                        if metrics.get(key) is None and value is not None:
                            metrics[key] = value
                reward_extra = read(trial_dir / "verifier/reward.json", {}) or {}
                if not isinstance(reward_extra, dict):
                    reward_extra = {}
            indexed[(sha, task)] = {
                "row": row,
                "metrics": metrics,
                "reward_extra": reward_extra,
                "trial_dir": str(trial_dir) if trial_dir else None,
            }
    return indexed


def protocol_details(cell_dir: Path, method: str):
    protocol = read(cell_dir / "run_protocol.json", {}) or {}
    split = read(cell_dir / "split_manifest.json", {}) or {}
    snapshot_dir = cell_dir / "config_snapshot"
    if method == "gepa":
        agent_snapshot = read_yaml(snapshot_dir / "A.yaml", {}) or {}
        model_snapshot = read_yaml(snapshot_dir / "subject.yaml", {}) or {}
        optimizer_snapshot = read_yaml(snapshot_dir / "reflector.yaml", {}) or {}
    else:
        agent_snapshot = read_yaml(snapshot_dir / "agent.yaml", {}) or {}
        model_snapshot = read_yaml(snapshot_dir / "subject.yaml", {}) or {}
        optimizer_snapshot = read_yaml(snapshot_dir / "optimizer.yaml", {}) or {}
    agent_cfg = agent_snapshot.get("agent") or {}
    return {
        "protocol": protocol,
        "split": split,
        "agent": agent_cfg,
        "model": (model_snapshot.get("model") or {}),
        "optimizer": (optimizer_snapshot.get("model") or {}),
    }


def load_scores(scores_dir: Path):
    scores = {}
    if scores_dir.is_dir():
        for path in sorted(scores_dir.glob("*.json")):
            data = read(path, {})
            if isinstance(data, dict):
                scores[path.stem] = data
    return scores


def task_value(score: dict, trials: dict, sha: str, task: str, reward_only: bool, dataset_key: str):
    trial = trials.get((sha, task), {})
    row = trial.get("row", {}) or {}
    metrics = trial.get("metrics", {}) or {}
    reward_extra = trial.get("reward_extra", {}) or {}
    rewards = row.get("rewards") or {}
    status = score.get("status", row.get("status", "unknown"))
    reward = first(score.get("reward"), rewards.get("reward"))
    modification = first(score.get("modification_accuracy"), rewards.get("modification_accuracy"),
                         reward_extra.get("modification_accuracy"))
    regression = first(score.get("regression_accuracy"), rewards.get("regression_accuracy"),
                       reward_extra.get("regression_accuracy"))
    soft = first(reward_extra.get("soft_restriction"), rewards.get("soft_restriction"))
    hard = first(reward_extra.get("hard_restriction"), rewards.get("hard_restriction"), reward)
    if not reward_only and dataset_key in REWARD_ONLY_DATASETS:
        reward_only = True
    if score.get("reward_only") is not None:
        reward_only = bool(score.get("reward_only"))
    input_tokens = first(score.get("input_tokens"), metrics.get("input_tokens"))
    output_tokens = first(score.get("output_tokens"), metrics.get("output_tokens"))
    total_tokens = (
        input_tokens + output_tokens
        if numeric(input_tokens) is not None and numeric(output_tokens) is not None
        else metrics.get("total_tokens")
    )
    scored = status == "completed" and reward is not None and (
        reward_only or (modification is not None and regression is not None)
    )
    return {
        "task": task,
        "status": status,
        "scored": bool(scored),
        "reward": reward,
        "reward_only": reward_only,
        "modification_accuracy": modification,
        "regression_accuracy": regression,
        "soft_restriction": soft,
        "hard_restriction": hard,
        "delivery": first(score.get("delivery"), "unknown"),
        "exit_status": first(score.get("exit_status"), row.get("model_failure"), ""),
        "outcome_category": first(score.get("outcome_category"), ""),
        "model_failure": row.get("model_failure"),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "rounds": first(metrics.get("rounds"), score.get("steps")),
        "model_calls": metrics.get("model_calls"),
        "tool_calls": metrics.get("tool_calls"),
        "tool_calls_by_name": metrics.get("tool_calls_by_name") or {},
        "agent_seconds": metrics.get("agent_elapsed_seconds"),
        "wall_seconds": first(metrics.get("elapsed_seconds"), score.get("wall_seconds")),
        "exception": row.get("exception_info"),
    }


def paired_analysis(control: dict, treatment: dict, tasks: list[str], clusters: dict, *, metric=None):
    """Binary reward paired report on scored tasks."""
    if metric is None:
        pairs = [t for t in tasks if control[t]["scored"] and treatment[t]["scored"]]
        values = {t: float(treatment[t]["reward"]) - float(control[t]["reward"]) for t in pairs}
    else:
        pairs = [
            t for t in tasks
            if numeric(control[t].get(metric)) is not None and numeric(treatment[t].get(metric)) is not None
        ]
        values = {t: float(treatment[t][metric]) - float(control[t][metric]) for t in pairs}
    if not values:
        return build_empty_pair(len(pairs))
    if metric is None:
        wins = sum(value > 0 for value in values.values())
        losses = sum(value < 0 for value in values.values())
        ties = sum(value == 0 for value in values.values())
        result = {
            "pairs": len(values),
            "control_mean": average(control[t]["reward"] for t in values),
            "treatment_mean": average(treatment[t]["reward"] for t in values),
            "delta": 100 * average(values.values()),
            "cluster_ci_95": (
                [100 * value for value in cluster_bootstrap_ci(values, clusters)]
                if cluster_bootstrap_ci(values, clusters) is not None else None
            ),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "mcnemar_p": mcnemar_exact(wins, losses),
            "task_deltas": values,
        }
        return result
    scale = 100 if metric in {"modification_accuracy", "regression_accuracy", "soft_restriction"} else 1
    ci = cluster_bootstrap_ci(values, clusters)
    positive = sum(value > 0 for value in values.values())
    negative = sum(value < 0 for value in values.values())
    return {
        "pairs": len(values),
        "control_mean": average(control[t][metric] for t in values),
        "treatment_mean": average(treatment[t][metric] for t in values),
        "delta": scale * average(values.values()),
        "cluster_ci_95": [scale * value for value in ci] if ci is not None else None,
        "positive": positive,
        "negative": negative,
        "ties": len(values) - positive - negative,
        "sign_test_p": sign_test_p(positive, negative),
        "task_deltas": values,
    }


def build_empty_pair(pairs):
    return {
        "pairs": pairs, "control_mean": None, "treatment_mean": None, "delta": None,
        "cluster_ci_95": None, "wins": 0, "losses": 0, "ties": 0, "mcnemar_p": None,
        "task_deltas": {},
    }


def efficiency_analysis(control: dict, treatment: dict, tasks: list[str], clusters: dict):
    report = {}
    paired_tasks = [t for t in tasks if control[t]["scored"] and treatment[t]["scored"]]
    for key in EFFICIENCY_KEYS:
        values = {}
        for task in paired_tasks:
            left, right = numeric(control[task].get(key)), numeric(treatment[task].get(key))
            if left is not None and right is not None:
                values[task] = right - left
        ci = cluster_bootstrap_ci(values, clusters)
        control_mean = average(control[t].get(key) for t in values)
        treatment_mean = average(treatment[t].get(key) for t in values)
        report[key] = {
            "pairs": len(values),
            "control_mean": control_mean,
            "treatment_mean": treatment_mean,
            "delta": average(values.values()) if values else None,
            "pct_change": (
                100 * average(values.values()) / control_mean
                if values and control_mean not in (None, 0) else None
            ),
            "cluster_ci_95": ci,
            "bootstrap_p": bootstrap_p(values),
        }
    return report


def tool_breakdown(control: dict, treatment: dict, tasks: list[str]):
    result = {}
    for label, rows in (("control", control), ("treatment", treatment)):
        counts = Counter()
        for task in tasks:
            if rows[task]["scored"]:
                counts.update(rows[task].get("tool_calls_by_name") or {})
        result[label] = dict(counts)
    return result


def dose_values(locked: dict, scores: dict, trials: dict, split: dict, dataset_key: str):
    tasks = list(split.get("test") or [])
    if not tasks:
        tasks = sorted({task for data in scores.values() for task in data})
    by_dose = {}
    for dose in ("0", "half", "full"):
        sha = locked.get(dose)
        if not sha:
            by_dose[dose] = {}
            continue
        score_map = scores.get(sha, {}) or {}
        by_dose[dose] = {
            task: task_value(score_map.get(task, {}) or {}, trials, sha, task,
                             dataset_key in REWARD_ONLY_DATASETS, dataset_key)
            for task in tasks
        }
    return tasks, by_dose


def optimizer_summary(calls):
    calls = calls if isinstance(calls, list) else []
    def usage(call):
        return call.get("usage") or {}
    prompt = sum(numeric(usage(c).get("prompt_tokens")) or 0 for c in calls)
    completion = sum(numeric(usage(c).get("completion_tokens")) or 0 for c in calls)
    reasoning = sum(
        numeric((usage(c).get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
        for c in calls
    )
    cost = sum(numeric(usage(c).get("cost")) or 0 for c in calls)
    return {
        "calls": len(calls),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "cost_usd": cost,
        "errors": sum(1 for c in calls if c.get("error")),
        "finish_reasons": dict(Counter(c.get("stop_reason") for c in calls)),
    }


def search_diagnostics(cell_dir: Path, method: str, protocol: dict):
    if method == "gepa":
        arm = cell_dir / "seed_42" / "A"
        search = arm / "search"
        state = read(search / "search_state.json", {}) or {}
        rounds = state.get("rounds") or []
        status_counts = Counter(row.get("status", "unknown") for row in rounds)
        locked_candidate = read(search / "locked_candidate.json", {}) or {}
        locked_selection = read(search / "locked_selection.json", {}) or {}
        checkpoints = search / "checkpoints"
        dose0 = read(checkpoints / "dose_0.json", {}) or {}
        dose_full = read(checkpoints / "dose_full.json", {}) or {}
        initial_slots = dose0.get("slots") or {}
        final_slots = (locked_candidate.get("slots") or dose_full.get("slots") or {})
        if not final_slots and locked_candidate.get("sha256"):
            final_slots = initial_slots
        changed = sorted(k for k in initial_slots if final_slots.get(k) != initial_slots.get(k))
        reflection = read(arm / "reflection_cost.json", []) or []
        cost = read(search / "search_cost.json", {}) or {}
        candidates = read(search / "candidate_pool.json", {}) or {}
        return {
            "method": "gepa",
            "rounds": len(rounds),
            "status_counts": dict(status_counts),
            "round_statuses": [r.get("status") for r in rounds],
            "accepted": sum(1 for r in rounds if r.get("status") == "accepted"),
            "candidate_count": len(candidates.get("accepted") or []) if isinstance(candidates, dict) else None,
            "locked_selection": locked_selection,
            "changed_slots": changed,
            "initial_slot_chars": {k: len(v) for k, v in initial_slots.items()},
            "final_slot_chars": {k: len(v) for k, v in final_slots.items()},
            "final_candidate_sha": locked_candidate.get("sha256") or locked_selection.get("full"),
            "optimizer": optimizer_summary(reflection),
            "task_evaluations": cost.get("task_evaluations"),
            "task_usage": cost.get("task_usage"),
            "known_cost_usd": cost.get("known_cost_usd"),
            "cost_coverage": cost.get("cost_coverage"),
        }
    seed_dir = cell_dir / "seed_42"
    train = seed_dir / "train"
    state = read(train / "training_state.json", {}) or {}
    events = state.get("events") or []
    status_counts = Counter(event.get("status", "unknown") for event in events)
    checkpoints = train / "checkpoints"
    dose0 = read(checkpoints / "dose_0.json", {}) or {}
    dose_full = read(checkpoints / "dose_full.json", {}) or {}
    locked_candidate = read(train / "locked_candidate.json", {}) or {}
    locked_selection = read(train / "locked_selection.json", {}) or {}
    optimizer = read(seed_dir / "optimizer_cost.json", []) or []
    cost = read(train / "search_cost.json", {}) or {}
    changed = sorted(k for k in ("markdown",) if dose_full.get(k) != dose0.get(k))
    return {
        "method": "skillopt",
        "rounds": len(events),
        "status_counts": dict(status_counts),
        "round_statuses": [e.get("status") for e in events],
        "accepted": sum(1 for e in events if e.get("status") == "accepted"),
        "candidate_count": len(state.get("accepted") or []),
        "locked_selection": locked_selection,
        "changed_slots": changed,
        "initial_slot_chars": {"skill_markdown": len(dose0.get("markdown") or "")},
        "final_slot_chars": {"skill_markdown": len(dose_full.get("markdown") or "")},
        "initial_skill_chars": len(dose0.get("markdown") or ""),
        "final_skill_chars": len(dose_full.get("markdown") or ""),
        "final_candidate_sha": locked_candidate.get("sha256") or locked_selection.get("full"),
        "optimizer": optimizer_summary(optimizer),
        "task_evaluations": cost.get("task_evaluations"),
        "task_usage": cost.get("task_usage"),
        "known_cost_usd": cost.get("known_cost_usd"),
        "cost_coverage": cost.get("cost_coverage"),
        "events": events,
    }


def load_cell(cell_dir: Path, method: str, dataset_key: str, preset: str):
    details = protocol_details(cell_dir, method)
    split = details["split"]
    clusters = {
        task: (meta or {}).get("cluster_id", task)
        for task, meta in (split.get("tasks") or {}).items()
    }
    if method == "gepa":
        base = cell_dir / "seed_42" / "A"
        locked = read(base / "search/locked_selection.json", {}) or {}
        scores_dir, trials_dir = base / "held_out", base / "trials/held_out"
    else:
        base = cell_dir / "seed_42"
        locked = read(base / "train/locked_selection.json", {}) or {}
        scores_dir, trials_dir = base / "held_out", base / "trials/held_out"
    scores = load_scores(scores_dir)
    trials = load_trials(trials_dir)
    tasks, by_dose = dose_values(locked, scores, trials, split, dataset_key)
    control, treatment, half = by_dose.get("0", {}), by_dose.get("full", {}), by_dose.get("half", {})
    paired = paired_analysis(control, treatment, tasks, clusters) if control and treatment else build_empty_pair(0)
    half_paired = paired_analysis(control, half, tasks, clusters) if control and half else None
    secondary = {
        key: paired_analysis(control, treatment, tasks, clusters, metric=key)
        for key in ("modification_accuracy", "regression_accuracy", "soft_restriction")
        if any(control.get(t, {}).get(key) is not None or treatment.get(t, {}).get(key) is not None for t in tasks)
    }
    efficiency = efficiency_analysis(control, treatment, tasks, clusters) if control and treatment else {}
    delivery = {
        arm: dict(Counter(rows[task].get("delivery") for task in tasks if rows.get(task)))
        for arm, rows in (("control", control), ("treatment", treatment))
    }
    outcomes = {
        arm: dict(Counter(rows[task].get("outcome_category") or "unknown" for task in tasks if rows.get(task)))
        for arm, rows in (("control", control), ("treatment", treatment))
    }
    audit_raw = read(cell_dir / "audit.json", {}) or {}
    audit = audit_raw.get("A", audit_raw) if method == "gepa" else audit_raw
    baseline = audit.get("training_baseline") or []
    audit_summary = {
        "admitted": audit.get("admitted"),
        "measurable_tasks": audit.get("measurable_tasks"),
        "baseline_tasks": len(baseline),
        "baseline_pass": sum(1 for row in baseline if row.get("reward") == 1),
        "baseline_rewards": [row.get("reward") for row in baseline],
    }
    diagnostics = search_diagnostics(cell_dir, method, details["protocol"])
    bounds = None
    if control and treatment:
        low, high = [], []
        for task in tasks:
            left = control.get(task, {})
            right = treatment.get(task, {})
            left_ok, right_ok = bool(left.get("scored")), bool(right.get("scored"))
            if left_ok and right_ok:
                diff = float(right["reward"]) - float(left["reward"])
                low.append(diff)
                high.append(diff)
            elif left_ok:
                low.append(0.0 - float(left["reward"]))
                high.append(1.0 - float(left["reward"]))
            elif right_ok:
                low.append(float(right["reward"]) - 1.0)
                high.append(float(right["reward"]))
            else:
                low.append(-1.0)
                high.append(1.0)
        bounds = {"tasks": len(tasks), "min_delta_pp": 100 * mean(low) if low else None,
                  "max_delta_pp": 100 * mean(high) if high else None}
    per_task = []
    for task in tasks:
        row = {
            "dataset": dataset_key, "method": method, "preset": preset, "task": task,
            "category": (split.get("tasks") or {}).get(task, {}).get("category"),
            "cluster": clusters.get(task),
        }
        for dose in ("0", "half", "full"):
            values = by_dose.get(dose, {}).get(task) or {}
            for key in ("scored", "reward", "soft_restriction", "modification_accuracy",
                        "regression_accuracy", "delivery", "exit_status", "outcome_category",
                        "input_tokens", "output_tokens", "total_tokens", "rounds", "model_calls",
                        "tool_calls", "wall_seconds"):
                row[f"{dose}_{key}"] = values.get(key)
            row[f"{dose}_tool_calls_by_name"] = json.dumps(values.get("tool_calls_by_name") or {}, sort_keys=True)
        per_task.append(row)
    return {
        "root": str(cell_dir), "method": method, "dataset": dataset_key, "preset": preset,
        "protocol": details["protocol"], "agent": details["agent"],
        "model": details["model"], "optimizer": details["optimizer"],
        "split_counts": {key: len(split.get(key) or []) for key in ("train", "val", "val_active", "test")},
        "locked_selection": locked,
        "paired": paired,
        "paired_half": half_paired,
        "missing_bounds": bounds,
        "secondary": secondary,
        "efficiency": efficiency,
        "delivery": delivery,
        "outcomes": outcomes,
        "tool_breakdown": tool_breakdown(control, treatment, tasks) if control and treatment else None,
        "audit": audit_summary,
        "search": diagnostics,
        "tasks": per_task,
        "control": control,
        "treatment": treatment,
        "half": half,
    }


def pooled_analysis(cells):
    """Seed-task paired observations pooled over presets, plus seed mean per task."""
    clusters = {}
    task_meta = {}
    values_binary = {}
    values_soft = {}
    values_tokens = {}
    per_task = defaultdict(list)
    seed_deltas = {}
    for cell in cells:
        clusters.update({
            row["task"]: row.get("cluster") or row["task"] for row in cell["tasks"]
        })
        for row in cell["tasks"]:
            task_meta.setdefault(row["task"], row)
        seed_deltas[cell["preset"]] = cell["paired"].get("delta")
        for task, delta in (cell["paired"].get("task_deltas") or {}).items():
            values_binary[(task, cell["preset"])] = delta
            per_task[task].append(delta)
        for task, delta in (cell["secondary"].get("soft_restriction", {}).get("task_deltas") or {}).items():
            values_soft[(task, cell["preset"])] = delta
        control, treatment = cell.get("control") or {}, cell.get("treatment") or {}
        for task in control:
            if control[task]["scored"] and treatment[task]["scored"]:
                left = [
                    numeric(control[task].get(key)) for key in ("input_tokens", "output_tokens")
                ]
                right = [
                    numeric(treatment[task].get(key)) for key in ("input_tokens", "output_tokens")
                ]
                if all(value is not None for value in left + right):
                    values_tokens[(task, cell["preset"])] = sum(right) - sum(left)
    if not values_binary:
        return None
    task_seed_clusters = {f"{task}|{preset}": clusters.get(task, task) for task, preset in values_binary}
    mean_values = {task: mean(deltas) for task, deltas in per_task.items() if deltas}
    ci = cluster_bootstrap_ci(values_binary, task_seed_clusters)
    mean_ci = cluster_bootstrap_ci(mean_values, clusters)
    wins = sum(value > 0 for value in values_binary.values())
    losses = sum(value < 0 for value in values_binary.values())
    ties = sum(value == 0 for value in values_binary.values())
    token_ci = cluster_bootstrap_ci(values_tokens, task_seed_clusters) if values_tokens else None
    soft_values = {task: mean(v for (t, p), v in values_soft.items() if t == task)
                   for task in {t for t, _ in values_soft}}
    soft_ci = cluster_bootstrap_ci(soft_values, clusters) if soft_values else None
    return {
        "seed_task_pairs": len(values_binary),
        "tasks": len(per_task),
        "delta_pp": 100 * average(values_binary.values()),
        "cluster_ci_95": [100 * value for value in ci] if ci else None,
        "task_mean_delta_pp": 100 * average(mean_values.values()),
        "task_mean_cluster_ci_95": [100 * value for value in mean_ci] if mean_ci else None,
        "wins": wins, "losses": losses, "ties": ties,
        "mcnemar_p": mcnemar_exact(wins, losses),
        "seed_deltas_pp": seed_deltas,
        "seeds_positive": sum(1 for value in seed_deltas.values() if value is not None and value > 0),
        "soft_restriction_delta_pp": 100 * average(soft_values.values()) if soft_values else None,
        "soft_restriction_cluster_ci_95": [100 * value for value in soft_ci] if soft_ci else None,
        "tokens_delta_mean": average(values_tokens.values()) if values_tokens else None,
        "tokens_delta_cluster_ci_95": token_ci,
    }


def aggregate_cell(cell):
    def summary_arm(arm):
        rows = cell.get(arm) or {}
        scored = [rows[t] for t in rows if rows[t]["scored"]]
        return {
            "tasks": len(rows),
            "scored": len(scored),
            "pass_rate": share(scored, lambda r: r["reward"] == 1),
            "mean_reward": average(r["reward"] for r in scored),
            "mean_modification_accuracy": average(r.get("modification_accuracy") for r in scored),
            "mean_regression_accuracy": average(r.get("regression_accuracy") for r in scored),
            "mean_soft_restriction": average(r.get("soft_restriction") for r in scored),
            "mean_input_tokens": average(r.get("input_tokens") for r in scored),
            "mean_output_tokens": average(r.get("output_tokens") for r in scored),
            "mean_total_tokens": average(r.get("total_tokens") for r in scored),
            "total_input_tokens": sum(r.get("input_tokens") or 0 for r in scored),
            "total_output_tokens": sum(r.get("output_tokens") or 0 for r in scored),
            "mean_rounds": average(r.get("rounds") for r in scored),
            "mean_tool_calls": average(r.get("tool_calls") for r in scored),
            "mean_wall_seconds": average(r.get("wall_seconds") for r in scored),
            "delivery": dict(Counter(r.get("delivery") for r in rows.values())),
            "outcomes": dict(Counter(r.get("outcome_category") or "unknown" for r in rows.values())),
        }
    return {
        "control": summary_arm("control"),
        "treatment": summary_arm("treatment"),
        "paired": {k: v for k, v in cell["paired"].items() if k != "task_deltas"},
        "missing_bounds": cell.get("missing_bounds"),
        "paired_half": (
            {k: v for k, v in cell["paired_half"].items() if k != "task_deltas"}
            if cell.get("paired_half") else None
        ),
        "secondary": {
            name: {k: v for k, v in report.items() if k != "task_deltas"}
            for name, report in cell.get("secondary", {}).items()
        },
        "efficiency": cell.get("efficiency"),
        "audit": cell.get("audit"),
        "search": {k: v for k, v in cell["search"].items() if k != "events"},
        "tool_breakdown": cell.get("tool_breakdown"),
    }


def scan_infrastructure_errors(root: Path):
    grouped = Counter()
    examples = {}
    for summary_path in sorted(root.glob("**/batch/summary.json")):
        data = read(summary_path, {}) or {}
        parts = summary_path.relative_to(root).parts
        if len(parts) < 4:
            continue
        method, dataset, preset = parts[0], parts[1], parts[2]
        stage = "audit"
        for candidate_stage in ("held_out", "validation", "train", "baseline"):
            if candidate_stage in parts:
                stage = "audit" if candidate_stage == "baseline" else candidate_stage
                break
        for task in data.get("tasks") or []:
            if task.get("status") == "completed" and task.get("rewards") is not None:
                continue
            exception = task.get("exception_info") or {}
            message = str(exception.get("exception_message") or task.get("error") or task.get("status") or "")
            if "Invalid CodeBuddy stream JSON" in message:
                reason = "CodeBuddy CLI stdout 非 JSON 行（gbk 编码提示）"
            elif "Missing terminal CodeBuddy tool hook" in message:
                reason = "缺失 CodeBuddy 工具结果钩子"
            elif "Broken pipe" in message:
                reason = "Broken pipe"
            else:
                reason = message.splitlines()[0][:120] if message else "unknown"
            key = (method, dataset, preset, stage, reason)
            grouped[key] += 1
            examples.setdefault(key, task.get("task"))
    return [
        {"method": method, "dataset": dataset, "preset": preset, "stage": stage,
         "count": count, "reason": reason, "example_task": examples[(method, dataset, preset, stage, reason)]}
        for (method, dataset, preset, stage, reason), count in sorted(grouped.items())
    ]


def fmt(value, digits=2, percent=False):
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = f"{value:.{digits}f}"
        return f"{text}pp" if percent else text
    return str(value)


def make_markdown(results):
    lines = []
    lines.append("# CodeBuddy 上下文优化实验：指标汇总与分析报告\n")
    lines.append("本报告由 `scripts/analyze_codebuddy_context_optimization.py` 自动汇总实际运行产物。"
                 "主指标为留出集二值 `reward`（严格通过），逐题配对比较 dose_0 对照与 dose_full 锁定候选；"
                 "区间为按工作簿簇重采样的 95% paired bootstrap 区间，二值显著性为精确双侧 McNemar 检验。"
                 "效率指标同时报告逐任务 token 消耗、平均轮次与实际工具调用。\n")
    if results["cells"]:
        lines.append("## 实验条件与运行范围\n")
        lines.append("| 数据集 | 训练/验证/测试题数 | 任务模型 | 优化模型 | 每任务预算 | 种子 |")
        lines.append("|---|---:|---|---|---|---|")
        seen = set()
        for cell in results["cells"]:
            if cell["dataset"] in seen:
                continue
            seen.add(cell["dataset"])
            cfg = cell["protocol"].get("configuration") or {}
            agent = cell.get("agent") or {}
            subject = cell.get("model") or {}
            optimizer = cell.get("optimizer") or {}
            budgets = (
                f"step={agent.get('step_limit')}, "
                f"wall={agent.get('wall_time_limit_seconds')}s, "
                f"cmd={agent.get('command_timeout_seconds')}s"
            )
            lines.append(
                f"| {cell['dataset']} | {cell['split_counts'].get('train')}/"
                f"{cell['split_counts'].get('val')}/{cell['split_counts'].get('test')} | "
                f"{subject.get('name') or cfg.get('model_config')} | "
                f"{optimizer.get('name') or cfg.get('reflector', {}).get('model_config') or cfg.get('optimizer', {}).get('model_config')} | "
                f"{budgets} | weak / standard / strong |"
            )
        lines.append("")
        first_cfg = next((c["protocol"].get("configuration") or {} for c in results["cells"]), {})
        lines.append(
            "实验配置：`configs/experiments/{gepa,skillopt}_codebuddy_*.yaml`"
            f"（实际路径记录于各 cell `run_protocol.json`；示例模型档案 `{first_cfg.get('model_config')}`）；"
            "GEPA 仅运行 A 组（`timing_b_config: null`），B 组时机交互不在本轮范围；"
            "GEPA 搜索最多 2 候选 / 10 次任务评估（另加初始验证 2 题），SkillOpt 2 epoch × 1 step、"
            "训练批 4、反思小批 2 / 12 次任务评估预算；每任务 20 次模型调用、1200 秒墙钟，"
            "审计各 2 题；所有 cell 保留 `context_management`（含 observation truncation）与 `ssb-tools`。"
            "测试面板为冻结切分清单中的 8/8/6 题（按工作簿簇分层），同一数据集的所有方法/种子共用。"
            "v1 与 derived-formulas 为 reward-only 评分，v1 额外报告 verifier 的 `soft_restriction` 连续分；"
            "主显著性基于二值 reward。\n"
        )
    if results.get("infrastructure_errors"):
        lines.append("## 基础设施错误与失败记录\n")
        lines.append("| 方法 | 数据集 | 种子 | 阶段 | 题数 | 示例任务 | 原因 |")
        lines.append("|---|---|---|---|---:|---|---|")
        for error in results["infrastructure_errors"]:
            lines.append(
                f"| {error['method']} | {error['dataset']} | {error['preset']} | {error['stage']} | "
                f"{error['count']} | {error['example_task']} | {error['reason']} |"
            )
        lines.append("")
    for dataset in DATASETS:
        dataset_cells = [
            c for method in ("gepa", "skillopt") for c in results["cells"]
            if c["dataset"] == dataset and c["method"] == method
        ]
        if not dataset_cells:
            continue
        lines.append(f"## {dataset}\n")
        lines.append("| 方法 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 配对 tokens c→t | 配对轮次 c→t | 配对工具 c→t |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|")
        for cell in dataset_cells:
            agg = aggregate_cell(cell)
            p = agg["paired"]
            c0, c1 = agg["control"], agg["treatment"]
            eff = agg.get("efficiency") or {}
            def pair_means(key, digits):
                entry = eff.get(key) or {}
                return fmt(entry.get("control_mean"), digits), fmt(entry.get("treatment_mean"), digits)
            tok0, tok1 = pair_means("total_tokens", 0)
            r0, r1 = pair_means("rounds", 1)
            tc0, tc1 = pair_means("tool_calls", 1)
            lines.append(
                "| {method} | {preset} | {audit}/{audit_n} | {tasks} | {sc0}/{sc1} | {pairs} | {c0:.1%} | {c1:.1%} | {delta} | {ci} | {w}/{l}/{t} | {pval} | {tok0}→{tok1} | {r0}→{r1} | {tc0}→{tc1} |".format(
                    method=cell["method"], preset=cell["preset"],
                    audit=cell["audit"]["baseline_pass"], audit_n=cell["audit"]["baseline_tasks"],
                    tasks=c0["tasks"], sc0=c0["scored"], sc1=c1["scored"], pairs=p.get("pairs"),
                    c0=p.get("control_mean") or 0, c1=p.get("treatment_mean") or 0,
                    delta=fmt(p.get("delta"), 2, True),
                    ci="[" + ", ".join(fmt(v, 1) for v in p["cluster_ci_95"]) + "]" if p.get("cluster_ci_95") else "–",
                    w=p.get("wins", 0), l=p.get("losses", 0), t=p.get("ties", 0),
                    pval=fmt(p.get("mcnemar_p"), 3 if p.get("mcnemar_p") is not None else 2),
                    tok0=tok0, tok1=tok1, r0=r0, r1=r1, tc0=tc0, tc1=tc1,
                )
            )
        for method in ("gepa", "skillopt"):
            pooled = results["pooled"].get(f"{dataset}|{method}")
            if pooled:
                lines.append(
                    f"\n**{method} 跨种子汇总**：{pooled['tasks']} 题、{pooled['seed_task_pairs']} 个种子-题配对，"
                    f"Δ = {fmt(pooled['delta_pp'], 2, True)}（簇 bootstrap 95% CI "
                    f"{'['+', '.join(fmt(v,1) for v in pooled['cluster_ci_95'])+']' if pooled['cluster_ci_95'] else '–'}，"
                    f"McNemar p={fmt(pooled['mcnemar_p'], 3)}）；种子效应范围 "
                    f"{fmt(min(v for v in pooled['seed_deltas_pp'].values() if v is not None), 2, True)} 至 "
                    f"{fmt(max(v for v in pooled['seed_deltas_pp'].values() if v is not None), 2, True)}；"
                    f"token 配对均值差 {fmt(pooled.get('tokens_delta_mean'), 0)}。"
                )
        lines.append("\n**搜索/训练诊断**\n")
        lines.append("| 方法 | 种子 | 轮次/事件 | 状态分布 | 接受/候选 | 优化器调用 | 优化器 tokens (in/out) | 初始/最终文本字符 | 锁定候选 | 文本已变 |")
        lines.append("|---|---|---:|---|---:|---:|---:|---|---|---|")
        for cell in dataset_cells:
            search = cell["search"]
            opt = search.get("optimizer") or {}
            init_chars = sum((search.get("initial_slot_chars") or {}).values())
            final_chars = sum((search.get("final_slot_chars") or {}).values())
            lines.append(
                "| {method} | {preset} | {rounds} | {status} | {acc}/{cand} | {calls} | {pin}/{pout} | {ich}/{fch} | {sha} | {changed} |".format(
                    method=cell["method"], preset=cell["preset"], rounds=search.get("rounds"),
                    status=json.dumps(search.get("status_counts"), ensure_ascii=False),
                    acc=search.get("accepted"), cand=search.get("candidate_count") or "–",
                    calls=opt.get("calls"), pin=opt.get("prompt_tokens"), pout=opt.get("completion_tokens"),
                    ich=init_chars, fch=final_chars,
                    sha=(search.get("final_candidate_sha") or "–")[:12],
                    changed="yes" if search.get("changed_slots") else "no",
                )
            )
        secondary_names = sorted({
            name for cell in dataset_cells for name in cell.get("secondary", {})
        })
        if secondary_names:
            lines.append("\n**连续指标（对照 → 优化，百分点）**\n")
            lines.append("| 方法 | 种子 | 指标 | 对照 | 优化 | Δ (pp) | 95% CI | 正/负/平 | 符号检验 p |")
            lines.append("|---|---|---|---:|---:|---:|---|---:|---:|")
            for cell in dataset_cells:
                for name in secondary_names:
                    report = (cell.get("secondary") or {}).get(name)
                    if not report or report.get("pairs", 0) == 0:
                        continue
                    ci = report.get("cluster_ci_95")
                    lines.append(
                        f"| {cell['method']} | {cell['preset']} | {name} | "
                        f"{fmt(report.get('control_mean'), 3)} | {fmt(report.get('treatment_mean'), 3)} | "
                        f"{fmt(report.get('delta'), 2)} | "
                        f"{'['+', '.join(fmt(v,2) for v in ci)+']' if ci else '–'} | "
                        f"{report.get('positive')}/{report.get('negative')}/{report.get('ties')} | "
                        f"{fmt(report.get('sign_test_p'), 3)} |"
                    )
        lines.append("\n**效率配对差（优化 − 对照；区间为簇 bootstrap 95% CI）**\n")
        lines.append("| 方法 | 种子 | 总 tokens Δ [CI] p | 轮次 Δ [CI] p | 工具调用 Δ [CI] p |")
        lines.append("|---|---|---|---|---|")
        for cell in dataset_cells:
            eff = cell.get("efficiency") or {}
            def eff_text(key):
                row = eff.get(key) or {}
                ci = row.get("cluster_ci_95")
                return (
                    f"{fmt(row.get('delta'), 1)} "
                    f"{'['+', '.join(fmt(v,1) for v in ci)+']' if ci else '–'} "
                    f"p={fmt(row.get('bootstrap_p'), 3)}"
                )
            lines.append(
                f"| {cell['method']} | {cell['preset']} | {eff_text('total_tokens')} | "
                f"{eff_text('rounds')} | {eff_text('tool_calls')} |"
            )
        lines.append("\n**工具调用分布（实际执行）**\n")
        lines.append("| 方法 | 种子 | 对照 | 优化 |")
        lines.append("|---|---|---|---|")
        for cell in dataset_cells:
            tb = cell.get("tool_breakdown") or {}
            lines.append(
                f"| {cell['method']} | {cell['preset']} | "
                f"`{json.dumps(tb.get('control', {}), ensure_ascii=False, sort_keys=True)}` | "
                f"`{json.dumps(tb.get('treatment', {}), ensure_ascii=False, sort_keys=True)}` |"
            )
        lines.append("\n**缺失评分敏感性与基础设施错误**\n")
        lines.append("| 方法 | 种子 | 对照/优化已评分 | 缺失评分的效应界 (pp) | 对照交付 | 优化交付 | 对照结果类别 | 优化结果类别 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for cell in dataset_cells:
            delivery = cell.get("delivery") or {}
            outcomes = cell.get("outcomes") or {}
            bounds = cell.get("missing_bounds") or {}
            coverage = f"{cell['audit'].get('measurable_tasks', '–')} / –"
            scored_control = sum(1 for r in cell["tasks"] if r.get("0_scored"))
            scored_treatment = sum(1 for r in cell["tasks"] if r.get("full_scored"))
            lines.append(
                f"| {cell['method']} | {cell['preset']} | {scored_control}/{scored_treatment} | "
                f"{fmt(bounds.get('min_delta_pp'), 1)} 至 {fmt(bounds.get('max_delta_pp'), 1)} | "
                f"`{json.dumps(delivery.get('control', {}), ensure_ascii=False, sort_keys=True)}` | "
                f"`{json.dumps(delivery.get('treatment', {}), ensure_ascii=False, sort_keys=True)}` | "
                f"`{json.dumps(outcomes.get('control', {}), ensure_ascii=False, sort_keys=True)}` | "
                f"`{json.dumps(outcomes.get('treatment', {}), ensure_ascii=False, sort_keys=True)}` |"
            )
        lines.append("\n**逐任务指标（对照 → 优化）**\n")
        lines.append("| 方法 | 种子 | 任务 | 类别 | 通过 0→full | soft 0→full | 输入 tokens 0→full | 输出 tokens 0→full | 总 tokens 0→full | 轮次 0→full | 工具调用 0→full |")
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for cell in dataset_cells:
            for row in cell["tasks"]:
                soft0, soft1 = row.get("0_soft_restriction"), row.get("full_soft_restriction")
                lines.append(
                    f"| {cell['method']} | {cell['preset']} | {row['task']} | {row.get('category') or ''} | "
                    f"{fmt(row.get('0_reward'), 0)}→{fmt(row.get('full_reward'), 0)} | "
                    f"{fmt(soft0, 2)}→{fmt(soft1, 2)} | "
                    f"{fmt(row.get('0_input_tokens'), 0)}→{fmt(row.get('full_input_tokens'), 0)} | "
                    f"{fmt(row.get('0_output_tokens'), 0)}→{fmt(row.get('full_output_tokens'), 0)} | "
                    f"{fmt(row.get('0_total_tokens'), 0)}→{fmt(row.get('full_total_tokens'), 0)} | "
                    f"{fmt(row.get('0_rounds'), 1)}→{fmt(row.get('full_rounds'), 1)} | "
                    f"{fmt(row.get('0_tool_calls'), 1)}→{fmt(row.get('full_tool_calls'), 1)} |"
                )
        lines.append("")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(root: Path, output: Path):
    cells = []
    for method in ("gepa", "skillopt"):
        for dataset in DATASETS:
            for preset in PRESETS:
                cell_dir = root / method / dataset / preset
                if not (cell_dir / "run_protocol.json").is_file():
                    continue
                cells.append(load_cell(cell_dir, method, dataset, preset))
    results = {
        "root": str(root),
        "cells": cells,
        "pooled": {},
        "infrastructure_errors": scan_infrastructure_errors(root),
        "summary": [{
            "method": c["method"], "dataset": c["dataset"], "preset": c["preset"],
            **aggregate_cell(c),
        } for c in cells],
    }
    for method in ("gepa", "skillopt"):
        for dataset in DATASETS:
            group = [c for c in cells if c["method"] == method and c["dataset"] == dataset]
            if group:
                results["pooled"][f"{dataset}|{method}"] = pooled_analysis(group)
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    summary_rows = []
    for item in results["summary"]:
        p = item["paired"]
        eff = item.get("efficiency") or {}
        summary_rows.append({
            "method": item["method"], "dataset": item["dataset"], "preset": item["preset"],
            "audit_admitted": item["audit"].get("admitted"),
            "audit_pass": item["audit"].get("baseline_pass"),
            "audit_tasks": item["audit"].get("baseline_tasks"),
            "test_tasks": item["control"]["tasks"],
            "scored_control": item["control"]["scored"],
            "scored_treatment": item["treatment"]["scored"],
            "pass_rate_control": item["control"]["pass_rate"],
            "pass_rate_treatment": item["treatment"]["pass_rate"],
            "delta_pp": p.get("delta"),
            "ci_lo_pp": (p.get("cluster_ci_95") or [None, None])[0],
            "ci_hi_pp": (p.get("cluster_ci_95") or [None, None])[1],
            "wins": p.get("wins"), "losses": p.get("losses"), "ties": p.get("ties"),
            "mcnemar_p": p.get("mcnemar_p"),
            "control_mean_total_tokens": item["control"]["mean_total_tokens"],
            "treatment_mean_total_tokens": item["treatment"]["mean_total_tokens"],
            "tokens_delta": (eff.get("total_tokens") or {}).get("delta"),
            "control_mean_rounds": item["control"]["mean_rounds"],
            "treatment_mean_rounds": item["treatment"]["mean_rounds"],
            "rounds_delta": (eff.get("rounds") or {}).get("delta"),
            "control_mean_tool_calls": item["control"]["mean_tool_calls"],
            "treatment_mean_tool_calls": item["treatment"]["mean_tool_calls"],
            "tool_calls_delta": (eff.get("tool_calls") or {}).get("delta"),
            "optimizer_calls": item["search"]["optimizer"]["calls"],
            "optimizer_prompt_tokens": item["search"]["optimizer"]["prompt_tokens"],
            "optimizer_completion_tokens": item["search"]["optimizer"]["completion_tokens"],
            "accepted_events": item["search"]["accepted"],
            "rounds_events": item["search"]["rounds"],
            "final_candidate_changed": bool(item["search"].get("changed_slots")),
        })
    write_csv(output / "cells_summary.csv", summary_rows)
    per_task_rows = []
    for cell in cells:
        per_task_rows.extend(cell["tasks"])
    write_csv(output / "per_task.csv", per_task_rows)
    (output / "report.md").write_text(make_markdown(results))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.expanduser().resolve(), args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
