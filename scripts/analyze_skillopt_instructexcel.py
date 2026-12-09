"""Trajectory-level analysis for SkillOpt InstructExcel runs.

Reads Harbor trial artifacts (native chat trajectory, ATIF trajectory, verifier
result, task status), the SkillOpt candidate pool, and held-out score files.
Emits a machine-readable JSON summary plus a per-trajectory CSV.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from agent_research.optimizations.skillopt_context.analysis import paired
from skillopt.types import EvalScore

ERROR_PATTERN = re.compile(r"\b[A-Za-z]+(?:Error|Exception)\b")


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def average(values):
    known = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return mean(known) if known else None


def share(rows, predicate):
    return (sum(bool(predicate(r)) for r in rows) / len(rows)) if rows else None


def mean_field(rows, key):
    return average([r.get(key) for r in rows])


def _native(trial):
    for path in sorted((trial / "agent").glob("*.trajectory.json")):
        data = read(path)
        if isinstance(data, dict) and isinstance(data.get("messages"), list):
            return data
    return {}


def _actions(atif, native):
    actions = []
    for step in atif.get("steps") or []:
        if step.get("source") != "agent":
            continue
        for call in step.get("tool_calls") or []:
            name = call.get("function_name")
            if not name and isinstance(call.get("function"), dict):
                name = call["function"].get("name")
            actions.append(name or "unknown")
    if not actions:
        for message in native.get("messages") or []:
            for call in message.get("tool_calls") or []:
                name = (call.get("function") or {}).get("name")
                actions.append(name or "unknown")
    return actions


def _action_signatures(atif, native):
    signatures = []
    for step in atif.get("steps") or []:
        if step.get("source") != "agent":
            continue
        for call in step.get("tool_calls") or []:
            name = call.get("function_name")
            if not name and isinstance(call.get("function"), dict):
                name = call["function"].get("name")
            signatures.append(json.dumps([name, call.get("arguments")], sort_keys=True, ensure_ascii=False))
    if not signatures:
        for message in native.get("messages") or []:
            for call in message.get("tool_calls") or []:
                name = (call.get("function") or {}).get("name")
                signatures.append(json.dumps([name, call.get("function", {}).get("arguments")], sort_keys=True))
    return signatures


def _longest_run(values):
    longest = current = 0
    previous = None
    for value in values:
        if value == previous:
            current += 1
        else:
            current = 1
            previous = value
        longest = max(longest, current)
    return longest


def trajectory_details(trial):
    native = _native(trial)
    atif = read(trial / "agent/trajectory.json", {}) or {}
    info = native.get("info") or {}
    execution = info.get("execution") or {}
    steps = [s for s in atif.get("steps") or [] if s.get("source") == "agent"]
    actions = _actions(atif, native)
    signatures = _action_signatures(atif, native)

    tool_errors = 0
    format_errors = 0
    interrupts = Counter()
    exceptions = Counter()
    for step in steps:
        for result in (step.get("observation") or {}).get("results") or []:
            extra = result.get("extra") or {}
            interrupt = extra.get("interrupt_type")
            if interrupt:
                interrupts[str(interrupt)] += 1
                if interrupt == "FormatError":
                    format_errors += 1
            returncode = extra.get("returncode")
            if returncode not in (None, 0):
                tool_errors += 1
                for name in ERROR_PATTERN.findall(str(result.get("content", ""))):
                    exceptions[name] += 1
    if not steps:
        for message in native.get("messages") or []:
            extra = message.get("extra") or {}
            if extra.get("interrupt_type") == "FormatError":
                format_errors += 1
            if message.get("role") == "tool" and extra.get("returncode") not in (None, 0):
                tool_errors += 1
                for name in ERROR_PATTERN.findall(str(message.get("content", ""))):
                    exceptions[name] += 1

    context = info.get("context_management") or {}
    exposure = (info.get("skillopt_context") or {}).get("exposure_log") or []
    model_stats = info.get("model_stats") or {}
    return {
        "rounds": len(steps) or None,
        "actions": actions,
        "tool_calls": execution.get("tool_calls", len(actions)),
        "tool_calls_by_name": execution.get("tool_calls_by_name") or dict(Counter(actions)),
        "max_identical_actions": _longest_run(signatures),
        "duplicate_action_rate": (
            1 - len(set(signatures)) / len(signatures) if signatures else None
        ),
        "command_timeouts": execution.get("command_timeouts"),
        "agent_elapsed_seconds": execution.get("agent_elapsed_seconds"),
        "tool_elapsed_seconds": execution.get("tool_elapsed_seconds"),
        "format_errors": format_errors,
        "tool_errors": tool_errors,
        "interrupts": dict(interrupts),
        "exceptions": dict(exceptions.most_common(6)),
        "exit_status": info.get("exit_status") or "",
        "submitted": "submit" in actions,
        "view_calls": actions.count("view_xlsx"),
        "bash_calls": actions.count("bash"),
        "compacted": bool(context.get("context_compaction")) if context else None,
        "truncated": bool(context.get("observation_truncation")) if context else None,
        "skill_exposed": (all(bool(row.get("exposed")) for row in exposure) if exposure else None),
        "skill_surviving_ratio": min((row.get("surviving_ratio", 0.0) for row in exposure), default=None),
        "model_calls": model_stats.get("api_calls"),
        "cost": model_stats.get("instance_cost"),
    }


def outcome(row):
    if row.get("status") != "completed":
        return "infrastructure_error"
    if row.get("missing_output"):
        return "missing_output"
    if row.get("invalid_output"):
        return "invalid_output"
    if row.get("model_failure"):
        return str(row["model_failure"])
    if row.get("reward") == 1:
        return "pass"
    if row.get("submitted") is False:
        return "not_submitted"
    modification = row.get("modification_accuracy")
    regression = row.get("regression_accuracy")
    if modification is None or regression is None:
        return "unscored_failure"
    if modification >= 0.999 and regression < 0.999:
        return "target_ok_preservation_lost"
    if modification <= 0:
        return "target_untouched"
    if modification < 0.999:
        return "partial_target"
    return "strict_style_mismatch"


def task_category(split, task):
    return ((split.get("tasks") or {}).get(task) or {}).get("category", "")


def trial_row(trial, task, batch, split):
    status = read(batch["batch"] / "tasks" / task / "status.json", {}) or {}
    verifier = read(trial / "verifier/result.json", {}) or {}
    result = read(trial / "result.json", {}) or {}
    details = trajectory_details(trial)
    rewards = status.get("rewards") or {}
    metrics = status.get("metrics") or {}
    row = {
        "run": batch["run"],
        "preset": batch["preset"],
        "stage": batch["stage"],
        "candidate_id": batch["candidate_id"],
        "candidate_sha256": batch["candidate_sha256"],
        "candidate_origin": batch["candidate_origin"],
        "doses": ",".join(batch["doses"]),
        "task": task,
        "category": task_category(split, task),
        "status": status.get("status", "unknown"),
        "reward": rewards.get("reward"),
        "modification_accuracy": rewards.get("modification_accuracy", verifier.get("modification_accuracy")),
        "regression_accuracy": rewards.get("regression_accuracy", verifier.get("regression_accuracy")),
        "missing_output": verifier.get("missing_output"),
        "invalid_output": verifier.get("invalid_output"),
        "model_failure": status.get("model_failure"),
        "input_tokens": metrics.get("input_tokens"),
        "output_tokens": metrics.get("output_tokens"),
        "wall_seconds": metrics.get("elapsed_seconds"),
        "error": status.get("error"),
        "trial_path": str(trial),
    }
    row.update(details)
    if row["reward"] is None:
        row["reward"] = (result.get("verifier_result") or {}).get("rewards", {}).get("reward")
    row["outcome"] = outcome(row)
    return row


def dose_labels(seed_dir, candidate_sha):
    locked = read(seed_dir / "train" / "locked_selection.json", {}) or {}
    return sorted([dose for dose, digest in locked.items() if digest == candidate_sha])


def iter_batches(run_dir, name, preset):
    audit = run_dir / "audit" / "baseline"
    if audit.is_dir():
        for digest_dir in sorted(audit.iterdir()):
            batch = digest_dir / "batch"
            if not batch.is_dir():
                continue
            candidate = read(digest_dir / "candidate.json", {}) or {}
            yield {
                "run": name,
                "preset": preset,
                "stage": "audit",
                "candidate_id": candidate.get("id", "unknown"),
                "candidate_sha256": candidate.get("sha256"),
                "candidate_origin": candidate.get("origin"),
                "doses": [],
                "batch": batch,
                "digest_dir": digest_dir,
            }
    for seed_dir in sorted(run_dir.glob("seed_*")):
        for stage in ("train", "validation", "held_out"):
            base = seed_dir / "trials" / stage
            if not base.is_dir():
                continue
            for digest_dir in sorted(base.iterdir()):
                batch = digest_dir / "batch"
                if not batch.is_dir():
                    continue
                candidate = read(digest_dir / "candidate.json", {}) or {}
                sha = candidate.get("sha256")
                yield {
                    "run": name,
                    "preset": preset,
                    "stage": stage,
                    "candidate_id": candidate.get("id", "unknown"),
                    "candidate_sha256": sha,
                    "candidate_origin": candidate.get("origin"),
                    "doses": dose_labels(seed_dir, sha) if stage == "held_out" else [],
                    "batch": batch,
                    "digest_dir": digest_dir,
                }


def collect_rows(run_dir, name, preset, split):
    rows = []
    for batch in iter_batches(run_dir, name, preset):
        tasks_dir = batch["batch"] / "tasks"
        if not tasks_dir.is_dir():
            continue
        for task_dir in sorted(tasks_dir.iterdir()):
            if not task_dir.is_dir() or not (task_dir / "status.json").is_file():
                continue
            for trial in sorted(task_dir.glob("jobs/*/*")):
                if trial.is_dir():
                    rows.append(trial_row(trial, task_dir.name, batch, split))
    return rows


def summarize(rows):
    return {
        "trajectories": len(rows),
        "pass_rate": share(rows, lambda r: r["reward"] == 1),
        "mean_modification_accuracy": mean_field(rows, "modification_accuracy"),
        "mean_regression_accuracy": mean_field(rows, "regression_accuracy"),
        "mean_rounds": mean_field(rows, "rounds"),
        "mean_tool_calls": mean_field(rows, "tool_calls"),
        "mean_max_identical_actions": mean_field(rows, "max_identical_actions"),
        "max_identical_actions": max(
            (r.get("max_identical_actions") or 0 for r in rows), default=None
        ),
        "repetition_loop_rate": share(rows, lambda r: (r.get("max_identical_actions") or 0) >= 5),
        "mean_duplicate_action_rate": mean_field(rows, "duplicate_action_rate"),
        "mean_format_errors": mean_field(rows, "format_errors"),
        "mean_tool_errors": mean_field(rows, "tool_errors"),
        "mean_input_tokens": mean_field(rows, "input_tokens"),
        "mean_output_tokens": mean_field(rows, "output_tokens"),
        "mean_wall_seconds": mean_field(rows, "wall_seconds"),
        "submitted_rate": share(rows, lambda r: r["submitted"]),
        "view_used_rate": share(rows, lambda r: (r["view_calls"] or 0) > 0),
        "mean_view_calls": mean_field(rows, "view_calls"),
        "mean_bash_calls": mean_field(rows, "bash_calls"),
        "compacted_rate": share(rows, lambda r: r["compacted"] is True),
        "truncated_rate": share(rows, lambda r: r["truncated"] is True),
        "skill_exposure_rate": share(rows, lambda r: r["skill_exposed"] is True),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
    }


def grouped(rows, key):
    buckets = defaultdict(list)
    for row in rows:
        buckets[key(row)].append(row)
    return {str(label): summarize(items) for label, items in buckets.items()}


def training_summary(seed_dir):
    pool = read(seed_dir / "train" / "candidate_pool.json", {}) or {}
    events = pool.get("events") or []
    rejected = read(seed_dir / "train" / "rejected_edits.json", []) or []
    checkpoints = seed_dir / "train" / "checkpoints"
    locked = read(seed_dir / "train" / "locked_selection.json", {}) or {}
    candidates = {}
    for name in ("dose_0", "dose_half", "dose_full"):
        record = read(checkpoints / f"{name}.json", {}) or {}
        markdown = record.get("markdown", "")
        candidates[name] = {
            "sha256": record.get("sha256"),
            "chars": len(markdown),
            "lines": len(markdown.splitlines()) if markdown else None,
            "locked_doses": sorted([dose for dose, digest in locked.items() if digest == record.get("sha256")]),
        }
    accepted = [e for e in events if e.get("status") == "accepted"]
    return {
        "events": len(events),
        "status_counts": dict(Counter(e.get("status", "unknown") for e in events)),
        "accepted": [
            {
                "event_id": e.get("event_id"),
                "kind": e.get("kind"),
                "epoch": e.get("epoch"),
                "step": e.get("step"),
                "parent_id": e.get("parent_id"),
                "child_id": (e.get("child") or {}).get("id"),
                "parent_val_score": e.get("parent_val_score"),
                "child_val_score": e.get("child_val_score"),
                "applied_patches": len(e.get("applied_patches") or []),
                "slow_guidance": e.get("slow_guidance"),
            }
            for e in accepted
        ],
        "slow_updates": [
            {
                "event_id": e.get("event_id"),
                "status": e.get("status"),
                "child_id": (e.get("child") or {}).get("id"),
                "parent_val_score": e.get("parent_val_score"),
                "child_val_score": e.get("child_val_score"),
                "slow_guidance": e.get("slow_guidance"),
            }
            for e in events
            if e.get("kind") == "slow_update"
        ],
        "rejected": [
            {
                "step_id": r.get("step_id"),
                "reason": r.get("reason"),
                "parent_score": r.get("parent_score"),
                "candidate_score": r.get("candidate_score"),
                "patches": len(r.get("patches") or []),
            }
            for r in rejected
        ],
        "checkpoints": candidates,
        "locked_selection": locked,
    }


def held_out_files(seed_dir, locked):
    results = {}
    for dose, digest in locked.items():
        path = seed_dir / "held_out" / f"{digest}.json"
        if path.is_file():
            results[dose] = {task: EvalScore(**score) for task, score in read(path).items()}
    return results


def optimizer_summary(calls):
    return {
        "calls": len(calls),
        "truncated_calls": sum(
            ((call.get("usage") or {}).get("completion_tokens") or 0) >= 4000 for call in calls
        ),
        "prompt_tokens": sum((call.get("usage") or {}).get("prompt_tokens") or 0 for call in calls),
        "completion_tokens": sum((call.get("usage") or {}).get("completion_tokens") or 0 for call in calls),
        "usage_cost_usd": sum((call.get("usage") or {}).get("cost") or 0.0 for call in calls),
        "models": sorted({call.get("model") for call in calls if call.get("model")}),
    }


def run_summary(name, run_dir):
    protocol = read(run_dir / "run_protocol.json", {}) or {}
    split = read(run_dir / "split_manifest.json", {}) or {}
    preset = protocol.get("seed_preset", "unknown")
    rows = collect_rows(run_dir, name, preset, split)
    seed_dir = next(iter(sorted(run_dir.glob("seed_*"))), None)
    locked = read(seed_dir / "train" / "locked_selection.json", {}) if seed_dir else {}
    held = held_out_files(seed_dir, locked) if seed_dir else {}
    clusters = {
        task: ((split.get("tasks") or {}).get(task) or {}).get("cluster_id")
        for task in held.get("0", {})
    }
    initial_markdown = (read(seed_dir / "train/checkpoints/dose_0.json", {}) or {}).get("markdown", "") if seed_dir else ""
    paired_reports = {}
    if "0" in held and "full" in held:
        paired_reports["full"] = paired(held["0"], held["full"], clusters)
    if "0" in held and "half" in held:
        paired_reports["half"] = paired(held["0"], held["half"], clusters)

    audit_rows = [r for r in rows if r["stage"] == "audit"]
    held_rows = [r for r in rows if r["stage"] == "held_out"]
    baseline_held = [r for r in held_rows if "0" in r["doses"].split(",")]
    final_held = [r for r in held_rows if "full" in r["doses"].split(",")]
    return {
        "directory": str(run_dir),
        "preset": preset,
        "dataset": protocol.get("dataset"),
        "engineering_smoke": protocol.get("engineering_smoke"),
        "initial_skill_chars": len(initial_markdown) or None,
        "split_counts": {key: len(split.get(key, [])) for key in ("train", "val", "val_active", "test")},
        "audit": summarize(audit_rows),
        "audit_report": read(run_dir / "audit.json", {}),
        "held_out": {
            "dose_0": summarize(baseline_held),
            "dose_full": summarize(final_held),
        },
        "paired": paired_reports,
        "by_stage_candidate": grouped(rows, lambda r: f"{r['stage']}|{r['candidate_id']}|{r['doses']}"),
        "by_category": {
            f"{doses}|{category}": summarize(items)
            for (doses, category), items in _category_buckets(held_rows).items()
        },
        "training": training_summary(seed_dir) if seed_dir else {},
        "trajectory_summary": summarize(rows),
        "costs": {
            "search": read(seed_dir / "train" / "search_cost.json", {}) if seed_dir else {},
            "optimizer_calls": read(seed_dir / "optimizer_cost.json", []) if seed_dir else [],
            "optimizer_summary": optimizer_summary(
                read(seed_dir / "optimizer_cost.json", []) if seed_dir else []
            ),
        },
        "rows": rows,
    }


def _category_buckets(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["doses"] or "unknown", row["category"])].append(row)
    return buckets


def cross_preset(runs):
    comparison = {}
    for name, summary in runs.items():
        comparison[name] = {
            "preset": summary["preset"],
            "initial_skill_chars": summary["initial_skill_chars"],
            "audit_pass_rate": summary["audit"]["pass_rate"],
            "held_out_dose_0_pass_rate": summary["held_out"]["dose_0"]["pass_rate"],
            "held_out_dose_full_pass_rate": summary["held_out"]["dose_full"]["pass_rate"],
            "held_out_delta_pp": (
                100 * (summary["held_out"]["dose_full"]["pass_rate"] - summary["held_out"]["dose_0"]["pass_rate"])
                if summary["held_out"]["dose_0"]["pass_rate"] is not None
                and summary["held_out"]["dose_full"]["pass_rate"] is not None
                else None
            ),
            "held_out_dose_0_mean_modification": summary["held_out"]["dose_0"]["mean_modification_accuracy"],
            "held_out_dose_full_mean_modification": summary["held_out"]["dose_full"]["mean_modification_accuracy"],
            "paired_full": summary["paired"].get("full", {}).get("delta_pp"),
            "accepted_events": summary["training"].get("status_counts", {}).get("accepted", 0),
            "events": summary["training"].get("events"),
            "final_skill_chars": (summary["training"].get("checkpoints", {}).get("dose_full", {}) or {}).get("chars"),
        }
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="NAME=DIRECTORY")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    named = {}
    for item in args.run:
        name, _, directory = item.partition("=")
        if not name or not directory:
            raise ValueError("Expected NAME=DIRECTORY")
        named[name] = Path(directory).expanduser().resolve()

    runs = {name: run_summary(name, directory) for name, directory in named.items()}
    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "runs": {name: {k: v for k, v in summary.items() if k != "rows"} for name, summary in runs.items()},
        "cross_preset": cross_preset(runs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    rows = [row for summary in runs.values() for row in summary["rows"]]
    csv_path = args.output.with_suffix(".csv")
    fields = [
        "run", "preset", "stage", "candidate_id", "doses", "task", "category",
        "status", "reward", "modification_accuracy", "regression_accuracy", "outcome",
        "rounds", "tool_calls", "view_calls", "bash_calls", "submitted",
        "max_identical_actions", "duplicate_action_rate",
        "format_errors", "tool_errors", "command_timeouts", "compacted", "truncated",
        "skill_exposed", "skill_surviving_ratio", "input_tokens", "output_tokens",
        "wall_seconds", "error", "trial_path",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})

    print(json.dumps({
        "runs": {name: result["runs"][name]["trajectory_summary"] for name in result["runs"]},
        "cross_preset": result["cross_preset"],
        "json": str(args.output),
        "csv": str(csv_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
