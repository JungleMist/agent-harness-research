"""Summarize online RSI runs: paired treatment effects, task trajectories and the RSI trajectory.

Reads run directories written by scripts/run_rsi_experiment.py (online mechanism) using only their
files: no model, Docker or dataset access. Binary ``reward`` stays the primary metric;
``modification_accuracy``, ``regression_accuracy`` and their per-task mean are reported alongside for
cells whose binary reward sits at the floor. Every interval is a paired bootstrap and each report
states scoring coverage, missing-value handling and exclusions.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import tomllib

from rsi.atif import tool_errors
from rsi.store import read_json

STREAMS = ("control", "rsi")
CONTINUOUS = ("modification_accuracy", "regression_accuracy")
METRICS = ("reward", *CONTINUOUS, "continuous_mean")
OUTCOMES = ("passed", "submitted_failed", "limits_exceeded", "time_exceeded", "repeated_format_error",
            "unscored", "infrastructure_error")
CONTEXT_ERROR = re.compile(
    r"maximum context length|context[_ ]length[_ ]exceeded|ContextWindowExceededError|"
    r"context window(?: is)? (?:too long|exceeded)|prompt is too long", re.I)
USAGE_KEYS = ("input_tokens", "output_tokens", "model_calls", "tool_calls", "command_timeouts",
              "agent_elapsed_seconds", "elapsed_seconds")
BOOTSTRAP = 10_000
SEED = 20261212
STOPWORDS = {"should", "before", "after", "always", "verify", "checking", "instead", "rather", "because",
             "without", "within", "ensure", "using", "used", "when", "which", "where", "these", "those",
             "required", "require", "expected", "confirm", "expectation", "produce", "produces"}


# --- Reading one run ------------------------------------------------------------------------------

def read_text(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


def category(task, dataset):
    declared = dataset / task / "task.toml"
    if declared.is_file():
        value = tomllib.loads(read_text(declared)).get("metadata", {}).get("category")
        if value:
            return value
    return task.rsplit("-", 2)[0].replace("_", " ").title()


def family(task):
    """Tasks derived from one workbook family; intervals are also resampled at this level."""
    return task.rsplit("-", 1)[0] if task.count("-") >= 2 else task


def verifier_details(task_dir):
    """The verifier's own failure description for one task, when the trial wrote one."""
    files = sorted(task_dir.glob("jobs/*/*/verifier/result.json"))
    if len(files) != 1:
        return {}
    try:
        data = read_json(files[0])
    except ValueError:
        return {}
    return {key: data.get(key) for key in ("error_message", "missing_output", "invalid_output", "comparison")
            if key in data}


def task_row(folder, row):
    """One dispatch row plus what its trial directory records (exit status, usage, tool errors, verifier)."""
    item = {key: row.get(key) for key in ("task", "status", "rewards", "model_failure", "exception_info",
                                          "metrics")}
    task_dir = folder / "tasks" / row["task"]
    item.update(verifier_details(task_dir))
    # Native chat trajectories are named <harness-format>.trajectory.json
    # (mini-swe-agent.trajectory.json, codebuddy.trajectory.json, ...).
    native = sorted(task_dir.glob("jobs/*/*/agent/*.trajectory.json"))
    logs = [*task_dir.glob("run.log")]
    if len(native) == 1:
        info = read_json(native[0]).get("info") or {}
        item["exit_status"] = info.get("exit_status")
        item["submitted"] = bool((info.get("submission") or "").strip()) or info.get("exit_status") == "Submitted"
        item["commands"] = []
        atif = native[0].with_name("trajectory.json")
        if atif.is_file():
            try:
                data = read_json(atif)
            except ValueError:
                data = {}
            errors = list(tool_errors(data, str(atif))) if data else []
            item["tool_errors"] = dict(Counter(error["kind"] for error in errors))
            item["tool_error_signatures"] = sorted({(error["diagnostic"].strip().splitlines() or ["?"])[-1][:160]
                                                    for error in errors})
            item["commands"] = [json.dumps(call.get("arguments"), ensure_ascii=False)
                                for step in data.get("steps", []) for call in step.get("tool_calls") or []]
        logs.append(native[0])
    item["context_errors"] = sum(CONTEXT_ERROR.search(read_text(path)) is not None for path in logs)
    protocol = task_dir / "run_protocol.json"
    item["rsi_state"] = read_json(protocol).get("rsi_state") if protocol.is_file() else None
    return item


def outcome(row):
    if row["status"] != "completed":
        return "infrastructure_error"
    if row.get("model_failure") == "RepeatedFormatError":
        return "repeated_format_error"
    rewards = row.get("rewards") or {}
    if rewards.get("reward") == 1:
        return "passed"
    if row.get("model_failure") == "AgentTimeoutError" or row.get("exit_status") == "TimeExceeded":
        return "time_exceeded"
    if row.get("exit_status") == "LimitsExceeded":
        return "limits_exceeded"
    return "unscored" if "reward" not in rewards else "submitted_failed"


def value(row, metric):
    """Metric of one completed row; None when the verifier did not produce it."""
    rewards = row.get("rewards") or {}
    if metric == "continuous_mean":
        return (statistics.mean(rewards[name] for name in CONTINUOUS)
                if all(name in rewards for name in CONTINUOUS) else None)
    return rewards.get(metric)


def tokens(usage, counter, prefix=""):
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens"):
            if isinstance(usage.get(key), int):
                counter[prefix + key] += usage[key]
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
            counter[prefix + "reasoning_tokens"] += details["reasoning_tokens"]


def load_evolution(folder):
    if not (folder / "evolution_status.json").is_file():
        return None
    status = read_json(folder / "evolution_status.json")
    record = {"status": status.get("status"), "l1_status": status.get("l1_status"),
              "l2_status": status.get("l2_status"), "state_sha256": sha(folder / "state.json")}
    l1 = folder / "l1"
    calls, elapsed = [], 0.0
    candidate_logs = sorted(l1.glob("l1_candidates/*/observations.json"))
    if not candidate_logs and (l1 / "observations.json").is_file():
        candidate_logs = [l1 / "observations.json"]  # single trajectory: no self-consistency
    for path in candidate_logs:
        calls.extend(read_json(path).get("calls") or [])
    judge = l1 / "l1_candidates/judge.json"
    judge_tokens, judge_calls = Counter(), []
    if judge.is_file():
        judge_calls = read_json(judge).get("calls") or []
    decision = read_json(l1 / "l1_decision.json") if (l1 / "l1_decision.json").is_file() else {}
    lessons_record = read_json(l1 / "lessons.json") if (l1 / "lessons.json").is_file() else {}
    counter = Counter()
    for call in calls:
        tokens(call.get("usage"), counter)
        elapsed += call.get("elapsed_seconds") or 0
    for call in judge_calls:
        tokens(call.get("usage"), judge_tokens)
    lessons = (lessons_record.get("pack") or {}).get("lessons") or []
    record.update(l1={"status": decision.get("status") or lessons_record.get("status"),
                      "candidates": decision.get("candidates"),
                      "groups": decision.get("groups"), "selected_id": decision.get("selected_id"),
                      "selection": decision.get("selection"), "calls": len(calls),
                      "call_statuses": dict(Counter(call.get("status") for call in calls)), "lessons": lessons,
                      "elapsed_seconds": round(elapsed, 1)},
                  l1_tokens=dict(counter), l1_judge_tokens=dict(judge_tokens))
    l2 = folder / "l2/l2_decision.json"
    if l2.is_file():
        decision = read_json(l2)
        counter, coach_elapsed, attempts = Counter(), 0.0, []
        for candidate in decision.get("candidates", []):
            coach_elapsed += candidate.get("elapsed_seconds") or 0
            metrics = candidate.get("metrics") or {}
            for key, name in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                              ("reasoning_tokens", "reasoning_tokens")):
                if isinstance(metrics.get(key), int):
                    counter[name] += metrics[key]
            reminders = metrics.get("format_reminders")
            attempts.append({"id": candidate.get("id"), "status": candidate.get("status"),
                             "reason": candidate.get("reason"), "elapsed_seconds": candidate.get("elapsed_seconds"),
                             "tokens": metrics.get("total_tokens"), "reasoning_tokens": metrics.get("reasoning_tokens"),
                             "responses": metrics.get("recorded_responses"),
                             "length_responses": metrics.get("length_responses"),
                             "format_reminders": len(reminders) if isinstance(reminders, list) else reminders})
        judge_tokens = Counter()
        for call in (decision.get("judge") or {}).get("calls") or []:
            tokens(call.get("usage"), judge_tokens)
        record.update(l2={"status": decision.get("status"), "selected_id": decision.get("selected_id"),
                          "effective_n": decision.get("effective_n"), "attempts": attempts,
                          "judge_status": (decision.get("judge") or {}).get("status"),
                          "judge_reason": (decision.get("judge") or {}).get("reason"),
                          "elapsed_seconds": round(coach_elapsed, 1), "tokens": dict(counter),
                          "judge_tokens": dict(judge_tokens)})
    if (folder / "state.json").is_file():
        state = read_json(folder / "state.json")
        record["state"] = {"round": (state.get("metadata") or {}).get("round"),
                           "lessons": [{"id": f"L1-{i:02}", **lesson}
                                       for i, lesson in enumerate(state["lessons"], 1)],
                           "blocks": state["blocks"]}
    return record


def load_run(run):
    run = Path(run).resolve()
    protocol = read_json(run / "run_protocol.json")
    dataset = Path(protocol["source_dataset"])
    batches = []
    for entry in protocol["batches"]:
        folder = run / "batches" / f"{entry['batch']:04d}"
        streams = {}
        for stream in STREAMS:
            source = folder / f"{stream}_result.json"
            if not source.is_file() and (folder / stream / "summary.json").is_file():
                source = folder / stream / "summary.json"
            if source.is_file():
                streams[stream] = [task_row(folder / stream, row) for row in read_json(source).get("tasks") or []]
        batches.append({"index": entry["batch"], "task_ids": entry["task_ids"], "stream_order": entry["stream_order"],
                        "streams": streams, "evolution": load_evolution(folder / "evolution")})
    configs = sorted(run.glob("batches/*/control/batch_config.json"))
    first = read_json(configs[0]) if configs else {}
    return {"run": run, "protocol_sha256": sha(run / "run_protocol.json"), "status": protocol["status"],
            "error": protocol.get("error"), "resumptions": len(protocol.get("resumptions") or []),
            "task_model": first.get("model"), "composition": first.get("composition"),
            "config_sources": first.get("config_sources"),
            "subject_budgets": {key: first.get(key) for key in ("steps", "wall_time", "command_timeout", "workers")},
            "rsi_model": protocol.get("rsi_model"), "experiment_config": protocol["experiment_config"],
            "source_dataset": dataset, "task_order": protocol["task_order"],
            "batch_plan": protocol.get("batch_plan")
            or [entry["task_ids"] for entry in protocol.get("batches", [])],
            "excluded_from_pairing": protocol["excluded_from_pairing"], "batches": batches}


# --- Paired statistics ----------------------------------------------------------------------------

def pairs(control, rsi, metric, *, zero_fill):
    """(task, control, rsi) for tasks both streams completed.

    ``zero_fill`` scores a verifier metric that a stream did not produce (no accepted submission) as
    zero for both streams; otherwise the task leaves the comparison.
    """
    left = {row["task"]: row for row in control if row["status"] == "completed"}
    right = {row["task"]: row for row in rsi if row["status"] == "completed"}
    result = []
    for task in sorted(left.keys() & right.keys()):
        a, b = value(left[task], metric), value(right[task], metric)
        if a is None or b is None:
            if not zero_fill:
                continue
            a, b = a or 0.0, b or 0.0
        result.append((task, a, b))
    return result


def mean_interval(deltas, *, by_family=False, seed=SEED):
    """Percentile bootstrap of the mean task difference over ``deltas`` = (task, difference) pairs.

    Tasks are resampled individually, or by workbook family when ``by_family`` is set.
    """
    if not deltas:
        return None
    rng = random.Random(seed)
    groups = defaultdict(list)
    for task, delta in deltas:
        groups[family(task) if by_family else task].append(delta)
    units = [(sum(group), len(group)) for group in groups.values()]
    means = []
    for _ in range(BOOTSTRAP):
        picked = rng.choices(units, k=len(units))
        means.append(sum(total for total, _ in picked) / sum(size for _, size in picked))
    means.sort()
    return [round(means[int(0.025 * BOOTSTRAP)], 4), round(means[int(0.975 * BOOTSTRAP) - 1], 4)]


def sign_test(discordant):
    """Exact two-sided sign test on the pairs where exactly one stream passed."""
    n = sum(discordant.values())
    if not n:
        return 1.0
    low = min(discordant.values())
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n)


def paired_effect(control, rsi):
    effect = {"stream_tasks": [len(control), len(rsi)],
              "paired_tasks": len(pairs(control, rsi, "reward", zero_fill=False))}
    for metric in METRICS:
        for zero_fill in (False, True):
            rows = pairs(control, rsi, metric, zero_fill=zero_fill)
            deltas = [(task, b - a) for task, a, b in rows]
            item = {"n": len(rows)}
            if rows:
                item.update(control_mean=round(statistics.mean(a for _, a, _ in rows), 4),
                            rsi_mean=round(statistics.mean(b for _, _, b in rows), 4),
                            delta=round(statistics.mean(d for _, d in deltas), 4),
                            ci95_task=mean_interval(deltas),
                            ci95_family=mean_interval(deltas, by_family=True),
                            wins=sum(d > 0 for _, d in deltas), losses=sum(d < 0 for _, d in deltas),
                            ties=sum(d == 0 for _, d in deltas))
            effect[metric + ("_zero_filled" if zero_fill else "")] = item
    binary = pairs(control, rsi, "reward", zero_fill=False)
    discordant = {"control_only_pass": sum(a == 1 and b == 0 for _, a, b in binary),
                  "rsi_only_pass": sum(a == 0 and b == 1 for _, a, b in binary)}
    discordant["p"] = round(sign_test(discordant), 4)
    effect["discordant"] = discordant
    return effect


# --- Stream summary -------------------------------------------------------------------------------

def has_output(row):
    """Output workbook existed: the verifier reported it present and produced all continuous metrics."""
    return (row.get("missing_output") is False
            and all(value(row, metric) is not None for metric in CONTINUOUS))


def delivery_stats(pairs):
    """pairs: (task, control_has_output, rsi_has_output); paired delivery-rate difference."""
    if not pairs:
        return {"n": 0}
    deltas = [(task, float(ro) - float(co)) for task, co, ro in pairs]
    rsi_only = sum(ro and not co for _, co, ro in pairs)
    control_only = sum(co and not ro for _, co, ro in pairs)
    return {"n": len(pairs),
            "control_rate": round(sum(co for _, co, _ in pairs) / len(pairs), 4),
            "rsi_rate": round(sum(ro for _, _, ro in pairs) / len(pairs), 4),
            "delta": round(sum(delta for _, delta in deltas) / len(pairs), 4),
            "ci95_task": mean_interval(deltas), "ci95_family": mean_interval(deltas, by_family=True),
            "rsi_only": rsi_only, "control_only": control_only,
            "p": round(sign_test({"rsi_only": rsi_only, "control_only": control_only}), 4)}


def delivery_breakdown(batches, categories, dose_of_batch):
    """Delivery rate overall, by task category and by applied successful evolutions."""
    pairs = []
    for batch in batches:
        left = {row["task"]: row for row in batch["streams"].get("control", []) if row["status"] == "completed"}
        right = {row["task"]: row for row in batch["streams"].get("rsi", []) if row["status"] == "completed"}
        for task in sorted(left.keys() & right.keys()):
            pairs.append((task, batch["index"], has_output(left[task]), has_output(right[task])))
    overall = delivery_stats([(task, co, ro) for task, _, co, ro in pairs])
    by_category = {}
    for name in sorted({categories[task] for task, _, _, _ in pairs}):
        subset = [(task, co, ro) for task, _, co, ro in pairs if categories[task] == name]
        by_category[name] = delivery_stats(subset)
    doses = defaultdict(list)
    for task, batch, co, ro in pairs:
        applied = dose_of_batch.get(batch, 0)
        bucket = next((name for limit, name in ((5, "1-5"), (10, "6-10"), (15, "11-15")) if applied <= limit), "16+")
        doses[bucket].append((task, co, ro))
    return {"overall": overall, "by_category": by_category,
            "by_dose": {bucket: delivery_stats(subset) for bucket, subset in sorted(doses.items())}}


def _paired_rows(batches):
    for batch in batches:
        left = {row["task"]: row for row in batch["streams"].get("control", []) if row["status"] == "completed"}
        right = {row["task"]: row for row in batch["streams"].get("rsi", []) if row["status"] == "completed"}
        for task in sorted(left.keys() & right.keys()):
            yield task, left[task], right[task]


def conditional_effects(batches):
    """Quality among deliveries: paired tasks where BOTH streams produced an output workbook.

    Conditioning on both sides keeps the pairing unbiased by either stream's production; the
    production difference itself is counted separately (McNemar-style discordant pairs).
    """
    control, rsi = [], []
    production = Counter({"both": 0, "rsi_only": 0, "control_only": 0, "neither": 0})
    for batch in batches:
        left = {row["task"]: row for row in batch["streams"].get("control", []) if row["status"] == "completed"}
        right = {row["task"]: row for row in batch["streams"].get("rsi", []) if row["status"] == "completed"}
        for task in sorted(left.keys() & right.keys()):
            c, r = left[task], right[task]
            co, ro = has_output(c), has_output(r)
            production["both" if co and ro else "rsi_only" if ro else "control_only" if co else "neither"] += 1
            if co and ro:
                control.append(c)
                rsi.append(r)
    effect = paired_effect(control, rsi)
    effect["delivery"] = delivery_stats([(task, has_output(c), has_output(r))
                                         for task, c, r in _paired_rows(batches)])
    effect["production"] = dict(production)
    effect["production_test"] = {
        "rsi_only": production.get("rsi_only", 0), "control_only": production.get("control_only", 0),
        "p": round(sign_test({"rsi_only": production.get("rsi_only", 0),
                              "control_only": production.get("control_only", 0)}), 4)}
    return effect


def failure_modes(rows):
    """Verifier-side failure buckets for completed tasks: no output, unreadable output, cell mismatch."""
    buckets = Counter()
    for row in rows:
        if value(row, "reward") == 1:
            continue
        if row.get("missing_output"):
            buckets["missing_output"] += 1
        elif row.get("invalid_output"):
            buckets["invalid_output"] += 1
        elif row.get("error_message"):
            buckets["value_mismatch"] += 1
        else:
            buckets["no_verifier_detail"] += 1
    return dict(buckets)


def stream_summary(rows, categories):
    done = [row for row in rows if row["status"] == "completed"]
    summary = {"tasks": len(rows), "completed": len(done), "errors": len(rows) - len(done),
               "passes": sum(value(row, "reward") == 1 for row in done),
               "outcomes": dict(Counter(outcome(row) for row in rows)),
               "failure_modes": failure_modes(done),
               "exit_statuses": dict(Counter(row.get("exit_status") or "unknown" for row in done)),
               "submitted": sum(bool(row.get("submitted")) for row in rows),
               "model_failures": dict(Counter(row.get("model_failure") for row in done if row.get("model_failure"))),
               "context_errors": sum(row.get("context_errors", 0) for row in rows), "metrics": {}}
    for metric in METRICS:
        values = [v for v in (value(row, metric) for row in done) if v is not None]
        summary["metrics"][metric] = {
            "mean": round(statistics.mean(values), 4) if values else None, "scored_tasks": len(values),
            "zero_filled_mean": round(sum(values) / len(done), 4) if done else None}
    for key in USAGE_KEYS:
        values = [(row.get("metrics") or {}).get(key) for row in rows]
        values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        summary["metrics"][key] = {"mean_per_task": round(statistics.mean(values), 1) if values else None,
                                   "total": round(sum(values), 1) if values else None, "measured_tasks": len(values)}
    kinds, signatures = Counter(), Counter()
    for row in rows:
        kinds.update(row.get("tool_errors") or {})
        signatures.update(row.get("tool_error_signatures") or [])
    summary["tool_errors_per_task"] = {kind: round(count / len(done), 3) if done else None
                                       for kind, count in kinds.items()}
    summary["top_tool_errors"] = signatures.most_common(8)
    messages = Counter((row.get("error_message") or "").split(":")[0][:80] for row in done
                       if row.get("error_message"))
    summary["top_verifier_messages"] = messages.most_common(8)
    by_category = {}
    for name in sorted({categories[row["task"]] for row in rows}):
        subset = [row for row in rows if categories[row["task"]] == name]
        finished = [row for row in subset if row["status"] == "completed"]
        item = {"tasks": len(subset), "passes": sum(value(row, "reward") == 1 for row in finished),
                "outcomes": dict(Counter(outcome(row) for row in subset))}
        for metric in CONTINUOUS:
            values = [v for v in (value(row, metric) for row in finished) if v is not None]
            item[metric] = round(statistics.mean(values), 4) if values else None
        by_category[name] = item
    summary["by_category"] = by_category
    return summary


# --- Lesson exposure and behavioural traces -------------------------------------------------------

def lesson_patterns(lessons):
    """Code-like tokens of the lessons: dotted paths, snake_case identifiers, quoted literals and
    long words. A coarse rule-based trace detector, not a semantic adherence measure."""
    patterns = set()
    for lesson in lessons:
        text = f"{lesson.get('condition', '')} {lesson.get('action', '')}".lower()
        patterns.update(re.findall(r"\w+(?:\.\w+)+", text))
        patterns.update(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", text))
        patterns.update(re.findall(r"['\"]([a-z0-9_]{3,20})['\"]", text))
        patterns.update(word for word in re.findall(r"\b[a-z]{8,}\b", text) if word not in STOPWORDS)
    return sorted(patterns)


def trace_rate(rows, lessons):
    """Share of tasks whose tool-call arguments contain any salient token of the given lessons."""
    patterns = lesson_patterns(lessons)
    if not patterns:  # No active lesson: the rate is undefined rather than zero.
        return {"rate": None, "tasks": 0, "patterns": 0}
    traced = total = 0
    for row in rows:
        if row["status"] != "completed" or "commands" not in row:
            continue
        haystack = " ".join(row["commands"]).lower()
        total += 1
        traced += any(re.search(r"(?<![a-z0-9_])" + re.escape(pattern) + r"(?![a-z0-9_])", haystack)
                      for pattern in patterns)
    return {"rate": round(traced / total, 3) if total else None, "tasks": total, "patterns": len(patterns)}


# --- Analysis -------------------------------------------------------------------------------------

def analyze(run):
    data = load_run(run)
    categories = {task: category(task, data["source_dataset"]) for task in data["task_order"]}
    whole = {stream: [row for batch in data["batches"] for row in batch["streams"].get(stream, [])]
             for stream in STREAMS}

    def effect_of(batches):
        return paired_effect([row for batch in batches for row in batch["streams"].get("control", [])],
                             [row for batch in batches for row in batch["streams"].get("rsi", [])])

    effects = {"batch_1_identical_config": effect_of(data["batches"][:1]),
               "after_updates": effect_of(data["batches"][1:]), "all_batches": effect_of(data["batches"])}
    # Treatment intensity is category-dependent: lessons are routed, guidance blocks are global.
    by_category = {}
    for name in sorted(set(categories.values())):
        control = [row for b in data["batches"][1:] for row in b["streams"].get("control", [])
                   if categories[row["task"]] == name]
        rsi = [row for b in data["batches"][1:] for row in b["streams"].get("rsi", [])
               if categories[row["task"]] == name]
        if rsi:
            by_category[name] = paired_effect(control, rsi)
    per_batch, dose = [], defaultdict(lambda: defaultdict(list))
    successful_updates = 0  # state versions actually applied to the next batch's RSI stream
    dose_of_batch = {}
    for batch in data["batches"]:
        dose_of_batch[batch["index"]] = successful_updates
        streams = {stream: batch["streams"].get(stream, []) for stream in STREAMS}
        item = {"batch": batch["index"], "tasks": len(batch["task_ids"]),
                "effects": paired_effect(streams["control"], streams["rsi"]),
                "rsi_state_rounds": dict(Counter(str((row.get("rsi_state") or {}).get("round"))
                                                 for row in streams["rsi"]))}
        for stream in STREAMS:
            summary = stream_summary(streams[stream], categories)
            item[stream] = {"passes": summary["passes"], "completed": summary["completed"],
                            "outcomes": summary["outcomes"], "exit_statuses": summary["exit_statuses"],
                            "failure_modes": summary["failure_modes"],
                            **{metric: summary["metrics"][metric] for metric in METRICS}}
        evolution = batch["evolution"] or {}
        item.update(evolution_status=evolution.get("status"), l1_status=(evolution.get("l1") or {}).get("status"),
                    l2_status=(evolution.get("l2") or {}).get("status"))
        lessons = (evolution.get("state") or {}).get("lessons") or []
        item["lesson_trace"] = {"active_lessons": len(lessons), "pattern_list": lesson_patterns(lessons),
                                **{stream: trace_rate(streams[stream], lessons) for stream in STREAMS}}
        per_batch.append(item)
        if batch["index"] > 1:
            # The dose is the number of successful evolutions whose state this batch ran with.
            bucket = next((name for limit, name in ((5, "1-5"), (10, "6-10"), (15, "11-15"))
                           if successful_updates <= limit), "16+")
            for stream in STREAMS:
                dose[bucket][stream].extend(streams[stream])
        if item["evolution_status"] == "completed":
            successful_updates += 1
    dose_response = {bucket: paired_effect(rows["control"], rows["rsi"]) for bucket, rows in dose.items()}
    dose_failures = {bucket: {stream: failure_modes([r for r in rows[stream] if r["status"] == "completed"])
                              for stream in STREAMS} for bucket, rows in dose.items()}
    conditional = conditional_effects(data["batches"][1:])
    delivery = delivery_breakdown(data["batches"][1:], categories, dose_of_batch)
    evolution, previous = [], set()
    for batch in data["batches"]:
        item = batch["evolution"]
        if not item:
            continue
        texts = {(lesson["condition"], lesson["action"]) for lesson in (item.get("state") or {}).get("lessons") or []}
        evolution.append({**item, "batch": batch["index"], "lessons_added": len(texts - previous),
                          "lessons_removed": len(previous - texts), "lessons_retained": len(texts & previous)})
        previous = texts
    usage = Counter()
    for item in evolution:
        usage.update({("l1_" + k): v for k, v in (item.get("l1_tokens") or {}).items()})
        usage.update({("l1_judge_" + k): v for k, v in (item.get("l1_judge_tokens") or {}).items()})
        usage.update({("l2_coach_" + k): v for k, v in ((item.get("l2") or {}).get("tokens") or {}).items()})
        usage.update({("l2_judge_" + k): v for k, v in ((item.get("l2") or {}).get("judge_tokens") or {}).items()})
    config = data["experiment_config"]
    return {
        "run": str(data["run"]), "status": data["status"], "error": data["error"],
        "resumptions": data["resumptions"], "protocol_sha256": data["protocol_sha256"],
        "task_model": data["task_model"], "composition": data["composition"],
        "subject_budgets": data["subject_budgets"], "config_sources": data["config_sources"],
        "rsi_model": data["rsi_model"], "source_dataset": str(data["source_dataset"]),
        "tasks": len(data["task_order"]), "batches": len(data["batch_plan"]),
        "batches_recorded": len(data["batches"]),
        "online": config.get("online"), "strategy": config.get("strategy"),
        "observer": config.get("observer"), "coach": config.get("coach"),
        "excluded_from_pairing": data["excluded_from_pairing"],
        "categories": dict(Counter(categories.values())),
        "streams": {stream: stream_summary(whole[stream], categories) for stream in STREAMS},
        "effects": effects, "effects_by_category": by_category,
        "per_batch": per_batch, "dose_response": dose_response,
        "dose_failures": dose_failures, "conditional_output": conditional, "delivery": delivery,
        "evolution": evolution,
        "rsi_usage": {key: value for key, value in usage.items() if value},
        "rows": [{"batch": batch["index"], "stream": stream, "task": row["task"],
                  "category": categories[row["task"]], "outcome": outcome(row), **{
                      key: row.get(key) for key in ("status", "exit_status", "model_failure", "submitted",
                                                    "context_errors")},
                  **{metric: value(row, metric) for metric in METRICS},
                  "rsi_round": (row.get("rsi_state") or {}).get("round"),
                  "verifier_error": row.get("error_message"), "missing_output": row.get("missing_output"),
                  **{key: (row.get("metrics") or {}).get(key) for key in USAGE_KEYS},
                  "tool_errors": json.dumps(row.get("tool_errors") or {})}
                 for batch in data["batches"] for stream in STREAMS for row in batch["streams"].get(stream, [])],
    }


# --- Rendering ------------------------------------------------------------------------------------

def percent(value, digits=2):
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def points(delta):
    return "n/a" if delta is None else f"{100 * delta:+.2f}pp"


def span(interval):
    return "n/a" if not interval else f"[{100 * interval[0]:+.2f}, {100 * interval[1]:+.2f}]"


EFFECT_HEADER = ("| 指标 | 配对题数 | control | RSI | Δ (RSI−control) | 95% 区间（按题） | 95% 区间（按工作簿族） | 赢/输 | 缺失计零的 Δ [区间] |\n"
                 "|---|---:|---:|---:|---:|---|---|---:|---|")
EFFECT_NAMES = {"reward": "二值 reward", "modification_accuracy": "修改准确率",
                "regression_accuracy": "回归准确率", "continuous_mean": "连续均值"}


def effect_table(effect):
    lines = []
    for metric in METRICS:
        item, filled = effect[metric], effect[metric + "_zero_filled"]
        lines.append(f"| {EFFECT_NAMES[metric]} | {item['n']} | {percent(item.get('control_mean'))} | "
                     f"{percent(item.get('rsi_mean'))} | {points(item.get('delta'))} | {span(item.get('ci95_task'))} | "
                     f"{span(item.get('ci95_family'))} | {item.get('wins', 0)}/{item.get('losses', 0)} | "
                     f"{points(filled.get('delta'))} {span(filled.get('ci95_task'))}（n={filled['n']}） |")
    return "\n".join(lines)


def render(summary):
    budgets, rsi_model = summary["subject_budgets"], summary["rsi_model"] or {}
    lines = [f"# 在线 RSI 运行摘要：`{Path(summary['run']).name}`", "",
             "- 任务模型：`%s`；harness `%s` + %s" % (
                 summary["task_model"], (summary["composition"] or {}).get("harness"),
                 ", ".join(item["name"] for item in (summary["composition"] or {}).get("extensions", [])) or "无扩展"),
             "- RSI 模型：`%s`（%s）" % (rsi_model.get("model", "被试自身模型"),
                                        "外部教练" if rsi_model.get("external_rsi_model") else "self-coach"),
             "- 被试预算：%s 步 / %s 秒 / 单命令 %s 秒；并发 %s" % (
                 budgets.get("steps"), budgets.get("wall_time"), budgets.get("command_timeout"), budgets.get("workers")),
             "- 协议：online batch=%s、shuffle=%s、strategy=%s；L1 自洽 n=%s；L2 候选 best_of_n=%s" % (
                 summary["online"]["batch_size"], summary["online"]["shuffle"], summary["strategy"],
                 (summary["observer"].get("self_consistency") or {}).get("n"), summary["coach"].get("best_of_n")),
             "- 数据集：`%s`，%s 题 / %s 批；类别 %s" % (summary["source_dataset"], summary["tasks"], summary["batches"],
                                                      summary["categories"]),
             "- 状态：%s（续跑 %s 次%s）；配对剔除 %s 题 %s" % (
                 summary["status"], summary["resumptions"], f"；错误：{summary['error']}" if summary["error"] else "",
                 len(summary["excluded_from_pairing"]), summary["excluded_from_pairing"] or ""), ""]
    lines += ["## 1. 各流指标汇总", "",
              "| 流 | 完成/派发 | 通过 (reward=1) | 修改准确率 | 回归准确率 | 连续均值 | 修改准确率（缺失计零） | API 上下文错误 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for stream in STREAMS:
        s, m = summary["streams"][stream], summary["streams"][stream]["metrics"]
        lines.append(f"| {stream} | {s['completed']}/{s['tasks']} | {s['passes']}（{percent(m['reward']['mean'])}） | "
                     f"{percent(m['modification_accuracy']['mean'])}（n={m['modification_accuracy']['scored_tasks']}） | "
                     f"{percent(m['regression_accuracy']['mean'])}（n={m['regression_accuracy']['scored_tasks']}） | "
                     f"{percent(m['continuous_mean']['mean'])}（n={m['continuous_mean']['scored_tasks']}） | "
                     f"{percent(m['modification_accuracy']['zero_filled_mean'])} | {s['context_errors']} |")
    lines += ["", "括号内为产生该指标的任务数。缺失计零 = 未获 verifier 指标的完成任务按 0 计入。", "",
              "## 2. 配对处理效应（同题 RSI − control）", ""]
    names = {"batch_1_identical_config": "2.1 第 1 批：两流配置相同（k=0），估计重跑噪声",
             "after_updates": "2.2 进化生效后的批次（第 2 批起）：主效应",
             "all_batches": "2.3 全部批次"}
    for key, title in names.items():
        effect = summary["effects"][key]
        lines += [f"### {title}", "", EFFECT_HEADER, effect_table(effect), "",
                  f"二值不一致对：control 独过 {effect['discordant']['control_only_pass']} 题，RSI 独过 "
                  f"{effect['discordant']['rsi_only_pass']} 题；精确符号检验 p = {effect['discordant']['p']}。", ""]
    lines += ["区间为对配对题均值差的 10,000 次 percentile bootstrap；工作簿族区间以同族任务为重采样单位。", "",
              "### 2.4 按任务类别的主效应（第 2 批起；lesson 按类别路由，guidance 区块对所有类别生效）", "",
              "| 类别 | 配对题数 | Δ 二值 | Δ 修改准确率 [95% 区间] | Δ 回归准确率 [95% 区间] | Δ 连续均值 [95% 区间] |",
              "|---|---:|---:|---|---|---|"]
    for name, effect in summary.get("effects_by_category", {}).items():
        lines.append(f"| {name} | {effect['paired_tasks']} | {points(effect['reward'].get('delta'))} | "
                     f"{points(effect['modification_accuracy'].get('delta'))} "
                     f"{span(effect['modification_accuracy'].get('ci95_task'))} | "
                     f"{points(effect['regression_accuracy'].get('delta'))} "
                     f"{span(effect['regression_accuracy'].get('ci95_task'))} | "
                     f"{points(effect['continuous_mean'].get('delta'))} "
                     f"{span(effect['continuous_mean'].get('ci95_task'))} |")
    cond = summary.get("conditional_output") or {}
    if cond:
        lines += ["", "### 2.5 条件分析：两流都产出工作簿的任务（质量效应）", "",
                  "只保留 control 与 RSI **都**写出输出工作簿的配对任务，检验“都交付时 RSI 写的表是否更好”；"
                  "产出差异（仅一侧产出）单列为不一致对计数。", "",
                  "| 指标 | 配对题数 | control | RSI | Δ | 95% CI（按题） | 95% CI（按工作簿族） | 赢/输/平 |",
                  "|---|---:|---:|---:|---:|---|---|---:|"]
        for metric in METRICS:
            item = cond[metric]
            lines.append(f"| {EFFECT_NAMES[metric]} | {item['n']} | {percent(item.get('control_mean'))} | "
                         f"{percent(item.get('rsi_mean'))} | {points(item.get('delta'))} | "
                         f"{span(item.get('ci95_task'))} | {span(item.get('ci95_family'))} | "
                         f"{item.get('wins', 0)}/{item.get('losses', 0)}/{item.get('ties', 0)} |")
        production, test = cond.get("production", {}), cond.get("production_test", {})
        lines += ["", f"产出不一致（配对任务）：仅 RSI 产出 {test.get('rsi_only', 0)} 题、仅 control 产出 "
                      f"{test.get('control_only', 0)} 题（精确符号检验 p = {test.get('p')}）；两侧都产出 "
                      f"{production.get('both', 0)} 题、都未产出 {production.get('neither', 0)} 题。"]
    delivery = summary.get("delivery") or {}
    if delivery:
        lines += ["", "### 2.6 交付率（是否产出输出工作簿）的配对检验", "",
                  "| 口径 | 配对题 | control | RSI | Δ | 95% CI（按题） | 95% CI（按工作簿族） | 仅RSI/仅control 交付 | 精确符号检验 p |",
                  "|---|---:|---:|---:|---:|---|---|---:|---:|"]
        rows = [("总体", delivery.get("overall") or {})]
        rows += [(f"类别 {name}", item) for name, item in (delivery.get("by_category") or {}).items()]
        rows += [(f"成功进化 {bucket}", item) for bucket, item in (delivery.get("by_dose") or {}).items()]
        for label, item in rows:
            if not item.get("n"):
                continue
            lines.append(f"| {label} | {item['n']} | {percent(item.get('control_rate'))} | {percent(item.get('rsi_rate'))} | "
                         f"{points(item.get('delta'))} | {span(item.get('ci95_task'))} | {span(item.get('ci95_family'))} | "
                         f"{item.get('rsi_only')}/{item.get('control_only')} | {item.get('p')} |")
    lines += [
              "## 3. 剂量–响应（按该批 RSI 流已应用的成功进化次数分组）", "", EFFECT_HEADER]
    for bucket, effect in summary["dose_response"].items():
        lines += [f"| **已进化 {bucket} 轮** | | | | | | | | |", effect_table(effect)]
    lines += ["", "### 3.1 失败模式随剂量（verifier 侧；无输出 = 从未产出目标工作簿）", "",
              "| 已进化 | 流 | 完成任务 | 无输出 | 占比 | 值不匹配 |", "|---|---|---:|---:|---:|---:|"]
    for bucket, streams in summary.get("dose_failures", {}).items():
        for stream in STREAMS:
            modes = streams[stream]
            total = sum(modes.values())
            denominator = max(1, total)
            lines.append(f"| {bucket} | {stream} | {total} | {modes.get('missing_output', 0)} | "
                         f"{percent(modes.get('missing_output', 0) / denominator)} | {modes.get('value_mismatch', 0)} |")
    lines += ["", "## 4. 任务轨迹：结果类别与失败模式", "",
              "| 流 | " + " | ".join(OUTCOMES) + " | 提交过 |", "|---|" + "---:|" * (len(OUTCOMES) + 1)]
    for stream in STREAMS:
        s = summary["streams"][stream]
        lines.append(f"| {stream} | " + " | ".join(str(s["outcomes"].get(name, 0)) for name in OUTCOMES)
                     + f" | {s['submitted']} |")
    lines += ["", "| 流 | 无输出工作簿 | 不可读输出 | 值不匹配 | 无 verifier 细节 | 无输出占比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for stream in STREAMS:
        s = summary["streams"][stream]
        modes = s["failure_modes"]
        denominator = max(1, s["completed"] - s["passes"])
        lines.append(f"| {stream} | {modes.get('missing_output', 0)} | {modes.get('invalid_output', 0)} | "
                     f"{modes.get('value_mismatch', 0)} | {modes.get('no_verifier_detail', 0)} | "
                     f"{percent(modes.get('missing_output', 0) / denominator)} |")
    lines += ["", "| 流 | 退出状态 | 每题模型调用 | 每题输入 token | 每题输出 token | 每题工具调用 | 命令超时/题 | 工具错误/题 | agent 秒/题 |",
              "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for stream in STREAMS:
        s, m = summary["streams"][stream], summary["streams"][stream]["metrics"]
        errors = ", ".join(f"{k} {v}" for k, v in sorted(s["tool_errors_per_task"].items())) or "0"
        lines.append(f"| {stream} | {json.dumps(s['exit_statuses'], ensure_ascii=False)} | {m['model_calls']['mean_per_task']} | "
                     f"{m['input_tokens']['mean_per_task']} | {m['output_tokens']['mean_per_task']} | "
                     f"{m['tool_calls']['mean_per_task']} | {m['command_timeouts']['mean_per_task']} | {errors} | "
                     f"{m['agent_elapsed_seconds']['mean_per_task']} |")
    lines += ["", "### 高频 verifier 消息（每流前 8）", ""]
    for stream in STREAMS:
        items = summary["streams"][stream]["top_verifier_messages"]
        lines.append(f"- **{stream}**：" + ("；".join(f"`{text}` ×{count}" for text, count in items) or "无"))
    lines += ["", "### 高频工具错误（每流前 8）", ""]
    for stream in STREAMS:
        lines.append(f"- **{stream}**：" + ("；".join(f"`{text}` ×{count}" for text, count in
                                                  summary["streams"][stream]["top_tool_errors"]) or "无"))
    lines += ["", "## 5. 按任务类别", "", "| 流 | 类别 | 题数 | 通过 | 修改准确率 | 回归准确率 |", "|---|---|---:|---:|---:|---:|"]
    for stream in STREAMS:
        for name, item in summary["streams"][stream]["by_category"].items():
            lines.append(f"| {stream} | {name} | {item['tasks']} | {item['passes']} | "
                         f"{percent(item['modification_accuracy'])} | {percent(item['regression_accuracy'])} |")
    lines += ["", "## 6. 逐批表现", "",
              "| 批 | control 通过 | RSI 通过 | control 无输出 | RSI 无输出 | control 修改 | RSI 修改 | Δ 修改准确率 [95% 区间] | Δ 回归准确率 | Δ 二值 | 本批后进化 | L1 | L2 |",
              "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|"]
    for item in summary["per_batch"]:
        effect = item["effects"]
        lines.append(f"| {item['batch']} | {item['control']['passes']}/{item['control']['completed']} | "
                     f"{item['rsi']['passes']}/{item['rsi']['completed']} | "
                     f"{item['control']['failure_modes'].get('missing_output', 0)} | "
                     f"{item['rsi']['failure_modes'].get('missing_output', 0)} | "
                     f"{percent(item['control']['modification_accuracy']['mean'])} | "
                     f"{percent(item['rsi']['modification_accuracy']['mean'])} | "
                     f"{points(effect['modification_accuracy'].get('delta'))} {span(effect['modification_accuracy'].get('ci95_task'))} | "
                     f"{points(effect['regression_accuracy'].get('delta'))} | {points(effect['reward'].get('delta'))} | "
                     f"{item['evolution_status'] or '—'} | {item['l1_status'] or '—'} | {item['l2_status'] or '—'} |")
    lines += ["", "## 7. RSI 轨迹（每轮进化）", "",
              "| 批后 | L1：状态 / 候选 → 选中 | L1 调用 | L2：状态 / 候选 | L2 judge | 教练用时 | L1+L2 用时 | lesson 增/删/留 | 生效 lesson | 区块 |",
              "|---:|---|---:|---|---|---:|---:|---|---:|---|"]
    for item in summary["evolution"]:
        l1, l2, state = item.get("l1") or {}, item.get("l2") or {}, item.get("state") or {}
        attempts = ", ".join(f"{a['id']}:{a['status']}" for a in l2.get("attempts") or [])
        candidates = json.dumps(l1.get("candidates"), ensure_ascii=False) if l1.get("candidates") is not None else "单轨迹"
        failed = item.get("status") == "failed_retained_previous"
        l1_text = "L1 失败，保留上一状态" if failed else f"{l1.get('status')} / {candidates}"
        lines.append(f"| {item['batch']} | {l1_text} → {l1.get('selected_id') or '—'} | "
                     f"{l1.get('calls')} | {l2.get('status')} / {attempts} → {l2.get('selected_id') or '—'} | "
                     f"{l2.get('judge_status') or '—'} | {l2.get('elapsed_seconds')} | "
                     f"{round((l1.get('elapsed_seconds') or 0) + (l2.get('elapsed_seconds') or 0))} | "
                     f"{item['lessons_added']}/{item['lessons_removed']}/{item['lessons_retained']} | "
                     f"{len(state.get('lessons') or [])} | {', '.join(sorted(state.get('blocks') or {})) or '—'} |")
    lines += ["", "### 各轮生效的 lesson 与区块", ""]
    for item in summary["evolution"]:
        state = item.get("state") or {}
        lines += [f"**第 {item['batch']} 批之后（round {state.get('round')}）**", ""]
        lines += [f"- `{lesson['id']}` [{lesson.get('category') or 'global'}] 当 {lesson['condition']} → {lesson['action']}"
                  f"（证据 {', '.join(lesson['evidence_ids'])}）" for lesson in state.get("lessons") or []]
        lines += [f"- 区块 `{slot}`：{block['text']}（证据 {', '.join(block['evidence_ids'])}）"
                  for slot, block in (state.get("blocks") or {}).items()]
        lines.append("")
    lines += ["### Lesson 行为痕迹（规则启发式：工具调用参数是否出现生效 lesson 的代码型 token）", "",
              "| 批 | 生效 lesson 数 | 检测 token 数 | control 痕迹率 | RSI 痕迹率 |", "|---:|---:|---:|---:|---:|"]
    for item in summary["per_batch"]:
        trace = item["lesson_trace"]
        lines.append(f"| {item['batch']} | {trace['active_lessons']} | {len(trace['pattern_list'])} | "
                     f"{percent((trace['control'] or {}).get('rate'))} | {percent((trace['rsi'] or {}).get('rate'))} |")
    evolution = summary["evolution"]
    l1_failures = sum(1 for item in evolution if (item.get("l1") or {}).get("status") is None
                      and item.get("status") not in (None, "completed"))
    l2_rejected = sum(1 for item in evolution if (item.get("l2") or {}).get("status") in ("rejected", "coach_failed_l1_only"))
    lines += ["", f"进化轮数 {len(evolution)}：L1 失败并保留上一状态 {l1_failures} 轮，L2 候选被拒/回退 {l2_rejected} 轮。",
              "（L1 失败为观察者输出未过 schema/语义校验且重试耗尽；按协议不中断评测。）", ""]
    usage = summary["rsi_usage"]
    lines += ["", "## 8. RSI 成本账本（外部 RSI 模型的 token）", "",
              "| 部分 | 输入 token | 输出 token | 推理 token |", "|---|---:|---:|---:|"]
    for name, prefix in (("L1 观察者（全部候选）", "l1_"), ("L1 选择 judge", "l1_judge_"),
                         ("L2 教练（全部候选）", "l2_coach_"), ("L2 选择 judge", "l2_judge_")):
        lines.append(f"| {name} | {usage.get(prefix + 'prompt_tokens', 0):,} | "
                     f"{usage.get(prefix + 'completion_tokens', 0):,} | {usage.get(prefix + 'reasoning_tokens', 0):,} |")
    return "\n".join(lines) + "\n"


def write_outputs(summary, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (folder / "report.md").write_text(render(summary))
    if summary["rows"]:
        with (folder / "tasks.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary["rows"][0]))
            writer.writeheader()
            writer.writerows(summary["rows"])


def render_comparison(summaries):
    lines = ["# 跨模型对比（同一 RSI 协议、同一外部教练）", "",
             "| 运行 | 任务模型 | 流 | 完成/派发 | 通过 | 修改准确率 | 回归准确率 | 连续均值 |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for summary in summaries:
        for stream in STREAMS:
            s, m = summary["streams"][stream], summary["streams"][stream]["metrics"]
            lines.append(f"| `{Path(summary['run']).name}` | {summary['task_model']} | {stream} | {s['completed']}/{s['tasks']} | "
                         f"{s['passes']}（{percent(m['reward']['mean'])}） | {percent(m['modification_accuracy']['mean'])} | "
                         f"{percent(m['regression_accuracy']['mean'])} | {percent(m['continuous_mean']['mean'])} |")
    lines += ["", "## 配对处理效应（进化生效后的批次，同题 RSI − control）", "",
              "| 运行 | 任务模型 | 配对题 | Δ 二值 [95% 区间] | 独过 (control/RSI) | Δ 修改准确率 [95% 区间] | Δ 回归准确率 [95% 区间] | Δ 连续均值 [95% 区间] |",
              "|---|---|---:|---|---|---|---|---|"]
    for summary in summaries:
        effect = summary["effects"]["after_updates"]
        lines.append(f"| `{Path(summary['run']).name}` | {summary['task_model']} | {effect['paired_tasks']} | "
                     f"{points(effect['reward'].get('delta'))} {span(effect['reward'].get('ci95_task'))} | "
                     f"{effect['discordant']['control_only_pass']}/{effect['discordant']['rsi_only_pass']} | "
                     f"{points(effect['modification_accuracy'].get('delta'))} {span(effect['modification_accuracy'].get('ci95_task'))} | "
                     f"{points(effect['regression_accuracy'].get('delta'))} {span(effect['regression_accuracy'].get('ci95_task'))} | "
                     f"{points(effect['continuous_mean'].get('delta'))} {span(effect['continuous_mean'].get('ci95_task'))} |")
    lines += ["", "## 条件分析：两流都产出工作簿的配对任务（质量效应）", "",
              "| 运行 | 配对题 | Δ 修改准确率 [95% 区间] | Δ 回归准确率 [95% 区间] | Δ 连续均值 [95% 区间] | 产出不一致 (RSI/control) p |",
              "|---|---:|---|---|---|---|"]
    for summary in summaries:
        cond = summary.get("conditional_output") or {}
        if not cond:
            continue
        test = cond.get("production_test", {})
        lines.append(f"| `{Path(summary['run']).name}` | {cond['modification_accuracy']['n']} | "
                     f"{points(cond['modification_accuracy'].get('delta'))} {span(cond['modification_accuracy'].get('ci95_task'))} | "
                     f"{points(cond['regression_accuracy'].get('delta'))} {span(cond['regression_accuracy'].get('ci95_task'))} | "
                     f"{points(cond['continuous_mean'].get('delta'))} {span(cond['continuous_mean'].get('ci95_task'))} | "
                     f"{test.get('rsi_only')}/{test.get('control_only')} (p={test.get('p')}) |")
    lines += ["", "## 交付率（是否产出输出工作簿）的配对检验", "",
              "| 运行 | 配对题 | control | RSI | Δ [95% 区间] | 仅RSI/仅control | p |", "|---|---:|---:|---:|---|---:|---:|"]
    for summary in summaries:
        item = (summary.get("delivery") or {}).get("overall") or {}
        if not item.get("n"):
            continue
        lines.append(f"| `{Path(summary['run']).name}` | {item['n']} | {percent(item.get('control_rate'))} | "
                     f"{percent(item.get('rsi_rate'))} | {points(item.get('delta'))} {span(item.get('ci95_task'))} | "
                     f"{item.get('rsi_only')}/{item.get('control_only')} | {item.get('p')} |")
    lines += ["", "## 剂量–响应：Δ 修改准确率 / Δ 连续均值（按已进化轮数）", ""]
    for summary in summaries:
        parts = [f"{bucket} 轮：{points(effect['modification_accuracy'].get('delta'))} / "
                 f"{points(effect['continuous_mean'].get('delta'))}" for bucket, effect in summary["dose_response"].items()]
        lines.append(f"- `{Path(summary['run']).name}`：" + "；".join(parts))
    lines += ["", "## RSI 轨迹概况", "",
              "| 运行 | 进化轮数 | L1 状态 | L2 状态 | 教练候选有效/拒绝/失败 | RSI 输入 token | RSI 输出 token | API 上下文错误 |",
              "|---|---:|---|---|---|---:|---:|---:|"]
    for summary in summaries:
        l1 = dict(Counter((item.get("l1") or {}).get("status") for item in summary["evolution"]))
        l2 = dict(Counter((item.get("l2") or {}).get("status") for item in summary["evolution"]))
        attempts = Counter(a["status"] for item in summary["evolution"] for a in (item.get("l2") or {}).get("attempts") or [])
        usage = summary["rsi_usage"]
        coach_input = sum(v for k, v in usage.items() if k.startswith(("l1_", "l2_")) and k.endswith("prompt_tokens"))
        coach_output = sum(v for k, v in usage.items() if k.startswith(("l1_", "l2_")) and k.endswith("completion_tokens"))
        lines.append(f"| `{Path(summary['run']).name}` | {len(summary['evolution'])} | {json.dumps(l1, ensure_ascii=False)} | "
                     f"{json.dumps(l2, ensure_ascii=False)} | {attempts.get('valid', 0)}/{attempts.get('rejected', 0)}/"
                     f"{attempts.get('coach_failed', 0)} | {coach_input:,} | {coach_output:,} | "
                     f"{summary['streams']['control']['context_errors'] + summary['streams']['rsi']['context_errors']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True, help="Online RSI run directory (repeatable)")
    parser.add_argument("--output", type=Path, help="Combined comparison report (Markdown; JSON alongside)")
    args = parser.parse_args()
    summaries = []
    for run in args.run:
        summary = analyze(run)
        write_outputs(summary, run / "analysis")
        summaries.append(summary)
        print(json.dumps({"run": str(run), "status": summary["status"], "streams": {
            stream: {"completed": summary["streams"][stream]["completed"], "passes": summary["streams"][stream]["passes"],
                     "modification_accuracy": summary["streams"][stream]["metrics"]["modification_accuracy"]["mean"],
                     "regression_accuracy": summary["streams"][stream]["metrics"]["regression_accuracy"]["mean"]}
            for stream in STREAMS}, "delta_after_updates": {
                metric: summary["effects"]["after_updates"][metric].get("delta") for metric in METRICS}}, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_comparison(summaries) + "\n\n---\n\n"
                               + "\n\n---\n\n".join(render(summary) for summary in summaries))
        args.output.with_suffix(".json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
