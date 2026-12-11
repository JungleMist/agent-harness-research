"""Build separate physical-dispatch, logical-request, and transport-attempt ledgers."""

import argparse
import csv
import json
from pathlib import Path

from agent_research.common.paths import ROOT


def load(path):
    return json.loads(Path(path).read_text())


def usage(message):
    extra = message.get("extra") or {}
    response = extra.get("response") or {}
    if not isinstance(response, dict):
        response = {}
    data = response.get("usage") or {}
    choices = response.get("choices") or []
    finish = choices[0].get("finish_reason") if choices else None
    details = data.get("prompt_tokens_details") or {}
    return {
        "input_tokens": data.get("prompt_tokens", extra.get("prompt_tokens")),
        "output_tokens": data.get("completion_tokens", extra.get("completion_tokens")),
        "cached_tokens": details.get("cached_tokens", extra.get("cached_tokens")),
        "stop_reason": "format_error" if message.get("role") == "user" else finish,
        "provider_finish_reason": finish,
        "timestamp": extra.get("timestamp"),
    }


def event_groups(events, expected):
    groups, pending = [], []
    for event in events:
        pending.append(event)
        if event.get("status") == "success":
            groups.append(pending)
            pending = []
    if pending:
        groups.append(pending)
    if len(groups) < expected:
        groups.extend([[] for _ in range(expected - len(groups))])
    return groups


def trajectory_rows(path, metadata):
    data = load(path)
    info = data.get("info", {})
    repair = info.get("post_submission_repair") or {}
    baseline_calls = repair.get("baseline_calls_at_v1_submit")
    messages = [message for message in data.get("messages", []) if (message.get("extra") or {}).get("response")]
    events = list(info.get("request_events") or [])
    summaries = (info.get("context_management") or {}).get("summary_usage") or []
    groups = [] if summaries else event_groups(events, len(messages))
    rows, attempts = [], []
    for index, message in enumerate(messages, 1):
        group = groups[index - 1] if index <= len(groups) else []
        is_repair = baseline_calls is not None and index > baseline_calls
        kind = "repair" if is_repair else "subject_main"
        if message.get("role") == "user" and not is_repair:
            kind = "format_error"
        fields = usage(message)
        rows.append(metadata | {
            "request_index": index, "request_kind": kind, **fields,
            "latency_seconds": sum(event.get("seconds", 0) for event in group) if group else None,
            "transport_attempts": len(group) if group else None,
            "transport_events": group,
            "latency_complete": bool(group) and not summaries,
            "evidence_path": str(path),
        })
        for event in group:
            attempts.append(metadata | {
                "request_index": index, "request_kind": kind, **event,
                "evidence_path": str(path),
            })
    for index, entry in enumerate(summaries, 1):
        rows.append(metadata | {
            "request_index": f"summary-{index}", "request_kind": "summary",
            "input_tokens": entry.get("prompt_tokens"), "output_tokens": entry.get("completion_tokens"),
            "cached_tokens": None, "stop_reason": None, "timestamp": None,
            "latency_seconds": None, "transport_attempts": None, "transport_events": [],
            "latency_complete": False, "evidence_path": str(path),
        })
    for event in events:
        if not any(event in row["transport_events"] for row in rows):
            attempts.append(metadata | {
                "request_index": None, "request_kind": "unpaired_transport_attempt", **event,
                "evidence_path": str(path),
            })
    return rows, attempts


def runner_data(run_dir):
    plan_path = run_dir / "locked_plan.json"
    if not plan_path.is_file():
        return [], [], None
    plan = load(plan_path)
    rows, attempts = [], []
    for planned in plan["rows"]:
        ledger_path = run_dir / "executions" / planned["execution_id"] / "ledger.json"
        if not ledger_path.is_file():
            continue
        ledger = load(ledger_path)
        for attempt in ledger.get("attempts", []):
            trajectory = (attempt.get("artifacts") or {}).get("trajectory")
            if not trajectory:
                continue
            path = Path(trajectory)
            if not path.is_absolute():
                path = ROOT / path
            if not path.is_file():
                continue
            metadata = {
                "stage": "development" if run_dir.name == "development" else "final",
                "arm": planned["arm"], "mechanism": planned["mechanism"], "task_id": planned["task"],
                "candidate_sha256": planned["candidate_sha256"], "execution_id": planned["execution_id"],
                "trial_id": path.parents[1].name,
            }
            new_rows, new_attempts = trajectory_rows(path, metadata)
            rows.extend(new_rows)
            attempts.extend(new_attempts)
    physical = len(load(run_dir / "dispatch_ledger.json")) if (run_dir / "dispatch_ledger.json").is_file() else 0
    return rows, attempts, physical


def search_data(search_root):
    arm_root = search_root / "seed_43/A"
    if not arm_root.is_dir():
        return [], [], None
    rows, attempts = [], []
    for path in (arm_root / "trials").glob("**/agent/mini-swe-agent.trajectory.json"):
        parts = path.parts
        stage = next((parts[index + 1] for index, part in enumerate(parts) if part == "trials" and index + 1 < len(parts)), "unknown")
        task = next((parts[index + 1] for index, part in enumerate(parts) if part == "tasks" and index + 1 < len(parts)), None)
        candidate_dir = next((parent for parent in path.parents if (parent / "candidate.json").is_file()), None)
        candidate = load(candidate_dir / "candidate.json")["sha256"] if candidate_dir else None
        metadata = {
            "stage": f"search_{stage}", "arm": "G", "mechanism": "A", "task_id": task,
            "candidate_sha256": candidate, "execution_id": f"search-{stage}-{candidate}-{task}",
            "trial_id": path.parents[1].name,
        }
        new_rows, new_attempts = trajectory_rows(path, metadata)
        rows.extend(new_rows)
        attempts.extend(new_attempts)
    reflection_path = arm_root / "reflection_cost.json"
    if reflection_path.is_file():
        for entry in load(reflection_path):
            usage_data = entry.get("usage") or {}
            rows.append({
                "stage": "search_reflection", "arm": "G", "mechanism": "reflector", "task_id": None,
                "candidate_sha256": None, "execution_id": "gepa-reflection", "trial_id": None,
                "request_index": entry.get("request_index"), "request_kind": "reflector",
                "input_tokens": usage_data.get("prompt_tokens"), "output_tokens": usage_data.get("completion_tokens"),
                "cached_tokens": (usage_data.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "stop_reason": entry.get("stop_reason"), "timestamp": None,
                "latency_seconds": entry.get("latency_seconds"), "transport_attempts": entry.get("transport_attempts"),
                "transport_events": entry.get("request_events") or [], "latency_complete": entry.get("latency_seconds") is not None,
                "evidence_path": str(reflection_path),
            })
            for event in entry.get("request_events") or []:
                attempts.append({
                    "stage": "search_reflection", "arm": "G", "mechanism": "reflector", "task_id": None,
                    "candidate_sha256": None, "execution_id": "gepa-reflection", "trial_id": None,
                    "request_index": entry.get("request_index"), "request_kind": "reflector", **event,
                    "evidence_path": str(reflection_path),
                })
    physical = sum(entry.get("count", 0) for entry in load(arm_root / "trials/dispatch_ledger.json")) if (arm_root / "trials/dispatch_ledger.json").is_file() else 0
    return rows, attempts, physical


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else row.get(key) for key in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    rows, attempts, physical = [], [], {}
    for name in ("development", "search_seed43", "final"):
        run_dir = root / name
        if name == "search_seed43":
            new_rows, new_attempts, count = search_data(run_dir)
        else:
            new_rows, new_attempts, count = runner_data(run_dir)
        rows.extend(new_rows)
        attempts.extend(new_attempts)
        if count is not None:
            physical[name] = count
    request_fields = [
        "stage", "arm", "mechanism", "task_id", "candidate_sha256", "execution_id", "trial_id",
        "request_index", "request_kind", "input_tokens", "output_tokens", "cached_tokens", "timestamp",
        "latency_seconds", "stop_reason", "provider_finish_reason", "transport_attempts", "transport_events", "latency_complete", "evidence_path",
    ]
    attempt_fields = [
        "stage", "arm", "mechanism", "task_id", "candidate_sha256", "execution_id", "trial_id",
        "request_index", "request_kind", "attempt", "seconds", "status", "evidence_path",
    ]
    write_csv(root / "request_ledger.csv", rows, request_fields)
    write_csv(root / "transport_attempts.csv", attempts, attempt_fields)
    summary = {
        "physical_dispatches": physical,
        "physical_dispatches_total": sum(physical.values()),
        "logical_requests": len(rows),
        "requests_by_kind": {kind: sum(row["request_kind"] == kind for row in rows) for kind in sorted({row["request_kind"] for row in rows})},
        "transport_attempt_rows": len(attempts),
        "input_tokens_known_sum": sum(row["input_tokens"] for row in rows if isinstance(row.get("input_tokens"), (int, float))),
        "output_tokens_known_sum": sum(row["output_tokens"] for row in rows if isinstance(row.get("output_tokens"), (int, float))),
        "latency_complete_requests": sum(bool(row.get("latency_complete")) for row in rows),
        "latency_missing_requests": sum(not bool(row.get("latency_complete")) for row in rows),
    }
    (root / "request_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
