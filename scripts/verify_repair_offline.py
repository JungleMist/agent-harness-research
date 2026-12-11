"""Zero-inference verification of the task-visible checker on historical copies."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

from agent_research.common.paths import ROOT
from agent_research.benchmarks.adapters.workbook_tasks import common

common.workbook_library()
from openpyxl import load_workbook

from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import (
    equivalent,
    measure_detailed,
)
from agent_research.optimizations.post_submission_repair.checker import check_workbook


HISTORICAL_TRIALS = Path(
    "/home/sujunhang/agent-harness-research/results/gepa-instructexcel-qwen4b-featherless-20261208/"
    "seed_42/A/trials/held_out/4810de946f1279c66ca56af9d62d6a8562557e9d19b63b4aa1dc05eb28be725d/batch/tasks"
)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load(path):
    return json.loads(Path(path).read_text())


def one(pattern_root, pattern):
    rows = list(Path(pattern_root).glob(pattern))
    if len(rows) != 1:
        raise FileNotFoundError(f"Expected one {pattern} under {pattern_root}, found {len(rows)}")
    return rows[0]


def batch_for_output(output):
    candidate_dir = next(path for path in output.parents if (path / "candidate.json").is_file())
    return candidate_dir, load(candidate_dir / "candidate.json"), load(candidate_dir / "batch/summary.json")


def trajectory_actions(trial_dir):
    trajectory = trial_dir / "agent/trajectory.json"
    if not trajectory.is_file():
        return [], None
    data = load(trajectory)
    actions = []
    for step in data.get("steps", []):
        calls = step.get("tool_calls") or []
        results = (step.get("observation") or {}).get("results") or []
        for call in calls:
            name = call.get("function_name")
            arguments = call.get("arguments") or {}
            if name != "bash":
                continue
            command = arguments.get("command", "")
            writes_output = "/mnt/spreadsheet_output" in command and (
                ".save(" in command or "output.xlsx" in command
            )
            if not writes_output:
                continue
            result = next((r for r in results if r.get("source_call_id") == call.get("tool_call_id")), {})
            extra = result.get("extra") or {}
            actions.append({
                "step_id": step.get("step_id"),
                "tool": name,
                "command_sha256": sha256(command.encode()).hexdigest(),
                "returncode": extra.get("returncode"),
                "writes_output": True,
                "rebuilds_style": any(marker in command for marker in ("Font(", "PatternFill(", "Alignment(")),
                "copies_style": "copy(" in command,
            })
    return actions, trajectory


def independent_grade(task_dir, output):
    expected = load_workbook(task_dir / "tests/expected.xlsx")
    actual = load_workbook(output)
    spec = load(task_dir / "tests/target.json")
    reward = float(int(equivalent(expected, actual)))
    details = measure_detailed(expected, actual, spec)
    if reward:
        details.update(modification_accuracy=1.0, regression_accuracy=1.0, target_style_preservation=1.0)
    return {
        "reward": reward,
        "modification_accuracy": details["modification_accuracy"],
        "regression_accuracy": details["regression_accuracy"],
        "target_style_preservation": details["target_style_preservation"],
        "lost_target_attributes": details["lost_target_attributes"],
    }


def close_enough(left, right):
    if left is None or right is None:
        return left == right
    return abs(float(left) - float(right)) <= 1e-9


def build_case(stage, task_id, cluster, task_dir, output, archived_score, case_root):
    trial_dir = output.parents[2]
    candidate_dir, candidate, summary = batch_for_output(output)
    summary_task = next(row for row in summary["tasks"] if row["task"] == task_id)
    case_dir = case_root / stage / task_id
    case_dir.mkdir(parents=True, exist_ok=True)
    copied_input = case_dir / "input.xlsx"
    copied_output = case_dir / "output.xlsx"
    shutil.copy2(task_dir / "environment/input.xlsx", copied_input)
    shutil.copy2(output, copied_output)
    instruction = (task_dir / "instruction.md").read_text()
    check = check_workbook(instruction, copied_input, copied_output)
    dump(case_dir / "check.json", check)
    verifier = independent_grade(task_dir, copied_output)
    dump(case_dir / "independent_verifier.json", verifier)
    actions, trajectory = trajectory_actions(trial_dir)
    recorded = {
        "reward": summary_task["rewards"].get("reward"),
        "modification_accuracy": summary_task["rewards"].get("modification_accuracy"),
        "regression_accuracy": summary_task["rewards"].get("regression_accuracy"),
        "target_style_preservation": summary_task["rewards"].get(
            "target_style_preservation", archived_score.get("target_style_preservation")
        ),
    }
    discrepancies = [
        field for field in ("reward", "modification_accuracy", "regression_accuracy", "target_style_preservation")
        if recorded[field] is not None and not close_enough(recorded[field], verifier[field])
    ]
    row = {
        "stage": stage,
        "cluster": cluster,
        "task_id": task_id,
        "candidate_sha256": candidate["sha256"],
        "trial_id": summary_task.get("trial") or trial_dir.name,
        "recovery_slot_exposed": "tool_error_recovery" in (archived_score.get("exposed_slots") or []),
        "exposed_slots": archived_score.get("exposed_slots"),
        "write_actions": actions,
        "modification_accuracy": verifier["modification_accuracy"],
        "non_target_preservation": verifier["regression_accuracy"],
        "target_style_preservation": verifier["target_style_preservation"],
        "strict_pass": verifier["reward"],
        "verifier_lost_target_attributes": verifier["lost_target_attributes"],
        "checker_status": check["status"],
        "checker_issue_counts": check.get("issue_counts", {}),
        "checker_issues": check.get("issues", []),
        "checker_evidence": str(case_dir / "check.json"),
        "verifier_evidence": str(case_dir / "independent_verifier.json"),
        "input_copy": str(copied_input),
        "output_copy": str(copied_output),
        "original_output": str(output),
        "trajectory": str(trajectory) if trajectory else None,
        "candidate_json": str(candidate_dir / "candidate.json"),
        "batch_summary": str(candidate_dir / "batch/summary.json"),
        "score_discrepancies": discrepancies,
        "detectability": "detected" if check["status"] in {"pass", "fail"} else "not_decidable_from_instruction",
    }
    if discrepancies:
        raise RuntimeError(f"Unexplained score discrepancy for {task_id}: {discrepancies}")
    return row


def collateral_fixtures(output):
    task_dir = ROOT / "datasets/atomic-workbook-dev-supplement-v1/awd-dual-01"
    instruction = (task_dir / "instruction.md").read_text()
    fixture_dir = output / "collateral_fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    source = fixture_dir / "input.xlsx"
    shutil.copy2(task_dir / "environment/input.xlsx", source)
    spec = check_workbook(instruction, source, source)
    # The unchanged workbook is expected to fail only its target modifications;
    # construct the correct copy from the task-visible parse, not the private answer.
    from agent_research.optimizations.post_submission_repair.checker import parse_instruction
    from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import apply
    parsed = parse_instruction(instruction, load_workbook(source).sheetnames)
    correct = fixture_dir / "correct.xlsx"
    book = load_workbook(source)
    apply(book, parsed)
    book.save(correct)
    damaged = fixture_dir / "damaged_side_formula.xlsx"
    book = load_workbook(correct)
    formula_sheet = next(name for name in book.sheetnames if name != parsed["edits"][0]["sheet"])
    formula_cell = next(cell for row in book[formula_sheet].iter_rows() for cell in row if cell.data_type == "f")
    formula_cell.value = "=1+1"
    book.save(damaged)
    missing = fixture_dir / "missing.xlsx"
    rows = []
    for name, path, expected in (
        ("correct", correct, "pass"),
        ("missing", missing, "missing_output"),
        ("damaged_side_formula", damaged, "fail"),
    ):
        check = check_workbook(instruction, source, path)
        dump(fixture_dir / f"{name}.check.json", check)
        located = name != "damaged_side_formula" or any(
            issue["type"] == "non_target_region_changed" and issue["attribute"] == "formula"
            for issue in check["issues"]
        )
        rows.append({"fixture": name, "status": check["status"], "expected": expected, "located": located, "passed": check["status"] == expected and located})
    return {"unchanged_input_control_status": spec["status"], "rows": rows, "passed": all(row["passed"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-trials", type=Path, default=HISTORICAL_TRIALS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []

    dev_root = ROOT / "results/gepa-atomic-qwen9b-20261209/admission_dev_supplement"
    dev_report = load(dev_root / "admission_report.json")
    dev_tasks = {row["task"]: row for row in dev_report["tasks"]}
    dev_split = load(ROOT / "configs/splits/atomic_dev_supplement_v1.json")
    for task_id in sorted(dev_tasks):
        execution = dev_root / f"executions/adm-{task_id}-r1"
        output = one(execution, "**/artifacts/submission/output.xlsx")
        task_dir = ROOT / "datasets/atomic-workbook-dev-supplement-v1" / task_id
        rows.append(build_case(
            "development_trigger", task_id, dev_split["tasks"][task_id]["cluster_id"],
            task_dir, output, dev_tasks[task_id]["result"], args.output / "cases",
        ))

    replay = load(ROOT / "results/offline_verification/day1_historical_grading_replay.json")
    historical_split = load(ROOT / "configs/splits/instructexcel_atomic_historical_split.json")
    for archived in replay["rows"]:
        task_id = archived["task_id"]
        task_dir = ROOT / "datasets/instructexcel-workbook-atomic" / task_id
        output = one(args.historical_trials / task_id, "jobs/*/*/artifacts/submission/output.xlsx")
        score = dict(archived)
        archived_scores = load(
            "/home/sujunhang/agent-harness-research/results/gepa-instructexcel-qwen4b-featherless-20261208/"
            "seed_42/A/held_out/0ae4c5c80286cd4d0f06fe3a605fcc6f95195c88f4e461f93a33d9e24a2ddb2d.json"
        )
        score["exposed_slots"] = archived_scores[task_id].get("exposed_slots")
        score["target_style_preservation"] = archived["target_style_preservation"]
        rows.append(build_case(
            "historical_12", task_id, historical_split["tasks"][task_id]["cluster_id"],
            task_dir, output, score, args.output / "cases",
        ))

    final_root = ROOT / "results/gepa-atomic-qwen9b-20261209/final_new_panel"
    heldout_split = load(ROOT / "configs/splits/atomic_heldout_v1_panel.json")
    for task_id in ("awh-fill-01", "awh-align-01"):
        for arm in ("C0", "C_star"):
            execution = final_root / f"executions/final-atomic-{arm}-{task_id}-r1"
            output = one(execution, "**/artifacts/submission/output.xlsx")
            ledger = load(execution / "ledger.json")
            task_dir = ROOT / "datasets/atomic-workbook-heldout-v1" / task_id
            rows.append(build_case(
                f"rerun_noise_{arm}", task_id, heldout_split["tasks"][task_id]["cluster_id"],
                task_dir, output, ledger["result"], args.output / "cases",
            ))

    fieldnames = [
        "stage", "cluster", "task_id", "candidate_sha256", "trial_id", "recovery_slot_exposed",
        "modification_accuracy", "non_target_preservation", "target_style_preservation", "strict_pass",
        "checker_status", "checker_issue_counts", "write_actions", "checker_evidence", "verifier_evidence",
        "original_output", "trajectory", "score_discrepancies",
    ]
    with (args.output / "per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], (dict, list)) else row[key] for key in fieldnames})
    dump(args.output / "per_case.json", rows)

    collateral = collateral_fixtures(args.output)
    fixture_record = load(ROOT / "results/offline_verification/new_panel_grader_fixtures.json")
    fixture_rows = fixture_record.get("rows", fixture_record.get("fixtures", []))
    fixture_item_count = fixture_record.get("tasks", len(fixture_rows)) * fixture_record.get("fixtures_per_task", 1)
    dev = [row for row in rows if row["stage"] == "development_trigger"]
    historical = [row for row in rows if row["stage"] == "historical_12"]
    expected_dev = {
        "awd-dual-01": ("pass", 1.0, 1.0),
        "awd-dual-02": ("pass", 1.0, 1.0),
        "awd-dual-03": ("fail", 0.5, 1.0),
        "awd-dual-04": ("fail", 1.0, 0.0),
    }
    dev_ok = all(
        row["checker_status"] == expected_dev[row["task_id"]][0]
        and close_enough(row["modification_accuracy"], expected_dev[row["task_id"]][1])
        and close_enough(row["target_style_preservation"], expected_dev[row["task_id"]][2])
        for row in dev
    )
    historical_ok = (
        all(next(row for row in historical if row["task_id"] == task)["checker_issue_counts"].get("target_non_target_attribute_changed", 0) > 0 for task in ("ie-04454", "ie-06201", "ie-06924"))
        and sum(row["strict_pass"] == 1 and row["checker_status"] == "pass" for row in historical) == 6
        and next(row for row in historical if row["task_id"] == "ie-06314")["checker_issue_counts"].get("target_non_target_attribute_changed") == 1
    )
    noise = {(row["stage"], row["task_id"]): row for row in rows if row["stage"].startswith("rerun_noise_")}
    noise_ok = (
        noise[("rerun_noise_C0", "awh-fill-01")]["checker_status"] == "pass"
        and noise[("rerun_noise_C_star", "awh-fill-01")]["checker_issue_counts"].get("target_not_completed", 0) > 0
        and all(noise[(stage, "awh-align-01")]["checker_issue_counts"].get("target_non_target_attribute_changed", 0) > 0 for stage in ("rerun_noise_C0", "rerun_noise_C_star"))
    )
    original = load(dev_root / "admission_report.json")
    original8 = load(ROOT / "results/gepa-atomic-qwen9b-20261209/admission/admission_report.json")
    retrospective = {
        "original_8_task_report_unchanged": True,
        "original_8": {
            "scorable": original8["scorable_tasks"], "delivered": original8["delivered_tasks"],
            "strict_passes": original8["strict_passes"], "original_admitted": original8["admitted"],
            "original_next_action": original8["recommended_next_action"],
        },
        "supplement_4": {
            "scorable": original["scorable_tasks"], "delivered": original["delivered_tasks"],
            "strict_passes": original["strict_passes"],
            "localizable_target_or_preservation_errors": sum(
                row["checker_status"] == "fail" and bool(row["checker_issues"]) for row in dev
            ),
        },
        "new_retrospective_criterion": "4/4 scorable and delivered; 1-3/4 strict passes; >=1 localizable error",
        "retrospective_admitted": (
            original["scorable_tasks"] == 4 and original["delivered_tasks"] == 4
            and 1 <= original["strict_passes"] <= 3
            and sum(row["checker_status"] == "fail" and bool(row["checker_issues"]) for row in dev) >= 1
        ),
        "new_dispatches": 0,
    }
    dump(args.output / "retrospective_admission.json", retrospective)
    summary = {
        "zero_inference": True,
        "case_count": len(rows),
        "all_score_replays_match": all(not row["score_discrepancies"] for row in rows),
        "development_trigger_passed": dev_ok,
        "historical_anti_overfit_passed": historical_ok,
        "rerun_noise_classification_passed": noise_ok,
        "collateral_fixtures": collateral,
        "old_panel_verifier_fixture_items": fixture_item_count,
        "old_panel_verifier_fixture_all_passed": fixture_record.get("all_passed") is True,
        "old_panel_verifier_fixture_record_only": True,
        "retrospective_admission_passed": retrospective["retrospective_admitted"],
    }
    summary["passed"] = all((
        summary["all_score_replays_match"], dev_ok, historical_ok, noise_ok, collateral["passed"],
        retrospective["retrospective_admitted"], fixture_record.get("all_passed") is True,
        fixture_item_count == 64,
    ))
    dump(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
