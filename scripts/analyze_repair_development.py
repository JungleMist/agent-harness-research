"""Independently grade V1/final outputs and apply the four-task R development gate."""

import argparse
import csv
import json
from pathlib import Path

from agent_research.common.paths import ROOT
from verify_repair_offline import close_enough, dump, independent_grade, load


def grade_delivery(task_dir, path):
    if not Path(path).is_file():
        return {"reward": 0.0, "modification_accuracy": 0.0, "regression_accuracy": 0.0,
                "target_style_preservation": 0.0, "lost_target_attributes": [], "outcome_category": "missing_output"}
    try:
        return independent_grade(task_dir, path)
    except Exception as error:
        return {"reward": 0.0, "modification_accuracy": 0.0, "regression_accuracy": 0.0,
                "target_style_preservation": 0.0, "lost_target_attributes": [],
                "outcome_category": "invalid_output", "error": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    plan = load(run_dir / "locked_plan.json")
    rows = []
    for planned in plan["rows"]:
        ledger = load(run_dir / "executions" / planned["execution_id"] / "ledger.json")
        result = ledger.get("result")
        row = {
            "task_id": planned["task"], "cluster": planned["cluster"], "arm": planned["arm"],
            "execution_id": planned["execution_id"], "physical_attempts": len(ledger.get("attempts", [])),
            "attempt_errors": [attempt.get("error") for attempt in ledger.get("attempts", []) if attempt.get("error")],
            "result": result,
        }
        if planned["arm"] == "R" and result is not None:
            attempt = ledger["attempts"][-1]
            trajectory = Path(attempt["artifacts"]["trajectory"])
            if not trajectory.is_absolute():
                trajectory = ROOT / trajectory
            native = load(trajectory)
            state = result.get("post_submission_repair") or (native.get("info") or {}).get("post_submission_repair")
            if not state:
                raise RuntimeError(f"Missing R state for {planned['execution_id']}")
            trial_result = Path(attempt["artifacts"]["trial_path"])
            if not trial_result.is_absolute():
                trial_result = ROOT / trial_result
            trial_dir = trial_result.parent
            submission = trial_dir / "artifacts/submission_full"
            v1 = submission / "r_arm/v1.xlsx"
            selected = submission / "output.xlsx"
            task_dir = args.dataset_root / planned["task"]
            row.update(
                trial_dir=str(trial_dir), repair_state=state,
                v1_path=str(v1), selected_path=str(selected),
                v1_verifier=grade_delivery(task_dir, v1),
                selected_verifier=grade_delivery(task_dir, selected),
            )
            expected_final = {
                "reward": result["reward"], "modification_accuracy": result["modification_accuracy"],
                "regression_accuracy": result["regression_accuracy"],
                "target_style_preservation": result["target_style_preservation"],
            }
            actual_final = {key: row["selected_verifier"][key] for key in expected_final}
            if any(not close_enough(expected_final[key], actual_final[key]) for key in expected_final):
                raise RuntimeError(f"Selected workbook does not match recorded score: {planned['execution_id']}")
            row["strict_repair_success"] = row["v1_verifier"]["reward"] == 0 and row["selected_verifier"]["reward"] == 1
            row["repair_harm"] = row["v1_verifier"]["reward"] == 1 and row["selected_verifier"]["reward"] == 0
            row["checker_false_positive"] = (state.get("v1_check") or {}).get("status") == "fail" and row["v1_verifier"]["reward"] == 1
            row["checker_false_negative"] = (state.get("v1_check") or {}).get("status") == "pass" and row["v1_verifier"]["reward"] == 0
        rows.append(row)

    r_rows = [row for row in rows if row["arm"] == "R"]
    b_rows = [row for row in rows if row["arm"] == "B"]
    completed = [row for row in rows if row["result"] is not None]
    triggered = [row for row in r_rows if (row["repair_state"].get("v1_check") or {}).get("status") == "fail"]
    no_action = [row["task_id"] for row in triggered if row["repair_state"].get("repair_actions_executed") != 1]
    missing_feedback = [row["task_id"] for row in triggered if not (row["repair_state"].get("feedback") or {}).get("issues")]
    successes = [row["task_id"] for row in r_rows if row.get("strict_repair_success")]
    harms = [row["task_id"] for row in r_rows if row.get("repair_harm")]
    false_positives = [row["task_id"] for row in r_rows if row.get("checker_false_positive")]
    false_negatives = [row["task_id"] for row in r_rows if row.get("checker_false_negative")]
    criteria = {
        "eight_planned_dispatches": len(plan["rows"]) == 8,
        "all_eight_scored": len(completed) == 8,
        "four_baseline_and_four_r": len(b_rows) == len(r_rows) == 4,
        "repair_action_cap": sum(row["repair_state"].get("repair_actions_executed", 0) for row in r_rows) <= 4 and all(row["repair_state"].get("repair_actions_executed", 0) <= 1 for row in r_rows),
        "at_least_one_actual_trigger": bool(triggered),
        "at_least_one_strict_repair_success": bool(successes),
        "no_strict_pass_to_failure_harm": not harms,
        "no_checker_false_positive": not false_positives,
        "no_trigger_without_repair_action": not no_action,
        "all_triggers_have_localizable_feedback": not missing_feedback,
        "no_context_overflow": all(not any(
            "context" in error.lower() and ("length" in error.lower() or "window" in error.lower())
            for error in row["attempt_errors"]
        ) for row in rows),
    }
    insufficient = not successes
    admitted = all(criteria.values()) and not insufficient
    decision = "insufficient_evidence_stop_R" if insufficient else "admit_R_to_final" if admitted else "stop_R_offline_or_workflow_fix"
    payload = {
        "stage": "R_development_smoke_real_model",
        "planned_dispatches": len(plan["rows"]),
        "completed_dispatches": len(completed),
        "criteria": criteria,
        "triggered_tasks": [row["task_id"] for row in triggered],
        "successful_repairs": successes,
        "harmed_tasks": harms,
        "false_positive_tasks": false_positives,
        "false_negative_tasks": false_negatives,
        "no_action_tasks": no_action,
        "missing_feedback_tasks": missing_feedback,
        "decidable_denominator": len(r_rows),
        "trigger_denominator": len(triggered),
        "admitted": admitted,
        "decision": decision,
        "rows": rows,
    }
    dump(run_dir / "development_decision.json", payload)
    fields = [
        "task_id", "cluster", "arm", "execution_id", "physical_attempts",
        "v1_reward", "selected_reward", "v1_modification", "selected_modification",
        "v1_non_target_preservation", "selected_non_target_preservation",
        "v1_target_style_preservation", "selected_target_style_preservation",
        "v1_check_status", "selected_version", "v2_check_status", "repair_queries_started",
        "repair_actions_executed", "repair_request_attempts", "input_tokens", "output_tokens", "wall_seconds",
        "strict_repair_success", "repair_harm", "checker_false_positive", "checker_false_negative", "trial_dir",
    ]
    with (run_dir / "development_per_task.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            result = row.get("result") or {}
            state = row.get("repair_state") or {}
            v1 = row.get("v1_verifier") or {}
            final = row.get("selected_verifier") or result
            writer.writerow({
                "task_id": row["task_id"], "cluster": row["cluster"], "arm": row["arm"],
                "execution_id": row["execution_id"], "physical_attempts": row["physical_attempts"],
                "v1_reward": v1.get("reward"), "selected_reward": final.get("reward"),
                "v1_modification": v1.get("modification_accuracy"), "selected_modification": final.get("modification_accuracy"),
                "v1_non_target_preservation": v1.get("regression_accuracy"), "selected_non_target_preservation": final.get("regression_accuracy"),
                "v1_target_style_preservation": v1.get("target_style_preservation"), "selected_target_style_preservation": final.get("target_style_preservation"),
                "v1_check_status": (state.get("v1_check") or {}).get("status"), "selected_version": state.get("selected_version"),
                "v2_check_status": (state.get("v2_check") or {}).get("status"),
                "repair_queries_started": state.get("repair_queries_started"),
                "repair_actions_executed": state.get("repair_actions_executed"),
                "repair_request_attempts": state.get("repair_request_attempts"),
                "input_tokens": result.get("input_tokens"), "output_tokens": result.get("output_tokens"),
                "wall_seconds": result.get("wall_seconds"), "strict_repair_success": row.get("strict_repair_success"),
                "repair_harm": row.get("repair_harm"), "checker_false_positive": row.get("checker_false_positive"),
                "checker_false_negative": row.get("checker_false_negative"), "trial_dir": row.get("trial_dir"),
            })
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))
    if not admitted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
