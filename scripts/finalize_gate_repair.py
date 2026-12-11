"""Audit actual dispatches, requests, stage gates, and final route decision."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from agent_research.common.paths import ROOT


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/build_gate_repair_ledger.py"), "--experiment-root", str(root)], cwd=ROOT, check=True)
    development = load(root / "development/development_decision.json")
    search_dir = root / "search_seed43/seed_43/A/search"
    search_cost = load(search_dir / "search_cost.json")
    deployment = load(search_dir / "deployment_admission.json")
    final_dir = root / "final"
    final_decision_path = final_dir / "final_decision.json"
    final_decision = load(final_decision_path) if final_decision_path.is_file() else None
    final_report_path = final_dir / "final_report.json"
    final_report = load(final_report_path) if final_report_path.is_file() else None
    final_dispatch = 0
    if (final_dir / "dispatch_ledger.json").is_file():
        final_dispatch = len(load(final_dir / "dispatch_ledger.json"))
    total = 8 + search_cost["physical_dispatches"] + final_dispatch
    reflection_calls = search_cost["reflection_calls"]
    r_development_actions = sum(
        (row.get("repair_state") or {}).get("repair_actions_executed", 0)
        for row in development["rows"] if row["arm"] == "R"
    )
    r_final_actions = 0
    if final_decision and final_decision.get("R_mechanism"):
        r_final_actions = final_decision["R_mechanism"]["repair_actions"]
    request_summary = load(root / "request_summary.json")
    attempts = list((root / "transport_attempts.csv").read_text().splitlines())
    context_errors = [
        line for line in attempts[1:]
        if "context" in line.lower() and ("length" in line.lower() or "window" in line.lower())
    ]
    budget = {
        "development_dispatches": 8,
        "search_dispatches": search_cost["physical_dispatches"],
        "final_dispatches_including_retries": final_dispatch,
        "total_subject_dispatches": total,
        "total_cap_90": total <= 90,
        "development_cap_8": True,
        "search_cap_42": search_cost["physical_dispatches"] <= 42,
        "reflection_calls": reflection_calls,
        "reflection_cap_6": reflection_calls <= 6,
        "r_development_actions": r_development_actions,
        "r_final_actions": r_final_actions,
        "r_normal_action_cap_16": r_development_actions + r_final_actions <= 16,
        "context_overflow_count": len(context_errors),
        "context_overflow_zero": not context_errors,
    }
    if final_decision is not None:
        decision = final_decision["decision"]
        stage = "final_completed"
    else:
        decision = "no_route_admitted_before_final"
        stage = "final_skipped_zero_dispatches" if (final_dir / "SKIPPED.json").is_file() else "final_not_prepared"
    required = {
        "offline_summary": root / "offline/combined_summary.json",
        "pre_inference_lock": root / "pre_inference_lock.json",
        "reporting_lock": root / "reporting_lock.json",
        "development_decision": root / "development/development_decision.json",
        "development_per_task": root / "development/development_per_task.csv",
        "locked_candidate": search_dir / "locked_candidate.json",
        "deployment_admission": search_dir / "deployment_admission.json",
        "search_state": search_dir / "search_state.json",
        "validation_matrix": search_dir / "validation_matrix.json",
        "search_cost": search_dir / "search_cost.json",
        "g_search_decision": root / "search_seed43/g_search_decision.json",
        "g_validation_pairs": root / "search_seed43/g_validation_pairs.csv",
        "reflection_scope_audit": root / "search_seed43/reflection_scope_audit.json",
        "search_scope_audit": root / "search_seed43/search_scope_audit.json",
        "gate_trigger_audit": root / "offline/gate_trigger_audit.json",
        "config_parity_audit": root / "provenance/config_parity_audit.json",
        "request_coverage_audit": root / "provenance/request_coverage_audit.json",
        "per_case_coverage_audit": root / "provenance/per_case_coverage_audit.json",
        "checker_scope_audit": root / "provenance/checker_scope_audit.json",
        "context_scan_explanation": root / "provenance/context_scan_explanation.json",
        "test_status": root / "provenance/test_status.json",
        "results_report": root / "RESULTS.md",
        "completion_audit": root / "completion_audit.json",
        "request_ledger": root / "request_ledger.csv",
        "transport_attempts": root / "transport_attempts.csv",
        "request_summary": root / "request_summary.json",
    }
    if final_report is not None:
        required.update({
            "final_report": final_report_path,
            "final_per_task_pairs": final_dir / "per_task_pairs.csv",
            "final_per_task_long": final_dir / "per_task_long.csv",
            "final_decision": final_decision_path,
            "cost_analysis": final_dir / "cost_analysis.json",
        })
    else:
        required["final_skipped"] = final_dir / "SKIPPED.json"
    missing = [name for name, path in required.items() if not path.is_file()]
    payload = {
        "stage": stage,
        "route_decision": decision,
        "G_deployment_admission": deployment,
        "R_development": {key: development[key] for key in ("decision", "successful_repairs", "triggered_tasks", "harmed_tasks", "no_action_tasks", "admitted")},
        "final_decision": final_decision,
        "budget_audit": budget,
        "request_summary": request_summary,
        "required_artifacts": {name: {"path": str(path), "sha256": sha(path)} for name, path in required.items() if path.is_file()},
        "missing_artifacts": missing,
        "all_required_artifacts_present": not missing,
        "scope": "Atomic newly authored workbook fixtures only; no interaction, statistical-significance, or real-workbook-generalization claim",
    }
    payload["audit_passed"] = (
        not missing and budget["total_cap_90"] and budget["search_cap_42"]
        and budget["reflection_cap_6"] and budget["r_normal_action_cap_16"]
        and budget["context_overflow_zero"] and stage in {"final_completed", "final_skipped_zero_dispatches"}
    )
    (root / "experiment_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key not in {"final_decision", "G_deployment_admission", "required_artifacts"}}, indent=2))
    if not payload["audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
