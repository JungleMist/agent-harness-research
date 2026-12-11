"""Produce final V1/V2 mechanism analysis, deployment costs, and route decision."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from agent_research.common.paths import ROOT
from analyze_repair_development import grade_delivery
from verify_repair_offline import dump, load


def repair_rows(root, dataset_root):
    plan = load(root / "final/locked_plan.json")
    rows = []
    for planned in plan["rows"]:
        if planned["arm"] != "R":
            continue
        ledger = load(root / "final/executions" / planned["execution_id"] / "ledger.json")
        result = ledger.get("result")
        if result is None:
            rows.append({"task_id": planned["task"], "cluster": planned["cluster"], "result": None})
            continue
        attempt = ledger["attempts"][-1]
        trajectory = Path(attempt["artifacts"]["trajectory"])
        if not trajectory.is_absolute():
            trajectory = ROOT / trajectory
        native = load(trajectory)
        state = result.get("post_submission_repair") or (native.get("info") or {}).get("post_submission_repair") or {}
        trial_result = Path(attempt["artifacts"]["trial_path"])
        if not trial_result.is_absolute():
            trial_result = ROOT / trial_result
        submission = trial_result.parent / "artifacts/submission_full"
        task_dir = dataset_root / planned["task"]
        v1 = grade_delivery(task_dir, submission / "r_arm/v1.xlsx")
        final = grade_delivery(task_dir, submission / "output.xlsx")
        rows.append({
            "task_id": planned["task"], "cluster": planned["cluster"], "result": result,
            "repair_state": state, "v1": v1, "final": final,
            "strict_repair_success": v1["reward"] == 0 and final["reward"] == 1,
            "repair_harm": v1["reward"] == 1 and final["reward"] == 0,
            "trial_dir": str(trial_result.parent),
        })
    return rows


def mechanism_summary(rows):
    measured = [row for row in rows if row.get("result") is not None]
    decidable = [row for row in measured if (row["repair_state"].get("v1_check") or {}).get("status") in {"pass", "fail"}]
    triggered = [row for row in decidable if (row["repair_state"].get("v1_check") or {}).get("status") == "fail"]
    successful = [row for row in triggered if row["strict_repair_success"]]
    harmed = [row for row in measured if row["repair_harm"]]
    return {
        "measured_denominator": len(measured),
        "decidable_denominator": len(decidable),
        "trigger_denominator": len(triggered),
        "decidable_rate": len(decidable) / len(measured) if measured else None,
        "trigger_rate_among_decidable": len(triggered) / len(decidable) if decidable else None,
        "strict_repair_successes": [row["task_id"] for row in successful],
        "strict_repair_success_rate_among_triggers": len(successful) / len(triggered) if triggered else None,
        "harmed_tasks": [row["task_id"] for row in harmed],
        "harm_rate_among_measured": len(harmed) / len(measured) if measured else None,
        "repair_actions": sum(row["repair_state"].get("repair_actions_executed", 0) for row in measured),
        "repair_queries": sum(row["repair_state"].get("repair_queries_started", 0) for row in measured),
    }


def deployment_cost(report, treatment, search_cost=None):
    baseline = report["arms"]["B"]["usage"]
    arm = report["arms"][treatment]["usage"]
    gate = report.get("advancement_gates", {}).get(f"{treatment}-B", {})
    input_delta = arm["input_tokens"]["sum"] - baseline["input_tokens"]["sum"]
    output_delta = arm["output_tokens"]["sum"] - baseline["output_tokens"]["sum"]
    wall_delta = arm["wall_seconds"]["sum"] - baseline["wall_seconds"]["sum"]
    net = gate.get("net_strict_pass_gain")
    result = {
        "pair": f"{treatment}-B", "net_strict_pass_gain": net,
        "input_token_delta": input_delta, "output_token_delta": output_delta,
        "total_token_delta": input_delta + output_delta, "wall_seconds_delta": wall_delta,
        "deployment_per_task": {key: arm[key]["mean"] for key in arm},
        "price_usd": None, "price_note": "No verifiable service price; usage only",
    }
    if net is not None and net > 0:
        result["per_net_strict_pass"] = {
            "input_tokens": input_delta / net, "output_tokens": output_delta / net,
            "total_tokens": (input_delta + output_delta) / net, "wall_seconds": wall_delta / net,
        }
    if search_cost is not None:
        result["one_time_search"] = search_cost
        if net is not None and net > 0:
            result["deployment_plus_search_total_tokens_per_net_strict_pass"] = (
                input_delta + output_delta + search_cost["total_tokens"]
            ) / net
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    report = load(root / "final/final_report.json")
    admission = load(root / "final_admission.json")
    rows = repair_rows(root, ROOT / "datasets/atomic-workbook-heldout-v1") if "R" in report["arms"] else []
    mechanism = mechanism_summary(rows) if rows else None
    search_cost = None
    search_path = root / "search_seed43/seed_43/A/search/search_cost.json"
    if "G" in report["arms"] and search_path.is_file():
        raw = load(search_path)
        subject_tokens = sum(raw["task_usage"][key]["known_sum"] for key in ("input_tokens", "output_tokens"))
        reflection_tokens = sum(
            (entry or {}).get("prompt_tokens", 0) + (entry or {}).get("completion_tokens", 0)
            for entry in raw.get("reflection_usage", [])
        )
        reflection_wall = sum(entry.get("latency_seconds", 0) for entry in load(root / "search_seed43/seed_43/A/reflection_cost.json"))
        search_cost = {
            "physical_dispatches": raw["physical_dispatches"], "reflection_calls": raw["reflection_calls"],
            "subject_tokens": subject_tokens, "reflection_tokens": reflection_tokens,
            "total_tokens": subject_tokens + reflection_tokens,
            "subject_wall_seconds": raw["task_usage"]["wall_seconds"]["known_sum"],
            "reflection_wall_seconds": reflection_wall,
        }
    costs = {arm: deployment_cost(report, arm, search_cost if arm == "G" else None)
             for arm in report["arms"] if arm != "B"}
    gates = report.get("advancement_gates", {})
    g_pass = bool((gates.get("G-B") or {}).get("passed"))
    r_pass = bool((gates.get("R-B") or {}).get("passed"))
    selected = admission.get("selected_arms", [])
    if g_pass and r_pass:
        decision = "retain_G_and_R_compare_deployment_cost"
    elif g_pass:
        decision = "continue_G_preregister_replication"
    elif r_pass:
        decision = "shift_to_post_submission_repair"
    elif len(selected) == 1:
        decision = "no_route_admitted_before_final"
    elif any((gates.get(pair) or {}).get("uncertain") for pair in ("G-B", "R-B") if pair in gates):
        decision = "evidence_insufficient"
    elif len(selected) > 1:
        decision = "tested_routes_did_not_meet_advancement_line"
    else:
        decision = "evidence_insufficient"
    payload = {
        "decision": decision,
        "selected_arms": selected,
        "G_admitted": "G" in selected,
        "R_admitted": "R" in selected,
        "G_passed": g_pass, "R_passed": r_pass,
        "advancement_gates": gates,
        "pairwise": report.get("pairwise"),
        "pairwise_by_metric": report.get("pairwise_by_metric"),
        "missing_bounds_pp": report.get("missing_bounds_pp"),
        "physical_dispatches": report.get("physical_dispatches"),
        "infrastructure_missing": report.get("infrastructure_missing"),
        "context_overflow_count": report.get("context_overflow_count"),
        "R_mechanism": mechanism,
        "cost_analysis": costs,
        "scope": "Twelve newly authored atomic workbook fixtures; advancement is a replication decision, not statistical significance or real-workbook generalization",
        "no_G_plus_R_or_interaction_claim": True,
    }
    dump(root / "final/final_decision.json", payload)
    dump(root / "final/cost_analysis.json", costs)
    fields = [
        "task_id", "cluster", "v1_reward", "final_reward", "v1_modification", "final_modification",
        "v1_non_target", "final_non_target", "v1_target_style", "final_target_style",
        "v1_check", "selected_version", "v2_check", "repair_actions", "input_tokens", "output_tokens",
        "wall_seconds", "strict_repair_success", "repair_harm", "trial_dir",
    ]
    with (root / "final/r_v1_v2.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row.get("result") is None:
                writer.writerow({"task_id": row["task_id"], "cluster": row["cluster"]})
                continue
            result, state = row["result"], row.get("repair_state", {})
            writer.writerow({
                "task_id": row["task_id"], "cluster": row["cluster"],
                "v1_reward": row["v1"]["reward"], "final_reward": row["final"]["reward"],
                "v1_modification": row["v1"]["modification_accuracy"], "final_modification": row["final"]["modification_accuracy"],
                "v1_non_target": row["v1"]["regression_accuracy"], "final_non_target": row["final"]["regression_accuracy"],
                "v1_target_style": row["v1"]["target_style_preservation"], "final_target_style": row["final"]["target_style_preservation"],
                "v1_check": (state.get("v1_check") or {}).get("status"), "selected_version": state.get("selected_version"),
                "v2_check": (state.get("v2_check") or {}).get("status"), "repair_actions": state.get("repair_actions_executed"),
                "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"], "wall_seconds": result["wall_seconds"],
                "strict_repair_success": row["strict_repair_success"], "repair_harm": row["repair_harm"], "trial_dir": row["trial_dir"],
            })
    print(json.dumps({"decision": decision, "G_passed": g_pass, "R_passed": r_pass, "R_mechanism": mechanism, "cost_analysis": costs}, indent=2))


if __name__ == "__main__":
    main()
