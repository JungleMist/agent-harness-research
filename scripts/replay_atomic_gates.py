"""Reconstruct seed-42 GEPA gates and replay focused physical trials read-only."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from agent_research.common.paths import ROOT
from gepa import Candidate
from gepa.gates import evaluate_atomic_gate, evaluate_deployment_gate
from gepa.types import digest
from verify_repair_offline import build_case, close_enough, dump, load


A = ROOT / "results/gepa-atomic-qwen9b-20261209/experiment/seed_42/A"
EXP = A.parents[1]


def cache_key(namespace, candidate, task):
    return digest([namespace, 42, candidate, task])


def physical_index():
    index = {}
    for stage in ("train", "validation"):
        for candidate_path in (A / "trials" / stage).glob("*/candidate.json"):
            candidate = load(candidate_path)
            candidate_hash = candidate["sha256"]
            for task_dir in (candidate_path.parent / "batch/tasks").glob("ie-*"):
                outputs = list(task_dir.glob("jobs/*/*/artifacts/submission/output.xlsx"))
                if len(outputs) != 1:
                    raise FileNotFoundError(f"Expected one output under {task_dir}")
                key = (stage, candidate_hash, task_dir.name)
                if key in index:
                    raise ValueError(f"Duplicate physical evidence for {key}")
                index[key] = outputs[0]
    return index


def score_tuple(score):
    return {key: score.get(key) for key in (
        "reward", "modification_accuracy", "regression_accuracy", "target_style_preservation"
    )}


def exposure_and_actions(case):
    trajectory = case["trial_id"]
    del trajectory
    native = Path(case["original_output"]).parents[2] / "agent/mini-swe-agent.trajectory.json"
    if not native.is_file():
        return {"exposure_before_write": None, "actions": case["write_actions"]}
    data = load(native)
    exposure = data.get("info", {}).get("gepa_context", {}).get("exposure_log", [])
    atif_path = native.with_name("trajectory.json")
    atif = load(atif_path) if atif_path.is_file() else {"steps": []}
    call_by_step = {}
    call = 0
    for step in atif.get("steps", []):
        if step.get("source") == "agent":
            call += 1
            call_by_step[step.get("step_id")] = call
    rows = []
    for action in case["write_actions"]:
        call_index = call_by_step.get(action["step_id"])
        visible = [
            entry for entry in exposure
            if call_index is not None and entry.get("call_index", 0) <= call_index
        ]
        rows.append(action | {
            "model_call_index": call_index,
            "tool_error_recovery_exposed_before": any(
                entry.get("slots", {}).get("tool_error_recovery", {}).get("exposed") for entry in visible
            ),
            "turn_state_reminder_exposed_before": any(
                entry.get("slots", {}).get("turn_state_reminder", {}).get("exposed") for entry in visible
            ),
        })
    return {"actions": rows}


def fixture_score(reward=0.0, modification=0.0, regression=1.0, preservation=1.0):
    return {
        "status": "completed", "reward": reward,
        "modification_accuracy": modification, "regression_accuracy": regression,
        "target_style_preservation": preservation,
    }


def fixture_pair(task, parent, child):
    return {"task_id": task, "parent": parent, "child": child}


def boundary_fixtures():
    rows = [
        fixture_pair("a", fixture_score(), fixture_score(modification=1.0)),
        fixture_pair("b", fixture_score(), fixture_score()),
        fixture_pair("c", fixture_score(), fixture_score()),
    ]
    ties = [fixture_pair(task, fixture_score(), fixture_score()) for task in "abc"]
    wins = [rows[0] | {"child": fixture_score(reward=1.0, modification=1.0)}, *rows[1:]]
    missing = [dict(row) for row in ties]
    missing[0] = dict(missing[0])
    missing[0]["child"] = dict(missing[0]["child"], target_style_preservation=None)
    cases = {
        "same_strict_valid_modification_gain_full_preservation": rows,
        "all_tied": ties,
        "strict_net_win_with_preservation": wins,
        "missing_preservation": missing,
    }
    expected = {
        "same_strict_valid_modification_gain_full_preservation": ("accept", "proceed_validation"),
        "all_tied": ("reject", "stop"),
        "strict_net_win_with_preservation": ("accept", "proceed_validation"),
        "missing_preservation": ("suspend", "stop"),
    }
    results = []
    for name, pairs in cases.items():
        result = evaluate_atomic_gate(pairs)
        results.append({"fixture": name, "result": result, "expected": expected[name], "passed": (result["decision"], result["action"]) == expected[name]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = load(EXP / "run_protocol.json")
    namespace = digest([protocol, "A"])
    if namespace != "6390e6665a35bf474bd94a9c713107c205d7b7c26e28e7739834998fa8b138b3":
        raise ValueError("Historical config namespace changed")
    state = load(A / "search/search_state.json")
    cache = load(A / "search/eval_cache.json")
    proposals = {n: load(A / f"search/proposals/{n}.json") for n in (1, 2, 3)}
    initial = Candidate.load(state["accepted"][0])
    candidates = {initial.sha256: initial}
    for proposal in proposals.values():
        child = Candidate.load(proposal["child"])
        candidates[child.sha256] = child

    def cached(candidate_hash, task):
        key = cache_key(namespace, candidate_hash, task)
        if key not in cache:
            raise KeyError(f"Missing eval cache entry: {candidate_hash} {task} {key}")
        record = cache[key]
        if record["score"]["task_id"] != task:
            raise ValueError("Cache task mismatch")
        return record

    rounds = []
    for number, state_round in enumerate(state["rounds"], 1):
        proposal = proposals[number]
        child = Candidate.load(proposal["child"])
        parent_hash = proposal["parent_sha256"]
        batch = proposal["batch"]
        if batch != state_round["batch"]:
            raise ValueError("Proposal/state batch mismatch")
        pairs = [
            {"task_id": task, "parent": cached(parent_hash, task)["score"], "child": cached(child.sha256, task)["score"]}
            for task in batch
        ]
        decisions = {mode: evaluate_atomic_gate(pairs, mode=mode) for mode in ("old", "retention_only", "proposed")}
        expected_old = number == 2
        if decisions["old"]["old_train_accept"] != expected_old:
            raise ValueError(f"Old gate mismatch in round {number}")
        if state_round["status"] != ("accepted" if expected_old else "gate_rejected"):
            raise ValueError(f"Archived status mismatch in round {number}")
        rounds.append({
            "generation": number,
            "batch": batch,
            "parent_sha256": parent_hash,
            "child_sha256": child.sha256,
            "updated_slots": list(child.updated_slots),
            "scores": pairs,
            "decisions": decisions,
            "archived_status": state_round["status"],
            "archived_gate": state_round.get("gate"),
        })

    if rounds[0]["scores"][2]["task_id"] != "ie-03411":
        raise ValueError("Unexpected c1 focused task order")
    c1_focus = rounds[0]["scores"][2]
    if not (c1_focus["parent"]["target_style_preservation"] == 0.0 and c1_focus["child"]["target_style_preservation"] == 1.0 and c1_focus["child"]["modification_accuracy"] == 0.0):
        raise ValueError("c1 focused scores changed")
    c2_focus = rounds[1]["scores"][-1]
    if not (c2_focus["parent"]["modification_accuracy"] == 0.0 and c2_focus["child"]["modification_accuracy"] == 1.0 and c2_focus["parent"]["target_style_preservation"] == c2_focus["child"]["target_style_preservation"] == 0.0 and c2_focus["parent"]["reward"] == c2_focus["child"]["reward"] == 0.0):
        raise ValueError("c2 focused scores changed")
    if rounds[1]["decisions"]["retention_only"]["decision"] != "accept":
        raise ValueError("Retention-only rule must pass c2 training")
    if any(row["decisions"]["proposed"]["decision"] != "reject" for row in rounds):
        raise ValueError("Proposed rule must reject all three historical proposals")
    c3_focus = next(row for row in rounds[2]["scores"] if row["task_id"] == "ie-04388")
    if not (c3_focus["parent"]["reward"] == 1.0 and c3_focus["child"]["reward"] == 0.0):
        raise ValueError("c3 strict loss not reproduced")

    validation_tasks = ["ie-00080", "ie-05197", "ie-07414", "ie-05198", "ie-00097", "ie-07652"]
    c2_hash = Candidate.load(proposals[2]["child"]).sha256
    baseline_validation = {task: cached(initial.sha256, task)["score"] for task in validation_tasks}
    c2_validation = {task: cached(c2_hash, task)["score"] for task in validation_tasks}
    wins = sum(c2_validation[t]["reward"] > baseline_validation[t]["reward"] for t in validation_tasks)
    losses = sum(c2_validation[t]["reward"] < baseline_validation[t]["reward"] for t in validation_tasks)
    ties = sum(c2_validation[t]["reward"] == baseline_validation[t]["reward"] for t in validation_tasks)
    if (wins, losses, ties) != (0, 1, 5):
        raise ValueError("c2 validation W/L/T changed")
    comparison = {
        "shared_tasks": 6, "wins": wins, "losses": losses, "ties": ties,
        "child_target_style_preservation": mean(c2_validation[t]["target_style_preservation"] for t in validation_tasks),
        "ref_target_style_preservation": mean(baseline_validation[t]["target_style_preservation"] for t in validation_tasks),
        "child_non_target_preservation": mean(c2_validation[t]["regression_accuracy"] for t in validation_tasks),
        "ref_non_target_preservation": mean(baseline_validation[t]["regression_accuracy"] for t in validation_tasks),
    }
    deployment = evaluate_deployment_gate(c2_hash, initial.sha256, comparison)
    if deployment["admitted"]:
        raise ValueError("c2 must not pass deployment admission")
    locks = load(A / "search/locked_selection.json")
    if set(locks.values()) != {initial.sha256}:
        raise ValueError("Final lock did not return to c0")
    ledger = load(A / "trials/dispatch_ledger.json")
    ledger_counts = [row["count"] for row in ledger]
    if ledger_counts != [6, 4, 4, 3, 4, 6, 4] or len(cache) != 31:
        raise ValueError("Ledger/cache counts changed")

    index = physical_index()
    split = load(ROOT / "configs/splits/instructexcel_atomic_historical_split.json")
    case_rows = []

    def add_case(stage, round_number, candidate_hash, task, cache_reused=False):
        record = cached(candidate_hash, task)
        output = index[("validation" if stage == "validation_damage" else "train", candidate_hash, task)]
        case = build_case(
            f"{stage}_r{round_number}_{candidate_hash[:6]}", task,
            split["tasks"][task]["cluster_id"], ROOT / "datasets/instructexcel-workbook-atomic" / task,
            output, record["score"], args.output / "cases",
        )
        for field in ("reward", "modification_accuracy", "regression_accuracy", "target_style_preservation"):
            case_field = "strict_pass" if field == "reward" else "non_target_preservation" if field == "regression_accuracy" else field
            if not close_enough(case[case_field], record["score"][field]):
                raise RuntimeError(f"Cache/physical score mismatch: {candidate_hash} {task} {field}")
        case.update(
            gate_round=round_number, eval_cache_key=cache_key(namespace, candidate_hash, task),
            cross_round_cache_reused=cache_reused,
            exposure_and_write_analysis=exposure_and_actions(case),
        )
        case_rows.append(case)

    add_case("train", 1, initial.sha256, "ie-03411")
    add_case("train", 1, Candidate.load(proposals[1]["child"]).sha256, "ie-03411")
    for task in proposals[2]["batch"]:
        add_case("train", 2, initial.sha256, task, cache_reused=task == "ie-03411")
        add_case("train", 2, c2_hash, task)
    add_case("train", 3, initial.sha256, "ie-04388", cache_reused=True)
    add_case("train", 3, Candidate.load(proposals[3]["child"]).sha256, "ie-04388")
    for task in ("ie-05197", "ie-07652", "ie-07414"):
        add_case("validation_damage", 2, initial.sha256, task)
        add_case("validation_damage", 2, c2_hash, task)

    damage = {}
    for task in ("ie-05197", "ie-07652"):
        pair_rows = [row for row in case_rows if row["task_id"] == task]
        c0 = next(row for row in pair_rows if row["candidate_sha256"] == initial.sha256)
        c2 = next(row for row in pair_rows if row["candidate_sha256"] == c2_hash)
        damage[task] = {
            "c0_target_style_preservation": c0["target_style_preservation"],
            "c2_target_style_preservation": c2["target_style_preservation"],
            "lost_attributes": c2["verifier_lost_target_attributes"],
            "c2_exposure_and_writes": c2["exposure_and_write_analysis"],
            "c2_rebuilds_style_after_exposure": any(
                action["rebuilds_style"] and (action["tool_error_recovery_exposed_before"] or action["turn_state_reminder_exposed_before"])
                for action in c2["exposure_and_write_analysis"]["actions"]
            ),
            "interpretation": "mechanistic_sequence_observed" if any(action["rebuilds_style"] for action in c2["exposure_and_write_analysis"]["actions"]) else "correlation_only",
            "used_as_training_gate_input": False,
        }
        if not (c0["target_style_preservation"] == 1.0 and c2["target_style_preservation"] == 0.0):
            raise ValueError(f"Validation damage changed for {task}")
    control = [row for row in case_rows if row["task_id"] == "ie-07414"]
    if not all(row["strict_pass"] == 1.0 for row in control):
        raise ValueError("ie-07414 success control changed")

    fixtures = boundary_fixtures()
    report = {
        "zero_inference": True,
        "namespace": namespace,
        "rounds": rounds,
        "validation_comparison": comparison,
        "deployment_gate": deployment,
        "locked_selection": locks,
        "cache_entries": len(cache),
        "physical_dispatches": sum(ledger_counts),
        "cross_round_parent_cache_hits": 5,
        "damage_explanations": damage,
        "boundary_fixtures": fixtures,
        "limitations": [
            "No archived candidate achieved a validation strict net win; offline replay cannot estimate false rejection of future good candidates.",
            "Seed 42 replay uses the long atomic c0 only as historical evidence; the new experiment baseline is separately locked to the old short weak c0.",
            "Changing both seed and gate for live search supports a deployment-policy conclusion, not an isolated causal estimate of the gate.",
        ],
    }
    report["passed"] = all(row["passed"] for row in fixtures)
    dump(args.output / "gate_replay.json", report)
    dump(args.output / "per_case.json", case_rows)
    fields = [
        "stage", "cluster", "task_id", "candidate_sha256", "trial_id", "recovery_slot_exposed",
        "modification_accuracy", "non_target_preservation", "target_style_preservation", "strict_pass",
        "checker_status", "checker_issue_counts", "write_actions", "exposure_and_write_analysis",
        "checker_evidence", "verifier_evidence", "verifier_lost_target_attributes", "detectability",
        "cross_round_cache_reused", "eval_cache_key", "original_output", "trajectory", "score_discrepancies",
    ]
    with (args.output / "per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in case_rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else row.get(key) for key in fields})
    print(json.dumps({"passed": report["passed"], "round_decisions": [{"round": row["generation"], **{mode: row["decisions"][mode]["decision"] for mode in row["decisions"]}} for row in rounds], "validation": [wins, losses, ties], "cases": len(case_rows)}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
