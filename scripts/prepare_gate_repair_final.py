"""Select only admitted routes and lock the paired 12-task final plan."""

import argparse
import json
from pathlib import Path
import subprocess

from agent_research.common.paths import ROOT


def load(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    search = root / "search_seed43/seed_43/A/search"
    deployment_path = search / "deployment_admission.json"
    g_admission = load(deployment_path) if deployment_path.is_file() else {
        "admitted": False, "reasons": ["search_missing_or_incomplete"]
    }
    development_path = root / "development/development_decision.json"
    r_admission = load(development_path) if development_path.is_file() else {
        "admitted": False, "decision": "development_missing_or_incomplete"
    }
    arms = {"B": {"mechanism": "A", "candidate": None}}
    if g_admission.get("admitted"):
        arms["G"] = {"mechanism": "A", "candidate": str(search / "locked_candidate.json")}
    if r_admission.get("admitted"):
        arms["R"] = {"mechanism": "R", "candidate": None}
    admission = {
        "G": g_admission,
        "R": {"admitted": r_admission.get("admitted"), "decision": r_admission.get("decision")},
        "selected_arms": list(arms),
        "final_task_count": 12,
        "shared_baseline": len(arms) > 1,
    }
    (root / "final_admission.json").write_text(json.dumps(admission, indent=2) + "\n")
    (root / "final_arms.json").write_text(json.dumps(arms, indent=2) + "\n")
    if len(arms) == 1:
        (root / "final/SKIPPED.json").parent.mkdir(parents=True, exist_ok=True)
        (root / "final/SKIPPED.json").write_text(json.dumps({"reason": "no_route_admitted", "admission": admission}, indent=2) + "\n")
        print(json.dumps(admission, indent=2))
        return
    normal = 12 * len(arms)
    command = [
        str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/run_gepa_final_eval.py"),
        "--dataset", "atomic", "--experiment-config", str(ROOT / "configs/experiments/gepa_gate_repair_eval_qwen9b.yaml"),
        "--dataset-root", str(ROOT / "datasets/atomic-workbook-heldout-v1"),
        "--split-file", str(root / "locked_final_split.json"), "--arms", str(root / "final_arms.json"),
        "--output", str(root / "final"), "--workers", "12", "--max-attempts", "2",
        "--max-dispatches", str(normal + 4), "--timebox-minutes", "60",
    ]
    admission["normal_dispatches"] = normal
    admission["physical_dispatch_cap_including_shared_retries"] = normal + 4
    admission["plan_command"] = command
    (root / "final_admission.json").write_text(json.dumps(admission, indent=2) + "\n")
    subprocess.run(command, cwd=ROOT, check=True)
    plan = load(root / "final/locked_plan.json")
    if len(plan["rows"]) != normal or plan.get("zero_dose_deployment"):
        raise RuntimeError("Final plan does not match admitted arms")
    print(json.dumps(admission, indent=2))


if __name__ == "__main__":
    main()
