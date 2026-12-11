"""Replay atomic_grade and task-visible diagnostics on historical 12 held-out workbooks."""
import argparse
import json
from pathlib import Path
from statistics import mean

from agent_research.benchmarks.adapters.workbook_tasks import common

common.workbook_library()
from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import (
    equivalent,
    measure_detailed,
)
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.diagnostics import derive_task_visible_diagnostics

common.workbook_library()
from openpyxl import load_workbook

HISTORICAL_HELD_OUT_DIR = Path(
    "/home/sujunhang/agent-harness-research/results/gepa-instructexcel-qwen4b-featherless-20261208/"
    "seed_42/A/trials/held_out/4810de946f1279c66ca56af9d62d6a8562557e9d19b63b4aa1dc05eb28be725d/batch/tasks"
)
HISTORICAL_SCORES = Path(
    "/home/sujunhang/agent-harness-research/results/gepa-instructexcel-qwen4b-featherless-20261208/"
    "seed_42/A/held_out/0ae4c5c80286cd4d0f06fe3a605fcc6f95195c88f4e461f93a33d9e24a2ddb2d.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/instructexcel-workbook-atomic")
    parser.add_argument("--trials-dir", type=Path, default=HISTORICAL_HELD_OUT_DIR)
    parser.add_argument("--archived-scores", type=Path, default=HISTORICAL_SCORES)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/offline_verification/day1_historical_grading_replay.json",
    )
    args = parser.parse_args()

    archived = json.loads(args.archived_scores.read_text())
    rows = []
    for task_id in sorted(archived):
        task_dir = args.dataset / task_id
        trial_task_dir = args.trials_dir / task_id
        outputs = sorted(trial_task_dir.glob("jobs/*/*/artifacts/submission/output.xlsx"))
        if len(outputs) != 1:
            raise FileNotFoundError(f"Expected 1 output.xlsx for {task_id}, found {len(outputs)}")
        expected = load_workbook(task_dir / "tests/expected.xlsx")
        actual = load_workbook(outputs[0])
        spec = json.loads((task_dir / "tests/target.json").read_text())
        reward = float(int(equivalent(expected, actual)))
        details = measure_detailed(expected, actual, spec)
        if reward:
            details["modification_accuracy"] = 1.0
            details["regression_accuracy"] = 1.0
            details["target_style_preservation"] = 1.0
            details["lost_target_attributes"] = []
        instruction_text = (task_dir / "instruction.md").read_text()
        diag = list(derive_task_visible_diagnostics(task_dir, trial_task_dir, instruction_text, "delivered"))
        old = archived[task_id]
        parity = (
            reward == old["reward"]
            and abs(details["modification_accuracy"] - old["modification_accuracy"]) < 1e-9
            and abs(details["regression_accuracy"] - old["regression_accuracy"]) < 1e-9
        )
        rows.append({
            "task_id": task_id,
            "archived_reward": old["reward"],
            "replayed_reward": reward,
            "archived_modification_accuracy": old["modification_accuracy"],
            "replayed_modification_accuracy": details["modification_accuracy"],
            "archived_regression_accuracy": old["regression_accuracy"],
            "replayed_regression_accuracy": details["regression_accuracy"],
            "target_style_preservation": details["target_style_preservation"],
            "lost_target_attributes": details["lost_target_attributes"],
            "task_visible_diagnostics": diag,
            "parity_ok": parity,
        })

    font_failures = [r for r in rows if r["task_id"] in ("ie-04454", "ie-06201", "ie-06924")]
    passes = [r for r in rows if r["replayed_reward"] == 1.0]
    summary = {
        "tasks": len(rows),
        "all_parity_ok": all(r["parity_ok"] for r in rows),
        "strict_pass_count": len(passes),
        "mean_modification_accuracy": mean(r["replayed_modification_accuracy"] for r in rows),
        "mean_regression_accuracy": mean(r["replayed_regression_accuracy"] for r in rows),
        "mean_target_style_preservation": mean(r["target_style_preservation"] for r in rows),
        "font_failures_zero_target_preservation": all(
            r["target_style_preservation"] == 0.0
            and "target_font_other_attributes_overwritten" in r["task_visible_diagnostics"]
            for r in font_failures
        ),
        "passes_full_target_preservation": all(r["target_style_preservation"] == 1.0 for r in passes),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    common.dump(args.output, summary)
    if not (summary["all_parity_ok"] and summary["font_failures_zero_target_preservation"] and summary["passes_full_target_preservation"]):
        raise RuntimeError(f"Historical replay verification failed: {summary}")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
