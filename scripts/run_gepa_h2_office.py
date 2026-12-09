"""Run and resume the Office H2 targeted/whole_pack matrix."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_research.common.paths import ROOT
from gepa.engine import read, save
from gepa.types import digest

RUN_DIR = ROOT / "results/gepa-next-round-20261206"
OFFICE = ROOT / "scripts/run_gepa_office.py"


def calibration_gate(path):
    report = read(path)
    sampling, = report["sampling"]["office"]
    seed = sampling["evaluation_seed"]
    expected = "request_seed_v1" if seed is not None else "unseeded_v1"
    band, = (row for row in report["noise_bands"]
             if row["dataset"] == "office" and row["metric"] == "reward")
    if sampling["protocol"] != expected or not report.get("manifest_sha256"):
        raise ValueError("Office H2 requires a calibration report with sampling provenance")
    if band["half_width"] is None or band["valid_pairs"] < band["batch_size"]:
        raise ValueError("Office calibration does not cover one full Office search batch")
    return seed, dict(trigger_valid_fraction=0.5, required_coverage=0.5, max_extra_batches=1,
                      noise_band={"reward": band["half_width"]},
                      calibration_report_sha256=digest(report))


def reconstruct_cost(output):
    search = output / "search"
    if not (search / "eval_cache.json").exists():
        return
    cache = read(search / "eval_cache.json")
    reflection = read(output / "reflection.json") if (output / "reflection.json").exists() else []
    rows = list(cache.values())
    cost = dict(
        task_evaluations=len(rows),
        task_usage={k: {"known_sum": sum(row["score"][k] for row in rows
                                        if row["score"].get(k) is not None),
                        "measured_tasks": sum(row["score"].get(k) is not None for row in rows)}
                    for k in ("input_tokens", "output_tokens", "wall_seconds")},
        reflection_usage=[row.get("usage") for row in reflection],
        attempts=sum(row["score"].get("attempt_count", 1) for row in rows),
        reflection_calls=len(reflection),
        known_cost_usd=sum((row.get("cost") or 0) for row in reflection),
        cost_coverage=(sum(row.get("cost") is not None for row in reflection) / len(reflection))
        if reflection else 0,
    )
    save(search / "search_cost.json", cost)


def run_one(method, seed, task_workers, run_root, evaluation_seed, gate):
    output = run_root / method / f"seed_{seed}"
    if (output / "search/locked_candidate.json").exists():
        protocol = read(output / "protocol.json")
        expected = dict(update_mode=method, seed=seed, evaluation_seed=evaluation_seed,
                        second_batch=gate, budget_checkpoints=[0, 32, 64], eval_budget=64,
                        gate_mode="second_batch", candidates=8, workers=task_workers)
        if any(protocol.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Office H2 protocol differs in {output}; choose a fresh run root")
        if not (output / "search/search_cost.json").exists():
            reconstruct_cost(output)
        return dict(method=method, seed=seed, status="skipped")
    # A cost file without a locked candidate means the search was interrupted;
    # resume from the eval cache and rewrite the cost when it actually finishes.
    stale = output / "search/search_cost.json"
    if stale.exists():
        stale.unlink()
    command = [
        sys.executable, str(OFFICE), "--phase", "search",
        "--output", str(output), "--search-seed", str(seed),
        "--budget", "64", "--candidates", "8", "--gate-mode", "second_batch",
        "--second-batch", json.dumps(gate), "--update-mode", method,
        "--budget-checkpoints", "[0,32,64]", "--workers", str(task_workers),
    ]
    command += ["--unseeded"] if evaluation_seed is None else ["--evaluation-seed", str(evaluation_seed)]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    reconstruct_cost(output)
    return dict(method=method, seed=seed, status="completed" if completed.returncode == 0 else "failed",
                returncode=completed.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", choices=("targeted", "whole_pack"), nargs="+",
                        default=["targeted", "whole_pack"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--run-root", type=Path, default=RUN_DIR / "h2/office")
    parser.add_argument("--calibration-report", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=2, help="concurrent searches")
    parser.add_argument("--task-workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.parallel, args.task_workers) < 1:
        parser.error("parallel and task-workers must be positive")
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        parser.error("methods and seeds must be distinct")
    evaluation_seed, gate = calibration_gate(args.calibration_report)
    jobs = [(method, seed) for method in args.methods for seed in args.seeds]
    results = []
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(run_one, method, seed, args.task_workers, args.run_root, evaluation_seed, gate)
                   for method, seed in jobs]
        for future in futures:
            results.append(future.result())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
