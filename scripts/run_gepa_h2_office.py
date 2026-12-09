"""Run and resume the Office H2 targeted/whole_pack matrix."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_research.common.paths import ROOT
from gepa.engine import read

RUN_DIR = ROOT / "results/gepa-next-round-20261206"
OFFICE = ROOT / "scripts/run_gepa_office.py"
GATE = dict(trigger_valid_fraction=0.5, required_coverage=0.5, max_extra_batches=1,
            noise_band={"reward": 0.17776666666666663})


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
    (search / "search_cost.json").write_text(json.dumps(cost, indent=2) + "\n")


def run_one(method, seed, task_workers, run_root):
    output = run_root / method / f"seed_{seed}"
    if (output / "search/locked_candidate.json").exists():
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
        "--output", str(output), "--search-seed", str(seed), "--evaluation-seed", "42",
        "--budget", "64", "--candidates", "8", "--gate-mode", "second_batch",
        "--second-batch", json.dumps(GATE), "--update-mode", method,
        "--budget-checkpoints", "[0,32,64]", "--workers", str(task_workers),
    ]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    reconstruct_cost(output)
    return dict(method=method, seed=seed, status="completed" if completed.returncode == 0 else "failed",
                returncode=completed.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["targeted", "whole_pack"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--run-root", type=Path, default=RUN_DIR / "h2/office")
    parser.add_argument("--parallel", type=int, default=2, help="concurrent searches")
    parser.add_argument("--task-workers", type=int, default=2)
    args = parser.parse_args()
    jobs = [(method, seed) for method in args.methods for seed in args.seeds]
    results = []
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(run_one, method, seed, args.task_workers, args.run_root)
                   for method, seed in jobs]
        for future in futures:
            results.append(future.result())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
