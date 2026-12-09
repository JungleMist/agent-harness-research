"""Summarise H2 targeted-vs-whole-pack budget curves and slot exposure."""
import argparse
import json
from pathlib import Path
from statistics import mean

from agent_research.common.paths import ROOT

RUN_DIR = ROOT / "results/gepa-next-round-20261206"


def read(path):
    return json.loads(Path(path).read_text())


def load_run(path):
    path = Path(path)
    search = path / "search" if (path / "search").is_dir() else path
    if not (search / "locked_candidate.json").exists() or not (search / "validation_matrix.json").exists():
        return None
    locked = read(search / "locked_candidate.json")
    matrix = read(search / "validation_matrix.json")
    state = read(search / "search_state.json")
    cache = read(search / "eval_cache.json") if (search / "eval_cache.json").exists() else {}
    cost_path = search / "search_cost.json"
    if cost_path.exists():
        cost = read(cost_path)
    else:
        entries = list(cache.values())
        cost = dict(task_evaluations=len(entries), reflection_calls=None)
    checkpoints = {}
    budget_dir = search / "checkpoints" / "budget"
    if budget_dir.is_dir():
        for file in sorted(budget_dir.glob("*.json")):
            record = read(file)
            checkpoints[file.stem] = dict(
                candidate=record["candidate"]["id"],
                candidate_sha256=record["candidate"]["sha256"],
                billed_task_evaluations=record["billed_task_evaluations"],
                observed_at=record.get("observed_at"),
            )
    return dict(
        path=str(path),
        locked=locked,
        matrix=matrix,
        accepted=[c["id"] for c in state.get("accepted", [])],
        rounds=len(state.get("rounds", [])),
        statuses=[r.get("status") for r in state.get("rounds", [])],
        gate_events=[r.get("gate", {}) for r in state.get("rounds", []) if r.get("gate")],
        checkpoints=checkpoints,
        task_evaluations=cost.get("task_evaluations"),
        reflection_calls=cost.get("reflection_calls"),
        known_cost_usd=cost.get("known_cost_usd"),
        exposed={},
    )


def metric_mean(matrix, candidate, metric, tasks=None):
    rows = matrix.get(candidate)
    if not rows:
        return None
    if tasks is not None:
        rows = {t: s for t, s in rows.items() if t in tasks}
    values = [row[metric] for row in rows.values() if row.get(metric) is not None]
    return mean(values) if values else None


def continuous_mean(matrix, candidate, tasks=None):
    rows = matrix.get(candidate)
    if not rows:
        return None
    if tasks is not None:
        rows = {t: s for t, s in rows.items() if t in tasks}
    values = [
        (row["modification_accuracy"] + row["regression_accuracy"]) / 2
        for row in rows.values()
        if row.get("modification_accuracy") is not None and row.get("regression_accuracy") is not None
    ]
    return mean(values) if values else None


def slot_exposure(path, dataset):
    search = Path(path) / "search" if (Path(path) / "search").is_dir() else Path(path)
    cache = read(search / "eval_cache.json") if (search / "eval_cache.json").exists() else {}
    counts = {}
    totals = 0
    for row in cache.values():
        score = row["score"]
        totals += 1
        for slot in score.get("exposed_slots") or []:
            counts[slot] = counts.get(slot, 0) + 1
    pool = read(search / "candidate_pool.json") if (search / "candidate_pool.json").exists() else {}
    changed = {}
    for candidate in pool.get("accepted", []):
        for slot in candidate.get("updated_slots") or []:
            changed[slot] = changed.get(slot, 0) + 1
    return dict(
        evaluations=totals,
        exposed_counts=counts,
        exposure_rate={k: v / totals for k, v in counts.items()} if totals else {},
        changed_candidate_counts=changed,
    )


def checkpoint_candidate(run, checkpoint):
    if checkpoint == "end":
        return run["locked"]["id"]
    record = run["checkpoints"].get(str(checkpoint))
    if record and (checkpoint == 0 or record["observed_at"] is not None):
        return record["candidate"]
    return None


def paired_tasks(left, right, *metrics):
    return {task for task in left.keys() & right.keys()
            if all(left[task].get(metric) is not None and right[task].get(metric) is not None
                   for metric in metrics)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--dataset", choices=("ssb2", "office"), required=True)
    parser.add_argument("--h2-dir", type=Path, help="root containing targeted/ and whole_pack/")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--budgets", type=int, nargs="+", default=[0, 32, 64])
    args = parser.parse_args()
    root = (args.h2_dir or (args.run_dir / "h2" / args.dataset)).resolve()
    methods = ("targeted", "whole_pack")
    runs = {}
    for method in methods:
        for seed in args.seeds:
            if args.dataset == "ssb2":
                path = root / method / f"seed_{seed}" / "A"
            else:
                path = root / method / f"seed_{seed}"
            if not (path / "search").is_dir() and not path.is_dir():
                continue
            run = load_run(path)
            if run is not None:
                runs[(method, seed)] = run
    metric = "reward" if args.dataset == "office" else "reward"
    comparisons = {}
    for seed in args.seeds:
        targeted, whole = runs.get(("targeted", seed)), runs.get(("whole_pack", seed))
        if not targeted or not whole:
            continue
        per_budget = {}
        for budget in args.budgets + ["end"]:
            tc = checkpoint_candidate(targeted, budget)
            wc = checkpoint_candidate(whole, budget)
            left = targeted["matrix"].get(tc, {})
            right = whole["matrix"].get(wc, {})
            common = paired_tasks(left, right, metric)
            continuous = paired_tasks(left, right, "modification_accuracy", "regression_accuracy")
            tm = metric_mean(targeted["matrix"], tc, metric, common)
            wm = metric_mean(whole["matrix"], wc, metric, common)
            tcm = continuous_mean(targeted["matrix"], tc, continuous)
            wcm = continuous_mean(whole["matrix"], wc, continuous)
            per_budget[str(budget)] = dict(
                targeted_candidate=tc, whole_candidate=wc, common_tasks=len(common),
                common_continuous_tasks=len(continuous),
                targeted_billed=targeted["checkpoints"].get(str(budget), {}).get("billed_task_evaluations"),
                whole_billed=whole["checkpoints"].get(str(budget), {}).get("billed_task_evaluations"),
                targeted_mean=tm, whole_mean=wm,
                targeted_minus_whole_pp=None if tm is None or wm is None else 100 * (tm - wm),
                targeted_continuous=tcm, whole_continuous=wcm,
                targeted_minus_whole_continuous_pp=None if tcm is None or wcm is None else 100 * (tcm - wcm),
            )
        comparisons[str(seed)] = per_budget
    aggregate = {}
    for budget in map(str, args.budgets + ["end"]):
        values = [row[budget]["targeted_minus_whole_pp"] for row in comparisons.values()
                  if row.get(budget, {}).get("targeted_minus_whole_pp") is not None]
        continuous = [row[budget]["targeted_minus_whole_continuous_pp"] for row in comparisons.values()
                      if row.get(budget, {}).get("targeted_minus_whole_continuous_pp") is not None]
        aggregate[budget] = dict(
            seeds=len(values),
            mean_pp=mean(values) if values else None,
            range_pp=[min(values), max(values)] if values else None,
            continuous_seeds=len(continuous),
            continuous_mean_pp=mean(continuous) if continuous else None,
            continuous_range_pp=[min(continuous), max(continuous)] if continuous else None,
        )
    result = dict(
        dataset=args.dataset,
        metric=metric,
        methods=list(methods),
        runs={f"{m}:{s}": {k: v for k, v in run.items() if k != "matrix"} for (m, s), run in runs.items()},
        slot_exposure={f"{m}:{s}": slot_exposure(
            (root / m / f"seed_{s}" / ("A" if args.dataset == "ssb2" else "")).resolve(), args.dataset)
            for (m, s) in runs},
        comparisons=comparisons,
        aggregate=aggregate,
    )
    out = args.run_dir.resolve() / "h2" / f"{args.dataset}_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(aggregate=aggregate, runs={k: {"locked": v["locked"]["id"],
                                                         "evaluations": v["task_evaluations"]}
                                                    for k, v in result["runs"].items()}), indent=2))


if __name__ == "__main__":
    main()
