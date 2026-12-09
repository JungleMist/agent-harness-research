"""Compare H1 strict (G1) and second-batch (G2) development searches."""
import argparse
import json
from pathlib import Path
from statistics import mean

from agent_research.common.paths import ROOT

RUN_DIR = ROOT / "results/gepa-next-round-20261206"


def read(path):
    return json.loads(Path(path).read_text())


def search_dir(path, dataset):
    return Path(path) / (f"seed_42/A/search" if dataset == "ssb2" else "search")


def candidate_table(directory):
    matrix = read(directory / "validation_matrix.json")
    candidates = {}
    for candidate, rows in matrix.items():
        scores = list(rows.values())
        values = {}
        for metric in ("reward", "modification_accuracy", "regression_accuracy"):
            measured = [s[metric] for s in scores if s.get(metric) is not None]
            values[metric] = mean(measured) if measured else None
        continuous = [
            (s["modification_accuracy"] + s["regression_accuracy"]) / 2
            for s in scores
            if s.get("modification_accuracy") is not None and s.get("regression_accuracy") is not None
        ]
        values["continuous_mean"] = mean(continuous) if continuous else None
        values["coverage"] = len(scores) / len(next(iter(matrix.values())))
        values["tasks"] = len(scores)
        candidates[candidate] = values
    return candidates, matrix


def summarise(label, path, dataset):
    directory = search_dir(path, dataset)
    locked = read(directory / "locked_candidate.json")
    matrix = read(directory / "validation_matrix.json")
    candidates, _ = candidate_table(directory)
    state = read(directory / "search_state.json")
    cost = read(directory / "search_cost.json") if (directory / "search_cost.json").exists() else {}
    return dict(
        label=label,
        path=str(path),
        search_dir=str(directory),
        locked_id=locked.get("id"),
        locked_sha256=locked.get("sha256"),
        candidates=candidates,
        matrix=matrix,
        accepted=[c["id"] for c in state.get("accepted", [])],
        rounds=len(state.get("rounds", [])),
        statuses=[r.get("status") for r in state.get("rounds", [])],
        gate_events=[{k: r.get("gate", {}).get(k) for k in
                      ("trigger_reasons", "first_valid_fraction", "combined_coverage", "decision")}
                     for r in state.get("rounds", []) if r.get("gate")],
        task_evaluations=cost.get("task_evaluations"),
        reflection_calls=cost.get("reflection_calls"),
        known_cost_usd=cost.get("known_cost_usd"),
    )


def mean_metric(matrix, candidate, metric, tasks=None):
    rows = matrix.get(candidate)
    if not rows:
        return None
    if tasks is not None:
        rows = {t: s for t, s in rows.items() if t in tasks}
    values = [row[metric] for row in rows.values() if row.get(metric) is not None]
    return mean(values) if values else None


def mean_continuous(matrix, candidate, tasks=None):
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


def compare(g1, g2, dataset):
    primary = "reward"
    m1, m2 = g1["matrix"], g2["matrix"]
    lock1, lock2 = g1["locked_id"], g2["locked_id"]
    branch1_tasks = set(m1.get(lock1, {})) & set(m1.get("c0", {}))
    branch2_tasks = set(m2.get(lock2, {})) & set(m2.get("c0", {}))
    common = (set(m1.get(lock1, {})) & set(m1.get("c0", {}))
              & set(m2.get(lock2, {})) & set(m2.get("c0", {})))
    def diff(table, locked, base, metric, tasks):
        a, b = mean_metric(table, locked, metric, tasks), mean_metric(table, base, metric, tasks)
        return None if a is None or b is None else a - b
    primary_gain = {
        "g1_vs_c0": diff(m1, lock1, "c0", primary, branch1_tasks),
        "g2_vs_c0": diff(m2, lock2, "c0", primary, branch2_tasks),
        "g2_vs_g1": (mean_metric(m2, lock2, primary, common)
                     - mean_metric(m1, lock1, primary, common))
        if common and mean_metric(m2, lock2, primary, common) is not None
        and mean_metric(m1, lock1, primary, common) is not None else None,
    }
    continuous = {
        "g1_vs_c0": None,
        "g2_vs_c0": None,
        "g2_vs_g1": None,
    }
    a, b = mean_continuous(m1, lock1, branch1_tasks), mean_continuous(m1, "c0", branch1_tasks)
    if a is not None and b is not None:
        continuous["g1_vs_c0"] = a - b
    a, b = mean_continuous(m2, lock2, branch2_tasks), mean_continuous(m2, "c0", branch2_tasks)
    if a is not None and b is not None:
        continuous["g2_vs_c0"] = a - b
    a, b = mean_continuous(m2, lock2, common), mean_continuous(m1, lock1, common)
    if a is not None and b is not None:
        continuous["g2_vs_g1"] = a - b
    return dict(
        dataset=dataset,
        primary_metric=primary,
        branch1_tasks=len(branch1_tasks),
        branch2_tasks=len(branch2_tasks),
        common_tasks=len(common),
        primary_gain_pp={k: (None if v is None else 100 * v) for k, v in primary_gain.items()},
        continuous_gain_pp={k: (None if v is None else 100 * v) for k, v in continuous.items()},
        g1={k: v for k, v in g1.items() if k != "matrix"},
        g2={k: v for k, v in g2.items() if k != "matrix"},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--dataset", choices=("ssb2", "office"), required=True)
    parser.add_argument("--g1", type=Path, required=True)
    parser.add_argument("--g2", type=Path, required=True)
    parser.add_argument("--adoption-gain-pp", type=float, default=5.0)
    parser.add_argument("--regression-noninferiority-pp", type=float, default=-5.0)
    args = parser.parse_args()
    g1 = summarise("G1-strict", args.g1, args.dataset)
    g2 = summarise("G2-second-batch", args.g2, args.dataset)
    result = compare(g1, g2, args.dataset)
    primary_gain = result["primary_gain_pp"]["g2_vs_g1"]
    regression_gain = None
    if g2["locked_id"]:
        tasks = set(g2["matrix"].get(g2["locked_id"], {})) & set(g2["matrix"].get("c0", {}))
        g2reg = mean_metric(g2["matrix"], g2["locked_id"], "regression_accuracy", tasks)
        g2c0 = mean_metric(g2["matrix"], "c0", "regression_accuracy", tasks)
        if g2reg is not None and g2c0 is not None:
            regression_gain = 100 * (g2reg - g2c0)
    adopted = bool(
        primary_gain is not None and primary_gain >= args.adoption_gain_pp
        and (regression_gain is None or regression_gain >= args.regression_noninferiority_pp)
    )
    result["decision"] = dict(
        adoption_gain_pp=args.adoption_gain_pp,
        regression_noninferiority_pp=args.regression_noninferiority_pp,
        g2_primary_gain_over_g1_pp=primary_gain,
        g2_regression_vs_c0_pp=regression_gain,
        adopted_gate="G2" if adopted else "G1",
        note="G2 is adopted only with the predeclared validation gain and regression protection.",
    )
    out = args.run_dir.resolve() / "h1" / f"{args.dataset}_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["decision"], indent=2))


if __name__ == "__main__":
    main()
