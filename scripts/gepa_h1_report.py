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


def paired_gain(left, right, *metrics, eligible=None):
    tasks = left.keys() & right.keys()
    if eligible is not None:
        tasks &= eligible
    tasks = {task for task in tasks if all(
        left[task].get(key) is not None and right[task].get(key) is not None for key in metrics
    )}
    delta = mean(mean(right[task][key] - left[task][key] for key in metrics)
                 for task in tasks) if tasks else None
    return len(tasks), 100 * delta if delta is not None else None


def compare(g1, g2, dataset):
    m1, m2 = g1["matrix"], g2["matrix"]
    base1, base2 = m1.get("c0", {}), m2.get("c0", {})
    selected1, selected2 = m1.get(g1["locked_id"], {}), m2.get(g2["locked_id"], {})
    common = base1.keys() & base2.keys()
    pairs = dict(
        g1_vs_c0=(base1, selected1, None),
        g2_vs_c0=(base2, selected2, None),
        g2_vs_g1=(selected1, selected2, common),
    )
    reward = {label: paired_gain(left, right, "reward", eligible=eligible)
              for label, (left, right, eligible) in pairs.items()}
    continuous = {label: paired_gain(left, right, "modification_accuracy", "regression_accuracy",
                                    eligible=eligible)
                  for label, (left, right, eligible) in pairs.items()}
    return dict(
        dataset=dataset,
        primary_metric="reward",
        branch1_tasks=reward["g1_vs_c0"][0],
        branch2_tasks=reward["g2_vs_c0"][0],
        common_tasks=reward["g2_vs_g1"][0],
        continuous_pairs={key: value[0] for key, value in continuous.items()},
        primary_gain_pp={key: value[1] for key, value in reward.items()},
        continuous_gain_pp={key: value[1] for key, value in continuous.items()},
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
    regression_pairs, regression_gain = paired_gain(
        g2["matrix"].get("c0", {}), g2["matrix"].get(g2["locked_id"], {}), "regression_accuracy",
    )
    protect = args.dataset == "office" or (
        regression_gain is not None and regression_gain >= args.regression_noninferiority_pp
    )
    adopted = primary_gain is not None and primary_gain >= args.adoption_gain_pp and protect
    result["decision"] = dict(
        adoption_gain_pp=args.adoption_gain_pp,
        regression_noninferiority_pp=args.regression_noninferiority_pp,
        g2_primary_gain_over_g1_pp=primary_gain,
        g2_regression_vs_c0_pp=regression_gain,
        regression_pairs=regression_pairs,
        adopted_gate="G2" if adopted else "G1",
        note="G2 is adopted only with the predeclared validation gain and regression protection.",
    )
    out = args.run_dir.resolve() / "h1" / f"{args.dataset}_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["decision"], indent=2))


if __name__ == "__main__":
    main()
