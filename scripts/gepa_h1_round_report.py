"""Compare H1 branches at a common proposal-round budget using accepted candidates."""
import argparse
import json
from pathlib import Path
from statistics import mean

from agent_research.common.paths import ROOT
from gepa.types import digest

RUN_DIR = ROOT / "results/gepa-next-round-20261206"


def read(path):
    return json.loads(Path(path).read_text())


def branch_scores(output, rounds):
    output = Path(output)
    protocol = read(output / "run_protocol.json")
    config_hash = digest([protocol, "A"])
    search = output / "seed_42/A/search"
    cache = read(search / "eval_cache.json")
    split = read(output / "split_manifest.json")
    state = read(search / "search_state.json")
    accepted = [c for c in state["accepted"] if c.get("generation", 0) <= rounds]
    candidates = {}
    for candidate in accepted:
        rows = {}
        for task in split["val_active"]:
            record = cache.get(digest([config_hash, 42, candidate["sha256"], task]))
            if record:
                rows[task] = record["score"]
        if not rows:
            continue
        reward = mean(row["reward"] for row in rows.values() if row.get("reward") is not None) \
            if any(row.get("reward") is not None for row in rows.values()) else None
        continuous = [
            (row["modification_accuracy"] + row["regression_accuracy"]) / 2
            for row in rows.values()
            if row.get("modification_accuracy") is not None
            and row.get("regression_accuracy") is not None
        ]
        candidates[candidate["id"]] = dict(
            record=candidate, rows=rows,
            reward=reward, continuous_mean=mean(continuous) if continuous else None,
            length=sum(len(text) for text in candidate["slots"].values()),
        )
    best_id = max(candidates, key=lambda cid: (candidates[cid]["reward"] or 0,
                                               candidates[cid]["continuous_mean"] or 0,
                                               -candidates[cid]["length"],
                                               -candidates[cid]["record"].get("generation", 0)))
    return dict(output=str(output), rounds=len(state["rounds"]), candidates=candidates,
                best_id=best_id, accepted=[c["id"] for c in state["accepted"]])


def compare(g1, g2):
    left, right = g1["candidates"][g1["best_id"]], g2["candidates"][g2["best_id"]]
    common = sorted(set(left["rows"]) & set(right["rows"]))
    result = dict(
        g1_best=g1["best_id"], g2_best=g2["best_id"],
        g1_accepted=g1["accepted"], g2_accepted=g2["accepted"],
        g1_rounds=g1["rounds"], g2_rounds=g2["rounds"],
        common_tasks=len(common), means={}, deltas_pp={},
    )
    for metric in ("reward", "modification_accuracy", "regression_accuracy"):
        a = [left["rows"][t][metric] for t in common if left["rows"][t].get(metric) is not None]
        b = [right["rows"][t][metric] for t in common if right["rows"][t].get(metric) is not None]
        result["means"][metric] = dict(g1=mean(a) if a else None, g2=mean(b) if b else None)
        result["deltas_pp"][metric] = (100 * (mean(b) - mean(a))
                                       if a and b else None)
    left_cont = [((left["rows"][t]["modification_accuracy"] + left["rows"][t]["regression_accuracy"]) / 2)
                 for t in common if left["rows"][t].get("modification_accuracy") is not None
                 and left["rows"][t].get("regression_accuracy") is not None]
    right_cont = [((right["rows"][t]["modification_accuracy"] + right["rows"][t]["regression_accuracy"]) / 2)
                  for t in common if right["rows"][t].get("modification_accuracy") is not None
                  and right["rows"][t].get("regression_accuracy") is not None]
    result["continuous_mean"] = dict(
        g1=mean(left_cont) if left_cont else None,
        g2=mean(right_cont) if right_cont else None,
        delta_pp=100 * (mean(right_cont) - mean(left_cont)) if left_cont and right_cont else None,
    )
    result["decision"] = dict(
        common_round_budget=True,
        note="Both branches compared at the same proposal-round budget; validation is not held-out.",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1", type=Path, required=True)
    parser.add_argument("--g2", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    result = compare(branch_scores(args.g1, args.rounds), branch_scores(args.g2, args.rounds))
    out = args.run_dir.resolve() / "h1" / f"ssb2_comparison_round{args.rounds}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
