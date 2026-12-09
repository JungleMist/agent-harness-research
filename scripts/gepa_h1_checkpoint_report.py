"""Compare H1 branches at a common budget checkpoint, including half budget."""
import argparse
import json
from pathlib import Path
from statistics import mean

from agent_research.common.paths import ROOT
from gepa.types import digest

RUN_DIR = ROOT / "results/gepa-next-round-20261206"


def read(path):
    return json.loads(Path(path).read_text())


def cache_key(config_hash, seed, candidate_sha, task):
    return digest([config_hash, seed, candidate_sha, task])


def load_branch(output, checkpoint):
    output = Path(output)
    protocol = read(output / "run_protocol.json")
    config_hash = digest([protocol, "A"])
    search = output / "seed_42/A/search"
    cache = read(search / "eval_cache.json")
    checkpoint_file = search / "checkpoints" / f"dose_{checkpoint}.json"
    candidate = read(checkpoint_file)
    split = read(output / "split_manifest.json")
    tasks = split["val_active"]
    rows = {}
    for task in tasks:
        record = cache.get(cache_key(config_hash, 42, candidate["sha256"], task))
        if record:
            rows[task] = record["score"]
    c0 = next((c for c in read(search / "search_state.json")["accepted"] if c["id"] == "c0"), None)
    c0_rows = {}
    if c0:
        for task in tasks:
            record = cache.get(cache_key(config_hash, 42, c0["sha256"], task))
            if record:
                c0_rows[task] = record["score"]
    return dict(output=str(output), checkpoint=checkpoint, candidate=candidate,
                rows=rows, c0=c0, c0_rows=c0_rows,
                state=read(search / "search_state.json"), search=str(search))


def mean_metric(rows, tasks, metric):
    values = [rows[t][metric] for t in tasks if t in rows and rows[t].get(metric) is not None]
    return mean(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1", type=Path, required=True)
    parser.add_argument("--g2", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=("half", "full"), default="half")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    g1, g2 = load_branch(args.g1, args.checkpoint), load_branch(args.g2, args.checkpoint)
    common = sorted(set(g1["rows"]) & set(g2["rows"]))
    result = dict(
        dataset="ssb2", checkpoint=args.checkpoint,
        g1=dict(candidate=g1["candidate"]["id"], sha256=g1["candidate"]["sha256"],
                valid=len(g1["rows"]), rounds=len(g1["state"]["rounds"]),
                accepted=[c["id"] for c in g1["state"]["accepted"]]),
        g2=dict(candidate=g2["candidate"]["id"], sha256=g2["candidate"]["sha256"],
                valid=len(g2["rows"]), rounds=len(g2["state"]["rounds"]),
                accepted=[c["id"] for c in g2["state"]["accepted"]]),
        common_tasks=len(common),
        means={},
        deltas_pp={},
    )
    for metric in ("reward", "modification_accuracy", "regression_accuracy"):
        g1m, g2m = mean_metric(g1["rows"], common, metric), mean_metric(g2["rows"], common, metric)
        result["means"][metric] = dict(g1=g1m, g2=g2m)
        result["deltas_pp"][metric] = None if g1m is None or g2m is None else 100 * (g2m - g1m)
    c0_g1 = mean_metric(g1["c0_rows"], common, "reward")
    c0_g2 = mean_metric(g2["c0_rows"], common, "reward")
    result["c0_reward"] = dict(g1=c0_g1, g2=c0_g2)
    result["decision"] = dict(
        budget_checkpoint=args.checkpoint,
        g2_minus_g1_reward_pp=result["deltas_pp"]["reward"],
        note="Common-budget checkpoint comparison; validation panel is not held-out.",
    )
    out = args.run_dir.resolve() / "h1" / f"ssb2_comparison_{args.checkpoint}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["decision"], indent=2))


if __name__ == "__main__":
    main()
