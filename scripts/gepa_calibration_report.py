"""Reconcile the P0 calibration ledger and estimate the training-gate noise band.

The noise band half-width is the preregistered 75th percentile of absolute
batch-mean differences under cluster resampling with random within-pair sign
swaps. Batch sizes follow the search gates: Office 3 tasks, SSB-2 4 tasks.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from agent_research.common.paths import ROOT

RUN_DIR = ROOT / "results/gepa-next-round-20261206"
REPLICATES = 10000
SEED = 20261206
QUANTILE = 0.75
DATASETS = {
    "ssb2": dict(batch=4, metrics=("reward", "modification_accuracy", "regression_accuracy",
                                   "continuous_mean")),
    "office": dict(batch=3, metrics=("reward",)),
}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def load_rows(run_dir, manifest):
    rows = []
    for planned in manifest["executions"]:
        ledger_path = run_dir / "executions" / planned["execution_id"] / "ledger.json"
        ledger = read(ledger_path) if ledger_path.is_file() else {}
        if ledger and planned.get("sampling_protocol"):
            if any(ledger.get(k) != v for k, v in planned.items()):
                raise ValueError(f"Calibration ledger identity mismatch: {ledger_path}")
        result = ledger.get("result")
        attempts = ledger.get("attempts", [])
        last = attempts[-1] if attempts else {}
        artifacts = last.get("artifacts") or {}
        rows.append(dict(
            **{k: planned[k] for k in ("execution_id", "dataset", "task", "cluster", "category",
                                       "repeat", "block", "within_block", "mechanism",
                                       "scoring_protocol")},
            status=last.get("status", "missing"),
            attempts=len(attempts),
            completed=result is not None,
            score=result,
            error=last.get("error"),
            trial_path=artifacts.get("trial_path"),
            trial_started_at=artifacts.get("trial_started_at"),
            run_protocol=artifacts.get("run_protocol"),
            model_requests=artifacts.get("model_requests"),
            model_request_count=artifacts.get("model_request_count"),
            elapsed_seconds=last.get("elapsed_seconds"),
        ))
    return rows


def pair_tables(rows):
    by_task = defaultdict(dict)
    meta = {}
    for row in rows:
        by_task[(row["dataset"], row["task"])][row["repeat"]] = row
        meta[(row["dataset"], row["task"])] = row
    table = []
    for (dataset, task), reps in sorted(by_task.items()):
        first, second = reps.get(1), reps.get(2)
        base = meta[(dataset, task)]
        item = dict(dataset=dataset, task=task, cluster=base["cluster"], category=base["category"],
                    trial_paths={1: (first or {}).get("trial_path"),
                                 2: (second or {}).get("trial_path")},
                    trial_started_at={1: (first or {}).get("trial_started_at"),
                                      2: (second or {}).get("trial_started_at")},
                    status={1: (first or {}).get("status"), 2: (second or {}).get("status")},
                    error={1: (first or {}).get("error"), 2: (second or {}).get("error")},
                    exit_status={r: ((reps.get(r) or {}).get("score") or {}).get("exit_status")
                                 for r in (1, 2)},
                    delivery={r: ((reps.get(r) or {}).get("score") or {}).get("delivery")
                              for r in (1, 2)},
                    exposed_slots={r: ((reps.get(r) or {}).get("score") or {}).get("exposed_slots")
                                   for r in (1, 2)},
                    input_tokens={r: ((reps.get(r) or {}).get("score") or {}).get("input_tokens")
                                  for r in (1, 2)},
                    output_tokens={r: ((reps.get(r) or {}).get("score") or {}).get("output_tokens")
                                   for r in (1, 2)},
                    wall_seconds={r: ((reps.get(r) or {}).get("score") or {}).get("wall_seconds")
                                  for r in (1, 2)},
                    elapsed_seconds={r: (reps.get(r) or {}).get("elapsed_seconds") for r in (1, 2)})
        for metric in DATASETS[dataset]["metrics"]:
            if metric == "continuous_mean":
                values = []
                for row in (first, second):
                    score = (row or {}).get("score") or {}
                    if score.get("modification_accuracy") is None or score.get("regression_accuracy") is None:
                        values.append(None)
                    else:
                        values.append((score["modification_accuracy"] + score["regression_accuracy"]) / 2)
                a, b = values
            else:
                a = ((first or {}).get("score") or {}).get(metric)
                b = ((second or {}).get("score") or {}).get(metric)
            if a is not None and b is not None:
                item[metric] = dict(r1=a, r2=b, delta=b - a, absolute=abs(b - a))
            else:
                item[metric] = dict(r1=a, r2=b, delta=None, absolute=None)
        table.append(item)
    return table


def noise_band(table, dataset, metric, replicates=REPLICATES, seed=SEED):
    config = DATASETS[dataset]
    diffs = {row["task"]: row[metric]["delta"] for row in table
             if row["dataset"] == dataset and row[metric]["delta"] is not None}
    clusters = {row["task"]: row["cluster"] for row in table if row["dataset"] == dataset}
    eligible = sorted(diffs)
    if not eligible:
        return dict(dataset=dataset, metric=metric, valid_pairs=0, batch_size=config["batch"],
                    half_width=None, reason="no jointly scorable pairs")
    cluster_tasks = defaultdict(list)
    for task in eligible:
        cluster_tasks[clusters[task]].append(task)
    cluster_ids = sorted(cluster_tasks)
    rng = Random(seed)
    stats = []
    batch_sizes = []
    for _ in range(replicates):
        sampled_clusters = [rng.choice(cluster_ids) for _ in cluster_ids]
        sampled = [rng.choice(cluster_tasks[cluster]) for cluster in sampled_clusters]
        signed = [diffs[task] * rng.choice((-1, 1)) for task in sampled]
        size = min(config["batch"], len(signed))
        batch = rng.sample(signed, size) if len(signed) > size else signed
        batch_sizes.append(size)
        stats.append(abs(mean(batch)))
    return dict(
        dataset=dataset,
        metric=metric,
        valid_pairs=len(eligible),
        valid_tasks=eligible,
        resample_unit="source_cluster",
        clusters=len(cluster_ids),
        batch_size=config["batch"],
        effective_batch_sizes=sorted(set(batch_sizes)),
        replicates=replicates,
        seed=seed,
        quantile=QUANTILE,
        half_width=quantile(stats, QUANTILE),
        note="random within-pair direction swap under a zero-effect null",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    manifest = read(run_dir / "prepare/calibration_manifest.json")
    rows = load_rows(run_dir, manifest)
    table = pair_tables(rows)
    bands = [noise_band(table, dataset, metric)
             for dataset, config in DATASETS.items() for metric in config["metrics"]]
    denominators = {}
    for dataset in DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset]
        denominators[dataset] = dict(
            planned=len(subset),
            dispatched=sum(r["attempts"] > 0 for r in subset),
            completed=sum(r["completed"] for r in subset),
            verifier_measured=sum(bool(r["completed"] and r["score"]["status"] == "completed"
                                       and r["score"]["reward"] is not None) for r in subset),
            protocol_zero=sum(bool(r["completed"] and r["score"]["status"] == "completed"
                                   and r["score"]["reward"] == 0) for r in subset),
            infrastructure_missing=sum(r["status"] != "completed" for r in subset),
            jointly_scorable_pairs=sum(
                all(r["completed"] and r["score"]["reward"] is not None
                    for r in subset if r["task"] == task)
                for task in {r["task"] for r in subset}),
            tasks=len({r["task"] for r in subset}),
        )
    identical_chain = [dict(dataset=row["dataset"], task=row["task"],
                            trial_paths=row["trial_paths"], trial_started_at=row["trial_started_at"])
                       for row in table
                       if row.get("reward") and row["reward"]["delta"] == 0]
    payload = dict(
        generated_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        denominators=denominators,
        manifest_sha256=manifest.get("manifest_sha256"),
        sampling={dataset: [
            dict(evaluation_seed=seed, protocol=protocol) for protocol, seed in sorted(
                {(r.get("sampling_protocol") or "legacy_unverified", r.get("evaluation_seed"))
                 for r in manifest["executions"] if r["dataset"] == dataset}, key=repr)
        ] for dataset in DATASETS},
        pairs=table,
        noise_bands=bands,
        zero_difference_pairs=identical_chain,
        caveats=[
            "Eight clusters support pilot diagnostics; tail quantiles and formal sample sizes remain uncertain.",
            "A zero difference is retained only if the two execution chains have distinct trial paths and timestamps.",
            "The noise band is conditional on the chosen metrics and observed valid pairs.",
        ],
    )
    save(run_dir / "calibration/calibration_report.json", payload)
    save(run_dir / "calibration/denominators.json", denominators)
    print(json.dumps(dict(denominators=denominators, noise_bands=bands), indent=2))


if __name__ == "__main__":
    main()
