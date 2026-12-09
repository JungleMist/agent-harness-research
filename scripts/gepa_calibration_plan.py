"""Build the read-only P0 calibration dispatch plan for SSB-2 and Office.

The plan fixes eight training tasks per dataset, two independent executions per
task, and distinct execution identifiers. It never launches a run. Use
``--summary`` for counts and the default mode for the per-execution plan.
"""
import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

import yaml

from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.manifest import SEED
from gepa.types import digest

PLAN_SEED = 20261206
REPS = (1, 2)


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def load_split(path, keys):
    data = json.loads(path.read_text())
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError(f"{path} lacks split keys: {missing}")
    return data


def stratified_clusters(train_tasks, tasks, categories, count, rng):
    """Allocate cluster slots by training-task proportions with largest remainders."""
    totals = Counter(tasks[t]["category"] for t in train_tasks)
    quotas = {c: count * totals[c] / sum(totals.values()) for c in totals}
    floors = {c: int(quotas[c]) for c in quotas}
    left = count - sum(floors.values())
    for category in sorted(quotas, key=lambda c: (-(quotas[c] - floors[c]), c))[:left]:
        floors[category] += 1
    selected = []
    for category in sorted(categories):
        cluster_ids = sorted(categories[category])
        selected.extend((category, c) for c in rng.sample(cluster_ids, floors[category]))
    return selected


def select_ssb(split):
    tasks = split["tasks"]
    by_category = defaultdict(set)
    task_by_cluster = defaultdict(list)
    for task in split["train"]:
        row = tasks[task]
        by_category[row["category"]].add(row["cluster_id"])
        task_by_cluster[row["cluster_id"]].append(task)
    rng = Random(PLAN_SEED)
    chosen = stratified_clusters(split["train"], tasks, by_category, 8, rng)
    rows = []
    for category, cluster in sorted(chosen, key=lambda item: (item[0], item[1])):
        task = sorted(task_by_cluster[cluster])[0]
        rows.append(dict(task=task, cluster=cluster, category=category))
    return sorted(rows, key=lambda row: (row["category"], row["task"]))


def select_office(split):
    tasks = split["tasks"]
    by_category = defaultdict(set)
    for task in split["train"]:
        by_category[tasks[task]["category"]].add(tasks[task]["cluster"])
    rng = Random(PLAN_SEED)
    chosen = stratified_clusters(split["train"], tasks, by_category, 8, rng)
    task_by_cluster = {tasks[t]["cluster"]: t for t in split["train"]}
    return sorted(
        (dict(task=task_by_cluster[cluster], cluster=cluster, category=category)
         for category, cluster in chosen),
        key=lambda row: (row["category"], row["task"]),
    )


def plan(dataset, rows, candidate, mechanism, protocol, split_source, split_sha256,
         evaluation_seed=42):
    plan_rows = []
    for block, row in enumerate(rows):
        order = REPS if block < 4 else tuple(reversed(REPS))
        for position, repeat in enumerate(order, 1):
            execution_id = f"cal-{dataset}-{row['task']}-r{repeat}"
            plan_rows.append(
                dict(
                    execution_id=execution_id,
                    dataset=dataset,
                    task=row["task"],
                    cluster=row["cluster"],
                    category=row["category"],
                    split="train",
                    block=block + 1,
                    within_block=position,
                    repeat=repeat,
                    reverse_order=block >= 4,
                    arm="C0",
                    mechanism=mechanism,
                    scoring_protocol=protocol,
                    evaluation_seed=evaluation_seed,
                    sampling_protocol="request_seed_v1" if evaluation_seed is not None else "unseeded_v1",
                    candidate_id=candidate["id"],
                    candidate_sha256=candidate["sha256"],
                    split_source=str(split_source),
                    split_sha256=split_sha256,
                )
            )
    return plan_rows


def build(args):
    ssb_path = args.ssb_split.resolve()
    office_path = args.office_split.resolve()
    ssb = load_split(ssb_path, ("train", "val", "test", "tasks"))
    office = load_split(office_path, ("train", "validation", "test", "tasks"))
    if len(ssb["train"]) != 108 or len(office["train"]) != 21:
        raise ValueError("Split manifests do not match the frozen previous round")
    ssb_rows, office_rows = select_ssb(ssb), select_office(office)
    for name, split, rows, val_key in (
        ("ssb2", ssb, ssb_rows, "val"),
        ("office", office, office_rows, "validation"),
    ):
        train_clusters = {row["cluster"] for row in rows}
        forbidden = {split["tasks"][t]["cluster_id" if name == "ssb2" else "cluster"]
                     for t in split[val_key] + split["test"]}
        if len(train_clusters) != 8 or train_clusters & forbidden:
            raise ValueError(f"{name} calibration clusters are not eight isolated source clusters")
        if len({row["task"] for row in rows}) != 8:
            raise ValueError(f"{name} calibration tasks are not eight distinct tasks")
    ssb_candidate = dict(id="c0", slots=dict(SEED), sha256=digest(dict(SEED)))
    profile = yaml.safe_load((ROOT / "configs/agents/gepa_office.yaml").read_text())
    office_slots = profile["extensions"][0]["slots"]
    office_candidate = dict(id="c0", slots=office_slots, sha256=digest(office_slots))
    ssb_sha, office_sha = file_sha256(ssb_path), file_sha256(office_path)
    rows = (
        plan("ssb2", ssb_rows, ssb_candidate, "B:after_first_bash", "P-SSB-1", ssb_path, ssb_sha)
        + plan("office", office_rows, office_candidate, "after_first_bash", "P-OFF-1", office_path,
               office_sha, evaluation_seed=None if getattr(args, "office_unseeded", False) else 42)
    )
    if len(rows) != 32 or len({row["execution_id"] for row in rows}) != 32:
        raise ValueError("Calibration plan must contain 32 distinct execution IDs")
    return dict(
        plan_seed=PLAN_SEED,
        executions=rows,
        candidates=dict(ssb2=ssb_candidate, office=office_candidate),
        splits=dict(ssb2=dict(path=str(ssb_path), sha256=ssb_sha),
                    office=dict(path=str(office_path), sha256=office_sha)),
    )


def summary(manifest):
    counts = Counter(row["dataset"] for row in manifest["executions"])
    return dict(
        manifest_sha256=digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}),
        executions=len(manifest["executions"]),
        by_dataset=dict(counts),
        tasks={d: len({r["task"] for r in manifest["executions"] if r["dataset"] == d}) for d in counts},
        clusters={d: len({r["cluster"] for r in manifest["executions"] if r["dataset"] == d}) for d in counts},
        execution_ids=len({r["execution_id"] for r in manifest["executions"]}),
        candidates={k: v["sha256"] for k, v in manifest["candidates"].items()},
        splits={k: v["sha256"] for k, v in manifest["splits"].items()},
        ssb_tasks=[(r["task"], r["cluster"]) for r in manifest["executions"]
                   if r["dataset"] == "ssb2" and r["repeat"] == 1],
        office_tasks=[(r["task"], r["cluster"]) for r in manifest["executions"]
                      if r["dataset"] == "office" and r["repeat"] == 1],
        order={d: [(r["task"], r["repeat"]) for r in manifest["executions"] if r["dataset"] == d]
               for d in counts},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssb-split", type=Path,
                        default=ROOT / "results/gepa-qwen4b-featherless-20261205/split_manifest.json")
    parser.add_argument("--office-split", type=Path,
                        default=ROOT / "results/gepa-office-qwen4b-featherless/split.json")
    parser.add_argument("--summary", action="store_true", help="print counts and integrity checks")
    parser.add_argument("--office-unseeded", action="store_true")
    parser.add_argument("--write", type=Path, help="write the plan JSON (no execution)")
    args = parser.parse_args()
    manifest = build(args)
    if args.write:
        manifest["manifest_sha256"] = digest(manifest)
        args.write.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.write.open("x") as output:
                json.dump(manifest, output, ensure_ascii=False, indent=2)
                output.write("\n")
        except FileExistsError:
            if json.loads(args.write.read_text()) != manifest:
                parser.error("Calibration plan changed. Choose a fresh output directory.")
    print(json.dumps(summary(manifest) if args.summary else manifest["executions"],
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
