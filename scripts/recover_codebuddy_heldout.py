#!/usr/bin/env python3
"""Recover failed held-out tasks at a controlled concurrency.

Re-evaluates only tasks whose saved held-out score is missing/error, using the
same config snapshots, split manifest and candidate checkpoints, then updates
the held-out cache and paired report.  Prints a summary; with ``--dry-run`` it
only lists what would be recovered.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.analysis import paired as gepa_paired
from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
from agent_research.optimizations.skillopt_context.analysis import paired as skill_paired
from agent_research.optimizations.skillopt_context.runner import HarborSkillOptEvaluator
from gepa import Candidate, EvalScore as GepaEvalScore
from gepa.engine import read, save
from skillopt.types import EvalScore as SkillEvalScore
from skillopt.types import SkillCandidate

METHODS = ("gepa", "skillopt")


def failed_tasks(records: dict) -> list[str]:
    return sorted(
        task for task, score in records.items()
        if score.get("status") == "error" or score.get("reward") is None
    )


def candidate_map(method: str, seed_root: Path) -> dict[str, object]:
    if method == "gepa":
        base = seed_root / "A" / "search" / "checkpoints"
        loader = Candidate.load
    else:
        base = seed_root / "train" / "checkpoints"
        loader = SkillCandidate.load
    result = {}
    for path in sorted(base.glob("dose_*.json")):
        candidate = loader(read(path))
        result[candidate.sha256] = candidate
    return result


def recover_cell(root: Path, method: str, dataset_name: str, preset: str, workers: int, dry_run: bool):
    output = root / method / dataset_name / preset
    protocol = read(output / "run_protocol.json")
    split = read(output / "split_manifest.json")
    cfg = protocol["configuration"]
    snapshots = output / "config_snapshot"
    dataset = Path(protocol["dataset"])
    test = split["test"]
    clusters = {task: split["tasks"][task]["cluster_id"] for task in test}
    smoke = bool(protocol.get("engineering_smoke"))
    seed_dirs = sorted(path for path in output.glob("seed_*") if path.is_dir())
    summary = []
    for seed_root in seed_dirs:
        seed = int(seed_root.name.split("_", 1)[1])
        candidates = candidate_map(method, seed_root)
        if method == "gepa":
            heldout_dir = seed_root / "A" / "held_out"
            trials = seed_root / "A" / "trials"
            ev = None
            if not dry_run:
                ev = HarborGepaEvaluator(
                    dataset, trials, split, snapshots / "A.yaml", snapshots / "subject.yaml",
                    workers, smoke, snapshots / "environment.yaml",
                    evaluation_seed=protocol.get("evaluation_seed") or cfg.get("evaluation_seed"),
                )
        else:
            heldout_dir = seed_root / "held_out"
            trials = seed_root / "trials"
            ev = None
            if not dry_run:
                ev = HarborSkillOptEvaluator(
                    dataset, trials, split, snapshots / "agent.yaml", snapshots / "subject.yaml",
                    workers, smoke, snapshots / "environment.yaml",
                )
        for path in sorted(heldout_dir.glob("*.json")):
            records = read(path)
            tasks = failed_tasks(records)
            if not tasks:
                continue
            sha = path.stem
            candidate = candidates.get(sha)
            if candidate is None:
                raise ValueError(f"No checkpoint candidate matching {sha} in {seed_root}")
            item = {
                "cell": f"{method}:{dataset_name}:{preset}",
                "seed": seed,
                "sha256": sha,
                "candidate": getattr(candidate, "id", None),
                "tasks": tasks,
            }
            summary.append(item)
            if dry_run:
                continue
            records_rollout = ev.evaluate(candidate, tasks, stage="held_out_recovery", seed=seed)
            backup = path.with_name(path.name + ".pre_recovery")
            if not backup.exists():
                save(backup, records)
            for rollout in records_rollout:
                records[rollout.score.task_id] = asdict(rollout.score)
            save(path, records)
            item["recovered"] = {r.score.task_id: r.score.status for r in records_rollout}
        if dry_run:
            continue
        if method == "gepa":
            dose = {}
            for name in ("0", "half", "full"):
                candidate = Candidate.load(read(seed_root / "A" / "search" / "checkpoints" / f"dose_{name}.json"))
                dose[name] = {t: GepaEvalScore(**r) for t, r in read(heldout_dir / f"{candidate.sha256}.json").items()}
            report = {
                key: gepa_paired(dose["0"], dose[key], clusters, seed=seed)
                for key in ("half", "full")
            }
        else:
            dose = {}
            for name in ("0", "half", "full"):
                candidate = SkillCandidate.load(read(seed_root / "train" / "checkpoints" / f"dose_{name}.json"))
                dose[name] = {t: SkillEvalScore(**r) for t, r in read(heldout_dir / f"{candidate.sha256}.json").items()}
            report = {
                key: skill_paired(dose["0"], dose[key], clusters, seed=seed)
                for key in ("half", "full")
            }
        save(seed_root / "paired_report.json", report)
    return summary


def parse_cell(value: str):
    parts = value.split(":")
    if len(parts) != 3 or parts[0] not in METHODS:
        raise argparse.ArgumentTypeError("Expected METHOD:DATASET:PRESET")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cell", action="append", type=parse_cell, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    root = args.root.expanduser().resolve()
    results = []
    for method, dataset, preset in args.cell:
        results.extend(recover_cell(root, method, dataset, preset, args.workers, args.dry_run))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
