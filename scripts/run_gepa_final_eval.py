"""One-shot final evaluation on a locked panel, with explicit panel status.

This runner never selects or edits a candidate. It locks every arm hash before
dispatch, evaluates the common panel, and writes a paired table plus cluster
bootstrap intervals. When only the historical test panel is available the
report is marked as an unblinded exploratory replication.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean

from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.manifest import SEED
from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
from gepa import Candidate
from gepa.engine import read
from gepa.types import digest

RUN_DIR = ROOT / "results/gepa-next-round-20261206"
SPLIT = ROOT / "results/gepa-qwen4b-featherless-20261205/split_manifest.json"
OFFICE_SPLIT = ROOT / "results/gepa-office-qwen4b-featherless/split.json"
DATASET = ROOT / "datasets/spreadsheetbench-v2"
MODEL = ROOT / "configs/models/local_qwen35-4b.yaml"
ENVIRONMENT = ROOT / "configs/environments/harbor_docker.yaml"
AGENTS = {"A": ROOT / "configs/agents/gepa_swe.yaml",
          "B": ROOT / "configs/agents/gepa_swe_timing_b.yaml"}


def calibration_module():
    spec = importlib.util.spec_from_file_location("calibration_runner",
                                                  ROOT / "scripts/run_gepa_calibration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def office_module():
    spec = importlib.util.spec_from_file_location("office_runner", ROOT / "scripts/run_gepa_office.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_arms(dataset, arms_path):
    spec = read(arms_path)
    arms = {}
    for name, item in spec.items():
        if item.get("candidate"):
            record = read(Path(item["candidate"]))
            candidate = Candidate.load(record)
        else:
            candidate = Candidate("c0", dict(SEED) if dataset == "ssb2"
                                  else __import__("yaml").safe_load(
                                      (ROOT / "configs/agents/gepa_office.yaml").read_text()
                                  )["extensions"][0]["slots"])
        arms[name] = dict(candidate=candidate,
                          mechanism=item.get("mechanism", "B" if dataset == "ssb2" else "office"))
    return arms


def build_plan(dataset, arms, panel, repeats):
    split = read(SPLIT if dataset == "ssb2" else OFFICE_SPLIT)
    tasks = split["h3_panel"] if panel == "h3_panel" else (
        split["test"] if dataset == "ssb2" else split["test"])
    rows = []
    for arm, item in arms.items():
        for task in tasks:
            for repeat in range(1, repeats + 1):
                rows.append(dict(
                    execution_id=f"final-{dataset}-{arm}-{task}-r{repeat}",
                    arm=arm, task=task, repeat=repeat,
                    cluster=split["tasks"][task]["cluster_id" if dataset == "ssb2" else "cluster"],
                    mechanism=item["mechanism"], candidate_sha256=item["candidate"].sha256,
                    evaluation_seed=42,
                ))
    return dict(dataset=dataset, panel=panel, tasks=tasks, arms={k: v["candidate"].record()
                                                                for k, v in arms.items()}, rows=rows)


def execute_one(row, plan, arms, out_root, dataset):
    scan = out_root / "executions" / row["execution_id"]
    ledger_path = scan / "ledger.json"
    if ledger_path.exists():
        ledger = read(ledger_path)
        if ledger.get("result") is not None:
            return ledger
    else:
        ledger = dict(row, attempts=[], result=None)
    candidate = Candidate.load(plan["arms"][row["arm"]])
    scan.mkdir(parents=True, exist_ok=True)
    attempt = dict(attempt=len(ledger["attempts"]) + 1, status="running")
    ledger["attempts"].append(attempt)
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    try:
        if dataset == "ssb2":
            split = read(SPLIT)
            evaluator = HarborGepaEvaluator(
                DATASET, scan / "trials", split, AGENTS[row["mechanism"]], MODEL,
                workers=1, smoke=False, environment=ENVIRONMENT,
                execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
            )
            score = evaluator.evaluate(candidate, [row["task"]], stage="final",
                                       seed=row["evaluation_seed"])[0].score
            artifacts = calibration_module().extract_record("ssb2", scan)
        else:
            split = read(OFFICE_SPLIT)
            office = office_module()
            evaluator = office.OfficeEvaluator(
                ROOT.parent / "workbuddy-bench", scan, split, workers=1,
                execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
            )
            score = evaluator.evaluate(candidate, [row["task"]], stage="final",
                                       seed=row["evaluation_seed"])[0].score
            artifacts = calibration_module().extract_record("office", scan)
        attempt.update(status="completed" if score.status == "completed" else "infra_failed",
                       score=calibration_module().score_record(score), artifacts=artifacts)
        ledger["result"] = attempt["score"] if score.status == "completed" else None
    except Exception as error:
        attempt.update(status="infra_failed", error=f"{type(error).__name__}: {error}")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    return ledger


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] * (1 - (pos - lo)) + ordered[hi] * (pos - lo)


def bootstrap(values, clusters, seed=42, replicates=10000):
    rng = Random(seed)
    grouped = {}
    for task, value in values.items():
        grouped.setdefault(clusters[task], []).append(value)
    ids = sorted(grouped)
    samples = []
    for _ in range(replicates):
        sample = []
        for _ in ids:
            cluster = rng.choice(ids)
            sample.extend(grouped[cluster])
        samples.append(mean(sample))
    return [quantile(samples, 0.025), quantile(samples, 0.975)]


def report(plan, out_root, dataset):
    ledgers = []
    for row in plan["rows"]:
        path = out_root / "executions" / row["execution_id"] / "ledger.json"
        ledgers.append(read(path) if path.exists() else dict(row, attempts=[], result=None))
    completed = [row for row in ledgers if row.get("result") is not None]
    clusters = {row["task"]: row["cluster"] for row in plan["rows"]}
    arms = {}
    for arm in plan["arms"]:
        rows = [row for row in completed if row["arm"] == arm]
        values = {}
        for metric in ("reward", "modification_accuracy", "regression_accuracy"):
            scores = [row["result"][metric] for row in rows if row["result"].get(metric) is not None]
            values[metric] = mean(scores) if scores else None
        arms[arm] = dict(
            tasks=len({row["task"] for row in rows}),
            paired_tasks=len({row["task"] for row in rows}),
            means=values,
            missing=len([row for row in ledgers if row["arm"] == arm and row.get("result") is None]),
        )
    pairwise = {}
    names = sorted(arms)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            left_rows = {}
            right_rows = {}
            for row in completed:
                if row.get("result", {}).get("reward") is None:
                    continue
                if row["arm"] == left:
                    left_rows.setdefault(row["task"], []).append(row["result"]["reward"])
                elif row["arm"] == right:
                    right_rows.setdefault(row["task"], []).append(row["result"]["reward"])
            common = sorted(set(left_rows) & set(right_rows))
            diffs = {t: mean(right_rows[t]) - mean(left_rows[t]) for t in common}
            pairwise[f"{right}-{left}"] = dict(
                tasks=len(diffs),
                mean_pp=100 * mean(diffs.values()) if diffs else None,
                interval_pp=[100 * x for x in bootstrap(diffs, clusters)] if diffs else None,
                wins=sum(v > 0 for v in diffs.values()),
                losses=sum(v < 0 for v in diffs.values()),
                ties=sum(v == 0 for v in diffs.values()),
            )
    interaction = None
    if {"A0", "A1", "B0", "B1"} <= set(arms):
        by_arm = {}
        for arm in ("A0", "A1", "B0", "B1"):
            rows = [row for row in completed if row["arm"] == arm]
            by_arm[arm] = {}
            for task in plan["tasks"]:
                task_rows = [row for row in rows if row["task"] == task]
                scores = [row["result"]["reward"] for row in task_rows
                          if row["result"].get("reward") is not None]
                by_arm[arm][task] = mean(scores) if scores else None
        values = {}
        for task in plan["tasks"]:
            if all(by_arm[arm].get(task) is not None for arm in ("A0", "A1", "B0", "B1")):
                values[task] = ((by_arm["B1"][task] - by_arm["B0"][task])
                                - (by_arm["A1"][task] - by_arm["A0"][task]))
        interaction = dict(
            tasks=len(values),
            mean_pp=100 * mean(values.values()) if values else None,
            interval_pp=[100 * x for x in bootstrap(values, clusters)] if values else None,
            baseline_B0_minus_A0_pp=100 * mean(
                [by_arm["B0"][t] - by_arm["A0"][t] for t in plan["tasks"]
                 if by_arm["B0"].get(t) is not None and by_arm["A0"].get(t) is not None]
            ) if any(by_arm["B0"].get(t) is not None and by_arm["A0"].get(t) is not None
                     for t in plan["tasks"]) else None,
        )
    payload = dict(
        dataset=dataset,
        panel=plan["panel"],
        panel_status=("unblinded_exploratory_replication" if plan["panel"] == "test"
                      else "unblinded_historical_subset"),
        locked_arms={k: v["sha256"] for k, v in plan["arms"].items()},
        planned=len(plan["rows"]), completed=len(completed),
        infrastructure_missing=sum(row.get("result") is None for row in ledgers),
        arms=arms, pairwise=pairwise, interaction=interaction,
        note="Historical test panel was already unblinded; treat as replication, not confirmation.",
    )
    out = out_root / "final_report.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(arms=arms, pairwise=pairwise), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ssb2", "office"), required=True)
    parser.add_argument("--arms", type=Path, required=True)
    parser.add_argument("--panel", choices=("test", "h3_panel"), default="test")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    arms = load_arms(args.dataset, args.arms)
    plan = build_plan(args.dataset, arms, args.panel, args.repeats)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "locked_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    if args.execute:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda row: execute_one(row, plan, arms, args.output, args.dataset),
                          plan["rows"]))
    if args.report:
        report(plan, args.output, args.dataset)


if __name__ == "__main__":
    main()
