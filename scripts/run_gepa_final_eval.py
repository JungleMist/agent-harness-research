"""One-shot final evaluation on a locked panel, with explicit panel status.

This runner never selects or edits a candidate. It locks every arm hash before
dispatch, evaluates the common panel, and writes a paired table plus cluster
bootstrap intervals. When only the historical test panel is available the
report is marked as an unblinded exploratory replication.
"""
import argparse
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from dotenv import load_dotenv

from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.manifest import SEED
from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
from gepa import Candidate
from gepa.engine import read
from gepa.types import digest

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


def build_plan(dataset, arms, panel, repeats, evaluation_seed=42, split_file=None, dataset_root=None):
    historical_split = SPLIT if dataset == "ssb2" else OFFICE_SPLIT
    split_path = (split_file or historical_split).resolve()
    split = read(split_path)
    tasks = split["h3_panel" if panel == "h3_panel" else "test"]
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("Evaluation panel must contain distinct tasks")
    allowed = set(AGENTS) if dataset == "ssb2" else {"office"}
    if not arms or any(item["mechanism"] not in allowed for item in arms.values()):
        raise ValueError(f"Expected arms with mechanisms from {sorted(allowed)}")
    rows = []
    for arm, item in arms.items():
        for task in tasks:
            for repeat in range(1, repeats + 1):
                rows.append(dict(
                    execution_id=f"final-{dataset}-{arm}-{task}-r{repeat}",
                    arm=arm, task=task, repeat=repeat,
                    cluster=split["tasks"][task]["cluster_id" if dataset == "ssb2" else "cluster"],
                    mechanism=item["mechanism"], candidate_sha256=item["candidate"].sha256,
                    evaluation_seed=evaluation_seed,
                ))
    panel_status = ("unblinded_historical_subset" if panel == "h3_panel" else
                    "unblinded_exploratory_replication")
    if split_path != historical_split.resolve():
        panel_status = "custom_panel_requires_exposure_review"
    profiles = ([MODEL, ENVIRONMENT, *AGENTS.values()] if dataset == "ssb2" else [
        MODEL, ROOT / "configs/agents/gepa_office.yaml", ROOT / "configs/prompts/gepa_office.yaml",
    ])
    return dict(dataset=dataset, panel=panel, panel_status=panel_status, tasks=tasks,
                split_path=str(split_path), split_sha256=digest(split),
                dataset_root=str((dataset_root or DATASET).resolve()) if dataset == "ssb2" else None,
                profile_sha256={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                                for path in profiles},
                arms={k: v["candidate"].record() for k, v in arms.items()}, rows=rows)


def execute_one(row, plan, out_root, dataset, calibration, max_attempts):
    scan = out_root / "executions" / row["execution_id"]
    candidate = Candidate.load(plan["arms"][row["arm"]])
    if candidate.sha256 != row["candidate_sha256"]:
        raise ValueError(f"Plan candidate does not match {row['execution_id']}")
    split = read(Path(plan["split_path"]))
    if digest(split) != plan["split_sha256"]:
        raise ValueError("Evaluation split changed")

    def evaluate(attempt_dir):
        if dataset == "ssb2":
            evaluator = HarborGepaEvaluator(
                Path(plan["dataset_root"]), attempt_dir / "trials", split, AGENTS[row["mechanism"]], MODEL,
                workers=1, smoke=False, environment=ENVIRONMENT,
                execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
            )
        else:
            office = office_module()
            evaluator = office.OfficeEvaluator(
                ROOT.parent / "workbuddy-bench", attempt_dir, split, workers=1,
                execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
            )
        return evaluator.evaluate(candidate, [row["task"]], stage="final",
                                  seed=row["evaluation_seed"])[0].score

    return calibration.finish_execution(
        lambda: calibration.run_attempt(row, scan, dataset, evaluate, max_attempts=max_attempts),
        max_attempts,
    )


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


def report(plan, out_root, dataset, calibration):
    ledgers = []
    for row in plan["rows"]:
        path = out_root / "executions" / row["execution_id"] / "ledger.json"
        ledgers.append(calibration.read_ledger(path, row))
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
    def contrast(weights, metric):
        diffs, repeats = calibration.paired_contrast(completed, weights, metric)
        return dict(
            tasks=len(diffs), paired_repeats=repeats,
            clusters=len({clusters[t] for t in diffs}),
            mean_pp=100 * mean(diffs.values()) if diffs else None,
            interval_pp=[100 * x for x in bootstrap(diffs, clusters)] if diffs else None,
            wins=sum(value > 0 for value in diffs.values()),
            losses=sum(value < 0 for value in diffs.values()),
            ties=sum(value == 0 for value in diffs.values()),
            task_deltas=diffs,
        )

    names = sorted(arms)
    metrics = ("reward",) if dataset == "office" else (
        "reward", "modification_accuracy", "regression_accuracy", "continuous_mean"
    )
    by_metric = {
        metric: {f"{right}-{left}": contrast({left: -1, right: 1}, metric)
                 for i, left in enumerate(names) for right in names[i + 1:]}
        for metric in metrics
    }
    interactions = {
        metric: contrast({"A0": 1, "A1": -1, "B0": -1, "B1": 1}, metric) for metric in metrics
    } if {"A0", "A1", "B0", "B1"} <= set(arms) else {}
    interaction = interactions.get("reward")
    if interaction is not None:
        interaction["baseline_B0_minus_A0_pp"] = by_metric["reward"]["B0-A0"]["mean_pp"]
    payload = dict(
        dataset=dataset,
        panel=plan["panel"],
        panel_status=plan["panel_status"],
        locked_arms={k: v["sha256"] for k, v in plan["arms"].items()},
        planned=len(plan["rows"]), completed=len(completed),
        infrastructure_missing=sum(row.get("result") is None for row in ledgers),
        arms=arms, pairwise=by_metric["reward"], interaction=interaction,
        pairwise_by_metric=by_metric, interaction_by_metric=interactions,
    )
    out = out_root / "final_report.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(arms=arms, pairwise=by_metric["reward"]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ssb2", "office"), required=True)
    parser.add_argument("--arms", type=Path, required=True)
    parser.add_argument("--panel", choices=("test", "h3_panel"), default="test")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--dataset-root", type=Path, help="Local Harbor task root for SSB-2")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=2)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--evaluation-seed", type=int, default=42)
    sampling.add_argument("--office-unseeded", dest="evaluation_seed", action="store_const", const=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if min(args.workers, args.repeats, args.max_attempts) < 1:
        parser.error("workers, repeats and max-attempts must be positive")
    if args.dataset == "ssb2" and args.evaluation_seed is None:
        parser.error("--office-unseeded requires the office dataset")
    if args.dataset == "office" and args.panel != "test":
        parser.error("Office has no h3_panel")
    if args.dataset == "office" and args.dataset_root is not None:
        parser.error("--dataset-root requires ssb2")
    calibration = calibration_module()
    arms = load_arms(args.dataset, args.arms)
    plan = build_plan(args.dataset, arms, args.panel, args.repeats, args.evaluation_seed,
                      args.split_file, args.dataset_root)
    path = args.output / "locked_plan.json"
    if args.report and not args.execute and not path.is_file():
        parser.error("Create the locked plan before reporting")
    plan = calibration.lock_plan(path, plan)
    if args.execute:
        load_dotenv(ROOT / ".env")
        blocks = {task: [] for task in plan["tasks"]}
        for row in plan["rows"]:
            blocks[row["task"]].append(row)

        def run_block(rows):
            rng = Random(digest([plan["split_sha256"], rows[0]["task"]]))
            rows.sort(key=lambda row: (row["repeat"], rng.random()))
            for row in rows:
                execute_one(row, plan, args.output, args.dataset, calibration, args.max_attempts)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_block, blocks.values()))
    if args.report:
        report(plan, args.output, args.dataset, calibration)


if __name__ == "__main__":
    main()
