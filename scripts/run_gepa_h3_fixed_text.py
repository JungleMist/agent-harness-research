"""Run the H3 fixed-text A/B timing 2x2 and estimate the difference in differences."""
import argparse
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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

RUN_DIR = ROOT / "results/gepa-next-round-20261206"
H3_DIR = RUN_DIR / "h3/fixed_text"
SPLIT = ROOT / "results/gepa-qwen4b-featherless-20261205/split_manifest.json"
DATASET = ROOT / "datasets/spreadsheetbench-v2"
MODEL = ROOT / "configs/models/local_qwen35-4b.yaml"
ENVIRONMENT = ROOT / "configs/environments/harbor_docker.yaml"
AGENTS = {"A": ROOT / "configs/agents/gepa_swe.yaml",
          "B": ROOT / "configs/agents/gepa_swe_timing_b.yaml"}
PRIOR_B = ROOT / "results/gepa-qwen4b-featherless-20261205/seed_42/B/search/candidate_pool.json"
REPEATS = (1, 2)
PLAN_SEED = 20261206


def sha(value):
    return digest(value)


def load_c4():
    pool = read(PRIOR_B)
    for candidate in pool["accepted"]:
        if candidate["id"] == "c4":
            return Candidate.load(candidate)
    raise ValueError("Prior B search has no c4 candidate")


def build_plan():
    split = read(SPLIT)
    c0 = Candidate("c0", dict(SEED))
    c4 = load_c4()
    rng = Random(PLAN_SEED)
    tasks = sorted(split["h3_panel"])
    rows = []
    for repeat in REPEATS:
        for task in tasks:
            arms = [("A", "c0", c0), ("A", "c4", c4), ("B", "c0", c0), ("B", "c4", c4)]
            rng.shuffle(arms)
            for order, (mechanism, label, candidate) in enumerate(arms, 1):
                execution_id = f"h3-fixed-{mechanism}-{label}-{task}-r{repeat}"
                rows.append(dict(
                    execution_id=execution_id, task=task, mechanism=mechanism,
                    candidate=label, candidate_sha256=candidate.sha256,
                    repeat=repeat, order_within_task=order,
                    cluster=split["tasks"][task]["cluster_id"],
                    category=split["tasks"][task]["category"],
                    evaluation_seed=42,
                ))
    if len(rows) != 192 or len({r["execution_id"] for r in rows}) != 192:
        raise ValueError("Expected 192 distinct fixed-text executions")
    return dict(plan_seed=PLAN_SEED, c0=c0.record(), c4=c4.record(),
                tasks={t: split["tasks"][t] for t in tasks}, rows=rows)


def calibration_module():
    spec = importlib.util.spec_from_file_location("calibration_runner",
                                                  ROOT / "scripts/run_gepa_calibration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execute_one(row, plan, calibration):
    scan = H3_DIR / "executions" / row["execution_id"]
    ledger_path = scan / "ledger.json"
    if ledger_path.exists():
        ledger = read(ledger_path)
        if ledger.get("result") is not None:
            return ledger
    else:
        ledger = dict(row, attempts=[], result=None)
    candidate = Candidate.load(plan["c0"] if row["candidate"] == "c0" else plan["c4"])
    attempt = dict(attempt=len(ledger["attempts"]) + 1, status="running", error=None)
    ledger["attempts"].append(attempt)
    (scan).mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    try:
        evaluator = HarborGepaEvaluator(
            DATASET, scan / "trials", read(SPLIT), AGENTS[row["mechanism"]], MODEL,
            workers=1, smoke=False, environment=ENVIRONMENT,
            execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
        )
        scores = evaluator.evaluate(candidate, [row["task"]], stage="h3_fixed",
                                    seed=row["evaluation_seed"])
        score = scores[0].score
        attempt.update(status="completed" if score.status == "completed" else "infra_failed",
                       score=calibration.score_record(score),
                       artifacts=calibration.extract_record("ssb2", scan))
        ledger["result"] = attempt["score"] if score.status == "completed" else None
    except Exception as error:
        attempt.update(status="infra_failed", error=f"{type(error).__name__}: {error}")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    return ledger


def execute(plan, workers):
    load_dotenv(ROOT / ".env")
    calibration = calibration_module()
    rows = plan["rows"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda row: execute_one(row, plan, calibration), rows))


def score_for(ledger, metric):
    result = ledger.get("result") or {}
    return result.get(metric)


def arm_mean(ledgers, arm, metric):
    values = []
    for row in ledgers:
        if row["mechanism"] + "_" + row["candidate"] == arm:
            value = score_for(row, metric)
            if value is not None:
                values.append(value)
    return mean(values) if values else None


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] * (1 - (pos - lo)) + ordered[hi] * (pos - lo)


def bootstrap_interaction(tasks, clusters, seed=42, replicates=10000):
    rng = Random(seed)
    by_cluster = {}
    for task, value in tasks.items():
        by_cluster.setdefault(clusters[task], []).append(value)
    ids = sorted(by_cluster)
    values = []
    for _ in range(replicates):
        sample = []
        for _ in ids:
            cluster = rng.choice(ids)
            sample.extend(by_cluster[cluster])
        values.append(mean(sample))
    return [quantile(values, 0.025), quantile(values, 0.975)]


def report(plan):
    ledgers = []
    for row in plan["rows"]:
        path = H3_DIR / "executions" / row["execution_id"] / "ledger.json"
        ledgers.append(read(path) if path.exists() else dict(row, attempts=[], result=None))
    completed = [row for row in ledgers if row.get("result") is not None]
    metrics = ("reward", "modification_accuracy", "regression_accuracy")
    per_task = {}
    for task in sorted(plan["tasks"]):
        rows = [row for row in completed if row["task"] == task]
        if not rows:
            continue
        entry = {}
        for arm in ("A_c0", "A_c4", "B_c0", "B_c4"):
            entry[arm] = {metric: arm_mean(rows, arm, metric) for metric in metrics}
        a = entry
        if all(a[arm]["reward"] is not None for arm in ("A_c0", "A_c4", "B_c0", "B_c4")):
            entry["interaction_reward"] = ((a["B_c4"]["reward"] - a["B_c0"]["reward"])
                                           - (a["A_c4"]["reward"] - a["A_c0"]["reward"]))
        if all(a[arm]["modification_accuracy"] is not None and a[arm]["regression_accuracy"] is not None
               for arm in ("A_c0", "A_c4", "B_c0", "B_c4")):
            def cont(arm):
                return (a[arm]["modification_accuracy"] + a[arm]["regression_accuracy"]) / 2
            entry["interaction_continuous"] = ((cont("B_c4") - cont("B_c0"))
                                               - (cont("A_c4") - cont("A_c0")))
        per_task[task] = entry
    clusters = {t: plan["tasks"][t]["cluster_id"] for t in per_task}
    summary = {}
    for metric in ("interaction_reward", "interaction_continuous"):
        values = {t: row[metric] for t, row in per_task.items() if row.get(metric) is not None}
        summary[metric] = dict(
            tasks=len(values),
            mean_pp=100 * mean(values.values()) if values else None,
            interval_pp=[100 * x for x in bootstrap_interaction(values, clusters)] if values else None,
        )
    exposure = {}
    for row in completed:
        attempts = row.get("attempts") or []
        artifacts = attempts[-1].get("artifacts") if attempts else None
        trajectory = (artifacts or {}).get("trajectory")
        calls = []
        if trajectory:
            try:
                data = read(ROOT / trajectory)
                calls = data.get("info", {}).get("gepa_context", {}).get("exposure_log", [])
            except (OSError, ValueError):
                calls = []
        reminder = [call["call_index"] for call in calls
                    if call.get("slots", {}).get("turn_state_reminder", {}).get("exposed")]
        exposure[row["execution_id"]] = dict(
            calls=len(calls), reminder_calls=reminder,
            trigger_events=sorted({call.get("trigger_event") for call in calls
                                   if call.get("trigger_event")}),
        )
    arms = ("A_c0", "A_c4", "B_c0", "B_c4")
    cells = {}
    for row in completed:
        arm = row["mechanism"] + "_" + row["candidate"]
        cells.setdefault((row["task"], arm), []).append(row["result"])
    complete_tasks = [
        task for task in sorted(plan["tasks"])
        if all(sum(1 for result in cells.get((task, arm), [])
                   if result.get("modification_accuracy") is not None
                   and result.get("regression_accuracy") is not None) >= 2
               for arm in arms)
    ]
    sensitivity = {}
    for key, metric_key in (("reward_interaction", "interaction_reward"),
                            ("continuous_interaction", "interaction_continuous")):
        values = {task: per_task[task][metric_key] for task in complete_tasks
                  if per_task.get(task, {}).get(metric_key) is not None}
        sub_clusters = {t: plan["tasks"][t]["cluster_id"] for t in values}
        sensitivity[key] = dict(
            tasks=len(values),
            mean_pp=100 * mean(values.values()) if values else None,
            interval_pp=[100 * x for x in bootstrap_interaction(values, sub_clusters)] if values else None,
        )
    sensitivity["complete_repeat_tasks"] = len(complete_tasks)
    payload = dict(
        plan_sha256=sha(plan),
        planned=len(plan["rows"]),
        completed=len(completed),
        infrastructure_missing=sum(row.get("result") is None for row in ledgers),
        per_task=per_task,
        summary=summary,
        sensitivity=sensitivity,
        exposure=exposure,
        panel_status="unblinded_historical_subset",
        panel_note="h3_panel is a 24-task subset of the historical test set already scored in the prior round.",
        c4_source=dict(path=str(PRIOR_B.relative_to(ROOT)), sha256=plan["c4"]["sha256"],
                       note="c4 is the prior B-search candidate; its text selection is historical."),
    )
    out = H3_DIR / "fixed_text_report.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(completed=payload["completed"], infrastructure_missing=payload["infrastructure_missing"],
                          summary=summary), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plan-file", type=Path, default=H3_DIR / "plan.json")
    args = parser.parse_args()
    if args.plan:
        plan = build_plan()
        args.plan_file.parent.mkdir(parents=True, exist_ok=True)
        args.plan_file.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(dict(rows=len(plan["rows"]), sha256=sha(plan)), indent=2))
        return
    plan = read(args.plan_file) if args.plan_file.exists() else build_plan()
    if args.execute:
        execute(plan, args.workers)
    if args.report:
        report(plan)


if __name__ == "__main__":
    main()
