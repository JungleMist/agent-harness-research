"""Run the H3 fixed-text A/B timing 2x2 and estimate the difference in differences."""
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


def profile_hashes():
    return {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
            for path in (MODEL, ENVIRONMENT, *AGENTS.values())}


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
    return dict(plan_seed=PLAN_SEED, split_sha256=digest(split), profile_sha256=profile_hashes(),
                c0=c0.record(), c4=c4.record(),
                tasks={t: split["tasks"][t] for t in tasks}, rows=rows)


def calibration_module():
    spec = importlib.util.spec_from_file_location("calibration_runner",
                                                  ROOT / "scripts/run_gepa_calibration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execute_one(row, plan, calibration, output, split, max_attempts):
    scan = output / "executions" / row["execution_id"]
    candidate = Candidate.load(plan[row["candidate"]])
    if candidate.sha256 != row["candidate_sha256"]:
        raise ValueError(f"Plan candidate does not match {row['execution_id']}")

    def evaluate(attempt_dir):
        evaluator = HarborGepaEvaluator(
            DATASET, attempt_dir / "trials", split, AGENTS[row["mechanism"]], MODEL,
            workers=1, smoke=False, environment=ENVIRONMENT,
            execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
        )
        return evaluator.evaluate(candidate, [row["task"]], stage="h3_fixed",
                                  seed=row["evaluation_seed"])[0].score

    return calibration.finish_execution(
        lambda: calibration.run_attempt(row, scan, "ssb2", evaluate, max_attempts=max_attempts),
        max_attempts,
    )


def execute(plan, workers, calibration, output, max_attempts):
    load_dotenv(ROOT / ".env")
    split = read(SPLIT)
    if digest(split) != plan["split_sha256"] or profile_hashes() != plan["profile_sha256"]:
        raise ValueError("H3 evaluation split or profiles changed")
    blocks = {task: [] for task in plan["tasks"]}
    for row in plan["rows"]:
        blocks[row["task"]].append(row)

    def run_block(rows):
        for row in sorted(rows, key=lambda row: (row["repeat"], row["order_within_task"])):
            execute_one(row, plan, calibration, output, split, max_attempts)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_block, blocks.values()))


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


def report(plan, calibration, output):
    ledgers = []
    for row in plan["rows"]:
        path = output / "executions" / row["execution_id"] / "ledger.json"
        ledgers.append(calibration.read_ledger(path, row))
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
        per_task[task] = entry
    clusters = {t: plan["tasks"][t]["cluster_id"] for t in per_task}
    contrasts = {
        "interaction_reward": "reward",
        "interaction_continuous": "continuous_mean",
        "interaction_modification": "modification_accuracy",
        "interaction_regression": "regression_accuracy",
    }
    weights = {"A_c0": 1, "A_c4": -1, "B_c0": -1, "B_c4": 1}
    matched = [dict(row, arm=row["mechanism"] + "_" + row["candidate"]) for row in completed]
    summary = {}
    for label, metric in contrasts.items():
        values, repeats = calibration.paired_contrast(matched, weights, metric)
        for task, value in values.items():
            per_task[task][label] = value
        summary[label] = dict(
            tasks=len(values), paired_repeats=repeats, clusters=len({clusters[t] for t in values}),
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
    out = output / "fixed_text_report.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(completed=payload["completed"], infrastructure_missing=payload["infrastructure_missing"],
                          summary=summary), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-dir", type=Path, default=H3_DIR)
    parser.add_argument("--plan-file", type=Path)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers, args.max_attempts) < 1:
        parser.error("workers and max-attempts must be positive")
    output = args.run_dir.resolve()
    calibration = calibration_module()
    plan = calibration.lock_plan(output / "plan.json", build_plan() if args.plan else
                                 read(args.plan_file) if args.plan_file else None)
    candidates = {key: Candidate.load(plan[key]).sha256 for key in ("c0", "c4")}
    if any(candidates[row["candidate"]] != row["candidate_sha256"] for row in plan["rows"]):
        raise ValueError("A fixed-text execution row does not match its planned candidate")
    if args.plan:
        if args.plan_file:
            calibration.lock_plan(args.plan_file.resolve(), plan)
        print(json.dumps(dict(rows=len(plan["rows"]), sha256=sha(plan)), indent=2))
    if args.execute:
        execute(plan, args.workers, calibration, output, args.max_attempts)
    if args.report:
        report(plan, calibration, output)


if __name__ == "__main__":
    main()
