"""Execute and report the P0 calibration plan with independent execution IDs.

Each execution is keyed by ``execution_id`` and writes its own trial directory.
The orchestrator runs one task block at a time (r1 then r2) and at most
``--blocks`` blocks concurrently. Completed executions are reused on resume;
failed attempts stay in the ledger. Tracking is read-only with respect to the
search engine: no candidate is rewritten here.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.manifest import SEED
from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
from gepa import Candidate
from gepa.types import digest

RUN_DIR = ROOT / "results/gepa-next-round-20261206"
MANIFEST_PATH = RUN_DIR / "prepare/calibration_manifest.json"
SSB_DATASET = ROOT / "datasets/spreadsheetbench-v2"
SSB_SPLIT = ROOT / "results/gepa-qwen4b-featherless-20261205/split_manifest.json"
SSB_AGENT = ROOT / "configs/agents/gepa_swe_timing_b.yaml"
SSB_MODEL = ROOT / "configs/models/local_qwen35-4b.yaml"
ENVIRONMENT = ROOT / "configs/environments/harbor_docker.yaml"
OFFICE_SPLIT = ROOT / "results/gepa-office-qwen4b-featherless/split.json"
WORKBUDDY = ROOT.parent / "workbuddy-bench"
SUBJECT_ENDPOINT = "http://127.0.0.1:8002/v1"
_LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_manifest(path=MANIFEST_PATH):
    manifest = read(path)
    if len(manifest["executions"]) != 32:
        raise ValueError("Expected a 32-row calibration manifest")
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if digest(payload) != manifest.get("manifest_sha256"):
        raise ValueError("Calibration manifest digest mismatch")
    return manifest


def office_module():
    spec = importlib.util.spec_from_file_location("office_runner", ROOT / "scripts/run_gepa_office.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate_for(manifest, dataset):
    record = manifest["candidates"][dataset]
    candidate = Candidate(record["id"], record["slots"])
    if candidate.sha256 != record["sha256"]:
        raise ValueError("Calibration candidate does not match the frozen C0 hash")
    return candidate


def trial_artifacts(dataset, execution_dir):
    results = sorted(execution_dir.rglob("result.json"))
    # Office writes a job-level result next to the trial-level result; only the
    # latter carries task_name and is the scored trial.
    scored = []
    for path in results:
        try:
            if read(path).get("task_name"):
                scored.append(path)
        except (OSError, ValueError):
            continue
    results = scored
    protocols = sorted(execution_dir.rglob("run_protocol.json"))
    trajectories = sorted(execution_dir.rglob("mini-swe-agent.trajectory.json"))
    requests = sorted(execution_dir.rglob("requests.jsonl")) if dataset != "ssb2" else []
    return results, protocols, trajectories, requests


def extract_record(dataset, execution_dir):
    # Harbor/WorkBuddy finish the trial before the job summary is rewritten; retry
    # briefly so a non-atomic result write is not misclassified as infrastructure failure.
    trial = None
    for _ in range(5):
        results, protocols, trajectories, requests = trial_artifacts(dataset, execution_dir)
        if len(results) == 1:
            try:
                trial = read(results[0])
                break
            except ValueError:
                pass
        time.sleep(1)
    if trial is None:
        raise ValueError(f"Expected one readable trial result under {execution_dir}")
    started = trial.get("started_at")
    row = dict(
        trial_path=str(results[0].relative_to(ROOT)),
        trial_started_at=started,
        run_protocol=str(protocols[0].relative_to(ROOT)) if protocols else None,
        trajectory=str(trajectories[0].relative_to(ROOT)) if trajectories else None,
        model_requests=[str(p.relative_to(ROOT)) for p in requests],
        model_request_count=sum(len(p.read_text().splitlines()) for p in requests),
        model_request_first_ts=None,
        model_request_last_ts=None,
    )
    if requests:
        lines = []
        for line in requests[0].read_text().splitlines():
            if not line.strip():
                continue
            try:
                lines.append(json.loads(line))
            except ValueError:
                continue  # A truncated side log must not hide a completed trial.
        timestamps = [line.get("ts") for line in lines if line.get("ts")]
        if timestamps:
            row["model_request_first_ts"], row["model_request_last_ts"] = timestamps[0], timestamps[-1]
    if protocols:
        protocol = read(protocols[0])
        row["subject_model"] = protocol.get("model")
        row["run_status"] = protocol.get("run_status")
    return row


def score_record(score):
    return dict(
        task_id=score.task_id,
        status=score.status,
        reward=score.reward,
        modification_accuracy=score.modification_accuracy,
        regression_accuracy=score.regression_accuracy,
        steps=score.steps,
        input_tokens=score.input_tokens,
        output_tokens=score.output_tokens,
        wall_seconds=score.wall_seconds,
        cost=score.cost,
        exposed_slots=list(score.exposed_slots),
        delivery=score.delivery,
        exit_status=score.exit_status,
        exposure_measured=score.exposure_measured,
        truncated=score.truncated,
    )


def dispatch(dataset, row, run_dir):
    execution_dir = run_dir / "executions" / row["execution_id"]
    candidate = candidate_for(manifest=row["_manifest"], dataset=dataset)
    if dataset == "ssb2":
        split = read(Path(row["split_source"]))
        evaluator = HarborGepaEvaluator(
            SSB_DATASET, execution_dir / "trials", split, SSB_AGENT, SSB_MODEL,
            workers=1, smoke=False, environment=ENVIRONMENT,
            execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
        )
        rows = evaluator.evaluate(candidate, [row["task"]], stage="calibration", seed=row["evaluation_seed"])
        return rows[0].score
    module = office_module()
    split = read(Path(row["split_source"]))
    evaluator = module.OfficeEvaluator(
        WORKBUDDY, execution_dir, split, workers=1,
        execution_id=row["execution_id"], evaluation_seed=row["evaluation_seed"],
    )
    rows = evaluator.evaluate(candidate, [row["task"]], stage="calibration", seed=row["evaluation_seed"])
    return rows[0].score


def run_one(row, run_dir, max_attempts):
    execution_dir = run_dir / "executions" / row["execution_id"]
    ledger_path = execution_dir / "ledger.json"
    ledger = read(ledger_path) if ledger_path.is_file() else dict(
        execution_id=row["execution_id"], dataset=row["dataset"], task=row["task"],
        cluster=row["cluster"], repeat=row["repeat"], block=row["block"],
        within_block=row["within_block"], mechanism=row["mechanism"],
        scoring_protocol=row["scoring_protocol"], candidate_sha256=row["candidate_sha256"],
        evaluation_seed=row["evaluation_seed"], attempts=[], result=None,
    )
    if ledger.get("result") is not None:
        return ledger
    attempt_number = len(ledger["attempts"]) + 1
    if attempt_number > max_attempts:
        return ledger
    attempt = dict(attempt=attempt_number, dispatch_started_at=now(), concurrency=None,
                   status="running", error=None, score=None, artifacts=None)
    ledger["attempts"].append(attempt)
    save(ledger_path, ledger)
    process_started = time.monotonic()
    try:
        score = dispatch(row["dataset"], row, run_dir)
        attempt["score"] = score_record(score)
        attempt["artifacts"] = extract_record(row["dataset"], execution_dir)
        attempt["status"] = "completed" if score.status == "completed" else "infra_failed"
        ledger["result"] = attempt["score"] if score.status == "completed" else None
    except Exception as error:  # Retain the failed attempt instead of hiding it.
        attempt["status"] = "infra_failed"
        attempt["error"] = f"{type(error).__name__}: {error}"
    attempt["dispatch_finished_at"] = now()
    attempt["elapsed_seconds"] = time.monotonic() - process_started
    save(ledger_path, ledger)
    return ledger


def execute_ids(manifest, ids, run_dir, max_attempts):
    for execution_id in ids:
        row = next(r for r in manifest["executions"] if r["execution_id"] == execution_id)
        row["_manifest"] = manifest
        ledger = run_one(row, run_dir, max_attempts)
        result = ledger.get("result")
        print(json.dumps(dict(execution_id=execution_id,
                              status="completed" if result else "failed",
                              reward=None if result is None else result["reward"],
                              error=ledger["attempts"][-1]["error"]), ensure_ascii=False), flush=True)


def planned_blocks(manifest, stage):
    rows = manifest["executions"]
    if stage == "first-pair":
        first = {}
        for row in rows:
            first.setdefault(row["dataset"], row["task"])
        rows = [r for r in rows if r["task"] == first[r["dataset"]]]
    elif stage == "remaining":
        first = {}
        for row in manifest["executions"]:
            first.setdefault(row["dataset"], row["task"])
        rows = [r for r in manifest["executions"] if r["task"] != first[r["dataset"]]]
    blocks = {}
    for row in rows:
        blocks.setdefault((row["dataset"], row["task"]), []).append(row)
    return [sorted(v, key=lambda r: r["within_block"]) for v in blocks.values()]


def orchestrate(manifest, stage, run_dir, max_blocks, max_attempts):
    log_path = run_dir / "calibration/dispatch.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def write(event):
        with _LOCK:
            with log_path.open("a") as log:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")

    blocks = planned_blocks(manifest, stage)
    write(dict(event="stage_start", stage=stage, blocks=len(blocks), timestamp=now(),
               max_blocks=max_blocks))

    def run_block(block):
        for row in block:
            started = now()
            write(dict(event="dispatch", execution_id=row["execution_id"], block=row["block"],
                       timestamp=started))
            command = [sys.executable, str(Path(__file__).resolve()), "--execute-id", row["execution_id"],
                       "--run-dir", str(run_dir), "--max-attempts", str(max_attempts)]
            completed = subprocess.run(command, capture_output=True, text=True)
            write(dict(event="dispatch_end", execution_id=row["execution_id"], timestamp=now(),
                       returncode=completed.returncode,
                       stdout=completed.stdout.strip()[-2000:],
                       stderr=completed.stderr.strip()[-2000:]))

    with ThreadPoolExecutor(max_workers=max_blocks) as pool:
        list(pool.map(run_block, blocks))
    write(dict(event="stage_end", stage=stage, timestamp=now()))


def verify_first_pair(manifest, run_dir):
    first = {}
    for row in manifest["executions"]:
        first.setdefault(row["dataset"], row["task"])
    checks = {}
    for dataset, task in first.items():
        rows = [r for r in manifest["executions"] if r["dataset"] == dataset and r["task"] == task]
        ledgers = [read(run_dir / "executions" / r["execution_id"] / "ledger.json") for r in rows]
        paths = [l["attempts"][-1].get("artifacts", {}).get("trial_path") for l in ledgers]
        starts = [l["attempts"][-1].get("artifacts", {}).get("trial_started_at") for l in ledgers]
        requests = [l["attempts"][-1].get("artifacts", {}).get("model_requests") or
                    [l["attempts"][-1].get("artifacts", {}).get("run_protocol")] for l in ledgers]
        checks[dataset] = dict(
            task=task,
            execution_ids=[r["execution_id"] for r in rows],
            trial_paths=paths,
            trial_started_at=starts,
            model_request_records=requests,
            distinct_trial_paths=len(set(filter(None, paths))) == 2,
            distinct_timestamps=len(set(filter(None, starts))) == 2,
            request_records_present=all(any(x for x in group) for group in requests),
            completed=all(l.get("result") is not None for l in ledgers),
        )
        checks[dataset]["passed"] = all(checks[dataset][k] for k in
                                        ("distinct_trial_paths", "distinct_timestamps",
                                         "request_records_present", "completed"))
    report = dict(timestamp=now(), checks=checks, passed=all(c["passed"] for c in checks.values()))
    save(run_dir / "prepare/cache_acceptance/first_pair.json", report)
    if not report["passed"]:
        raise ValueError(f"First-pair acceptance failed: {report}")
    return report


def report(run_dir):
    manifest = load_manifest(run_dir / "prepare/calibration_manifest.json")
    rows = []
    for row in manifest["executions"]:
        ledger = read(run_dir / "executions" / row["execution_id"] / "ledger.json")
        result = ledger.get("result")
        attempts = ledger["attempts"]
        last = attempts[-1]
        rows.append(dict(
            **{k: row[k] for k in ("execution_id", "dataset", "task", "cluster", "category", "repeat",
                                   "block", "within_block", "mechanism", "scoring_protocol")},
            status=last["status"],
            completed=result is not None,
            score=result,
            attempts=len(attempts),
            error=last.get("error"),
            trial_path=(last.get("artifacts") or {}).get("trial_path"),
            trial_started_at=(last.get("artifacts") or {}).get("trial_started_at"),
            elapsed_seconds=last.get("elapsed_seconds"),
            model_request_count=(last.get("artifacts") or {}).get("model_request_count"),
        ))
    save(run_dir / "calibration/calibration_ledger.json", dict(rows=rows, timestamp=now()))
    summary = {}
    for dataset in ("ssb2", "office"):
        subset = [r for r in rows if r["dataset"] == dataset]
        summary[dataset] = dict(
            planned=len(subset),
            dispatched=sum(r["attempts"] >= 1 for r in subset),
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
    save(run_dir / "calibration/denominators.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-id", help="run exactly one planned execution")
    parser.add_argument("--stage", choices=("first-pair", "remaining", "all"), default="all")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--blocks", type=int, default=2, help="concurrent task blocks (r1/r2 stay ordered)")
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--verify-first-pair", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    load_dotenv(ROOT / ".env")
    manifest = load_manifest(run_dir / "prepare/calibration_manifest.json")
    if args.execute_id:
        execute_ids(manifest, [args.execute_id], run_dir, args.max_attempts)
    elif args.verify_first_pair:
        print(json.dumps(verify_first_pair(manifest, run_dir), indent=2))
    elif args.report:
        print(json.dumps(report(run_dir), indent=2))
    else:
        orchestrate(manifest, args.stage, run_dir, args.blocks, args.max_attempts)


if __name__ == "__main__":
    main()
