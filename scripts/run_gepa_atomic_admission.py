"""Run Day 1-2 capability-floor admission and execution-identity verification."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import threading
import time
from urllib.request import Request, urlopen

import yaml
from dotenv import load_dotenv

from agent_research.benchmarks.harbor_environment import (
    load_environment_config,
    save_environment_snapshot,
)
from agent_research.common.config import compose_config, extension_options
from agent_research.common.llm import resolve_model_config
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.audit import run_canary_check
from agent_research.optimizations.gepa_context.manifest import (
    GepaContextConfig,
    seed_prompt_path,
)
from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
from gepa import Candidate
from gepa.engine import read, save
from gepa.types import digest

_LEDGER_LOCK = threading.Lock()
OP_PRIORITY = {"fill": 0, "italic": 1, "bold": 2, "dual_constraint": 3, "wrapText": 4}


def calibration_module():
    spec = importlib.util.spec_from_file_location("calibration_runner", ROOT / "scripts/run_gepa_calibration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_cluster_tasks(split: dict) -> list[str]:
    by_cluster: dict[str, list[str]] = {}
    tasks_meta = split["tasks"]
    for task_id in split["train"]:
        cid = tasks_meta[task_id]["cluster_id"]
        by_cluster.setdefault(cid, []).append(task_id)

    def task_key(t: str):
        cat = tasks_meta[t].get("category", "")
        return (OP_PRIORITY.get(cat, 99), t)

    chosen = []
    for cid in sorted(by_cluster):
        chosen.append(min(by_cluster[cid], key=task_key))
    chosen.sort(key=task_key)
    return chosen


def probe_endpoint(model_profile: dict, smoke: bool) -> dict:
    if smoke:
        return {"smoke": True, "checked": False, "context_headroom_ok": True}
    base_url = str(model_profile.get("base_url", "")).rstrip("/")
    model_name = str(model_profile.get("name", ""))
    short_name = model_name.removeprefix("openai/")
    max_in = model_profile.get("max_input_tokens")
    max_out = model_profile.get("max_output_tokens")
    info = {
        "base_url": base_url,
        "configured_model": model_name,
        "max_input_tokens": max_in,
        "max_output_tokens": max_out,
        "checked": False,
        "endpoint_reachable": False,
        "context_headroom_ok": None,
    }
    if not base_url.startswith(("http://", "https://")):
        return info
    req = Request(base_url + "/models", headers={"Accept": "application/json"})
    with urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode())
    info["checked"] = True
    info["endpoint_reachable"] = True
    models = payload.get("data") or []
    matched = next((m for m in models if m.get("id") in {short_name, model_name}), models[0] if models else None)
    if matched:
        served_len = matched.get("max_model_len")
        info["served_model_id"] = matched.get("id")
        info["served_root"] = matched.get("root")
        info["served_max_model_len"] = served_len
        if served_len and max_in is not None and max_out is not None:
            info["context_headroom_ok"] = (max_in + max_out) <= served_len
            if not info["context_headroom_ok"]:
                raise ValueError(
                    f"Context budget {max_in}+{max_out} exceeds served max_model_len={served_len}"
                )
    return info


def build_admission_plan(args) -> tuple[dict, Path, Path, Path]:
    cfg = yaml.safe_load(args.experiment_config.read_text())
    split_path = (args.split_file or (ROOT / cfg["split_file"])).expanduser().resolve()
    split = read(split_path)
    dataset = args.dataset.expanduser().resolve()
    selected = select_cluster_tasks(split)
    for t in selected:
        if not (dataset / t / "task.toml").is_file():
            raise FileNotFoundError(f"Missing task {t} in {dataset}")

    prompt_path = None
    if cfg.get("prompt_config"):
        prompt_path = (ROOT / cfg["prompt_config"]).resolve()
    elif cfg.get("seed_preset"):
        prompt_path = seed_prompt_path(cfg["seed_preset"])

    agent_path = (ROOT / cfg["agent_config"]).resolve()
    model_path = (ROOT / cfg["model_config"]).resolve()
    env_path = (ROOT / cfg.get("environment_config", "configs/environments/harbor_docker_submission.yaml")).resolve()

    composed, sources = compose_config(agent_path, model_path, prompt_path)
    mech = GepaContextConfig.model_validate(extension_options(composed, "gepa_context"))
    canary = run_canary_check(composed["prompts"], mech.trigger, mech.slots)
    candidate = Candidate("c0", mech.slots)

    rows = []
    for idx, task_id in enumerate(selected):
        repeats = (1, 2) if idx == 0 else (1,)
        for r in repeats:
            rows.append({
                "execution_id": f"adm-{task_id}-r{r}",
                "task": task_id,
                "cluster": split["tasks"][task_id]["cluster_id"],
                "category": split["tasks"][task_id]["category"],
                "repeat": r,
                "candidate_sha256": candidate.sha256,
                "evaluation_seed": cfg.get("evaluation_seed", 42),
            })

    plan = {
        "experiment_config": str(args.experiment_config.resolve()),
        "dataset": str(dataset),
        "split_path": str(split_path),
        "split_sha256": digest(split),
        "selected_tasks": selected,
        "identity_pair_task": selected[0],
        "candidate": candidate.record(),
        "canary_changed_calls": canary["changed_calls"],
        "sources": sources,
        "max_dispatches": args.max_dispatches,
        "timebox_minutes": args.timebox_minutes,
        "rows": rows,
    }
    return plan, agent_path, model_path, env_path


def _reserve_dispatch(ledger_path: Path, row: dict, max_dispatches: int, started_monotonic: float, timebox_seconds: float) -> bool:
    if (time.monotonic() - started_monotonic) >= timebox_seconds:
        return False
    with _LEDGER_LOCK:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = read(ledger_path) if ledger_path.is_file() else []
            if len(entries) >= max_dispatches:
                return False
            entries.append({"execution_id": row["execution_id"], "task": row["task"], "ts": time.time()})
            save(ledger_path, entries)
            return True


def execute_admission(args, plan: dict, agent_path: Path, model_path: Path, env_path: Path, calibration):
    out = args.output
    snapshots = out / "config_snapshot"
    snapshots.mkdir(parents=True, exist_ok=True)
    environment, _ = load_environment_config(env_path)
    save_environment_snapshot(environment, out)

    raw_model = yaml.safe_load(model_path.read_text())["model"]
    concrete_model = resolve_model_config(raw_model)
    if concrete_model.get("api_key"):
        os.environ["GEPA_SUBJECT_API_KEY"] = concrete_model["api_key"]
    protected_model = raw_model | concrete_model | {
        "resolved": True,
        "api_key": "${GEPA_SUBJECT_API_KEY}" if concrete_model.get("api_key") else None,
    }
    subject_snap = snapshots / "subject.yaml"
    subject_snap.write_text(yaml.safe_dump({"model": protected_model}))

    prompt_path = Path(plan["sources"]["prompts"]["path"])
    composed, _ = compose_config(agent_path, model_path, prompt_path)
    composed["model"] = protected_model
    agent_snap = snapshots / "A.yaml"
    agent_snap.write_text(yaml.safe_dump(composed))

    endpoint_info = probe_endpoint(raw_model, args.smoke)
    save(out / "endpoint_snapshot.json", endpoint_info)

    split = read(Path(plan["split_path"]))
    candidate = Candidate.load(plan["candidate"])
    dataset = Path(plan["dataset"])
    ledger_path = out / "dispatch_ledger.json"
    started = time.monotonic()
    timebox_seconds = args.timebox_minutes * 60.0

    def run_row(row: dict):
        exec_dir = out / "executions" / row["execution_id"]
        exec_ledger = exec_dir / "ledger.json"
        if exec_ledger.is_file() and read(exec_ledger).get("result") is not None:
            return read(exec_ledger)

        def evaluate(attempt_dir: Path):
            if not _reserve_dispatch(ledger_path, row, args.max_dispatches, started, timebox_seconds):
                raise RuntimeError("Admission dispatch or timebox budget reached")
            ev = HarborGepaEvaluator(
                dataset,
                attempt_dir / "trials",
                split,
                agent_snap,
                subject_snap,
                workers=1,
                smoke=args.smoke,
                environment=snapshots / "environment.yaml",
                execution_id=row["execution_id"],
                evaluation_seed=row["evaluation_seed"],
            )
            return ev.evaluate(candidate, [row["task"]], stage="admission", seed=row["evaluation_seed"])[0].score

        return calibration.finish_execution(
            lambda: calibration.run_attempt(row, exec_dir, "ssb2", evaluate, max_attempts=args.max_attempts),
            args.max_attempts,
        )

    first_rows = [r for r in plan["rows"] if r["task"] == plan["identity_pair_task"]]
    for row in first_rows:
        run_row(row)

    r1_dir = out / "executions" / first_rows[0]["execution_id"]
    before_attempts = len(read(r1_dir / "ledger.json")["attempts"])
    before_dispatches = len(read(ledger_path)) if ledger_path.is_file() else 0
    calibration.run_attempt(
        first_rows[0],
        r1_dir,
        "ssb2",
        lambda _: (_ for _ in ()).throw(AssertionError("Resume unexpectedly re-dispatched")),
        max_attempts=args.max_attempts,
    )
    after_attempts = len(read(r1_dir / "ledger.json")["attempts"])
    after_dispatches = len(read(ledger_path)) if ledger_path.is_file() else 0
    save(
        out / "identity_check.json",
        {
            "r1_attempts_before_resume": before_attempts,
            "r1_attempts_after_resume": after_attempts,
            "dispatches_before_resume": before_dispatches,
            "dispatches_after_resume": after_dispatches,
            "resume_idempotent_verified": (before_attempts == after_attempts and before_dispatches == after_dispatches),
        },
    )

    remaining = [r for r in plan["rows"] if r["task"] != plan["identity_pair_task"]]
    workers = args.workers or yaml.safe_load(args.experiment_config.read_text()).get("resource_allocation", {}).get("recommended_workers", {}).get("admission", 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_row, remaining))


def build_report(args, plan: dict, calibration) -> dict:
    out = args.output
    ledgers = {}
    for row in plan["rows"]:
        path = out / "executions" / row["execution_id"] / "ledger.json"
        ledgers[row["execution_id"]] = calibration.read_ledger(path, row)

    id_task = plan["identity_pair_task"]
    r1_ledger = ledgers[f"adm-{id_task}-r1"]
    r2_ledger = ledgers[f"adm-{id_task}-r2"]
    r1_art = (calibration.last_attempt(r1_ledger).get("artifacts") or {})
    r2_art = (calibration.last_attempt(r2_ledger).get("artifacts") or {})
    identity_two_trials_verified = (
        r1_ledger.get("result") is not None
        and r2_ledger.get("result") is not None
        and r1_art.get("trial_path") != r2_art.get("trial_path")
    )
    if not r1_art.get("trial_path") and not args.smoke:
        identity_two_trials_verified = False

    identity_check = read(out / "identity_check.json") if (out / "identity_check.json").is_file() else {}
    resume_idempotent_verified = bool(identity_check.get("resume_idempotent_verified", False))

    primary_rows = [ledgers[f"adm-{t}-r1"] for t in plan["selected_tasks"]]
    scorable = [l for l in primary_rows if l.get("result") is not None and l["result"].get("status") == "completed"]
    delivered = [l for l in scorable if l["result"].get("delivery") == "delivered"]
    strict_passes = [l for l in scorable if l["result"].get("reward") == 1.0]
    wall_times = [l["result"]["wall_seconds"] for l in scorable if l["result"].get("wall_seconds") is not None]

    scorable_n = len(scorable)
    delivered_n = len(delivered)
    strict_n = len(strict_passes)

    if scorable_n < 8 or delivered_n < 7:
        next_action = "fix_infra_or_context_error"
    elif strict_n < 3:
        next_action = "trigger_27b_fallback"
    elif strict_n >= 7:
        next_action = "supplement_dev_dual_constraint"
    else:
        next_action = "proceed_to_search"

    admitted = (
        scorable_n == 8
        and delivered_n >= 7
        and 3 <= strict_n <= 6
        and (identity_two_trials_verified or args.smoke)
        and resume_idempotent_verified
    )

    exp_cfg = yaml.safe_load(args.experiment_config.read_text())
    rec = exp_cfg.get("resource_allocation", {}).get("recommended_workers", {})
    search_w = max(1, int(rec.get("search", 8)))
    final_w = max(1, int(rec.get("final_eval", 16)))
    mean_wall = mean(wall_times) if wall_times else None
    proj_search_min = (42 * mean_wall / search_w / 60.0) if mean_wall is not None else None
    proj_final_min = (36 * mean_wall / final_w / 60.0) if mean_wall is not None else None

    dispatch_count = len(read(out / "dispatch_ledger.json")) if (out / "dispatch_ledger.json").is_file() else 0
    report = {
        "experiment_config": plan["experiment_config"],
        "canary_passed": True,
        "identity_pair_task": id_task,
        "identity_two_trials_verified": identity_two_trials_verified,
        "resume_idempotent_verified": resume_idempotent_verified,
        "planned_logical_executions": len(plan["rows"]),
        "physical_dispatches": dispatch_count,
        "scorable_tasks": scorable_n,
        "delivered_tasks": delivered_n,
        "strict_passes": strict_n,
        "admitted": admitted,
        "recommended_next_action": next_action,
        "mean_wall_seconds": mean_wall,
        "projected_search_minutes": proj_search_min,
        "projected_final_minutes": proj_final_min,
        "tasks": [
            {
                "task": t,
                "cluster": ledgers[f"adm-{t}-r1"]["cluster"],
                "category": ledgers[f"adm-{t}-r1"]["category"],
                "result": ledgers[f"adm-{t}-r1"].get("result"),
            }
            for t in plan["selected_tasks"]
        ],
    }
    save(out / "admission_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/instructexcel-workbook-atomic")
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-dispatches", type=int, default=12)
    parser.add_argument("--timebox-minutes", type=float, default=30.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()

    load_dotenv(ROOT / ".env")
    calibration = calibration_module()
    plan, agent_path, model_path, env_path = build_admission_plan(args)
    locked = calibration.lock_plan(args.output / "admission_plan.json", plan)
    if args.plan_only:
        print(json.dumps({
            "output": str(args.output),
            "selected_tasks": locked["selected_tasks"],
            "planned_logical_executions": len(locked["rows"]),
            "max_dispatches": locked["max_dispatches"],
            "canary_changed_calls": locked["canary_changed_calls"],
        }, indent=2))
        return
    if args.execute:
        execute_admission(args, locked, agent_path, model_path, env_path, calibration)
    if args.report:
        print(json.dumps(build_report(args, locked, calibration), indent=2))


if __name__ == "__main__":
    main()
