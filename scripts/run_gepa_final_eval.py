"""One-shot final evaluation on a locked panel, with explicit panel status.

This runner never selects or edits a candidate. It locks every arm hash before
dispatch, evaluates the common panel, and writes a paired table plus cluster
bootstrap intervals. When only the historical test panel is available the
report is marked as an unblinded exploratory replication.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from hashlib import sha256
import importlib.util
from itertools import permutations
import json
import os
from pathlib import Path
from random import Random
from statistics import mean
import threading
import time

import yaml
from dotenv import load_dotenv

from agent_research.benchmarks.harbor_environment import (
    load_environment_config,
    save_environment_snapshot,
)
from agent_research.common.config import compose_config, extension_options
from agent_research.common.llm import resolve_model_config
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.analysis import (
    leave_one_cluster_out,
    missing_bounds_pp,
)
from agent_research.optimizations.gepa_context.manifest import (
    SEED,
    GepaContextConfig,
    seed_prompt_path,
)
from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
from gepa import Candidate, EvalScore
from gepa.engine import read, save
from gepa.types import digest

SPLIT = ROOT / "results/gepa-qwen4b-featherless-20261205/split_manifest.json"
OFFICE_SPLIT = ROOT / "results/gepa-office-qwen4b-featherless/split.json"
DATASET = ROOT / "datasets/spreadsheetbench-v2"
MODEL = ROOT / "configs/models/local_qwen35-4b.yaml"
ENVIRONMENT = ROOT / "configs/environments/harbor_docker.yaml"
AGENTS = {
    "A": ROOT / "configs/agents/gepa_swe.yaml",
    "B": ROOT / "configs/agents/gepa_swe_timing_b.yaml",
    "R": ROOT / "configs/agents/gepa_swe_repair.yaml",
}
_DISPATCH_LOCK = threading.Lock()


def calibration_module():
    spec = importlib.util.spec_from_file_location(
        "calibration_runner", ROOT / "scripts/run_gepa_calibration.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def office_module():
    spec = importlib.util.spec_from_file_location("office_runner", ROOT / "scripts/run_gepa_office.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_atomic_profiles(args) -> dict:
    """Resolve explicit Harbor profiles, preserving the original atomic defaults."""
    ssb = getattr(args, "dataset", "atomic") == "ssb2"
    default_env = ENVIRONMENT if ssb else ROOT / "configs/environments/harbor_docker_submission.yaml"
    exp_cfg = yaml.safe_load(args.experiment_config.read_text()) if args.experiment_config else {}
    agent_a = (
        args.agent_config
        or (ROOT / exp_cfg["agent_config"] if exp_cfg.get("agent_config") else AGENTS["A"])
    ).expanduser().resolve()
    agent_b = (
        (ROOT / exp_cfg["timing_b_config"]).expanduser().resolve()
        if exp_cfg.get("timing_b_config")
        else AGENTS["B"].resolve()
    )
    model_path = (
        args.model_config
        or (ROOT / exp_cfg["model_config"] if exp_cfg.get("model_config") else MODEL)
    ).expanduser().resolve()
    env_path = (
        args.environment_config
        or (ROOT / exp_cfg["environment_config"] if exp_cfg.get("environment_config") else default_env)
    ).expanduser().resolve()
    prompt_path = None
    if args.prompt_config:
        prompt_path = args.prompt_config.expanduser().resolve()
    elif exp_cfg.get("prompt_config"):
        prompt_path = (ROOT / exp_cfg["prompt_config"]).expanduser().resolve()
    elif exp_cfg.get("seed_preset"):
        prompt_path = seed_prompt_path(exp_cfg["seed_preset"]).resolve()
    agent_r = (
        (ROOT / exp_cfg["repair_config"]).expanduser().resolve()
        if exp_cfg.get("repair_config")
        else AGENTS["R"].resolve()
    )
    # Never inherit another harness's timing or repair arm from historical defaults.
    agents = {"A": agent_a}
    harness = compose_config(agent_a, model_path, prompt_path)[0]["harness"]["name"]
    for mechanism, path in (("B", agent_b), ("R", agent_r)):
        if compose_config(path, model_path, prompt_path)[0]["harness"]["name"] == harness:
            agents[mechanism] = path
    return {
        "agents": agents,
        "model": model_path,
        "environment": env_path,
        "prompt": prompt_path,
        "experiment_config": str(args.experiment_config.resolve()) if args.experiment_config else None,
    }


def load_arms(dataset, arms_path, profiles=None):
    spec = read(arms_path)
    arms = {}
    default_slots = dict(SEED)
    default_mechanism = {"atomic": "A", "ssb2": "B", "office": "office"}[dataset]
    if dataset in {"ssb2", "atomic"} and profiles is not None:
        if default_mechanism not in profiles["agents"]:
            default_mechanism = "A"
        composed, _ = compose_config(profiles["agents"]["A"], profiles["model"], profiles["prompt"])
        default_slots = GepaContextConfig.model_validate(
            extension_options(composed, "gepa_context")
        ).slots
    for name, item in spec.items():
        if item.get("candidate"):
            record = read(Path(item["candidate"]).expanduser().resolve())
            candidate = Candidate.load(record)
        else:
            if dataset == "office":
                slots = yaml.safe_load((ROOT / "configs/agents/gepa_office.yaml").read_text())["extensions"][0]["slots"]
            else:
                slots = default_slots
            candidate = Candidate("c0", slots)
        arms[name] = dict(
            candidate=candidate,
            mechanism=item.get("mechanism", default_mechanism),
        )
    return arms


def _select_stratified_zero_dose_tasks(tasks, split, limit):
    by_stratum = {}
    meta = split["tasks"]
    for t in tasks:
        cat = meta[t].get("stratum") or meta[t].get("category") or "default"
        by_stratum.setdefault(cat, []).append(t)
    selected = []
    while len(selected) < limit and any(by_stratum.values()):
        for cat in list(by_stratum):
            if by_stratum[cat] and len(selected) < limit:
                selected.append(by_stratum[cat].pop(0))
    return selected


def build_plan(
    dataset,
    arms,
    panel,
    repeats,
    evaluation_seed=42,
    split_file=None,
    dataset_root=None,
    *,
    profiles=None,
    max_dispatches=None,
    timebox_minutes=None,
    zero_dose_diagnostic_tasks=4,
    full_zero_dose_panel=False,
):
    historical_split = SPLIT if dataset == "ssb2" else OFFICE_SPLIT
    if dataset == "atomic" and split_file is None:
        raise ValueError("--split-file is required when --dataset atomic")
    split_path = (split_file or historical_split).expanduser().resolve()
    split = read(split_path)
    tasks = list(split["h3_panel" if panel == "h3_panel" else "test"])
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("Evaluation panel must contain distinct tasks")
    allowed = set(AGENTS) if dataset in {"ssb2", "atomic"} else {"office"}
    if profiles is not None:
        allowed.intersection_update(profiles["agents"])
    if not arms or any(item["mechanism"] not in allowed for item in arms.values()):
        raise ValueError(f"Expected arms with mechanisms from {sorted(allowed)}")

    zero_dose_deployment = False
    if (
        dataset == "atomic"
        and len(arms) == 2
        and len({v["candidate"].sha256 for v in arms.values()}) == 1
        and len({v["mechanism"] for v in arms.values()}) == 1
        and not full_zero_dose_panel
    ):
        zero_dose_deployment = True
        tasks = _select_stratified_zero_dose_tasks(tasks, split, max(1, zero_dose_diagnostic_tasks))

    if dataset == "atomic":
        resolved_dataset = (dataset_root or (ROOT / "datasets/atomic-workbook-heldout-v1")).expanduser().resolve()
        for t in tasks:
            if not (resolved_dataset / t / "task.toml").is_file():
                raise FileNotFoundError(f"Missing task {t} under {resolved_dataset}")
    elif dataset == "ssb2":
        resolved_dataset = (dataset_root or DATASET).expanduser().resolve()
    else:
        resolved_dataset = None

    split_hash = digest(split)
    rows = []
    for task_index, task in enumerate(tasks):
        rng = Random(digest([split_hash, task]))
        for repeat in range(1, repeats + 1):
            if dataset == "atomic" and repeats == 1 and len(arms) in {2, 3}:
                arm_names = list(permutations(arms))[task_index % (2 if len(arms) == 2 else 6)]
                arm_names = list(arm_names)
            else:
                arm_names = list(arms)
                rng.shuffle(arm_names)
            for order_idx, arm in enumerate(arm_names, start=1):
                item = arms[arm]
                rows.append(
                    dict(
                        execution_id=f"final-{dataset}-{arm}-{task}-r{repeat}",
                        arm=arm,
                        task=task,
                        repeat=repeat,
                        planned_order_within_task=order_idx,
                        cluster=split["tasks"][task]["cluster_id" if dataset in {"ssb2", "atomic"} else "cluster"],
                        category=split["tasks"][task].get("stratum") or split["tasks"][task].get("category", ""),
                        mechanism=item["mechanism"],
                        candidate_sha256=item["candidate"].sha256,
                        evaluation_seed=evaluation_seed,
                    )
                )

    if dataset == "atomic":
        panel_status = split.get("panel_provenance") or "locked_atomic_panel"
    else:
        panel_status = (
            "unblinded_historical_subset"
            if panel == "h3_panel"
            else "unblinded_exploratory_replication"
        )
        if split_path != historical_split.resolve():
            panel_status = "custom_panel_requires_exposure_review"

    if dataset in {"ssb2", "atomic"} and profiles is not None:
        profile_paths = [
            profiles["model"],
            profiles["environment"],
            *sorted({profiles["agents"][item["mechanism"]] for item in arms.values()}, key=str),
            *([profiles["prompt"]] if profiles["prompt"] is not None else []),
        ]
    elif dataset in {"ssb2", "atomic"}:
        profile_paths = [MODEL, ENVIRONMENT, *AGENTS.values()]
    else:
        profile_paths = [
            MODEL,
            ROOT / "configs/agents/gepa_office.yaml",
            ROOT / "configs/prompts/gepa_office.yaml",
        ]

    profile_sha256 = {}
    for p in profile_paths:
        key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p.resolve())
        profile_sha256[key] = sha256(p.read_bytes()).hexdigest()

    return dict(
        dataset=dataset,
        panel=panel,
        panel_status=panel_status,
        zero_dose_deployment=zero_dose_deployment,
        tasks=tasks,
        split_path=str(split_path),
        split_sha256=split_hash,
        dataset_root=str(resolved_dataset) if resolved_dataset is not None else None,
        resolved_profiles={
            "model": str(profiles["model"]) if profiles else str(MODEL.resolve()),
            "environment": str(profiles["environment"]) if profiles else str(ENVIRONMENT.resolve()),
            "agents": {k: str(v) for k, v in (profiles["agents"] if profiles else AGENTS).items()},
            "prompt": str(profiles["prompt"]) if (profiles and profiles["prompt"]) else None,
            "experiment_config": profiles.get("experiment_config") if profiles else None,
        },
        profile_sha256=profile_sha256,
        max_dispatches=max_dispatches,
        timebox_minutes=timebox_minutes,
        arms={k: v["candidate"].record() for k, v in arms.items()},
        rows=rows,
    )


def _snapshot_atomic_profiles(plan: dict, out_root: Path) -> dict:
    snapshots = out_root / "config_snapshot"
    snapshots.mkdir(parents=True, exist_ok=True)
    env_src = Path(plan["resolved_profiles"]["environment"])
    environment, _ = load_environment_config(env_src)
    save_environment_snapshot(environment, out_root)

    model_src = Path(plan["resolved_profiles"]["model"])
    raw_model = yaml.safe_load(model_src.read_text())["model"]
    concrete = resolve_model_config(raw_model)
    if concrete.get("api_key"):
        os.environ["GEPA_SUBJECT_API_KEY"] = concrete["api_key"]
    protected = raw_model | concrete | {
        "resolved": True,
        "api_key": "${GEPA_SUBJECT_API_KEY}" if concrete.get("api_key") else None,
    }
    subject_snap = snapshots / "subject.yaml"
    subject_snap.write_text(yaml.safe_dump({"model": protected}))

    prompt_src = Path(plan["resolved_profiles"]["prompt"]) if plan["resolved_profiles"].get("prompt") else None
    agent_snaps = {}
    for mech, agent_str in plan["resolved_profiles"]["agents"].items():
        agent_path = Path(agent_str)
        if not agent_path.is_file():
            continue
        composed, _ = compose_config(agent_path, model_src, prompt_src)
        composed["model"] = protected
        snap_path = snapshots / f"{mech}.yaml"
        snap_path.write_text(yaml.safe_dump(composed))
        agent_snaps[mech] = snap_path
    return {"environment": snapshots / "environment.yaml", "model": subject_snap, "agents": agent_snaps}


def _reserve_dispatch(out_root: Path, row: dict, max_dispatches, started_monotonic: float, timebox_minutes) -> bool:
    if timebox_minutes is not None and (time.monotonic() - started_monotonic) >= timebox_minutes * 60.0:
        return False
    ledger_path = out_root / "dispatch_ledger.json"
    with _DISPATCH_LOCK:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = read(ledger_path) if ledger_path.is_file() else []
            if max_dispatches is not None and len(entries) >= max_dispatches:
                return False
            entries.append({"execution_id": row["execution_id"], "task": row["task"], "arm": row["arm"], "ts": time.time()})
            save(ledger_path, entries)
            return True


def execute_one(row, plan, out_root, dataset, calibration, max_attempts, *, snapshots=None, smoke=False, started_monotonic=None):
    if started_monotonic is None:
        started_monotonic = time.monotonic()
    scan = out_root / "executions" / row["execution_id"]
    candidate = Candidate.load(plan["arms"][row["arm"]])
    if candidate.sha256 != row["candidate_sha256"]:
        raise ValueError(f"Plan candidate does not match {row['execution_id']}")
    split = read(Path(plan["split_path"]))
    if digest(split) != plan["split_sha256"]:
        raise ValueError("Evaluation split changed")
    cal_dataset = "ssb2" if dataset == "atomic" else dataset

    def evaluate(attempt_dir):
        if not _reserve_dispatch(
            out_root, row, plan.get("max_dispatches"), started_monotonic, plan.get("timebox_minutes")
        ):
            raise RuntimeError("Stage max_dispatches or timebox_minutes reached")
        if dataset in {"ssb2", "atomic"}:
            agent_cfg = snapshots["agents"][row["mechanism"]] if snapshots else AGENTS[row["mechanism"]]
            model_cfg = snapshots["model"] if snapshots else MODEL
            env_cfg = snapshots["environment"] if snapshots else ENVIRONMENT
            evaluator = HarborGepaEvaluator(
                Path(plan["dataset_root"]),
                attempt_dir / "trials",
                split,
                agent_cfg,
                model_cfg,
                workers=1,
                smoke=smoke,
                environment=env_cfg,
                execution_id=row["execution_id"],
                evaluation_seed=row["evaluation_seed"],
            )
        else:
            office = office_module()
            evaluator = office.OfficeEvaluator(
                ROOT.parent / "workbuddy-bench",
                attempt_dir,
                split,
                workers=1,
                execution_id=row["execution_id"],
                evaluation_seed=row["evaluation_seed"],
            )
        return evaluator.evaluate(
            candidate, [row["task"]], stage="final", seed=row["evaluation_seed"]
        )[0].score

    return calibration.finish_execution(
        lambda: calibration.run_attempt(row, scan, cal_dataset, evaluate, max_attempts=max_attempts),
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
    if len(ids) < 2:
        return None
    samples = []
    for _ in range(replicates):
        sample = []
        for _ in ids:
            cluster = rng.choice(ids)
            sample.extend(grouped[cluster])
        samples.append(mean(sample))
    return [quantile(samples, 0.025), quantile(samples, 0.975)]


def _to_eval_score(row: dict) -> EvalScore:
    res = row.get("result")
    if res is None:
        return EvalScore(row["task"], "error", None, outcome_category="infrastructure_missing")
    return EvalScore(
        res["task_id"],
        res["status"],
        res.get("reward"),
        res.get("modification_accuracy"),
        res.get("regression_accuracy"),
        res.get("steps"),
        res.get("input_tokens"),
        res.get("output_tokens"),
        res.get("wall_seconds"),
        res.get("cost"),
        tuple(res.get("exposed_slots") or ()),
        delivery=res.get("delivery", "unknown"),
        exit_status=res.get("exit_status", ""),
        exposure_measured=res.get("exposure_measured", True),
        truncated=res.get("truncated"),
        target_style_preservation=res.get("target_style_preservation"),
        outcome_category=res.get("outcome_category", ""),
    )


def _write_per_task_csv(out_root: Path, plan: dict, ledgers: list[dict]):
    arm_names = sorted(plan["arms"])
    if len(arm_names) < 2:
        return
    plan_by_execution = {row["execution_id"]: row for row in plan["rows"]}
    long_fields = [
        "execution_id", "task", "cluster", "category", "arm", "mechanism", "candidate_sha256",
        "repeat", "planned_order_within_task", "status", "delivery", "outcome", "reward",
        "modification_accuracy", "regression_accuracy", "target_style_preservation", "steps",
        "input_tokens", "output_tokens", "wall_seconds", "v1_check_status", "selected_version",
        "v2_check_status", "repair_queries_started", "repair_actions_executed", "repair_request_attempts",
    ]
    with (out_root / "per_task_long.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=long_fields)
        writer.writeheader()
        for ledger in ledgers:
            planned = plan_by_execution[ledger["execution_id"]]
            result = ledger.get("result") or {}
            repair = result.get("post_submission_repair") or {}
            writer.writerow({
                "execution_id": ledger["execution_id"], "task": ledger["task"],
                "cluster": planned["cluster"], "category": planned.get("category", ""),
                "arm": ledger["arm"], "mechanism": planned["mechanism"],
                "candidate_sha256": planned["candidate_sha256"], "repeat": planned["repeat"],
                "planned_order_within_task": planned.get("planned_order_within_task"),
                "status": result.get("status", "missing"), "delivery": result.get("delivery", "unknown"),
                "outcome": result.get("outcome_category", "infrastructure_missing"),
                "reward": result.get("reward"), "modification_accuracy": result.get("modification_accuracy"),
                "regression_accuracy": result.get("regression_accuracy"),
                "target_style_preservation": result.get("target_style_preservation"),
                "steps": result.get("steps"), "input_tokens": result.get("input_tokens"),
                "output_tokens": result.get("output_tokens"), "wall_seconds": result.get("wall_seconds"),
                "v1_check_status": (repair.get("v1_check") or {}).get("status"),
                "selected_version": repair.get("selected_version"),
                "v2_check_status": (repair.get("v2_check") or {}).get("status"),
                "repair_queries_started": repair.get("repair_queries_started"),
                "repair_actions_executed": repair.get("repair_actions_executed"),
                "repair_request_attempts": repair.get("repair_request_attempts"),
            })
    if len(arm_names) != 2:
        by_task_arm = {(row["task"], row["arm"]): row.get("result") or {} for row in ledgers}
        fields = ["task", "cluster", "category"]
        for arm in arm_names:
            fields += [f"{arm}_{suffix}" for suffix in ("status", "delivery", "outcome", "reward", "mod", "reg", "tsp", "steps", "input_tokens", "output_tokens", "wall_s")]
        for i, left_name in enumerate(arm_names):
            for right_name in arm_names[i + 1:]:
                fields.append(f"{right_name}-{left_name}_reward_delta")
        with (out_root / "per_task_pairs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            seen_tasks = set()
            for item in plan["rows"]:
                if item["task"] in seen_tasks:
                    continue
                seen_tasks.add(item["task"])
                row = {"task": item["task"], "cluster": item["cluster"], "category": item.get("category", "")}
                for arm in arm_names:
                    result = by_task_arm.get((item["task"], arm), {})
                    for suffix, key in (("status", "status"), ("delivery", "delivery"), ("outcome", "outcome_category"),
                                        ("reward", "reward"), ("mod", "modification_accuracy"), ("reg", "regression_accuracy"),
                                        ("tsp", "target_style_preservation"), ("steps", "steps"),
                                        ("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"), ("wall_s", "wall_seconds")):
                        row[f"{arm}_{suffix}"] = result.get(key)
                for i, left_name in enumerate(arm_names):
                    for right_name in arm_names[i + 1:]:
                        left_result = by_task_arm.get((item["task"], left_name), {})
                        right_result = by_task_arm.get((item["task"], right_name), {})
                        row[f"{right_name}-{left_name}_reward_delta"] = (
                            right_result["reward"] - left_result["reward"]
                            if left_result.get("reward") is not None and right_result.get("reward") is not None else None
                        )
                writer.writerow(row)
        return
    left, right = arm_names
    by_task_arm = {}
    for row in ledgers:
        by_task_arm[(row["task"], row["arm"])] = row.get("result")
    csv_path = out_root / "per_task_pairs.csv"
    fields = [
        "task", "cluster", "category",
        f"{left}_status", f"{left}_delivery", f"{left}_outcome", f"{left}_reward",
        f"{left}_mod", f"{left}_reg", f"{left}_tsp", f"{left}_steps", f"{left}_wall_s",
        f"{right}_status", f"{right}_delivery", f"{right}_outcome", f"{right}_reward",
        f"{right}_mod", f"{right}_reg", f"{right}_tsp", f"{right}_steps", f"{right}_wall_s",
        "reward_delta",
    ]
    seen = set()
    rows = []
    for item in plan["rows"]:
        t = item["task"]
        if t in seen:
            continue
        seen.add(t)
        lr = by_task_arm.get((t, left)) or {}
        rr = by_task_arm.get((t, right)) or {}
        delta = (rr["reward"] - lr["reward"]) if (lr.get("reward") is not None and rr.get("reward") is not None) else None
        rows.append({
            "task": t,
            "cluster": item["cluster"],
            "category": item.get("category", ""),
            f"{left}_status": lr.get("status", "missing"),
            f"{left}_delivery": lr.get("delivery", "unknown"),
            f"{left}_outcome": lr.get("outcome_category", "infrastructure_missing"),
            f"{left}_reward": lr.get("reward"),
            f"{left}_mod": lr.get("modification_accuracy"),
            f"{left}_reg": lr.get("regression_accuracy"),
            f"{left}_tsp": lr.get("target_style_preservation"),
            f"{left}_steps": lr.get("steps"),
            f"{left}_wall_s": lr.get("wall_seconds"),
            f"{right}_status": rr.get("status", "missing"),
            f"{right}_delivery": rr.get("delivery", "unknown"),
            f"{right}_outcome": rr.get("outcome_category", "infrastructure_missing"),
            f"{right}_reward": rr.get("reward"),
            f"{right}_mod": rr.get("modification_accuracy"),
            f"{right}_reg": rr.get("regression_accuracy"),
            f"{right}_tsp": rr.get("target_style_preservation"),
            f"{right}_steps": rr.get("steps"),
            f"{right}_wall_s": rr.get("wall_seconds"),
            "reward_delta": delta,
        })
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(plan, out_root, dataset, calibration):
    ledgers = []
    for row in plan["rows"]:
        path = out_root / "executions" / row["execution_id"] / "ledger.json"
        ledgers.append(calibration.read_ledger(path, row))
    completed = [row for row in ledgers if row.get("result") is not None]
    clusters = {row["task"]: row["cluster"] for row in plan["rows"]}
    outcomes = ("strict_pass", "wrong_result", "missing_output", "invalid_output", "infrastructure_missing")

    arms = {}
    for arm in plan["arms"]:
        arm_ledgers = [row for row in ledgers if row["arm"] == arm]
        rows = [row for row in completed if row["arm"] == arm]
        values = {}
        for metric in ("reward", "modification_accuracy", "regression_accuracy", "target_style_preservation"):
            scores = [row["result"][metric] for row in rows if row["result"].get(metric) is not None]
            values[metric] = mean(scores) if scores else None
        usage = {}
        for key in ("steps", "input_tokens", "output_tokens", "wall_seconds"):
            vals = [row["result"][key] for row in rows if row["result"].get(key) is not None]
            usage[key] = {"sum": sum(vals) if vals else 0, "mean": mean(vals) if vals else None, "measured": len(vals)}
        repair_states = [
            row["result"]["post_submission_repair"] for row in rows
            if row["result"].get("post_submission_repair")
        ]
        repair_summary = None
        if repair_states:
            triggered = [state for state in repair_states if (state.get("v1_check") or {}).get("status") == "fail"]
            repair_summary = {
                "measured_tasks": len(repair_states),
                "v1_decidable": sum((state.get("v1_check") or {}).get("status") in {"pass", "fail"} for state in repair_states),
                "triggered": len(triggered),
                "repair_queries_started": sum(state.get("repair_queries_started", 0) for state in repair_states),
                "repair_queries_completed": sum(state.get("repair_queries_completed", 0) for state in repair_states),
                "repair_actions_executed": sum(state.get("repair_actions_executed", 0) for state in repair_states),
                "repair_request_attempts": sum(state.get("repair_request_attempts", 0) for state in repair_states),
                "checker_execution_count": sum(state.get("checker_execution_count", 0) for state in repair_states),
                "selected_v2": sum(state.get("selected_version") == "V2" for state in repair_states),
                "v2_check_pass": sum((state.get("v2_check") or {}).get("status") == "pass" for state in repair_states),
                "states": repair_states,
            }
        arms[arm] = dict(
            dispatched=len(arm_ledgers),
            tasks=len({row["task"] for row in rows}),
            paired_tasks=len({row["task"] for row in rows}),
            delivered=sum(row["result"].get("delivery") == "delivered" for row in rows),
            outcome_counts={
                cat: sum(
                    (row["result"].get("outcome_category") if row.get("result") else "infrastructure_missing") == cat
                    for row in arm_ledgers
                )
                for cat in outcomes
            },
            means=values,
            usage=usage,
            missing=len([row for row in arm_ledgers if row.get("result") is None]),
            post_submission_repair=repair_summary,
        )

    def contrast(weights, metric):
        diffs, repeats = calibration.paired_contrast(completed, weights, metric)
        ci = [100 * x for x in bootstrap(diffs, clusters)] if diffs else None
        loco = leave_one_cluster_out({k: 100 * v for k, v in diffs.items()}, clusters) if (metric == "reward" and diffs) else None
        return dict(
            tasks=len(diffs),
            paired_repeats=repeats,
            clusters=len({clusters[t] for t in diffs}),
            mean_pp=100 * mean(diffs.values()) if diffs else None,
            interval_pp=ci,
            wins=sum(value > 0 for value in diffs.values()),
            losses=sum(value < 0 for value in diffs.values()),
            ties=sum(value == 0 for value in diffs.values()),
            leave_one_cluster_out=loco,
            task_deltas=diffs,
        )

    names = sorted(arms)
    if dataset == "office":
        metrics = ("reward",)
    elif dataset == "atomic":
        metrics = ("reward", "modification_accuracy", "regression_accuracy", "target_style_preservation", "continuous_mean")
    else:
        metrics = ("reward", "modification_accuracy", "regression_accuracy", "continuous_mean")

    by_metric = {
        metric: {
            f"{right}-{left}": contrast({left: -1, right: 1}, metric)
            for i, left in enumerate(names)
            for right in names[i + 1 :]
        }
        for metric in metrics
    }
    interactions = (
        {metric: contrast({"A0": 1, "A1": -1, "B0": -1, "B1": 1}, metric) for metric in metrics}
        if {"A0", "A1", "B0", "B1"} <= set(arms)
        else {}
    )
    interaction = interactions.get("reward")
    if interaction is not None:
        interaction["baseline_B0_minus_A0_pp"] = by_metric["reward"]["B0-A0"]["mean_pp"]

    missing_bounds_by_pair = {}
    advancement_gates = {}
    if len(names) >= 2 and not plan.get("zero_dose_deployment"):
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                pair_key = f"{right}-{left}"
                c_scores = {row["task"]: _to_eval_score(row) for row in ledgers if row["arm"] == left}
                t_scores = {row["task"]: _to_eval_score(row) for row in ledgers if row["arm"] == right}
                bounds = None
                if set(c_scores) == set(clusters) and set(t_scores) == set(clusters):
                    bounds = missing_bounds_pp(c_scores, t_scores, sorted(clusters))
                    missing_bounds_by_pair[pair_key] = bounds
                rw_c = by_metric["reward"][pair_key]
                reg_c = by_metric.get("regression_accuracy", {}).get(pair_key, {})
                tsp_c = by_metric.get("target_style_preservation", {}).get(pair_key, {})
                coverage = rw_c["tasks"] / len(plan["tasks"]) if plan["tasks"] else 0.0
                net_strict = rw_c["wins"] - rw_c["losses"]
                win_clusters = len({clusters[t] for t, d in rw_c["task_deltas"].items() if d > 0})
                loco_ok = bool((rw_c.get("leave_one_cluster_out") or {}).get("all_positive"))
                preservation_missing = []
                for task in plan["tasks"]:
                    for arm, scores in ((left, c_scores), (right, t_scores)):
                        score = scores.get(task)
                        if score is None or score.regression_accuracy is None or score.target_style_preservation is None:
                            preservation_missing.append(f"{arm}:{task}")
                reg_drop_ok = not preservation_missing and reg_c.get("mean_pp") is not None and reg_c["mean_pp"] >= -5.0
                tsp_drop_ok = not preservation_missing and tsp_c.get("mean_pp") is not None and tsp_c["mean_pp"] >= -5.0
                bounds_reverse = bool(bounds and coverage < 1.0 and bounds["min_delta_pp"] <= 0 <= bounds["max_delta_pp"])
                uncertain = bounds_reverse or bool(preservation_missing) or reg_c.get("mean_pp") is None or tsp_c.get("mean_pp") is None
                passed = (
                    not uncertain and coverage >= 11 / 12 and net_strict >= 2
                    and win_clusters >= 2 and loco_ok and reg_drop_ok and tsp_drop_ok
                )
                advancement_gates[pair_key] = {
                    "joint_scoring_coverage": coverage,
                    "coverage_ge_11_of_12": coverage >= 11 / 12,
                    "coverage_ge_90pct": coverage >= 0.90,
                    "net_strict_pass_gain": net_strict,
                    "net_strict_gain_clusters": win_clusters,
                    "net_gain_ge_2_across_distinct_clusters": (net_strict >= 2 and win_clusters >= 2),
                    "leave_one_cluster_out_all_positive": loco_ok,
                    "non_target_regression_drop_le_5pp": reg_drop_ok,
                    "target_style_preservation_drop_le_5pp": tsp_drop_ok,
                    "missing_bounds_can_reverse_direction": bounds_reverse,
                    "preservation_missing_tasks": preservation_missing,
                    "uncertain": uncertain,
                    "passed": passed,
                }
    missing_bounds = missing_bounds_by_pair if len(names) > 2 else next(iter(missing_bounds_by_pair.values()), None)
    advancement_gate = next(iter(advancement_gates.values())) if len(advancement_gates) == 1 else None

    context_overflow_count = sum(
        "context" in str((calibration.last_attempt(row).get("error") or "")).lower()
        and ("length" in str((calibration.last_attempt(row).get("error") or "")).lower()
             or "window" in str((calibration.last_attempt(row).get("error") or "")).lower())
        for row in ledgers
    )
    physical_dispatches = len(read(out_root / "dispatch_ledger.json")) if (out_root / "dispatch_ledger.json").is_file() else len(completed)

    payload = dict(
        dataset=dataset,
        panel=plan["panel"],
        panel_status=plan["panel_status"],
        zero_dose_deployment=plan.get("zero_dose_deployment", False),
        locked_arms={k: v["sha256"] for k, v in plan["arms"].items()},
        dispatched_tasks=len(plan["tasks"]),
        planned=len(plan["rows"]),
        completed=len(completed),
        physical_dispatches=physical_dispatches,
        infrastructure_missing=sum(row.get("result") is None for row in ledgers),
        context_overflow_count=context_overflow_count,
        arms=arms,
        pairwise=by_metric["reward"],
        missing_bounds_pp=missing_bounds,
        advancement_gate=advancement_gate,
        advancement_gates=advancement_gates,
        interaction=interaction,
        pairwise_by_metric=by_metric,
        interaction_by_metric=interactions,
    )
    _write_per_task_csv(out_root, plan, ledgers)
    out = out_root / "final_report.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(arms=arms, pairwise=by_metric["reward"], advancement_gate=advancement_gate), indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ssb2", "office", "atomic"), required=True)
    parser.add_argument("--arms", type=Path, required=True)
    parser.add_argument("--panel", choices=("test", "h3_panel"), default="test")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--dataset-root", type=Path, help="Local Harbor task root for SSB-2 or atomic")
    parser.add_argument("--experiment-config", type=Path, default=None)
    parser.add_argument("--agent-config", type=Path, default=None)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--prompt-config", type=Path, default=None)
    parser.add_argument("--environment-config", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--max-dispatches", type=int, default=None)
    parser.add_argument("--timebox-minutes", type=float, default=None)
    parser.add_argument("--zero-dose-diagnostic-tasks", type=int, default=4)
    parser.add_argument("--full-zero-dose-panel", action="store_true")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--evaluation-seed", type=int, default=42)
    sampling.add_argument("--office-unseeded", dest="evaluation_seed", action="store_const", const=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if min(args.workers, args.repeats, args.max_attempts) < 1:
        parser.error("workers, repeats and max-attempts must be positive")
    if args.dataset in {"ssb2", "atomic"} and args.evaluation_seed is None:
        parser.error("--office-unseeded requires the office dataset")
    if args.dataset == "office" and args.panel != "test":
        parser.error("Office has no h3_panel")
    if args.dataset == "office" and args.dataset_root is not None:
        parser.error("--dataset-root requires ssb2 or atomic")

    calibration = calibration_module()
    overrides = any((args.experiment_config, args.agent_config, args.model_config,
                     args.prompt_config, args.environment_config))
    profiles = None
    if args.dataset == "atomic" or (args.dataset == "ssb2" and overrides):
        profiles = resolve_atomic_profiles(args)
    arms = load_arms(args.dataset, args.arms, profiles=profiles)
    max_dispatches = args.max_dispatches if args.max_dispatches is not None else (36 if args.dataset == "atomic" else None)
    timebox_minutes = args.timebox_minutes if args.timebox_minutes is not None else (60.0 if args.dataset == "atomic" else None)
    plan = build_plan(
        args.dataset,
        arms,
        args.panel,
        args.repeats,
        args.evaluation_seed,
        args.split_file,
        args.dataset_root,
        profiles=profiles,
        max_dispatches=max_dispatches,
        timebox_minutes=timebox_minutes,
        zero_dose_diagnostic_tasks=args.zero_dose_diagnostic_tasks,
        full_zero_dose_panel=args.full_zero_dose_panel,
    )
    path = args.output / "locked_plan.json"
    if args.report and not args.execute and not path.is_file():
        parser.error("Create the locked plan before reporting")
    plan = calibration.lock_plan(path, plan)
    if args.execute:
        load_dotenv(ROOT / ".env")
        snapshots = _snapshot_atomic_profiles(plan, args.output) if profiles is not None else None
        started_monotonic = time.monotonic()
        blocks = {task: [] for task in plan["tasks"]}
        for row in plan["rows"]:
            blocks[row["task"]].append(row)

        def run_block(rows):
            rows.sort(key=lambda row: (row["repeat"], row.get("planned_order_within_task", 0)))
            for row in rows:
                execute_one(
                    row,
                    plan,
                    args.output,
                    args.dataset,
                    calibration,
                    args.max_attempts,
                    snapshots=snapshots,
                    smoke=args.smoke,
                    started_monotonic=started_monotonic,
                )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_block, blocks.values()))
    if args.report:
        report(plan, args.output, args.dataset, calibration)


if __name__ == "__main__":
    main()
