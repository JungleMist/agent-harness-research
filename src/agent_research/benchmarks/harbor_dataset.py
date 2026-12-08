"""Local Harbor dataset dispatch through the existing isolated single-task launcher."""
import argparse
import asyncio
import codecs
import json
import math
import os
import sys
import time
from pathlib import Path

from agent_research.agents.registry import load_adapter
from agent_research.benchmarks.harbor_environment import (DEFAULT_ENVIRONMENT_CONFIG, describe,
                                                         load_environment_config, require_single_attempt, save_environment_snapshot)
from agent_research.common.composition import check_composition
from agent_research.common.config import DEFAULT_HARBOR_AGENT_CONFIG, command_timeout as configured_timeout
from agent_research.common.paths import ROOT
from agent_research.common.config_snapshot import save_batch_snapshot
from agent_research.common.output import default_output_directory, agent_label, SMOKE_MODEL
from agent_research.common.run_logging import monitor_run
from agent_research.common.task_metrics import collect_task_metrics, aggregate_metrics
from harbor.models.task.task import Task


def agent_timeout_score(trial):
    """Score a verified Harbor agent timeout as a budget failure."""
    exception = trial.get("exception_info") or {}
    if exception.get("exception_type") != "AgentTimeoutError":
        raise ValueError("Harbor trial failed; inspect exception_info and run.log")
    rewards = (trial.get("verifier_result") or {}).get("rewards")
    # Harbor records the first exception. Require verifier scores so a later
    # verifier failure cannot be mistaken for a successfully graded timeout.
    if not isinstance(rewards, dict) or "reward" not in rewards or any(
        type(value) not in (int, float) or not math.isfinite(value)
        for value in rewards.values()
    ):
        raise ValueError("Agent timed out and verifier did not return valid rewards")
    return {"rewards": {**rewards, "reward": 0.0}, "verifier_rewards": rewards,
            "model_failure": "AgentTimeoutError", "reward_source": "model_failure"}


def model_failure_score(trial, display_name):
    """Score model failures shared by the Python and shell launchers; raise for anything else."""
    exception = trial.get("exception_info") or {}
    metadata = (trial.get("agent_result") or {}).get("metadata") or {}
    if (metadata.get("exit_status") == "RepeatedFormatError"
            and exception.get("exception_type") == "RuntimeError"
            and exception.get("exception_message") == f"{display_name} exited with RepeatedFormatError"):
        return {"rewards": {"reward": 0.0}, "model_failure": "RepeatedFormatError",
                "reward_source": "model_failure"}
    return agent_timeout_score(trial)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def add_dataset_arguments(parser):
    intervention = parser.add_mutually_exclusive_group()
    intervention.add_argument("--gepa-candidate", type=Path)
    intervention.add_argument("--skillopt-skill", type=Path, help="SkillOpt Markdown (.md) or candidate (.json) file")
    parser.add_argument("--workers", type=positive_int, help="Concurrent dataset tasks (default: 1)")
    parser.add_argument("--dry-run", action="store_true", help="Dataset discovery/config preview; no run directory or inference")


def dataset_options(args):
    return {name: getattr(args, name) for name in (
        "model", "steps", "command_timeout", "agent_config", "model_config", "prompt_config", "environment_config"
    )} | {"wall": args.wall_time, "workers": args.workers or 1, "dry_run": args.dry_run,
          "gepa_candidate": args.gepa_candidate, "skillopt_skill": args.skillopt_skill}


async def run_dataset(dataset: Path, output: Path | None = None, *, model=None, steps=None,
                      wall=None, command_timeout=None, workers=1, dry_run=False, smoke=False,
                      agent_config=None, model_config=None, prompt_config=None, environment_config=None, task_names=None, rsi_state=None, gepa_candidate=None, skillopt_skill=None, eval_seed=None):
    if sum(item is not None for item in (rsi_state, gepa_candidate, skillopt_skill)) > 1:
        raise ValueError("Choose only one of GEPA, RSI and SkillOpt")
    dataset = dataset.expanduser().resolve()
    if not dataset.is_dir():
        raise ValueError(f"Dataset directory not found: {dataset}")
    tasks = sorted(path for path in dataset.iterdir() if path.is_dir() and (path / "task.toml").is_file())
    if task_names is not None:
        missing = set(task_names) - {task.name for task in tasks}
        if missing:
            raise ValueError(f"Unknown task IDs: {sorted(missing)}")
        if isinstance(task_names, list):
            by_name = {task.name: task for task in tasks}
            if len(set(task_names)) != len(task_names):
                raise ValueError("Ordered task IDs must be unique")
            tasks = [by_name[name] for name in task_names]
        else:
            tasks = [task for task in tasks if task.name in task_names]
    if not tasks:
        raise ValueError(f"No Harbor task directories found under: {dataset}")
    invalid = [path.name for path in tasks if not Task.is_valid_dir(path)]
    if invalid:
        raise ValueError(f"Invalid Harbor task directories: {', '.join(invalid)}")
    environment, environment_source = load_environment_config(environment_config or DEFAULT_ENVIRONMENT_CONFIG)
    require_single_attempt(environment)
    adapter = load_adapter(agent_config or DEFAULT_HARBOR_AGENT_CONFIG,
                           model_config=model_config, prompt_config=prompt_config)
    if eval_seed is not None:
        adapter.config["model"]["seed"] = eval_seed
    resolved = {"name": SMOKE_MODEL, "base_url": None, "api_key": None} if smoke else adapter.resolve_model_config(model)
    model = resolved["name"]
    steps = adapter.config["agent"].get("step_limit", 30) if steps is None else steps
    wall = adapter.config["agent"].get("wall_time_limit_seconds", 1200) if wall is None else wall
    command_timeout = configured_timeout(adapter.config, 60) if command_timeout is None else command_timeout
    if any(type(value) is not int or value <= 0 for value in (workers, steps, wall, command_timeout)):
        raise ValueError("Dataset budgets/workers must be positive integers")
    output = (output.expanduser().resolve() if output is not None else
              default_output_directory(dataset.name, agent_label(adapter.config_sources), model))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}; specify --output to select a different run directory")
    config = {"output": str(output), "dataset": str(dataset), "tasks": len(tasks),
              "task_paths": [str(path) for path in tasks], "model": model,
              "steps": steps, "wall_time": wall, "command_timeout": command_timeout,
              "workers": workers, "engineering_smoke": smoke, "config_sources": adapter.config_sources,
              "composition": check_composition(adapter.config),
              "environment_source": environment_source, "environment": describe(environment)}
    if dry_run:
        return config
    output.mkdir(parents=True, exist_ok=False)
    async with monitor_run(output, f"dataset={dataset} tasks={len(tasks)} workers={workers} model={model}") as log:
        snapshot, child_env = save_batch_snapshot(adapter.config, output, model=model, steps=steps,
            wall=wall, command_timeout=command_timeout, smoke=smoke, resolved=resolved)
        config["config_snapshot"] = str(snapshot)
        # Children read the initial environment config, never the project profile.
        environment_snapshot = save_environment_snapshot(environment, output)
        config["environment_snapshot"] = str(environment_snapshot)
        (output / "batch_config.json").write_text(json.dumps(config, indent=2) + "\n")
        (output / "tasks.nul").write_bytes(b"".join(str(path).encode() + b"\0" for path in tasks))
        profiles = ["--agent-config", str(snapshot), "--environment-config", str(environment_snapshot)]
        if gepa_candidate is not None:
            candidate_snapshot = snapshot.parent / "gepa_candidate.json"
            candidate_snapshot.write_bytes(gepa_candidate.read_bytes())
            profiles += ["--gepa-candidate", str(candidate_snapshot)]
        if skillopt_skill is not None:
            suffix = ".json" if skillopt_skill.suffix.lower() == ".json" else ".md"
            skill_snapshot = snapshot.parent / f"skillopt_skill{suffix}"
            skill_snapshot.write_bytes(skillopt_skill.read_bytes())
            profiles += ["--skillopt-skill", str(skill_snapshot)]
        if rsi_state is not None:
            state_snapshot = snapshot.parent / "rsi_state.json"
            state_snapshot.write_bytes(rsi_state.read_bytes())
            profiles += ["--rsi-state", str(state_snapshot)]
        semaphore = asyncio.Semaphore(workers)
        active = set()
        finished = 0
        errors = 0

        def progress():
            log.state = (f"finished={finished}/{len(tasks)} errors={errors} "
                         f"active={len(active)} queued={len(tasks) - finished - len(active)} "
                         f"running={sorted(active)}")

        async def run_one(task):
            nonlocal finished, errors
            async with semaphore:
                started = time.monotonic()
                active.add(task.name)
                progress()
                log.event(f"TASK_START task={task.name} {log.state}")
                destination = output / "tasks" / task.name
                record = {"task": task.name, "status": "error", "rewards": None, "launcher_exit": None}
                try:
                    destination.mkdir(parents=True)
                    command = [sys.executable, "-u", str(ROOT / "scripts/run_harbor_task.py"),
                               "--task", str(task), "--output", str(destination), "--model", model,
                               "--steps", str(steps), "--wall-time", str(wall),
                               "--command-timeout", str(command_timeout), *profiles]
                    if smoke:
                        command.append("--smoke")
                    # Parent owns the raw per-task log, including startup errors
                    # and final JSON. Only the root/terminal copy is timestamped.
                    with (destination / "run.log").open("w", encoding="utf-8") as child_log:
                        process = await asyncio.create_subprocess_exec(
                            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                            env={**child_env, "AGENT_RESEARCH_BATCH_CHILD": "1"})

                        async def relay():
                            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                            while True:
                                chunk = await process.stdout.read(8192)
                                text = decoder.decode(chunk, final=not chunk)
                                child_log.write(text)
                                child_log.flush()
                                for line in text.splitlines():
                                    log.event(f"[{task.name}] {line}")
                                if not chunk:
                                    break

                        pump = asyncio.create_task(relay())
                        try:
                            record["launcher_exit"], _ = await asyncio.gather(process.wait(), pump)
                        except BaseException:
                            if process.returncode is None:
                                process.terminate()
                                try:
                                    await asyncio.wait_for(process.wait(), timeout=10)
                                except asyncio.TimeoutError:
                                    process.kill()
                                    await process.wait()
                            pump.cancel()
                            await asyncio.gather(pump, return_exceptions=True)
                            raise
                    if record["launcher_exit"] != 0:
                        raise ValueError("Launcher failed; inspect run.log")
                    files = list(destination.glob("jobs/*/*/result.json"))
                    if len(files) != 1:
                        raise ValueError("Expected exactly one Harbor trial result")
                    trial = json.loads(files[0].read_text())
                    record["trial"] = trial.get("trial_name") or files[0].parent.name
                    record["rewards"] = (trial.get("verifier_result") or {}).get("rewards")
                    exception = trial.get("exception_info")
                    if exception:
                        record["exception_info"] = exception
                        record.update(model_failure_score(trial, adapter.manifest.display_name))
                    protocol = json.loads((destination / "run_protocol.json").read_text())
                    if protocol["run_status"] != "completed":
                        raise ValueError("Task run incomplete")
                    rewards = record["rewards"]
                    if not isinstance(rewards, dict) or not rewards or any(
                        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                        for value in rewards.values()
                    ):
                        raise ValueError("Expected finite named Harbor rewards")
                    record["status"] = "completed"
                except Exception as error:
                    record["error"] = str(error)
                record["metrics"] = collect_task_metrics(destination, elapsed_seconds=time.monotonic() - started)
                if destination.is_dir():
                    try:
                        (destination / "status.json").write_text(json.dumps(record, indent=2) + "\n")
                    except OSError as error:
                        record.update(status="error", error=f"Cannot write task status: {error}")
                active.discard(task.name)
                finished += 1
                errors += record["status"] == "error"
                progress()
                log.event(f"TASK_END task={task.name} status={record['status']} "
                          f"elapsed={time.monotonic() - started:.1f}s rewards={record['rewards']} "
                          f"error={record.get('error')} {log.state}")
                return record

        pending = [asyncio.create_task(run_one(task)) for task in tasks]
        try:
            records = await asyncio.gather(*pending)
        finally:
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        completed = [record for record in records if record["status"] == "completed"]
        reward_names = sorted({key for record in completed for key in record["rewards"]})
        metrics = {}
        for name in reward_names:
            values = [record["rewards"][name] for record in completed if name in record["rewards"]]
            metrics[name] = {"mean": sum(values) / len(values), "scored_tasks": len(values)}
        summary = {"output_dir": str(output), "engineering_smoke": smoke, "total": len(tasks),
                   "completed": len(completed), "errors": len(tasks) - len(completed),
                   "complete_without_infrastructure_errors": len(completed) == len(tasks),
                   "reward_metrics": metrics, "tasks": records}
        summary["metrics"] = aggregate_metrics(record["metrics"] for record in records)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (output / "error_tasks.txt").write_text("".join(record["task"] + "\n" for record in records if record["status"] == "error"))
        log.event(f"SUMMARY total={len(tasks)} completed={len(completed)} errors={summary['errors']} reward_metrics={metrics}")
        return summary
