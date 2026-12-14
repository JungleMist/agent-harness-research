"""Run exactly one Harbor task with the harness selected by the agent config."""
import argparse
import asyncio
import json
import hashlib
import importlib.metadata
import uuid
import os
import time
from pathlib import Path

import yaml
from agent_research.agents.registry import harbor_agent_import_path, load_adapter
from agent_research.benchmarks.harbor_environment import (DEFAULT_ENVIRONMENT_CONFIG, describe, job_config,
                                                         load_environment_config)
from agent_research.common.composition import check_composition, composition_sources
from agent_research.common.config import add_config_arguments, DEFAULT_HARBOR_AGENT_CONFIG, command_timeout as configured_timeout
from agent_research.common.paths import ROOT
from agent_research.common.output import create_output_directory, agent_label, OUTPUT_PATTERN, SMOKE_MODEL
from agent_research.common.run_logging import raw_run
from agent_research.common.task_metrics import collect_task_metrics
from dotenv import load_dotenv
from harbor.job import Job
from harbor.models.trial.config import AgentConfig, TaskConfig


GENERIC_SOURCES = (
    "scripts/run_harbor_task.py", "src/agent_research/agents/base.py", "src/agent_research/agents/registry.py",
    "src/agent_research/benchmarks/harbor_agent.py", "src/agent_research/benchmarks/harbor_executor.py",
    "src/agent_research/benchmarks/harbor_environment.py",
    "src/agent_research/benchmarks/harbor_setup.py",
    "src/agent_research/common/config.py", "src/agent_research/common/composition.py",
    "src/agent_research/common/llm.py", "src/agent_research/common/run_logging.py",
    "src/agent_research/common/execution.py", "src/agent_research/common/task_metrics.py",
    "src/agent_research/prompts/__init__.py",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


async def run(task: Path, output: Path | None, model: str, steps: int | None, wall: int | None,
              command_timeout: int | None = None, smoke: bool = False, *,
              agent_config: Path | None = None, model_config: Path | None = None,
              prompt_config: Path | None = None, environment_config: Path | None = None,
              gepa_candidate: Path | None = None, rsi_state: Path | None = None, skillopt_skill: Path | None = None, coach_output_retries: int | None = None):
    environment, environment_source = load_environment_config(environment_config or DEFAULT_ENVIRONMENT_CONFIG)
    adapter = load_adapter(agent_config or DEFAULT_HARBOR_AGENT_CONFIG, model_config=model_config, prompt_config=prompt_config)
    config = adapter.config
    if coach_output_retries is not None:
        if coach_output_retries < 0 or adapter.manifest.name != "mini_swe":
            raise ValueError("Coach output retries require mini_swe and a nonnegative count")
        config["agent"]["coach_output_retries"] = coach_output_retries
    if sum(item is not None for item in (gepa_candidate, rsi_state, skillopt_skill)) > 1:
        raise ValueError("Choose only one of GEPA, RSI and SkillOpt")
    lesson_metadata = {}
    if gepa_candidate is not None:
        from agent_research.optimizations.gepa_context.runner import apply_candidate
        lesson_metadata["gepa_candidate"] = apply_candidate(config, gepa_candidate, smoke=smoke)
    if skillopt_skill is not None:
        from agent_research.optimizations.skillopt_context.runner import apply_skill
        lesson_metadata["skillopt_skill"] = apply_skill(config, skillopt_skill, smoke=smoke)
    if rsi_state is not None:
        from agent_research.optimizations.self_improvement.apply import apply_state

        lesson_metadata = apply_state(config, task, rsi_state, smoke=smoke)
    manifest = adapter.manifest
    steps = config["agent"].get("step_limit", 30) if steps is None else steps
    wall = config["agent"].get("wall_time_limit_seconds", 1200) if wall is None else wall
    command_timeout = configured_timeout(config, 60) if command_timeout is None else command_timeout
    resolved = adapter.resolve_model_config(model) if not smoke else {"name": SMOKE_MODEL, "base_url": None, "api_key": None}
    model = resolved["name"]
    output = create_output_directory(output, dataset=task.expanduser().resolve().parent.name,
                                     agent=agent_label(adapter.config_sources), model=model)
    if coach_output_retries is not None:
        config["agent"]["coach_reminder_log"] = str(output.resolve() / "coach_format_reminders.json")
    started = time.monotonic()
    async with raw_run(output) as log:
        key_env = "MSWEA_RUN_KEY_" + uuid.uuid4().hex
        config["model"] = {"resolved": True, "name": model, "base_url": resolved["base_url"],
                           "api_key": "${" + key_env + "}" if resolved["api_key"] else None,
                           "cost_tracking": adapter.resolve_cost_tracking(resolved["base_url"]),
                           **{key:value for key,value in config["model"].items() if key in {"max_input_tokens", "max_output_tokens", "seed", "temperature", "top_p", "top_k", "thinking", "enable_thinking", "thinking_token_budget", "thinking_style"}},
                           **adapter.resolve_request_config()}
        config["agent"].update(step_limit=steps, wall_time_limit_seconds=wall, command_timeout_seconds=command_timeout)
        # Historical file name; the snapshot may select any registered harness.
        config_path = output / "mini_swe.override.yaml"
        config_path.write_text(yaml.safe_dump(config))
        # Harbor manages the environment; the environment config passes through unchanged.
        harbor_job = job_config(
            environment, job_name="task-" + uuid.uuid4().hex[:8], jobs_dir=output / "jobs",
            agents=[AgentConfig(import_path=harbor_agent_import_path(manifest.name),
                                model_name=model, kwargs={"config_path": str(config_path), "smoke": smoke})],
            tasks=[TaskConfig(path=task.resolve())])
        record = {"output_dir": str(output), "task": task.name, "model": model, "harness": manifest.name,
                  "agent_profile": agent_label(adapter.config_sources),
                  "composition": check_composition(config), **lesson_metadata,
                  "steps": steps, "wall_time": wall, "command_timeout": command_timeout,
                  "model_request": adapter.resolve_request_config(),
                  "config_sources": adapter.config_sources,
                  "environment_source": environment_source, "environment": describe(environment),
                  "engineering_smoke": smoke, "agent_config_sha256": sha256(config_path),
                  "run_status": "running",
                  "harness_source_sha256": {path: sha256(ROOT / path) for path in GENERIC_SOURCES + composition_sources(config)},
                  "versions": {name: importlib.metadata.version(name) for name in ("harbor", "mini-swe-agent", "sweagent", "litellm")}
                              | {manifest.name: manifest.version}}
        (output / "run_protocol.json").write_text(json.dumps(record, indent=2) + "\n")
        try:
            if resolved["api_key"]:
                os.environ[key_env] = resolved["api_key"]
            job = await Job.create(harbor_job)
            result = await job.run()
        except BaseException as error:
            record["run_status"] = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
            record["error_type"] = type(error).__name__
            (output / "run_protocol.json").write_text(json.dumps(record, indent=2) + "\n")
            raise
        finally:
            os.environ.pop(key_env, None)
            metrics = collect_task_metrics(output, elapsed_seconds=time.monotonic() - started)
            task_summary = {"output_dir": str(output), "task": task.name, "engineering_smoke": smoke,
                            "run_status": record["run_status"], "metrics": metrics}
            (output / "summary.json").write_text(json.dumps(task_summary, indent=2) + "\n")
        record["run_status"] = "completed"
        task_summary["run_status"] = "completed"
        (output / "summary.json").write_text(json.dumps(task_summary, indent=2) + "\n")
        (output / "run_protocol.json").write_text(json.dumps(record, indent=2) + "\n")
        summary = [{"trial": t.trial_name, "exception": t.exception_info.exception_message if t.exception_info else None,
                 "rewards": t.verifier_result.rewards if t.verifier_result else None}
                for t in result.trial_results]
        if log is not None:
            log.save_result(summary)
        return summary


def main():
    if os.environ.get("AGENT_RESEARCH_BATCH_SNAPSHOT") != "1":
        load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True, help="One Harbor task directory")
    p.add_argument("--output", type=Path, help="Output directory (default: " + OUTPUT_PATTERN + ")")
    p.add_argument("--model", help="Override YAML model.name")
    p.add_argument("--steps", type=int, help="Override selected agent config")
    p.add_argument("--wall-time", type=int, help="Override selected agent config")
    p.add_argument("--command-timeout", type=int, help="Override agent.command_timeout_seconds (per command)")
    p.add_argument("--smoke", action="store_true", help="Offline engineering check; not a model result")
    add_config_arguments(p, default_agent_config=DEFAULT_HARBOR_AGENT_CONFIG)
    p.add_argument("--environment-config", type=Path,
                   help="Harbor environment YAML (JobConfig subset; default: configs/environments/harbor_docker.yaml)")
    p.add_argument("--coach-output-retries", type=int, help=argparse.SUPPRESS)
    intervention = p.add_mutually_exclusive_group()
    intervention.add_argument("--gepa-candidate", type=Path)
    intervention.add_argument("--rsi-state", type=Path, help="Validated RSI agent state (rsi.AgentState JSON)")
    intervention.add_argument("--skillopt-skill", type=Path, help="SkillOpt Markdown (.md) or candidate (.json) file")
    a = p.parse_args()
    try:
        result = asyncio.run(run(a.task, a.output, a.model, a.steps, a.wall_time, a.command_timeout, a.smoke,
                                 agent_config=a.agent_config, model_config=a.model_config, prompt_config=a.prompt_config,
                                 environment_config=a.environment_config, rsi_state=a.rsi_state, gepa_candidate=a.gepa_candidate,
                                 skillopt_skill=a.skillopt_skill, coach_output_retries=a.coach_output_retries))
    except (OSError, ValueError) as error:
        p.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
