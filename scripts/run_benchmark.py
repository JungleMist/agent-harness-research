"""Run a local Harbor dataset or one generated Harbor engineering smoke trial."""
import argparse
import asyncio
import json
import uuid
from pathlib import Path

import yaml
from agent_research.agents.registry import harbor_agent_import_path, load_adapter
from agent_research.benchmarks.harbor_environment import (SMOKE_ENVIRONMENT_CONFIG, describe, job_config,
                                                         load_environment_config)
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_TASK
from agent_research.common.config import add_config_arguments
from agent_research.common.output import create_output_directory, agent_label, OUTPUT_PATTERN, SMOKE_MODEL
from agent_research.benchmarks.harbor_dataset import add_dataset_arguments, dataset_options, run_dataset
from agent_research.common.run_logging import raw_run
from agent_research.common.task_metrics import collect_task_metrics
from dotenv import load_dotenv
from harbor.job import Job
from harbor.models.trial.config import AgentConfig, TaskConfig


def create_smoke_task(path: Path, image: str):
    for name in ["environment", "tests", "solution"]:
        (path / name).mkdir(parents=True, exist_ok=True)
    (path / "instruction.md").write_text(SMOKE_TASK + "\n")
    (path / "task.toml").write_text(
        'schema_version = "1.4"\n[agent]\ntimeout_sec = 120\n'
        '[verifier]\ntimeout_sec = 30\n[environment]\n'
        f'docker_image = "{image}"\nworkdir = "/workspace"\n'
        'cpus = 1\nmemory_mb = 512\n')
    # Keep the container alive; the preinstalled image requires no downloads.
    (path / "environment/docker-compose.yaml").write_text(
        'services:\n  main:\n    image: "' + image + '"\n'
        '    pull_policy: never\n    network_mode: none\n    working_dir: /workspace\n'
        '    command: ["sh", "-c", "sleep infinity"]\n')
    (path / "tests/test.sh").write_text(
        '#!/bin/sh\nmkdir -p /logs/verifier\n'
        'if [ -f /workspace/smoke.txt ] && '
        '[ "$(cat /workspace/smoke.txt)" = "harbor-mini-ok" ] && '
        '[ "$(wc -c < /workspace/smoke.txt)" -eq 15 ]; then\n'
        '  printf "1\\n" > /logs/verifier/reward.txt\n'
        'else\n  printf "0\\n" > /logs/verifier/reward.txt\nfi\n')
    (path / "solution/solve.sh").write_text(
        "#!/bin/sh\nprintf 'harbor-mini-ok\\n' > /workspace/smoke.txt\n")


async def run_smoke(output: Path | None, *, agent_config=None, model_config=None, prompt_config=None,
                    environment_config=None):
    environment, environment_source = load_environment_config(environment_config or SMOKE_ENVIRONMENT_CONFIG)
    adapter = load_adapter(agent_config, model_config=model_config, prompt_config=prompt_config)
    config = yaml.safe_load((ROOT / "configs/experiments/baseline.yaml").read_text())
    # The Harbor agent follows the harness selected by the agent config.
    agent_path = harbor_agent_import_path(adapter.manifest.name)
    output = create_output_directory(output, dataset="harbor-smoke",
                                     agent=agent_label(adapter.config_sources), model=SMOKE_MODEL)
    async with raw_run(output) as log:
        task = output / "tasks/mini-smoke"
        create_smoke_task(task, config["docker_image"])
        # Harbor manages the environment, attempts and concurrency from the environment config.
        harbor_job = job_config(
            environment, job_name="smoke-" + uuid.uuid4().hex[:8], jobs_dir=output / "jobs",
            agents=[AgentConfig(import_path=agent_path, model_name="openai/harness-smoke",
                                kwargs={"smoke": config["smoke"],
                                        **{key: str(Path(value).expanduser().resolve()) for key, value in (
                                            ("config_path", agent_config), ("model_config_path", model_config),
                                            ("prompt_config_path", prompt_config)) if value is not None}})],
            tasks=[TaskConfig(path=task)])
        job = await Job.create(harbor_job)
        result = await job.run()
        trials = result.trial_results
        success = (len(trials) == 1 and trials[0].exception_info is None and
                   trials[0].verifier_result is not None and
                   trials[0].verifier_result.rewards == {"reward": 1.0})
        summary = {"output_dir": str(output), "engineering_smoke": True, "passed": success,
                   "job_dir": str(job.job_dir), "n_trials": len(trials),
                   "docker_image": config["docker_image"], "config_sources": adapter.config_sources,
                   "harness": adapter.manifest.name,
                   "environment_source": environment_source, "environment": describe(environment)}
        summary["metrics"] = collect_task_metrics(output)
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        if log is not None:
            log.save_result(summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true", help="One generated offline engineering smoke trial")
    source.add_argument("--dataset", type=Path, help="Local directory containing Harbor task folders")
    add_dataset_arguments(parser)
    parser.add_argument("--model", help="Override YAML model.name for dataset runs")
    parser.add_argument("--steps", type=int, help="Override dataset agent step limit")
    parser.add_argument("--wall-time", type=int, help="Override dataset agent wall time")
    parser.add_argument("--command-timeout", type=int, help="Override agent.command_timeout_seconds for dataset runs")
    parser.add_argument("--output", type=Path, help="Output directory (default: " + OUTPUT_PATTERN + ")")
    add_config_arguments(parser, agent_help="Agent YAML; selects the harness (default: mini_swe_harbor.yaml for dataset; mini_swe.yaml for smoke)")
    parser.add_argument("--environment-config", type=Path, help="Harbor environment YAML (JobConfig subset; default: "
                        "configs/environments/harbor_docker.yaml for dataset, harbor_docker_smoke.yaml for smoke)")
    args = parser.parse_args()
    if args.smoke and (args.dry_run or any(value is not None for value in (
        args.model, args.steps, args.wall_time, args.command_timeout, args.workers, args.gepa_candidate, args.skillopt_skill
    ))):
        parser.error("--model, budget flags, --workers and --dry-run require --dataset")
    load_dotenv(ROOT / ".env")
    try:
        if args.dataset is not None:
            summary = asyncio.run(run_dataset(args.dataset, args.output, **dataset_options(args)))
            print(json.dumps(summary, indent=2))
            return 0 if args.dry_run or summary["complete_without_infrastructure_errors"] else 1
        summary = asyncio.run(run_smoke(args.output, agent_config=args.agent_config,
                                       model_config=args.model_config, prompt_config=args.prompt_config,
                                       environment_config=args.environment_config))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
