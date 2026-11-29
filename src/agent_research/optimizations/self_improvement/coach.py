"""rsi.CoachRunner implementations: a mini_swe coach in a Harbor Docker sandbox, and a smoke script."""
import asyncio
import json
import os
import shutil
import sys

import yaml

from rsi import CoachFailure
from rsi.store import read_json, write_json

from agent_research.common.paths import ROOT

EVIDENCE = "/workspace/evidence.json"
VERIFIER = "/workspace/rsi_schema.py"  # Also the path CoachSubmissionEnvironment validates with.
CANDIDATE = "/mnt/spreadsheet_output/candidate.json"
KEY_ENV = "AGENT_RESEARCH_L2_COACH_KEY"
COACH_AGENT_CONFIG = ROOT / "configs/agents/mini_swe_harbor.yaml"


class HarborCoachRunner:
    """Run each coach attempt as one single-task Harbor trial through run_harbor_task.py.

    The sandbox has no network, a read-only evidence bind and the standalone RSI schema as both
    the in-run format checker and the trial verifier. The key reaches the child only via KEY_ENV.
    """

    def __init__(self, model_profile):
        self.model_profile = dict(model_profile)

    def completed(self, workdir):
        try:
            return read_json(workdir / "coach_run/summary.json").get("run_status") == "completed"
        except (FileNotFoundError, ValueError):
            return False  # May have stopped while the launcher was writing its summary.

    async def run(self, job):
        if self.completed(job.workdir):
            return verified_artifact(job.workdir / "coach_run")
        task = job.workdir / "coach_task"
        env = task / "environment"
        env.mkdir(parents=True)
        (task / "tests").mkdir()
        image = yaml.safe_load((ROOT / "configs/experiments/baseline.yaml").read_text())["docker_image"]
        (task / "task.toml").write_text(
            f'schema_version = "1.4"\n[agent]\ntimeout_sec = {job.wall_seconds}\n'
            f'[environment]\ndocker_image = {json.dumps(image)}\nworkdir = "/workspace"\n')
        (task / "instruction.md").write_text(job.instruction(evidence=EVIDENCE, candidate=CANDIDATE))
        shutil.copyfile(job.evidence, env / "evidence.json")
        volumes = [{"type": "bind", "source": "./evidence.json", "target": EVIDENCE,
                    "read_only": True, "bind": {"create_host_path": False}}]
        if job.output_retries:
            shutil.copyfile(job.verifier, env / "rsi_schema.py")
            volumes.append(dict(volumes[0], source="./rsi_schema.py", target=VERIFIER))
        (env / "docker-compose.yaml").write_text(yaml.safe_dump({"services": {"main": {
            "pull_policy": "never", "network_mode": "none", "volumes": volumes}}}))
        shutil.copyfile(job.verifier, task / "tests/rsi_schema.py")
        (task / "tests/test.sh").write_text(
            "#!/bin/sh\nset -eu\nmkdir -p /logs/verifier\n"
            f"python -I /tests/rsi_schema.py {CANDIDATE} {EVIDENCE} /logs/verifier/reward.txt\n")
        child_env = os.environ.copy()
        if job.llm.api_key:
            child_env[KEY_ENV] = job.llm.api_key
        model = dict(self.model_profile)
        for key in ("thinking", "enable_thinking", "thinking_token_budget"):
            model.pop(key, None)
        model.update(job.request)
        model.update(resolved=True, name=job.llm.model, base_url=job.llm.base_url,
                     api_key=f"${{{KEY_ENV}}}" if job.llm.api_key else None)
        model_config = job.workdir / "coach_model.yaml"
        model_config.write_text(yaml.safe_dump({"model": model}))
        command = [sys.executable, str(ROOT / "scripts/run_harbor_task.py"),
                   "--task", str(task), "--output", str(job.workdir / "coach_run"), "--model", job.llm.model,
                   "--model-config", str(model_config), "--agent-config", str(COACH_AGENT_CONFIG),
                   "--steps", str(job.steps), "--wall-time", str(job.wall_seconds),
                   "--command-timeout", str(job.command_timeout)]
        if job.output_retries:
            command.extend(["--coach-output-retries", str(job.output_retries)])
        with (job.workdir / "coach_launcher.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=child_env, stdout=log, stderr=log)
            try:
                returncode = await process.wait()
            except BaseException:
                if process.returncode is None:
                    process.terminate()
                    await process.wait()
                raise
        if returncode:
            raise CoachFailure(f"L2 coach trial failed; see {job.workdir / 'coach_launcher.log'}")
        return verified_artifact(job.workdir / "coach_run")

    def metrics(self, workdir):
        run = workdir / "coach_run"
        summary = run / "summary.json"
        metrics = read_json(summary)["metrics"] if summary.is_file() else {}
        if not metrics:
            files = list(run.glob("jobs/*/*/agent/metrics.json"))
            if len(files) == 1:
                metrics = read_json(files[0])
        choices, reasoning, reminders = [], [], []
        for path in run.glob("jobs/*/*/agent/mini-swe-agent.trajectory.json"):
            trajectory = read_json(path)
            reminders.extend(trajectory.get("info", {}).get("coach_format_reminders", []))
            for msg in trajectory.get("messages", []):
                response = msg.get("extra", {}).get("response")
                if isinstance(response, dict):
                    choices.extend(response.get("choices", []))
                    detail = (response.get("usage") or {}).get("completion_tokens_details") or {}
                    reasoning.append(detail.get("reasoning_tokens"))
        # The launcher's incremental log also covers a run stopped before its trajectory was saved.
        log = run / "coach_format_reminders.json"
        if log.is_file():
            reminders = read_json(log)
        return {**{k: metrics.get(k) for k in ("input_tokens", "output_tokens", "total_tokens", "token_usage_complete")},
                "reasoning_tokens": sum(reasoning) if reasoning and all(isinstance(v, int) for v in reasoning) else None,
                "format_reminders": reminders, "recorded_responses": len(choices),
                "length_responses": sum(c.get("finish_reason") == "length" for c in choices)}


def verified_artifact(run):
    trials = list(run.glob("jobs/*/*/result.json"))
    if len(trials) != 1:
        raise CoachFailure("Expected one Harbor coach trial")
    trial = read_json(trials[0])
    if trial.get("exception_info"):
        raise CoachFailure(f"Coach trial failed; see {trials[0]}")
    rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
    if rewards.get("reward") != 1:
        raise ValueError("Coach verifier did not accept the candidate")
    return trials[0].parent / "artifacts/workbooks/candidate.json"


class ScriptedCoachRunner:
    """Engineering smoke: a fixed, schema-valid candidate that varies by candidate index."""

    def completed(self, workdir):
        return (workdir / "candidate.json").is_file()

    async def run(self, job):
        path = job.workdir / "candidate.json"
        if not path.exists():
            ref = next(iter(read_json(job.evidence)["l1_pack"]["evidence_categories"]))
            write_json(path, {"blocks": {"inspection_guidance": {
                "text": f"Check the target sheet before editing (scripted {job.index}).", "evidence_ids": [ref]}}})
        return path

    def metrics(self, workdir):
        return {"scripted": True, "format_reminders": []}
