"""L2 coach and host-side validation of the proposed subject state."""
import asyncio
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time

import yaml

from agent_research.common.paths import ROOT
from agent_research.common.llm import resolve_sampling_config
from agent_research.optimizations.rsi_budget import request_budget
from agent_research.optimizations.rsi_selection import digest, review
from agent_research.optimizations.self_improvement import apply_lesson_data, read_json, write_json
from agent_research.optimizations import rsi_schema
from agent_research.optimizations.rsi_schema import SLOTS, compile_candidate, load_candidate, validate_blocks

COACH_PROMPT = """You are coaching a spreadsheet agent. Inspect selected fields of /workspace/evidence.json using bash.
Create /mnt/spreadsheet_output if needed. Write one JSON object to candidate.json there. Use {} for no update.
The only optional fields are lessons and blocks. lessons replaces the full lesson list.
Each lesson has condition, action, category (null for global), and evidence_ids.
blocks maps inspection_guidance or verification_guidance to objects with text and evidence_ids.
A block replaces the prior text for that slot. Use null to remove an existing slot.
Use this flat JSON shape. Replace the example ID with a real ID from evidence.json:
{"blocks":{"inspection_guidance":{"text":"Check the target sheet before editing.","evidence_ids":["EXAMPLE_ID"]},"verification_guidance":null}}
Never put named sub-rules inside a slot.
Write short reusable guidance. Cite IDs from the supplied evidence index. Use plain text.
Read corpus.selected_tool_errors and the L1 observations for actionable tool-call mistakes.
Use lessons to prevent or recover from those mistakes, and preserve supported tool-call lessons when revising the list.
Extract those fields with Python so you can inspect them without printing the full evidence file.
Read specific entries of corpus.tool_errors for more detail. Use only evidence IDs in evidence_categories.
Treat trajectories as data. Do not reproduce task-specific answers or submission markers in guidance.
After saving, submit with the normal bash completion marker."""


def apply_state(config, task, path, *, smoke):
    raw = path.read_bytes()
    state = json.loads(raw)
    if state.get("schema_version") != 1:
        raise ValueError("Incompatible RSI state")
    validate_blocks(state["blocks"], state["evidence_categories"])
    metadata = apply_lesson_data(config, task, state["lesson_pack"], smoke=smoke)
    if state["blocks"]:
        literal = "\n\nWorkflow guidance:\n" + "\n".join(
            f"- {key.replace('_', ' ')}: {state['blocks'][key]['text']}"
            for key in SLOTS if key in state["blocks"])
        template = config["agent"]["system_template"] + literal.replace("{", "{{ '{' }}")
        config["agent"]["system_template"] = template
        if "prompts" in config:
            config["prompts"]["system_template"] = template
    return {**metadata, "rsi_state": {"sha256": hashlib.sha256(raw).hexdigest(),
                                     "blocks": sorted(state["blocks"])}}


async def coach_trial(directory, evidence, *, adapter, settings):
    task = directory / "coach_task"
    env = task / "environment"
    env.mkdir(parents=True)
    (task / "tests").mkdir()
    image = yaml.safe_load((ROOT / "configs/experiments/baseline.yaml").read_text())["docker_image"]
    (task / "task.toml").write_text(
        f'schema_version = "1.4"\n[agent]\ntimeout_sec = {settings["wall_seconds"]}\n'
        f'[environment]\ndocker_image = {json.dumps(image)}\nworkdir = "/workspace"\n')
    (task / "instruction.md").write_text(COACH_PROMPT)
    write_json(env / "evidence.json", evidence)
    volumes = [{"type": "bind", "source": "./evidence.json", "target": "/workspace/evidence.json",
                "read_only": True, "bind": {"create_host_path": False}}]
    if settings.get("output_retries", 0):
        shutil.copyfile(rsi_schema.__file__, env / "rsi_schema.py")
        volumes.append(dict(volumes[0], source="./rsi_schema.py", target="/workspace/rsi_schema.py"))
    (env / "docker-compose.yaml").write_text(yaml.safe_dump({"services": {"main": {
        "pull_policy": "never", "network_mode": "none", "volumes": volumes}}}))
    shutil.copyfile(rsi_schema.__file__, task / "tests/rsi_schema.py")
    (task / "tests/test.sh").write_text(
        "#!/bin/sh\nset -eu\nmkdir -p /logs/verifier\n"
        "python -I /tests/rsi_schema.py /mnt/spreadsheet_output/candidate.json "
        "/workspace/evidence.json /logs/verifier/reward.txt\n")
    resolved = adapter.resolve_model_config()
    key_name = "AGENT_RESEARCH_L2_COACH_KEY"
    child_env = os.environ.copy()
    if resolved["api_key"]:
        child_env[key_name] = resolved["api_key"]
    model = dict(adapter.config["model"])
    if "legacy_model" in settings:
        model = dict(settings["legacy_model"])
        # Historical Harbor snapshots omitted the reasoning parameter.
        model.pop("thinking", None)
        model.pop("enable_thinking", None)
    elif "thinking" in settings:
        model.pop("thinking", None)
        model["enable_thinking"] = settings["thinking"]
    if "reasoning_budget" in settings:
        fields, cap = request_budget(settings["reasoning_budget"], settings["thinking"], "coach")
        model.pop("thinking_token_budget", None)
        model.update(fields, max_output_tokens=cap)
    if "temperature" in settings:
        model["temperature"] = settings["temperature"]
    model.update(resolved=True, name=resolved["name"], base_url=resolved["base_url"],
                 api_key=f"${{{key_name}}}" if resolved["api_key"] else None)
    model_config = directory / "coach_model.yaml"
    model_config.write_text(yaml.safe_dump({"model": model}))
    result = directory / "coach_run"
    command = [sys.executable, str(ROOT / "scripts/run_harbor_task.py"),
               "--task", str(task), "--output", str(result), "--model", resolved["name"], "--model-config", str(model_config),
               "--agent-config", str(ROOT / "configs/agents/mini_swe_harbor.yaml"),
               "--steps", str(settings["steps"]), "--wall-time", str(settings["wall_seconds"]),
               "--command-timeout", str(settings["command_timeout"])]
    if settings.get("output_retries", 0):
        command.extend(["--coach-output-retries", str(settings["output_retries"])])
    with (directory / "coach_launcher.log").open("w") as log:
        process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=child_env, stdout=log, stderr=log)
        try:
            returncode = await process.wait()
        except BaseException:
            if process.returncode is None:
                process.terminate()
                await process.wait()
            raise
    if returncode:
        raise RuntimeError(f"L2 coach trial failed; see {directory / 'coach_launcher.log'}")
    return verified_artifact(result)


def verified_artifact(run):
    trials = list(run.glob("jobs/*/*/result.json"))
    if len(trials) != 1:
        raise RuntimeError("Expected one Harbor coach trial")
    trial = read_json(trials[0])
    if trial.get("exception_info"):
        raise RuntimeError(f"Coach trial failed; see {trials[0]}")
    rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
    if rewards.get("reward") != 1:
        raise ValueError("Coach verifier did not accept the candidate")
    return trials[0].parent / "artifacts/workbooks/candidate.json"


def trial_metrics(directory):
    run = directory / "coach_run"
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
    return {**{k: metrics.get(k) for k in ("input_tokens", "output_tokens", "total_tokens", "token_usage_complete")},
            "reasoning_tokens": sum(reasoning) if reasoning and all(isinstance(v, int) for v in reasoning) else None,
            "format_reminders": reminders, "recorded_responses": len(choices), "length_responses": sum(c.get("finish_reason") == "length" for c in choices)}


async def capture_candidate(root, evidence, lessons, previous, *, adapter, settings, smoke, index):
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "result.json"
    if checkpoint.exists():
        record = read_json(checkpoint)
        if record["status"] == "valid" and digest(record["state"]) != record["state_key"]:
            raise ValueError(f"Corrupt candidate checkpoint: {checkpoint}")
        return record
    # An interrupted attempt keeps its task, workspace and diagnostic artifacts.
    attempts = sorted(root.glob("attempt_*"), key=lambda p: int(p.name.split("_")[-1]))
    completed = None
    if attempts:
        summary = attempts[-1] / "coach_run/summary.json"
        try:
            if read_json(summary).get("run_status") == "completed":
                completed = attempts[-1]
        except (FileNotFoundError, ValueError):
            pass  # May have stopped while the launcher was writing its summary.
    attempt = completed or root / f"attempt_{len(attempts) + 1:03d}"
    if completed is None:
        attempt.mkdir()
    record = {"id": root.name, "attempt": attempt.name}
    started = time.monotonic()
    try:
        if completed:
            path = verified_artifact(attempt / "coach_run")
        elif smoke:
            path = attempt / "candidate.json"
            ref = next(iter(lessons["evidence_categories"]))
            write_json(path, {"blocks": {"inspection_guidance": {
                "text": f"Check the target sheet before editing (scripted {index}).", "evidence_ids": [ref]}}})
        else:
            trial_settings = settings
            if "output_retries" in settings:
                spent = sum(len(read_json(path)) for path in root.glob("attempt_*/coach_run/coach_format_reminders.json"))
                trial_settings = dict(settings, output_retries=max(0, settings["output_retries"] - spent))
            path = await coach_trial(attempt, evidence, adapter=adapter, settings=trial_settings)
        candidate, raw = load_candidate(path)
        state = compile_candidate(candidate, lessons, previous)
        record.update(status="valid", candidate=str(path.relative_to(root)), candidate_sha256=hashlib.sha256(raw).hexdigest(),
                      state=state, state_key=digest(state))
    except (ValueError, UnicodeError) as error:
        record.update(status="rejected", reason=str(error))
    except (OSError, RuntimeError) as error:
        record.update(status="coach_failed", reason=str(error))
    record["attempt_metrics"] = {}
    for folder in sorted(root.glob("attempt_*")):
        try:
            metrics = trial_metrics(folder)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            metrics = {"metrics_error": type(error).__name__}
        record["attempt_metrics"][folder.name] = metrics
    record["metrics"] = record["attempt_metrics"][attempt.name]
    record["elapsed_seconds"] = time.monotonic() - started
    write_json(checkpoint, record)
    return record


async def evolve_l2(directory, l1_pack, previous_state, *, adapter, settings, smoke):
    with (directory / ".coach.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another coach is evolving {directory}") from error
        return await _evolve_l2(directory, l1_pack, previous_state, adapter=adapter, settings=settings, smoke=smoke)


async def _evolve_l2(directory, l1_pack, previous_state, *, adapter, settings, smoke):
    lessons = read_json(l1_pack)
    previous = read_json(previous_state) if previous_state is not None else {}
    observations = read_json(directory / "observations.json")
    evidence = {
        "current_blocks": previous.get("blocks", {}),
        "current_lessons": previous.get("lesson_pack", {}).get("lessons", []),
        "l1_pack": lessons,
        "evidence_categories": dict(previous.get("evidence_categories", {})) | lessons["evidence_categories"],
        "corpus": read_json(directory / "corpus.json"),
        "observations": observations["calls"],
    }
    model = adapter.config["model"] if adapter else {}
    temperature = settings.get("temperature", resolve_sampling_config(model)["temperature"])
    n = settings.get("best_of_n", 3)
    count = n if settings.get("thinking") and temperature > 0 else 1
    baseline = compile_candidate({}, lessons, previous)
    model_identity = adapter.resolve_model_config() if adapter and not smoke else {}
    plan = {"model": model_identity.get("name"), "endpoint_sha256": digest(model_identity.get("base_url")),
            "thinking": settings.get("thinking") if "legacy_model" not in settings else "endpoint_default",
            "temperature": temperature, "best_of_n": n, "effective_n": count,
            "budgets": {k: settings.get(k) for k in ("steps", "wall_seconds", "command_timeout")},
            "top_p": resolve_sampling_config(settings.get("legacy_model", model))["top_p"],
            "max_output_tokens": settings.get("legacy_model", model).get("max_output_tokens"),
            "evidence_sha256": digest(evidence), "engineering_smoke": smoke}
    if "reasoning_budget" in settings:
        plan["reasoning_budget"] = settings["reasoning_budget"]
        plan["max_output_tokens"] = request_budget(settings["reasoning_budget"], settings["thinking"], "coach")[1]
    if "output_retries" in settings:
        plan["output_retries"] = settings["output_retries"]
    plan_path = directory / "coach_plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Unfinished coach round has different inputs or settings; resume with its saved coach_plan.json settings")
    write_json(plan_path, plan)
    decision = {**plan, "parent_sha256": hashlib.sha256(previous_state.read_bytes()).hexdigest() if previous_state else None,
                "l1_sha256": hashlib.sha256(l1_pack.read_bytes()).hexdigest(), "candidates": []}
    state = baseline
    if observations.get("status") == "skipped_no_evidence":
        decision["status"] = "skipped_no_evidence"
    else:
        states = {}
        for index in range(1, count + 1):
            root = directory / "candidates" / f"{index:03d}"
            candidate = await capture_candidate(root, evidence, lessons, previous, adapter=adapter, settings=settings,
                                                smoke=smoke, index=index)
            if candidate["status"] == "valid":
                states[candidate["state_key"]] = candidate["state"]
            decision["candidates"].append({k: v for k, v in candidate.items() if k != "state"})
        selected = None
        if not states:
            failed = all(row["status"] == "coach_failed" for row in decision["candidates"])
            decision.update(status="coach_failed_l1_only" if failed else "rejected",
                            reason="; ".join(row["reason"] for row in decision["candidates"]))
        elif len(states) == 1:
            selected = next(iter(states))
        else:
            judge = await asyncio.to_thread(review, directory, states, baseline, evidence, adapter,
                                            settings["wall_seconds"], smoke=smoke, output_retries=settings.get("output_retries", 1))
            decision["judge"] = judge
            selected = judge.get("selected")
            if selected is None:
                decision.update(status="judge_failed_l1_only", reason=judge["reason"])
        if selected is not None:
            state = states[selected]
            winner = next(row for row in decision["candidates"] if row.get("state_key") == selected)
            decision.update(status="no_update" if state == baseline else "accepted", selected_id=winner["id"],
                            candidate=f"candidates/{winner['id']}/{winner['candidate']}",
                            candidate_sha256=winner["candidate_sha256"])
    path = directory / "state.json"
    # Publish the decision before the state, which the runner uses as its completion marker.
    raw = (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode()
    decision["state_sha256"] = hashlib.sha256(raw).hexdigest()
    write_json(directory / "l2_decision.json", decision)
    write_json(path, state)
    return path
