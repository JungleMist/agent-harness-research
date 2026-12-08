"""Harbor evaluator, optimizer transport, and skill artifact loading for SkillOpt."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from skillopt.skill import normalize_skill_markdown, validate_skill_markdown
from skillopt.trainer import read, save
from skillopt.types import DEFAULT_MAX_CHARS, EvalScore, SkillCandidate, SkillSpec, TaskRollout, digest

from .manifest import SkillOptContextConfig


def load_skill_artifact(path: Path, *, max_chars: int = DEFAULT_MAX_CHARS) -> SkillCandidate:
    """Load a SkillOpt candidate JSON or raw Markdown skill file (e.g., best_skill.md)."""
    resolved = Path(path).expanduser().resolve()
    if resolved.suffix.lower() == ".json":
        candidate = SkillCandidate.load(read(resolved))
        ok, reason = validate_skill_markdown(candidate.markdown, SkillSpec(max_chars=max_chars))
        if not ok:
            raise ValueError(f"{resolved}: invalid skill candidate: {reason}")
        return candidate
    raw_text = resolved.read_text(encoding="utf-8")
    normalized = normalize_skill_markdown(raw_text)
    ok, reason = validate_skill_markdown(normalized, SkillSpec(max_chars=max_chars))
    if not ok:
        raise ValueError(f"{resolved}: invalid skill markdown: {reason}")
    return SkillCandidate(id=resolved.stem, markdown=normalized, origin="markdown_file")


def apply_skill(config: dict, skill_path: Path, *, smoke: bool = False) -> dict:
    """Inject a loaded SkillCandidate or best_skill.md into the composed config's skillopt_context."""
    for options in config.get("extensions", []):
        if options["name"] == "skillopt_context":
            max_chars = options.get("max_chars", DEFAULT_MAX_CHARS)
            candidate = load_skill_artifact(skill_path, max_chars=max_chars)
            parsed = SkillOptContextConfig.model_validate(options | {"skill_markdown": candidate.markdown})
            options["skill_markdown"] = parsed.skill_markdown
            return {
                "id": candidate.id,
                "sha256": candidate.sha256,
                "origin": candidate.origin,
                "placement": parsed.placement,
                "source_path": str(Path(skill_path).expanduser().resolve()),
            }
    raise ValueError("Skill artifact requires skillopt_context extension")


class OptimizerTransport:
    """ChatTransport wrapper for SkillOpt analyst reflection and epoch slow-update calls."""

    def __init__(self, model_path: Path, agent_path: Path, ledger: Path, smoke: bool):
        self.smoke = smoke
        self.ledger = ledger
        self.calls: list[dict] = read(ledger) if ledger.exists() else []
        if not smoke:
            from agent_research.agents.registry import load_adapter
            from agent_research.common.llm import (
                ChatTransport,
                resolve_sampling_config,
                resolve_thinking_config,
            )

            adapter = load_adapter(agent_path, model_config=model_path)
            model = adapter.resolve_model_config()
            policy = adapter.resolve_request_config()
            profile = adapter.config["model"]
            self.transport = ChatTransport(
                model_name=model["name"],
                api_key=model["api_key"],
                retry_config=policy["retry"],
                cost_tracking=adapter.resolve_cost_tracking(model["base_url"]),
                max_output_tokens=profile.get("max_output_tokens"),
                model_kwargs={
                    "api_base": model["base_url"],
                    "timeout": policy["request_timeout"],
                    "num_retries": 0,
                }
                | resolve_sampling_config(profile)
                | resolve_thinking_config(profile),
            )

    @property
    def costs(self) -> list[float | None]:
        return [c["cost"] for c in self.calls]

    def __call__(self, prompt: str) -> str:
        if self.smoke:
            payload = json.loads(prompt)
            if "current_slow_guidance" in payload:
                epoch = payload.get("epoch", 1)
                reply = json.dumps(
                    {
                        "slow_guidance": (
                            f"- Epoch {epoch}: verify Output workbook existence, formula prefixes, and target cells before submit."
                        ),
                        "meta_skill": f"Epoch {epoch}: prefer concise verification patches over broad rewrites.",
                    }
                )
            else:
                role = payload.get("analyst_role", "error")
                reply = json.dumps(
                    {
                        "patches": [
                            {
                                "op": "append",
                                "target": "",
                                "content": f"- [{role}] Verify Output file path and saved formulas before calling submit.",
                                "rationale": "deterministic engineering smoke edit",
                            }
                        ],
                        "execution_lapses": ["Verify Output file exists before calling submit."],
                    }
                )
            entry = {"cost": 0.0, "engineering_smoke": True}
        else:
            response = self.transport.request(
                [{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            cost = self.transport.cost(response)
            reply = response.choices[0].message.content or ""
            entry = {
                "cost": cost["cost"] if cost["cost_available"] else None,
                "usage": response.usage.model_dump() if response.usage else None,
                "model": self.transport.model_name,
            }
        self.calls.append(entry)
        save(self.ledger, self.calls)
        return reply


def _action(name: str, args) -> dict:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    args = args if isinstance(args, dict) else {}
    if name == "view_xlsx" and args.get("mode") in ("list", "content"):
        return {"tool": name, "mode": args["mode"]}
    if name == "bash":
        operations = re.findall(
            r"\b(?:load_workbook|read_excel|save|copy|iter_rows|python3|libreoffice|ls|cp|test|mkdir)\b",
            str(args.get("command", "")),
        )
        return {"tool": name, "operations": list(dict.fromkeys(operations))}
    return {"tool": name}


def _trace(paths: list[Path]) -> dict:
    if len(paths) != 1:
        return {}
    try:
        return read(paths[0])
    except (OSError, ValueError):
        return {}


def summary_record(dataset: Path, output: Path, item: dict, category: str) -> TaskRollout:
    task = item["task"]
    trial_path = output / "tasks" / task
    native = _trace(list(trial_path.glob("jobs/*/*/agent/*.trajectory.json")))
    info = native.get("info", {})
    atif = _trace(list(trial_path.glob("jobs/*/*/agent/trajectory.json")))
    trace_info = (atif.get("extra") or {}) | info
    trial_result = _trace(list(trial_path.glob("jobs/*/*/result.json")))
    metadata = (trial_result.get("agent_result") or {}).get("metadata") or {}
    exit_status = info.get("exit_status") or metadata.get("exit_status") or item.get("model_failure") or ""

    # Context-window overflow is out of research scope and must abort as a config error, never a valid score.
    overflow_hit = (
        info.get("baseline_exit_reason") == "exit_context"
        or metadata.get("baseline_exit_reason") == "exit_context"
        or "ContextWindowExceededError" in str(item.get("model_failure") or "")
        or "ContextWindowExceededError" in str(info.get("exit_status") or "")
        or any(
            m.get("role") == "exit" and m.get("extra", {}).get("baseline_exit_reason") == "exit_context"
            for m in native.get("messages", [])
        )
    )
    if overflow_hit:
        raise RuntimeError(
            f"Context window exceeded on task {task}; fix model/context_management budget before running SkillOpt"
        )

    context = trace_info.get("context_management", {})
    log = trace_info.get("skillopt_context", {}).get("exposure_log", [])
    skill_exposed = bool(log) and all(bool(row.get("exposed", False)) for row in log)
    surviving_ratio = min((float(row.get("surviving_ratio", 0.0)) for row in log), default=0.0)

    metrics = item["metrics"]
    rewards = (item["rewards"] or {}) if item["status"] == "completed" else {}
    verdict = _trace(list(trial_path.glob("jobs/*/*/verifier/result.json")))
    delivery = "unknown"
    if item["status"] == "completed":
        if verdict.get("missing_output"):
            delivery = "missing"
        elif verdict.get("invalid_output"):
            delivery = "invalid"
        elif verdict.get("missing_output") is False:
            delivery = "delivered"
        elif item.get("model_failure") == "RepeatedFormatError":
            folders = list(trial_path.glob("jobs/*/*/artifacts/workbooks"))
            if len(folders) == 1 and not any(folders[0].rglob("*.xlsx")):
                delivery = "missing"
    if delivery == "delivered":
        rewards = dict(rewards)
        for metric in ("modification_accuracy", "regression_accuracy"):
            if metric not in rewards and metric in verdict:
                rewards[metric] = verdict[metric]
    if delivery in {"missing", "invalid"}:
        rewards = {"reward": 0.0, "modification_accuracy": 0.0, "regression_accuracy": 0.0}

    score = EvalScore(
        task_id=task,
        status=item["status"],
        reward=rewards.get("reward"),
        modification_accuracy=rewards.get("modification_accuracy"),
        regression_accuracy=rewards.get("regression_accuracy"),
        steps=metrics.get("rounds"),
        input_tokens=metrics.get("input_tokens"),
        output_tokens=metrics.get("output_tokens"),
        wall_seconds=metrics.get("elapsed_seconds"),
        cost=info.get("model_stats", {}).get("instance_cost") if info.get("cost_estimate_available") else None,
        skill_exposed=skill_exposed,
        surviving_ratio=surviving_ratio,
        delivery=delivery,
        exit_status=exit_status,
        model_responded=any(m.get("role") == "assistant" for m in native.get("messages", []))
        or any(step.get("source") == "agent" for step in atif.get("steps", [])),
        exposure_measured=bool(log),
        truncated=(
            bool(context.get("observation_truncation"))
            or any(
                "<elided_chars>" in str(m.get("content", ""))
                for m in native.get("messages", [])
                if m.get("role") == "tool"
            )
        )
        if context
        else None,
        compacted=bool(context.get("context_compaction")) if context else None,
    )

    actions, errors = [], []
    for step in atif.get("steps", []):
        actions.extend(
            _action(c.get("function_name", ""), c.get("arguments", {})) for c in step.get("tool_calls") or []
        )
        for result in (step.get("observation") or {}).get("results", []):
            extra = result.get("extra") or {}
            if extra.get("returncode") not in (None, 0) or extra.get("interrupt_type"):
                errors.append(
                    {
                        "returncode": extra.get("returncode"),
                        "interrupt": extra.get("interrupt_type"),
                        "exceptions": re.findall(
                            r"\b[A-Za-z]+(?:Error|Exception)\b", str(result.get("content", ""))
                        )[:4],
                    }
                )
    if not atif.get("steps"):
        for m in native.get("messages", []):
            actions.extend(
                _action(c["function"]["name"], c["function"].get("arguments", {}))
                for c in m.get("tool_calls") or []
            )
            if m.get("role") == "tool" and m.get("extra", {}).get("returncode") not in (None, 0):
                classes = re.findall(r"\b[A-Za-z]+(?:Error|Exception)\b", m.get("content", ""))
                errors.append({"returncode": m["extra"]["returncode"], "exceptions": classes[:4]})
    if score.truncated:
        errors.append({"event": "truncated_observation"})

    return TaskRollout(
        score=score,
        category=category,
        instruction=(dataset / task / "instruction.md").read_text(),
        actions=tuple(actions),
        errors=tuple(errors),
        exit_status=exit_status,
    )


class HarborSkillOptEvaluator:
    """Harbor dataset evaluator bridge for SkillOptTrainer."""

    def __init__(self, dataset: Path, output: Path, manifest: dict, agent: Path, model: Path, workers: int, smoke: bool, environment: Path | None = None):
        self.environment = environment
        self.max_attempts_per_task = 1
        self.dataset = dataset
        self.output = output
        self.manifest = manifest
        self.agent = agent
        self.model = model
        self.workers = workers
        self.smoke = smoke

    def evaluate(self, candidate: SkillCandidate, task_ids: list[str], *, stage: str, seed: int) -> list[TaskRollout]:
        dest = self.output / stage / digest([seed, candidate.sha256, list(task_ids)])
        save(dest / "candidate.json", candidate.record())
        (dest / "skill.md").write_text(candidate.markdown + "\n")
        if self.smoke:
            results = []
            for t in task_ids:
                v = int(digest([seed, t, candidate.sha256])[:8], 16) / 2**32
                score = EvalScore(
                    task_id=t,
                    status="completed",
                    reward=float(v > 0.75),
                    modification_accuracy=v,
                    regression_accuracy=1.0,
                    steps=2,
                    input_tokens=40,
                    output_tokens=10,
                    wall_seconds=0.01,
                    cost=0.0,
                    skill_exposed=True,
                    surviving_ratio=1.0,
                    delivery="delivered",
                    exit_status="Submitted",
                    model_responded=True,
                )
                results.append(
                    TaskRollout(
                        score=score,
                        category=self.manifest["tasks"][t]["category"],
                        instruction="Scripted workbook task",
                        actions=({"tool": "view_xlsx", "mode": "list"},),
                        errors=(),
                        exit_status="Submitted",
                    )
                )
            return results

        from agent_research.benchmarks.harbor_dataset import run_dataset

        path = dest / "batch"
        if (path / "summary.json").is_file():
            summary = read(path / "summary.json")
        elif path.exists():
            raise ValueError(f"Partial Harbor batch requires task-level recovery: {path}")
        else:
            summary = asyncio.run(
                run_dataset(
                    self.dataset,
                    path,
                    agent_config=self.agent,
                    model_config=self.model,
                    environment_config=self.environment,
                    workers=self.workers,
                    task_names=list(task_ids),
                    skillopt_skill=dest / "candidate.json",
                    eval_seed=seed,
                )
            )
        return [
            summary_record(self.dataset, path, row, self.manifest["tasks"][row["task"]]["category"])
            for row in summary["tasks"]
        ]
