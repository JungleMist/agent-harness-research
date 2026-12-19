"""Harbor and reflector bridges. Only task-visible text enters reflection."""

import asyncio
import json
import re
import time

from gepa.engine import BudgetReached, read, save
from gepa.types import SLOT_NAMES, Candidate, EvalScore, TaskRollout, digest, is_tool_slot

from agent_research.optimizations.rollout import (
    reject_context_overflow,
    submission_present,
    summarize_action as _action,
    task_reward_only,
)

from .diagnostics import derive_task_visible_diagnostics
from .manifest import GepaContextConfig


def apply_candidate(config, candidate_path, *, smoke=False):
    candidate = Candidate.load(read(candidate_path))
    for options in config.get("extensions", []):
        if options["name"] == "gepa_context":
            parsed = GepaContextConfig.model_validate(options | {"slots": dict(candidate.slots)})
            options["slots"] = parsed.slots
            return dict(
                id=candidate.id, sha256=candidate.sha256, origin=candidate.origin, trigger=parsed.trigger
            )
    raise ValueError("Candidate requires gepa_context extension")


class ReflectorTransport:
    def __init__(self, model_path, agent_path, ledger, smoke, max_calls=None):
        self.smoke, self.ledger = smoke, ledger
        if max_calls is not None and (type(max_calls) is not int or max_calls < 1):
            raise ValueError("max_calls must be a positive integer")
        self.max_calls = max_calls
        self.calls = read(ledger) if ledger.exists() else []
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
                model_kwargs=dict(
                    api_base=model["base_url"], timeout=policy["request_timeout"], num_retries=0
                )
                | resolve_sampling_config(profile)
                | resolve_thinking_config(profile),
            )

    @property
    def costs(self):
        return [c["cost"] for c in self.calls]

    def __call__(self, prompt):
        if self.max_calls is not None and len(self.calls) >= self.max_calls:
            raise BudgetReached("reflection_request_budget_exhausted")
        started = time.monotonic()
        if self.smoke:
            slots = json.loads(prompt)["slots"]
            reply = json.dumps(
                {k: (v + " Verify the result." if v else "Verify the result.") for k, v in slots.items()}
            )
            entry = dict(
                cost=0.0, engineering_smoke=True, request_index=len(self.calls) + 1,
                latency_seconds=time.monotonic() - started, stop_reason="engineering_smoke",
                transport_attempts=0, request_events=[],
            )
        else:
            attempts_before = self.transport.policy.attempts
            events_before = len(self.transport.policy.events)
            try:
                response = self.transport.request(
                    [dict(role="user", content=prompt)], response_format={"type": "json_object"}
                )
                cost = self.transport.cost(response)
            except Exception as error:
                entry = dict(
                    cost=None, usage=None, model=self.transport.model_name,
                    request_index=len(self.calls) + 1,
                    latency_seconds=time.monotonic() - started,
                    stop_reason=type(error).__name__, error=str(error)[:500],
                    transport_attempts=self.transport.policy.attempts - attempts_before,
                    request_events=list(self.transport.policy.events[events_before:]),
                )
                self.calls.append(entry)
                save(self.ledger, self.calls)
                raise
            reply = response.choices[0].message.content or ""
            entry = dict(
                cost=cost["cost"] if cost["cost_available"] else None,
                usage=response.usage.model_dump() if response.usage else None,
                model=self.transport.model_name,
                request_index=len(self.calls) + 1,
                latency_seconds=time.monotonic() - started,
                stop_reason=response.choices[0].finish_reason,
                transport_attempts=self.transport.policy.attempts - attempts_before,
                request_events=list(self.transport.policy.events[events_before:]),
            )
        self.calls.append(entry)
        save(self.ledger, self.calls)
        return reply


def _trace(paths):
    if len(paths) != 1:
        return {}
    try:
        return read(paths[0])
    except (OSError, ValueError):
        return {}


def summary_record(dataset, output, item, category):
    task = item["task"]
    paths = list((output / "tasks" / task).glob("jobs/*/*/agent/*.trajectory.json"))
    native = _trace(paths)
    info = native.get("info", {})
    trial_path = output / "tasks" / task
    atifs = list(trial_path.glob("jobs/*/*/agent/trajectory.json"))
    atif = _trace(atifs)
    trace_info = (atif.get("extra") or {}) | info
    trial_result = _trace(list(trial_path.glob("jobs/*/*/result.json")))
    reject_context_overflow(item, native, trial_result)
    context = trace_info.get("context_management", {})
    log = trace_info.get("gepa_context", {}).get("exposure_log", [])
    seen_slots = list(SLOT_NAMES) + sorted(
        {k for row in log for k in row.get("slots", {}) if k not in SLOT_NAMES}
    )
    exposed = tuple(
        k for k in seen_slots if any(row.get("slots", {}).get(k, {}).get("exposed") for row in log)
    )
    metrics = item["metrics"]
    rewards = (item["rewards"] or {}) if item["status"] == "completed" else {}
    verdict = _trace(list(trial_path.glob("jobs/*/*/verifier/result.json")))
    reward_only = task_reward_only(dataset, task)
    delivery = "unknown"
    if item["status"] == "completed":
        if verdict.get("missing_output"):
            delivery = "missing"
        elif verdict.get("invalid_output"):
            delivery = "invalid"
        elif verdict.get("missing_output") is False:
            delivery = "delivered"
        elif reward_only:
            delivery = "delivered" if submission_present(trial_path) else "missing"
        elif item.get("model_failure") == "RepeatedFormatError":
            # Harbor can record this model exit without running the verifier.
            folders = list(trial_path.glob("jobs/*/*/artifacts/workbooks"))
            if len(folders) == 1 and not any(folders[0].rglob("*.xlsx")):
                delivery = "missing"
    if delivery == "delivered":
        rewards = dict(rewards)
        for metric in ("modification_accuracy", "regression_accuracy", "target_style_preservation"):
            if metric not in rewards and metric in verdict:
                rewards[metric] = verdict[metric]
    if delivery in {"missing", "invalid"}:
        rewards = {"reward": 0.0} if reward_only else dict(
            reward=0.0, modification_accuracy=0.0, regression_accuracy=0.0
        )
        if "target_style_preservation" in verdict or verdict.get("comparison") == "attributes":
            rewards["target_style_preservation"] = 0.0
    if item["status"] != "completed":
        outcome_category = "infrastructure_missing"
    elif delivery == "missing":
        outcome_category = "missing_output"
    elif delivery == "invalid":
        outcome_category = "invalid_output"
    elif verdict.get("outcome_category"):
        outcome_category = verdict["outcome_category"]
    elif rewards.get("reward") is not None:
        outcome_category = "strict_pass" if rewards.get("reward") == 1 else "wrong_result"
    else:
        outcome_category = "unknown"
    metadata = (trial_result.get("agent_result") or {}).get("metadata") or {}
    exit_status = info.get("exit_status") or metadata.get("exit_status") or item.get("model_failure") or ""
    score = EvalScore(
        task,
        item["status"],
        rewards.get("reward"),
        rewards.get("modification_accuracy"),
        rewards.get("regression_accuracy"),
        metrics.get("rounds"),
        metrics.get("input_tokens"),
        metrics.get("output_tokens"),
        metrics.get("elapsed_seconds"),
        info.get("model_stats", {}).get("instance_cost") if info.get("cost_estimate_available") else None,
        exposed,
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
        target_style_preservation=rewards.get("target_style_preservation"),
        outcome_category=outcome_category,
        post_submission_repair=info.get("post_submission_repair"),
        reward_only=reward_only,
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
    instruction_text = (dataset / task / "instruction.md").read_text()
    diagnostics = derive_task_visible_diagnostics(dataset / task, trial_path, instruction_text, delivery)
    return TaskRollout(
        score,
        category,
        instruction_text,
        tuple(actions),
        tuple(errors),
        exit_status,
        diagnostics=diagnostics,
    )


class HarborGepaEvaluator:
    def __init__(self, dataset, output, manifest, agent, model, workers, smoke, environment=None,
                 execution_id=None, evaluation_seed=None):
        self.environment = environment
        self.max_attempts_per_task = 1
        self.dataset, self.output, self.manifest = dataset, output, manifest
        self.agent, self.model, self.workers, self.smoke = agent, model, workers, smoke
        # execution_id keys one physical dispatch; evaluation_seed fixes model sampling
        # independently of the search seed that selects parents and batches.
        self.execution_id, self.evaluation_seed = execution_id, evaluation_seed

    @property
    def dispatch_ledger_path(self):
        return self.output / "dispatch_ledger.json"

    @property
    def physical_dispatches(self) -> int:
        if not self.dispatch_ledger_path.is_file():
            return 0
        return sum(entry.get("count", 0) for entry in read(self.dispatch_ledger_path))

    def _record_dispatch(self, stage: str, candidate_sha256: str, task_ids) -> None:
        ledger = read(self.dispatch_ledger_path) if self.dispatch_ledger_path.is_file() else []
        ledger.append({
            "stage": stage,
            "candidate_sha256": candidate_sha256,
            "task_ids": list(task_ids),
            "count": len(task_ids),
            "execution_id": self.execution_id,
        })
        save(self.dispatch_ledger_path, ledger)

    def evaluate(self, candidate, task_ids, *, stage, seed):
        dest = self.output / stage / digest(
            [seed, candidate.sha256, list(task_ids), self.execution_id]
        )
        save(dest / "candidate.json", candidate.record())
        if self.smoke:
            self._record_dispatch(stage, candidate.sha256, task_ids)
            results = []
            for t in task_ids:
                v = int(digest([seed, t, candidate.sha256])[:8], 16) / 2**32
                reward = float(v > 0.75)
                smoke_exposed = ("system_role", "task_framing") + tuple(
                    k for k in sorted(candidate.slots) if is_tool_slot(k)
                )
                score = EvalScore(
                    t,
                    "completed",
                    reward,
                    v,
                    1.0,
                    2,
                    40,
                    10,
                    0.01,
                    0.0,
                    smoke_exposed,
                    target_style_preservation=1.0 if reward else v,
                    outcome_category="strict_pass" if reward else "wrong_result",
                )
                results.append(
                    TaskRollout(
                        score,
                        self.manifest["tasks"][t]["category"],
                        "Scripted workbook task",
                        ("view_xlsx",),
                        (),
                        "Submitted",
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
            self._record_dispatch(stage, candidate.sha256, task_ids)
            summary = asyncio.run(
                run_dataset(
                    self.dataset,
                    path,
                    agent_config=self.agent,
                    model_config=self.model,
                    environment_config=self.environment,
                    workers=self.workers,
                    task_names=list(task_ids),
                    gepa_candidate=dest / "candidate.json",
                    eval_seed=self.evaluation_seed if self.evaluation_seed is not None else seed,
                )
            )
        return [
            summary_record(self.dataset, path, row, self.manifest["tasks"][row["task"]]["category"])
            for row in summary["tasks"]
        ]
