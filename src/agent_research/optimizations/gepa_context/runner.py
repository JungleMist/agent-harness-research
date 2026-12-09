"""Harbor and reflector bridges. Only task-visible text enters reflection."""

import asyncio
import json
import re

from gepa.engine import read, save
from gepa.types import SLOT_NAMES, Candidate, EvalScore, TaskRollout, digest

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
    def __init__(self, model_path, agent_path, ledger, smoke):
        self.smoke, self.ledger = smoke, ledger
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
        if self.smoke:
            slots = json.loads(prompt)["slots"]
            reply = json.dumps({k: v + " Verify the result." for k, v in slots.items()})
            entry = dict(cost=0.0, engineering_smoke=True)
        else:
            response = self.transport.request(
                [dict(role="user", content=prompt)], response_format={"type": "json_object"}
            )
            cost = self.transport.cost(response)
            reply = response.choices[0].message.content or ""
            entry = dict(
                cost=cost["cost"] if cost["cost_available"] else None,
                usage=response.usage.model_dump() if response.usage else None,
                model=self.transport.model_name,
            )
        self.calls.append(entry)
        save(self.ledger, self.calls)
        return reply


def _action(name, args):
    """Preserve operation kinds, omitting shell payloads, cell values and paths."""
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
    context = trace_info.get("context_management", {})
    log = trace_info.get("gepa_context", {}).get("exposure_log", [])
    exposed = tuple(k for k in SLOT_NAMES if any(row["slots"][k]["exposed"] for row in log))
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
            # Harbor can record this model exit without running the verifier.
            folders = list(trial_path.glob("jobs/*/*/artifacts/workbooks"))
            if len(folders) == 1 and not any(folders[0].rglob("*.xlsx")):
                delivery = "missing"
    if delivery == "delivered":
        rewards = dict(rewards)
        for metric in ("modification_accuracy", "regression_accuracy"):
            if metric not in rewards and metric in verdict:
                rewards[metric] = verdict[metric]
    if delivery in {"missing", "invalid"}:
        rewards = dict(reward=0.0, modification_accuracy=0.0, regression_accuracy=0.0)
    trial_result = _trace(list(trial_path.glob("jobs/*/*/result.json")))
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
        score,
        category,
        (dataset / task / "instruction.md").read_text(),
        tuple(actions),
        tuple(errors),
        exit_status,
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

    def evaluate(self, candidate, task_ids, *, stage, seed):
        dest = self.output / stage / digest(
            [seed, candidate.sha256, list(task_ids), self.execution_id]
        )
        save(dest / "candidate.json", candidate.record())
        if self.smoke:
            results = []
            for t in task_ids:
                v = int(digest([seed, t, candidate.sha256])[:8], 16) / 2**32
                score = EvalScore(
                    t,
                    "completed",
                    float(v > 0.75),
                    v,
                    1.0,
                    2,
                    40,
                    10,
                    0.01,
                    0.0,
                    ("system_role", "task_framing"),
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
