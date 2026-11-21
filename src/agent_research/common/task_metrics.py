"""Model/profile independent task usage from recorded results and trajectories.

Missing measurements stay null. Totals include every attempt, never just the best.
Input tokens include cache tokens; cache tokens are a subset, not added to total.
Source order: harness-written agent/metrics.json, then any native chat trajectory
(agent/*.trajectory.json with a messages list), then ATIF, then Harbor result context.
"""
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

FIELDS = ("input_tokens", "output_tokens", "cache_tokens", "total_tokens", "rounds", "model_calls",
          "tool_calls", "command_timeouts", "agent_elapsed_seconds", "tool_elapsed_seconds", "elapsed_seconds")


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _sum(values):
    known = [v for v in values if _number(v) is not None]
    return sum(known) if known else None


def _seconds(timing):
    try:
        return _number((datetime.fromisoformat(timing["finished_at"]) - datetime.fromisoformat(timing["started_at"])).total_seconds())
    except (KeyError, TypeError, ValueError):
        return None


def _read(path, issues):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("expected object")
        return data
    except (OSError, ValueError) as error:
        issues.append(f"{path.name}: {error}")
        return None


METRICS_FILE = "metrics.json"


def chat_trajectory_metrics(data):
    """Metrics of a native chat trajectory: messages plus info.model_stats/execution/baseline."""
    info = data.get("info") or {}
    messages = data.get("messages") or []
    responses = [m for m in messages if m.get("role") == "assistant"]
    usage = []
    for message in responses:
        response = (message.get("extra") or {}).get("response")
        usage.append((response.get("usage") or {}) if isinstance(response, dict) else {})
    from agent_research.optimizations.context_management import context_metadata

    summaries = context_metadata(info).get("summary_usage") or []
    usage += summaries
    inputs = [_number(u.get("prompt_tokens")) for u in usage]
    outputs = [_number(u.get("completion_tokens")) for u in usage]
    caches = [_number((u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cache_read_input_tokens"))) for u in usage]
    metrics = {key: None for key in FIELDS}
    metrics.update(input_tokens=_sum(inputs), output_tokens=_sum(outputs), cache_tokens=_sum(caches),
                   rounds=len(responses), model_calls=_number((info.get("model_stats") or {}).get("api_calls")),
                   token_usage_complete=bool(usage) and all(v is not None for v in inputs + outputs),
                   token_usage_entries=len(usage), cache_usage_complete=bool(usage) and all(v is not None for v in caches),
                   tool_calls_by_name=None)
    if metrics["input_tokens"] is not None and metrics["output_tokens"] is not None:
        metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
    execution = info.get("execution") or {}
    for key in ("tool_calls", "command_timeouts", "tool_elapsed_seconds", "agent_elapsed_seconds"):
        metrics[key] = _number(execution.get(key))
    if isinstance(execution.get("tool_calls_by_name"), dict):
        metrics["tool_calls_by_name"] = execution["tool_calls_by_name"]
    else:
        # Historical traces can show requested actions, but not reliably prove execution.
        metrics["tool_calls"] = None
    return metrics


native_metrics = chat_trajectory_metrics


def write_metrics(directory, metrics):
    path = Path(directory) / METRICS_FILE
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return path


def aggregate_metrics(items):
    items = list(items)
    result = {key: _sum(item.get(key) for item in items) for key in FIELDS}
    tools = Counter()
    tool_coverage = 0
    for item in items:
        if isinstance(item.get("tool_calls_by_name"), dict):
            tools.update(item["tool_calls_by_name"])
            tool_coverage += 1
    result["tool_calls_by_name"] = dict(tools) if tool_coverage else None
    result["coverage"] = {key: sum(_number(item.get(key)) is not None for item in items) for key in FIELDS}
    result["coverage"]["tool_calls_by_name"] = tool_coverage
    result["measured_items"] = len(items)
    result["token_usage_complete"] = bool(items) and all(item.get("token_usage_complete") is True for item in items)
    result["cache_usage_complete"] = bool(items) and all(item.get("cache_usage_complete") is True for item in items)
    return result


def _native_trajectories(agent):
    return sorted(path for path in agent.glob("*.trajectory.json") if path.is_file())


def _trial_metrics(trial):
    issues = []
    result = _read(trial / "result.json", issues) or {}
    metrics = None
    source = None
    reported = _read(trial / "agent" / METRICS_FILE, issues)
    if reported is not None:
        metrics = {key: _number(reported.get(key)) for key in FIELDS}
        metrics.update(tool_calls_by_name=reported.get("tool_calls_by_name") if isinstance(reported.get("tool_calls_by_name"), dict) else None,
                       token_usage_complete=reported.get("token_usage_complete") is True,
                       cache_usage_complete=reported.get("cache_usage_complete") is True,
                       token_usage_entries=reported.get("token_usage_entries"))
        source = "metrics"
    for path in [] if metrics is not None else _native_trajectories(trial / "agent"):
        native = _read(path, issues)
        if native is None or not isinstance(native.get("messages"), list):
            continue
        try:
            metrics = chat_trajectory_metrics(native)
            source = "native"
            break
        except (AttributeError, TypeError, ValueError) as error:
            issues.append(f"Invalid native trajectory {path.name}: {error}")
    if metrics is None:
        atif = _read(trial / "agent/trajectory.json", issues)
        metrics = {key: None for key in FIELDS}
        metrics.update(tool_calls_by_name=None, token_usage_complete=False)
        source = "result"
        if atif is not None and isinstance(atif.get("steps"), list):
            source = "atif"
            final = atif.get("final_metrics") or {}
            metrics.update(input_tokens=_number(final.get("total_prompt_tokens")),
                           output_tokens=_number(final.get("total_completion_tokens")),
                           cache_tokens=_number(final.get("total_cached_tokens")))
            steps = [step for step in atif["steps"] if step.get("source") == "agent" and not step.get("is_copied_context")]
            metrics["rounds"] = len(steps)
            metrics["model_calls"] = _sum(_number(step.get("llm_call_count")) for step in steps)
            # ATIF declarations alone do not establish which tools executed.
            metrics["token_usage_complete"] = metrics["input_tokens"] is not None and metrics["output_tokens"] is not None
    contexts = [result["agent_result"]] if result.get("agent_result") else [
        step["agent_result"] for step in result.get("step_results") or [] if step.get("agent_result")]
    for field, key in (("input_tokens", "n_input_tokens"), ("output_tokens", "n_output_tokens"), ("cache_tokens", "n_cache_tokens")):
        if metrics[field] is None:
            metrics[field] = _sum(_number(context.get(key)) for context in contexts)
    # Harness-reported context metadata fills measurements missing from the files above.
    for key in FIELDS:
        if metrics[key] is None:
            metrics[key] = _sum(_number((context.get("metadata") or {}).get("task_metrics", {}).get(key)) for context in contexts)
    if metrics["input_tokens"] is not None and metrics["output_tokens"] is not None:
        metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
    metrics["elapsed_seconds"] = _seconds(result)
    if metrics["agent_elapsed_seconds"] is None:
        metrics["agent_elapsed_seconds"] = _seconds(result.get("agent_execution") or {})
    metrics.update(source=source, issues=issues)
    return metrics


def trial_metrics(trial):
    try:
        return _trial_metrics(trial)
    except (OSError, AttributeError, TypeError, ValueError, OverflowError) as error:
        # Broken statistics artifacts must not abort or reclassify a benchmark task.
        metrics = {key: None for key in FIELDS}
        metrics.update(tool_calls_by_name=None, token_usage_complete=False, cache_usage_complete=False,
                       source="unavailable", issues=[f"Cannot read task metrics: {error}"])
        return metrics


def collect_task_metrics(output, *, elapsed_seconds=None):
    root = Path(output)
    attempts = []
    for trial in sorted(root.glob("jobs/*/*")):
        if trial.is_dir() and ((trial / "result.json").exists() or (trial / "agent").is_dir()):
            attempts.append({"trial": trial.name, "path": str(trial.relative_to(root)), "metrics": trial_metrics(trial)})
    metrics = aggregate_metrics(item["metrics"] for item in attempts)
    if elapsed_seconds is not None:
        metrics["elapsed_seconds"] = _number(elapsed_seconds)
        metrics["elapsed_source"] = "launcher_monotonic"
    metrics["attempts"] = attempts
    return metrics
