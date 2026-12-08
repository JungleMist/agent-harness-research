"""Dual trajectory serialization for SWE-agent: native .traj plus OpenAI-chat .trajectory.json."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from sweagent import __version__ as SWE_AGENT_VERSION, get_rex_version

CHAT_TRAJECTORY_FORMAT = "swe-agent-chat-1"


def raw_traj_path(output: Path) -> Path:
    """Place the authentic SWE-agent .traj beside output without matching *.trajectory.json."""
    if output.name.endswith(".trajectory.json"):
        return output.with_name(output.name.removesuffix(".trajectory.json") + ".traj")
    return output.with_suffix(".traj")


def sanitize_no_secrets(value: Any) -> Any:
    """Recursively scrub any api_key field from serialized trajectory payloads."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if key == "api_key":
                cleaned[key] = None
            else:
                cleaned[key] = sanitize_no_secrets(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_no_secrets(item) for item in value]
    return value


def build_chat_trajectory(
    *,
    agent: Any,
    model: Any,
    execution_info: dict[str, Any],
    env_info: dict[str, Any],
    agent_config: dict[str, Any],
    raw_path: Path,
    smoke: bool,
    cost_available: bool,
    config_sources: dict[str, Any],
    context_info: dict[str, Any] | None = None,
    gepa_info: dict[str, Any] | None = None,
    skillopt_info: dict[str, Any] | None = None,
    ssb_tools_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the standard OpenAI-chat trajectory consumed by task_metrics and ATIF conversion."""
    messages = deepcopy(agent.chat_messages)
    last_extra = messages[-1].get("extra", {}) if messages else {}
    model_data = model.serialize()
    model_config = {
        key: value
        for key, value in model_data.items()
        if key not in {"request_attempts", "request_events"}
    }
    info: dict[str, Any] = {
        "model_stats": {
            "instance_cost": float(agent.cost),
            "api_calls": int(agent.n_calls),
        },
        "exit_status": last_extra.get("exit_status", agent.info.get("exit_status") or ""),
        "submission": last_extra.get("submission", agent.info.get("submission") or ""),
        "config": {
            "model": model_config,
            "agent": deepcopy(agent_config),
            "agent_type": f"{agent.__class__.__module__}.{agent.__class__.__name__}",
            "environment": deepcopy(env_info),
        },
        "request_attempts": int(model_data.get("request_attempts", 0)),
        "request_events": list(model_data.get("request_events", [])),
        "execution": deepcopy(execution_info),
        "swe_agent_version": SWE_AGENT_VERSION,
        "swe_rex_version": get_rex_version(),
        "raw_traj_path": str(raw_path),
        "engineering_smoke": bool(smoke),
        "cost_estimate_available": bool(cost_available),
        "config_sources": deepcopy(config_sources),
    }
    if context_info is not None:
        info["context_management"] = deepcopy(context_info)
    if gepa_info is not None:
        info["gepa_context"] = deepcopy(gepa_info)
    if skillopt_info is not None:
        info["skillopt_context"] = deepcopy(skillopt_info)
    if ssb_tools_info is not None:
        info["ssb-tools"] = deepcopy(ssb_tools_info)

    return sanitize_no_secrets(
        {
            "info": info,
            "messages": messages,
            "trajectory_format": CHAT_TRAJECTORY_FORMAT,
        }
    )


def save_dual_trajectories(
    *,
    output: Path,
    agent: Any,
    model: Any,
    execution_info: dict[str, Any],
    env_info: dict[str, Any],
    agent_config: dict[str, Any],
    smoke: bool,
    cost_available: bool,
    config_sources: dict[str, Any],
    context_info: dict[str, Any] | None = None,
    gepa_info: dict[str, Any] | None = None,
    skillopt_info: dict[str, Any] | None = None,
    ssb_tools_info: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write both the raw SWE-agent .traj and the OpenAI-chat .trajectory.json."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    traj_path = raw_traj_path(output)

    try:
        raw_data = agent.get_trajectory_data()
    except Exception:
        raw_data = {
            "trajectory": deepcopy(getattr(agent, "trajectory", [])),
            "history": deepcopy(getattr(agent, "history", [])),
            "info": deepcopy(getattr(agent, "info", {})),
            "replay_config": None,
            "environment": getattr(getattr(agent, "_env", None), "name", "main"),
        }
    raw_data = sanitize_no_secrets(raw_data)
    traj_path.write_text(json.dumps(raw_data, indent=2))

    chat_data = build_chat_trajectory(
        agent=agent,
        model=model,
        execution_info=execution_info,
        env_info=env_info,
        agent_config=agent_config,
        raw_path=traj_path,
        smoke=smoke,
        cost_available=cost_available,
        config_sources=config_sources,
        context_info=context_info,
        gepa_info=gepa_info,
        skillopt_info=skillopt_info,
        ssb_tools_info=ssb_tools_info,
    )
    output.write_text(json.dumps(chat_data, indent=2))
    return traj_path, chat_data
