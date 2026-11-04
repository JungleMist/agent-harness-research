"""One effective benchmark config reused by all children, without locks or checks."""
from copy import deepcopy
import os
from pathlib import Path
import uuid

import yaml

from agent_research.common.llm import resolve_cost_tracking, resolve_model_config, resolve_request_config, resolve_sampling_config


def save_batch_snapshot(config, output, *, model, steps, wall, command_timeout, smoke=False, resolved=None):
    """config is the composed profile dict; resolved overrides model resolution (tests/launchers)."""
    config = deepcopy(config)
    resolved = resolved or ({"name": model, "base_url": None, "api_key": None} if smoke
                            else resolve_model_config(config.get("model"), model))
    child_env = dict(os.environ)
    child_env["AGENT_RESEARCH_BATCH_SNAPSHOT"] = "1"
    key_ref = None
    if resolved["api_key"]:
        key_name = "AGENT_RESEARCH_BATCH_KEY_" + uuid.uuid4().hex
        child_env[key_name] = resolved["api_key"]
        key_ref = "${" + key_name + "}"
    config["model"].update(
        resolved=True, name=resolved["name"], base_url=resolved["base_url"], api_key=key_ref,
        cost_tracking="ignore_errors" if smoke else resolve_cost_tracking(config["model"], resolved["base_url"]),
        **resolve_request_config(config["model"]), **resolve_sampling_config(config["model"]))
    config["agent"].update(step_limit=steps, wall_time_limit_seconds=wall)
    config["environment"]["timeout"] = command_timeout
    directory = Path(output) / "config_snapshot"
    directory.mkdir()
    path = directory / "effective.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    return path, child_env
