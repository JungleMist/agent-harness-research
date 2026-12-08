"""Prompt engineering independent of model transport and agent execution budgets.

Templates are composed here and rendered by the unmodified upstream agent,
which supplies task/environment/model variables at runtime.
"""
from copy import deepcopy
from pathlib import Path

import time

import yaml
from jinja2 import Environment, StrictUndefined, Template, TemplateSyntaxError, meta

TEMPLATE_FIELDS = {"system_template", "instance_template"}
OPTIONAL_FIELDS = {"next_step_template", "next_step_no_output_template",
                   "next_step_truncated_observation_template", "command_cancelled_timeout_template",
                   "next_step_error_template", "max_observation_length", "summary_instruction", "format_error_template"}


def validate_prompts(prompts: dict) -> dict:
    if not isinstance(prompts, dict) or not TEMPLATE_FIELDS <= set(prompts) or set(prompts) - TEMPLATE_FIELDS - OPTIONAL_FIELDS:
        raise ValueError("prompts requires exactly system_template and instance_template plus optional observation templates")
    for field, value in prompts.items():
        if field == "max_observation_length":
            if type(value) is not int or value <= 0:
                raise ValueError("prompts.max_observation_length must be a positive integer")
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"prompts.{field} must be a nonempty string")
        try:
            Environment().parse(value)
        except TemplateSyntaxError as error:
            raise ValueError(f"Invalid prompts.{field}: {error}") from error
    observations = {"next_step_template", "next_step_no_output_template", "next_step_truncated_observation_template"}
    if observations & prompts.keys() and not observations <= prompts.keys():
        raise ValueError("Observation formatting requires the normal, empty and truncated templates")
    return deepcopy(prompts)


def validate_gepa_slots(slots: dict, path: str | Path | None = None) -> dict[str, str]:
    from gepa.validation import validate

    prefix = f"{path}: " if path is not None else ""
    if not isinstance(slots, dict):
        raise ValueError(f"{prefix}gepa_slots must be a mapping")
    ok, reason = validate(slots)
    if not ok:
        raise ValueError(f"{prefix}invalid gepa_slots: {reason}")
    return deepcopy(slots)


def validate_skillopt_skill(markdown: str, path: str | Path | None = None) -> str:
    from skillopt.skill import normalize_skill_markdown, validate_skill_markdown

    prefix = f"{path}: " if path is not None else ""
    if not isinstance(markdown, str):
        raise ValueError(f"{prefix}skillopt_skill must be a string")
    try:
        normalized = normalize_skill_markdown(markdown)
    except ValueError as error:
        raise ValueError(f"{prefix}invalid skillopt_skill: {error}") from error
    ok, reason = validate_skill_markdown(normalized)
    if not ok:
        raise ValueError(f"{prefix}invalid skillopt_skill: {reason}")
    return normalized


def _load_prompt_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if (
        not isinstance(data, dict)
        or "prompts" not in data
        or set(data) - {"prompts", "gepa_slots", "skillopt_skill"}
    ):
        raise ValueError(f"{path}: prompt config requires a prompts mapping")
    if "gepa_slots" in data and "skillopt_skill" in data:
        raise ValueError(f"{path}: prompt config cannot define both gepa_slots and skillopt_skill")
    return data


def load_prompts(path: str | Path) -> dict:
    path = Path(path).expanduser()
    data = _load_prompt_yaml(path)
    if "gepa_slots" in data:
        validate_gepa_slots(data["gepa_slots"], path)
    if "skillopt_skill" in data:
        validate_skillopt_skill(data["skillopt_skill"], path)
    return validate_prompts(data["prompts"])


def load_prompt_gepa_slots(path: str | Path) -> dict[str, str] | None:
    path = Path(path).expanduser()
    data = _load_prompt_yaml(path)
    if "gepa_slots" not in data:
        return None
    return validate_gepa_slots(data["gepa_slots"], path)


def load_prompt_skillopt_skill(path: str | Path) -> str | None:
    path = Path(path).expanduser()
    data = _load_prompt_yaml(path)
    if "skillopt_skill" not in data:
        return None
    return validate_skillopt_skill(data["skillopt_skill"], path)


def apply_prompts(agent: dict, prompts: dict) -> dict:
    """Return fresh options; selecting prompts replaces both upstream templates."""
    validated = validate_prompts(prompts)
    return deepcopy(agent) | {field: validated[field] for field in TEMPLATE_FIELDS}


def task_variables(prompts: dict, task: str) -> dict[str, str]:
    """Resolve the workbook variables only for prompts that request them."""
    parser = Environment()
    workbook_fields = {"spreadsheet_path", "output_path"}
    for key in ("system_template", "instance_template"):
        template = prompts.get(key, "")
        if workbook_fields & meta.find_undeclared_variables(parser.parse(template)):
            from agent_research.prompts.spreadsheetbench import task_context
            return task_context(task)
    return {}


def render_observations(prompts: dict, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
    """Render configured observations while preserving raw tool output."""
    rendered = []
    for action, output in zip(message.get("extra", {}).get("actions", []), outputs):
        text = output.get("output", "")
        maximum = prompts.get("max_observation_length", 10000)
        if not text.strip():
            template = prompts["next_step_no_output_template"]
        elif len(text) > maximum and not output.get("extra", {}).get("observation_artifact"):
            template = prompts["next_step_truncated_observation_template"]
        elif output.get("returncode") not in (None, 0) and "next_step_error_template" in prompts:
            template = prompts["next_step_error_template"]
        else:
            template = prompts["next_step_template"]
        content = Template(template, undefined=StrictUndefined).render(observation=text, returncode=output.get("returncode"),
            max_observation_length=maximum, elided_chars=max(0, len(text) - maximum), **(template_vars or {}))
        rendered.append({"role": "tool", "tool_call_id": action["tool_call_id"], "content": content,
            "extra": {"raw_output": text, "returncode": output.get("returncode"),
                      "exception_info": output.get("exception_info", ""), "timestamp": time.time(),
                      **output.get("extra", {})}})
    return rendered
