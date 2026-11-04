"""Prompt engineering independent of model transport and agent execution budgets.

Templates are composed here and rendered by the unmodified upstream agent,
which supplies task/environment/model variables at runtime.
"""
from copy import deepcopy
from pathlib import Path

import yaml
from jinja2 import Environment, TemplateSyntaxError

TEMPLATE_FIELDS = {"system_template", "instance_template"}
OPTIONAL_FIELDS = {"next_step_template", "next_step_no_output_template",
                   "next_step_truncated_observation_template", "command_cancelled_timeout_template",
                   "max_observation_length", "summary_instruction", "format_error_template"}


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
    return deepcopy(prompts)


def load_prompts(path: str | Path) -> dict:
    path = Path(path).expanduser()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or set(data) != {"prompts"}:
        raise ValueError(f"{path}: prompt config requires a prompts mapping")
    return validate_prompts(data["prompts"])


def apply_prompts(agent: dict, prompts: dict) -> dict:
    """Return fresh options; selecting prompts replaces both upstream templates."""
    validated = validate_prompts(prompts)
    return deepcopy(agent) | {field: validated[field] for field in TEMPLATE_FIELDS}
