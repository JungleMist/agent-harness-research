"""Compose independent agent, model and prompt YAML profiles without run locks."""
from copy import deepcopy
import hashlib
from pathlib import Path

import yaml
from agent_research.agents.registry import DEFAULT_HARNESS, EXTENSIONS, HARNESSES, extension_manifest
from agent_research.common.paths import ROOT
from agent_research.common.llm import resolve_sampling_config
from agent_research.prompts import TEMPLATE_FIELDS, apply_prompts, load_prompts, validate_prompts

DEFAULT_AGENT_CONFIG = ROOT / "configs/agents/mini_swe.yaml"
DEFAULT_HARBOR_AGENT_CONFIG = ROOT / "configs/agents/mini_swe_harbor.yaml"
DEFAULT_MODEL_CONFIG = ROOT / "configs/models/local_qwen38-27b.yaml"
DEFAULT_PROMPT_CONFIG = ROOT / "configs/prompts/mini_swe_plain.yaml"
AGENT_KEYS = {"agent", "environment", "model", "harness", "extensions", "prompts"}


def _mapping(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: config must be a YAML mapping")
    return data


def _source(path: Path, *, inline=False) -> dict:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "inline": inline}


def normalize_composition(data: dict) -> tuple[dict, list]:
    """One agent YAML = one harness + ordered extensions.

    Legacy profiles and snapshots named the SpreadsheetBench extension as `harness.name`;
    they are read as the default harness plus that extension. No harness means the default.
    """
    harness = deepcopy(data.get("harness") or {"name": DEFAULT_HARNESS})
    extensions = deepcopy(data.get("extensions"))
    if not isinstance(harness, dict):
        raise ValueError("harness must be a mapping with a name")
    if harness.get("name") in EXTENSIONS and harness.get("name") not in HARNESSES and extensions is None:
        extensions = [harness]
        harness = {"name": DEFAULT_HARNESS}
    if harness.get("name") not in HARNESSES:
        raise ValueError(f"Unknown harness {harness.get('name')!r}; registered: {', '.join(sorted(HARNESSES))}")
    extensions = extensions or []
    if not isinstance(extensions, list) or not all(isinstance(item, dict) for item in extensions):
        raise ValueError("extensions must be a list of mappings with a name")
    names = [item.get("name") for item in extensions]
    for name in names:
        if name not in EXTENSIONS:
            raise ValueError(f"Unknown extension {name!r}; registered: {', '.join(sorted(EXTENSIONS))}")
    if len(set(names)) != len(names):
        raise ValueError("Each extension may be selected only once")
    return harness, extensions


def normalize_command_timeout(data: dict) -> dict:
    """Command timeout is an agent budget: agent.command_timeout_seconds.

    Legacy profiles and snapshots set environment.timeout; it is read as the same value.
    Harbor environment settings belong in configs/environments/, never in agent YAML.
    """
    agent = deepcopy(data["agent"])
    legacy = data.get("environment") or {}
    extra = sorted(set(legacy) - {"timeout"})
    if extra:
        raise ValueError(f"agent config environment accepts only legacy timeout, not {', '.join(extra)}; "
                         "Harbor environment settings belong in configs/environments/")
    if "timeout" in legacy:
        if "command_timeout_seconds" in agent and agent["command_timeout_seconds"] != legacy["timeout"]:
            raise ValueError("agent.command_timeout_seconds conflicts with legacy environment.timeout")
        agent["command_timeout_seconds"] = legacy["timeout"]
    value = agent.get("command_timeout_seconds")
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError("agent.command_timeout_seconds must be a positive integer")
    return agent


def command_timeout(config: dict, default: int) -> int:
    return config["agent"].get("command_timeout_seconds") or default


def extension_options(config: dict, name: str) -> dict | None:
    return next((deepcopy(item) for item in config.get("extensions", []) if item["name"] == name), None)


def compose_config(agent_config=None, model_config=None, prompt_config=None) -> tuple[dict, dict]:
    """Explicit profiles win; old combined configs remain readable as run snapshots.

    Canonical agent YAML contains agent (loop budgets and command timeout) plus
    harness/extensions; model YAML
    contains model; prompt YAML contains prompts. Inline model/templates are a compatibility
    path. Hashes record the chosen inputs; they never enforce or freeze a protocol.
    """
    agent_path = Path(agent_config or DEFAULT_AGENT_CONFIG).expanduser().resolve()
    data = _mapping(agent_path)
    if "agent" not in data or set(data) - AGENT_KEYS:
        raise ValueError("agent config requires agent and optional harness/extensions/legacy environment/model mappings")
    if not all(isinstance(data[key], dict) for key in data if key != "extensions"):
        raise ValueError("agent, environment and model must be mappings")
    config = {key: value for key, value in deepcopy(data).items() if key != "environment"}
    config["agent"] = normalize_command_timeout(data)
    config["harness"], config["extensions"] = normalize_composition(data)
    sources = {"agent": _source(agent_path)}
    if model_config is not None or "model" not in data:
        model_path = Path(model_config or DEFAULT_MODEL_CONFIG).expanduser().resolve()
        model_data = _mapping(model_path)
        if set(model_data) != {"model"} or not isinstance(model_data["model"], dict):
            raise ValueError(f"{model_path}: model config requires only a model mapping")
        config["model"] = model_data["model"]
        sources["model"] = _source(model_path)
    else:
        sources["model"] = _source(agent_path, inline=True)
    config["model"].update(resolve_sampling_config(config["model"]))
    inline = data.get("prompts") or {field: data["agent"][field] for field in TEMPLATE_FIELDS if field in data["agent"]}
    if prompt_config is not None or not TEMPLATE_FIELDS <= set(inline):
        default_prompt = DEFAULT_PROMPT_CONFIG
        for item in config["extensions"]:
            chooser = extension_manifest(item["name"]).default_prompt
            if chooser is not None and chooser(item):
                default_prompt = ROOT / chooser(item)
        prompt_path = Path(prompt_config or default_prompt).expanduser().resolve()
        prompts = load_prompts(prompt_path)
        if prompt_config is None:
            prompts |= inline
        sources["prompts"] = _source(prompt_path)
    else:
        prompts = inline
        sources["prompts"] = _source(agent_path, inline=True)
    config["agent"] = apply_prompts(config["agent"], prompts)
    if set(prompts) - TEMPLATE_FIELDS:
        config["prompts"] = validate_prompts(prompts)
    from agent_research.common.composition import check_composition
    check_composition(config)
    return config, sources


def add_config_arguments(parser, *, default_agent_config=None, agent_help=None) -> None:
    parser.add_argument("--agent-config", type=Path, default=default_agent_config,
                        help=agent_help or f"Agent YAML: harness, extensions, budgets (default: {default_agent_config or DEFAULT_AGENT_CONFIG})")
    parser.add_argument("--model-config", type=Path, help="Model/endpoint/request YAML (default: configs/models/local_qwen38-27b.yaml)")
    parser.add_argument("--prompt-config", type=Path, help="Prompt templates YAML (default: selected by agent profile)")
