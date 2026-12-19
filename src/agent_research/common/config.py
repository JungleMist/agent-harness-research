"""Compose independent agent, model and prompt YAML profiles without run locks."""
from copy import deepcopy
import hashlib
from pathlib import Path

import yaml
from agent_research.agents.registry import DEFAULT_HARNESS, EXTENSIONS, HARNESSES
from agent_research.common.paths import ROOT
from agent_research.common.llm import resolve_sampling_config
from agent_research.prompts import (
    TEMPLATE_FIELDS,
    apply_prompts,
    load_prompt_gepa_slots,
    load_prompt_skillopt_skill,
    load_prompts,
    validate_prompts,
)

DEFAULT_AGENT_CONFIG = ROOT / "configs/agents/mini_swe.yaml"
DEFAULT_HARBOR_AGENT_CONFIG = ROOT / "configs/agents/mini_swe_harbor.yaml"
DEFAULT_MODEL_CONFIG = ROOT / "configs/models/local_qwen38-27b.yaml"
DEFAULT_PROMPT_CONFIG = ROOT / "configs/prompts/mini_swe_plain.yaml"
AGENT_KEYS = {"agent", "environment", "model", "harness", "extensions", "prompts", "prompt_config"}
LEGACY_SPREADSHEET = "spreadsheetbench_swe"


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
    translate that bundle to the default harness and the selected independent extensions.
    """
    harness = deepcopy(data.get("harness") or {"name": DEFAULT_HARNESS})
    extensions = deepcopy(data.get("extensions"))
    if not isinstance(harness, dict):
        raise ValueError("harness must be a mapping with a name")
    if harness.get("name") == LEGACY_SPREADSHEET and extensions is None:
        extensions = [harness]
        harness = {"name": DEFAULT_HARNESS}
    if harness.get("name") not in HARNESSES:
        raise ValueError(f"Unknown harness {harness.get('name')!r}; registered: {', '.join(sorted(HARNESSES))}")
    extensions = extensions or []
    if not isinstance(extensions, list) or not all(isinstance(item, dict) for item in extensions):
        raise ValueError("extensions must be a list of mappings with a name")
    normalized = []
    for item in extensions:
        if item.get("name") != LEGACY_SPREADSHEET:
            normalized.append(item)
            continue
        options = dict(item)
        options.pop("name")
        tools = options.pop("tools", "spreadsheet")
        timeouts = options.pop("max_consecutive_execution_timeouts", 3)
        if tools not in ("spreadsheet", "bash_only") or type(timeouts) is not int or timeouts != 3:
            raise ValueError("Invalid legacy SpreadsheetBench extension settings")
        normalized.append({"name": "context_management", **options})
        if tools == "spreadsheet":
            normalized.append({"name": "ssb-tools"})
    extensions = normalized
    names = [item.get("name") for item in extensions]
    for name in names:
        if name not in EXTENSIONS:
            raise ValueError(f"Unknown extension {name!r}; registered: {', '.join(sorted(EXTENSIONS))}")
    if len(set(names)) != len(names):
        raise ValueError("Each extension may be selected only once")
    return harness, extensions


def legacy_prompt_defaults(data: dict) -> tuple[Path | None, dict]:
    """Prompt defaults implied by a legacy SpreadsheetBench bundle, translated with it.

    Returns the default prompt profile and prompts to fill when absent; (None, {}) otherwise.
    """
    items = [data.get("harness") or {}, *(data.get("extensions") or [])]
    legacy = next((item for item in items if isinstance(item, dict) and item.get("name") == LEGACY_SPREADSHEET), None)
    if legacy is None:
        return None, {}
    name = "mini_swe" if legacy.get("tools") == "bash_only" else LEGACY_SPREADSHEET
    summary = load_prompts(ROOT / f"configs/prompts/{LEGACY_SPREADSHEET}.yaml")["summary_instruction"]
    return ROOT / f"configs/prompts/{name}.yaml", {"summary_instruction": summary}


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
    if not all(isinstance(data[key], dict) for key in data if key not in {"extensions", "prompt_config"}):
        raise ValueError("agent, environment and model must be mappings")
    config = {key: value for key, value in deepcopy(data).items() if key not in {"environment", "prompt_config"}}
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
    gepa_ext = next((item for item in config["extensions"] if item["name"] == "gepa_context"), None)
    skillopt_ext = next((item for item in config["extensions"] if item["name"] == "skillopt_context"), None)
    if gepa_ext is not None and skillopt_ext is not None:
        raise ValueError("gepa_context and skillopt_context cannot be enabled together")

    active_opt = None
    if gepa_ext is not None:
        from agent_research.optimizations.gepa_context.manifest import (
            load_seed_slots,
            preset_for_prompt_path,
            seed_prompt_path,
        )

        active_opt = ("gepa_context", gepa_ext, "slots", seed_prompt_path, preset_for_prompt_path, load_seed_slots)
    elif skillopt_ext is not None:
        from agent_research.optimizations.skillopt_context.manifest import (
            load_seed_skill,
            preset_for_prompt_path,
            seed_prompt_path,
        )

        active_opt = (
            "skillopt_context",
            skillopt_ext,
            "skill_markdown",
            seed_prompt_path,
            preset_for_prompt_path,
            load_seed_skill,
        )

    preset = active_opt[1].get("seed_preset") if active_opt else None
    preset_path = active_opt[3](preset) if (active_opt and preset is not None) else None
    configured_prompt = data.get("prompt_config")
    if configured_prompt is not None and (not isinstance(configured_prompt, str) or not configured_prompt.strip()):
        raise ValueError("agent config prompt_config must name a prompt YAML")
    if configured_prompt is not None and preset_path is not None:
        configured_resolved = (agent_path.parent / Path(configured_prompt).expanduser()).resolve()
        # A template-only profile (e.g. CodeBuddy) supplies no competing seed.
        if (configured_resolved != preset_path and active_opt[4](configured_resolved) != "weak"
                and {"gepa_slots", "skillopt_skill"} & _mapping(configured_resolved).keys()):
            raise ValueError(
                f"agent config prompt_config ({configured_prompt}) conflicts with {active_opt[0]}.seed_preset ({preset!r})"
            )
    legacy_prompt, legacy_fill = legacy_prompt_defaults(data)
    inline = data.get("prompts") or {field: data["agent"][field] for field in TEMPLATE_FIELDS if field in data["agent"]}
    if prompt_config is not None or not TEMPLATE_FIELDS <= set(inline):
        default_prompt = legacy_prompt or DEFAULT_PROMPT_CONFIG
        if configured_prompt is not None:
            default_prompt = agent_path.parent / Path(configured_prompt).expanduser()
        if prompt_config is None and preset_path is not None and (
            configured_prompt is None or active_opt[4](default_prompt) == "weak"
        ):
            default_prompt = preset_path
        prompt_path = Path(prompt_config or default_prompt).expanduser().resolve()
        prompts = load_prompts(prompt_path)
        prompt_slots = load_prompt_gepa_slots(prompt_path)
        prompt_skill = load_prompt_skillopt_skill(prompt_path)
        if prompt_slots is not None:
            if gepa_ext is None:
                raise ValueError("prompt config gepa_slots requires the gepa_context extension")
            detected_preset = active_opt[4](prompt_path)
            if prompt_config is not None or gepa_ext.get("slots") is None:
                existing_tool_slots = {
                    k: v for k, v in (gepa_ext.get("slots") or {}).items() if k.startswith("tool_desc:")
                }
                gepa_ext["slots"] = {**existing_tool_slots, **prompt_slots}
                if prompt_config is not None:
                    if detected_preset is not None:
                        gepa_ext["seed_preset"] = detected_preset
                    else:
                        gepa_ext.pop("seed_preset", None)
                elif gepa_ext.get("seed_preset") is None and detected_preset is not None:
                    gepa_ext["seed_preset"] = detected_preset
        if prompt_skill is not None:
            if skillopt_ext is None:
                raise ValueError("prompt config skillopt_skill requires the skillopt_context extension")
            detected_preset = active_opt[4](prompt_path)
            if prompt_config is not None or skillopt_ext.get("skill_markdown") is None:
                skillopt_ext["skill_markdown"] = prompt_skill
                if prompt_config is not None:
                    if detected_preset is not None:
                        skillopt_ext["seed_preset"] = detected_preset
                    else:
                        skillopt_ext.pop("seed_preset", None)
                elif skillopt_ext.get("seed_preset") is None and detected_preset is not None:
                    skillopt_ext["seed_preset"] = detected_preset
        if prompt_config is None:
            prompts |= inline
        sources["prompts"] = _source(prompt_path)
    else:
        prompts = inline
        sources["prompts"] = _source(agent_path, inline=True)
    if active_opt is not None and active_opt[1].get(active_opt[2]) is None:
        active_opt[1][active_opt[2]] = active_opt[5](active_opt[1].get("seed_preset") or "weak")
    prompts = legacy_fill | prompts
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
