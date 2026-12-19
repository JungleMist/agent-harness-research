"""Harness-neutral tool catalog normalization, filtering, and copy-on-write injection."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

from gepa.types import SlotSpec, parse_tool_slot, tool_slot_name


def compute_tools_sha256(tools: Sequence[dict[str, Any]]) -> str:
    payload = json.dumps(list(tools), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(payload.encode()).hexdigest()


def normalize_tool_catalog(raw_tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract canonical {name, description, parameters} entries from OpenAI tool schemas."""
    catalog: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_tools):
        if not isinstance(item, Mapping):
            raise ValueError(f"Tool schema at index {index} must be a mapping")
        fn = item.get("function") if item.get("type") == "function" or "function" in item else item
        if not isinstance(fn, Mapping):
            raise ValueError(f"Tool schema at index {index} must contain a function mapping")
        name = fn.get("name")
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError(f"Tool schema at index {index} has invalid function.name: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate tool name in catalog: {name!r}")
        seen.add(name)
        raw_desc = fn.get("description")
        if raw_desc is None:
            description = ""
        elif isinstance(raw_desc, str):
            description = raw_desc
        else:
            raise ValueError(f"Tool {name!r} description must be a string or null")
        raw_params = fn.get("parameters")
        if raw_params is None:
            parameters: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
        elif isinstance(raw_params, Mapping):
            parameters = deepcopy(dict(raw_params))
        else:
            raise ValueError(f"Tool {name!r} parameters must be a mapping or null")
        catalog.append({"name": name, "description": description, "parameters": parameters})
    return catalog


def catalog_to_openai_tools(catalog: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct OpenAI function-calling tool schemas from normalized catalog entries."""
    tools: list[dict[str, Any]] = []
    for entry in catalog:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": entry["name"],
                    "description": entry.get("description", ""),
                    "parameters": deepcopy(entry.get("parameters") or {"type": "object", "properties": {}, "required": []}),
                },
            }
        )
    return tools


def summarize_tool_parameters(parameters: Mapping[str, Any] | None, *, max_param_desc: int = 160) -> dict[str, dict[str, Any]]:
    """Return a compact read-only parameter summary for Reflector tool_context."""
    if not isinstance(parameters, Mapping):
        return {}
    props = parameters.get("properties")
    if not isinstance(props, Mapping):
        return {}
    required = set(parameters.get("required") or ())
    summary: dict[str, dict[str, Any]] = {}
    for arg_name, spec in props.items():
        if not isinstance(spec, Mapping):
            continue
        item: dict[str, Any] = {
            "type": spec.get("type", "any"),
            "required": arg_name in required,
        }
        desc = spec.get("description")
        if isinstance(desc, str) and desc:
            if len(desc) > max_param_desc:
                desc = desc[: max_param_desc - 3].rstrip() + "..."
            item["description"] = desc
        if "enum" in spec and isinstance(spec["enum"], (list, tuple)):
            item["enum"] = list(spec["enum"])
        summary[str(arg_name)] = item
    return summary


def filter_tool_catalog(
    catalog: Sequence[Mapping[str, Any]],
    *,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Filter normalized catalog entries; fail fast if any explicit include entry is missing."""
    exclude_set = set(exclude)
    if include is not None:
        include_set = set(include)
        overlap = sorted(include_set & exclude_set)
        if overlap:
            raise ValueError(f"tool_descriptions.include and exclude overlap: {overlap}")
        available = {entry["name"] for entry in catalog}
        missing = sorted(include_set - available)
        if missing:
            raise ValueError(
                f"tool_descriptions.include names missing from discovered catalog: {missing} "
                f"(available: {sorted(available)})"
            )
        selected = [dict(entry) for entry in catalog if entry["name"] in include_set]
    else:
        selected = [dict(entry) for entry in catalog if entry["name"] not in exclude_set]
    if not selected:
        raise ValueError("tool_descriptions filter produced an empty tool set")
    return selected


def build_tool_slot_specs(
    catalog: Sequence[Mapping[str, Any]],
    tool_cfg: Any,
) -> tuple[list[SlotSpec], dict[str, str]]:
    """Build per-tool SlotSpecs and C0 seed texts from a filtered catalog and ToolDescriptionsConfig."""
    specs: list[SlotSpec] = []
    seeds: dict[str, str] = {}
    for entry in catalog:
        name = entry["name"]
        slot_name = tool_slot_name(name)
        base_desc = entry.get("description", "")
        configured_cap = tool_cfg.slot_max_chars.get(name, tool_cfg.default_max_chars)
        if tool_cfg.mode == "append":
            seed = tool_cfg.seeds.get(name, "")
            allow_empty = True
            max_chars = configured_cap
        elif tool_cfg.mode == "replace":
            seed = tool_cfg.seeds.get(name, base_desc)
            if not isinstance(seed, str) or not seed.strip():
                raise ValueError(f"tool_descriptions replace mode requires non-empty seed for {name!r}")
            allow_empty = False
            max_chars = max(configured_cap, len(seed) + tool_cfg.replace_headroom_chars)
        else:
            raise ValueError(f"Unsupported tool_descriptions.mode: {tool_cfg.mode!r}")
        if len(seed) > max_chars:
            raise ValueError(f"Seed text for tool {name!r} exceeds max_chars ({len(seed)} > {max_chars})")
        context = {
            "tool_name": name,
            "mode": tool_cfg.mode,
            "max_chars": max_chars,
            "base_description_chars": len(base_desc),
            "parameters": summarize_tool_parameters(entry.get("parameters")),
        }
        if tool_cfg.mode == "append":
            preview = base_desc[:397].rstrip() + "..." if len(base_desc) > 400 else base_desc
            context["base_description_preview"] = preview
        specs.append(
            SlotSpec(
                name=slot_name,
                max_chars=max_chars,
                allow_empty=allow_empty,
                editable=True,
                context=context,
            )
        )
        seeds[slot_name] = seed
    return specs, seeds


def apply_tool_descriptions(
    tools: Sequence[dict[str, Any]],
    *,
    tool_slots: Mapping[str, str],
    mode: str,
    aliases: Mapping[str, str] | None = None,
    separator: str = "\n\n",
) -> tuple[list[dict[str, Any]], str, dict[str, dict[str, Any]]]:
    """Apply tool_desc:* slots to OpenAI tool schemas using copy-on-write and compute exposures."""
    if mode not in ("append", "replace"):
        raise ValueError(f"Unsupported tool_descriptions.mode: {mode!r}")
    by_exact: dict[str, tuple[str, str]] = {}
    for slot_name, text in tool_slots.items():
        tool_name = parse_tool_slot(slot_name)
        if tool_name is None:
            raise ValueError(f"Expected tool_desc:* slot name, got {slot_name!r}")
        by_exact[tool_name] = (slot_name, text)

    by_alias: dict[str, tuple[str, str]] = {}
    for source_tool, target_runtime in (aliases or {}).items():
        slot_name = tool_slot_name(source_tool)
        if slot_name not in tool_slots:
            continue
        if target_runtime in by_alias:
            raise ValueError(f"Multiple tool_desc aliases target runtime tool {target_runtime!r}")
        if target_runtime in by_exact and by_exact[target_runtime][0] != slot_name:
            raise ValueError(
                f"Both exact slot {by_exact[target_runtime][0]!r} and alias {slot_name!r} "
                f"target runtime tool {target_runtime!r}"
            )
        by_alias[target_runtime] = (slot_name, tool_slots[slot_name])

    effective_tools: list[dict[str, Any]] = []
    matched_slots: dict[str, list[str]] = {slot_name: [] for slot_name in tool_slots}

    for tool in tools:
        fn = tool.get("function") if isinstance(tool, Mapping) else None
        runtime_name = fn.get("name") if isinstance(fn, Mapping) else None
        match = None
        if isinstance(runtime_name, str):
            match = by_exact.get(runtime_name) or by_alias.get(runtime_name)
        if match is None:
            effective_tools.append(tool)
            continue
        slot_name, slot_text = match
        matched_slots[slot_name].append(runtime_name)
        if mode == "append" and slot_text == "":
            effective_tools.append(tool)
            continue
        orig_desc = fn.get("description") or ""
        if mode == "append":
            new_desc = f"{orig_desc}{separator}{slot_text}" if orig_desc else slot_text
        else:
            new_desc = slot_text
        new_fn = dict(fn)
        new_fn["description"] = new_desc
        new_tool = dict(tool)
        new_tool["function"] = new_fn
        effective_tools.append(new_tool)

    tools_sha256 = compute_tools_sha256(effective_tools)
    exposures: dict[str, dict[str, Any]] = {}
    for slot_name, slot_text in tool_slots.items():
        matched_names = matched_slots[slot_name]
        if matched_names:
            exposures[slot_name] = {
                "exposed": True,
                "roles": ["tool_schema"],
                "tool_names": matched_names,
                "surviving_chars": len(slot_text),
                "surviving_ratio": 1.0,
            }
        else:
            exposures[slot_name] = {
                "exposed": False,
                "roles": [],
                "tool_names": [],
                "surviving_chars": 0,
                "surviving_ratio": 0.0,
            }
    return effective_tools, tools_sha256, exposures
