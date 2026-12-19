from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_research.common.paths import ROOT
from agent_research.optimizations.base import ModuleManifest
from agent_research.prompts import load_prompt_gepa_slots
from gepa.types import SLOT_NAMES, SPECS, SlotSpec, is_tool_slot, parse_tool_slot, tool_slot_name
from gepa.validation import validate

SEED = {
    "system_role": "You edit spreadsheets. Call one tool at a time.",
    "task_framing": "Inspect the input and save the requested workbook.",
    "tool_error_recovery": "Check the command and narrow the next operation.",
    "format_recovery": "Issue one valid function call with the required arguments.",
    "turn_state_reminder": "Check the intended cells and preserve unrelated content.",
}

SeedPreset = Literal["weak", "standard", "strong"]
SEED_PROMPT_PATHS: dict[str, str] = {
    "weak": "configs/prompts/gepa_swe.yaml",
    "standard": "configs/prompts/gepa_swe_standard.yaml",
    "strong": "configs/prompts/gepa_swe_strong.yaml",
}
# SpreadsheetBench v1 submits solve.py; keep the same preset strength levels with script wording.
V1_SEED_PROMPT_PATHS: dict[str, str] = {
    "weak": "configs/prompts/gepa_swe_v1_weak.yaml",
    "standard": "configs/prompts/gepa_swe_v1_standard.yaml",
    "strong": "configs/prompts/gepa_swe_v1_strong.yaml",
}


def seed_prompt_path(preset: str) -> Path:
    if preset not in SEED_PROMPT_PATHS:
        raise ValueError(f"Unknown GEPA seed_preset {preset!r}; expected one of {sorted(SEED_PROMPT_PATHS)}")
    return (ROOT / SEED_PROMPT_PATHS[preset]).resolve()


def preset_for_prompt_path(path: str | Path) -> str | None:
    resolved = Path(path).expanduser().resolve()
    for paths in (SEED_PROMPT_PATHS, V1_SEED_PROMPT_PATHS):
        for name, relative in paths.items():
            if resolved == (ROOT / relative).resolve():
                return name
    return None


def load_seed_slots(preset: str = "weak") -> dict[str, str]:
    path = seed_prompt_path(preset)
    slots = load_prompt_gepa_slots(path)
    if slots is None:
        raise ValueError(f"{path}: missing gepa_slots")
    return slots


class ToolDescriptionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    mode: Literal["append", "replace"] = "append"
    include: list[str] | None = None
    exclude: list[str] = Field(default_factory=list)
    aliases: dict[str, str] = Field(default_factory=dict)
    default_max_chars: int = 1200
    replace_headroom_chars: int = 600
    slot_max_chars: dict[str, int] = Field(default_factory=dict)
    seeds: dict[str, str] = Field(default_factory=dict)
    separator: str = "\n\n"
    catalog_path: str | None = None

    @model_validator(mode="after")
    def check(self):
        if self.default_max_chars <= 0:
            raise ValueError("tool_descriptions.default_max_chars must be positive")
        if self.replace_headroom_chars < 0:
            raise ValueError("tool_descriptions.replace_headroom_chars must be nonnegative")
        for tool_name in self.exclude:
            tool_slot_name(tool_name)
        if self.include is not None:
            for tool_name in self.include:
                tool_slot_name(tool_name)
            overlap = sorted(set(self.include) & set(self.exclude))
            if overlap:
                raise ValueError(f"tool_descriptions.include and exclude overlap: {overlap}")
        seen_targets: set[str] = set()
        for src, dst in self.aliases.items():
            tool_slot_name(src)
            tool_slot_name(dst)
            if dst in seen_targets:
                raise ValueError(f"tool_descriptions.aliases has duplicate target {dst!r}")
            seen_targets.add(dst)
        for tool_name, cap in self.slot_max_chars.items():
            tool_slot_name(tool_name)
            if cap <= 0:
                raise ValueError(f"tool_descriptions.slot_max_chars[{tool_name!r}] must be positive")
        for tool_name, seed in self.seeds.items():
            tool_slot_name(tool_name)
            if self.mode == "replace" and not seed.strip():
                raise ValueError(f"tool_descriptions.seeds[{tool_name!r}] cannot be blank in replace mode")
        return self


class GepaContextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Literal["gepa_context"] = "gepa_context"
    trigger: Literal["after_first_view_xlsx", "after_first_bash", "disabled"] = "after_first_view_xlsx"
    seed_preset: SeedPreset | None = None
    optimize_context_slots: bool = True
    tool_descriptions: ToolDescriptionsConfig | None = None
    slots: dict[str, str] | None = None
    slot_max_chars: dict[str, int] = Field(default_factory=lambda: {s.name: s.max_chars for s in SPECS})

    @property
    def tool_descriptions_enabled(self) -> bool:
        return bool(self.tool_descriptions and self.tool_descriptions.enabled)

    def context_slots(self) -> dict[str, str]:
        assert self.slots is not None
        return {k: v for k, v in self.slots.items() if not is_tool_slot(k)}

    def tool_slots(self) -> dict[str, str]:
        assert self.slots is not None
        return {k: v for k, v in self.slots.items() if is_tool_slot(k)}

    def _tool_slot_spec(self, slot_name: str, *, context=None, base_desc: str = "") -> SlotSpec:
        cfg = self.tool_descriptions
        assert cfg is not None
        tool_name = parse_tool_slot(slot_name)
        assert tool_name is not None
        configured = cfg.slot_max_chars.get(tool_name, cfg.default_max_chars)
        if cfg.mode == "replace":
            seed = cfg.seeds.get(tool_name, base_desc)
            max_chars = max(configured, len(seed) + cfg.replace_headroom_chars)
        else:
            max_chars = configured
        return SlotSpec(
            name=slot_name,
            max_chars=max_chars,
            allow_empty=(cfg.mode == "append"),
            editable=True,
            context=context,
        )

    def build_slot_specs(self, catalog=None) -> list[SlotSpec]:
        context_specs = [
            SlotSpec(k, self.slot_max_chars[k], editable=self.optimize_context_slots) for k in SLOT_NAMES
        ]
        if not self.tool_descriptions_enabled:
            return context_specs
        assert self.tool_descriptions is not None
        if catalog is not None:
            from .tools import build_tool_slot_specs

            tool_specs, _ = build_tool_slot_specs(catalog, self.tool_descriptions)
            return context_specs + tool_specs
        tool_specs = [self._tool_slot_spec(slot_name) for slot_name in sorted(self.tool_slots())]
        return context_specs + tool_specs

    @model_validator(mode="after")
    def check(self):
        if self.slots is None:
            self.slots = load_seed_slots(self.seed_preset or "weak")
        if not self.optimize_context_slots and not self.tool_descriptions_enabled:
            raise ValueError("gepa_context requires optimize_context_slots or enabled tool_descriptions")
        if set(self.slot_max_chars) != set(SEED):
            raise ValueError("Invalid slot_max_chars keys")
        context_part = {k: v for k, v in self.slots.items() if not is_tool_slot(k)}
        tool_part = {k: v for k, v in self.slots.items() if is_tool_slot(k)}
        if tool_part and not self.tool_descriptions_enabled:
            raise ValueError("tool_desc:* slots require tool_descriptions.enabled=true")
        ok, reason = validate(context_part, [SlotSpec(k, v) for k, v in self.slot_max_chars.items()])
        if not ok:
            raise ValueError(reason)
        if tool_part:
            tool_specs = [self._tool_slot_spec(k) for k in tool_part]
            ok, reason = validate(tool_part, tool_specs)
            if not ok:
                raise ValueError(reason)
        return self


MANIFEST = ModuleManifest(
    name="gepa_context",
    requires=frozenset({"context.prepare", "observation.format", "parser.actions", "transport.request"}),
    layer="semantic",
    validate_options=GepaContextConfig.model_validate,
    sources=tuple(
        "src/agent_research/optimizations/gepa_context/" + p
        for p in ("manifest.py", "injection.py", "tools.py")
    ),
)
