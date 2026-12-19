from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_research.common.paths import ROOT
from agent_research.optimizations.base import ModuleManifest
from agent_research.prompts import load_prompt_gepa_slots
from gepa.types import SPECS, SlotSpec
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


class GepaContextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Literal["gepa_context"] = "gepa_context"
    trigger: Literal["after_first_view_xlsx", "after_first_bash", "disabled"] = "after_first_view_xlsx"
    seed_preset: SeedPreset | None = None
    slots: dict[str, str] | None = None
    slot_max_chars: dict[str, int] = Field(default_factory=lambda: {s.name: s.max_chars for s in SPECS})

    @model_validator(mode="after")
    def check(self):
        if self.slots is None:
            self.slots = load_seed_slots(self.seed_preset or "weak")
        if set(self.slot_max_chars) != set(SEED):
            raise ValueError("Invalid slot_max_chars keys")
        ok, reason = validate(self.slots, [SlotSpec(k, v) for k, v in self.slot_max_chars.items()])
        if not ok:
            raise ValueError(reason)
        return self


MANIFEST = ModuleManifest(
    name="gepa_context",
    requires=frozenset({"context.prepare", "observation.format", "parser.actions"}),
    layer="semantic",
    validate_options=GepaContextConfig.model_validate,
    sources=tuple(
        "src/agent_research/optimizations/gepa_context/" + p for p in ("manifest.py", "injection.py")
    ),
)
