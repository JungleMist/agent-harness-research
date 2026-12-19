"""SkillOpt context extension manifest, schema validation, and seed preset resolution."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_research.common.paths import ROOT
from agent_research.optimizations.base import ModuleManifest
from agent_research.prompts import load_prompt_skillopt_skill
from skillopt.skill import normalize_skill_markdown, validate_skill_markdown
from skillopt.types import DEFAULT_MAX_CHARS, SkillSpec

SeedPreset = Literal["weak", "standard", "strong"]
SEED_PROMPT_PATHS: dict[str, str] = {
    "weak": "configs/prompts/skillopt_swe.yaml",
    "standard": "configs/prompts/skillopt_swe_standard.yaml",
    "strong": "configs/prompts/skillopt_swe_strong.yaml",
}
# SpreadsheetBench v1 submits solve.py; keep the same preset strength levels with script wording.
V1_SEED_PROMPT_PATHS: dict[str, str] = {
    "weak": "configs/prompts/skillopt_swe_v1_weak.yaml",
    "standard": "configs/prompts/skillopt_swe_v1_standard.yaml",
    "strong": "configs/prompts/skillopt_swe_v1_strong.yaml",
}


def seed_prompt_path(preset: str) -> Path:
    if preset not in SEED_PROMPT_PATHS:
        raise ValueError(f"Unknown SkillOpt seed_preset {preset!r}; expected one of {sorted(SEED_PROMPT_PATHS)}")
    return (ROOT / SEED_PROMPT_PATHS[preset]).resolve()


def preset_for_prompt_path(path: str | Path) -> str | None:
    resolved = Path(path).expanduser().resolve()
    for paths in (SEED_PROMPT_PATHS, V1_SEED_PROMPT_PATHS):
        for name, relative in paths.items():
            if resolved == (ROOT / relative).resolve():
                return name
    return None


def load_seed_skill(preset: str = "weak") -> str:
    path = seed_prompt_path(preset)
    skill = load_prompt_skillopt_skill(path)
    if skill is None:
        raise ValueError(f"{path}: missing skillopt_skill")
    return skill


class SkillOptContextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["skillopt_context"] = "skillopt_context"
    placement: Literal["system", "instance"] = "system"
    seed_preset: SeedPreset | None = None
    skill_markdown: str | None = None
    max_chars: int = Field(default=DEFAULT_MAX_CHARS, gt=0)

    @model_validator(mode="after")
    def check(self):
        if self.skill_markdown is None:
            self.skill_markdown = load_seed_skill(self.seed_preset or "weak")
        self.skill_markdown = normalize_skill_markdown(self.skill_markdown)
        ok, reason = validate_skill_markdown(self.skill_markdown, SkillSpec(max_chars=self.max_chars))
        if not ok:
            raise ValueError(reason)
        return self


MANIFEST = ModuleManifest(
    name="skillopt_context",
    requires=frozenset({"context.prepare"}),
    layer="semantic",
    validate_options=SkillOptContextConfig.model_validate,
    sources=tuple(
        "src/agent_research/optimizations/skillopt_context/" + p for p in ("manifest.py", "injection.py")
    ),
)
