from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_research.optimizations.base import ModuleManifest
from gepa.types import SPECS, SlotSpec
from gepa.validation import validate

SEED = {
    "system_role": "You edit spreadsheets. Call one tool at a time.",
    "task_framing": "Inspect the input and save the requested workbook.",
    "tool_error_recovery": "Check the command and narrow the next operation.",
    "format_recovery": "Issue one valid function call with the required arguments.",
    "turn_state_reminder": "Check the intended cells and preserve unrelated content.",
}


class GepaContextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Literal["gepa_context"] = "gepa_context"
    trigger: Literal["after_first_view_xlsx", "after_first_bash", "disabled"] = "after_first_view_xlsx"
    slots: dict[str, str] = Field(default_factory=lambda: dict(SEED))
    slot_max_chars: dict[str, int] = Field(default_factory=lambda: {s.name: s.max_chars for s in SPECS})

    @model_validator(mode="after")
    def check(self):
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
