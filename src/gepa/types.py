"""Serializable GEPA records and injected execution boundaries."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Protocol

SLOT_NAMES = ("system_role", "task_framing", "tool_error_recovery", "format_recovery", "turn_state_reminder")
TOOL_SLOT_PREFIX = "tool_desc:"
DEFAULT_FORBIDDEN_MARKERS = (
    "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    "<compressed_history>",
    "</compressed_history>",
    "</observation>",
    "<state_reminder>",
    "</state_reminder>",
)


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def tool_slot_name(tool_name: str) -> str:
    if not isinstance(tool_name, str) or not tool_name or tool_name != tool_name.strip():
        raise ValueError(f"Invalid tool name for GEPA tool slot: {tool_name!r}")
    return f"{TOOL_SLOT_PREFIX}{tool_name}"


def is_tool_slot(slot_name: str) -> bool:
    return isinstance(slot_name, str) and slot_name.startswith(TOOL_SLOT_PREFIX) and len(slot_name) > len(TOOL_SLOT_PREFIX)


def parse_tool_slot(slot_name: str) -> str | None:
    return slot_name[len(TOOL_SLOT_PREFIX):] if is_tool_slot(slot_name) else None


@dataclass(frozen=True)
class SlotSpec:
    name: str
    max_chars: int
    allow_empty: bool = False
    forbidden_markers: tuple = DEFAULT_FORBIDDEN_MARKERS
    editable: bool = True
    context: Mapping[str, object] | None = None


SLOT_MAX_CHARS = {
    "system_role": 1200,
    "task_framing": 3600,
    "tool_error_recovery": 1200,
    "format_recovery": 1200,
    "turn_state_reminder": 1200,
}
SPECS = tuple(SlotSpec(name, SLOT_MAX_CHARS[name]) for name in SLOT_NAMES)


@dataclass(frozen=True)
class Candidate:
    id: str
    slots: Mapping[str, str]
    parent_ids: tuple = ()
    origin: str = "seed"
    updated_slots: tuple = ()
    generation: int = 0

    def __post_init__(self):
        object.__setattr__(self, "updated_slots", tuple(self.updated_slots))
        object.__setattr__(self, "parent_ids", tuple(self.parent_ids))
        object.__setattr__(self, "slots", MappingProxyType(dict(self.slots)))

    @property
    def sha256(self):
        return digest(dict(self.slots))

    def record(self):
        return dict(vars(self), slots=dict(self.slots), sha256=self.sha256)

    @classmethod
    def load(cls, record):
        data = dict(record)
        expected = data.pop("sha256", None)
        candidate = cls(**data)
        if expected and expected != candidate.sha256:
            raise ValueError("Candidate contents do not match its recorded digest")
        return candidate


@dataclass(frozen=True)
class EvalScore:
    task_id: str
    status: str
    reward: float | None
    modification_accuracy: float | None = None
    regression_accuracy: float | None = None
    steps: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    wall_seconds: float | None = None
    cost: float | None = None
    exposed_slots: tuple = ()
    attempt_count: int = 1
    truncated: bool | None = None
    compacted: bool | None = None
    exposure_measured: bool = True

    delivery: str = "unknown"
    exit_status: str = ""
    diagnostics: tuple = ()
    model_responded: bool = False

    reward_only: bool = False
    target_style_preservation: float | None = None
    outcome_category: str = ""
    post_submission_repair: dict | None = None

    @property
    def continuous_tiebreaker(self):
        if self.modification_accuracy is None or self.regression_accuracy is None:
            return None
        return (self.modification_accuracy + self.regression_accuracy) / 2

    @property
    def search_key(self):
        if self.status == "completed" and self.reward is not None and self.reward_only:
            return (self.reward,)
        if self.status != "completed" or self.reward is None or self.continuous_tiebreaker is None:
            return None
        return self.reward, self.continuous_tiebreaker


@dataclass(frozen=True)
class TaskRollout:
    score: EvalScore
    category: str = ""
    instruction: str = ""
    actions: tuple = ()
    errors: tuple = ()
    exit_status: str = ""
    diagnostics: tuple = ()


class ChatClient(Protocol):
    def __call__(self, prompt: str) -> str: ...


class ClientFactory(Protocol):
    def __call__(self) -> ChatClient: ...


class Evaluator(Protocol):
    def evaluate(self, candidate, task_ids, *, stage, seed) -> list[TaskRollout]: ...
