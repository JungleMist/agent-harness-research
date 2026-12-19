"""Serializable SkillOpt records, patch primitives, and injected execution protocols."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

DEFAULT_MAX_CHARS = 8400
DEFAULT_MAX_SLOW_CHARS = 1600
DEFAULT_MAX_APPENDIX_CHARS = 1200

SLOW_START = "<!-- SLOW_UPDATE_START -->"
SLOW_END = "<!-- SLOW_UPDATE_END -->"
APPENDIX_START = "<!-- APPENDIX_START -->"
APPENDIX_END = "<!-- APPENDIX_END -->"
PROTECTED_MARKERS = (SLOW_START, SLOW_END, APPENDIX_START, APPENDIX_END)

DEFAULT_FORBIDDEN_MARKERS = (
    "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    "<compressed_history>",
    "</compressed_history>",
    "</observation>",
    "<agent_skill>",
    "</agent_skill>",
)

PATCH_OPS = ("insert_after", "replace", "delete", "append")


def digest(value) -> str:
    """Return canonical SHA-256 hex digest for JSON-serializable objects."""
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class SkillSpec:
    """Capacity and safety boundaries for a trainable skill document."""

    max_chars: int = DEFAULT_MAX_CHARS
    max_slow_chars: int = DEFAULT_MAX_SLOW_CHARS
    max_appendix_chars: int = DEFAULT_MAX_APPENDIX_CHARS
    forbidden_markers: tuple[str, ...] = DEFAULT_FORBIDDEN_MARKERS


@dataclass(frozen=True)
class AtomicPatch:
    """One localized text edit operation against the editable region of a skill document."""

    op: str
    target: str = ""
    content: str = ""
    rationale: str = ""
    source: str = "error"

    def to_dict(self) -> dict[str, str]:
        return {
            "op": self.op,
            "target": self.target,
            "content": self.content,
            "rationale": self.rationale,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict, *, default_source: str = "error") -> AtomicPatch:
        if not isinstance(data, dict):
            raise ValueError("Patch entry must be a JSON object")
        op = str(data.get("op", "")).strip()
        if op not in PATCH_OPS:
            raise ValueError(f"Unsupported patch op {op!r}; expected one of {PATCH_OPS}")
        target = data.get("target", "")
        content = data.get("content", "")
        rationale = data.get("rationale", "")
        source = data.get("source", default_source)
        if not all(isinstance(v, str) for v in (target, content, rationale, source)):
            raise ValueError("Patch fields target, content, rationale, and source must be strings")
        return cls(op=op, target=target, content=content, rationale=rationale, source=source)


@dataclass(frozen=True)
class RejectedEdit:
    """Record of a candidate edit rejected by a validation gate for negative-memory feedback."""

    step_id: str
    epoch: int
    step: int
    candidate_sha256: str
    patches: tuple[dict, ...]
    parent_score: tuple[float, ...]
    candidate_score: tuple[float, ...]
    reason: str

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "epoch": self.epoch,
            "step": self.step,
            "candidate_sha256": self.candidate_sha256,
            "patches": list(self.patches),
            "parent_score": list(self.parent_score),
            "candidate_score": list(self.candidate_score),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> RejectedEdit:
        return cls(
            step_id=str(data["step_id"]),
            epoch=int(data["epoch"]),
            step=int(data["step"]),
            candidate_sha256=str(data["candidate_sha256"]),
            patches=tuple(data.get("patches") or ()),
            parent_score=tuple(float(value) for value in data["parent_score"]),
            candidate_score=tuple(float(value) for value in data["candidate_score"]),
            reason=str(data["reason"]),
        )


@dataclass(frozen=True)
class SkillCandidate:
    """Versioned skill markdown state and lineage metadata."""

    id: str
    markdown: str
    parent_id: str | None = None
    origin: str = "seed"
    epoch: int = 0
    step: int = 0
    applied_patches: tuple[dict, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "applied_patches", tuple(self.applied_patches))

    @property
    def sha256(self) -> str:
        return digest(self.markdown)

    def record(self) -> dict:
        return {
            "id": self.id,
            "markdown": self.markdown,
            "parent_id": self.parent_id,
            "origin": self.origin,
            "epoch": self.epoch,
            "step": self.step,
            "applied_patches": list(self.applied_patches),
            "sha256": self.sha256,
        }

    @classmethod
    def load(cls, record: dict) -> SkillCandidate:
        data = dict(record)
        expected = data.pop("sha256", None)
        candidate = cls(**data)
        if expected and expected != candidate.sha256:
            raise ValueError("SkillCandidate contents do not match its recorded digest")
        return candidate


@dataclass(frozen=True)
class EvalScore:
    """Per-task evaluation outcome aligned with the GEPA §8.2 scoring protocol."""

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
    skill_exposed: bool = False
    surviving_ratio: float = 0.0
    attempt_count: int = 1
    truncated: bool | None = None
    compacted: bool | None = None
    exposure_measured: bool = True

    delivery: str = "unknown"
    exit_status: str = ""
    model_responded: bool = False
    reward_only: bool = False

    @property
    def continuous_tiebreaker(self) -> float | None:
        if self.modification_accuracy is None or self.regression_accuracy is None:
            return None
        return (self.modification_accuracy + self.regression_accuracy) / 2

    @property
    def search_key(self) -> tuple[float, ...] | None:
        if self.status != "completed" or self.reward is None:
            return None
        if self.reward_only:
            return (self.reward,)
        if self.continuous_tiebreaker is None:
            return None
        return self.reward, self.continuous_tiebreaker


@dataclass(frozen=True)
class TaskRollout:
    """Task-visible rollout trace summary passed to SkillOpt analysts."""

    score: EvalScore
    category: str = ""
    instruction: str = ""
    actions: tuple = ()
    errors: tuple = ()
    exit_status: str = ""


class ChatClient(Protocol):
    def __call__(self, prompt: str) -> str: ...


class Evaluator(Protocol):
    def evaluate(self, candidate: SkillCandidate, task_ids: list[str], *, stage: str, seed: int) -> list[TaskRollout]: ...
