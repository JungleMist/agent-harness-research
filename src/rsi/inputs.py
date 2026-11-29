"""The single RSI data entry: one ATIF trajectory file plus task metadata per attempt."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

OUTCOMES = ("passed", "failed", "unscored", "infrastructure_error")


@dataclass(frozen=True)
class TrajectoryRecord:
    """One attempt. ``id`` is the citable evidence ID and must be unique within a learning call.

    ``outcome`` is assigned by the caller, which owns the grading semantics. Only ``passed`` and
    ``failed`` attempts provide trajectory excerpts; tool errors are read from every ATIF file and
    infrastructure errors are later excluded. ``model_failure`` names a scored model failure (for
    example a repeated format error) that counts as learnable signal even without a trajectory.
    ``metadata`` must be JSON-serializable and is copied into the evidence signal.
    """
    id: str
    task: str
    outcome: str
    category: str | None = None
    reward: float | None = None
    atif: Path | None = None
    model_failure: str | None = None
    metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        for name in ("id", "task"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"TrajectoryRecord.{name} must be a nonempty string")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"TrajectoryRecord.outcome must be one of {OUTCOMES}")
        if self.category is not None and not isinstance(self.category, str):
            raise ValueError("TrajectoryRecord.category must be a string or null")
        if self.reward is not None and (isinstance(self.reward, bool) or not isinstance(self.reward, (int, float))):
            raise ValueError("TrajectoryRecord.reward must be a number or null")
        if self.atif is not None:
            object.__setattr__(self, "atif", Path(self.atif))
        reserved = set(self.metadata) & {"id", "task", "category", "outcome", "reward", "model_failure", "atif"}
        if reserved:
            raise ValueError(f"TrajectoryRecord.metadata cannot override {sorted(reserved)}")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if data.get("atif") is not None:
            data["atif"] = Path(data["atif"])
        return cls(**data)

    def to_dict(self):
        return {"id": self.id, "task": self.task, "outcome": self.outcome, "category": self.category,
                "reward": self.reward, "atif": str(self.atif) if self.atif else None,
                "model_failure": self.model_failure, "metadata": dict(self.metadata)}

    def signal(self):
        return {"id": self.id, "task": self.task, "category": self.category, "outcome": self.outcome,
                "reward": self.reward, "model_failure": self.model_failure,
                "atif": str(self.atif) if self.atif else None, **self.metadata}
