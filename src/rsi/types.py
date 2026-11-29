"""Structured RSI outputs for evolving an agent. RSI never applies them itself."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from rsi.schema import MAX_LESSONS, SLOTS, STATE_SCHEMA_VERSION, validate_blocks, validate_lessons
from rsi.store import write_json


@dataclass(frozen=True)
class Lesson:
    condition: str
    action: str
    category: str | None
    evidence_ids: tuple[str, ...]

    @classmethod
    def from_dict(cls, data):
        return cls(data["condition"], data["action"], data["category"], tuple(data["evidence_ids"]))

    def to_dict(self):
        return {"condition": self.condition, "action": self.action, "category": self.category,
                "evidence_ids": list(self.evidence_ids)}


@dataclass(frozen=True)
class GuidanceBlock:
    slot: str
    text: str
    evidence_ids: tuple[str, ...]

    def to_dict(self):
        return {"text": self.text, "evidence_ids": list(self.evidence_ids)}


def _frozen(mapping):
    return MappingProxyType(dict(mapping or {}))


@dataclass(frozen=True)
class LessonPack:
    """L1 output: validated lessons with the category of every citable evidence ID."""
    lessons: tuple[Lesson, ...]
    evidence_categories: Mapping[str, str | None]
    max_lessons: int = MAX_LESSONS
    metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "evidence_categories", _frozen(self.evidence_categories))
        object.__setattr__(self, "metadata", _frozen(self.metadata))
        validate_lessons([lesson.to_dict() for lesson in self.lessons], self.evidence_categories,
                         max_lessons=self.max_lessons)

    @classmethod
    def from_dict(cls, data):
        if data.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ValueError("Incompatible lesson pack schema")
        validate_lessons(data["lessons"], data["evidence_categories"], max_lessons=data["max_lessons"])
        return cls(tuple(Lesson.from_dict(item) for item in data["lessons"]), data["evidence_categories"],
                   data["max_lessons"], data.get("metadata", {}))

    def to_dict(self):
        return {"schema_version": STATE_SCHEMA_VERSION, "max_lessons": self.max_lessons,
                "lessons": [lesson.to_dict() for lesson in self.lessons],
                "evidence_categories": dict(self.evidence_categories), "metadata": dict(self.metadata)}


@dataclass(frozen=True)
class AppliedLesson:
    id: str
    lesson: Lesson


@dataclass(frozen=True)
class Guidance:
    """The part of a state that applies to one task category, in canonical order."""
    lessons: tuple[AppliedLesson, ...]
    blocks: tuple[GuidanceBlock, ...]


@dataclass(frozen=True)
class AgentState:
    """Evolvable agent state: lessons (L1) plus fixed prompt-guidance slots (L2).

    Every lesson and block cites evidence IDs whose categories are kept for provenance.
    """
    lessons: tuple[Lesson, ...] = ()
    blocks: Mapping[str, GuidanceBlock] = field(default_factory=dict)
    evidence_categories: Mapping[str, str | None] = field(default_factory=dict)
    max_lessons: int = MAX_LESSONS
    metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        for name in ("blocks", "evidence_categories", "metadata"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        validate_lessons([lesson.to_dict() for lesson in self.lessons], self.evidence_categories,
                         max_lessons=self.max_lessons)
        validate_blocks({slot: block.to_dict() for slot, block in self.blocks.items()}, self.evidence_categories)
        if any(slot != block.slot for slot, block in self.blocks.items()):
            raise ValueError("Guidance block slot mismatch")

    @classmethod
    def from_pack(cls, pack: LessonPack, *, metadata=None):
        refs = {ref for lesson in pack.lessons for ref in lesson.evidence_ids}
        return cls(pack.lessons, {}, {ref: pack.evidence_categories[ref] for ref in sorted(refs)},
                   pack.max_lessons, pack.metadata if metadata is None else metadata)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ValueError("Incompatible RSI state")
        blocks = {slot: GuidanceBlock(slot, block["text"], tuple(block["evidence_ids"]))
                  for slot, block in validate_blocks(data["blocks"], data["evidence_categories"]).items()}
        validate_lessons(data["lessons"], data["evidence_categories"], max_lessons=data["max_lessons"])
        return cls(tuple(Lesson.from_dict(item) for item in data["lessons"]), blocks,
                   data["evidence_categories"], data["max_lessons"], data.get("metadata", {}))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self):
        return {"schema_version": STATE_SCHEMA_VERSION, "max_lessons": self.max_lessons,
                "lessons": [lesson.to_dict() for lesson in self.lessons],
                "blocks": {slot: self.blocks[slot].to_dict() for slot in SLOTS if slot in self.blocks},
                "evidence_categories": dict(self.evidence_categories), "metadata": dict(self.metadata)}

    def save(self, path):
        write_json(path, self.to_dict())
        return Path(path)

    def lesson_pack(self):
        return LessonPack(self.lessons, self.evidence_categories, self.max_lessons, self.metadata)

    def guidance(self, category):
        """Global lessons plus lessons routed to ``category``; IDs follow the full list order."""
        lessons = tuple(AppliedLesson(f"L1-{index:02}", lesson) for index, lesson in enumerate(self.lessons, 1)
                        if lesson.category in (None, category))
        return Guidance(lessons, tuple(self.blocks[slot] for slot in SLOTS if slot in self.blocks))
