"""Deterministic evidence corpus built from trajectory records."""
from __future__ import annotations

from dataclasses import dataclass
import json

from rsi.atif import excerpt, load_atif, tool_errors
from rsi.inputs import TrajectoryRecord


@dataclass(frozen=True)
class Evidence:
    """``signals`` covers every record; ``selected`` and ``selected_tool_errors`` are observed by L1."""
    signals: list
    selected: list
    tool_errors: list
    selected_tool_errors: list

    @property
    def items(self):
        return [*self.selected_tool_errors, *self.selected]

    @property
    def categories(self):
        return {item["id"]: item["category"] for item in self.items}

    @property
    def has_model_failure(self):
        return any(item.get("model_failure") for item in self.signals)

    @classmethod
    def from_dict(cls, data):
        return cls(data["signals"], data["selected"], data["tool_errors"], data["selected_tool_errors"])

    def to_dict(self):
        return {"signals": self.signals, "selected": self.selected, "tool_errors": self.tool_errors,
                "selected_tool_errors": self.selected_tool_errors}


def select_tool_errors(errors, limit, max_chars):
    """Give distinct failures the first slots and keep full observations in the corpus."""
    unique, repeated, seen = [], [], set()
    for error in errors:
        if error["outcome"] == "infrastructure_error":
            continue
        signature = error["kind"], error["category"], tuple(call["tool"] for call in error["calls"]), error["diagnostic"]
        (repeated if signature in seen else unique).append(error)
        seen.add(signature)
    selected = []
    for error in (unique + repeated)[:limit]:
        entry = {key: error[key] for key in ("id", "category", "kind", "reward", "outcome", "returncode")}
        entry["diagnostic"] = error["diagnostic"][-max_chars:]
        arguments = [{"tool": call["tool"], "arguments": call["arguments"]} for call in error["calls"]]
        entry["calls"] = json.dumps(arguments, ensure_ascii=False)[:max_chars]
        selected.append(entry)
    return selected


def build_evidence(records, *, max_excerpts, max_excerpt_chars):
    """Reserve part of the excerpt budget for tool failures and fill unused slots from either source.

    A one-slot budget favors the explicit tool error.
    """
    records = list(records)
    if not all(isinstance(record, TrajectoryRecord) for record in records):
        raise ValueError("RSI evidence requires TrajectoryRecord inputs")
    ids = [record.id for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("TrajectoryRecord IDs must be unique")
    candidates, signals, errors = [], [], []
    for record in records:
        signal = record.signal()
        signals.append(signal)
        if record.atif is None:
            continue
        atif = load_atif(record.atif)
        for index, error in enumerate(tool_errors(atif, str(record.atif)), 1):
            errors.append({**signal, **error, "attempt_id": record.id, "id": f"{record.id}:tool-error:{index}"})
        if record.outcome in {"passed", "failed"}:
            if positions := excerpt(atif, max_excerpt_chars):
                candidates.append({**signal, "excerpt": positions})
    # One exemplar per outcome/category before adding redundant examples.
    unique, rest, seen = [], [], set()
    for item in candidates:
        key = item["outcome"], item["category"]
        (rest if key in seen else unique).append(item)
        seen.add(key)
    excerpts = (unique + rest)[:max_excerpts]
    budget = max((max_excerpts + 1) // 2, max_excerpts - len(excerpts))
    selected_errors = select_tool_errors(errors, budget, max_excerpt_chars)
    return Evidence(signals, excerpts[:max_excerpts - len(selected_errors)], errors, selected_errors)
