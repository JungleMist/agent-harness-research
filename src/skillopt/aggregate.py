"""Hierarchical patch deduplication, conflict resolution, and budget-capped aggregation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .skill import apply_atomic_patches
from .types import AtomicPatch, SkillSpec


def _patch_key(patch: AtomicPatch) -> tuple[str, str, str]:
    return (patch.op, patch.target.strip(), patch.content.strip())


def _targets_conflict(left: AtomicPatch, right: AtomicPatch) -> bool:
    if left.op == "append" or right.op == "append":
        return False
    a, b = left.target.strip(), right.target.strip()
    if not a or not b:
        return False
    return a == b or a in b or b in a


def aggregate_patches(
    patch_groups: Sequence[Sequence[AtomicPatch]],
    markdown: str,
    budget: int,
    spec: SkillSpec = SkillSpec(),
) -> tuple[str, list[dict], list[dict]]:
    """Merge minibatch patches: error priority > support count > conciseness, capped by budget L_t."""
    if budget < 0:
        raise ValueError("Patch budget must be nonnegative")

    flat: list[tuple[int, AtomicPatch]] = []
    counts: Counter[tuple[str, str, str]] = Counter()
    best_by_key: dict[tuple[str, str, str], tuple[int, AtomicPatch]] = {}

    order = 0
    for group in patch_groups:
        for patch in group:
            key = _patch_key(patch)
            counts[key] += 1
            if key not in best_by_key or (patch.source == "error" and best_by_key[key][1].source != "error"):
                best_by_key[key] = (order, patch)
            order += 1

    flat = list(best_by_key.values())
    # Error-driven patches take precedence over success-reinforcement patches; higher minibatch support wins ties.
    ranked = sorted(
        flat,
        key=lambda item: (
            0 if item[1].source == "error" else 1,
            -counts[_patch_key(item[1])],
            len(item[1].content),
            item[0],
        ),
    )

    selected: list[AtomicPatch] = []
    skipped: list[dict] = []
    for _, patch in ranked:
        if any(_targets_conflict(patch, chosen) for chosen in selected):
            skipped.append(patch.to_dict() | {"reason": "conflict_with_higher_priority_patch"})
            continue
        selected.append(patch)

    current_md = markdown
    applied: list[dict] = []
    for idx, patch in enumerate(selected):
        if len(applied) >= budget:
            for remaining in selected[idx:]:
                skipped.append(remaining.to_dict() | {"reason": "budget_clipped"})
            break
        next_md, step_applied, step_skipped = apply_atomic_patches(current_md, [patch], spec)
        if step_applied:
            current_md = next_md
            applied.extend(step_applied)
        else:
            skipped.extend(step_skipped)

    return current_md, applied, skipped
