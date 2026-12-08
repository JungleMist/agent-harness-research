"""Markdown skill parsing, validation, and protected-region-safe atomic patch application."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .types import (
    APPENDIX_END,
    APPENDIX_START,
    PATCH_OPS,
    PROTECTED_MARKERS,
    SLOW_END,
    SLOW_START,
    AtomicPatch,
    SkillSpec,
)


@dataclass(frozen=True)
class ParsedSkill:
    """Structured view separating the editable skill body from machine-protected tail regions."""

    editable_body: str
    slow_update: str
    appendix: str


def compose_skill_regions(editable_body: str, slow_update: str = "", appendix: str = "") -> str:
    """Assemble editable body and tail protected regions in canonical format."""
    body = editable_body.rstrip()
    slow = slow_update.strip()
    app = appendix.strip()
    slow_block = f"{SLOW_START}\n{slow}\n{SLOW_END}" if slow else f"{SLOW_START}\n{SLOW_END}"
    app_block = f"{APPENDIX_START}\n{app}\n{APPENDIX_END}" if app else f"{APPENDIX_START}\n{APPENDIX_END}"
    return f"{body}\n\n{slow_block}\n\n{app_block}"


def parse_skill_regions(markdown: str) -> ParsedSkill:
    """Split markdown into editable body, slow-update block, and appendix block."""
    if not isinstance(markdown, str):
        raise ValueError("Skill markdown must be a string")
    counts = {marker: markdown.count(marker) for marker in PROTECTED_MARKERS}
    if any(count != 1 for count in counts.values()):
        raise ValueError(f"Expected each protected marker exactly once: {counts}")
    i_slow_start = markdown.index(SLOW_START)
    i_slow_end = markdown.index(SLOW_END)
    i_app_start = markdown.index(APPENDIX_START)
    i_app_end = markdown.index(APPENDIX_END)
    if not (i_slow_start < i_slow_end < i_app_start < i_app_end):
        raise ValueError("Protected markers must appear in order: SLOW_UPDATE then APPENDIX")
    between = markdown[i_slow_end + len(SLOW_END) : i_app_start]
    if between.strip():
        raise ValueError("Unexpected editable text between SLOW_UPDATE_END and APPENDIX_START")
    trailing = markdown[i_app_end + len(APPENDIX_END) :]
    if trailing.strip():
        raise ValueError("Unexpected text after APPENDIX_END")
    return ParsedSkill(
        editable_body=markdown[:i_slow_start].rstrip(),
        slow_update=markdown[i_slow_start + len(SLOW_START) : i_slow_end].strip(),
        appendix=markdown[i_app_start + len(APPENDIX_START) : i_app_end].strip(),
    )


def normalize_skill_markdown(markdown: str) -> str:
    """Ensure protected region fences exist cleanly at the tail of the skill markdown."""
    if not isinstance(markdown, str):
        raise ValueError("Skill markdown must be a string")
    counts = [markdown.count(marker) for marker in PROTECTED_MARKERS]
    if all(count == 0 for count in counts):
        return compose_skill_regions(markdown, "", "")
    if any(count != 1 for count in counts):
        raise ValueError("Skill markdown has partial or duplicate protected markers")
    parse_skill_regions(markdown)
    return markdown.rstrip()


def validate_skill_markdown(markdown: str, spec: SkillSpec = SkillSpec()) -> tuple[bool, str]:
    """Validate skill structure, capacity limits, protected markers, and forbidden tokens."""
    if not isinstance(markdown, str):
        return False, "Skill markdown must be a string"
    try:
        regions = parse_skill_regions(markdown)
    except ValueError as exc:
        return False, str(exc)
    if not regions.editable_body.strip():
        return False, "Editable skill body cannot be empty"
    if len(markdown) > spec.max_chars:
        return False, f"Skill markdown exceeds max_chars ({len(markdown)} > {spec.max_chars})"
    if len(regions.slow_update) > spec.max_slow_chars:
        return False, f"Slow update region exceeds max_slow_chars ({len(regions.slow_update)} > {spec.max_slow_chars})"
    if len(regions.appendix) > spec.max_appendix_chars:
        return False, f"Appendix region exceeds max_appendix_chars ({len(regions.appendix)} > {spec.max_appendix_chars})"
    for marker in spec.forbidden_markers:
        if marker in markdown:
            return False, f"Skill contains forbidden marker {marker!r}"
    return True, ""


def _touches_protected(patch: AtomicPatch, regions: ParsedSkill) -> bool:
    for text in (patch.target, patch.content):
        if any(marker in text for marker in PROTECTED_MARKERS):
            return True
    target = patch.target.strip()
    if target and target not in regions.editable_body:
        protected_text = f"{regions.slow_update}\n{regions.appendix}"
        if target in protected_text:
            return True
    return False


def _apply_to_body(body: str, patch: AtomicPatch) -> tuple[str | None, str]:
    if patch.op == "append":
        addition = patch.content.strip()
        if not addition:
            return None, "empty_content"
        return f"{body.rstrip()}\n{addition}", ""

    target = patch.target
    if not target.strip():
        return None, "empty_target"
    if target not in body:
        return None, "target_not_found"

    if patch.op == "insert_after":
        addition = patch.content.strip()
        if not addition:
            return None, "empty_content"
        idx = body.index(target) + len(target)
        newline_idx = body.find("\n", idx)
        insert_pos = len(body) if newline_idx == -1 else newline_idx
        return body[:insert_pos] + "\n" + addition + body[insert_pos:], ""

    if patch.op == "replace":
        replacement = patch.content.strip("\n")
        if not replacement.strip():
            return None, "empty_content"
        if replacement == target:
            return None, "no_op_replace"
        return body.replace(target, replacement, 1), ""

    if patch.op == "delete":
        updated = body.replace(target, "", 1)
        updated = re.sub(r"\n{3,}", "\n\n", updated).strip()
        if not updated:
            return None, "would_empty_body"
        return updated, ""

    return None, "invalid_op"


def apply_atomic_patches(
    markdown: str,
    patches: Sequence[AtomicPatch],
    spec: SkillSpec = SkillSpec(),
) -> tuple[str, list[dict], list[dict]]:
    """Apply bounded atomic edits strictly to the editable body, skipping invalid or protected hits."""
    regions = parse_skill_regions(markdown)
    body = regions.editable_body
    applied: list[dict] = []
    skipped: list[dict] = []

    for patch in patches:
        record = patch.to_dict()
        if patch.op not in PATCH_OPS:
            skipped.append(record | {"reason": "invalid_op"})
            continue
        if _touches_protected(patch, ParsedSkill(body, regions.slow_update, regions.appendix)):
            skipped.append(record | {"reason": "skipped_protected_region"})
            continue
        if any(marker in patch.content for marker in spec.forbidden_markers):
            skipped.append(record | {"reason": "forbidden_marker"})
            continue
        candidate_body, err = _apply_to_body(body, patch)
        if candidate_body is None:
            skipped.append(record | {"reason": err})
            continue
        candidate_md = compose_skill_regions(candidate_body, regions.slow_update, regions.appendix)
        ok, reason = validate_skill_markdown(candidate_md, spec)
        if not ok:
            skipped.append(record | {"reason": reason})
            continue
        body = candidate_body
        applied.append(record)

    final_md = compose_skill_regions(body, regions.slow_update, regions.appendix)
    return final_md, applied, skipped


def update_slow_region(markdown: str, slow_guidance: str, spec: SkillSpec = SkillSpec()) -> str:
    """Replace the machine-protected slow-update region and validate capacity limits."""
    regions = parse_skill_regions(markdown)
    updated = compose_skill_regions(regions.editable_body, slow_guidance.strip(), regions.appendix)
    ok, reason = validate_skill_markdown(updated, spec)
    if not ok:
        raise ValueError(reason)
    return updated


def update_appendix_region(
    markdown: str,
    notes: Sequence[str],
    spec: SkillSpec = SkillSpec(),
) -> str:
    """Append deduplicated execution-lapse notes into the protected appendix region within budget."""
    regions = parse_skill_regions(markdown)
    existing = [line.strip() for line in regions.appendix.splitlines() if line.strip()]
    merged: list[str] = list(existing)
    seen = set(merged)
    for raw in notes:
        cleaned = " ".join(str(raw).split())
        if not cleaned:
            continue
        bullet = cleaned if cleaned.startswith("- ") else f"- {cleaned}"
        if any(marker in bullet for marker in (*PROTECTED_MARKERS, *spec.forbidden_markers)):
            continue
        if bullet not in seen:
            merged.append(bullet)
            seen.add(bullet)
    while merged:
        candidate_appendix = "\n".join(merged)
        candidate_md = compose_skill_regions(regions.editable_body, regions.slow_update, candidate_appendix)
        ok, _ = validate_skill_markdown(candidate_md, spec)
        if ok:
            return candidate_md
        merged.pop(0)
    return compose_skill_regions(regions.editable_body, regions.slow_update, "")
